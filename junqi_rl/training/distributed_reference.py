"""Synchronous reference learner with globally weighted, uneven local batches.

Collection and runtime remain rank-local. Only scalar history, small setup
batches, and one gradient vector per logical optimizer step cross ranks.
"""
from collections import Counter
from weakref import WeakKeyDictionary
import torch
import torch.distributed as dist


def active():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size()>1


def objects(value):
    if not active():return [value]
    result=[None]*dist.get_world_size();dist.all_gather_object(result,value);return result


@torch.no_grad()
def broadcast_module(model):
    if active():
        for tensor in list(model.parameters())+list(model.buffers()):dist.broadcast(tensor,0)


def gather_rows(tensor):
    """Concatenate variable-length first dimensions, including empty ranks."""
    if not active():return tensor
    count=torch.tensor([len(tensor)],device=tensor.device,dtype=torch.long)
    counts=[torch.empty_like(count) for _ in range(dist.get_world_size())]
    dist.all_gather(counts,count);sizes=[int(x.item()) for x in counts]
    if max(sizes)==0:return tensor[:0]
    padded=tensor.new_zeros((max(sizes),)+tensor.shape[1:]);padded[:len(tensor)].copy_(tensor)
    gathered=[torch.empty_like(padded) for _ in sizes];dist.all_gather(gathered,padded)
    return torch.cat([x[:n] for x,n in zip(gathered,sizes)],0)


def global_quantile(values,q,minimum):
    values=gather_rows(values)
    answer=values.new_tensor(float(minimum))
    if len(values) and (not active() or dist.get_rank()==0):answer.copy_(values.quantile(q).clamp_min(minimum))
    if active():dist.broadcast(answer,0)
    return float(answer)


def global_count(n,device):
    result=torch.tensor(int(n),device=device,dtype=torch.long)
    if active():dist.all_reduce(result)
    return int(result)


def common_order(order,device):
    if active():
        tensor=torch.as_tensor(order,device=device,dtype=torch.long)
        dist.broadcast(tensor,0);order=tensor.cpu().numpy()
    return order


def fail_together(bad,device,message):
    flag=torch.tensor(int(bad),device=device,dtype=torch.int32)
    if active():dist.all_reduce(flag,op=dist.ReduceOp.MAX)
    if int(flag):raise FloatingPointError(message)


class _GradientBuffer:
    """One reusable reduction payload with the original flat wire layout."""

    def __init__(self, params, layout):
        self.layout = layout
        dtype = params[0].dtype
        for param in params[1:]:
            dtype = torch.promote_types(dtype, param.dtype)
        sizes = [param.numel() for param in params]
        self.payload = torch.empty(sum(sizes) + len(params), device=params[0].device, dtype=dtype)
        self.presence = self.payload[-len(params):]
        parts = self.payload[:-len(params)].split(sizes)
        self.views = [part.view_as(param) for part, param in zip(parts, params)]


# A module's temporary communication workspace must neither enter a checkpoint
# nor be deep-copied into its frozen snapshot. Let it die with the module.
_gradient_buffers = WeakKeyDictionary()


def _copy_gradients(destinations, sources):
    if hasattr(torch, "_foreach_copy_"):
        torch._foreach_copy_(destinations, sources)
    else:  # Older PyTorch builds.
        for dst, src in zip(destinations, sources):
            dst.copy_(src)


@torch.no_grad()
def sum_gradients(model):
    """Local losses already use the global denominator: SUM, never average."""
    if not active():
        return
    params = [p for p in model.parameters() if p.requires_grad]
    layout = [(p.shape, p.dtype, p.device) for p in params]
    buffer = _gradient_buffers.get(model)
    if buffer is None or buffer.layout != layout:
        buffer = _GradientBuffer(params, layout)
        _gradient_buffers[model] = buffer

    gradients = [p.grad for p in params]
    present = [g is not None for g in gradients]
    if all(present):
        # Every parameter is already known to have a gradient globally. Avoid
        # a host readback of the flags on this common path.
        _copy_gradients(buffer.views, gradients)
        buffer.presence.fill_(1)
        dist.all_reduce(buffer.payload)
        _copy_gradients(gradients, buffer.views)
        return

    # Empty ranks and unused heads must contribute zero, never stale values.
    if not any(present):
        buffer.payload.zero_()
    else:
        buffer.presence.copy_(buffer.payload.new_tensor(present))
        for dst, grad in zip(buffer.views, gradients):
            if grad is None:
                dst.zero_()
            else:
                dst.copy_(grad)
    dist.all_reduce(buffer.payload)
    for param, grad, count in zip(params, buffer.views, buffer.presence.tolist()):
        if not count:
            # Adam skips absent gradients but still updates for zero gradients.
            param.grad = None
        elif param.grad is None:
            param.grad = grad.to(dtype=param.dtype, copy=True)
        else:
            param.grad.copy_(grad)


def reduce_metrics(metrics,keys,device,*,max_keys=()):
    if not active():return metrics
    vals=torch.stack([torch.as_tensor(metrics.get(k,0.),device=device).detach().float() for k in keys])
    dist.all_reduce(vals)
    metrics.update(zip(keys,vals.unbind()))
    for k in max_keys:
        val=torch.as_tensor(metrics.get(k,0.),device=device).detach().float();dist.all_reduce(val,op=dist.ReduceOp.MAX);metrics[k]=val
    return metrics


def setup_epoch(trainer,buffer,on_optimizer_step=None):
    """Shuffle every ready setup globally; no truncation or repeated padding."""
    from junqi_rl.arrangement.buffer import Batch
    ready=buffer.ready_flags
    pair = getattr(buffer, "setup_pair", None)
    if pair is not None:
        ready = pair.ready_rows(ready)
    mapping=dict(arrangements='arrangements',seat_idx='seat_idx',log_probs='log_probs',
                 returns='val_est',reg_returns='reg_val_est',advantages='adv_est')
    data={}
    for key,name in mapping.items():
        value=getattr(buffer,name)
        data[key]=gather_rows(value[ready])
    n=len(data['arrangements']);stats={k:[] for k in (
        'arr_train/'+name for name in ['policy_loss','value_loss','entropy_loss','kl_loss','total_loss',
        'entropy','clip_fraction','g_norm','lr','n_batches','grad_skip'])}
    rank,world=dist.get_rank(),dist.get_world_size()
    trainer._net_for_train.train()
    # cfg.batch_size is PER-RANK; the logical global batch is fixed by config.
    size=trainer.cfg.batch_size*world
    for _ in range(trainer.cfg.num_epoch_per_train):
        order=torch.randperm(n,device=buffer.device);dist.broadcast(order,0)
        for start in range(0,n,size):
            idx=order[start:start+size][rank::world]
            batch=Batch(**{k:v.index_select(0,idx) for k,v in data.items()})
            if trainer._step(batch,stats) and on_optimizer_step is not None:on_optimizer_step(trainer.net)
    if trainer.ema is not None:trainer.ema.update(trainer.net)
    out={k:sum(v)/len(v) for k,v in stats.items() if v and k!='arr_train/n_batches'}
    out['arr_train/n_batches']=sum(stats['arr_train/n_batches'])
    out['arr_train/grad_skip_total']=trainer._grad_nan_skip_count
    return out


def merge_summaries(summaries):
    """Global game accounting is a sum of distinct rank-local histories."""
    out=dict(summaries[0]);lineage=out['lineage_id']
    if any(s['lineage_id']!=lineage for s in summaries):raise ValueError('distributed lineage mismatch')
    for k in ('completed_games','tracked_environment_steps','total_completed_game_moves'):
        out[k]=sum(s[k] for s in summaries)
    for k in ('termination_reasons','winners','first_action_counts','first_source_counts'):
        c=Counter()
        for s in summaries:c.update(s[k])
        out[k]=dict(c)
    out['mean_completed_game_moves']=out['total_completed_game_moves']/max(1,out['completed_games'])
    out['world_size']=len(summaries)
    out['per_rank_completed_games']=[s['completed_games'] for s in summaries]
    return out
