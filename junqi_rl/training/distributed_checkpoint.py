"""Commit shared learner weights only after all rank runtime shards are durable."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import uuid
import torch
import torch.distributed as dist
from ._checkpoint_io import atomic_write
from .distributed_reference import objects


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_runtime(checkpoint_path, provider):
    rank, world = dist.get_rank(), dist.get_world_size()
    # A retry must not overwrite shards referenced by the last committed manifest.
    revision = objects(uuid.uuid4().hex if rank == 0 else None)[0]
    path = Path(checkpoint_path).with_suffix(f'.rank{rank:03d}.{revision}.runtime.pt')
    result = None
    try:
        runtime = provider()
        atomic_write(str(path), lambda f: torch.save(runtime, f))
        result = dict(rank=rank, file=path.name, sha256=digest(path),
                      completed_games=runtime['games']['completed_games'])
    except Exception as exc:
        result = dict(rank=rank, error=f'{type(exc).__name__}: {exc}')
    shards = objects(result)
    if any('error' in s for s in shards):
        raise RuntimeError(f'Distributed runtime checkpoint failed: {shards}')
    return dict(version=2, world_size=world, shards=shards,
                games=dict(completed_games=sum(s['completed_games'] for s in shards)))


@contextmanager
def restore_phase(phase, distributed=True):
    """Finish local work on all ranks before any rank enters the next phase."""
    receipt = {}
    if not distributed:
        yield receipt
        return
    error = None
    try:
        yield receipt
    except Exception as exc:
        error = f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}"
    results = objects((error, receipt))
    errors = [message for message, _ in results if message]
    if errors:
        raise RuntimeError(f"Distributed {phase} restore failed: " + "; ".join(errors))
    if any(info != receipt for _, info in results):
        raise RuntimeError(f"Ranks read different {phase} checkpoints")


def _child_rng(parent, rank):
    """Fork the second worker deterministically, without cloning any stream."""
    import random
    import numpy as np

    h = hashlib.sha256(f"junqi/expand/{rank}".encode())
    for stream in [parent["torch_cpu"], *parent["torch_cuda"]]:
        h.update(stream.cpu().numpy().tobytes())
    seed = int.from_bytes(h.digest()[:8], "little")
    cuda = []
    if parent["torch_cuda"]:
        if parent.get("cuda_scope") != "rank" or len(parent["torch_cuda"]) != 1:
            raise ValueError("Expansion requires a rank-local CUDA RNG")
        cuda = [torch.Generator(device="cuda").manual_seed(seed).get_state()]
    return dict(cuda_scope=parent.get("cuda_scope", "all"),
                python=random.Random(seed).getstate(),
                numpy=np.random.RandomState(seed % 2**32).get_state(),
                minibatch=np.random.default_rng(seed).bit_generator.state,
                torch_cpu=torch.Generator().manual_seed(seed).get_state(),
                torch_cuda=cuda)


def load_runtime(checkpoint_path, state, *, cfg=None):
    """Read the local shard, or one half of a validated 8-worker snapshot."""
    from .ataraxos_contract import setup_group_size

    world, rank = dist.get_world_size(), dist.get_rank()
    source_world = state.get('world_size')
    expand = (source_world == 8 and world == 16 and cfg is not None
              and setup_group_size(cfg) == 2)
    if state.get('version') != 2 or (source_world != world and not expand):
        raise ValueError('Exact distributed resume requires the same world size or a supported 8 to 16 expansion')
    shards = state['shards']
    if [s['rank'] for s in shards] != list(range(source_world)):
        raise ValueError('Invalid rank runtime manifest')
    if sum(s['completed_games'] for s in shards) != state['games']['completed_games']:
        raise ValueError('Rank game counts do not match the manifest')
    item = shards[rank // 2 if expand else rank]
    if Path(item['file']).name != item['file']:
        raise ValueError('Runtime shard must be adjacent to checkpoint')
    path = Path(checkpoint_path).parent / item['file']
    if digest(path) != item['sha256']:
        raise ValueError(f'Runtime shard checksum mismatch: rank {item["rank"]}')
    runtime = torch.load(path, map_location='cpu', weights_only=False)
    if runtime['games']['completed_games'] != item['completed_games']:
        raise ValueError('Rank game count does not match the saved shard')
    if not expand:
        return runtime

    from .game_progress import runtime_contract
    from .runtime_split import split_runtime
    # Only the local partition changes. Validate the entire old contract before
    # setting the new one, including the original rank's environment seed.
    expected = runtime_contract(cfg)
    expected['env']['num_envs'] *= 2
    expected['arrangement']['n_arr'] *= 2
    expected['arrangement']['ppo']['batch_size'] *= 2
    expected['reference_learning']['ppo']['minibatch_size'] *= 2
    if runtime['contract'] != expected:
        raise ValueError('8 to 16 runtime contract mismatch')
    result = split_runtime(runtime, rank % 2, runtime_contract(cfg))
    if rank % 2:
        result['rng'] = _child_rng(runtime['rng'], rank)
    return result


def remove_shards(checkpoint_path):
    """Only remove shards owned by this numbered checkpoint after its pruning."""
    path = Path(checkpoint_path)
    for shard in path.parent.glob(path.stem + '.rank[0-9][0-9][0-9].*.runtime.pt'):
        shard.unlink()


def trim_journals(save_dir, rollout):
    """Discard unsaved tail after a restart, before replaying those rollouts."""
    for name, key in (('training_games.jsonl','ending_rollout'), ('game_progress.jsonl','rollout'),
                      ('arrangement_progress.jsonl','rollout'), ('checkpoint_games.jsonl','rollout')):
        path = Path(save_dir) / name
        if not path.exists():
            continue
        temp = path.with_suffix('.jsonl.recovering')
        with path.open() as source, temp.open('w') as out:
            for line in source:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break  # an interrupted final append
                if row[key] <= rollout:
                    out.write(line)
        temp.replace(path)


def verify_learners(trainer, arrangement=None):
    """Require identical parameters, EMA and update clocks on every rank."""
    modules = {'policy': trainer.policy}
    if trainer.ema is not None:
        modules['policy_ema'] = trainer.ema.model
    counters = dict(move_updates=trainer.num_train_step, rollout=trainer.num_rollout)
    if arrangement is not None:
        modules['setup'] = arrangement.net
        if arrangement.ema is not None:
            modules['setup_ema'] = arrangement.ema.model
        counters['setup_updates'] = arrangement._total_batches
    hashes = {}
    for label, module in modules.items():
        h = hashlib.sha256()
        for name, tensor in sorted(module.state_dict().items()):
            h.update(name.encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        hashes[label] = h.hexdigest()
    receipt = dict(hashes=hashes, counters=counters)
    all_receipts = objects(receipt)
    if any(item != receipt for item in all_receipts):
        raise RuntimeError('Learner parameters or update counters diverged across ranks')
    return dict(receipt, world_size=dist.get_world_size(), identical=True)
