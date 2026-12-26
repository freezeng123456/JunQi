"""Auxiliary identity supervision sampled before the acting seat's move."""
import numpy as np
import torch
from torch.nn import functional as F

from junqi_core.identity import TYPE_TO_INDEX
from junqi_core.rotation import rotate_plane
from junqi_core.rules import Seat
from junqi_rl.networks.public_marginal import unknown_cells
from junqi_rl.training import distributed_reference as distributed


# The reference schedule belongs to the global rollout, independent of the
# number of GPUs. Keep the original eight strata and phase of saved runs.
_SAMPLE_INTERVAL = 37
_GLOBAL_BATCH = 128
_STRATA = 8
_PHASE_STRIDE = 17


def marginal_env_ids(local_envs, rank, world_size, step, updates):
    """Select global environments, then return only this rank's local indices.

    Ranks hold contiguous slices of the global rollout. The phase depends
    only on the saved optimizer clock and the step within this rollout.
    """
    total = local_envs * world_size
    if total <= _GLOBAL_BATCH:
        return np.arange(local_envs)
    bounds = np.arange(_STRATA + 1) * total // _STRATA
    offsets = np.arange(_GLOBAL_BATCH // _STRATA) + _PHASE_STRIDE * (updates + step)
    selected = bounds[:-1, None] + offsets % np.diff(bounds)[:, None]
    local = selected - rank * local_envs
    return local[(local >= 0) & (local < local_envs)]


def world_labels(soa, env_ids, seats):
    fields = {key: np.asarray(soa[key]).reshape(-1, 120)[env_ids]
              for key in ("alive", "pos_x", "pos_y", "piece_type_arr", "piece_seat_arr")}
    rows, pieces = np.nonzero(fields["alive"])
    x, y = fields["pos_x"][rows, pieces], fields["pos_y"][rows, pieces]
    types = fields["piece_type_arr"][rows, pieces]
    lut = np.full(max(map(int, TYPE_TO_INDEX)) + 1, -1, dtype=np.int64)
    for kind, index in TYPE_TO_INDEX.items():
        lut[int(kind)] = index
    if np.any(types < 0) or np.any(types >= len(lut)) or np.any(lut[types] < 0):
        raise ValueError("Invalid live simulator identity")
    labels = np.full((len(seats), 17, 17), -1, dtype=np.int64)
    foreign = fields["piece_seat_arr"][rows, pieces] != seats[rows]
    labels[rows[foreign], y[foreign], x[foreign]] = lut[types[foreign]]
    return np.stack([rotate_plane(board, Seat(int(seat))) for board, seat in zip(labels, seats)])


class MarginalSupervisor:
    def __init__(self, policy):
        self.model = policy.marginal
        self.board = policy.on_board_idx
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0)
        self.samples = []
        self.updates = 0

    @torch.no_grad()
    def collect(self, *, rollout_world, acting_t, spatial, step, **_):
        if step % _SAMPLE_INTERVAL:
            return
        if distributed.active():
            rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
        else:
            rank, world = 0, 1
        ids = marginal_env_ids(len(acting_t), rank, world, step, self.updates)
        if not ids.size:
            # Keep one entry per global minibatch, even without local data.
            self.samples.append(None)
            return
        index = torch.as_tensor(ids, device=spatial.device)
        cells = spatial.index_select(0, index).flatten(2).index_select(2, self.board)
        cells = cells.transpose(1, 2).contiguous()
        hidden = unknown_cells(cells)
        seats = acting_t.index_select(0, index).cpu().numpy()
        labels = world_labels(rollout_world.state.copy_to_host(), ids, seats)
        labels = torch.as_tensor(labels, device=spatial.device).flatten(1).index_select(1, self.board)
        if (hidden & (labels < 0)).any():
            raise ValueError("Public hidden piece has no simulator label at its canonical position")
        self.samples.append((cells, labels.masked_fill(~hidden, -1)))

    def update(self):
        totals = None
        device = self.board.device
        for sample in self.samples:
            local_count = int((sample[1] >= 0).sum()) if sample is not None else 0
            count = distributed.global_count(local_count, device)
            if count == 0:
                continue
            self.optim.zero_grad(set_to_none=True)
            if local_count:
                cells, labels = sample
                logits = self.model(cells.float())
                loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-1, reduction="sum")
                row = torch.stack((loss.detach(), (labels >= 0).sum(), (logits.argmax(-1) == labels).sum()))
            else:
                row = torch.zeros(3, device=device)
            distributed.fail_together(not torch.isfinite(row[0]), device, "Nonfinite marginal identity loss")
            if local_count:
                (loss / count).backward()
            # Empty ranks contribute zero gradients and receive the same SUM.
            distributed.sum_gradients(self.model)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optim.step()
            self.updates += 1
            totals = row if totals is None else totals + row
        self.samples.clear()
        if totals is None:
            raise RuntimeError("No unknown identities in collected supervision")
        if distributed.active():
            torch.distributed.all_reduce(totals)
        nll, count, correct = totals.tolist()
        return {"marginal/hidden_labels": count, "marginal/nll": nll/count,
                "marginal/accuracy": correct/count, "marginal/updates": self.updates}

    def state_dict(self):
        return {"optimizer": self.optim.state_dict(), "updates": self.updates}

    def load_state_dict(self, state):
        self.optim.load_state_dict(state["optimizer"])
        self.updates = state["updates"]


def fork_reference(trainer, cfg, parent):
    """Extend a baseline in memory. Historical optimizer IDs and live games are unchanged."""
    from dataclasses import replace
    from junqi_rl.checkpoint_compat import current_checkpoint_metadata, validate_policy_checkpoint
    from junqi_rl.networks.junqi_net import JunqiNet

    baseline_net = replace(cfg.net, marginal_identity=False)
    restore_cfg = replace(cfg, reference_profile="ataraxos_v100_distributed", net=baseline_net,
                          ppo=replace(cfg.ppo, net=baseline_net))
    with torch.random.fork_rng(devices=[]):
        baseline = JunqiNet(baseline_net)
    validate_policy_checkpoint(baseline, parent, source="marginal fork parent")
    before = [name for name, _ in baseline.named_parameters()]
    current = [name for name, _ in trainer.policy.named_parameters()]
    if current[:len(before)] != before or not all(
        name.startswith(("marginal.", "marginal_proj.")) for name in current[len(before):]
    ):
        raise ValueError("Parent Adam parameter order differs")
    groups = parent["optimizer"]["param_groups"]
    if len(groups) != 1 or groups[0]["params"] != list(range(len(before))):
        raise ValueError("Unexpected parent optimizer parameter layout")
    groups[0]["params"] = list(range(len(current)))
    additions = {name: value.detach().cpu() for name, value in trainer.policy.state_dict().items()
                 if name not in parent["policy"]}
    parent["policy"].update(additions)
    parent["ema"]["model"].update(additions)
    parent["checkpoint_meta"] = current_checkpoint_metadata(trainer.policy)
    return restore_cfg


def init_from_reference_export(trainer, arr_trainer, parent) -> int:
    """Start a fresh marginal run using both actors and the parent schedule clocks.

    A weights export has no Adam moments or live games. Leave the new optimizers
    and marginal branch untouched. Return the parent game count for provenance.
    """
    from dataclasses import replace
    from junqi_rl.checkpoint_compat import validate_policy_checkpoint
    from junqi_rl.networks.junqi_net import JunqiNet

    cfg = parent.get("train_cfg", {})
    caps = parent.get("capabilities", {})
    setup = parent.get("arrangement", {}).get("trainer", {})
    if (cfg.get("reference_profile") != "ataraxos_v100_distributed"
            or cfg.get("net", {}).get("backbone") != "ataraxos"
            or cfg["net"].get("marginal_identity", False)
            or caps.get("training_resume") is not False
            or caps.get("move_inference") is not True or caps.get("setup_inference") is not True
            or any(k in parent for k in ("optimizer", "runtime_state", "belief"))
            or "optimizer" in setup or "optim" in setup):
        raise ValueError("Expected a non-marginal reference weights export")
    if (trainer.policy.marginal is None or arr_trainer is None
            or trainer.optimizer.state or arr_trainer.optim.state
            or trainer.ema is None or arr_trainer.ema is None
            or torch.count_nonzero(trainer.policy.marginal_proj.weight)):
        raise ValueError("A marginal fork requires fresh move and setup trainers with EMA")
    games, rollout = parent.get("completed_games"), parent.get("num_rollout")
    steps, batches = parent.get("num_train_step"), setup.get("total_batches")
    if any(type(n) is not int or n <= 0 for n in (games, rollout, steps, batches)):
        raise ValueError("Reference export is missing positive game or update counters")
    if any(not state.get("ema") or state["ema"]["updates"] != rollout for state in (parent, setup)):
        raise ValueError("Reference export requires both EMA clocks at the saved rollout")

    # Require an exact baseline match before adding the new branch to either actor.
    with torch.random.fork_rng(devices=[]):
        baseline = JunqiNet(replace(trainer.policy.cfg, marginal_identity=False))
    validate_policy_checkpoint(baseline, parent, source="reference export")
    validate_policy_checkpoint(baseline, dict(parent, policy=parent["ema"]["model"]),
                               source="reference EMA export")
    additions = {k: v for k, v in trainer.policy.state_dict().items()
                 if k.startswith(("marginal.", "marginal_proj."))}
    trainer.policy.load_state_dict({**parent["policy"], **additions})
    trainer.ema.load_state_dict(dict(parent["ema"], model={**parent["ema"]["model"], **additions}))
    arr_trainer.net.load_state_dict(setup["net"])
    arr_trainer.ema.load_state_dict(setup["ema"])
    trainer.num_rollout, trainer.num_train_step = rollout, steps
    arr_trainer._total_batches = batches
    return games
