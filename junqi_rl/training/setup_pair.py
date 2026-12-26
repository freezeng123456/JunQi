"""Keep one logical setup pool when a rollout rank splits into two ranks."""
from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist

from junqi_rl.arrangement.credits import credit_completed_games
from junqi_rl.arrangement.sampling import GenerationResult, generate_arrangements
from junqi_rl.networks.arrangement_net import ARRANGEMENT_SIZE, N_PIECE_TYPE_WITH_NONE


class SetupPair:
    """Two workers share the original pool and its outstanding credit history.

    Both keep a replica for continuation and play distinct games. The optimizer
    receives each ready row once, in the same order as the unsplit pool.
    """

    def __init__(self, enabled: bool):
        self.group = None
        self.is_owner = True
        if not enabled:
            return
        rank, world = dist.get_rank(), dist.get_world_size()
        if world % 2:
            raise ValueError("Shared setup pools require adjacent rank pairs")
        self.owner = rank - rank % 2
        self.is_owner = rank == self.owner
        # All ranks must enter new_group in the same order, including nonmembers.
        for first in range(0, world, 2):
            group = dist.new_group([first, first + 1])
            if first == self.owner:
                self.group = group

    @torch.no_grad()
    def generate(self, *, n_sample, model, rng_seed):
        if self.group is None:
            return generate_arrangements(n_sample, model, rng_seed=rng_seed)

        n = 2 * n_sample
        device = model.device
        if self.is_owner:
            result = generate_arrangements(n, model, rng_seed=rng_seed)
            stats = result.stats
            rates = torch.tensor(
                [stats['retry_rate'], stats['fallback_rate'], stats['outer_iterations']],
                device=device, dtype=torch.float32,
            )
        else:
            model.eval()
            shape = (n, ARRANGEMENT_SIZE)
            samples = torch.empty(*shape, N_PIECE_TYPE_WITH_NONE, device=device, dtype=torch.float32)
            value_shape = (*shape, model.cfg.n_vf_cat) if model.cfg.use_cat_vf else shape
            result = GenerationResult(
                samples=samples,
                values=samples.new_empty(value_shape),
                ent_pred=samples.new_empty(shape),
                log_probs=torch.empty_like(samples),
                seat_idx=torch.empty(n, device=device, dtype=torch.long),
                fallback_mask=torch.empty(n, device=device, dtype=torch.bool),
                stats={},
            )
            rates = samples.new_empty(3)
        # Keep policy outputs and generation-time log probabilities on device.
        for tensor in (result.samples, result.values, result.ent_pred, result.log_probs,
                       result.seat_idx, result.fallback_mask, rates):
            dist.broadcast(tensor, src=self.owner, group=self.group)
        if not self.is_owner:
            retry, fallback, outer = rates.tolist()
            result.stats.update(retry_rate=retry, fallback_rate=fallback, outer_iterations=int(outer))
        return result

    def credit(self, buffer, setups, records, *, random_opponent=False):
        if self.group is None:
            return credit_completed_games(buffer, setups, records, random_opponent=random_opponent)

        # Completed layouts are already on the host. Send just the setup and
        # winner once per game, not the full credit buffer or all training logs.
        # Pooling before taking the mean handles unequal usage on the two ranks.
        local = (setups, [row['winner_team'] for row in records])
        pair = [None, None]
        dist.all_gather_object(pair, local, group=self.group)
        layouts = np.concatenate([x for x, _ in pair])
        outcomes = [dict(winner_team=w) for _, winners in pair for w in winners]
        matched = credit_completed_games(buffer, layouts, outcomes, random_opponent=random_opponent)
        seats = 2 if random_opponent else 4
        if matched != len(outcomes) * seats:
            raise RuntimeError(f"Lost paired layout rewards: matched {matched}/{len(outcomes) * seats}")
        # Return the local contribution for global game accounting.
        return len(records) * seats

    def ready_rows(self, ready):
        if self.group is None:
            return ready
        indices = torch.nonzero(ready, as_tuple=True)[0]
        return indices.tensor_split(2)[0 if self.is_owner else 1]
