"""Completed-game accounting and single-GPU collection continuation.

Terminal events are captured before auto-reset. No host sync is added to the
per-move path; only completed rows are downloaded at a rollout boundary.
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
import uuid
from collections import Counter

import numpy as np
import torch


_MASK64 = (1 << 64) - 1


def reset_seed_for_offset(seed, offset):
    """Keep CUDA's hash(env + offset, seed) when a rank owns a slice of lanes."""
    return seed + offset * 2654435761


def global_game_id(local_id, rank, world_size, num_envs, group_size):
    """Retain the original serial, lane and pool numbering after partitioning."""
    serial, lane = divmod(local_id, num_envs)
    pool, part = divmod(rank, group_size)
    original = (serial * group_size + part) * num_envs + lane
    return original * (world_size // group_size) + pool


def _pool_hash(env, seed):
    h = reset_seed_for_offset(seed, env) & _MASK64
    h ^= h >> 17
    h = (h * 0xbf58476d1ce4e5b9) & _MASK64
    return h ^ (h >> 31)


def setup_pool_index(env, seed, pool_size):
    """Mirror the paired-bank reset in reset_terminated_envs_kernel."""
    return _pool_hash(env, seed) % pool_size


def setup_seat_indices(env, seed, pool_size):
    """Mirror the four independent seat draws in game_state.cu."""
    h = _pool_hash(env, seed)
    indices = []
    for seat in range(4):
        z = (h + 0x9e3779b97f4a7c15 * (seat + 1)) & _MASK64
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & _MASK64
        indices.append((z ^ (z >> 31)) % pool_size)
    return indices


class GameProgress:
    REASONS = {0: "team_victory", 1: "total_move_limit", 2: "no_combat_limit", 3: "other_draw"}

    def __init__(self, num_envs, device, *, lineage_id=None, track_arrangements=False,
                 track_first_policy=False):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.lineage_id = lineage_id or uuid.uuid4().hex
        self.serial = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        self.initial_seed = torch.zeros_like(self.serial)
        self.pool_hashes = None
        self.track_arrangements = track_arrangements
        self.pool_generation = torch.zeros_like(self.serial)
        self.current_generation = 0
        self.pool_revision = None
        self.pool_history = {}
        self.completed_setups = np.empty((0, 120), dtype=np.int8)
        self.initialized = False
        self.completed_games = 0
        self.environment_steps = 0
        self.total_game_moves = 0
        self.reasons = Counter()
        self.winners = Counter()
        self.first_actions = torch.full(
            (num_envs,), -1, dtype=torch.int64, device=self.device,
        )
        self.first_action_counts = Counter()
        self.first_source_counts = Counter()
        self.track_first_policy = track_first_policy
        self.first_policy_stats = torch.zeros((num_envs, 10), device=self.device)

    def inherit_reference_totals(self, row, *, rank, world_size):
        """Start fresh boards under a new lineage, preserving the parent's game ledger."""
        if self.initialized or self.completed_games or self.environment_steps:
            raise ValueError("Only a fresh game tracker may inherit reference totals")
        games = row["completed_games"]
        if row["tracked_environment_steps"] % world_size:
            raise ValueError("Parent step count cannot be split across ranks")
        for name in ("termination_reasons", "winners", "first_action_counts", "first_source_counts"):
            if sum(row[name].values()) != games:
                raise ValueError(f"Inconsistent parent {name}")
        self.environment_steps = row["tracked_environment_steps"] // world_size
        # The journal has global histograms only. Count them once, as on 8 -> 16 expansion.
        if rank == 0:
            self.completed_games = games
            self.total_game_moves = row["total_completed_game_moves"]
            self.reasons.update(row["termination_reasons"])
            self.winners.update(row["winners"])
            self.first_action_counts.update({int(k): v for k, v in row["first_action_counts"].items()})
            self.first_source_counts.update({int(k): v for k, v in row["first_source_counts"].items()})

    def begin(self, world, steps, *, reset_seed):
        # The runtime contract fixes the reset mode across all pool revisions,
        # including games started before an older checkpoint was saved.
        self.independent_seats = getattr(world, "independent_setup_seats", False)
        revision = getattr(world, "setup_pool_revision", 0)
        if self.pool_hashes is None or revision != self.pool_revision:
            if self.pool_hashes is not None:
                self.current_generation += 1
            self.pool_hashes = world.setup_pool_hashes()
            self.pool_revision = revision
            self.pool_history[self.current_generation] = dict(hashes=self.pool_hashes,
                setups=world.setup_pool_snapshot() if self.track_arrangements else None)
        if not self.initialized:
            self.initial_seed.fill_(reset_seed)
            self.pool_generation.fill_(self.current_generation)
            self.initialized = True
        # Column 8 stores the actual first action applied in the game. This
        # is deliberately captured from the live rollout, rather than from a
        # synthetic board probe, so opening-collapse diagnostics reflect the
        # training distribution.
        if not hasattr(self, "first_actions"):
            # Old runtime snapshots did not have first-action state. Live
            # games in such a snapshot cannot be reconstructed exactly.
            self.first_actions = torch.full(
                (self.num_envs,), -1, dtype=torch.int64, device=self.device,
            )
        self.events = torch.zeros((steps, self.num_envs, 9), dtype=torch.int64, device=self.device)
        if self.track_first_policy:
            self.policy_events = torch.empty((steps, self.num_envs, 10), device=self.device)

    def record_action(self, actions, live, *, policy_stats=None):
        """Remember the first action of each live game before it advances."""
        if not hasattr(self, "first_actions"):
            self.first_actions = torch.full(
                (self.num_envs,), -1, dtype=torch.int64, device=self.device,
            )
        actions = actions.to(device=self.device, dtype=torch.int64)
        live = live.to(device=self.device, dtype=torch.bool)
        fresh = live & (self.first_actions < 0)
        if self.track_first_policy:
            if policy_stats is None or policy_stats.shape != self.first_policy_stats.shape:
                raise ValueError("first policy statistics missing or wrong shape")
            self.first_policy_stats.copy_(torch.where(
                fresh[:, None], policy_stats, self.first_policy_stats))
        self.first_actions.copy_(torch.where(fresh, actions, self.first_actions))

    def record(self, world, result, fired, step):
        # Copy these views before reset overwrites the engine's scalar arrays.
        row = self.events[step]
        row[:, 0] = fired
        row[:, 1] = self.serial * self.num_envs + torch.arange(self.num_envs, device=self.device)
        row[:, 2] = world.move_counter_torch()
        row[:, 3] = result["winner_team"]
        draw = result["draw"]
        row[:, 4] = torch.where(draw, torch.where(
            world.move_counter_torch() >= world.state.max_num_moves, 1,
            torch.where(world.moves_since_last_combat_torch() >= 200, 2, 3)), 0)
        row[:, 5] = self.initial_seed
        row[:, 6] = self.environment_steps + (step + 1) * self.num_envs
        row[:, 7] = self.pool_generation
        row[:, 8] = getattr(
            self, "first_actions",
            torch.full((self.num_envs,), -1, dtype=torch.int64, device=self.device),
        )
        if self.track_first_policy:
            self.policy_events[step].copy_(self.first_policy_stats)
        self.serial.add_(fired.to(torch.int64))

    def after_reset(self, world, fired, *, reset_seed):
        self.initial_seed.copy_(torch.where(fired, reset_seed, self.initial_seed))
        self.pool_generation.copy_(torch.where(fired, self.current_generation, self.pool_generation))
        if hasattr(self, "first_actions"):
            self.first_actions.copy_(torch.where(
                fired,
                torch.full_like(self.first_actions, -1),
                self.first_actions,
            ))
        if self.track_first_policy:
            self.first_policy_stats.masked_fill_(fired[:, None], 0.0)

    def finish(self, rollout):
        rows = self.events[self.events[:, :, 0].bool()].cpu().tolist()
        records = []
        setups = []
        if self.track_first_policy:
            policy_rows = self.policy_events[self.events[:, :, 0].bool()].cpu().tolist()
            from .first_move_metrics import POLICY_FIELDS
        for row_index, (_, game_id, moves, winner, reason, initial_seed, env_steps, generation, first_action) in enumerate(rows):
            label = self.REASONS[reason]
            pool = self.pool_history[generation]
            lane = game_id % self.num_envs
            size = len(pool["hashes"])
            if self.independent_seats and self.track_arrangements:
                indices = setup_seat_indices(lane, initial_seed, size)
                setup = pool["setups"].reshape(size, 4, 30)[indices, np.arange(4)].reshape(120)
                setup_hash = hashlib.sha256(setup.tobytes()).hexdigest()
                pool_index = None  # No single row represents four independent seats.
            else:
                pool_index = setup_pool_index(lane, initial_seed, size)
                setup_hash = pool["hashes"][pool_index]
                if self.track_arrangements:
                    setup = pool["setups"][pool_index]
            first_action = int(first_action)
            first_source = first_action // 129 if first_action >= 0 else -1
            first_destination = first_action % 129 if first_action >= 0 else -1
            records.append(dict(lineage_id=self.lineage_id, game_id=game_id,
                moves=moves, winner_team=winner, termination_reason=label,
                initial_setup_sha256=setup_hash,
                setup_pool_index=pool_index, setup_reset_seed=initial_seed,
                tracked_environment_steps=env_steps, ending_rollout=rollout,
                first_action=first_action, first_source=first_source,
                first_destination=first_destination))
            if self.track_first_policy:
                stats = policy_rows[row_index]
                if first_action < 0 or stats[-2] < 1 or not all(math.isfinite(v) for v in stats):
                    raise ValueError("completed game has missing/nonfinite first policy statistics")
                records[-1]["first_policy"] = dict(zip(POLICY_FIELDS, stats))
            if self.track_arrangements:
                setups.append(setup)
                if self.independent_seats:
                    records[-1]["setup_seat_indices"] = indices
                records[-1].update(setup_source="arrangement_policy", setup_generation=generation)
            self.reasons[label] += 1
            self.winners[str(winner)] += 1
            self.total_game_moves += moves
            if first_source >= 0:
                self.first_action_counts[first_action] += 1
                self.first_source_counts[first_source] += 1
        self.completed_games += len(records)
        self.environment_steps += self.events.shape[0] * self.num_envs
        self.completed_setups = np.asarray(setups, dtype=np.int8).reshape(-1, 120)
        live_generations = set(self.pool_generation.cpu().tolist()) | {self.current_generation}
        self.pool_history = {k: v for k, v in self.pool_history.items() if k in live_generations}
        del self.events
        if self.track_first_policy:
            del self.policy_events
        return records

    def summary(self):
        return dict(lineage_id=self.lineage_id, completed_games=self.completed_games,
            tracked_environment_steps=self.environment_steps,
            total_completed_game_moves=self.total_game_moves,
            mean_completed_game_moves=self.total_game_moves / max(1, self.completed_games),
            termination_reasons=dict(self.reasons), winners=dict(self.winners),
            first_action_counts=dict(self.first_action_counts),
            first_source_counts=dict(self.first_source_counts))

    def state_dict(self):
        return dict(version=6, num_envs=self.num_envs, lineage_id=self.lineage_id,
            track_first_policy=self.track_first_policy,
            first_policy_stats=self.first_policy_stats.cpu().clone(),
            serial=self.serial.cpu().clone(), initial_seed=self.initial_seed.cpu().clone(),
            initialized=self.initialized, completed_games=self.completed_games,
            environment_steps=self.environment_steps, total_game_moves=self.total_game_moves,
            reasons=dict(self.reasons), winners=dict(self.winners),
            track_arrangements=self.track_arrangements, pool_generation=self.pool_generation.cpu().clone(),
            current_generation=self.current_generation, pool_revision=self.pool_revision,
            pool_history=copy.deepcopy(self.pool_history),
            first_actions=getattr(self, "first_actions", torch.full(
                (self.num_envs,), -1, dtype=torch.int64, device=self.device,
            )).cpu().clone(),
            first_action_counts=dict(self.first_action_counts),
            first_source_counts=dict(self.first_source_counts))

    def load_state_dict(self, state):
        if state["version"] not in (2, 3, 4, 5, 6) or state["num_envs"] != self.num_envs:
            raise ValueError("game progress schema or environment count mismatch")
        for key in ("lineage_id", "initialized", "completed_games", "environment_steps", "total_game_moves"):
            setattr(self, key, state[key])
        self.serial.copy_(state["serial"])
        self.initial_seed.copy_(state["initial_seed"])
        self.first_actions = torch.full(
            (self.num_envs,), -1, dtype=torch.int64, device=self.device,
        )
        if state["version"] >= 4 and "first_actions" in state:
            self.first_actions.copy_(state["first_actions"])
        self.pool_hashes = None
        if state["version"] >= 3:
            if state["track_arrangements"] != self.track_arrangements:
                raise ValueError("arrangement accounting mode mismatch")
            self.pool_generation.copy_(state["pool_generation"])
            self.current_generation = state["current_generation"]
            self.pool_revision = state["pool_revision"]
            self.pool_history = copy.deepcopy(state["pool_history"])
            if self.current_generation in self.pool_history:
                self.pool_hashes = self.pool_history[self.current_generation]["hashes"]
        if state.get("track_first_policy", False) != self.track_first_policy:
            raise ValueError("first policy tracking resume mode mismatch")
        if self.track_first_policy:
            self.first_policy_stats.copy_(state["first_policy_stats"])
        self.reasons = Counter(state["reasons"])
        self.winners = Counter(state["winners"])
        self.first_action_counts = Counter(state.get("first_action_counts", {}))
        self.first_source_counts = Counter(state.get("first_source_counts", {}))
        if sum(self.reasons.values()) != self.completed_games or sum(self.winners.values()) != self.completed_games:
            raise ValueError("inconsistent completed game counters")


def capture_rng(minibatch_rng):
    from .distributed_reference import active
    local_cuda = active() and torch.cuda.is_available()
    return dict(cuda_scope="rank" if local_cuda else "all",
        python=random.getstate(), numpy=np.random.get_state(),
        minibatch=copy.deepcopy(minibatch_rng.bit_generator.state),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=([torch.cuda.get_rng_state()] if local_cuda else
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))


def restore_rng(state, minibatch_rng):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    minibatch_rng.bit_generator.state = state["minibatch"]
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"] and state.get("cuda_scope") == "rank":
        torch.cuda.set_rng_state(state["torch_cuda"][0].cpu())
    elif state["torch_cuda"]:
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count mismatch")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])


def runtime_contract(cfg):
    from dataclasses import asdict
    contract = dict(env=asdict(cfg.env), net=asdict(cfg.net),
        torch_deterministic=cfg.torch_deterministic, dtype=cfg.ppo.dtype,
        random_opponent=cfg.random_opponent, reward_shaping=cfg.reward_shaping,
        fixed_setup_styles=cfg.fixed_setup_styles, mixed_setup=cfg.mixed_setup,
        mixed_own_team_styles=cfg.mixed_own_team_styles)
    if cfg.arr.enabled:
        contract["arrangement"] = asdict(cfg.arr)
        contract["disable_arr_train"] = cfg.disable_arr_train
    if cfg.ppo.return_perspective == "same_seat":
        contract["return_learning"] = dict(perspective="same_seat",
            advantage_normalization=cfg.ppo.advantage_normalization,
            gamma=cfg.ppo.gamma, gae_lambda=cfg.ppo.gae_lambda, td_lambda=cfg.ppo.td_lambda)
        if cfg.net.use_cat_vf:
            contract["return_learning"]["td_target"] = "outcome_distribution_v1"
        if cfg.reference_profile:
            contract['reference_learning'] = dict(profile=cfg.reference_profile,
                ppo=asdict(cfg.ppo))
    # Preserve the exact schema of pre-marginal 317-channel runtime shards.
    for net in (contract['net'], contract.get('reference_learning', {}).get('ppo', {}).get('net', {})):
        if not net.get('marginal_identity'):
            net.pop('marginal_identity', None)
    return contract


def capture_runtime(world, progress, minibatch_rng, cfg, legacy_environment_steps, *, saved_rng=None, arr_buffer=None, rollout_buffer=None):
    state = dict(version=1, contract=runtime_contract(cfg), world=world.state_dict(),
        games=progress.state_dict(), rng=capture_rng(minibatch_rng) if saved_rng is None else saved_rng,
        legacy_environment_steps=legacy_environment_steps,
        legacy_completed_games=None, boundary="after_optimizer_update")
    if arr_buffer is not None:
        state["arrangement_buffer"] = arr_buffer.state_dict()
    if cfg.ppo.return_perspective == "same_seat":
        if rollout_buffer is None:
            raise ValueError("same-seat runtime requires its pending rollout buffer")
        state["seat_pending"] = (rollout_buffer.pending.state_dict(compress=True)
            if cfg.reference_profile else rollout_buffer.pending.state_dict())
        if rollout_buffer.advantage_history is not None:
            state['advantage_history'] = rollout_buffer.advantage_history.state_dict()
    return state


def restore_runtime(state, world, progress, minibatch_rng, cfg, *, arr_buffer=None, rollout_buffer=None):
    if state["version"] != 1 or state["contract"] != runtime_contract(cfg):
        raise ValueError("runtime contract mismatch; resume requires the same environment and input config")
    world.load_state_dict(state["world"])
    progress.load_state_dict(state["games"])
    if arr_buffer is not None:
        if "arrangement_buffer" not in state:
            raise ValueError("arrangement runtime is missing its reward buffer")
        arr_buffer.load_state_dict(state["arrangement_buffer"])
    if cfg.ppo.return_perspective == "same_seat":
        if rollout_buffer is None or "seat_pending" not in state:
            raise ValueError("same-seat resume is missing pending decisions")
        rollout_buffer.pending.load_state_dict(state["seat_pending"])
        if rollout_buffer.advantage_history is not None:
            if 'advantage_history' not in state:
                raise ValueError('reference resume requires rolling advantage history')
            rollout_buffer.advantage_history.load_state_dict(state['advantage_history'],rollout_buffer.device)
    restore_rng(state["rng"], minibatch_rng)
    return state["legacy_environment_steps"]
