"""Repartition a saved logical rank for two workers at a rollout boundary."""

import numpy as np
import torch

from .game_progress import reset_seed_for_offset
from .seat_pending import PendingSeatTransitions


def _split_pending(state, n, lanes):
    # Decode zlib-v1 via the actual cache loader, including its checks on
    # legal actions and behaviour probabilities. Restore accepts plain tensors
    # so there is no need to recompress before uploading the target slice.
    dtype = getattr(torch, state["obs_dtype"].removeprefix("torch."), None)
    pending = PendingSeatTransitions(
        n, "cpu", obs_dtype=dtype, obs_global_dims=state["obs_global_dims"],
        outcome_td="value_semantics" in state,
    )
    pending.load_state_dict(state)
    result = dict(state, num_envs=lanes.stop - lanes.start)
    for field in pending.TENSOR_FIELDS:
        result[field] = getattr(pending, field)[:, lanes].clone()
    return result


def split_runtime(state, half, target_contract):
    """Return the contiguous environment half owned by one child rank.

    The caller validates the source contract and handles RNG stream migration.
    Both children need the entire setup pool, pool history and setup buffer to
    credit games already in flight. These snapshots are read-only until their
    normal loaders copy them into the two workers.
    """
    if half not in (0, 1):
        raise ValueError("Runtime half must be 0 or 1")
    width = target_contract["env"]["num_envs"]
    n = 2 * width
    offset = half * width
    lanes = slice(offset, offset + width)
    world = state["world"]
    native = world["native"]
    games = state["games"]
    if (state["version"] != 1 or state["boundary"] != "after_optimizer_update"
            or world["version"] != 1 or native["version"] != 1
            or native["num_envs"] != n or games["num_envs"] != n):
        raise ValueError("Expected one complete double-width runtime at an update boundary")

    # bindings.cpp checkpoint_arrays serializes every field flat, env-major,
    # including the move ring and four observers' combat memory.
    arrays = {}
    for key, a in native["arrays"].items():
        if not isinstance(a, np.ndarray) or a.ndim != 1 or a.size % n:
            raise ValueError(f"Invalid native environment array {key}")
        arrays[key] = a.reshape(n, -1)[lanes].ravel().copy()
    world = dict(world, native=dict(native, num_envs=width, arrays=arrays))

    if games["environment_steps"] % 2 or state["legacy_environment_steps"] % 2:
        raise ValueError("Uneven environment step totals at rollout boundary")
    progress = dict(games, num_envs=width, environment_steps=games["environment_steps"] // 2)
    for key in ("serial", "initial_seed", "pool_generation", "first_actions", "first_policy_stats"):
        if games[key].shape[0] != n:
            raise ValueError(f"Invalid game progress environment count for {key}")
        progress[key] = games[key][lanes].clone()
    # A live game still refers to the pool entry chosen by its old lane ID.
    progress["initial_seed"] = reset_seed_for_offset(progress["initial_seed"], offset)
    if half:
        # Only rank totals exist for historical wins, outcomes and openings.
        # Attribute the entire ledger to the first child exactly once. Both
        # children retain their own ongoing game serials and future counters.
        progress.update(completed_games=0, total_game_moves=0, reasons={}, winners={},
                        first_action_counts={}, first_source_counts={})

    history = state["advantage_history"]
    data = {}
    for key, values in history["data"].items():
        if values.ndim < 2 or values.shape[1] != n:
            raise ValueError(f"Invalid advantage history environment count for {key}")
        data[key] = values[:, lanes].clone()
    return dict(state, contract=target_contract, world=world, games=progress,
                legacy_environment_steps=state["legacy_environment_steps"] // 2,
                seat_pending=_split_pending(state["seat_pending"], n, lanes),
                advantage_history=dict(history, data=data))
