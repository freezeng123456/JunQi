"""Shared CPU/GPU evaluation against a uniform-random opponent."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy as np
import torch

from junqi_core.rules import ShowMode
from junqi_rl.analysis.protocol import EvaluationCounts, merge_evaluations
from junqi_rl.input_contract import policy_input_contract

if TYPE_CHECKING:
    from junqi_rl.gpu_rollout import GpuRollout
    from junqi_rl.networks.junqi_net import JunqiNet


_GPU_ROLLOUT_CACHE: dict[tuple[int, int, int, bool, str], GpuRollout] = {}

# Persist these versions with new protocols/records. Unversioned historical
# records predate the integer weighted CDF; their seeded actions are not v2.
WEIGHTED_SAMPLING_VERSION = "seeded-int64-cdf-max38-u32.v2"
UNIFORM_SAMPLING_VERSION = "seeded-int32-counts-f32-u32.v1"
WEIGHTED_MASS_BITS = 38
WEIGHTED_MASS_SCALE = 1 << WEIGHTED_MASS_BITS
_MAX_EXACT_MASS_ACTIONS = (1 << 53) // WEIGHTED_MASS_SCALE


def _refresh_evaluation_belief(rollout, policy, belief_net, *, team, options):
    """Publish learned beliefs only for the evaluated policy's own observers."""
    from junqi_rl.belief.inference import refresh_beliefs_neural, guarded_refresh_beliefs_neural
    kwargs = dict(options or {})
    max_policy_kl = kwargs.pop('max_policy_kl', 0.0)
    min_entropy_ratio = kwargs.pop('min_entropy_ratio', .95)
    kwargs['observer_seats'] = tuple(seat for seat in range(4) if seat % 2 == team)
    if max_policy_kl:
        return guarded_refresh_beliefs_neural(rollout, belief_net, policy,
            max_policy_kl=max_policy_kl, min_entropy_ratio=min_entropy_ratio, **kwargs)
    return refresh_beliefs_neural(rollout, belief_net, **kwargs)


def _autocast_context(
    device: torch.device,
    dtype: torch.dtype | None,
):
    if device.type != "cuda" or dtype is None or dtype == torch.float32:
        return nullcontext()
    return torch.amp.autocast("cuda", dtype=dtype)


def _game_uniform(seeds: torch.Tensor, ply: int | torch.Tensor, stream: int = 0,
                  *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Counter-based per-game random variates, independent of batch scheduling."""
    x = (seeds.to(torch.int64) + (ply + 1) * 0x9E3779B9 + stream * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    uniform = (x.to(torch.float64) + 0.5) / 4294967296.0
    # The uniform opponent retains its exact historical float32 quantiles.
    # Weighted v2 uses all 32 counter bits and float64 threshold arithmetic.
    return uniform if dtype == torch.float64 else uniform.float().clamp_max(1 - 2**-24)


def _integer_weight_masses(weights, legal):
    """Quantize positive legal weights without deleting tiny support.

    Scale each row's largest weight to M=2**38, round, and give each positive
    input at least one integer unit. With K positive actions, the normalized
    distribution's total-variation error from quantization is <= K/M (ignoring
    float64 roundoff), <= 6.06e-8 for all 16641 board actions and usually much
    smaller because only legal positive actions count. Integer totals remain
    <= 2**53, so float64 represents every cumulative mass exactly. The finite
    32-bit midpoint RNG adds its own CDF resolution, at most 2**-33 per boundary.

    Callers must supply finite nonnegative weights and positive legal mass in
    every row; _policy_actions already checks this once per inference batch.
    """
    if weights.ndim != 2 or weights.shape != legal.shape:
        raise ValueError("weighted sampling requires matching [batch, actions] arrays")
    if not 0 < weights.shape[-1] <= _MAX_EXACT_MASS_ACTIONS:
        raise ValueError("action count exceeds the exact float64 integer-mass range")
    positive_weights = torch.where(legal, weights.to(torch.float64), 0.0)
    scaled = positive_weights / positive_weights.amax(dim=-1, keepdim=True) * WEIGHTED_MASS_SCALE
    return torch.where(positive_weights > 0, scaled.round().clamp_min(1), 0).to(torch.int64)


def _sample_weights(weights, legal, seeds, ply, stream=0):
    # CUDA floating cumsum raises under strict determinism. Integer cumsum is
    # deterministic on CPU/CUDA and requires no per-row host transfer or RNG.
    cumulative = _integer_weight_masses(weights, legal).cumsum(dim=-1)
    total = cumulative[:, -1:].to(torch.float64)
    threshold = _game_uniform(seeds, ply, stream, dtype=torch.float64).unsqueeze(-1) * total
    return (cumulative > threshold).to(torch.int32).argmax(dim=-1).to(torch.int32)


def _sample_uniform(legal, seeds, ply):
    # Counts are exact integers. CUDA floating cumsum is not supported by
    # torch's strict deterministic mode; no floating reduction is needed here.
    cumulative = legal.cumsum(dim=-1, dtype=torch.int32)
    threshold = _game_uniform(seeds, ply).unsqueeze(-1) * cumulative[:, -1:]
    return (cumulative > threshold).to(torch.int32).argmax(dim=-1).to(torch.int32)


class EvaluationPolicy:
    """Forward a frozen policy and return its log probabilities to the sampling device."""

    def __init__(self, policy, *, batch_width=None):
        self.policy = policy.eval()
        self.batch_width = batch_width
        self.physical_rows = 0
        self.device = next(policy.parameters()).device
        self.uses_global_summary = policy.uses_global_summary
        self.identity_encoding = policy.identity_encoding
        self.rows = 0

    def eval(self):
        self.policy.eval()
        return self

    def __call__(self, spatial, global_, legal, *, actions):
        count = len(spatial)
        width = self.batch_width or count
        if width < count:
            raise ValueError("Inference width cannot be smaller than the active batch")
        self.rows += count
        self.physical_rows += width
        if count < width:
            # Different GEMM shapes can straddle the same CDF boundary.
            # Repeat a valid row only for the forward pass. Never sample it.
            index = torch.arange(width, device=spatial.device).clamp_max_(count - 1)
            spatial, global_, legal, actions = (
                tensor.index_select(0, index) for tensor in (spatial, global_, legal, actions)
            )
        out = self.policy(spatial.to(self.device), global_.to(self.device),
                          legal.to(self.device), actions=actions.to(self.device))
        return {"log_probs": out["log_probs"][:count].to(spatial.device)}


def _policy_actions(policy, spatial, global_, legal, seeds, ply, greedy, stream=0):
    # Supplying actions prevents the forward path from sampling through the
    # process-global generator or replacing nonfinite logits with a fallback.
    # Read the distribution in greedy mode too: act_greedy returns an argmax
    # without exposing whether its logits were finite.
    placeholder = legal.long().argmax(dim=-1)
    output = policy(spatial, global_, legal, actions=placeholder)
    log_probs = output["log_probs"].float()
    if log_probs.shape != legal.shape:
        raise ValueError("Evaluation policy distribution must match the legal mask")
    weights = torch.where(legal, log_probs.exp(), 0.0)
    mass = weights.sum(dim=-1)
    valid = (legal.any(dim=-1)
             & (torch.isfinite(log_probs) | ~legal).all(dim=-1)
             & torch.isfinite(mass) & (mass > 0))
    # One scalar check per batch, including empty masks and zero/overflowed
    # mass. Illegal actions may normally carry -inf log-probabilities.
    if not bool(valid.all()):
        raise ValueError("Invalid evaluation policy distribution: every row requires "
                         "legal actions, finite legal log-probabilities, and positive "
                         "finite probability mass")
    if greedy:
        return log_probs.masked_fill(~legal, -torch.inf).argmax(dim=-1).to(torch.int32)
    return _sample_weights(weights, legal, seeds, ply, stream)


def _setup_hashes(rollout, batch_size):
    import hashlib
    host = rollout.state.copy_to_host()
    types = np.asarray(host["piece_type_arr"], dtype=np.int8).reshape(batch_size, 120)
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in types]


def _active_policy_actions(
    first_policy, second_policy, *, first_team, active, acting, spatial, global_,
    legal, seeds, plies, greedy,
):
    """Evaluate exactly one policy per live lane, using each game's own clock."""
    device = acting.device
    actions = torch.zeros_like(acting, dtype=torch.int32)
    teams = acting.cpu().numpy() & 1
    for team, policy, stream in ((first_team, first_policy, 1), (1 - first_team, second_policy, 2)):
        lanes = np.flatnonzero(active & (teams == team))
        if not len(lanes):
            continue
        index = torch.as_tensor(lanes, device=device)
        masks = legal.index_select(0, index)
        game_seeds = seeds.index_select(0, index)
        game_plies = plies.index_select(0, index)
        if policy is None:
            chosen = _sample_uniform(masks, game_seeds, game_plies)
        else:
            chosen = _policy_actions(
                policy, spatial.index_select(0, index), global_.index_select(0, index),
                masks, game_seeds, game_plies, greedy, stream=stream,
            )
        actions.index_copy_(0, index, chosen)
    return actions


def _evaluation_rollout(factory, batch_size, device, max_moves, inputs):
    device_id = device.index or 0
    kwargs = dict(num_envs=batch_size, show_mode=ShowMode.DARK, device_id=device_id,
                  max_num_moves=max_moves, **inputs.observation_kwargs())
    if factory is not None:
        return factory(**kwargs)
    from junqi_rl.gpu_rollout import GpuRollout
    key = (batch_size, device_id, max_moves, inputs.include_global, inputs.identity_encoding)
    if key not in _GPU_ROLLOUT_CACHE:
        _GPU_ROLLOUT_CACHE[key] = GpuRollout(**kwargs)
    return _GPU_ROLLOUT_CACHE[key]


def _draw_reasons(rollout, max_moves, lanes):
    if not len(lanes):
        return {}
    if hasattr(rollout, "move_counter_torch"):
        moves = rollout.move_counter_torch().cpu().numpy()
        since = rollout.moves_since_last_combat_torch().cpu().numpy()
    else:
        host = rollout.state.copy_to_host()
        moves = np.asarray(host["move_counter"]).reshape(-1)
        since = np.asarray(host["moves_since_last_combat"]).reshape(-1)
    return {i: ("total_move_limit" if moves[i] >= max_moves else
                "no_combat_limit" if since[i] >= 200 else "draw") for i in lanes}


@torch.no_grad()
def _evaluate_gpu_games(
    first_policy, second_policy, *, num_envs, num_games, device, seed,
    max_moves, autocast_dtype, first_team, greedy, prefix, game_records, setup_seed,
    belief_net=None, belief_refresh_steps=128, belief_options=None, setup_factory=None,
    rolling=False, rollout_factory=None,
):
    """Evaluate exact game IDs, optionally refilling completed facts-only lanes.

    Fixed waves keep legacy full-batch inference and trace hooks. With rolling
    enabled the setup, policy RNG and step limit follow the game, never the lane.
    The injectable board backend is also used for local CPU parity benchmarks.
    """
    if first_team not in (0, 1):
        raise ValueError("team must be 0 or 1")
    if num_games <= 0 or num_envs <= 0 or max_moves <= 0:
        raise ValueError("num_games, num_envs and max_moves must be positive")
    if belief_refresh_steps <= 0:
        raise ValueError("belief_refresh_steps must be positive")
    dev = torch.device(device)
    first_policy.eval()
    if second_policy is not None:
        second_policy.eval()
    inputs = policy_input_contract(first_policy, *(() if second_policy is None else (second_policy,)))
    if inputs.identity_encoding == "known_only" and belief_net is not None:
        raise ValueError("known_only does not publish legacy belief probabilities")
    if rolling and inputs.identity_encoding != "known_only":
        raise ValueError("rolling evaluation requires known_only policies")
    wins = losses = draws = completed_moves = total_work = 0
    setup_base = seed if setup_seed is None else setup_seed
    next_id = 0
    while next_id < num_games:
        batch_size = min(num_envs, num_games - next_id)
        rollout = _evaluation_rollout(rollout_factory, batch_size, dev, max_moves, inputs)
        backend = "gpu" if rollout_factory is None else getattr(rollout, "backend", dev.type)
        ids = np.arange(next_id, next_id + batch_size)
        if setup_factory is None:
            rollout.reset(seed_base=setup_base + next_id)
        else:
            rollout.reset(seed_base=setup_base + next_id,
                          setups=[setup_factory(int(i), first_team) for i in ids])
        hashes = _setup_hashes(rollout, batch_size) if game_records is not None else None
        seeds = torch.arange(seed + next_id, seed + next_id + batch_size, device=dev)
        next_id += batch_size
        active = np.ones(batch_size, dtype=bool)
        game_moves = np.zeros(batch_size, dtype=np.int64)
        wave_records = {}
        ply = 0
        while active.any():
            if belief_net is not None and ply % belief_refresh_steps == 0:
                _refresh_evaluation_belief(rollout, first_policy, belief_net,
                    team=first_team, options=belief_options)
            active_t = torch.as_tensor(active, device=dev)
            acting = torch.where(active_t, rollout.turn_torch(), 0).to(torch.int8)
            spatial, global_ = rollout.build_acting_seat_observation_torch(acting)
            legal = rollout.legal_mask_canonical_torch_device(acting)
            with _autocast_context(dev, autocast_dtype):
                if rolling:
                    actions = _active_policy_actions(
                        first_policy, second_policy, first_team=first_team, active=active,
                        acting=acting, spatial=spatial, global_=global_, legal=legal,
                        seeds=seeds, plies=torch.as_tensor(game_moves, device=dev), greedy=greedy,
                    )
                else:
                    # Preserve the original input shape for fixed-wave trace capture.
                    legal = legal.clone()
                    legal[~active_t, 0] = True
                    first = _policy_actions(first_policy, spatial, global_, legal,
                                            seeds, ply, greedy, stream=1)
                    if second_policy is None:
                        second = _sample_uniform(legal, seeds, ply)
                    else:
                        second = _policy_actions(second_policy, spatial, global_, legal,
                                                 seeds, ply, greedy, stream=2)
                    actions = torch.where((acting.long() & 1) == first_team, first, second)
            result = rollout.step_device_torch(actions, acting)
            rollout.update_beliefs_device(result, acting)
            game_moves += active
            ply += 1
            total_work += int(active.sum())
            term = result["terminated"].cpu().numpy().astype(bool)
            finished = np.flatnonzero(active & (term | (game_moves >= max_moves)))
            if not len(finished):
                continue
            winner = result["winner_team"].cpu().numpy()
            is_draw = result["draw"].cpu().numpy().astype(bool)
            draw_reasons = (_draw_reasons(rollout, max_moves, finished[is_draw[finished]])
                            if game_records is not None else {})
            for i in finished:
                if not term[i]:
                    outcome = "ongoing"
                elif is_draw[i]:
                    draws += 1
                    outcome = "draw"
                elif winner[i] == first_team:
                    wins += 1
                    outcome = "win"
                else:
                    losses += 1
                    outcome = "loss"
                if term[i]:
                    completed_moves += int(game_moves[i])
                if game_records is not None:
                    game_id = int(ids[i])
                    reason = "evaluation_step_cap" if not term[i] else draw_reasons.get(i, "team_victory")
                    wave_records[game_id] = {
                        "game_id": game_id, "setup_seed": setup_base + game_id,
                        "random_seed": seed + game_id, "setup_sha256": hashes[i],
                        "setup_source": "explicit_agent_setups" if setup_factory else "uniform_seeded_game",
                        "scenario_pair_id": game_id, "first_team": first_team,
                        "opponent": "random" if second_policy is None else "policy",
                        "outcome": outcome, "moves": int(game_moves[i]),
                        "termination_reason": reason, "backend": backend,
                        "policy_action_sampling": "argmax.v1" if greedy else WEIGHTED_SAMPLING_VERSION,
                        "opponent_action_sampling": (UNIFORM_SAMPLING_VERSION if second_policy is None
                                                      else "argmax.v1" if greedy else WEIGHTED_SAMPLING_VERSION),
                        "first_policy_neural_belief": belief_net is not None,
                        "belief_refresh_steps": belief_refresh_steps if belief_net is not None else None,
                    }
            active[finished] = False
            if rolling and next_id < num_games:
                lanes = finished[:num_games - next_id]
                new_ids = np.arange(next_id, next_id + len(lanes))
                setups = (None if setup_factory is None else
                          [setup_factory(int(i), first_team) for i in new_ids])
                rollout.reset_evaluation_lanes(lanes, seed_base=setup_base + next_id, setups=setups)
                if hashes is not None:
                    new_hashes = _setup_hashes(rollout, batch_size)
                    for i in lanes:
                        hashes[i] = new_hashes[i]
                ids[lanes] = new_ids
                seeds = torch.as_tensor(seed + ids, device=dev)
                game_moves[lanes] = 0
                active[lanes] = True
                next_id += len(lanes)
        if game_records is not None:
            game_records.extend(wave_records[i] for i in sorted(wave_records))
    completed = wins + losses + draws
    metrics = EvaluationCounts(wins, losses, draws, num_games - completed).as_metrics(prefix=prefix)
    metrics.update({
        f"{prefix}/neural_belief_enabled": float(belief_net is not None),
        f"{prefix}/belief_refresh_steps": float(belief_refresh_steps if belief_net is not None else 0),
        f"{prefix}/avg_game_len": completed_moves / max(1, completed),
        f"{prefix}/avg_game_len_all": total_work / num_games,
        f"{prefix}/environment_moves": float(total_work),
        f"{prefix}/num_envs": float(min(num_envs, num_games)),
        f"{prefix}/{'trained_team' if prefix == 'eval' else 'first_team'}": float(first_team),
    })
    return metrics


@torch.no_grad()
def evaluate_vs_random_gpu(
    policy: JunqiNet, *, num_envs: int = 64, num_games: int = 128,
    device: str | torch.device = "cuda", seed: int = 0, max_moves: int = 4000,
    autocast_dtype: torch.dtype | None = None, trained_team: int = 0,
    greedy: bool = True, game_records: list[dict] | None = None,
    setup_seed: int | None = None,
    belief_net=None, belief_refresh_steps: int = 128, belief_options: dict | None = None,
) -> dict[str, float]:
    """Evaluate fixed game IDs; optional records include every requested game."""
    return _evaluate_gpu_games(
        policy, None, num_envs=num_envs, num_games=num_games, device=device,
        seed=seed, max_moves=max_moves, autocast_dtype=autocast_dtype,
        first_team=trained_team, greedy=greedy, prefix="eval", game_records=game_records, setup_seed=setup_seed,
        belief_net=belief_net, belief_refresh_steps=belief_refresh_steps, belief_options=belief_options,
    )


@torch.no_grad()
def evaluate_vs_random_cpu(
    policy: JunqiNet,
    *,
    num_envs: int = 16,
    num_games: int = 32,
    device: str | torch.device = "cpu",
    seed: int = 0,
    max_moves: int = 4000,
    trained_team: int = 0,
    greedy: bool = True,
    game_records: list[dict] | None = None,
    setup_seed: int | None = None,
) -> dict[str, float]:
    """Evaluate one policy team with the authoritative CPU environment."""

    from junqi_core.rules import Seat
    from junqi_rl.action_lut import build_legal_mask_batch
    from junqi_rl.env import VectorJunqiEnv, unrotate_compact_action_id

    if trained_team not in (0, 1):
        raise ValueError(f"trained_team must be 0 or 1, got {trained_team}")
    if num_games <= 0 or num_envs <= 0 or max_moves <= 0:
        raise ValueError("num_games, num_envs and max_moves must be positive")

    dev = torch.device(device)
    policy.eval()
    batch_size = min(num_envs, num_games)
    inputs = policy_input_contract(policy)
    env = VectorJunqiEnv(num_envs=batch_size, max_num_moves=max_moves, show_mode=ShowMode.DARK,
                        **inputs.observation_kwargs())
    setup_base = seed if setup_seed is None else setup_seed
    obs_spatial, obs_global = env.reset(seed_base=setup_base)
    game_ids = np.arange(batch_size)
    import hashlib
    hashes = [hashlib.sha256(e.state.piece_type_arr.tobytes()).hexdigest() for e in env.envs]
    rngs = [np.random.default_rng(seed + i) for i in range(batch_size)]
    next_game_id = batch_size
    active = np.ones(batch_size, dtype=bool)
    game_moves = np.zeros(batch_size, dtype=np.int32)
    wins = losses = draws = total_games = total_moves = 0
    env_indices = np.arange(batch_size)

    while total_games < num_games:
        current_seats = env.current_seats()
        acting_idx = np.asarray(
            [seat.value for seat in current_seats],
            dtype=np.int64,
        )
        acting_spatial = obs_spatial[env_indices, acting_idx]
        acting_global = obs_global[env_indices, acting_idx]
        legal_mask = build_legal_mask_batch(env, current_seats)
        world_actions = np.zeros(batch_size, dtype=np.int32)

        for env_idx, seat in enumerate(current_seats):
            if env.done[env_idx]:
                continue
            legal_world = env.envs[env_idx].legal_action_ids(seat)
            if len(legal_world) == 0:
                continue
            if (seat.value & 1) == trained_team:
                spatial_t = torch.from_numpy(
                    acting_spatial[env_idx : env_idx + 1]
                ).to(dev)
                global_t = torch.from_numpy(
                    acting_global[env_idx : env_idx + 1]
                ).to(dev)
                mask_t = torch.from_numpy(
                    legal_mask[env_idx : env_idx + 1]
                ).to(dev)
                action = _policy_actions(
                    policy, spatial_t, global_t, mask_t,
                    torch.tensor([seed + int(game_ids[env_idx])], device=dev),
                    int(game_moves[env_idx]), greedy, stream=1,
                )
                world_actions[env_idx] = unrotate_compact_action_id(
                    int(action[0].cpu()),
                    seat,
                )
            else:
                world_actions[env_idx] = int(rngs[env_idx].choice(legal_world))

        obs_spatial, obs_global, rewards, done, _ = env.step(world_actions)
        game_moves += active

        for env_idx, finished in enumerate(done):
            if not finished or not active[env_idx]:
                continue
            team_zero_reward = float(rewards[env_idx, Seat.SOUTH.value])
            trained_reward = (
                team_zero_reward
                if trained_team == 0
                else -team_zero_reward
            )
            if trained_reward > 0:
                wins += 1
            elif trained_reward < 0:
                losses += 1
            else:
                draws += 1
            total_games += 1
            total_moves += int(game_moves[env_idx])
            if game_records is not None:
                state = env.envs[env_idx].state
                reason = "team_victory"
                if state.draw:
                    reason = ("total_move_limit" if state.move_counter >= max_moves
                              else "no_combat_limit" if state.moves_since_last_combat >= 200
                              else "draw")
                gid = int(game_ids[env_idx])
                game_records.append({
                    "game_id": gid, "setup_seed": setup_base + gid,
                    "random_seed": seed + gid, "setup_sha256": hashes[env_idx],
                    "setup_source": "uniform_seeded_game", "first_team": trained_team,
                    "opponent": "random", "outcome": "win" if trained_reward > 0
                    else "loss" if trained_reward < 0 else "draw",
                    "moves": int(game_moves[env_idx]), "termination_reason": reason,
                    "backend": "cpu",
                    "policy_action_sampling": "argmax.v1" if greedy else WEIGHTED_SAMPLING_VERSION,
                    "opponent_action_sampling": "numpy-pcg64-choice.v1",
                })
            game_moves[env_idx] = 0
            if next_game_id >= num_games:
                active[env_idx] = False
                continue
            env.envs[env_idx].reset(seed=setup_base + next_game_id)
            game_ids[env_idx] = next_game_id
            hashes[env_idx] = hashlib.sha256(env.envs[env_idx].state.piece_type_arr.tobytes()).hexdigest()
            rngs[env_idx] = np.random.default_rng(seed + next_game_id)
            next_game_id += 1
            env._done[env_idx] = False
            env._fill_all_obs()
            obs_spatial = env.obs_spatial
            obs_global = env.obs_global

    completed = max(1, total_games)
    metrics = EvaluationCounts(
        wins=wins,
        losses=losses,
        draws=draws,
    ).as_metrics()
    metrics.update(
        {
            "eval/avg_game_len": total_moves / completed,
            "eval/avg_game_len_all": total_moves / completed,
            "eval/trained_team": float(trained_team),
        }
    )
    return metrics


def evaluate_paired_vs_random(
    policy: JunqiNet,
    *,
    num_games: int,
    num_envs: int,
    use_gpu: bool,
    device: str | torch.device,
    seed: int,
    max_moves: int,
    autocast_dtype: torch.dtype | None = None,
    greedy: bool = True,
    game_records: list[dict] | None = None,
    setup_seed: int | None = None,
    belief_net=None, belief_refresh_steps: int = 128, belief_options: dict | None = None,
) -> dict[str, float]:
    """Evaluate both team assignments on paired seeds and merge exact counts."""

    if num_games <= 0 or num_envs <= 0 or max_moves <= 0:
        raise ValueError("num_games, num_envs and max_moves must be positive")
    if belief_net is not None and not use_gpu:
        raise ValueError("Learned-belief evaluation requires the GPU publication backend")
    team_zero_games = (num_games + 1) // 2
    team_one_games = num_games - team_zero_games
    evaluator = evaluate_vs_random_gpu if use_gpu else evaluate_vs_random_cpu

    def evaluate_team(team: int, games: int) -> dict[str, float]:
        kwargs = {
            "policy": policy,
            "num_envs": min(num_envs, games) if use_gpu else min(num_envs, 16, games),
            "num_games": games,
            "device": device,
            "seed": seed,
            "max_moves": max_moves,
            "trained_team": team,
            "greedy": greedy,
            "game_records": game_records,
            "setup_seed": setup_seed,
        }
        if use_gpu:
            kwargs["autocast_dtype"] = autocast_dtype
            if belief_net is not None:
                kwargs.update(belief_net=belief_net, belief_refresh_steps=belief_refresh_steps,
                              belief_options=belief_options)
        return evaluator(**kwargs)

    shards = [evaluate_team(0, team_zero_games)]
    if team_one_games:
        shards.append(evaluate_team(1, team_one_games))
    metrics = merge_evaluations(*shards)
    metrics['eval/neural_belief_enabled'] = float(belief_net is not None)
    metrics['eval/belief_refresh_steps'] = float(belief_refresh_steps if belief_net is not None else 0)
    return metrics


__all__ = [
    "evaluate_paired_vs_random",
    "evaluate_vs_random_cpu",
    "evaluate_vs_random_gpu",
]

@torch.no_grad()
def evaluate_head_to_head_gpu(
    first_policy: JunqiNet, second_policy: JunqiNet, *,
    num_envs: int = 64, num_games: int = 128, device: str | torch.device = "cuda",
    seed: int = 0, max_moves: int = 4000, autocast_dtype: torch.dtype | None = None,
    first_team: int = 0, greedy: bool = True, game_records: list[dict] | None = None,
    setup_seed: int | None = None,
    belief_net=None, belief_refresh_steps: int = 128, belief_options: dict | None = None,
    setup_factory=None, rolling: bool = False, rollout_factory=None,
) -> dict[str, float]:
    """Evaluate fixed seeded games, from first_policy's point of view."""
    return _evaluate_gpu_games(
        first_policy, second_policy, num_envs=num_envs, num_games=num_games,
        device=device, seed=seed, max_moves=max_moves, autocast_dtype=autocast_dtype,
        first_team=first_team, greedy=greedy, prefix="h2h", game_records=game_records, setup_seed=setup_seed,
        belief_net=belief_net, belief_refresh_steps=belief_refresh_steps, belief_options=belief_options,
        setup_factory=setup_factory, rolling=rolling, rollout_factory=rollout_factory,
    )


def evaluate_paired_head_to_head(
    first_policy: "JunqiNet",
    second_policy: "JunqiNet",
    *,
    num_games: int,
    num_envs: int,
    device: str | torch.device,
    seed: int,
    max_moves: int,
    autocast_dtype: torch.dtype | None = None,
    greedy: bool = True,
    game_records: list[dict] | None = None,
    setup_seed: int | None = None,
    belief_net=None, belief_refresh_steps: int = 128, belief_options: dict | None = None,
    setup_factory=None, rolling: bool = False, rollout_factory=None,
) -> dict[str, float]:
    """Both team assignments on paired seeds; metrics from first_policy."""

    if num_games <= 0 or num_envs <= 0 or max_moves <= 0:
        raise ValueError("num_games, num_envs and max_moves must be positive")
    team_zero_games = (num_games + 1) // 2
    team_one_games = num_games - team_zero_games
    shards = [
        evaluate_head_to_head_gpu(
            first_policy,
            second_policy,
            num_envs=num_envs,
            num_games=team_zero_games,
            device=device,
            seed=seed,
            max_moves=max_moves,
            autocast_dtype=autocast_dtype,
            first_team=0,
            greedy=greedy, game_records=game_records, setup_seed=setup_seed,
            belief_net=belief_net, belief_refresh_steps=belief_refresh_steps, belief_options=belief_options,
            setup_factory=setup_factory, rolling=rolling, rollout_factory=rollout_factory,
        )
    ]
    if team_one_games > 0:
        shards.append(
            evaluate_head_to_head_gpu(
                first_policy,
                second_policy,
                num_envs=num_envs,
                num_games=team_one_games,
                device=device,
                seed=seed,
                max_moves=max_moves,
                autocast_dtype=autocast_dtype,
                first_team=1,
                greedy=greedy, game_records=game_records, setup_seed=setup_seed,
                belief_net=belief_net, belief_refresh_steps=belief_refresh_steps, belief_options=belief_options,
                setup_factory=setup_factory, rolling=rolling, rollout_factory=rollout_factory,
            )
        )
    metrics = merge_evaluations(*shards, prefix="h2h")
    metrics['h2h/neural_belief_enabled'] = float(belief_net is not None)
    metrics['h2h/belief_refresh_steps'] = float(belief_refresh_steps if belief_net is not None else 0)
    return metrics
