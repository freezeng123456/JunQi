#!/usr/bin/env python3
"""scripts/train.py — PPO training entry point for 四国军棋.

Usage
-----
# Current V100 facts baseline, measured in completed games:
python scripts/train.py

# Override fields via YAML config:
python scripts/train.py --config configs/small.yaml

# Override individual fields on CLI:
python scripts/train.py --num_envs 64 --steps_per_env 256 --save_dir exps/run01

# Resume from checkpoint:
python scripts/train.py --resume exps/run01/ckpt_0010.pt --save_dir exps/run01

Config hierarchy (later sources override earlier):
    dataclass defaults → inherited YAML parent(s) → YAML file → CLI flags
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
import random
import signal
import sys

# Ensure the project root is on sys.path (needed when invoked as
# ``python3 scripts/train.py`` — Python adds ``scripts/`` not the CWD).
# Also ensure ``junqi_rl/`` itself is on sys.path so the compiled
# ``junqi_cuda`` extension (installed by build_cuda.py to junqi_rl/junqi_cuda*.so)
# is importable as a top-level module — the convention used throughout the
# codebase. Without this, GPU-rollout paths silently fall back to "junqi_cuda
# import failed" and ``GpuRollout`` raises at construction time.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_JUNQI_RL_PKG = os.path.join(_PROJECT_ROOT, "junqi_rl")
for _p in (_PROJECT_ROOT, _JUNQI_RL_PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import yaml


# ---------------------------------------------------------------------------
# DDP helpers (no-ops in single-process mode)
# ---------------------------------------------------------------------------


def _ddp_world() -> tuple[int, int, int]:
    """Return (world_size, global_rank, local_rank) consulting torchrun env vars.

    Single-process when ``WORLD_SIZE`` env var is missing or 1; in that case
    returns ``(1, 0, 0)`` and we never touch ``torch.distributed``.
    """
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if ws <= 1:
        return 1, 0, 0
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    return ws, rank, local_rank


def _init_distributed(cfg: "TrainConfig") -> tuple[int, int, int]:
    """Init NCCL process group and bind this rank to its local CUDA device.

    Mutates ``cfg`` so downstream code (env seed, save_dir, device) sees
    rank-aware values:

    * ``cfg.device`` is set to ``cuda:<local_rank>``
    * ``cfg.env.seed`` follows the logical setup bank. Each worker offsets
      the reset hash by its own starting lane inside that bank.
    * ``cfg.seed`` similarly offset for per-rank RNG reproducibility

    No-op for single-process runs.
    """
    world_size, global_rank, local_rank = _ddp_world()
    if world_size <= 1:
        return 1, 0, 0
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        cfg.device = f"cuda:{local_rank}"
    else:
        cfg.device = "cpu"
    cfg.env.seed += (global_rank // setup_group_size(cfg)) * 10_000
    cfg.seed = cfg.seed + global_rank * 10_000
    return world_size, global_rank, local_rank


def _cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        try:
            dist.barrier()
        except Exception:
            pass
        dist.destroy_process_group()


from junqi_rl.analysis.random_eval import (
    evaluate_paired_vs_random,
    evaluate_paired_head_to_head,
    evaluate_vs_random_cpu as evaluate_vs_random,
    evaluate_vs_random_gpu,
)
from junqi_rl.analysis.protocol import completed_evaluation_score
from junqi_rl.env import VectorJunqiEnv
from junqi_rl.networks.arrangement_net import (
    ArrangementNet, ArrangementNetConfig,
)
from junqi_rl.networks.junqi_net import JunqiNet, JunqiNetConfig
from junqi_rl.arrangement.buffer import ArrangementBuffer
from junqi_rl.training.ataraxos_contract import setup_group_size
from junqi_rl.training.game_progress import reset_seed_for_offset, global_game_id
from junqi_rl.training.setup_pair import SetupPair
from junqi_rl.training import (
    PPOConfig,
    PPOTrainer,
    RolloutBuffer,
    RolloutBufferGPU,
    collect_rollout,
    collect_rollout_gpu,
    collect_rollout_gpu_v2,
)
from junqi_rl.training.arr_ppo import (
    ArrangementPPOConfig, ArrangementPPOTrainer,
)
from junqi_rl.training.checkpoint import (
    load_evaluation_policy,
    save_checkpoint,
    update_checkpoint_alias,
)
from junqi_rl.training.config import (
    ArrangementTrainConfig,
    BeliefTrainConfig,
    EnvConfig,
    RolloutTrainConfig,
    TrainConfig,
    _dataclass_to_dict,
    _dict_to_dataclass,
    _nested_update,
    load_config,
)
from junqi_rl.training.logger import MultiCounter, TrainingLogger
from junqi_rl.training.rollout_gpu import observation_storage_dtype

__all__ = [
    "ArrangementNetConfig",
    "ArrangementPPOConfig",
    "ArrangementTrainConfig",
    "BeliefTrainConfig",
    "EnvConfig",
    "JunqiNetConfig",
    "PPOConfig",
    "RolloutTrainConfig",
    "TrainConfig",
    "_dataclass_to_dict",
    "_dict_to_dataclass",
    "_nested_update",
    "build_parser",
    "evaluate_vs_random",
    "evaluate_vs_random_gpu",
    "load_config",
    "save_checkpoint",
    "train",
]


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train 四国军棋 AI with PPO",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default=os.path.join(_PROJECT_ROOT, "configs", "v100_facts_games.yaml"),
        help="YAML profile; defaults to the V100 facts completed-game run. "
             "Historical configurations require an explicit path.",
    )
    parser.add_argument(
        "--resume",
        "--resume_cli",
        dest="resume_cli",
        default="",
        help="Checkpoint to resume from",
    )
    # Flat overrides — common fields
    parser.add_argument("--fork_reference_export", default=None,
                        help="Baseline weights beside game_progress.jsonl, fresh marginal and optimizers")
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--steps_per_env", type=int, default=None)
    parser.add_argument("--use_gpu_rollout", action="store_true", default=None,
                        help="Use GpuRollout (all-GPU game logic) instead of VectorJunqiEnv")
    parser.add_argument("--total_rollouts", type=int, default=None)
    parser.add_argument("--target_completed_games", type=int, default=None)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use_wandb", action="store_true", default=None)
    parser.add_argument("--wandb_project", default=None)
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=None)
    parser.add_argument(
        "--set",
        "--extra",
        dest="extra",
        nargs="*",
        metavar="KEY=VALUE",
        help="Nested overrides, e.g. ppo__clip_range=0.2",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate and print the resolved config without training",
    )
    return parser


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def train(cfg: TrainConfig) -> None:
    """Full PPO training loop."""
    # ---- Distributed init (no-op if WORLD_SIZE<=1) ----
    # Done first so cfg.device / cfg.seed / cfg.env.seed are rank-aware before
    # anything else uses them (RNG, logger, model construction, env seeding).
    world_size, global_rank, _local_rank = _init_distributed(cfg)
    is_rank0 = global_rank == 0
    is_distributed = world_size > 1
    distributed_reference = is_distributed and cfg.ppo.train_chunk_size > 0
    if (distributed_reference or cfg.reference_profile) and cfg.distributed_world_size != world_size:
        raise ValueError(f"Configured world size {cfg.distributed_world_size}, launcher provided {world_size}")
    if cfg.target_completed_games and is_distributed and not distributed_reference:
        raise ValueError("Completed-game distributed runs require the reference chunk learner")
    if distributed_reference and (not cfg.target_completed_games or cfg.opening.enabled or cfg.eval_enabled
            or cfg.belief.enabled or cfg.random_opponent or not cfg.arr.enabled
            or cfg.ppo.minibatch_group != 'timestep' or cfg.ppo.advantage_history_steps <= 0
            or cfg.ppo.return_perspective != 'same_seat' or cfg.ppo.value_sample_scope != 'policy'
            or cfg.ppo.advantage_normalization != 'raw' or not cfg.arr.ppo.train_chunk_size):
        raise ValueError("Distributed reference requires same-seat counted self-play with setup, global history, raw filtered rows, and offline evaluation")
    from junqi_rl.training import distributed_reference as distributed

    bank_workers = setup_group_size(cfg)
    first_lane = (global_rank % bank_workers) * cfg.env.num_envs
    reset_seed = reset_seed_for_offset(cfg.env.seed, first_lane)

    # ``compact_history`` is process-local: every DDP rank owns a distinct
    # GpuRollout, CUDA device, history allocation, and minibatch reconstruction
    # stream.  No history tensor is shared or reduced across ranks; DDP only
    # synchronises the gradients produced from each rank's reconstructed
    # minibatches.  Keeping the optimized storage path enabled is important for
    # large H20 rollouts, where ``full_obs`` would consume most of each GPU.

    # ---- Reproducibility ----
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.torch_deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    # ---- Directories ----
    # All ranks may need to read save_dir (e.g. for resume), but only rank 0
    # writes — so create on rank 0 and barrier the others.
    if is_rank0:
        os.makedirs(cfg.save_dir, exist_ok=True)
    if is_distributed:
        dist.barrier()
    log_dir = os.path.join(cfg.save_dir, "logs")

    # ---- Tee stdout/stderr to train.log so user can always tail the file ----
    # Under DDP each rank gets its own log file (train.log on rank 0,
    # train_rank{N}.log on others) so tracebacks never get scrambled and
    # rank 0's output stays clean for monitoring.
    _log_basename = "train.log" if is_rank0 else f"train_rank{global_rank}.log"
    _log_path = os.path.join(cfg.save_dir, _log_basename)
    _log_file = open(_log_path, "a", buffering=1)  # line-buffered

    class _Tee:
        """Write to both the original stream and the log file."""
        def __init__(self, stream):
            self._stream = stream
            self._file = _log_file
        def write(self, msg):
            self._stream.write(msg)
            self._file.write(msg)
        def flush(self):
            self._stream.flush()
            self._file.flush()

    sys.stdout = _Tee(sys.stdout)  # type: ignore[assignment]
    sys.stderr = _Tee(sys.stderr)  # type: ignore[assignment]

    # ---- Dump config (rank 0 only) ----
    # Write the runtime-resolved cfg to a SEPARATE file (not the source
    # cfg.yaml) so human-authored comments and structure in the source
    # are preserved across re-runs. ``cfg.yaml`` is the input; the
    # post-merge runtime view goes into ``cfg.runtime.yaml`` for audit.
    cfg_path = os.path.join(cfg.save_dir, "cfg.runtime.yaml")
    if is_rank0:
        with open(cfg_path, "w") as f:
            yaml.safe_dump(_dataclass_to_dict(cfg), f, default_flow_style=False)
        print(f"[train] Runtime config saved to {cfg_path}")
        if is_distributed:
            print(f"[train] DDP world_size={world_size} backend="
                  f"{dist.get_backend() if dist.is_initialized() else 'n/a'}")
        print(f"[train] device={cfg.device}  num_envs={cfg.env.num_envs}  "
              f"steps_per_env={cfg.env.steps_per_env}")
    else:
        print(f"[train rank{global_rank}] device={cfg.device} "
              f"seed={cfg.seed} env.seed={cfg.env.seed}")

    # ---- Device ----
    device = torch.device(cfg.device)
    if device.type == "cuda":
        gpu_idx = device.index if device.index is not None else 0
        torch.cuda.set_device(gpu_idx)
        if is_rank0:
            print(f"[train] GPU: {torch.cuda.get_device_name(gpu_idx)}")

    # ---- Model ----
    policy = JunqiNet(cfg.net)
    if cfg.init_policy:
        initial = load_evaluation_policy(cfg.init_policy, device="cpu", net_config=cfg.net)
        policy.load_state_dict(initial.state_dict(), strict=True)
        del initial
        if is_rank0:
            print(f"[train] Initial policy loaded; optimizer and rollout counters start fresh: {cfg.init_policy}")
    n_params = sum(p.numel() for p in policy.parameters())
    if is_rank0:
        print(f"[train] JunqiNet parameters: {n_params:,}")
        if not cfg.resume and not cfg.fork_reference_export:
            import hashlib
            digest = hashlib.sha256()
            for name, tensor in sorted(policy.state_dict().items()):
                digest.update(name.encode())
                digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            with open(os.path.join(cfg.save_dir, "policy_initialization.json"), "w") as out:
                json.dump(dict(parameter_sha256=digest.hexdigest(), init_policy=cfg.init_policy,
                    resume=cfg.resume, seed=cfg.seed, completed_games=0), out, indent=2)

    # ---- Trainer (handles optimiser and AMP) ----
    trainer = PPOTrainer(policy, cfg.ppo, device=device)

    # F-3: print the lr schedule trajectory at start so any 'lr touches floor
    # at rollout K of N' bug is visible from the very first second of training.
    # See exps/v35_ddp_combat_memory/launch.log.v35_buggy: there lr hit floor
    # at rollout 124 of 1500, silently freezing 92% of the training plan.
    if is_rank0:
        from junqi_rl.training.ppo import power_schedule as _pwsched
        unit = cfg.ppo.lr_schedule_unit
        # Probe a few representative steps depending on the unit.
        if unit == "rollout":
            probes = [0, 10, 50, 100, 500, 1000, 1500]
            unit_name = "R"
        else:
            # Per-grad-step: the actual count per rollout depends on
            # adv_filt_rate, num_envs, minibatch_size, world_size — we can't
            # know it exactly here; assume a typical 50-200 mb/rollout.
            probes = [0, 100, 1000, 5000, 10_000, 50_000, 200_000]
            unit_name = "step"
        lrs = [
            _pwsched(cfg.ppo.lr_coef, s, cfg.ppo.lr_decay,
                     cfg.ppo.lr_ceil, cfg.ppo.lr_floor)
            for s in probes
        ]
        floor_hit = next(
            (s for s, lr in zip(probes, lrs) if lr <= cfg.ppo.lr_floor + 1e-12),
            None,
        )
        sched = "  ".join(f"{u}={s}:{lr:.2e}" for u, s, lr in zip([unit_name] * len(probes), probes, lrs))
        print(f"[train] lr schedule (unit={unit}, decay={cfg.ppo.lr_decay}, "
              f"ceil={cfg.ppo.lr_ceil:.1e}, floor={cfg.ppo.lr_floor:.1e}):")
        print(f"[train]   {sched}")
        from junqi_rl.training.ppo import magnet_alpha as _magalpha
        mag_unit = cfg.ppo.temperature_schedule_unit
        mag_probes = [1, 2, 25, 100, 900, 3000]
        if mag_unit == "rollout":
            mag_vals = [
                _magalpha(
                    cfg.ppo.temperature_coef, t, cfg.ppo.temperature_decay,
                    cfg.ppo.temperature_floor,
                )
                for t in mag_probes
            ]
            mag_line = "  ".join(
                f"t={t}:{a:.4f}" for t, a in zip(mag_probes, mag_vals)
            )
            print(
                f"[train] magnet α (unit={mag_unit}, "
                f"shape={cfg.ppo.magnet_shape}, "
                f"coef={cfg.ppo.temperature_coef}, "
                f"decay={cfg.ppo.temperature_decay}, "
                f"floor={cfg.ppo.temperature_floor}):"
            )
            print(f"[train]   {mag_line}")
        else:
            print(
                f"[train] magnet α unit={mag_unit} "
                f"(legacy power_schedule with floor/ceil)"
            )
        value_path = (
            "shared_encoder"
            if (
                cfg.ppo.value_sample_scope == "all_valid"
                and cfg.ppo.value_minibatch_size >= cfg.env.num_envs
            )
            else "chunked_or_policy"
        )
        print(
            f"[train] minibatch_group={cfg.ppo.minibatch_group}  "
            f"adv_filter_scope={cfg.ppo.adv_filter_scope}  "
            f"value_sample_scope={cfg.ppo.value_sample_scope}  "
            f"value_minibatch_size={cfg.ppo.value_minibatch_size}  "
            f"value_path={value_path}  "
            f"steps_per_env={cfg.env.steps_per_env}  "
            f"adv_filt_rate={cfg.ppo.adv_filt_rate}"
        )
        if floor_hit is not None and floor_hit < cfg.total_rollouts:
            print(f"[train]   ⚠️  lr will hit floor at {unit_name}={floor_hit} "
                  f"(< total_rollouts={cfg.total_rollouts}). "
                  f"Most of the planned training will run with frozen lr. "
                  f"Consider lowering ppo.lr_decay or raising ppo.lr_floor.")

    # ---- Environments ----
    from junqi_core.rules import ShowMode
    show_mode = ShowMode[cfg.env.show_mode]
    if cfg.env.use_gpu_rollout:
        from junqi_rl.gpu_rollout import GpuRollout
        # Each rank pins its GpuRollout to its own GPU. Without this, every
        # rank would default to device_id=0 and we'd see "tensors on cuda:0
        # and cuda:1" runtime errors during the policy.act() call inside
        # collect_rollout_gpu_v2.
        env_device_id = (device.index if device.index is not None else 0) if device.type == "cuda" else 0
        canonical_styles = (
            tuple(cfg.fixed_setup_styles)
            if cfg.fixed_setup_styles
            else None
        )
        mixed_setup = cfg.mixed_setup
        mixed_own_team_styles = tuple(cfg.mixed_own_team_styles)
        env = GpuRollout(
            num_envs=cfg.env.num_envs,
            include_global=cfg.net.use_global_summary,
            identity_encoding=cfg.net.identity_encoding,
            show_mode=show_mode,
            device_id=env_device_id,
            canonical_setup_styles=canonical_styles,
            mixed_setup=mixed_setup,
            mixed_own_team_styles=mixed_own_team_styles,
            max_num_moves=cfg.env.max_num_moves,
        )
        if is_rank0:
            if mixed_setup:
                mode_str = (
                    f"MIXED setup (own team styles={mixed_own_team_styles}, "
                    f"enemy team uniform-random)"
                )
            elif canonical_styles:
                mode_str = f"canonical_setup_styles={canonical_styles}"
            else:
                mode_str = "uniform-random setups"
            print(f"[train] GpuRollout: {cfg.env.num_envs} envs (all on-device, {mode_str})")
    else:
        env = VectorJunqiEnv(
            num_envs=cfg.env.num_envs,
            include_global=cfg.net.use_global_summary,
            identity_encoding=cfg.net.identity_encoding,
            show_mode=show_mode,
            max_num_moves=cfg.env.max_num_moves,
        )
        if is_rank0:
            print(f"[train] VectorJunqiEnv: {cfg.env.num_envs} envs")

    # ---- Rollout buffer ----
    # The ``random_opponent`` flag mirrors cfg.random_opponent and gates two
    # behaviours inside RolloutBufferGPU:
    #   * vs-random (True): seats 1, 3 ran a uniform-random policy, so their
    #     advantages are zeroed after GAE (no learnable signal to extract).
    #   * self-play (False): seats 1, 3 ran the trainable policy, so we keep
    #     ALL transitions and let GAE flip V_{t+1}'s sign on cross-team steps.
    # This is the v33c fix for the "half-self-play" bug observed in v33b.
    rollout_random_opponent = cfg.random_opponent
    if cfg.env.use_gpu_rollout and device.type == "cuda":
        rollout_obs_dtype = observation_storage_dtype(cfg.ppo.get_dtype())
        rollout_history = (
            env.create_rollout_history(cfg.env.steps_per_env)
            if cfg.rollout.storage_mode == "compact_history"
            else None
        )
        rollout = RolloutBufferGPU(
            num_envs=cfg.env.num_envs,
            obs_global_dims=trainer.policy.observation_global_dims,
            steps_per_env=cfg.env.steps_per_env,
            gamma=cfg.ppo.gamma,
            gae_lambda=cfg.ppo.gae_lambda,
            td_lambda=cfg.ppo.td_lambda,
            advantage_normalization=cfg.ppo.advantage_normalization,
            return_perspective=cfg.ppo.return_perspective,
            outcome_td=(cfg.net.use_cat_vf and cfg.ppo.return_perspective == "same_seat"),
            adv_filt_thresh=cfg.ppo.adv_filt_thresh,
            adv_filt_rate=cfg.ppo.adv_filt_rate,
            adv_filter_scope=cfg.ppo.adv_filter_scope,
            value_sample_scope=cfg.ppo.value_sample_scope,
            minibatch_group=cfg.ppo.minibatch_group,
            timestep_order=cfg.ppo.timestep_order,
            advantage_history_steps=cfg.ppo.advantage_history_steps,
            device=device,
            csr_legal_mask=cfg.rollout.csr_legal_mask,
            csr_k_max=cfg.rollout.csr_k_max,
            random_opponent=rollout_random_opponent,
            train_value_on_random_seats=cfg.train_value_on_random_seats,
            obs_storage_dtype=rollout_obs_dtype,
            storage_mode=cfg.rollout.storage_mode,
            history=rollout_history,
        )
        if is_rank0:
            mode = "vs-random" if rollout_random_opponent else "self-play"
            v_only = cfg.train_value_on_random_seats
            v_tag = "value-also-on-random-seats" if v_only else "legacy-no-value-on-random"
            shaping = cfg.reward_shaping
            shape_tag = "reward-shaping=ON" if shaping else "reward-shaping=OFF (terminal-only)"
            print(
                "[train] RolloutBufferGPU "
                f"(zero-CPU collect path, storage={cfg.rollout.storage_mode}, "
                f"obs={rollout_obs_dtype}, "
                f"mode={mode}, {v_tag}, {shape_tag})"
            )
            print(
                f"[train] Rollout storage: "
                f"{rollout.storage_bytes() / 1024**3:.2f} GiB"
            )
    else:
        if cfg.ppo.return_perspective != "next_actor" or cfg.ppo.advantage_normalization != "standardize":
            raise ValueError("raw/same-seat training requires the CUDA rollout buffer")
        rollout = RolloutBuffer(
            num_envs=cfg.env.num_envs,
            obs_global_dims=trainer.policy.observation_global_dims,
            steps_per_env=cfg.env.steps_per_env,
            gamma=cfg.ppo.gamma,
            gae_lambda=cfg.ppo.gae_lambda,
            td_lambda=cfg.ppo.td_lambda,
            adv_filt_thresh=cfg.ppo.adv_filt_thresh,
            adv_filt_rate=cfg.ppo.adv_filt_rate,
            adv_filter_scope=cfg.ppo.adv_filter_scope,
            value_sample_scope=cfg.ppo.value_sample_scope,
            minibatch_group=cfg.ppo.minibatch_group,
            device=device,
        )

    # ---- Logger ----
    # Pass rank so non-rank-0 logger calls become no-ops; this avoids
    # 8 duplicate tensorboard event streams writing to the same dir.
    logger = TrainingLogger(
        log_dir=log_dir,
        use_wandb=cfg.use_wandb,
        wandb_project=cfg.wandb_project,
        wandb_run_name=cfg.wandb_run_name or None,
        config=_dataclass_to_dict(cfg),
        rank=global_rank,
    )

    # ---- ArrangementNet (P0) ----
    # Only enabled when the GPU rollout is active: the CUDA setup-pool
    # refresh path requires the junqi_cuda extension.
    arr_enabled = bool(cfg.arr.enabled and cfg.env.use_gpu_rollout and device.type == "cuda")
    if cfg.arr.enabled and not arr_enabled:
        print("[train] arr.enabled=True ignored: requires use_gpu_rollout=True and CUDA.")
    arr_net: ArrangementNet | None = None
    arr_trainer: ArrangementPPOTrainer | None = None
    arr_buffer: ArrangementBuffer | None = None
    if arr_enabled:
        if (cfg.arr.n_arr * bank_workers) % 4 != 0:
            raise ValueError(
                f"arr.n_arr must be a multiple of 4 per bank (one sample per seat), "
                f"got {cfg.arr.n_arr}"
            )
        setup_pair = SetupPair(bank_workers == 2)
        arr_net = ArrangementNet(cfg.arr.net).to(device)
        n_arr_params = sum(p.numel() for p in arr_net.parameters())
        if is_rank0:
            print(f"[train] ArrangementNet parameters: {n_arr_params:,}")
        arr_trainer = ArrangementPPOTrainer(arr_net, cfg.arr.ppo)
        arr_buffer = ArrangementBuffer(
            storage_duration=cfg.arr.storage_duration,
            device=device,
            use_cat_vf=cfg.arr.net.use_cat_vf,
            n_vf_cat=cfg.arr.net.n_vf_cat,
        )
        arr_buffer.setup_pair = setup_pair
        if is_rank0:
            print(f"[train] Arrangement training enabled: n_arr={cfg.arr.n_arr}, "
                  f"pool_size={cfg.arr.pool_size}, "
                  f"refresh_every={cfg.arr.refresh_every}, "
                  f"storage_duration={cfg.arr.storage_duration}")

    # ---- Belief net (P1) setup ------------------------------------------
    belief_enabled = bool(cfg.belief.enabled and cfg.env.use_gpu_rollout and device.type == "cuda")
    if cfg.belief.enabled and not belief_enabled:
        print("[train] belief.enabled=True ignored: requires use_gpu_rollout=True and CUDA.")
    belief_net = None
    belief_trainer = None
    belief_buffer = None
    reveal_tracker = None
    belief_sampler = None
    if belief_enabled:
        from junqi_rl.belief.buffer import BeliefBuffer
        from junqi_rl.belief.reveal_tracker import RevealTracker
        from junqi_rl.networks.belief_net import (
            BeliefNet,
            BeliefNetConfig,
            belief_net_config_from_dict,
        )
        from junqi_rl.training.belief_ppo import (
            BeliefPPOConfig,
            BeliefPPOTrainer,
        )

        belief_net_cfg = (
            belief_net_config_from_dict(cfg.belief.net)
            if isinstance(cfg.belief.net, dict)
            else (cfg.belief.net or BeliefNetConfig())
        )
        belief_ppo_cfg = (
            BeliefPPOConfig(**cfg.belief.ppo)
            if isinstance(cfg.belief.ppo, dict)
            else (cfg.belief.ppo or BeliefPPOConfig())
        )
        belief_net = BeliefNet(belief_net_cfg).to(device)
        n_belief_params = sum(p.numel() for p in belief_net.parameters())
        if is_rank0:
            print(f"[train] BeliefNet parameters: {n_belief_params:,}")
        belief_trainer = BeliefPPOTrainer(
            belief_net, belief_ppo_cfg, device=device,
        )
        belief_buffer = BeliefBuffer(
            capacity=cfg.belief.buffer_capacity,
            seed=cfg.seed,
        )
        reveal_tracker = RevealTracker(belief_buffer=belief_buffer)
        if cfg.belief.sample_every_steps:
            from junqi_rl.belief.sampling import MidgameBeliefSampler
            belief_sampler = MidgameBeliefSampler(
                belief_buffer, every_steps=cfg.belief.sample_every_steps,
                envs_per_sample=cfg.belief.sample_envs, seed=cfg.seed,
            )
        if is_rank0:
            print(f"[train] Belief training enabled: "
                  f"buffer_capacity={cfg.belief.buffer_capacity}, "
                  f"refresh_every={cfg.belief.refresh_every}, "
                  f"warmup_rollouts={cfg.belief.warmup_rollouts}")

    marginal_supervisor = None
    if cfg.net.marginal_identity:
        from junqi_rl.training.public_marginal import MarginalSupervisor
        marginal_supervisor = MarginalSupervisor(trainer.policy)
        belief_trainer = marginal_supervisor

    # ---- Resume ----
    start_rollout = 0
    resume_sd = None
    restore_cfg = cfg
    parent_progress = None
    if cfg.fork_reference_export:
        from pathlib import Path
        from junqi_rl.training.distributed_checkpoint import digest as file_digest, restore_phase
        from junqi_rl.training.public_marginal import init_from_reference_export
        with restore_phase("reference fork") as receipt:
            out = Path(cfg.save_dir)
            if (out / "game_progress.jsonl").exists() or (out / "ckpt_latest.pt").exists():
                raise ValueError("Reference fork needs a new save directory")
            path = Path(cfg.fork_reference_export)
            parent = torch.load(path, map_location="cpu", weights_only=False)
            base_games = init_from_reference_export(trainer, arr_trainer, parent)
            del parent
            start_rollout = trainer.num_rollout
            with path.with_name("game_progress.jsonl").open() as journal:
                for line in journal:
                    row = json.loads(line)
                    if row["rollout"] == start_rollout:
                        parent_progress = row
                        break
            if (parent_progress is None or parent_progress["completed_games"] != base_games
                    or parent_progress["optimizer_updates"] != trainer.num_train_step
                    or parent_progress["tracked_environment_steps"] !=
                    start_rollout * world_size * cfg.env.num_envs * cfg.env.steps_per_env):
                raise ValueError("Reference export and game journal do not match")
            if base_games >= cfg.target_completed_games or start_rollout >= cfg.total_rollouts:
                raise ValueError("Reference fork target already reached")
            receipt.update(parent_sha256=file_digest(path), parent_progress=parent_progress,
                           setup_updates=arr_trainer._total_batches, marginal_updates=marginal_supervisor.updates,
                           fresh_optimizers=True, fresh_boards=True)
            if is_rank0:
                (out / "policy_initialization.json").write_text(json.dumps(receipt, indent=2))
                print(f"[fork] Reference games={base_games} rollout={start_rollout} "
                      f"move_updates={trainer.num_train_step} setup_updates={arr_trainer._total_batches} "
                      f"marginal_updates={marginal_supervisor.updates} fresh optimizers and boards")
    if cfg.resume:
        if is_rank0:
            print(f"[train] Resuming from {cfg.resume}")
        from junqi_rl.training.distributed_checkpoint import restore_phase
        with restore_phase("learner", distributed_reference) as receipt:
            # Optimizer loading places moments on each parameter's device while
            # retaining the CPU scalar counters used by non-capturable AdamW.
            resume_sd = torch.load(cfg.resume, map_location="cpu", weights_only=False)
            if distributed_reference and (
                "runtime_state" not in resume_sd or "optimizer" not in resume_sd or "arrangement" not in resume_sd
            ):
                raise ValueError("Distributed continuation needs a full training checkpoint including "
                                 "optimizer, arrangement and rank runtime shards, not inference weights")
            if marginal_supervisor is not None and resume_sd.get("train_cfg", {}).get("reference_profile") == "ataraxos_v100_distributed":
                from junqi_rl.training.public_marginal import fork_reference
                restore_cfg = fork_reference(trainer, cfg, resume_sd)
            trainer.load_state_dict(resume_sd)
            if arr_trainer is not None and "arrangement" in resume_sd:
                arr_sd = resume_sd["arrangement"]
                arr_trainer.load_state_dict(arr_sd["trainer"])
                if is_rank0:
                    print("[train] Resumed ArrangementNet state")
            elif arr_trainer is not None and is_rank0:
                print("[train] Resume checkpoint has no ArrangementNet state; starting arr fresh")
            if marginal_supervisor is not None and restore_cfg is cfg and "belief" not in resume_sd:
                raise ValueError("Marginal resume requires the saved supervised optimizer")
            if belief_trainer is not None and "belief" in resume_sd:
                belief_trainer.load_state_dict(resume_sd["belief"])
                if is_rank0:
                    print("[train] Resumed BeliefNet state")
            elif belief_trainer is not None and is_rank0:
                print("[train] Resume checkpoint has no BeliefNet state; starting belief fresh")
            start_rollout = trainer.num_rollout
            if distributed_reference:
                manifest = resume_sd["runtime_state"]
                if resume_sd.get("world_size_at_save", manifest["world_size"]) != manifest["world_size"]:
                    raise ValueError("Learner and runtime world sizes differ")
                receipt.update(rollout=start_rollout, updates=trainer.num_train_step,
                               setup_updates=arr_trainer._total_batches,
                               belief_updates=marginal_supervisor.updates if marginal_supervisor else None,
                               manifest=manifest)
        if is_rank0:
            print(f"[train] Resumed: rollout={start_rollout}, "
                  f"train_step={trainer.num_train_step}")

    # ---- Signal handling (graceful stop on SIGINT/SIGTERM) ----
    if arr_trainer is not None and is_rank0:
        import hashlib
        initial_hash = hashlib.sha256()
        initial_policy_hash = hashlib.sha256()
        for name, tensor in sorted(arr_trainer.net.state_dict().items()):
            initial_hash.update(name.encode())
            initial_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            if name.startswith("policy_out."):
                initial_policy_hash.update(name.encode())
                initial_policy_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        with open(os.path.join(cfg.save_dir, "arrangement_initialization.json"), "w") as out:
            json.dump(dict(parameter_sha256=initial_hash.hexdigest(), policy_head_sha256=initial_policy_hash.hexdigest(), resume=cfg.resume,
                init_policy=cfg.init_policy, optimizer_updates=arr_trainer._total_batches), out, indent=2)

    _stop_requested = [False]

    def _handle_signal(sig, frame):
        print(f"\n[train] Signal {sig} received — will stop after current rollout.")
        _stop_requested[0] = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # ---- RNG for minibatch shuffling ----
    rng = np.random.default_rng(cfg.seed)

    # ---- Training loop ----
    mc = MultiCounter(step=start_rollout)

    if is_rank0:
        print(f"[train] Starting training loop: rollouts {start_rollout} → {cfg.total_rollouts}")
        if is_distributed:
            global_steps = cfg.env.num_envs * cfg.env.steps_per_env * world_size
            print(f"[train] Per-rank env steps per rollout: "
                  f"{cfg.env.num_envs * cfg.env.steps_per_env:,} "
                  f"(global: {global_steps:,} across {world_size} ranks)")
            # F-2: num_envs is interpreted PER-RANK, not global. v33 used
            # num_envs=512/rank * 6 ranks = 3072 global; v35 uses 384/rank *
            # 2 ranks = 768 global. If you want a fixed *global* env budget,
            # divide by world_size before writing cfg.env.num_envs.
            print(f"[train] (Note: cfg.env.num_envs={cfg.env.num_envs} is "
                  f"PER-RANK; cluster-wide envs = {cfg.env.num_envs}×{world_size} = "
                  f"{cfg.env.num_envs * world_size}.)")
        else:
            print(f"[train] Total env steps per rollout: "
                  f"{cfg.env.num_envs * cfg.env.steps_per_env:,}")

    # Early-stop state: number of *consecutive* evals below threshold.
    # Only consulted when cfg.early_stop_win_rate > 0 and rollout >= min.
    _early_stop_low_streak = 0
    _best_random_win_rate = -1.0
    _best_h2h_score = -1.0
    _eval_baseline_policy = None
    if is_rank0 and cfg.eval_baseline_ckpt:
        ckpt_path = cfg.eval_baseline_ckpt
        _eval_baseline_policy = load_evaluation_policy(ckpt_path, device=device)
        print(
            f"[train] Frozen baseline for h2h: {ckpt_path} "
            f"(embed={_eval_baseline_policy.cfg.embed_dim}, "
            f"depth={_eval_baseline_policy.cfg.depth})"
        )

    game_progress = None
    completed_games = 0
    completed_games_before_journal = 0
    recent_first_moves = None
    global_progress = None
    eval_rng_state = None
    restored_world = False
    legacy_environment_steps = start_rollout * cfg.env.num_envs * cfg.env.steps_per_env
    if cfg.target_completed_games:
        from junqi_rl.training.game_progress import GameProgress, capture_runtime, restore_runtime
        game_progress = GameProgress(cfg.env.num_envs, device, track_arrangements=arr_enabled,
            track_first_policy=cfg.track_first_policy)
        trainer.policy.track_first_policy = cfg.track_first_policy
        if parent_progress is not None:
            game_progress.inherit_reference_totals(parent_progress, rank=global_rank, world_size=world_size)
            legacy_environment_steps = 0
        if resume_sd is not None and "runtime_state" in resume_sd:
            runtime = resume_sd["runtime_state"]
            with restore_phase("runtime", distributed_reference):
                if distributed_reference:
                    from junqi_rl.training.distributed_checkpoint import load_runtime
                    runtime = load_runtime(cfg.resume, runtime, cfg=restore_cfg)
                legacy_environment_steps = restore_runtime(
                    runtime, env, game_progress, rng, restore_cfg, arr_buffer=arr_buffer,
                    rollout_buffer=rollout)
            del runtime
            restored_world = True
            print(f"[games] Restored live games and RNG; rank completed={game_progress.completed_games}")
        elif resume_sd is not None:
            if cfg.ppo.return_perspective == "same_seat":
                raise ValueError("same-seat resume requires live runtime and pending decisions; "
                                 "use init_policy for an explicitly fresh lineage")
            old_cfg = resume_sd.get("train_cfg", {}).get("env", {})
            legacy_environment_steps = start_rollout * old_cfg.get("num_envs", cfg.env.num_envs) * old_cfg.get("steps_per_env", cfg.env.steps_per_env)
            print("[games] Legacy checkpoint: completed-game history unknown; starting a new tracked lineage with fresh games")
        if distributed_reference and not restored_world:
            game_progress.lineage_id = distributed.objects(game_progress.lineage_id)[0]
        global_progress = distributed.merge_summaries(distributed.objects(game_progress.summary()))
        completed_games = global_progress['completed_games']
        if distributed_reference and restored_world:
            from junqi_rl.training.distributed_checkpoint import trim_journals
            manifest = resume_sd["runtime_state"]
            if completed_games != manifest["games"]["completed_games"]:
                raise ValueError("Restored games do not match the distributed checkpoint")
            with restore_phase("journal"):
                if is_rank0:
                    print(f"[games] Restored {manifest['world_size']} -> {world_size} ranks, "
                          f"completed={completed_games}, optimizer_updates={trainer.num_train_step}")
                    trim_journals(cfg.save_dir, start_rollout)
        if cfg.track_first_policy and is_rank0:
            from junqi_rl.training.first_move_metrics import RECENT_GAME_LIMIT, journal_start
            if cfg.write_training_games:
                completed_games_before_journal = journal_start(cfg.save_dir, completed_games)
            else:
                recent_first_moves = deque(maxlen=RECENT_GAME_LIMIT)
        trainer.runtime_state_provider = lambda: capture_runtime(
            env, game_progress, rng, cfg, legacy_environment_steps, saved_rng=eval_rng_state,
            arr_buffer=arr_buffer, rollout_buffer=rollout)
        next_game_save = (completed_games // cfg.save_every_games + 1) * cfg.save_every_games
        next_game_eval = (completed_games // cfg.eval_every_games + 1) * cfg.eval_every_games
        print(f"[games] Target={cfg.target_completed_games}; legacy environment steps={legacy_environment_steps}")
    last_saved_rollout = None
    final_rollout = start_rollout
    game_target_reached = bool(game_progress is not None and completed_games >= cfg.target_completed_games)
    opening_monitor = None
    opening_collapse = False
    if cfg.opening.enabled:
        from junqi_rl.training.opening_monitor import OpeningMonitor
        opening_monitor = OpeningMonitor(cfg.opening, cfg.save_dir)
        trainer.opening_monitor = opening_monitor
        if resume_sd is not None:
            if "opening_monitor" not in resume_sd:
                raise ValueError("resume checkpoint is missing the opening-monitor state")
            opening_monitor.load_state_dict(resume_sd["opening_monitor"])
        if opening_monitor.due(completed_games):
            opening_monitor.check(trainer.policy, completed_games=completed_games,
                rollout=start_rollout)

    # Count only work performed in this process, including a partial first
    # logging interval after a restart. No extra distributed collectives.
    last_log_time = time.monotonic()
    last_log_rollout = start_rollout
    last_log_games = completed_games
    for rollout_idx in range(start_rollout, cfg.total_rollouts):
        if game_target_reached:
            break

        mc.step = rollout_idx

        # ---- P0 arrangement-net refresh (before collect) ----
        if arr_enabled and (rollout_idx % cfg.arr.refresh_every == 0 or arr_buffer.need_arrangements):
            t_arr0 = time.time()
            # Ensure old rows are dropped so new ones can be tracked.
            arr_buffer.filter(current_step=rollout_idx)
            # Generate from the current trained arrangement policy.
            arr_gen = setup_pair.generate(
                n_sample=cfg.arr.n_arr,
                model=arr_net,
                rng_seed=cfg.env.seed + rollout_idx * 17,
            )
            # Random-lineup fallback rows have placeholder old-policy
            # statistics, so they are neither rollout-policy setups nor PPO data.
            trainable_arr = ~arr_gen.fallback_mask
            if game_progress is not None and not bool(trainable_arr.all()):
                raise RuntimeError("Counted arrangement training requires neural samples without random fallback")
            pool_size = env.refresh_setup_pool_from_arrangements(
                arr_gen.samples[trainable_arr],
                arr_gen.seat_idx[trainable_arr],
                pool_size=cfg.arr.pool_size,
                seed=cfg.env.seed + rollout_idx * 17,
                independent_seats=cfg.arr.independent_seat_resets,
            )
            arr_buffer.add_arrangements(
                arrangements=arr_gen.samples[trainable_arr],
                values=arr_gen.values[trainable_arr],
                ents=arr_gen.ent_pred[trainable_arr],
                log_probs=arr_gen.log_probs[trainable_arr],
                seat_idx=arr_gen.seat_idx[trainable_arr],
                step=rollout_idx,
            )
            if cfg.arr.reset_reward_window:
                # Official buffer labels are outcomes from this collection
                # interval, not a cumulative average across policy versions.
                arr_buffer.counts.zero_()
                arr_buffer.rewards.zero_()
                arr_buffer.ready_flags.zero_()
            mc.inc("arr/pool_size", float(pool_size))
            mc.inc(
                "arr/n_unique_pool",
                float(getattr(env, "last_setup_pool_unique", pool_size)),
            )
            mc.inc("arr/retry_rate", float(arr_gen.stats["retry_rate"]))
            mc.inc("arr/fallback_rate", float(arr_gen.stats["fallback_rate"]))
            mc.inc("time/arr_refresh_s", time.time() - t_arr0)

        # ---- Collect rollout ----
        t0 = time.time()
        # Per-rollout cache of env arrangement snapshots (for the on_termination
        # callback). Grabbed once here and re-sliced as envs terminate.
        env_arr_snapshot = None
        if arr_enabled and game_progress is None:
            # (N, 4, 30) int64 vocab-idx
            env_arr_snapshot = env.snapshot_env_arrangements()

        def _arr_on_termination(*, fired_t, rewards_t, acting_t, rollout_world, **_):
            """Credit terminal reward to ArrangementBuffer rows.

            BUG-K fix (2026-05-11): the previous implementation credited ONLY
            the acting seat's lineup, which had two issues in vs-random mode:

              K1. Teammate's lineup is co-responsible for the win/loss but
                  got no signal — ~50% of useful reward signal was discarded.
                  Empirical (audit_arr_buffer_ready, T=4096 N=32): only
                  11.5% of 1024 buffer rows ever became ``ready``.

              K2. When acting_seat ∈ {1, 3} (random opponent), the reward
                  was caused by random walking, not by the lineup quality.
                  Crediting ArrNet for these is noise. Empirical: ~45% of
                  ready rows came from random-seat episodes — i.e. ArrNet
                  was being trained on the strong correlation between
                  "random opponent's lineup" and "random walking outcome",
                  which is a useless feature.

            Fix: in vs-random mode (random_opponent=True), credit BOTH
            policy-controlled seats (0 and 2) on every terminal:
              - Both share the same team's reward (+1 or -1 from the team's
                perspective).
              - Skip enemy seats entirely (their reward is uninformative
                because their walks were random).
            In self-play mode (random_opponent=False), credit all 4 seats
            with team-perspective rewards.
            """
            if arr_buffer is None or env_arr_snapshot is None:
                return
            fired_np = fired_t.detach().cpu().numpy().astype(bool)
            if not fired_np.any():
                return
            rew_np = rewards_t.detach().cpu().numpy().astype(np.float32)
            seats_np = acting_t.detach().cpu().numpy().astype(np.int64)
            N = env_arr_snapshot.shape[0]

            # Compute the team-perspective reward for team 0 (SOUTH+NORTH).
            #   reward_team0[e] = +1 if winner == team 0
            #                   = -1 if winner == team 1
            #                   = 0  on draw (rew_np[e] = 0)
            # acting_team[e] = seats_np[e] & 1
            # acting_team is the winner iff rew_np[e] == +1 (per reward kernel).
            acting_team = seats_np & 1
            # winner == team 0  iff  (acting_team == 0 and rew == +1) or (acting_team == 1 and rew == -1)
            #                  iff  (acting_team == 0) XOR (rew == -1)   when rew != 0
            sign = np.sign(rew_np).astype(np.float32)  # -1, 0, or +1
            # team 0 reward = sign if acting_team == 0 else -sign
            reward_team0 = np.where(acting_team == 0, sign, -sign).astype(np.float32)
            reward_team1 = -reward_team0

            # Decide which seats to credit.
            # vs-random mode: only seats 0 and 2 are policy-controlled and use
            # the ArrNet's lineup with the policy actually playing them. Skip
            # 1 and 3 (random walks).
            # self-play mode: all 4 seats are policy-controlled.
            random_opp = cfg.random_opponent
            if random_opp:
                seats_to_credit = (0, 2)
            else:
                seats_to_credit = (0, 1, 2, 3)

            for seat in seats_to_credit:
                team = seat & 1
                seat_reward = reward_team0 if team == 0 else reward_team1
                seat_lineup = env_arr_snapshot[np.arange(N), seat]  # (N, 30)
                arr_buffer.add_rewards(
                    env_arrangements=torch.from_numpy(seat_lineup),
                    env_seats=torch.full((N,), seat, dtype=torch.long),
                    is_newly_terminal=torch.from_numpy(fired_np),
                    rewards=torch.from_numpy(seat_reward),
                )

        def _refresh_arr_snapshot_after_reset(*, fired_t, rollout_world, **_):
            """Refresh cached lineup rows for envs reset inside this rollout."""
            if env_arr_snapshot is None:
                return
            fired_np = fired_t.detach().cpu().numpy().astype(bool)
            if not fired_np.any():
                return
            refreshed = rollout_world.snapshot_env_arrangements()
            env_arr_snapshot[fired_np] = refreshed[fired_np]

        if cfg.env.use_gpu_rollout:
            # Use v2 (zero-CPU hot path) when GPU buffer is available
            _collect = collect_rollout_gpu_v2 if isinstance(rollout, RolloutBufferGPU) else collect_rollout_gpu
            # The behaviour policy must be the learner itself in eval mode.
            # EMA is intentionally kept out of the PPO collection path: its
            # parameter lag and separate BatchNorm buffers otherwise make the
            # stored old log-probs off-policy before the first update starts.
            behavior_policy = trainer.policy
            behavior_policy.eval()
            kwargs = dict(
                rollout_world=env,
                policy=behavior_policy,
                buffer=rollout,
                device=device,
                seed_base=reset_seed + rollout_idx,
                reset_at_start=(rollout_idx == start_rollout and not restored_world),
                act_chunk_size=int(getattr(cfg.ppo, "act_chunk_size", 0) or 0),
            )
            # Pass random_opponent from config to v2 collector. When
            # cfg.random_opponent=False, the collector will use the
            # current behaviour policy for the non-training team (self-play).
            if _collect is collect_rollout_gpu_v2:
                kwargs["random_opponent"] = cfg.random_opponent
                # Plumb the cfg.ppo.torch_compile flag through. Without this
                # the collector ALWAYS torch.compile's policy.act, which on
                # torch 2.1 + DDP + BatchNorm trips dynamo's decomposition
                # path and crashes. Respecting the cfg flag makes
                # ``torch_compile: false`` actually mean "no compile".
                kwargs["use_compile"] = cfg.ppo.torch_compile
                # Match the collect autocast dtype to cfg.ppo.dtype. v33c
                # was hardcoded to fp16 in collect while the trainer used
                # bf16; the fp16 path produced NaN values once self-play
                # made the policy confident (logits/value-head outputs
                # overflowed fp16's ±65504 range). bf16 has fp32 dynamic
                # range so the same forward stays finite.
                kwargs["autocast_dtype"] = cfg.ppo.get_dtype()
                # F-6: reward shaping toggle (cfg.reward_shaping).
                kwargs["reward_shaping"] = cfg.reward_shaping
            # Pass on_termination to the v2 collector when arr training is on.
            # If belief training is also on, compose both callbacks.
            callbacks = []
            needs_arr_snapshot_refresh = False
            if arr_enabled and game_progress is None and _collect is collect_rollout_gpu_v2:
                callbacks.append(_arr_on_termination)
                needs_arr_snapshot_refresh = True
            if belief_sampler is not None and _collect is collect_rollout_gpu_v2:
                kwargs["on_observation"] = belief_sampler
            if marginal_supervisor is not None:
                kwargs["on_public_observation"] = marginal_supervisor.collect
            elif belief_enabled and _collect is collect_rollout_gpu_v2:
                # Reveal tracker needs the same env_arr_snapshot the arr
                # callback reads. `env_arr_snapshot` is built just above
                # inside the ``if arr_enabled:`` branch; if arr is off we
                # build it here on demand.
                if env_arr_snapshot is None:
                    env_arr_snapshot = env.snapshot_env_arrangements()
                callbacks.append(
                    reveal_tracker.make_callback(env_arr_snapshot),
                )
                needs_arr_snapshot_refresh = True
            if callbacks:
                def _combined_on_termination(**kw):
                    for cb in callbacks:
                        cb(**kw)
                kwargs["on_termination"] = _combined_on_termination
            if needs_arr_snapshot_refresh:
                kwargs["on_reset"] = _refresh_arr_snapshot_after_reset
            if game_progress is not None:
                kwargs["game_progress"] = game_progress
            _collect(**kwargs)
        else:
            behavior_policy = trainer.policy
            behavior_policy.eval()
            collect_rollout(
                env=env,
                policy=behavior_policy,
                rollout=rollout,
                device=device,
                seed_base=cfg.env.seed + rollout_idx,
            )
        t_collect = time.time() - t0
        mc.update(getattr(rollout, "_collect_combat_metrics", {}))

        # ---- PPO update ----
        t0 = time.time()
        metrics = trainer.train_epoch(rollout, rng=rng)
        if marginal_supervisor is not None:
            metrics.update(marginal_supervisor.update())
        t_train = time.time() - t0
        final_rollout = rollout_idx + 1
        if game_progress is not None:
            records = game_progress.finish(final_rollout)
            if arr_enabled:
                matched = setup_pair.credit(arr_buffer, game_progress.completed_setups, records,
                    random_opponent=cfg.random_opponent)
                expected = len(records) * (2 if cfg.random_opponent else 4)
                if matched != expected:
                    raise RuntimeError(f"Lost layout rewards: matched {matched}/{expected}")
                mc.inc("arr/terminal_credits", float(matched))
            if distributed_reference:
                for record in records:
                    record['rank'] = global_rank
                    # Keep historical per-bank journal clocks monotone across expansion.
                    record['tracked_environment_steps'] *= bank_workers
                    record['local_game_id'] = record['game_id']
                    record['game_id'] = global_game_id(
                        record['local_game_id'], global_rank, world_size, cfg.env.num_envs, bank_workers)
                records = [r for rank_records in distributed.objects(records) for r in rank_records]
                records.sort(key=lambda r: (
                    r['tracked_environment_steps'], r['rank'] // bank_workers, r['game_id']))
            global_progress = distributed.merge_summaries(distributed.objects(game_progress.summary()))
            completed_games = global_progress['completed_games']
            if cfg.write_training_games and is_rank0:
                with open(os.path.join(cfg.save_dir, "training_games.jsonl"), "a") as out:
                    for record in records:
                        out.write(json.dumps(record) + "\n")
            if recent_first_moves is not None:
                recent_first_moves.extend(records)
            progress_row = dict(global_progress, rollout=final_rollout,
                optimizer_updates=trainer.num_train_step,
                total_environment_steps=legacy_environment_steps * world_size + global_progress['tracked_environment_steps'],
                elapsed_s=logger.elapsed())
            if is_rank0:
                if cfg.track_first_policy and cfg.write_training_games:
                    progress_row["completed_games_before_journal"] = completed_games_before_journal
                with open(os.path.join(cfg.save_dir, "game_progress.jsonl"), "a") as out:
                    out.write(json.dumps(progress_row) + "\n")
            game_target_reached = completed_games >= cfg.target_completed_games
            if is_rank0 and (final_rollout % cfg.log_every == 0 or game_target_reached):
                print(f"[games] completed={completed_games}/{cfg.target_completed_games} "
                      f"mean_moves={progress_row['mean_completed_game_moves']:.1f} "
                      f"reasons={progress_row['termination_reasons']}")

        # ---- ArrangementNet PPO update ----
        # Under DDP: must call into arr_trainer.train_epoch on EVERY rank so
        # the collective all_reduce-MIN inside it sees a contribution from
        # each rank. The trainer itself returns {} early if any rank has 0
        # ready rows. Per-rank gating here would cause "rank A in arr_train,
        # rank B in belief_train" deadlocks (which we observed in v33-smoke
        # at rollout 0 — different ranks terminate different game counts).
        if arr_enabled:
            t_arr_train0 = time.time()
            # Ataraxos-aligned α schedule:
            #   α(t) = max(reg_temp_floor, reg_temp_init / (iter+1)^reg_temp_decay)
            # (paper Table 20: α = 0.1 / t^0.3). iter=rollout_idx+1 so iter=1 at
            # first rollout gives α=reg_temp_init.
            arr_iter = float(rollout_idx + 1)
            scheduled_reg_temp = max(
                cfg.arr.reg_temp_floor,
                cfg.arr.reg_temp_init / (arr_iter ** cfg.arr.reg_temp_decay),
            )
            mc.update({"arr_train/reg_temp": scheduled_reg_temp})
            # BUG-L (2026-05-11): process_data() returns a stats dict including
            # ``arr_buf/n_ready`` and several quantile diagnostics; the caller
            # used to discard it, so the per-rollout log line always printed
            # ``arr_ready=0`` even when the buffer had hundreds of ready rows.
            # Mirror the train_epoch() pattern: capture and mc.update.
            #
            # ``process_data`` is per-rank work over local buffer; safe
            # outside the DDP collective even when local ready_flags is
            # empty (no-op returns {}). DDP: every rank computes its own
            # stats — mc.update averages across ranks naturally.
            if bool(arr_buffer.ready_flags.any()):
                arr_proc_stats = arr_buffer.process_data(
                    td_lambda=1.0, gae_lambda=1.0,
                    reg_temp=scheduled_reg_temp, reg_norm=cfg.arr.reg_norm,
                )
                if arr_proc_stats:
                    mc.update(arr_proc_stats)

            # train_epoch internally syncs across ranks; it's safe (and
            # necessary) to call on every rank even if local buffer is empty.
            if cfg.disable_arr_train:
                arr_metrics = {}
            else:
                arr_metrics = arr_trainer.train_epoch(
                    arr_buffer,
                )
            if arr_metrics:
                mc.update(arr_metrics)
                if arr_metrics.get("arr_train/n_batches", 0) and game_progress is not None:
                    arr_buffer.ready_flags.zero_()
            if game_progress is not None:
                global_credits = distributed.global_count(matched, device)
                global_buffer_rows = distributed.global_count(len(arr_buffer) if setup_pair.is_owner else 0, device)
            if game_progress is not None and is_rank0:
                with open(os.path.join(cfg.save_dir, "arrangement_progress.jsonl"), "a") as out:
                    json.dump(dict(rollout=final_rollout, completed_games=completed_games,
                        terminal_credits=global_credits, optimizer_updates=arr_trainer._total_batches,
                        buffer_rows=global_buffer_rows, metrics=arr_metrics), out)
                    out.write("\n")
            mc.inc("time/arr_train_s", time.time() - t_arr_train0)

        # ---- BeliefNet (P1) train + refresh ----
        if belief_enabled:
            t_belief0 = time.time()
            if cfg.disable_belief_train:
                belief_metrics = {}
            else:
                belief_metrics = belief_trainer.train_epoch(belief_buffer)
            if belief_metrics:
                mc.update(belief_metrics)
            # Expose the RevealTracker insertion counters too.
            mc.update(reveal_tracker.stats())
            if belief_sampler is not None:
                mc.update(belief_sampler.stats())
            mc.update(belief_buffer.stats())
            mc.inc("time/belief_train_s", time.time() - t_belief0)

            # Refresh the device-resident belief tensor from the current trained net
            # once past warmup and on the configured cadence.
            if (
                not cfg.disable_belief_train
                and rollout_idx >= cfg.belief.warmup_rollouts
                and (rollout_idx - start_rollout) % cfg.belief.refresh_every == 0
                and len(belief_buffer) > 0
                and belief_trainer.num_train_step >= cfg.belief.min_train_updates
            ):
                t_refresh0 = time.time()
                from junqi_rl.belief.inference import refresh_beliefs_neural, guarded_refresh_beliefs_neural
                ramp = (min(1.0, (rollout_idx - cfg.belief.warmup_rollouts + 1)
                            / cfg.belief.neural_ramp_rollouts)
                        if cfg.belief.neural_ramp_rollouts else 1.0)
                refresh_fn = refresh_beliefs_neural
                guard_kwargs = {}
                if cfg.belief.max_policy_kl_on_refresh:
                    refresh_fn = guarded_refresh_beliefs_neural
                    guard_kwargs = dict(policy=trainer.policy,
                        max_policy_kl=cfg.belief.max_policy_kl_on_refresh,
                        min_entropy_ratio=cfg.belief.min_policy_entropy_ratio)
                refresh_metrics = refresh_fn(
                    rollout=env,
                    belief_net=belief_trainer.net,
                    chunk_size=cfg.belief.infer_chunk_size,
                    neural_weight=cfg.belief.neural_weight * ramp,
                    max_kl=cfg.belief.max_kl_to_rules,
                    rule_only_input=cfg.belief.rule_only_input,
                    **guard_kwargs,
                )
                mc.update(refresh_metrics)
                mc.inc("time/belief_refresh_s", time.time() - t_refresh0)

        # ---- Accumulate metrics ----
        mc.update(metrics)
        mc.inc("time/collect_s", t_collect)
        mc.inc("time/train_s", t_train)
        mc.inc("count/rollout", rollout_idx)
        mc.inc("count/env_steps",
               float(cfg.env.num_envs * cfg.env.steps_per_env * (rollout_idx + 1)))
        mc.inc("count/train_steps", float(trainer.num_train_step))

        # ---- Periodic logging ----
        if (rollout_idx + 1) % cfg.log_every == 0:
            summary = mc.summary()
            log_time = time.monotonic()
            interval = max(1e-6, log_time - last_log_time)
            rank_steps = cfg.env.num_envs * cfg.env.steps_per_env * (final_rollout - last_log_rollout)
            fps = rank_steps / interval
            summary["throughput/global_plies_s"] = fps * world_size
            if game_progress is not None:
                summary["throughput/global_games_h"] = (completed_games - last_log_games) * 3600 / interval
            if device.type == "cuda":
                summary["memory/rank_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            summary["time/elapsed_s"] = logger.elapsed()
            logger.log(summary, step=rollout_idx)

            if is_rank0:
                # Console summary (rank 0 only — non-rank-0 logs go to
                # train_rank{N}.log without the formatted summary, which is
                # fine because their metrics are essentially identical to
                # rank 0's after gradient all-reduce).
                policy_loss = summary.get("train/policy_loss", float("nan"))
                value_loss = summary.get("train/value_loss", float("nan"))
                mean_ret = summary.get("rollout/mean_return", float("nan"))
                lr = summary.get("train/lr", float("nan"))
                elapsed = summary.get("time/elapsed_s", 0.0)
                kl_loss = summary.get("train/kl_loss", float("nan"))
                approx_kl = summary.get("train/approx_kl", float("nan"))
                kl_log_ratio_max = summary.get(
                    "train/kl_log_ratio_abs_max", float("nan")
                )
                alpha = summary.get("train/temperature", float("nan"))
                entropy = summary.get("train/entropy", float("nan"))
                collect_entropy = summary.get("collect/entropy", float("nan"))
                magnet_kl = summary.get("train/entropy_loss", float("nan"))
                n_upd = summary.get("train/num_updates", float("nan"))
                nan_skips = summary.get("train/nan_skip_total", 0.0)
                grad_skips = summary.get("train/grad_skip_total", 0.0)
                policy_kept = summary.get("rollout/n_policy_kept", 0.0)
                value_samples = summary.get("rollout/n_value_samples", 0.0)
                kept_mean = summary.get("rollout/kept_mean", float("nan"))
                kept_min = summary.get("rollout/kept_min", float("nan"))
                # Preserve the historical per-rank fps field for existing parsers.
                throughput = (f" global_plies_s={summary['throughput/global_plies_s']:.1f}"
                              f" collect_s={summary['time/collect_s']:.3f}"
                              f" train_s={summary['time/train_s']:.3f}")
                if game_progress is not None:
                    throughput += f" games_h={summary['throughput/global_games_h']:.1f}"
                arr_batches = summary.get("arr_train/n_batches", 0.0)
                arr_suffix = ""
                if arr_batches > 0:
                    arr_suffix = (
                        f"  arr_loss={summary.get('arr_train/total_loss', float('nan')):.4f}"
                        f"  arr_ready={summary.get('arr_buf/n_ready', 0.0):.0f}"
                        f"  arr_batches={arr_batches:.0f}"
                        f"  arr_gn={summary.get('arr_train/g_norm', float('nan')):.3f}"
                    )
                elif "arr/pool_size" in summary:
                    arr_suffix = (
                        f"  arr_pool={summary.get('arr/pool_size', 0.0):.0f}"
                        f"  arr_uniq={summary.get('arr/n_unique_pool', 0.0):.0f}"
                        f"  arr_retry={summary.get('arr/retry_rate', 0.0):.3f}"
                        f"  arr_fb={summary.get('arr/fallback_rate', 0.0):.3f}"
                    )
                print(
                    f"[{rollout_idx:6d}] "
                    f"loss_p={policy_loss:+.4f}  loss_v={value_loss:.4f}  "
                    f"ret={mean_ret:+.4f}  lr={lr:.2e}  "
                    f"fps={fps:.0f}  elapsed={elapsed:.0f}s  "
                    f"kl_loss={kl_loss:+.4f}  approx_kl={approx_kl:+.4f}  "
                    f"kl_max={kl_log_ratio_max:.3f}  "
                    f"alpha={alpha:.4f}  H={entropy:.3f}  "
                    f"Hc={collect_entropy:.3f}  "
                    f"mkl={magnet_kl:+.4f}  n_upd={n_upd:.0f}  "
                    f"kept={policy_kept:.0f}  kept_mean={kept_mean:.0f}  "
                    f"kept_min={kept_min:.0f}  "
                    f"value_n={value_samples:.0f}  "
                    f"nan_skip={nan_skips:.0f}  grad_skip={grad_skips:.0f}"
                    f"{arr_suffix}{throughput}"
                )
            last_log_time = log_time
            last_log_rollout = final_rollout
            last_log_games = completed_games
            mc.reset()

        # Probe full opening probabilities at game boundaries, never per move.
        if opening_monitor is not None and opening_monitor.due(completed_games):
            opening_result = opening_monitor.check(trainer.policy,
                completed_games=completed_games, rollout=rollout_idx + 1)
            print(f"[opening] games={completed_games} "
                f"mass={opening_result['fixed']['max_conditional_source_mass']:.5f} "
                f"Hsrc={opening_result['fixed']['normalized_source_entropy']:.5f} "
                f"streak={opening_result['collapse_streak']} status={opening_result['status']}")
            if opening_result["status"] == "collapse":
                opening_collapse = True
                _stop_requested[0] = True
                path = save_checkpoint(trainer, cfg, rollout_idx + 1, cfg.save_dir,
                    arr_trainer=arr_trainer, belief_trainer=belief_trainer)
                with open(os.path.join(cfg.save_dir, "opening_collapse.json"), "w") as out:
                    json.dump(dict(opening_result, checkpoint=path), out, indent=2, allow_nan=False)
                print(f"[opening] COLLAPSE: evidence and checkpoint saved: {path}")
                break

        # ---- Periodic checkpoint (rank-0 only; others wait at barrier) ----
        save_due = ((completed_games >= next_game_save or game_target_reached)
                    if game_progress is not None else (rollout_idx + 1) % cfg.save_every == 0)
        if save_due:
            if game_progress is not None:
                next_game_save = (completed_games // cfg.save_every_games + 1) * cfg.save_every_games
            if is_rank0 or distributed_reference:
                ckpt_path = save_checkpoint(
                    trainer, cfg, rollout_idx + 1, cfg.save_dir,
                    arr_trainer=arr_trainer,
                    belief_trainer=belief_trainer,
                )
            last_saved_rollout = rollout_idx + 1
            if is_rank0:
                print(f"[train] Checkpoint saved: {ckpt_path}")
                if game_progress is not None:
                    with open(os.path.join(cfg.save_dir, "checkpoint_games.jsonl"), "a") as out:
                        out.write(json.dumps(dict(completed_games=completed_games,
                            crossed_milestone=(completed_games // cfg.save_every_games) * cfg.save_every_games,
                            rollout=rollout_idx + 1, checkpoint=ckpt_path,
                            opening_check=None if opening_monitor is None else opening_monitor.last_result)) + "\n")
                    if cfg.track_first_policy:
                        from junqi_rl.training.first_move_metrics import write_milestone
                        write_milestone(cfg.save_dir, ckpt_path, completed_games,
                            (completed_games // cfg.save_every_games) * cfg.save_every_games,
                            completed_games_before_journal=completed_games_before_journal,
                            recent_records=recent_first_moves)
                # Log config text once on first save
                if rollout_idx + 1 == cfg.save_every:
                    with open(cfg_path) as f:
                        logger.log_text("config/yaml", f.read(), step=rollout_idx)
            if is_distributed:
                dist.barrier()

        # ---- Periodic evaluation (rank-0 only; others wait) ----
        # Evaluate the actual learner policy used for collection.
        eval_due = cfg.eval_enabled and ((completed_games >= next_game_eval or game_target_reached)
                    if game_progress is not None else (rollout_idx + 1) % cfg.eval_every == 0)
        if eval_due:
            if game_progress is not None:
                next_game_eval = (completed_games // cfg.eval_every_games + 1) * cfg.eval_every_games
            eval_should_stop = torch.zeros(1, dtype=torch.long,
                                           device=device if device.type == "cuda" else "cpu")
            if is_rank0:
                print(f"[train] Evaluating (rollout {rollout_idx + 1})…")
                if game_progress is not None:
                    from junqi_rl.training.game_progress import capture_rng, restore_rng
                    eval_rng_state = capture_rng(rng)
                try:
                    eval_seed = cfg.eval_game_seed
                    # A fixed seed per game covers the first and all later
                    # batches. Evaluation no longer mutates the global setup pool.
                    setup_seed = cfg.eval_setup_seed if cfg.eval_fixed_setup_pool else None
                    eval_records = []
                    eval_policy = trainer.policy
                    eval_policy.eval()
                    eval_belief_net = None
                    eval_belief_options = None
                    if (belief_enabled and rollout_idx >= cfg.belief.warmup_rollouts
                            and belief_trainer.num_train_step >= cfg.belief.min_train_updates):
                        eval_belief_net = belief_trainer.net
                        eval_ramp = (min(1.0, (rollout_idx - cfg.belief.warmup_rollouts + 1)
                                         / cfg.belief.neural_ramp_rollouts)
                                     if cfg.belief.neural_ramp_rollouts else 1.0)
                        eval_belief_options = dict(
                            chunk_size=cfg.belief.infer_chunk_size,
                            neural_weight=cfg.belief.neural_weight * eval_ramp,
                            max_kl=cfg.belief.max_kl_to_rules,
                            rule_only_input=cfg.belief.rule_only_input,
                            max_policy_kl=cfg.belief.max_policy_kl_on_refresh,
                            min_entropy_ratio=cfg.belief.min_policy_entropy_ratio,
                        )
                    eval_belief_kwargs = dict(belief_net=eval_belief_net,
                        belief_refresh_steps=cfg.env.steps_per_env * cfg.belief.refresh_every,
                        belief_options=eval_belief_options)
                    eval_metrics = evaluate_paired_vs_random(
                        eval_policy,
                        num_games=cfg.eval_num_games,
                        num_envs=cfg.env.num_envs,
                        use_gpu=cfg.env.use_gpu_rollout,
                        device=device,
                        seed=eval_seed, setup_seed=setup_seed, game_records=eval_records,
                        max_moves=cfg.env.max_num_moves,
                        autocast_dtype=cfg.ppo.get_dtype(),
                        greedy=True,
                        **eval_belief_kwargs,
                    )
                    eval_metrics["eval/game_seed"] = float(eval_seed)
                    eval_metrics["eval/greedy"] = 1.0
                    from junqi_rl.analysis.protocol import write_game_records
                    write_game_records(
                        os.path.join(cfg.save_dir, f"eval_{rollout_idx + 1:06d}_random.jsonl"),
                        eval_records,
                    )
                    if setup_seed is not None:
                        eval_metrics["eval/fixed_setup_seed"] = float(setup_seed)
                    logger.log(eval_metrics, step=rollout_idx)
                    win_rate = eval_metrics.get("eval/win_rate", 0.0)
                    loss_rate = eval_metrics.get("eval/loss_rate", 0.0)
                    draw_rate = eval_metrics.get("eval/draw_rate", 0.0)
                    ongoing_rate = eval_metrics.get("eval/ongoing_rate", 0.0)
                    avg_len = eval_metrics.get("eval/avg_game_len", 0.0)
                    done_games = int(eval_metrics.get("eval/num_games", 0.0))
                    requested_games = int(eval_metrics.get("eval/requested_games", 0.0))
                    print(f"[eval]  win={win_rate:.3f}  loss={loss_rate:.3f}  "
                          f"draw={draw_rate:.3f}  ongoing={ongoing_rate:.3f}  "
                          f"avg_len={avg_len:.0f}  done={done_games}/{requested_games}  "
                          f"ci95=[{eval_metrics.get('eval/win_rate_ci95_low', 0.0):.3f}, "
                          f"{eval_metrics.get('eval/win_rate_ci95_high', 1.0):.3f}]")

                    if cfg.eval_baseline_ckpt:
                        baseline_games = cfg.eval_baseline_games or cfg.eval_num_games
                        h2h_seed = eval_seed + 17
                        h2h_records = []
                        h2h = evaluate_paired_head_to_head(
                            eval_policy,
                            _eval_baseline_policy,
                            num_games=baseline_games,
                            num_envs=cfg.env.num_envs,
                            device=device,
                            seed=h2h_seed, setup_seed=setup_seed, game_records=h2h_records,
                            max_moves=cfg.env.max_num_moves,
                            autocast_dtype=cfg.ppo.get_dtype(),
                            greedy=True,
                            **eval_belief_kwargs,
                        )
                        write_game_records(
                            os.path.join(cfg.save_dir, f"eval_{rollout_idx + 1:06d}_h2h.jsonl"),
                            h2h_records,
                        )
                        h2h["h2h/game_seed"] = float(h2h_seed)
                        h2h["h2h/greedy"] = 1.0
                        logger.log(h2h, step=rollout_idx)
                        print(
                            f"[h2h]   vs_baseline  win={h2h.get('h2h/win_rate', 0.0):.3f}  "
                            f"loss={h2h.get('h2h/loss_rate', 0.0):.3f}  "
                            f"draw={h2h.get('h2h/draw_rate', 0.0):.3f}  "
                            f"score={h2h.get('h2h/score_completed', 0.0):.3f}  "
                            f"avg_len={h2h.get('h2h/avg_game_len', 0.0):.0f}  "
                            f"done={int(h2h.get('h2h/num_games', 0.0))}/"
                            f"{int(h2h.get('h2h/requested_games', 0.0))}  "
                            f"ci95=[{h2h.get('h2h/win_rate_ci95_low', 0.0):.3f}, "
                            f"{h2h.get('h2h/win_rate_ci95_high', 1.0):.3f}]"
                        )

                        if game_progress is not None:
                            from junqi_rl.analysis.protocol import paired_score_interval
                            paired = paired_score_interval(h2h_records, seed=h2h_seed)
                            paired.update(completed_training_games=completed_games,
                                baseline_checkpoint=cfg.eval_baseline_ckpt, rollout=rollout_idx + 1,
                                wins=h2h["h2h/wins"], losses=h2h["h2h/losses"], draws=h2h["h2h/draws"])
                            with open(os.path.join(cfg.save_dir, f"paired_h2h_{rollout_idx+1:06d}.json"), "w") as out:
                                json.dump(paired, out, indent=2)
                            print(f"[h2h-paired] score={paired['score']:.3f} ci95=[{paired['score_ci95_low']:.3f}, {paired['score_ci95_high']:.3f}] layouts={paired['layout_pairs']}")
                        if arr_enabled:
                            from junqi_rl.analysis.arrangement_eval import evaluate_arrangement_agent
                            agent_result, agent_records = evaluate_arrangement_agent(
                                eval_policy, _eval_baseline_policy, arr_net,
                                num_games=baseline_games, num_envs=cfg.env.num_envs, device=device,
                                seed=eval_seed + 100_019, max_moves=cfg.env.max_num_moves,
                                autocast_dtype=cfg.ppo.get_dtype())
                            agent_result.update(completed_training_games=completed_games
                                if game_progress is not None else None,
                                baseline_checkpoint=cfg.eval_baseline_ckpt, rollout=rollout_idx + 1)
                            with open(os.path.join(cfg.save_dir, f"agent_h2h_{rollout_idx+1:06d}.json"), "w") as out:
                                json.dump(agent_result, out, indent=2)
                            write_game_records(os.path.join(cfg.save_dir,
                                f"agent_h2h_{rollout_idx+1:06d}_games.jsonl"), agent_records)
                            print(f"[agent-h2h] score={agent_result['score']:.3f} "
                                  f"commander_hq_rate={agent_result['commander_hq_rate']:.3f}")
                        h2h_score = completed_evaluation_score(h2h, prefix="h2h")
                        if h2h_score is not None and h2h_score > _best_h2h_score:
                            _best_h2h_score = h2h_score
                            best_h2h_path = save_checkpoint(
                                trainer, cfg, rollout_idx + 1, cfg.save_dir,
                                arr_trainer=arr_trainer,
                                belief_trainer=belief_trainer,
                            )
                            best_h2h_link = os.path.join(
                                cfg.save_dir, "ckpt_best_h2h.pt"
                            )
                            update_checkpoint_alias(
                                best_h2h_path, best_h2h_link, copy_fallback=True
                            )
                            best_link = os.path.join(cfg.save_dir, "ckpt_best.pt")
                            update_checkpoint_alias(
                                best_h2h_path, best_link, copy_fallback=True
                            )
                            print(
                                f"[train] New best baseline H2H "
                                f"score={h2h_score:.3f}; saved {best_h2h_link}"
                            )

                    if (
                        requested_games > 0
                        and done_games == requested_games
                        and ongoing_rate == 0.0
                        and win_rate > _best_random_win_rate
                    ):
                        _best_random_win_rate = win_rate
                        best_random_path = save_checkpoint(
                            trainer, cfg, rollout_idx + 1, cfg.save_dir,
                            arr_trainer=arr_trainer,
                            belief_trainer=belief_trainer,
                        )
                        best_random_link = os.path.join(
                            cfg.save_dir, "ckpt_best_random.pt"
                        )
                        update_checkpoint_alias(
                            best_random_path,
                            best_random_link,
                            copy_fallback=True,
                        )
                        if not cfg.eval_baseline_ckpt:
                            best_link = os.path.join(cfg.save_dir, "ckpt_best.pt")
                            update_checkpoint_alias(
                                best_random_path,
                                best_link,
                                copy_fallback=True,
                            )
                        print(
                            f"[train] New best vs-random win={win_rate:.3f}; "
                            f"saved {best_random_link}"
                        )

                    # Early-stop logic stays on rank 0 only; the verdict is
                    # broadcast to all ranks below so every rank exits in sync.
                    if (
                        cfg.early_stop_win_rate > 0.0
                        and rollout_idx + 1 >= cfg.early_stop_min_rollout
                    ):
                        if win_rate < cfg.early_stop_win_rate:
                            _early_stop_low_streak += 1
                            print(f"[train] early-stop streak: "
                                  f"{_early_stop_low_streak}/{cfg.early_stop_patience} "
                                  f"(win_rate={win_rate:.3f} < "
                                  f"{cfg.early_stop_win_rate:.3f})")
                            if _early_stop_low_streak >= cfg.early_stop_patience:
                                print(f"[train] EARLY STOP: win_rate below "
                                      f"{cfg.early_stop_win_rate:.3f} for "
                                      f"{cfg.early_stop_patience} consecutive evals. "
                                      f"Saving final ckpt and exiting.")
                                save_checkpoint(
                                    trainer, cfg, rollout_idx + 1, cfg.save_dir,
                                    arr_trainer=arr_trainer,
                                    belief_trainer=belief_trainer,
                                )
                                eval_should_stop.fill_(1)
                        else:
                            _early_stop_low_streak = 0
                except Exception:
                    print("[train] Evaluation failed:")
                    traceback.print_exc()
                    if game_progress is not None:
                        raise
                finally:
                    if game_progress is not None:
                        restore_rng(eval_rng_state, rng)
                        eval_rng_state = None
            # Broadcast the should-stop flag to every rank so they all exit
            # the loop together. Without this, only rank 0 would see the
            # verdict and the others would deadlock at the next all-reduce.
            if is_distributed:
                dist.broadcast(eval_should_stop, src=0)
            if int(eval_should_stop.item()) == 1:
                _stop_requested[0] = True

        if game_target_reached:
            break

        # ---- Stop if requested; any rank's signal stops the complete group ----
        if distributed_reference:
            _stop_requested[0] = bool(distributed.global_count(_stop_requested[0], device))
        if _stop_requested[0]:
            if is_rank0 or distributed_reference:
                print("[train] Graceful stop: saving final checkpoint.")
                save_checkpoint(
                    trainer, cfg, rollout_idx + 1, cfg.save_dir,
                    arr_trainer=arr_trainer,
                    belief_trainer=belief_trainer,
                )
            if is_distributed:
                dist.barrier()
            break

    # ---- Final checkpoint ----
    if not _stop_requested[0] and last_saved_rollout != final_rollout:
        if is_rank0 or distributed_reference:
            final_path = save_checkpoint(
                trainer, cfg, final_rollout, cfg.save_dir,
                arr_trainer=arr_trainer,
                belief_trainer=belief_trainer,
            )
            print(f"[train] Training complete. Final checkpoint: {final_path}")
        if is_distributed:
            dist.barrier()

    if game_progress is not None:
        status = "opening_collapse" if opening_collapse else ("target_reached" if game_target_reached else ("interrupted" if _stop_requested[0] else "rollout_ceiling"))
        result = dict(global_progress, status=status,
            target_completed_games=cfg.target_completed_games, rollout=final_rollout,
            optimizer_updates=trainer.num_train_step,
            legacy_environment_steps=legacy_environment_steps,
            legacy_completed_games=None, elapsed_s=logger.elapsed())
        if is_rank0:
            with open(os.path.join(cfg.save_dir, "training_result.json"), "w") as out:
                json.dump(result, out, indent=2)
        if not game_target_reached and not _stop_requested[0]:
            raise RuntimeError("rollout safety ceiling reached before completed-game target")

    logger.close()
    if is_rank0:
        print(f"[train] Done. Total elapsed: {logger.elapsed():.1f}s")
    _cleanup_distributed()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args)
    if args.validate_only:
        print(yaml.safe_dump(_dataclass_to_dict(cfg), sort_keys=False))
        return
    train(cfg)


if __name__ == "__main__":
    main()
