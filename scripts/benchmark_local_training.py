"""Profile the reference move learner with real CPU boards and two Gloo ranks.

This exercises the production collector, same-seat buffer, filtering, Adam and
EMA. It uses frozen learned layouts and full observation storage. It does not
train a setup network or write checkpoints. Run in separate clean processes on
the two revisions, comparing the rank fingerprints as well as timings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from junqi_core.rules import PieceType
from junqi_rl.analysis.local_rollout import LocalRollout
from junqi_rl.training.checkpoint import load_evaluation_policy
from junqi_rl.training.config import TrainConfig, _dict_to_dataclass, load_yaml_config
from junqi_rl.training.game_progress import GameProgress
from junqi_rl.training.gpu_collector import collect_rollout_gpu_v2
from junqi_rl.training.ppo import PPOTrainer
from junqi_rl.training.rollout_gpu import RolloutBufferGPU


def fingerprint(obj):
    digest = hashlib.sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            digest.update(str((x.dtype, tuple(x.shape))).encode())
            digest.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for key in sorted(x):
                digest.update(repr(key).encode())
                visit(x[key])
        elif isinstance(x, (list, tuple)):
            for element in x:
                visit(element)
        else:
            digest.update(repr(x).encode())
    visit(obj)
    return digest.hexdigest()


def worker(rank, url, args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed + rank)
    rng = np.random.default_rng(args.seed + rank)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2,
                            timeout=timedelta(seconds=150))
    try:
        config = _dict_to_dataclass(TrainConfig, load_yaml_config(args.config))
        cfg = config.ppo
        cfg.net = config.net  # Match training.config.load_config after resolving YAML inheritance.
        policy = load_evaluation_policy(args.weights, weights="raw", device="cpu")
        if policy.cfg != cfg.net or cfg.return_perspective != "same_seat" or not cfg.train_chunk_size:
            raise ValueError("Supply the matching same-seat reference config and raw weights")
        trainer = PPOTrainer(policy, cfg, device="cpu")
        policy.track_first_policy = True
        layouts = json.loads(args.setups.read_text())[args.model]
        pool = [tuple(tuple(PieceType(p) for p in seat) for seat in layout) for layout in layouts]
        world = LocalRollout(args.envs, pool=pool)
        progress = GameProgress(args.envs, "cpu", track_first_policy=True, lineage_id="local-bench")
        buffer = RolloutBufferGPU(
            num_envs=args.envs, steps_per_env=args.steps, device="cpu", obs_global_dims=0,
            storage_mode="full_obs", random_opponent=False, outcome_td=True, csr_legal_mask=False,
            advantage_normalization=cfg.advantage_normalization, return_perspective=cfg.return_perspective,
            gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, td_lambda=cfg.td_lambda,
            adv_filt_thresh=cfg.adv_filt_thresh, adv_filt_rate=cfg.adv_filt_rate,
            adv_filter_scope=cfg.adv_filter_scope, value_sample_scope=cfg.value_sample_scope,
            minibatch_group=cfg.minibatch_group, timestep_order=cfg.timestep_order,
            advantage_history_steps=cfg.advantage_history_steps,
        )
        real_reduce = dist.all_reduce

        def measured_reduce(*values, **kw):
            nonlocal calls, reduce_s
            start = time.perf_counter()
            result = real_reduce(*values, **kw)
            reduce_s += time.perf_counter() - start
            calls += 1
            return result

        dist.all_reduce = measured_reduce
        rounds = []
        for i in range(args.rounds + 1):
            calls, reduce_s = 0, 0.
            dist.barrier()
            start = time.perf_counter()
            collect_rollout_gpu_v2(
                world, policy, buffer, device="cpu", seed_base=args.seed+10000*rank+i,
                reset_at_start=i == 0, reward_shaping=False, random_opponent=False,
                use_compile=False, autocast_dtype=torch.float32, act_chunk_size=cfg.act_chunk_size,
                game_progress=progress,
            )
            after_collect = time.perf_counter()
            metrics = trainer.train_epoch(buffer, rng=rng)
            after_update = time.perf_counter()
            records = progress.finish(i+1)
            end = time.perf_counter()
            if not metrics.get("train/num_updates"):
                raise RuntimeError("Empty epoch cannot measure optimizer throughput")
            result = dict(collect_s=after_collect-start, ppo_s=after_update-after_collect,
                          diagnostics_s=end-after_update, elapsed_s=end-start, reduce_s=reduce_s,
                          reductions=calls, updates=int(metrics["train/num_updates"]),
                          samples=int(metrics["rollout/n_policy_kept"]), metrics=metrics,
                          rollout=fingerprint([buffer.actions, buffer.log_probs, buffer.values,
                                               buffer.returns_, buffer.advantages_, buffer.ready_mask,
                                               progress.first_policy_stats, records]))
            if i:
                rounds.append(result)
            if rank == 0:
                print(i, {k: v for k, v in result.items() if k not in ("metrics", "rollout")}, flush=True)
        dist.all_reduce = real_reduce
        report = dict(rounds=rounds, parameters=fingerprint(trainer.policy.state_dict()),
                      optimizer=fingerprint(trainer.optimizer.state_dict()),
                      ema=fingerprint(trainer.ema.state_dict()), rng=fingerprint(torch.get_rng_state()))
        ranks = [None, None]
        dist.all_gather_object(ranks, report)
        if rank == 0:
            for key in ("parameters", "optimizer", "ema"):
                if ranks[0][key] != ranks[1][key]:
                    raise RuntimeError(f"Rank divergence in {key}")
            args.output.write_text(json.dumps(dict(
                torch=torch.__version__, steps=args.steps, envs_per_rank=args.envs,
                cpu_threads=args.threads, seed=args.seed, ranks=ranks,
                weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                setups_sha256=hashlib.sha256(args.setups.read_bytes()).hexdigest(),
                config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest()),
                indent=2, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "weights", "setups", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--model", default="baseline")
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.envs, args.rounds, args.threads) < 1 or args.steps < 5:
        parser.error("Use positive sizes and at least five plies for a same-seat return")
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=(Path(tmp, "gloo").as_uri(), args), nprocs=2)
