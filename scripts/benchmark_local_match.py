"""Time the same paired, seeded games in waves or rolling CPU board slots.

Use the frozen match manifest and its previously generated learned setups.
Both policies run on the selected device. The CPU performs v2 CDF sampling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from junqi_core.rules import PieceType
from junqi_rl.analysis.local_rollout import LocalRollout
from junqi_rl.analysis.random_eval import EvaluationPolicy, evaluate_paired_head_to_head
from junqi_rl.training.checkpoint import load_evaluation_policy


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def benchmark(args):
    specs = json.loads(args.manifest.read_text())
    layouts = json.loads(args.setups.read_text())
    pair = specs["pairs"][args.pair]
    names = (pair["first"], pair["second"])
    if pair["setups"] != "agent" or args.pairs * 2 > specs["games_per_condition"]:
        raise ValueError("Expected a frozen agent-setup protocol with enough games")
    policies = []
    for name in names:
        model = specs["models"][name]
        if file_hash(model["path"]) != model["sha256"]:
            raise ValueError(f"Checkpoint mismatch for {name}")
        weights = specs["variants"][name]["weights"]
        net = load_evaluation_policy(model["path"], device=args.device, weights=weights)
        width = min(args.envs, args.pairs) if torch.device(args.device).type == "mps" else None
        policies.append(EvaluationPolicy(net, batch_width=width))

    def setup(game_id, team):
        return tuple(tuple(PieceType(x) for x in layouts[names[int(seat % 2 != team)]][game_id][seat])
                     for seat in range(4))

    traces = {}
    move_count = 0

    class TracedBoards(LocalRollout):
        def reset_evaluation_lanes(self, lanes, seed_base, *, setups=None):
            super().reset_evaluation_lanes(lanes, seed_base, setups=setups)
            if not hasattr(self, "keys"):
                self.keys = [None] * self.num_envs
            for offset, i in enumerate(lanes):
                game = seed_base - specs["setup_seed"] + offset
                key = f"{game}/{hashlib.sha256(self.boards[i].piece_type_arr.tobytes()).hexdigest()}"
                if key in traces:
                    raise ValueError(f"Duplicate game and layout {key}")
                self.keys[i] = key
                traces[key] = []

        def step_device_torch(self, actions, acting):
            nonlocal move_count
            for i, board in enumerate(self.boards):
                if not self.finished(board):
                    traces[self.keys[i]].append((board.turn.value, int(actions[i])))
                    move_count += 1
                    if move_count % 1000 == 0:
                        print(f"played {move_count} plies", flush=True)
            return super().step_device_torch(actions, acting)

    def run(n, limit, rolling):
        nonlocal move_count
        move_count = 0
        records = []
        traces.clear()
        for policy in policies:
            policy.rows = 0
            policy.physical_rows = 0
        start = time.perf_counter()
        metrics = evaluate_paired_head_to_head(
            *policies, num_games=2*n, num_envs=args.envs, seed=specs["game_seed"],
            setup_seed=specs["setup_seed"], setup_factory=setup, greedy=False,
            device="cpu", max_moves=limit, game_records=records, rolling=rolling,
            rollout_factory=TracedBoards,
        )
        elapsed = time.perf_counter() - start
        moves = sum(r["moves"] for r in records)
        if len(records) != 2*n or move_count != moves:
            raise RuntimeError("Game accounting mismatch")
        if rolling and sum(p.rows for p in policies) != moves:
            raise RuntimeError("Rolling evaluation must compute exactly one policy row per move")
        ordered = sorted(records, key=lambda r: (r["game_id"], r["first_team"]))
        trace_hash = hashlib.sha256(json.dumps(traces, sort_keys=True).encode()).hexdigest()
        return dict(rolling=rolling, seconds=elapsed, plies=moves, games=len(records),
                    inference_rows=sum(p.rows for p in policies),
                    physical_rows=sum(p.physical_rows for p in policies), trace_sha256=trace_hash,
                    metrics=metrics, records=ordered)

    for mode in dict.fromkeys(args.order):
        run(min(args.envs, args.pairs), 4, mode == "B")
    results = []
    for mode in args.order:
        result = run(args.pairs, specs["max_moves"], mode == "B")
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k not in ("records", "metrics")}), flush=True)
        args.output.write_text(json.dumps(dict(device=args.device, torch=torch.__version__,
            manifest_sha256=file_hash(args.manifest), setups_sha256=file_hash(args.setups),
            slots=args.envs, cpu_threads=args.threads, results=results), indent=2, allow_nan=False) + "\n")
        if any(result[k] != results[0][k] for k in ("trace_sha256", "records", "metrics")):
            raise RuntimeError("A/B diverged: compare the first mismatched trace before accepting timings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("setups", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--envs", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--order", choices=("A", "B", "AB", "BA", "ABBA"), default="ABBA")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.pairs, args.envs, args.threads) < 1:
        parser.error("Pairs, slots and CPU threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    benchmark(args)
