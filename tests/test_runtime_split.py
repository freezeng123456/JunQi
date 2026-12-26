"""A 192 -> 96+96 migration at small fixture sizes, including in-flight decisions."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi_rl.training.advantage_history import AdvantageHistory
from junqi_rl.training.distributed_reference import merge_summaries
from junqi_rl.training.game_progress import GameProgress, setup_pool_index, setup_seat_indices
from junqi_rl.training.runtime_split import split_runtime
from junqi_rl.training.seat_pending import PendingSeatTransitions


def _source():
    n = 4
    pool = np.arange(13 * 120, dtype=np.int8).reshape(13, 120)
    native = dict(version=1, num_envs=n, max_num_moves=4000, arrays={
        "d_turn": np.arange(n, dtype=np.int8),
        "d_move_history": np.arange(n * 32 * 2, dtype=np.int16),
        "d_cm_chain_hi": np.arange(n * 4 * 120, dtype=np.uint64),
    })
    tracker = GameProgress(n, "cpu", track_arrangements=True, track_first_policy=True)
    tracker.begin(SimpleNamespace(setup_pool_hashes=lambda: list(map(str, range(len(pool)))),
                                  setup_pool_snapshot=lambda: pool), 1, reset_seed=731)
    tracker.initial_seed += torch.arange(n)
    tracker.serial[:] = torch.arange(n)
    tracker.first_actions[:] = torch.arange(n) + 400
    tracker.first_policy_stats[:, 0] = torch.arange(n)
    tracker.completed_games, tracker.environment_steps, tracker.total_game_moves = 6, 80, 58
    tracker.reasons.update(team_victory=5, no_combat_limit=1)
    tracker.winners.update({"0": 2, "1": 3, "-1": 1})
    tracker.first_action_counts[15] = tracker.first_source_counts[0] = 6

    pending = PendingSeatTransitions(n, "cpu", outcome_td=True)
    pending.valid.fill_(True)
    pending.valid[2, 1] = False
    pending.values[..., 1] = 1
    pending.obs_spatial[:, :, 0, 0, 0] = torch.arange(4 * n).view(4, n)
    pending.actions[:] = torch.arange(4 * n).view(4, n)
    chosen = pending.actions.long().unsqueeze(-1)
    pending.legal_mask.scatter_(-1, chosen, True)
    pending.behavior_log_probs.fill_(-torch.inf).scatter_(-1, chosen, 0.)
    history = AdvantageHistory(64)
    x = torch.arange(5 * n).view(5, n)
    history.append(values=torch.nn.functional.one_hot(x % 3, 3).float(),
                   rewards=torch.zeros_like(x).float(), seats=x % 4, valid=x >= 0, dones=x == 3)
    return dict(version=1, contract={"env": {"num_envs": n}}, boundary="after_optimizer_update",
                games=tracker.state_dict(), world=dict(version=1, native=native, setup_pool=pool),
                legacy_environment_steps=24, rng={}, arrangement_buffer={"rows": torch.arange(8)},
                seat_pending=pending.state_dict(compress=True), advantage_history=history.state_dict())


def test_halves_retain_live_lanes_pending_history_and_one_copy_of_counters():
    state = _source()
    target = {"env": {"num_envs": 2}}
    original = GameProgress(4, "cpu", track_arrangements=True, track_first_policy=True)
    original.load_state_dict(state["games"])
    cache = PendingSeatTransitions(4, "cpu", outcome_td=True)
    cache.load_state_dict(state["seat_pending"])
    parts = [split_runtime(state, half, target) for half in (0, 1)]
    assert sum(p["legacy_environment_steps"] for p in parts) == state["legacy_environment_steps"]
    for key, a in state["world"]["native"]["arrays"].items():
        np.testing.assert_array_equal(np.concatenate(
            [p["world"]["native"]["arrays"][key] for p in parts]), a)
    summaries = []
    for half, p in enumerate(parts):
        lanes = slice(2 * half, 2 * half + 2)
        assert p["contract"] == target and p["world"]["native"]["num_envs"] == 2
        np.testing.assert_array_equal(p["world"]["setup_pool"], state["world"]["setup_pool"])
        torch.testing.assert_close(p["arrangement_buffer"], state["arrangement_buffer"])
        tracker = GameProgress(2, "cpu", track_arrangements=True, track_first_policy=True)
        tracker.load_state_dict(p["games"])
        summaries.append(tracker.summary())
        for field in ("serial", "pool_generation", "first_actions", "first_policy_stats"):
            assert torch.equal(getattr(tracker, field), getattr(original, field)[lanes])
        for i, seed in enumerate(tracker.initial_seed.tolist()):
            old = 2 * half + i
            for select in (setup_pool_index, setup_seat_indices):
                assert select(i, seed, 13) == select(old, int(original.initial_seed[old]), 13)
        restored = PendingSeatTransitions(2, "cpu", outcome_td=True)
        restored.load_state_dict(p["seat_pending"])
        for key in cache.TENSOR_FIELDS:
            assert torch.equal(getattr(restored, key), getattr(cache, key)[:, lanes])
        history = AdvantageHistory(64)
        history.load_state_dict(p["advantage_history"], "cpu")
        for key, a in state["advantage_history"]["data"].items():
            assert torch.equal(history.data[key], a[:, lanes])
    combined = merge_summaries(summaries)
    for key, value in original.summary().items():
        assert combined[key] == value
    assert torch.equal(state["games"]["initial_seed"], original.initial_seed)


def test_halves_reject_bad_width_or_corrupted_compressed_payload():
    state = _source()
    with pytest.raises(ValueError, match="double-width"):
        split_runtime(state, 0, {"env": {"num_envs": 3}})
    state["seat_pending"]["behavior_log_probs"]["data"] += b"trailing"
    with pytest.raises(ValueError, match="compressed size"):
        split_runtime(state, 1, {"env": {"num_envs": 2}})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_live_checkpoint_round_trip_for_both_children():
    pytest.importorskip("junqi_cuda")
    from tests.test_same_seat_gpu import advance, components
    from junqi_rl.gpu_rollout import GpuRollout
    from junqi_rl.training.game_progress import capture_runtime, runtime_contract

    parts = components("compact_history", True, backbone="ataraxos")
    world, _, buffer, progress, rng, cfg = parts
    buffer.advantage_history = AdvantageHistory(40)
    advance(parts, 0, reset=True)
    state = capture_runtime(world, progress, rng, cfg, 0, rollout_buffer=buffer)
    cfg.env.num_envs = 2
    for half in (0, 1):
        shard = split_runtime(state, half, runtime_contract(cfg))
        child = GpuRollout(2, include_global=False, identity_encoding="known_only", max_num_moves=17)
        child.load_state_dict(shard["world"])
        arrays = child.state.checkpoint_to_host()["arrays"]
        for key, a in state["world"]["native"]["arrays"].items():
            np.testing.assert_array_equal(arrays[key], np.split(a, 2)[half])


def test_expand_rank_manifest_contract_rng_and_next_resume(monkeypatch, tmp_path):
    """Load original shards, then re-open the 16-way checkpoint without splitting again."""
    from argparse import Namespace
    from junqi_rl.training.config import load_config
    from junqi_rl.training.distributed_checkpoint import digest, load_runtime
    from junqi_rl.training.game_progress import capture_rng, runtime_contract, global_game_id

    src = load_config(Namespace(config='configs/v100_ataraxos_reference_8gpu.yaml'))
    dst = load_config(Namespace(config='configs/v100_ataraxos_reference_16gpu.yaml'))
    for cfg in (src, dst):
        w = cfg.distributed_world_size
        assert cfg.env.num_envs * cfg.env.steps_per_env * w == 614400
        assert cfg.arr.n_arr * w == 4000 and cfg.arr.ppo.batch_size * w == 1024
    # Use four live lanes per source rank in the fixture.
    src.env.num_envs = src.ppo.minibatch_size = 4
    dst.env.num_envs = dst.ppo.minibatch_size = 2
    seed = src.env.seed
    source = _source()
    source['rng'] = capture_rng(np.random.default_rng(1))
    source['rng']['torch_cuda'] = []
    checkpoint = tmp_path / 'train.pt'
    old = dict(version=2, world_size=8, shards=[], games=dict(completed_games=48))
    new = dict(version=2, world_size=16, shards=[], games=dict(completed_games=48))

    def save(state, manifest, rank):
        p = tmp_path / f"{manifest['world_size']}-{rank}.pt"
        torch.save(state, p)
        manifest['shards'].append(dict(rank=rank, file=p.name, sha256=digest(p),
                                       completed_games=state['games']['completed_games']))

    for rank in range(8):
        src.env.seed = seed + rank * 10000
        source['contract'] = runtime_contract(src)
        save(source, old, rank)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 16)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: rank)
    ids = []
    streams = []
    for rank in range(16):
        dst.env.seed = seed + (rank // 2) * 10000
        child = load_runtime(checkpoint, old, cfg=dst)
        assert child['contract'] == runtime_contract(dst)
        streams.append(child['rng']['torch_cpu'])
        for j, serial in enumerate(child['games']['serial'].tolist()):
            lane = (rank % 2) * 2 + j
            game_id = global_game_id(serial * 2 + j, rank, 16, 2, 2)
            assert game_id == global_game_id(serial * 4 + lane, rank // 2, 8, 4, 1)
            ids.append(game_id)
        save(child, new, rank)
    assert len(set(ids)) == 32
    assert sum(a['completed_games'] for a in new['shards']) == 48
    for rank in range(16):
        dst.env.seed = seed + (rank // 2) * 10000
        reloaded = load_runtime(checkpoint, new, cfg=dst)
        assert reloaded['games']['num_envs'] == 2
        assert torch.equal(streams[rank], reloaded['rng']['torch_cpu'])
        if rank % 2:
            assert not torch.equal(streams[rank], streams[rank-1])
    retry = load_runtime(checkpoint, old, cfg=dst)
    assert torch.equal(streams[15], retry['rng']['torch_cpu'])
    dst.ppo.gae_lambda = .25
    with pytest.raises(ValueError, match='contract mismatch'):
        load_runtime(checkpoint, old, cfg=dst)
    (tmp_path / old['shards'][7]['file']).write_bytes(b'broken')
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_runtime(checkpoint, old, cfg=dst)
