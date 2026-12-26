from copy import deepcopy
from datetime import timedelta
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from junqi_core.identity import TYPE_TO_INDEX
from junqi_core.observation import CHANNEL_LAYOUT, OBS_CHANNELS, ObservationBuilder
from junqi_core.rotation import world_to_canonical
from junqi_core.rules import PieceType, Seat, ShowMode
from junqi_core.setup import generate_random_setup
from junqi_core.state import GameState
from junqi_rl.networks.junqi_net import JunqiNet, JunqiNetConfig
from junqi_rl.networks.public_marginal import unknown_cells
from junqi_rl.training.public_marginal import MarginalSupervisor, marginal_env_ids, world_labels


def test_four_observers_hidden_labels_and_zero_initial_feedback():
    state = GameState.new_game(generate_random_setup(random.Random(576)), show_mode=ShowMode.DARK)
    builder = ObservationBuilder(include_global=False, identity_encoding="known_only")
    obs = torch.from_numpy(np.stack([builder.build(state, None, seat).spatial.copy() for seat in Seat]))
    cfg = JunqiNetConfig(backbone="ataraxos", use_global_summary=False, identity_encoding="known_only",
                         embed_dim=32, n_head=4, depth=1, action_key_dim=32)
    baseline = JunqiNet(cfg).eval()
    from dataclasses import replace
    model = JunqiNet(replace(cfg, marginal_identity=True)).eval()
    model.load_state_dict({**model.state_dict(), **baseline.state_dict()})
    soa = {k: np.tile(getattr(state, k), (4, 1)) for k in
           ("pos_x", "pos_y", "alive", "piece_seat_arr", "piece_type_arr")}
    targets = world_labels(soa, np.arange(4), np.arange(4))
    for seat in Seat:
        for pid in np.flatnonzero(state.alive):
            x, y = world_to_canonical(int(state.pos_x[pid]), int(state.pos_y[pid]), seat)
            expected = (-1 if state.piece_seat_arr[pid] == int(seat)
                        else TYPE_TO_INDEX[PieceType(int(state.piece_type_arr[pid]))])
            assert targets[int(seat), y, x] == expected
    cells = obs.flatten(2).index_select(2, model.on_board_idx).transpose(1, 2)
    assert unknown_cells(cells).sum(1).tolist() == [75]*4
    with torch.no_grad():
        for a, b in zip(baseline._encode(obs, None), model._encode(obs, None)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    trainer = MarginalSupervisor(model)
    fake_gpu_world = SimpleNamespace(state=SimpleNamespace(copy_to_host=lambda: soa))
    trainer.collect(rollout_world=fake_gpu_world, acting_t=torch.arange(4), spatial=obs, step=0)
    before = model.marginal.output[-1].weight.detach().clone()
    stats = trainer.update()
    assert stats["marginal/hidden_labels"] == 300 and torch.isfinite(torch.tensor(stats["marginal/nll"]))
    assert not torch.equal(model.marginal.output[-1].weight, before)
    with torch.no_grad():
        model.marginal_proj.weight.fill_(0.1)
        assert not torch.equal(model._encode(obs, None)[1], baseline._encode(obs, None)[1])


def test_global_marginal_schedule_preserves_eight_rank_indices():
    # Include the 24.5M checkpoint clock and wrap-around at a stratum boundary.
    for updates in (0, 58245, 58256):
        for step in range(0, 400, 37):
            old = (np.arange(16) + 17 * (updates + step)) % 192
            expected = np.concatenate([old + 192 * i for i in range(8)])
            for world in (1, 2, 4, 8, 16):
                n = 1536 // world
                parts = [marginal_env_ids(n, r, world, step, updates) for r in range(world)]
                if world == 8:
                    for part in parts:
                        np.testing.assert_array_equal(part, old)
                actual = np.concatenate([part + r * n for r, part in enumerate(parts)])
                np.testing.assert_array_equal(np.sort(actual), np.sort(expected))


def _marginal_split_worker(rank, rendezvous):
    """Two real Gloo workers split one of the eight legacy strata."""
    torch.set_num_threads(1)
    torch.manual_seed(73)
    policy = SimpleNamespace(marginal=torch.nn.Linear(OBS_CHANNELS, 12), on_board_idx=torch.arange(2))
    oracle = MarginalSupervisor(policy)
    learner = MarginalSupervisor(deepcopy(policy))
    oracle.updates = 58245
    learner.load_state_dict(deepcopy(oracle.state_dict()))

    # Two synthetic cells, with unequal numbers of labels in the two halves.
    ids = torch.arange(192)
    spatial = torch.zeros(192, OBS_CHANNELS, 1, 2)
    spatial[:, CHANNEL_LAYOUT['dark_teammate']] = 1
    spatial[96:, CHANNEL_LAYOUT['dark_teammate'], :, 1] = 0
    spatial[:, 0, 0, 0] = ids / 192
    labels = torch.stack((ids % 12, torch.where(ids < 96, 0, -1)), dim=1)
    for t in range(0, 400, 37):
        selected = (torch.arange(16) + 17 * (oracle.updates + t)) % 192
        oracle.samples.append((spatial[selected, :, 0].transpose(1, 2), labels[selected]))
    expected = oracle.update()

    soa = {key: np.zeros((96, 120), dtype=np.int32)
           for key in ("alive", "pos_x", "pos_y", "piece_type_arr", "piece_seat_arr")}
    soa['alive'][:, :2] = 1
    soa['piece_seat_arr'][:, :2] = int(Seat.NORTH)
    soa['piece_type_arr'][:, 0] = np.arange(96) % 12 + 2
    soa['piece_type_arr'][:, 1] = 2
    soa['pos_x'][:, 1] = 1
    local = spatial.chunk(2)[rank]
    world = SimpleNamespace(state=SimpleNamespace(copy_to_host=lambda: soa))
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        # Simulate ranks 0 and 1 of 16 for selection only. All reductions use Gloo.
        with patch.object(dist, 'get_world_size', return_value=16):
            for t in range(400):
                learner.collect(rollout_world=world, acting_t=torch.zeros(96, dtype=torch.long),
                                spatial=local, step=t)
        assert len(learner.samples) == 11
        assert any(batch is None for batch in learner.samples)
        actual = learner.update()
        assert actual['marginal/updates'] == 58256
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(learner.model.state_dict(), oracle.model.state_dict(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(learner.optim.state_dict(), oracle.optim.state_dict(), atol=1e-6, rtol=1e-6)
    finally:
        dist.destroy_process_group()


def test_split_marginal_update_matches_unsplit_with_empty_ranks(tmp_path):
    mp.spawn(_marginal_split_worker, args=(str(tmp_path / 'rendezvous'),), nprocs=2, join=True)
