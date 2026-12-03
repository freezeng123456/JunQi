import random
from types import SimpleNamespace

import numpy as np
import torch

from junqi_core.identity import TYPE_TO_INDEX
from junqi_core.observation import ObservationBuilder
from junqi_core.rotation import world_to_canonical
from junqi_core.rules import PieceType, Seat, ShowMode
from junqi_core.setup import generate_random_setup
from junqi_core.state import GameState
from junqi_rl.networks.junqi_net import JunqiNet, JunqiNetConfig
from junqi_rl.networks.public_marginal import unknown_cells
from junqi_rl.training.public_marginal import MarginalSupervisor, world_labels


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
