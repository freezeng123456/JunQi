"""Rolling and fixed evaluations must share game IDs, setups and per-ply RNG."""
from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi_core.rules import ShowMode
from junqi_core.setup import generate_random_setup
from junqi_core.state import GameState
from junqi_rl.analysis.random_eval import evaluate_paired_head_to_head
from junqi_rl.gpu_rollout import GpuRollout


class Policy:
    identity_encoding = "known_only"
    uses_global_summary = False

    def __init__(self, direction):
        self.direction = direction
        self.rows = 0

    def eval(self):
        return self

    def __call__(self, spatial, global_, legal, *, actions):
        self.rows += len(legal)
        scores = self.direction * torch.arange(legal.shape[1]).float() / 20
        scores = scores.expand_as(legal).masked_fill(~legal, -torch.inf)
        return {"log_probs": scores.log_softmax(-1)}


class Boards:
    """Irregular finishes, skipped seats, ties and one unfinished game per side."""

    backend = "test"

    def __init__(self, num_envs, traces, **kwargs):
        self.state = self
        self.ids = np.zeros(num_envs, dtype=np.int64)
        self.moves = np.zeros(num_envs, dtype=np.int64)
        self.done = np.ones(num_envs, dtype=bool)
        self.traces = traces

    def reset(self, seed_base, *, setups):
        self.reset_evaluation_lanes(np.arange(len(self.ids)), seed_base, setups=setups)

    def reset_evaluation_lanes(self, lanes, seed_base, *, setups):
        for offset, (lane, key) in enumerate(zip(lanes, setups, strict=True)):
            game, team = key
            assert key not in self.traces
            assert seed_base + offset == game + 73
            self.traces[key] = []
            self.team = team
            self.ids[lane] = game
            self.moves[lane] = 0
            self.done[lane] = False

    def copy_to_host(self):
        return dict(piece_type_arr=np.repeat(self.ids, 120), move_counter=self.moves,
                    moves_since_last_combat=self.moves)

    def turn_torch(self):
        return torch.from_numpy((self.moves + self.ids % 3) % 4).to(torch.int8)

    def build_acting_seat_observation_torch(self, acting):
        return acting[:, None].float(), torch.empty(len(acting), 0)

    def legal_mask_canonical_torch_device(self, acting):
        return (~torch.from_numpy(self.done))[:, None].expand(-1, 31)

    def step_device_torch(self, actions, acting):
        for i in np.flatnonzero(~self.done):
            key = int(self.ids[i]), self.team
            self.traces[key].append((int(acting[i]), int(actions[i])))
            self.moves[i] += 1
            duration = [8, 1, 3, 2, 4, 12, 1][self.ids[i]]
            self.done[i] = self.moves[i] >= duration
        return dict(terminated=torch.from_numpy(self.done), draw=torch.from_numpy(self.ids == 4),
                    winner_team=torch.from_numpy(self.ids % 2))

    def update_beliefs_device(self, result, acting):
        pass


@pytest.mark.parametrize("greedy", [False, True])
def test_rolling_pairs_keep_trajectories_and_skip_inactive_or_wrong_team(greedy):
    def run(rolling, lanes):
        policies = Policy(1), Policy(-1)
        traces, records = {}, []
        metrics = evaluate_paired_head_to_head(
            *policies, num_games=14, num_envs=lanes, device="cpu", max_moves=9,
            seed=1201, setup_seed=73, greedy=greedy, game_records=records, rolling=rolling,
            setup_factory=lambda game, team: (game, team),
            rollout_factory=lambda **kw: Boards(traces=traces, **kw),
        )
        effective = sum(r["moves"] for r in records)
        evaluated = sum(policy.rows for policy in policies)
        assert (evaluated == effective) if rolling else (evaluated >= 2 * effective)
        assert metrics["h2h/ongoing"] == 2
        assert metrics["h2h/draws"] == 2
        assert len(traces) == len(records) == 14
        assert all(r["backend"] == "test" for r in records)
        return metrics, records, traces

    reference = run(False, 3)
    for lanes in (1, 2, 3, 5, 7):
        assert run(True, lanes) == reference


def test_refill_preserves_live_native_arrays_and_resets_combat_memory():
    # Emulate the native checkpoint transfer on CPU. Match a subset of the
    # actual pointer fields, including state that ordinary copy_to_host omits.
    fields = {
        "d_piece_type_arr": np.zeros((3, 120), dtype=np.int8),
        "d_cell_piece_id_per_piece": np.zeros((3, 120), dtype=np.int16),
        "d_move_history": np.ones((3, 64), dtype=np.int16),
        "d_cm_direct_lo": np.ones((3, 480), dtype=np.uint64),
        "d_cm_rank_floor_step": np.ones((3, 480), dtype=np.int16),
        "d_observer_seats": np.tile(np.arange(4, dtype=np.int8), (3, 1)),
        "d_zobrist": np.zeros((3, 1), dtype=np.int64),
        "d_terminated": np.ones((3, 1), dtype=bool),
        "d_winner_team": np.ones((3, 1), dtype=np.int8),
    }
    fields["d_terminated"][1] = False
    output = {}
    world = GpuRollout.__new__(GpuRollout)
    world.num_envs = 3
    world.known_only = True
    world.show_mode = ShowMode.DARK
    world.state = SimpleNamespace(
        checkpoint_to_host=lambda: {"arrays": {k: v.flatten() for k, v in fields.items()}},
        checkpoint_from_host=lambda state: output.update(state["arrays"]),
    )
    world.reset_evaluation_lanes([2, 0], seed_base=501)
    for key, original in fields.items():
        np.testing.assert_array_equal(output[key].reshape(original.shape)[1], original[1])
    for offset, lane in enumerate((2, 0)):
        board = GameState.new_game(generate_random_setup(random.Random(501 + offset)))
        np.testing.assert_array_equal(output["d_piece_type_arr"].reshape(3, 120)[lane], board.piece_type_arr)
        assert output["d_zobrist"][lane] == board.zobrist
        assert not output["d_terminated"][lane]
        assert output["d_winner_team"][lane] == -1
        for field in ("d_move_history", "d_cm_direct_lo"):
            assert not output[field].reshape(3, -1)[lane].any()
        assert (output["d_cm_rank_floor_step"].reshape(3, -1)[lane] == -1).all()
    np.testing.assert_array_equal(output["d_observer_seats"], fields["d_observer_seats"].flatten())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and the native board extension")
@pytest.mark.parametrize("agent_setups", [False, True])
def test_native_refill_matches_full_reset_and_does_not_touch_other_games(agent_setups):
    pytest.importorskip("junqi_cuda")
    world = GpuRollout(3, include_global=False, identity_encoding="known_only")
    world.reset(seed_base=100)
    acting = world.turn_torch().clone()
    actions = world.legal_mask_canonical_torch_device(acting).int().argmax(-1).int()
    world.step_device_torch(actions, acting)
    before = world.state.checkpoint_to_host()["arrays"]
    setups = ([generate_random_setup(random.Random(i)) for i in (41, 57)] if agent_setups else None)
    world.reset_evaluation_lanes([2, 0], seed_base=700, setups=setups)
    actual = world.state.checkpoint_to_host()["arrays"]
    reference = GpuRollout(2, include_global=False, identity_encoding="known_only")
    reference.reset(seed_base=700, setups=setups)
    expected = reference.state.checkpoint_to_host()["arrays"]
    for key, values in actual.items():
        rows = values.reshape(3, -1)
        np.testing.assert_array_equal(rows[1], before[key].reshape(3, -1)[1], err_msg=key)
        np.testing.assert_array_equal(rows[[2, 0]], expected[key].reshape(2, -1), err_msg=key)


def test_local_rules_backend_refills_at_configured_limit():
    from junqi_rl.analysis.local_rollout import LocalRollout

    def run(rolling):
        records = []
        policies = Policy(1), Policy(-1)
        result = evaluate_paired_head_to_head(
            *policies, num_games=10, num_envs=2, device="cpu", max_moves=5,
            seed=31, setup_seed=70, greedy=False, game_records=records,
            rolling=rolling, rollout_factory=LocalRollout,
        )
        assert len(records) == 10
        assert all(r["backend"] == "cpu" and r["moves"] == 5 for r in records)
        assert all(r["termination_reason"] == "total_move_limit" for r in records)
        assert sum(p.rows for p in policies) == (50 if rolling else 100)
        return result, records

    assert run(True) == run(False)


def test_fixed_inference_width_preserves_close_cdf_decisions():
    """A narrow batch can move the CDF across the exact same game counter."""
    from junqi_rl.analysis.random_eval import EvaluationPolicy, _game_uniform, _policy_actions

    seeds = torch.tensor([2026120312])
    threshold = _game_uniform(seeds, 444, 2, dtype=torch.float64).item()

    class ShapeSensitivePolicy(torch.nn.Module):
        uses_global_summary = False
        identity_encoding = "known_only"

        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(()))

        def forward(self, spatial, global_, legal, *, actions):
            p = threshold + (5e-7 if len(spatial) == 1 else -5e-7)
            return {"log_probs": torch.tensor([p, 1-p]).log().expand_as(legal)}

    def action(width, count):
        model = EvaluationPolicy(ShapeSensitivePolicy(), batch_width=width)
        result = _policy_actions(model, torch.zeros(count, 1), torch.empty(count, 0),
                                 torch.ones(count, 2, dtype=torch.bool), seeds.expand(count),
                                 444, False, stream=2)
        assert model.rows == len(result) == count
        assert model.physical_rows == (width or count)
        return int(result[0])

    assert action(None, 1) != action(None, 3)
    assert action(3, 1) == action(3, 3)
