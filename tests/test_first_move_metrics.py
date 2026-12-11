from collections import deque
import copy
import json
from types import SimpleNamespace

import pytest
import torch

from junqi_rl.training.first_move_metrics import (
    POLICY_FIELDS, RECENT_GAME_LIMIT, journal_start, policy_statistics, summarize_games, write_milestone,
)
from junqi_rl.training.game_progress import GameProgress


def test_conditional_policy_entropy_is_not_mixed_board_entropy():
    # Opposite deterministic decisions can look diverse after aggregation.
    p = torch.tensor([[1., 0, 0, 0], [0., 0, 0, 1.]])
    legal = torch.ones_like(p, dtype=torch.bool)
    before = torch.get_rng_state()
    stats = policy_statistics(p, legal, torch.zeros(2))
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(stats[:, 5], torch.zeros(2))
    assert torch.equal(stats[:, 6], torch.ones(2))
    uniform = policy_statistics(torch.full((2, 4), .25), legal,
                                torch.full((2,), 4.).log())
    torch.testing.assert_close(uniform[:, 1], torch.ones(2))
    torch.testing.assert_close(uniform[:, 5], torch.ones(2))
    torch.testing.assert_close(uniform[:, 6], torch.full((2,), .5))


def test_first_policy_survives_game_spanning_rollouts_and_resume():
    setups = torch.arange(240).reshape(2, 120).numpy()
    world = SimpleNamespace(setup_pool_revision=1, setup_pool_hashes=lambda: ['a', 'b'],
        setup_pool_snapshot=lambda: setups,
        move_counter_torch=lambda: torch.tensor([1, 2]),
        moves_since_last_combat_torch=lambda: torch.zeros(2),
        state=SimpleNamespace(max_num_moves=4000))
    g = GameProgress(2, 'cpu', track_arrangements=True, track_first_policy=True)
    g.begin(world, 1, reset_seed=10)
    first = torch.arange(20).reshape(2, 10).float()
    g.record_action(torch.tensor([129, 258]), torch.ones(2, dtype=torch.bool), policy_stats=first)
    state = copy.deepcopy(g.state_dict())
    resumed = GameProgress(2, 'cpu', track_arrangements=True, track_first_policy=True)
    resumed.load_state_dict(state)
    assert resumed.pool_revision == 1 and resumed.pool_hashes == ['a', 'b']
    resumed.begin(world, 1, reset_seed=999)
    resumed.record_action(torch.tensor([777, 888]), torch.ones(2, dtype=torch.bool),
                          policy_stats=first + 100)
    fired = torch.ones(2, dtype=torch.bool)
    resumed.record(world, dict(winner_team=torch.zeros(2), draw=torch.zeros(2, dtype=torch.bool)), fired, 0)
    resumed.after_reset(world, fired, reset_seed=11)
    rows = resumed.finish(1)
    assert rows[0]['first_action'] == 129
    assert rows[1]['first_policy'] == dict(zip(POLICY_FIELDS, first[1].tolist()))
    assert (resumed.first_policy_stats == 0).all()
    # v5 state must retain arrangement history as well.
    state.update(version=5, track_first_policy=False)
    old = GameProgress(2, 'cpu', track_arrangements=True)
    old.load_state_dict(state)
    assert old.pool_hashes == ['a', 'b']


def test_source_counts_sum_multiple_actions_and_missing_metrics_are_visible():
    records = [dict(first_action=a) for a in [129, 130, 258, -1]]
    result = summarize_games(records)
    assert result['sources']['counts'] == {1: 2, 2: 1}
    assert result['missing_first_actions'] == 1
    assert result['missing_first_policy'] == 3
    assert result['sources']['top1'] == pytest.approx(2/3)


def test_chunked_act_preserves_statistics_order():
    from junqi_rl.training.gpu_collector import _policy_act
    class Policy:
        track_first_policy = True
        def act(self, sp, gl, lm):
            self._last_entropy_t = sp[:, 0]
            self._last_first_policy_stats = sp.repeat(1, 10)
            return sp[:, 0].int(), sp[:, 0], sp[:, 0]
    p = Policy()
    sp = torch.arange(7.).reshape(-1, 1)
    _policy_act(p, sp, sp, sp.bool(), chunk_size=3)
    torch.testing.assert_close(p._last_first_policy_stats, sp.repeat(1, 10))


def test_diagnostics_do_not_change_network_actions_or_rng():
    from junqi_rl.networks.junqi_net import JunqiNet, JunqiNetConfig
    net = JunqiNet(JunqiNetConfig(embed_dim=32, depth=1, n_head=4,
        cnn_channels=16, use_global_summary=False, identity_encoding='known_only')).eval()
    sp = torch.zeros(2, 317, 17, 17)
    gl = torch.empty(2, 0)
    mask = torch.zeros(2, 129*129, dtype=torch.bool)
    mask[:, [129, 130, 258, 259]] = True
    rng = torch.get_rng_state()
    with torch.no_grad():
        before = net.act(sp, gl, mask)
        end = torch.get_rng_state()
        torch.set_rng_state(rng)
        net.track_first_policy = True
        after = net.act(sp, gl, mask)
    assert torch.equal(end, torch.get_rng_state())
    for expected, actual in zip(before, after):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert net._last_first_policy_stats.shape == (2, 10)
    assert net._last_first_policy_stats.isfinite().all()


@pytest.mark.parametrize("previous", [0, 18_000_474])
def test_milestone_counts_only_games_in_the_local_journal(tmp_path, previous):
    assert journal_start(tmp_path, previous) == previous
    progress = tmp_path / "game_progress.jsonl"
    first = dict(rollout=10, completed_games=previous + 1)
    progress.write_text(json.dumps(first) + "\n")
    rows = [
        dict(lineage_id="test", game_id=i, ending_rollout=10 + i, first_action=129 + i)
        for i in range(2)
    ]
    journal = tmp_path / "training_games.jsonl"
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert journal_start(tmp_path, previous + 2) == previous

    first["completed_games_before_journal"] = previous
    progress.write_text(json.dumps(first) + "\n")
    assert journal_start(tmp_path, previous + 2) == previous
    args = (tmp_path, "checkpoint.pt", previous + 2, previous + 2)
    result = write_milestone(*args, completed_games_before_journal=previous)
    assert result["completed_games"] == previous + 2
    assert result["recorded_games"] == 2
    assert result["cumulative"]["sources"]["counts"] == {1: 2}
    journal.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="record count"):
        write_milestone(*args, completed_games_before_journal=previous)


def test_recent_opening_report_uses_only_the_bounded_window(tmp_path):
    rows = deque(maxlen=RECENT_GAME_LIMIT)
    rows.extend(dict(lineage_id="run", game_id=i, first_action=129 if i < 600 else 258)
                for i in range(5500))
    stats = write_milestone(tmp_path, "checkpoint.pt", 19_005_500, 19_000_000,
                            recent_records=rows)
    assert stats["schema"] == "junqi.actual-opening-window.v1"
    assert stats["recorded_games"] == stats["recent_5000"]["games"] == RECENT_GAME_LIMIT
    assert stats["recent_5000"]["sources"]["counts"] == {1: 100, 2: 4900}
    assert stats["recent_1000"]["sources"]["counts"] == {2: 1000}
    assert "cumulative" not in stats
    assert not (tmp_path / "training_games.jsonl").exists()


def test_deferred_diagnostics_only_reduce_live_openings(monkeypatch):
    from junqi_rl.networks.junqi_net import JunqiNet, JunqiNetConfig
    from junqi_rl.training import first_move_metrics
    from junqi_rl.training.gpu_collector import _policy_act

    policy = JunqiNet(JunqiNetConfig(embed_dim=32, depth=1, n_head=4,
        cnn_channels=16, use_global_summary=False, identity_encoding='known_only')).eval()
    policy.track_behavior_policy = policy.track_first_policy = True
    spatial = torch.randn(5, 317, 17, 17)
    global_ = torch.empty(5, 0)
    legal = torch.rand(5, 129 * 129) < 0.01
    legal[:, 0] = True
    before = torch.get_rng_state()
    expected = _policy_act(policy, spatial, global_, legal, chunk_size=2)
    end = torch.get_rng_state()
    expected_stats = policy._last_first_policy_stats.clone()
    expected_entropy = policy._last_entropy_t.clone()
    expected_behavior = policy._last_behavior_log_probs.clone()
    reduced = []

    def count_rows(probs, legal_mask, entropy):
        reduced.append(len(probs))
        return policy_statistics(probs, legal_mask, entropy)

    monkeypatch.setattr(first_move_metrics, "policy_statistics", count_rows)
    torch.set_rng_state(before)
    actual = _policy_act(policy, spatial, global_, legal, chunk_size=2, defer_first_policy=True)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(expected_entropy, policy._last_entropy_t)
    assert torch.equal(expected_behavior, policy._last_behavior_log_probs)
    assert not reduced

    progress = GameProgress(5, 'cpu', track_first_policy=True)
    progress.first_actions[1] = 111
    live = torch.tensor([False, True, True, False, True])
    for _ in range(2):
        progress.record_action(actual[0], live, behavior_log_probs=policy._last_behavior_log_probs,
                               legal_mask=legal, entropy=policy._last_entropy_t)
    assert torch.equal(torch.get_rng_state(), end)
    assert reduced == [2]
    assert torch.equal(progress.first_policy_stats[[2, 4]], expected_stats[[2, 4]])
    assert not progress.first_policy_stats[[0, 1, 3]].any()


def test_opening_window_preserves_events_across_resets_and_empty_windows():
    from junqi_rl.training.first_move_metrics import OpeningPolicyWindow

    # Run the CUDA staging algorithm on CPU as well. Exercise full resets,
    # no-op windows, multiple openings per lane and the partial final block.
    openings = torch.tensor([[0, 0, 1], [1, 1, 1], [1, 0, 0], [0, 0, 0],
                             [0, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=torch.bool)
    events = torch.empty(len(openings), 3, len(POLICY_FIELDS))
    current = torch.randn(3, len(POLICY_FIELDS))
    reference = current.clone()
    log_probs = torch.empty(3, 16)
    window = OpeningPolicyWindow(events, current, log_probs, budget_bytes=3 * 3 * 16 * 5)
    legal = torch.empty_like(log_probs, dtype=torch.bool)
    expected = []
    for fresh in openings:
        legal.copy_(torch.rand(3, 16) < .4)
        legal[:, 0] = True
        log_probs.copy_(torch.randn(3, 16).masked_fill(~legal, -1e9).log_softmax(1))
        entropy = -(log_probs.exp() * log_probs).sum(1)
        stats = policy_statistics(log_probs.exp(), legal, entropy)
        reference[fresh] = stats[fresh]
        expected.append(reference.clone())
        window.add(fresh, log_probs, legal, entropy)
    assert torch.equal(events, torch.stack(expected))
    assert torch.equal(current, expected[-1])
