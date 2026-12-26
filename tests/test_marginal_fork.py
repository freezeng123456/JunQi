"""Warm fork of a reference milestone with no optimizer or simulator snapshots."""
from dataclasses import asdict, replace

import pytest
import torch

from junqi_rl.checkpoint_compat import current_checkpoint_metadata
from junqi_rl.networks.arrangement_net import ArrangementNet, ArrangementNetConfig
from junqi_rl.networks.junqi_net import JunqiNet, JunqiNetConfig
from junqi_rl.training.arr_ppo import ArrangementPPOConfig, ArrangementPPOTrainer
from junqi_rl.training.ppo import PPOConfig, PPOTrainer
from junqi_rl.training.public_marginal import MarginalSupervisor, init_from_reference_export


@pytest.fixture
def fork():
    net = JunqiNetConfig(backbone="ataraxos", embed_dim=16, depth=1, n_head=2,
                         action_key_dim=16, use_global_summary=False, identity_encoding="known_only")
    arr = ArrangementNetConfig(depth=1, embed_dim=16, n_head=2, seat_conditioning=False)
    baseline = JunqiNet(net)
    parent = dict(
        policy=baseline.state_dict(), checkpoint_meta=current_checkpoint_metadata(baseline),
        train_cfg=dict(reference_profile="ataraxos_v100_distributed", net=asdict(net)),
        capabilities=dict(training_resume=False, move_inference=True, setup_inference=True),
        ema=dict(model=JunqiNet(net).state_dict(), updates=7, decay=.999),
        completed_games=89, num_rollout=7, num_train_step=211,
        arrangement=dict(trainer=dict(net=ArrangementNet(arr).state_dict(), total_batches=41,
                                      ema=dict(model=ArrangementNet(arr).state_dict(), updates=7, decay=.999))),
    )
    child = replace(net, marginal_identity=True)
    move = PPOTrainer(JunqiNet(child), PPOConfig(net=child, ema_decay=.999), device="cpu")
    setup = ArrangementPPOTrainer(ArrangementNet(arr), ArrangementPPOConfig(ema_decay=.999))
    return move, setup, parent


def test_marginal_fork_preserves_actors_and_clocks_with_new_optimizers(fork):
    move, setup, parent = fork
    aux = MarginalSupervisor(move.policy)
    initial = {k: t.clone() for k, t in aux.model.state_dict().items()}
    rng = torch.get_rng_state()
    assert init_from_reference_export(move, setup, parent) == 89
    assert torch.equal(rng, torch.get_rng_state())
    for actor, source in ((move.policy, parent["policy"]), (move.ema.model, parent["ema"]["model"])):
        current = actor.state_dict()
        assert all(torch.equal(current[k], v) for k, v in source.items())
        assert not any(k.startswith("marginal") for k in source)
        assert not torch.count_nonzero(actor.marginal_proj.weight)
        torch.testing.assert_close(actor.marginal.state_dict(), initial, rtol=0, atol=0)
    saved = parent["arrangement"]["trainer"]
    torch.testing.assert_close(setup.net.state_dict(), saved["net"], rtol=0, atol=0)
    torch.testing.assert_close(setup.ema.state_dict(), saved["ema"], rtol=0, atol=0)
    assert move.num_rollout == move.ema.updates == setup.ema.updates == 7
    assert (move.num_train_step, setup._total_batches, aux.updates) == (211, 41, 0)
    assert not (move.optimizer.state or setup.optim.state or aux.optim.state)


def test_marginal_fork_rejects_incompatible_sources(fork):
    move, setup, parent = fork
    for changes in (dict(optimizer={}), dict(runtime_state={}), dict(belief={}),
                    dict(checkpoint_meta={}), dict(completed_games=0), dict(ema=None),
                    dict(train_cfg=dict(parent["train_cfg"], reference_profile="ataraxos_marginal_distributed"))):
        with pytest.raises(ValueError):
            init_from_reference_export(move, setup, dict(parent, **changes))


def test_reference_fork_keeps_counts_once_but_starts_clean_live_games():
    from junqi_rl.training.distributed_reference import merge_summaries
    from junqi_rl.training.game_progress import GameProgress

    parent = dict(completed_games=10, tracked_environment_steps=614400,
                  total_completed_game_moves=1000, termination_reasons={"team_victory": 10},
                  winners={"0": 6, "1": 4}, first_action_counts={"129": 10}, first_source_counts={"1": 10})
    for world_size in (8, 16):
        summaries = []
        for rank in range(world_size):
            game = GameProgress(1536 // world_size, "cpu", lineage_id="fork", track_arrangements=True)
            game.inherit_reference_totals(parent, rank=rank, world_size=world_size)
            assert not game.initialized and not game.pool_history and not game.serial.any()
            assert (game.first_actions == -1).all()
            restored = GameProgress(game.num_envs, "cpu", track_arrangements=True)
            restored.load_state_dict(game.state_dict())
            summaries.append(restored.summary())
        total = merge_summaries(summaries)
        for key in ("completed_games", "tracked_environment_steps", "total_completed_game_moves", "winners"):
            assert total[key] == parent[key]
        assert total["first_action_counts"] == {129: 10}
