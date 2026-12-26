"""Split two logical setup pools across four CPU workers and compare to unsplit pools."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from junqi_rl.arrangement.buffer import ArrangementBuffer
from junqi_rl.arrangement.credits import credit_completed_games
from junqi_rl.arrangement.pool_upload import arrangements_to_pool
from junqi_rl.arrangement.sampling import generate_arrangements
from junqi_rl.networks.arrangement_net import ArrangementNet, ArrangementNetConfig
from junqi_rl.training.distributed_reference import objects, setup_epoch
from junqi_rl.training.setup_pair import SetupPair


def _buffer(result):
    buffer = ArrangementBuffer(storage_duration=11)
    buffer.add_arrangements(result.samples, result.values, result.ent_pred,
                            result.log_probs, result.seat_idx, step=0)
    return buffer


def _ids(samples, seats):
    return [(int(seat), tuple(row)) for seat, row in
            zip(seats.tolist(), samples.argmax(-1).tolist())]


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    logical = rank // 2
    torch.manual_seed(120)
    net = ArrangementNet(ArrangementNetConfig(depth=1, embed_dim=16, n_head=2,
                                               seat_conditioning=False))
    # Unsplit worker: full pool and one batch of credits for all completed games.
    seed = 754 + logical
    torch.manual_seed(seed)
    reference = generate_arrangements(500, net, rng_seed=seed)
    expected = _buffer(reference)
    pool = arrangements_to_pool(reference.samples, reference.seat_idx)
    assert pool.shape == (125, 120)
    if not logical:
        # One repeated lineup with unequal usage across ranks, and one lineup
        # re-paired across seats. The nine distinct ready rows split 5 + 4.
        layouts = pool[[0, 0, 0, 1, 1]]
        layouts[-1, :30] = pool[2, :30]
        outcomes = [0, 1, 0, -1, 0]
        split = 1
    else:
        # Second pair tests a nonzero broadcast source and an idle partner.
        layouts, outcomes, split = pool[:1], [1], 0
    records = [dict(winner_team=w) for w in outcomes]
    assert credit_completed_games(expected, layouts, records) == 4 * len(records)
    expected.process_data()

    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank,
                            world_size=4, timeout=timedelta(seconds=90))
    try:
        pair = SetupPair(True)
        assert pair.is_owner == (rank % 2 == 0)
        torch.manual_seed(seed if pair.is_owner else 9999)
        before = torch.get_rng_state()
        sampled = pair.generate(n_sample=250, model=net, rng_seed=seed)
        if not pair.is_owner:
            assert torch.equal(before, torch.get_rng_state())
        assert sampled.stats == reference.stats
        assert sampled.seat_idx.bincount().tolist() == [125] * 4
        for name in ('samples', 'values', 'ent_pred', 'log_probs', 'seat_idx', 'fallback_mask'):
            assert torch.equal(getattr(sampled, name), getattr(reference, name))
        buffer = _buffer(sampled)
        buffer.setup_pair = pair
        local = slice(None, split) if pair.is_owner else slice(split, None)
        credits = pair.credit(buffer, layouts[local], records[local])
        assert credits == 4 * len(records[local])
        assert sum(objects(credits)) == 24
        buffer.process_data()
        for name in buffer._reward_fields:
            assert torch.equal(getattr(buffer, name), getattr(expected, name))

        # Count the actual inputs to each optimizer step across all workers.
        seen = []
        def step(batch, stats):
            seen.extend(_ids(batch.arrangements, batch.seat_idx))
            stats['arr_train/n_batches'].append(1.)
            return True

        trainer = SimpleNamespace(cfg=SimpleNamespace(batch_size=1, num_epoch_per_train=2),
                                  _net_for_train=net, _step=step, ema=None, _grad_nan_skip_count=0)
        result = setup_epoch(trainer, buffer)
        assert result['arr_train/n_batches'] == 8  # 2 epochs x ceil(13 / 4)
        actual = [r for rows in objects(seen) for r in rows]
        mask = expected.ready_flags
        ids = _ids(expected.arrangements[mask], expected.seat_idx[mask])
        oracle = [r for rows in objects(ids if pair.is_owner else []) for r in rows]
        assert sorted(actual) == sorted(oracle * 2)
    finally:
        dist.destroy_process_group()


def test_split_setup_generates_once_merges_credits_and_does_not_duplicate_updates(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / 'rendezvous'),), nprocs=4, join=True)


def test_unsplit_pool_has_no_process_group_dependency():
    pair = SetupPair(False)
    assert pair.is_owner
    ready = torch.tensor([True, False, True])
    assert pair.ready_rows(ready) is ready
    assert pair.credit(None, np.empty((0, 120), dtype=np.int8), []) == 0
