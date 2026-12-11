# Measuring the reference trainer and paired evaluation

## What changed

In distributed reference training the row sampler passes its globally reduced
sample counts through to the learner. AdamW, gradient clipping and failure
checks still run at every logical update, including updates where a rank has
zero local samples. Each model reuses a temporary gradient reduction buffer.
SUM and MAX for reporting are batched separately at the end of the epoch.
The maximum is still taken across ranks per row before averaging over rows.
The threshold comes from the same global advantage history.

Only new games need source probabilities and top-two opening probabilities.
The collector reuses its behavior distribution. CUDA batches this diagnostic
in a temporary window of at most eight plies with the 192-environment
configuration (about 122 MiB). CPU filters immediately. Sampling, full-policy
entropy, and the four pending decisions for same-seat returns are unchanged.
The scratch window and gradient storage are excluded from checkpoints.

The regular training log retains per-rank `fps` and adds estimated global
plies/s, completed games/hour, and mean collection and learner wall times
over the logging interval. CUDA peak allocated memory is process-local.
Counts resume at the last restored game and rollout. Phase timings include
any synchronization implicit in those phases, without additional barriers.

## Run a paired evaluation

Pass `--rolling` to `scripts/evaluate_checkpoint_stages.py` or
`rolling=True` to `evaluate_paired_head_to_head` for known-only policies.
Reset each newly assigned lane using its game ID, including setup seed and
agent lineups. The sampling counter follows the game's ply and model stream.
A fixed wave still runs by default to support historical trace writers that
depend on whole-batch resets. Rolling mode has no effect on training.

For exact replay comparisons pass `--fixed-inference-width` in both runs.
Different matrix shapes can round a logit differently and cross the sampling
threshold even with identical seeds. A fixed width repeats a valid input row
and discards its predictions before sampling. The cost of this padding is
included in the timing. Compact mode can evaluate fewer physical rows, but
does not guarantee identical floating-point trajectories across batch shapes.

## Reproduce local timings

Set `PYTHONPATH` to the checkout. These commands take existing model files and
learned setups as inputs. Outputs contain timings, fingerprints and match
records. No weights are written.

```sh
export PYTHONPATH="$PWD"
python scripts/benchmark_local_training.py \
  configs/v100_ataraxos_reference_8gpu.yaml "$BASELINE_WEIGHTS" "$SETUPS" train.json \
  --envs 8 --steps 12 --threads 2 --rounds 3

python scripts/benchmark_local_match.py "$MATCH_MANIFEST" "$SETUPS" match.json \
  --device mps --pairs 6 --envs 3 --order BA
```

Training uses two local Gloo processes, the raw policy checkpoint, the
supplied PPO settings and frozen layouts. Optimizer and EMA start fresh.
It exercises actual CPU rules, sampling, returns, advantage filtering,
backpropagation and optimizer steps. Full observations replace CUDA history
reconstruction. It excludes layout learning, auxiliary identity supervision
and disk I/O. Discard one warm-up rollout per process. Use the slower rank
for each rollout and compare the same number of plies and optimizer updates.
The reduction timer is a subset of elapsed time and includes time waiting
for the other rank.

For a revision comparison use the same adapter and harness in both trees.
The reference before this patch needs the CPU full-observation constructor
guard relaxed in `RolloutBufferGPU`. No other learner changes are required.
Use A/B/B/A order and compare all per-rank rollout and final state hashes.

The match manifest supplies checkpoint paths, SHA-256 digests, weights,
sampling seeds and an agent-setup matchup. The setups JSON maps each model
name to its per-game four learned lineups. A runs the original two-policy
fixed waves and B runs the active-side scheduler. The script checks every
seat and action via a trace digest in addition to the full records. On a Mac
only policy inference uses Metal. The local MPS benchmark fixes the inference
width for both modes and reports physical rows including padding separately
from requested rows. The comparison measures the repository scheduler using
the same integer CDF and CPU rules in both modes.

## Cluster verification

Before drawing conclusions about CUDA or NCCL throughput, compare the same
number of production-sized rollouts on the same allocation. Check device
peak memory, matched restart state and the distributions of collection and
learner time. Also run the native lane refill tests on CUDA. The refill
currently snapshots the board batch on the host to reset selected rows.
Small policy batches can lose efficiency even while evaluating fewer rows.
