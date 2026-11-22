# Frozen CALVIN paper baseline protocol

This directory defines the matched baseline evaluation used by the paper. It
does not train or modify a model. Every method uses the official CALVIN `task_D_D`
validation environment, the same 1,000 deterministic five-instruction sequences,
chunk size 8, two camera inputs, proprioception, and the same evaluation client.

See [`ARCHIVED_RESULTS.md`](ARCHIVED_RESULTS.md) for the completed multi-seed
CALVIN-native and camera-ablation results already present in the workspace.

## Scientific unit of replication

CALVIN's official sequence generator fixes its internal sequence seed to `0`.
Repeating a deterministic checkpoint with a different process seed is not an
independent experiment. The required replicates are independently trained model
checkpoints with seeds `0`, `1`, and `2`, evaluated on the identical sequence set.

Current checkpoint coverage is deliberately recorded rather than hidden:

| Method | Available independently trained checkpoints |
|---|---:|
| Direct OpenVLA-OFT | fixed pretrained checkpoint |
| Thesis adapter | 1 legacy checkpoint |
| Extended adapter | 3 checkpoints, seeds 7/42/123 |
| CALVIN-native OpenVLA-OFT | 3 checkpoints, seeds 0/1/2 |
| CALVIN-native, no proprioception | 3 checkpoints, seeds 0/1/2 |
| Official MCIL | fixed official checkpoint |

The extended adapter now has three independently trained checkpoints. Seeds 7 and
123 still require closed-loop evaluation before reporting three-seed CALVIN means
or confidence intervals. The original thesis adapter remains a single archived
checkpoint and is retained only as a historical baseline.

## Validate paths without running evaluation

```bash
cd <WORKSPACE>/calibrate-before-finetune

python paper_experiments/calvin_baselines/run_protocol.py --preflight
```

## Inspect a command without launching it

```bash
python paper_experiments/calvin_baselines/run_protocol.py \
  --method calvin_native_oft \
  --model-seed 0 \
  --dry-run
```

For a short end-to-end check, add `--num-sequences 5`. This creates a separate
`n-5` run directory and cannot overwrite the 1,000-sequence result.

The launcher refuses to start when another compute process is already using the
GPU, because shared-GPU latency and memory measurements are not publishable. The
`--allow-shared-gpu` escape hatch is permitted only for functional smoke tests.

## Run representative baselines

```bash
python paper_experiments/calvin_baselines/run_protocol.py \
  --method direct_openvla_oft

python paper_experiments/calvin_baselines/run_protocol.py \
  --method thesis_adapter

python paper_experiments/calvin_baselines/run_protocol.py \
  --method extended_adapter

python paper_experiments/calvin_baselines/run_protocol.py \
  --method calvin_native_oft --model-seed 0

python paper_experiments/calvin_baselines/run_protocol.py \
  --method calvin_native_oft_no_proprio --model-seed 1

python paper_experiments/calvin_baselines/run_protocol.py \
  --method official_mcil
```

Run native seeds 1 and 2 by changing `--model-seed`. Do not run multiple methods
simultaneously on one GPU. Memory measurements represent total memory on the
selected GPU and therefore require exclusive GPU use.

## Outputs

Every run directory contains:

- `manifest.json`: method, checkpoint identity, commands, settings, Git commits,
  dirty-worktree flags, timestamps, return status, and peak GPU memory.
- `evaluation.log`: complete CALVIN evaluator output.
- `server.log`: policy server output for OpenVLA-based methods.
- `results.json`: official CALVIN chain and per-task result structure.
- `per_task_results_*.json`: additional conditional attempt counts from the
  instrumented evaluator.
- `gpu_memory_samples.json`: one-second GPU memory samples.

Create combined tables with:

```bash
python paper_experiments/calvin_baselines/summarize_results.py \
  paper_experiments/calvin_baselines/runs
```

## Task coverage and claim boundary

[`task_coverage.json`](task_coverage.json) records all 34 CALVIN tasks. The thesis
adapter was trained on four tasks, so performance on the other 30 is exploratory
unseen-task transfer. The extended adapter and CALVIN-native model were trained
with all 34 task labels; their current results must not be presented as
task-held-out generalisation. A separate task-held-out training protocol is needed
for that paper claim.

## Existing camera and proprioception evidence

All three independently trained seeds now have completed 1,000-sequence
evaluations:

| Condition | Average sequence length | Depth-1 | Depth-5 |
|---|---:|---:|---:|
| Two cameras + proprioception | `3.093 ± 0.451` | `87.9 ± 3.6%` | `39.9 ± 13.3%` |
| Static camera + proprioception | `3.277 ± 0.647` | See archived per-seed results | See archived per-seed results |
| Two cameras, no proprioception | `1.034 ± 1.752` | `31.1 ± 50.1%` | `12.7 ± 22.1%` |

The no-proprioception seeds range from complete collapse (`0.000`) to strong
control (`3.057`). The supported claim is therefore that proprioception improves
mean performance and optimization reliability—not that images alone are always
insufficient. Raw run data remain outside Git; aggregate evidence and provenance
are recorded in [`ARCHIVED_RESULTS.md`](ARCHIVED_RESULTS.md).

Validation-selected checkpoints from the minimum-adaptation training queue are
evaluated automatically with:

```bash
python paper_experiments/calvin_baselines/run_minimum_adaptation_evaluations.py
```
