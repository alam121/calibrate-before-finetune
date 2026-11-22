# Calibrate Before You Fine-Tune

Code, calibrators and evaluation results for *Calibrate Before You Fine-Tune: task-free action-interface
calibration for transferring VLA policies*.

The method fits an affine command-to-motion map for the source and the target action interface from about
1,280 smooth random commands (ridge, λ = 1e-4; excitation β = 0.85), estimates gripper polarity separately,
and composes the two maps (M = S · pinv(T)) to convert actions between conventions. The converted actions are
used either at deployment (frozen policy) or to relabel target demonstrations before fine-tuning.

## Layout

| path | contents |
|---|---|
| `paper_experiments/task_free_calibration/` | calibrator (`calibrator.py`, `fit_calibrator.py`), data collection, every experiment driver (`run_*.py`), evaluation protocols (`*_protocol.json`), statistics (`ci_tables.py`, `paired_tests.py`), tests |
| `paper_experiments/calvin_baselines/` | CALVIN evaluation runner (`run_protocol.py`): starts the policy server, runs the client, writes results |
| `data/task_free_calibration/` | every fitted calibrator and the relabelled action statistics used in the paper |
| `results/task_free_calibration/` | `results.json`, `per_sequence_results.json` and `manifest.json` of every evaluation (D1–D5 success, chain lengths, full configuration) |
| `patches/` | changes to the two upstream projects (see below) |

The raw calibration episodes (about 5 GB) and the fine-tuned checkpoints are not in the repository.

## Setup

The scripts assume this workspace layout (paths are resolved relative to the repository):

```
$WORKSPACE/
  calibrate-before-finetune/     # this repository
  openvla-oft/                   # https://github.com/moojink/openvla-oft @ e4287e94541f459edc4feabc4e181f537cd569a8
  calvin/                        # https://github.com/mees/calvin        @ fa03f01f19c65920e18cf37398a9ce859274af76
  datasets/rlds/calvin_task_d/   # CALVIN task D converted to RLDS (for fine-tuning)
  final_results/                 # fine-tuned checkpoints
```

```bash
cd $WORKSPACE/openvla-oft && git checkout e4287e94541f459edc4feabc4e181f537cd569a8
git apply ../calibrate-before-finetune/patches/openvla-oft.patch
cp ../calibrate-before-finetune/patches/openvla-oft-files/calvin_openvla_oft_server.py .
cd $WORKSPACE/calvin && git checkout fa03f01f19c65920e18cf37398a9ce859274af76
git apply ../calibrate-before-finetune/patches/calvin.patch
```

What the patches add:

- **OpenVLA-OFT**: CALVIN dataset config and constants; `OPENVLA_MAX_TRAIN_TRAJECTORIES=N` restricts
  fine-tuning to the first N demonstrations (`train[:N]`); `OPENVLA_CALIBRATOR_RELABEL_PATH` relabels demonstrations
  into the source convention; `OPENVLA_OUTPUT_ADAPTER=1` adds the jointly learned 44-parameter affine output
  adapter baseline (`OPENVLA_OUTPUT_ADAPTER_IDENTITY=1` bypasses it at evaluation). All switches are
  off by default.
- **CALVIN**: HTTP client to the policy server, client-side action conversion (`CALVIN_CLIENT_CALIBRATION_PATH`),
  the injected hidden interface, the non-affine distortions (`CALVIN_DEPLOYMENT_NONLINEAR`), and seeded
  evaluation sequences (`--sequence_seed`; 1729 for all main results, 2027 held out).

Environments: `openvla-oft` (PyTorch 2.2, CUDA 12.1 as used for the paper) for training and the policy server;
`calvin_venv` for the simulator client.

## Reproducing

```bash
cd paper_experiments/task_free_calibration
python fit_calibrator.py --help                       # fit a calibrator from task-free episodes
python ../calvin_baselines/run_protocol.py --protocol controlled_interface_protocol.json \
       --workspace $WORKSPACE --method native_task_free_calibrated --model-seed 0 \
       --num-sequences 100 --sequence-seed 1729      # one closed-loop evaluation (~22 min)
python ci_tables.py                                   # Wilson intervals + paired McNemar tests from results/
```

Each `run_*.py` driver reproduces one experiment (budget ablation and calibration draws, robustness and clipping
sweep, non-affine interfaces, β sensitivity, LIBERO→CALVIN transfer, fine-tuning study and its baselines).
`ci_tables.py` regenerates every interval and paired test reported in the paper and the response from the
JSON files in `results/`.
