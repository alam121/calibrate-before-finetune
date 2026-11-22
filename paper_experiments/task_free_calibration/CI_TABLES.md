# Confidence intervals for the controlled results (Wilson 95%, D1)

## Table 1 - controlled recovery (D1)

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| MCIL clean | 263/1000 = 26.3% | [23.7, 29.1] | 0.34 |
| MCIL hidden | 0/1000 = 0.0% | [0.0, 0.4] | 0.00 |
| MCIL calibrated | 267/1000 = 26.7% | [24.1, 29.5] | 0.33 |
| OpenVLA head s0 clean | 58/100 = 58.0% | [48.2, 67.2] | 0.68 |
| OpenVLA head s0 hidden | 8/100 = 8.0% | [4.1, 15.0] | 0.08 |
| OpenVLA head s0 calibrated | 52/100 = 52.0% | [42.3, 61.5] | 0.61 |
| OpenVLA head s1 clean | 56/100 = 56.0% | [46.2, 65.3] | 0.71 |
| OpenVLA head s1 hidden | 0/100 = 0.0% | [0.0, 3.7] | 0.00 |
| OpenVLA head s1 calibrated | 59/100 = 59.0% | [49.2, 68.1] | 0.76 |
| OpenVLA LoRA s0 clean | 87/100 = 87.0% | [79.0, 92.2] | 2.90 |
| OpenVLA LoRA s0 hidden | 2/100 = 2.0% | [0.6, 7.0] | 0.02 |
| OpenVLA LoRA s0 calibrated | 90/100 = 90.0% | [82.6, 94.5] | 2.90 |
| OpenVLA LoRA s1 clean | 94/100 = 94.0% | [87.5, 97.2] | 3.69 |
| OpenVLA LoRA s1 hidden | 1/100 = 1.0% | [0.2, 5.4] | 0.01 |
| OpenVLA LoRA s1 calibrated | 95/100 = 95.0% | [88.8, 97.8] | 3.34 |
| GR00T clean | 91/100 = 91.0% | [83.8, 95.2] | 3.81 |
| GR00T hidden | 4/100 = 4.0% | [1.6, 9.8] | 0.04 |
| GR00T calibrated | 92/100 = 92.0% | [85.0, 95.9] | 3.86 |
| GR00T exact inverse | 91/100 = 91.0% | [83.8, 95.2] | 3.81 |

## Held-out evaluation sequences (seed 2027)

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| OpenVLA clean | 81/100 = 81.0% | [72.2, 87.5] | 2.55 |
| OpenVLA hidden | 0/100 = 0.0% | [0.0, 3.7] | 0.00 |
| OpenVLA calibrated (1280) | 82/100 = 82.0% | [73.3, 88.3] | 2.93 |
| OpenVLA calibrated (64) | 48/100 = 48.0% | [38.5, 57.7] | 0.70 |
| GR00T clean | 92/100 = 92.0% | [85.0, 95.9] | 3.80 |
| GR00T hidden | 3/100 = 3.0% | [1.0, 8.5] | 0.03 |
| GR00T calibrated | 91/100 = 91.0% | [83.8, 95.2] | 3.70 |
| GR00T exact inverse | 95/100 = 95.0% | [88.8, 97.8] | 4.05 |

## Table 2 - calibration budget (seed 1729)

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| 64 | 79/100 = 79.0% | [70.0, 85.8] | 2.03 |
| 64 (earlier run 3 Sep, calibrator not recorded) | 52/100 = 52.0% | [42.3, 61.5] | 0.83 |
| 320 | 86/100 = 86.0% | [77.9, 91.5] | 2.77 |
| 640 | 88/100 = 88.0% | [80.2, 93.0] | 3.05 |
| 1280 | 90/100 = 90.0% | [82.6, 94.5] | 2.90 |

## Table 3 - source-map ablation

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| task-free / task-free | 90/100 = 90.0% | [82.6, 94.5] | 2.90 |
| demo source / task-free target | 85/100 = 85.0% | [76.7, 90.7] | 2.66 |
| exact inverse (bit-exact) | 87/100 = 87.0% | [79.0, 92.2] | 2.90 |

## Section 6.7 - robustness and clipping

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| axis swap, calib seed 201 | 90/100 = 90.0% | [82.6, 94.5] | 2.90 |
| axis swap, calib seed 202 | 91/100 = 91.0% | [83.8, 95.2] | 3.04 |
| axis swap, calib seed 203 | 89/100 = 89.0% | [81.4, 93.7] | 2.92 |
| sign+scale hidden | 0/100 = 0.0% | [0.0, 3.7] | 0.00 |
| sign+scale calibrated | 85/100 = 85.0% | [76.7, 90.7] | 2.88 |
| sign+scale exact inverse | 85/100 = 85.0% | [76.7, 90.7] | 2.85 |
| cyclic hidden | 0/100 = 0.0% | [0.0, 3.7] | 0.00 |
| cyclic calibrated | 84/100 = 84.0% | [75.6, 89.9] | 2.87 |
| cyclic exact inverse | 85/100 = 85.0% | [76.7, 90.7] | 2.90 |
| expansive clipped hidden | 5/100 = 5.0% | [2.2, 11.2] | 0.05 |
| expansive clipped exact inverse | 49/100 = 49.0% | [39.4, 58.7] | 0.69 |

## Section 6.8 - genuine LIBERO->CALVIN

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| direct | 12/100 = 12.0% | [7.0, 19.8] | 0.13 |
| calibrated | 4/100 = 4.0% | [1.6, 9.8] | 0.04 |

## Rebuttal - calibration draws (seed 1729)

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| 64 draw 1 | 74/100 = 74.0% | [64.6, 81.6] | 1.97 |
| 64 draw 2 | 77/100 = 77.0% | [67.8, 84.2] | 2.32 |
| 64 draw 3 | 77/100 = 77.0% | [67.8, 84.2] | 2.32 |
| 64 draw 4 | 72/100 = 72.0% | [62.5, 79.9] | 1.53 |
| 320 draw 1 | 87/100 = 87.0% | [79.0, 92.2] | 2.91 |
| 320 draw 2 | 86/100 = 86.0% | [77.9, 91.5] | 3.04 |
| 320 draw 3 | 87/100 = 87.0% | [79.0, 92.2] | 2.93 |
| 320 draw 4 | 83/100 = 83.0% | [74.5, 89.1] | 2.61 |
| 640 draw 1 | 85/100 = 85.0% | [76.7, 90.7] | 2.94 |
| 640 draw 2 | 85/100 = 85.0% | [76.7, 90.7] | 2.92 |
| 640 draw 3 | 86/100 = 86.0% | [77.9, 91.5] | 2.93 |
| 640 draw 4 | 87/100 = 87.0% | [79.0, 92.2] | 2.86 |

## Rebuttal - held-out sequences (seed 2027), budget

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| 320 | 82/100 = 82.0% | [73.3, 88.3] | 2.73 |
| 640 | 83/100 = 83.0% | [74.5, 89.1] | 2.93 |

## Rebuttal - non-affine hidden interfaces (H then N)

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| tanh2 hidden_interface | 4/100 = 4.0% | [1.6, 9.8] | 0.04 |
| tanh2 task_free_calibrated | 88/100 = 88.0% | [80.2, 93.0] | 2.89 |
| tanh2 oracle_affine | 70/100 = 70.0% | [60.4, 78.1] | 1.97 |
| power06 hidden_interface | 7/100 = 7.0% | [3.4, 13.7] | 0.07 |
| power06 task_free_calibrated | 83/100 = 83.0% | [74.5, 89.1] | 2.42 |
| power06 oracle_affine | 74/100 = 74.0% | [64.6, 81.6] | 1.61 |
| deadband002 hidden_interface | 2/100 = 2.0% | [0.6, 7.0] | 0.02 |
| deadband002 task_free_calibrated | 81/100 = 81.0% | [72.2, 87.5] | 2.63 |
| deadband002 oracle_affine | 82/100 = 82.0% | [73.3, 88.3] | 2.84 |

## Rebuttal - excitation smoothing beta (closed loop)

| condition | D1 | 95% CI | avg chain |
|---|---|---|---|
| beta 0.0 | 92/100 = 92.0% | [85.0, 95.9] | 3.40 |
| beta 0.5 | 90/100 = 90.0% | [82.6, 94.5] | 3.12 |
| beta 0.95 | 86/100 = 86.0% | [77.9, 91.5] | 2.88 |

## Paired exact McNemar tests (same evaluation sequences, D1)

| comparison | A only | B only | p |
|---|---|---|---|
| GR00T calibrated vs clean | 6 | 5 | 1.0000 |
| GR00T calibrated vs exact inverse | 5 | 4 | 1.0000 |
| OpenVLA calibrated vs clean (seed 2027) | 4 | 3 | 1.0000 |
| GR00T calibrated vs clean (seed 2027) | 2 | 3 | 1.0000 |
| tanh2: calibrated vs affine-only inverse | 19 | 1 | 0.0000 |
| power06: calibrated vs affine-only inverse | 13 | 4 | 0.0490 |
| deadband002: calibrated vs affine-only inverse | 4 | 5 | 1.0000 |
| beta 0.0 vs beta 0.85 (paper) | 6 | 4 | 0.7539 |
| beta 0.5 vs beta 0.85 (paper) | 5 | 5 | 1.0000 |
| beta 0.95 vs beta 0.85 (paper) | 1 | 5 | 0.2188 |
| LIBERO->CALVIN direct vs calibrated (paired rerun) | 11 | 3 | 0.0574 |
| OpenVLA calibrated vs clean (seed 1729, paired rerun) | 6 | 3 | 0.5078 |
| OpenVLA calibrated vs demo-source (seed 1729) | 7 | 2 | 0.1797 |
