#!/usr/bin/env python3
"""Wilson 95% CIs (and exact paired McNemar where per-sequence data exist) for every controlled result in the AAMAS paper."""
import json, math, os
from pathlib import Path
from scipy.stats import binomtest
R = Path(__file__).resolve().parents[2] / "results/task_free_calibration"

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return 100*max(0, c-h), 100*min(1, c+h)

def load(rel):
    d = R / rel
    v = next(iter(json.loads((d / "results.json").read_text()).values()))
    n = int(rel.rsplit("n-", 1)[1].split("_")[0])
    k = round(v["chain_sr"]["1"] * n)
    ps = d / "per_sequence_results.json"
    seq = json.loads(ps.read_text())["chain_lengths"] if ps.exists() else None
    return k, n, v["avg_seq_len"], seq

def row(label, rel):
    k, n, avg, _ = load(rel); lo, hi = wilson(k, n)
    return f"| {label} | {k}/{n} = {100*k/n:.1f}% | [{lo:.1f}, {hi:.1f}] | {avg:.2f} |"

def mcnemar(a, b):
    _, _, _, x = load(a); _, _, _, y = load(b)
    if x is None or y is None: return None
    s = [(i > 0, j > 0) for i, j in zip(x, y)]
    b10 = sum(1 for p, q in s if p and not q); b01 = sum(1 for p, q in s if q and not p)
    return b10, b01, binomtest(b10, b10 + b01).pvalue if b10 + b01 else 1.0

T = {
 "Table 1 - controlled recovery (D1)": [
  ("MCIL clean", "mcil_family/mcil_clean__model-seed-official__n-1000"),
  ("MCIL hidden", "mcil_family/mcil_hidden_interface__model-seed-official__n-1000"),
  ("MCIL calibrated", "mcil_family/mcil_task_free_calibrated__model-seed-official__n-1000"),
  ("OpenVLA head s0 clean", "controlled_interface_action_head/native_clean__model-seed-0__n-100"),
  ("OpenVLA head s0 hidden", "controlled_interface_action_head/native_hidden_interface__model-seed-0__n-100"),
  ("OpenVLA head s0 calibrated", "controlled_interface_action_head/native_task_free_calibrated__model-seed-0__n-100"),
  ("OpenVLA head s1 clean", "invariance_action_head_seed1/native_clean__model-seed-0__n-100"),
  ("OpenVLA head s1 hidden", "invariance_action_head_seed1/native_hidden_interface__model-seed-0__n-100"),
  ("OpenVLA head s1 calibrated", "invariance_action_head_seed1/native_task_free_calibrated__model-seed-0__n-100"),
  ("OpenVLA LoRA s0 clean", "controlled_interface/native_clean__model-seed-0__n-100"),
  ("OpenVLA LoRA s0 hidden", "controlled_interface/native_hidden_interface__model-seed-0__n-100"),
  ("OpenVLA LoRA s0 calibrated", "controlled_interface/native_task_free_calibrated__model-seed-0__n-100"),
  ("OpenVLA LoRA s1 clean", "invariance_native_oft_seed1/native_clean__model-seed-0__n-100"),
  ("OpenVLA LoRA s1 hidden", "invariance_native_oft_seed1/native_hidden_interface__model-seed-0__n-100"),
  ("OpenVLA LoRA s1 calibrated", "invariance_native_oft_seed1/native_task_free_calibrated__model-seed-0__n-100"),
  ("GR00T clean", "groot/groot_clean__model-seed-0__n-100"),
  ("GR00T hidden", "groot/groot_hidden_interface__model-seed-0__n-100"),
  ("GR00T calibrated", "groot/groot_task_free_calibrated__model-seed-0__n-100"),
  ("GR00T exact inverse", "groot/groot_oracle__model-seed-0__n-100")],
 "Held-out evaluation sequences (seed 2027)": [
  ("OpenVLA clean", "seed2027/native_clean__model-seed-0__n-100"),
  ("OpenVLA hidden", "seed2027/native_hidden_interface__model-seed-0__n-100"),
  ("OpenVLA calibrated (1280)", "seed2027/native_task_free_calibrated__model-seed-0__n-100"),
  ("OpenVLA calibrated (64)", "heldout_seed2027/budget_64__model-seed-0__n-100"),
  ("GR00T clean", "seed2027/groot_clean__model-seed-0__n-100"),
  ("GR00T hidden", "seed2027/groot_hidden_interface__model-seed-0__n-100"),
  ("GR00T calibrated", "seed2027/groot_task_free_calibrated__model-seed-0__n-100"),
  ("GR00T exact inverse", "seed2027/groot_oracle__model-seed-0__n-100")],
 "Table 2 - calibration budget (seed 1729)": [
  ("64", "budget_ablation/budget_64__model-seed-0__n-100"),
  ("64 (earlier run 3 Sep, calibrator not recorded)", "budget_ablation/budget_64__model-seed-0__n-100__seq1729_backup"),
  ("320", "budget_ablation/budget_320__model-seed-0__n-100"),
  ("640", "budget_ablation/budget_640__model-seed-0__n-100"),
  ("1280", "controlled_interface/native_task_free_calibrated__model-seed-0__n-100")],
 "Table 3 - source-map ablation": [
  ("task-free / task-free", "controlled_interface/native_task_free_calibrated__model-seed-0__n-100"),
  ("demo source / task-free target", "demofit/native_demofit_calibrated__model-seed-0__n-100"),
  ("exact inverse (bit-exact)", "bitexact/oracle_bitexact__model-seed-0__n-100")],
 "Section 6.7 - robustness and clipping": [
  ("axis swap, calib seed 201", "robustness/axis_swap_seed201/native_task_free_calibrated__model-seed-0__n-100"),
  ("axis swap, calib seed 202", "robustness/axis_swap_seed202/native_task_free_calibrated__model-seed-0__n-100"),
  ("axis swap, calib seed 203", "robustness/axis_swap_seed203/native_task_free_calibrated__model-seed-0__n-100"),
  ("sign+scale hidden", "robustness/sign_scale_seed201/native_hidden_interface__model-seed-0__n-100"),
  ("sign+scale calibrated", "robustness/sign_scale_seed201/native_task_free_calibrated__model-seed-0__n-100"),
  ("sign+scale exact inverse", "oracle_sweep/oracle_sign_scale__model-seed-0__n-100"),
  ("cyclic hidden", "robustness/cyclic_seed201/native_hidden_interface__model-seed-0__n-100"),
  ("cyclic calibrated", "robustness/cyclic_seed201/native_task_free_calibrated__model-seed-0__n-100"),
  ("cyclic exact inverse", "oracle_sweep/oracle_cyclic__model-seed-0__n-100"),
  ("expansive clipped hidden", "oracle_sweep/hidden_expansive__model-seed-0__n-100"),
  ("expansive clipped exact inverse", "oracle_sweep/oracle_expansive__model-seed-0__n-100")],
 "Section 6.8 - genuine LIBERO->CALVIN": [
  ("direct", "crossdomain_n100/crossdomain_direct__model-seed-official__n-100"),
  ("calibrated", "crossdomain_n100/crossdomain_calibrated__model-seed-official__n-100")],
 "Rebuttal - calibration draws (seed 1729)": [
  (f"{b} draw {d}", f"budget_draws/budget_{b}_draw{d}__model-seed-0__n-100") for b in (64, 320, 640) for d in (1, 2, 3, 4)],
 "Rebuttal - held-out sequences (seed 2027), budget": [
  ("320", "heldout_seed2027/budget_320__model-seed-0__n-100"),
  ("640", "heldout_seed2027/budget_640__model-seed-0__n-100")],
 "Rebuttal - non-affine hidden interfaces (H then N)": [
  (f"{n} {m}", f"nonaffine/{n}/native_{m}__model-seed-0__n-100") for n in ("tanh2", "power06", "deadband002")
  for m in ("hidden_interface", "task_free_calibrated", "oracle_affine")],
 "Rebuttal - excitation smoothing beta (closed loop)": [
  (f"beta {b}", f"beta_sensitivity/beta_{b}__model-seed-0__n-100") for b in ("0.0", "0.5", "0.95")],
}
out = ["# Confidence intervals for the controlled results (Wilson 95%, D1)\n"]
for title, rows in T.items():
    out += [f"## {title}\n", "| condition | D1 | 95% CI | avg chain |", "|---|---|---|---|"]
    out += [row(l, r) for l, r in rows] + [""]
pairs = [("GR00T calibrated vs clean", "groot/groot_task_free_calibrated__model-seed-0__n-100", "groot/groot_clean__model-seed-0__n-100"),
         ("GR00T calibrated vs exact inverse", "groot/groot_task_free_calibrated__model-seed-0__n-100", "groot/groot_oracle__model-seed-0__n-100"),
         ("OpenVLA calibrated vs clean (seed 2027)", "seed2027/native_task_free_calibrated__model-seed-0__n-100", "seed2027/native_clean__model-seed-0__n-100"),
         ("GR00T calibrated vs clean (seed 2027)", "seed2027/groot_task_free_calibrated__model-seed-0__n-100", "seed2027/groot_clean__model-seed-0__n-100"),
         *[(f"{n}: calibrated vs affine-only inverse", f"nonaffine/{n}/native_task_free_calibrated__model-seed-0__n-100", f"nonaffine/{n}/native_oracle_affine__model-seed-0__n-100") for n in ("tanh2", "power06", "deadband002")],
         *[(f"beta {b} vs beta 0.85 (paper)", f"beta_sensitivity/beta_{b}__model-seed-0__n-100", "taskfree_paired/native_task_free_paired__model-seed-0__n-100") for b in ("0.0", "0.5", "0.95")],
         ("LIBERO->CALVIN direct vs calibrated (paired rerun)", "crossdomain_paired/crossdomain_direct__model-seed-official__n-100", "crossdomain_paired/crossdomain_calibrated__model-seed-official__n-100"),
         ("OpenVLA calibrated vs clean (seed 1729, paired rerun)", "taskfree_paired/native_task_free_paired__model-seed-0__n-100", "clean_paired/native_clean__model-seed-0__n-100"),
         ("OpenVLA calibrated vs demo-source (seed 1729)", "taskfree_paired/native_task_free_paired__model-seed-0__n-100", "demofit/native_demofit_calibrated__model-seed-0__n-100")]
out += ["## Paired exact McNemar tests (same evaluation sequences, D1)\n", "| comparison | A only | B only | p |", "|---|---|---|---|"]
for l, a, b in pairs:
    m = mcnemar(a, b)
    if m: out.append(f"| {l} | {m[0]} | {m[1]} | {m[2]:.4f} |")
txt = "\n".join(out) + "\n"
Path(__file__).with_name("CI_TABLES.md").write_text(txt); print(txt)
