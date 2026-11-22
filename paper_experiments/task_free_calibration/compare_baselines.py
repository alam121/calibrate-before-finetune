#!/usr/bin/env python3
"""Rebuttal: one table for every 100-demo fine-tuning arm (D1 per checkpoint, Wilson 95% CI at 20k, paired McNemar
vs naive FT at 20k on the same sequences), plus a check that every arm with CALVIN-convention training used the
identical action normalisation statistics. Paper-reported values are marked; pending runs are shown as such."""
import json, math
from pathlib import Path
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2] / "results/task_free_calibration"
RUNS = Path(__file__).resolve().parents[3] / "final_results/target_task_learning_runs"
STEPS = (5000, 10000, 15000, 20000)
ARMS = [  # label, results dir pattern ({s} = step), run id (for statistics check), paper values
    ("Naive FT (paper)", None, None, {5000: 12, 10000: 20, 15000: 28, 20000: 34}),
    ("Naive FT (run on disk)", "target_task_learning/ttl_clean_ft_N100_{s}__model-seed-0__n-100", "ttl_clean_ft_N100", None),
    ("Naive FT + linear adapter", "target_task_learning_rebuttal/ttl_adapter_ft_N100_{s}__model-seed-0__n-100", "ttl_adapter_ft_N100", None),
    ("  same checkpoints, adapter -> identity", "target_task_learning_rebuttal/ttl_adapter_ft_N100_{s}_idadapter__model-seed-0__n-100", None, None),
    ("Pretrained LIBERO head + FT", "target_task_learning_rebuttal/ttl_prehead_ft_N100_{s}__model-seed-0__n-100", "ttl_prehead_ft_N100", None),
    ("Pretrained LIBERO head + nonlinear decoder + FT", "target_task_learning_rebuttal/ttl_embdec_ft_N100_{s}__model-seed-0__n-100", "ttl_embdec_ft_N100", None),
    ("Demo-fitted target map + FT", "target_task_learning_rebuttal/ttl_democalib_ft_N100_s0_{s}__model-seed-0__n-100", None, None),
    ("Calibration+FT (paper)", None, None, {20000: 72}),
]

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0, c - h), 100 * min(1, c + h)

def load(pat, s):
    d = ROOT / pat.format(s=s)
    if not (d / "per_sequence_results.json").exists():
        return None
    return [x > 0 for x in json.loads((d / "per_sequence_results.json").read_text())["chain_lengths"]]

ref20 = load(ARMS[1][1], 20000)
print("| method | 5k | 10k | 15k | 20k | 20k 95% CI | vs naive (disk) at 20k: only A / only naive / p |")
print("|---|---|---|---|---|---|---|")
for label, pat, _, paper in ARMS:
    if paper:
        cells = [str(paper.get(s, "")) for s in STEPS]
        print(f"| {label} | " + " | ".join(cells) + " | | |"); continue
    seqs = {s: load(pat, s) for s in STEPS}
    cells = [f"{sum(v)}" if v else "pending" for v in seqs.values()]
    ci = mc = ""
    if seqs[20000]:
        lo, hi = wilson(sum(seqs[20000]), len(seqs[20000])); ci = f"[{lo:.0f}, {hi:.0f}]"
        if ref20 and pat != ARMS[1][1]:
            a = sum(x and not y for x, y in zip(seqs[20000], ref20)); b = sum(y and not x for x, y in zip(seqs[20000], ref20))
            mc = f"{a} / {b} / {binomtest(a, a + b).pvalue:.3f}" if a + b else "0 / 0 / 1"
    print(f"| {label} | " + " | ".join(cells) + f" | {ci} | {mc} |")

print("\nNormalisation check (action statistics in each run's 20k checkpoint vs naive FT):")
ref = json.loads((RUNS / "ttl_clean_ft_N100--20000_chkpt/dataset_statistics.json").read_text())
for label, _, rid, _ in ARMS:
    if not rid or rid == "ttl_clean_ft_N100":
        continue
    f = RUNS / f"{rid}--20000_chkpt/dataset_statistics.json"
    if not f.exists():
        print(f"  {label}: pending"); continue
    st = json.loads(f.read_text())
    same = all(st[k]["action"] == ref[k]["action"] for k in ref)
    print(f"  {label}: {'IDENTICAL' if same else 'DIFFERENT - comparison invalid'}")
