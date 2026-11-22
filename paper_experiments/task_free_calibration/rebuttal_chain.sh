#!/bin/bash
# Rebuttal GPU chain: non-affine collect+fit now; then (after the draws run) non-affine evals; then seed-2027 budgets.
cd "$(dirname "$0")"
unset CONDA_SHLVL
PY=$HOME/miniconda3/bin/python
R=../../results/task_free_calibration
echo "START $(date)"
$PY -u -c "
import run_nonaffine as N
for n in N.VARIANTS: N.fit(n, N.collect(n))
print('COLLECT+FIT DONE', flush=True)" || { echo "FAILED collect/fit"; exit 1; }
while kill -0 2523162 2>/dev/null; do sleep 60; done
echo "DRAWS FINISHED $(date)"
$PY -u run_nonaffine.py || { echo "FAILED nonaffine"; exit 1; }
for b in 320 640; do
  [ -f $R/heldout_seed2027/budget_${b}__model-seed-0__n-100/results.json ] && continue
  $PY -u ../calvin_baselines/run_protocol.py --protocol heldout_seed2027_protocol.generated.json \
     --workspace $HOME/vla_thesis --method budget_$b --model-seed 0 --num-sequences 100 \
     --sequence-seed 2027 --skip-memory --overwrite || { echo "FAILED seed2027 $b"; exit 1; }
done
echo "CHAIN DONE $(date)"
