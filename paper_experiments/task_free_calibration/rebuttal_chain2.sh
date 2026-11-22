#!/bin/bash
cd "$(dirname "$0")"; unset CONDA_SHLVL
PY=$HOME/miniconda3/bin/python
$PY -u -c "import run_beta as B; [B.fit(b) for b in B.BETAS]; print('BETA FITS DONE', flush=True)" || exit 1
while kill -0 2525461 2>/dev/null; do sleep 60; done
echo "CHAIN1 FINISHED $(date)"
$PY -u run_beta.py && echo "CHAIN2 DONE $(date)"
