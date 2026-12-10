#!/usr/bin/env bash
# Reproduce every result of the paper. Run times are for a 32-core workstation.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
JOBS=${JOBS:-16}

# 1) Table II and Delta-u from the archived raw Monte Carlo outputs (seconds)
$PY scripts/analyze_mc.py --source archive

# 2) Figs. 2-4, regenerated with the frozen code that produced them (~15 min)
$PY scripts/make_paper_figs.py

# 3) Table I: scalability timings; run on an otherwise idle machine (~1 h)
$PY scripts/run_scalability.py --N 3 4 5

# 4) Monte Carlo re-run: 3 variants x 120 trials (~3 h with 16 workers),
#    then trial-by-trial comparison with the archived outputs
$PY scripts/run_mc.py --variants P2 P3 P4 --num-runs 120 --seed 42 --max-parallel "$JOBS"
$PY scripts/verify_rerun.py --rerun results/mc
