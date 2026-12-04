#!/usr/bin/env bash
# Reproduce every result of the paper, in order (see scripts/run_all.py).
#   ./reproduce_paper.sh                  # full pipeline (several hours; PB-MPC dominates)
#   ./reproduce_paper.sh --from-step 4    # reuse the shipped models/nominal, idle line, thresholds
#   ./reproduce_paper.sh --skip-pb        # without PB-MPC (Tables "main_results"/"constraints" need it)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
"$PY" scripts/run_all.py "$@"
