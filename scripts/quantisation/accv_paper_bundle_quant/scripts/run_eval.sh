#!/usr/bin/env bash
#
# Stage 2/3: evaluate every <model>/<quant> prediction dir under data/quant_sweep.
# Paths are relative to this bundle, so the whole folder is portable.
#
# Requires the frame2kg-eval CLI on PATH.
#
# Usage:
#   ./run_eval.sh            # run
#   DRY_RUN=1 ./run_eval.sh  # preview
#   RESUME=1  ./run_eval.sh  # skip dirs already evaluated

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE="$(cd "${HERE}/.." && pwd)"

export ROOT="${BUNDLE}/data/quant_sweep"
export GT="hf:lewiswatson/Frame2KG-YC2:validation_dev"
export OUT_NAME="results_quant_valdev_final.csv"

exec "${HERE}/sweep_eval_engine.sh"
