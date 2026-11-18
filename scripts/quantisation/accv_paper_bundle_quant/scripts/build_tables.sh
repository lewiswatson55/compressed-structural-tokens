#!/usr/bin/env bash
#
# Stage 3/3: aggregate the per-dir eval results + latency into ONE summary CSV.
# Writes data/valdev_quant_summary.csv (one row per model x quant).
# Paths are relative to this bundle.
#
# Usage:
#   ./build_tables.sh

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE="$(cd "${HERE}/.." && pwd)"

# --results-root is data/ (the sweep is found recursively underneath, whatever
# the subfolder is named, e.g. data/valdev_quant_sweep/).
python3 "${HERE}/build_sweep_tables.py" \
  --results-root "${BUNDLE}/data" \
  --results-name "results_quant_valdev_final.csv" \
  --out "${BUNDLE}/data/valdev_quant_summary.csv"
