#!/usr/bin/env bash
#
# Recompute the token-reduction table -> tokenizer_reduction.csv.
# Reads the source dataset lewiswatson/Frame2KG-YC2 (HF cache) and the supplied
# trained tokenizers under tokenizers/. ~2-3 min for the full corpus.
#
# Needs the deps in requirements.txt. Override the interpreter with PYTHON=...:
#   PYTHON=/path/to/venv/bin/python ./run.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
exec "${PYTHON}" "${HERE}/token_reduction.py" "$@"
