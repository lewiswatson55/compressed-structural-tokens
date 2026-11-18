#!/usr/bin/env bash
#
# Generalized frame2kg-eval sweep engine.
#
# Walks a ROOT tree, finds every directory that directly contains prediction
# files, and evaluates each one. It is layout-agnostic (any nesting depth) and
# infers the mode from the files present rather than from directory names:
#
#   *.graph.txt present -> compressed-token run -> frame2kg-eval --compressed-tokens
#   *.json      present -> json run             -> frame2kg-eval (no flag)
#   only *.raw.txt      -> unparseable (e.g. a collapsed quant) -> skipped + reported
#
# This same engine handles both the timestamped testing layout
# (<exp>/<timestamp>/<quant>/) and the flat valdev layout (<model>/<quant>/).
#
# Required environment:
#   ROOT      Directory to scan recursively for prediction dirs.
#   GT        Ground-truth spec, e.g. hf:lewiswatson/Frame2KG-YC2:validation_dev
#   OUT_NAME  Output CSV filename written inside each pred dir, e.g. results_valdev.csv
#
# Optional environment:
#   RESUME=1          Skip dirs that already have OUT_NAME (resume a partial run).
#   DRY_RUN=1         Print the commands but run nothing.
#   FRAME2KG_EVAL=... Override the eval executable (default: frame2kg-eval on PATH).
#
# Usage is normally via a thin wrapper (run_eval_valdev.sh, run_eval_testing.sh)
# that sets ROOT/GT/OUT_NAME, so the exact invocation per dataset is recorded.

set -euo pipefail

: "${ROOT:?set ROOT to the directory to scan}"
: "${GT:?set GT to the ground-truth spec}"
: "${OUT_NAME:?set OUT_NAME to the output csv filename}"

FRAME2KG_EVAL="${FRAME2KG_EVAL:-frame2kg-eval}"
RESUME="${RESUME:-0}"
DRY_RUN="${DRY_RUN:-0}"

if [[ ! -d "${ROOT}" ]]; then
  echo "ERROR: ROOT does not exist: ${ROOT}" >&2
  exit 1
fi

has_glob() { compgen -G "$1" > /dev/null 2>&1; }

echo "=================================================================="
echo "ROOT:     ${ROOT}"
echo "GT:       ${GT}"
echo "OUT_NAME: ${OUT_NAME}"
[[ "${RESUME}" == "1" ]] && echo "RESUME:   on (skip dirs already having ${OUT_NAME})"
[[ "${DRY_RUN}" == "1" ]] && echo "DRY_RUN:  on (no evals will run)"
echo "=================================================================="

total=0
ran=0
skipped=0
failed=0

# Find every directory holding any prediction-like file, at any depth, unique & sorted.
# The loop runs in this shell (process substitution) so the tallies persist.
while IFS= read -r pred_dir; do
  [[ -d "${pred_dir}" ]] || continue
  total=$((total + 1))

  # Infer mode from the files present (graph.txt wins if both somehow exist).
  if has_glob "${pred_dir}/*.graph.txt"; then
    ct_flag=(--compressed-tokens)
    mode="ct"
  elif has_glob "${pred_dir}/*.json"; then
    ct_flag=()
    mode="json"
  else
    # No parseable preds, only *.raw.txt -> a fully collapsed quant. Still
    # evaluate it so it lands in the results as an explicit 0%/0-F1 row (every
    # frame scores as invalid/non-conformant). Mode can't come from file type
    # here, so infer it from the -ct/-json hint in the path.
    raw_count=$(find "${pred_dir}" -maxdepth 1 -name '*.raw.txt' | wc -l | tr -d ' ')
    if [[ "${pred_dir}" == *-json* ]]; then
      ct_flag=()
      mode="json (collapsed: ${raw_count} raw.txt)"
    elif [[ "${pred_dir}" == *-ct* ]]; then
      ct_flag=(--compressed-tokens)
      mode="ct (collapsed: ${raw_count} raw.txt)"
    else
      echo "SKIP (only .raw.txt and can't infer ct/json from path): ${pred_dir#${ROOT}/}" >&2
      skipped=$((skipped + 1))
      continue
    fi
  fi

  # Soft consistency check: warn if the path's -ct/-json hint disagrees with files found.
  if [[ "${pred_dir}" == *-json* && "${mode}" == "ct" ]] \
     || [[ "${pred_dir}" == *-ct* && "${mode}" == "json" ]]; then
    echo "WARN: path suggests other mode but found ${mode} files: ${pred_dir#${ROOT}/}" >&2
  fi

  out_path="${pred_dir}/${OUT_NAME}"

  if [[ "${RESUME}" == "1" && -f "${out_path}" ]]; then
    echo "SKIP (RESUME, already done): ${pred_dir#${ROOT}/}" >&2
    skipped=$((skipped + 1))
    continue
  fi

  echo
  echo ">>> [${mode}] ${pred_dir#${ROOT}/}"
  echo "    ${FRAME2KG_EVAL} ${ct_flag[*]+${ct_flag[*]} }--pred-dir ${pred_dir} --gt ${GT} --out ${out_path}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    continue
  fi

  # ${ct_flag[@]+...} guards macOS Bash 3.2 from treating an empty array as
  # an unbound variable under `set -u`.
  if "${FRAME2KG_EVAL}" ${ct_flag[@]+"${ct_flag[@]}"} \
      --pred-dir "${pred_dir}" \
      --gt "${GT}" \
      --out "${out_path}"; then
    ran=$((ran + 1))
  else
    echo "FAILED: ${pred_dir}" >&2
    failed=$((failed + 1))
  fi
done < <(
  find "${ROOT}" -type f \( -name '*.graph.txt' -o -name '*.json' -o -name '*.raw.txt' \) -print 2>/dev/null \
    | sed 's#/[^/]*$##' \
    | sort -u
)

echo
echo "=================================================================="
echo "Done. discovered=${total} ran=${ran} skipped=${skipped} failed=${failed}"
[[ "${DRY_RUN}" == "1" ]] && echo "(dry run - no evals were executed)"
echo "=================================================================="
