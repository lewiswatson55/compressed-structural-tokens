"""Build a runtime-annotated summary for the CT-Textual ablation.

Equivalent of ``1 vlm_backend_training_and_evals/summarize_full_eval_runtime.py``
but scoped to the CT-Textual run in this folder:

  * quality metrics come from the local ``full_eval_summary.csv`` row,
  * latency (mean/median/p95 ``gen_wall_time_s``) and mean output tokens are
    computed directly from the merged per-frame ``manifest.csv`` (no infer-log
    regex needed - the manifest already records ``num_new_tokens``),
  * for context, the matched Qwen3.5-2B CT (atomic) and JSON rows are copied
    read-only from the folder-1 master ``full_eval_summary_with_runtime.csv``.

Output columns match the folder-1 master exactly, so rows are directly
comparable / concatenatable.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

TEXTUAL_MODEL = "Qwen3.5_CompressedTokens_TEXTUAL_2b"
DEFAULT_COMPARE = ["Qwen-3.5_CompressedTokens_2b", "Qwen-3.5_2B"]
EXPECTED_FRAMES = 2849

DROP_COLUMNS = {"result_path", "pred_dir"}
RUNTIME_COLUMNS = [
    "mean_wall_time_s",
    "median_wall_time_s",
    "p95_wall_time_s",
    "mean_output_tokens",
]

OUTPUT_COLUMNS = [
    "model",
    "node_micro_f1",
    "edge_micro_f1",
    "graph_f1",
    "box_mean_iou",
    "box_iou@0.5_coverage",
    "box_iou@0.75_coverage",
    "validity_rate",
    "conformity_rate",
    "node_macro_f1",
    "edge_macro_f1",
    "box_macro_mean_iou",
    "box_macro_iou@0.5_coverage",
    "box_macro_iou@0.75_coverage",
    *RUNTIME_COLUMNS,
]


def read_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]

    pos = (len(ordered) - 1) * p
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    frac = pos - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * frac


def format_float(value: float | None, digits: int = 3) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def graph_f1(row: dict[str, str]) -> float | None:
    node = read_float(row.get("node_micro_f1"))
    edge = read_float(row.get("edge_micro_f1"))
    if node is None or edge is None:
        return None
    return (node + edge) / 2


def manifest_runtime_stats(manifest_path: Path) -> dict[str, str]:
    """Mean/median/p95 gen_wall_time_s and mean num_new_tokens from a manifest."""
    walls: list[float] = []
    tokens: list[float] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if "gen_wall_time_s" not in fieldnames:
            raise ValueError(f"missing gen_wall_time_s column in {manifest_path}")
        if "num_new_tokens" not in fieldnames:
            print(f"warning: missing num_new_tokens column in {manifest_path}")
        for row in reader:
            wall = read_float(row.get("gen_wall_time_s"))
            if wall is not None:
                walls.append(wall)
            tok = read_float(row.get("num_new_tokens"))
            if tok is not None:
                tokens.append(tok)

    if len(walls) != EXPECTED_FRAMES:
        print(
            f"warning: expected {EXPECTED_FRAMES} frames in {manifest_path.name}, "
            f"found {len(walls)} wall-time rows"
        )
    if tokens and len(tokens) != len(walls):
        print(
            f"warning: frame count mismatch in {manifest_path.name}: "
            f"wall_rows={len(walls)}, token_rows={len(tokens)}"
        )

    return {
        "mean_wall_time_s": format_float(statistics.fmean(walls) if walls else None),
        "median_wall_time_s": format_float(
            statistics.median(walls) if walls else None
        ),
        "p95_wall_time_s": format_float(percentile(walls, 0.95)),
        "mean_output_tokens": format_float(
            statistics.fmean(tokens) if tokens else None, digits=1
        ),
    }


def load_summary_row(summary_path: Path, model: str) -> dict[str, str]:
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("model") == model:
                return {k: v for k, v in row.items() if k not in DROP_COLUMNS}
    raise ValueError(f"model {model!r} not found in {summary_path}")


def load_baseline_rows(
    baseline_path: Path, models: list[str]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    found: set[str] = set()
    if not baseline_path.is_file():
        print(f"warning: baseline runtime summary not found: {baseline_path}")
        return rows
    with baseline_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("model") in models:
                rows.append(dict(row))
                found.add(row["model"])
    for model in models:
        if model not in found:
            print(f"warning: comparison model {model!r} not found in baseline")
    return rows


def node_score(row: dict[str, str]) -> float:
    return read_float(row.get("node_micro_f1")) or float("-inf")


def print_comparison(rows: list[dict[str, str]]) -> None:
    print()
    print("CT-Textual ablation summary (full test set):")
    header = (
        f"{'model':36s} {'node':>7s} {'edge':>7s} {'graph':>7s} "
        f"{'valid%':>7s} {'conf%':>7s} {'med s':>7s} {'mean s':>7s} {'tok':>7s}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['model']:36s} "
            f"{row.get('node_micro_f1', ''):>7.7s} "
            f"{row.get('edge_micro_f1', ''):>7.7s} "
            f"{row.get('graph_f1', ''):>7.7s} "
            f"{row.get('validity_rate', ''):>7.7s} "
            f"{row.get('conformity_rate', ''):>7.7s} "
            f"{row.get('median_wall_time_s', ''):>7.7s} "
            f"{row.get('mean_wall_time_s', ''):>7.7s} "
            f"{row.get('mean_output_tokens', ''):>7.7s}"
        )
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Join the CT-Textual full_eval_summary row with wall-time and "
            "output-token statistics from the merged manifest, alongside the "
            "matched 2B CT/JSON baseline rows."
        )
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=SCRIPT_DIR / "full_eval_summary.csv",
        help="Local full_eval_summary.csv containing the CT-Textual row.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=SCRIPT_DIR / "preds_testing" / "2b" / "4" / "manifest.csv",
        help="Merged per-frame manifest.csv for the CT-Textual run.",
    )
    parser.add_argument(
        "--model",
        default=TEXTUAL_MODEL,
        help="Model name of the CT-Textual row in --summary.",
    )
    parser.add_argument(
        "--baseline-runtime",
        type=Path,
        default=SCRIPT_DIR.parent
        / "1 vlm_backend_training_and_evals"
        / "full_eval_summary_with_runtime.csv",
        help="Folder-1 master runtime summary (read-only) for comparison rows.",
    )
    parser.add_argument(
        "--compare",
        nargs="*",
        default=DEFAULT_COMPARE,
        help="Model names to copy from the baseline for comparison "
        "(pass no values to disable).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "ct_textual_summary_with_runtime.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    textual_row = load_summary_row(args.summary, args.model)
    textual_row["graph_f1"] = format_float(graph_f1(textual_row), digits=6)
    textual_row.update(manifest_runtime_stats(args.manifest))

    rows = [textual_row]
    rows.extend(load_baseline_rows(args.baseline_runtime, list(args.compare)))
    rows.sort(key=node_score, reverse=True)

    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    print_comparison(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
