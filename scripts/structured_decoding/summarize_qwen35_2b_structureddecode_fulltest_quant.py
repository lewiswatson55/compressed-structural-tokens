#!/usr/bin/env python3
"""Aggregate Qwen3.5 2B JSON structured-decoding full-test quant results.

This script is CPU/file-I/O only. It does not run frame2kg-eval and does not
touch the GPU. It is intentionally self-contained in this ablation folder and
only reads/writes paths inside the folder containing this script.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Iterable


EXPECTED_FRAMES = 2849
MODEL_SLUG = "frame2kg-qwen3.5-2b-json"
MODE = "json"
ABLATION = "structured_decode"
RESULTS_NAME = "results_quant_structureddecode_final.csv"
LATENCY_NAME = "latency_manifest.csv"
OUTPUT_NAME = "qwen35_2b_json_structureddecode_fulltest_quant_summary.csv"

QUANT_ORDER = [
    "F16",
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q5_K_S",
    "Q4_K_M",
    "Q4_K_S",
    "IQ4_XS",
    "Q3_K_L",
    "Q3_K_M",
    "Q3_K_S",
    "Q2_K",
]

COLUMNS = [
    "model_slug",
    "mode",
    "ablation",
    "quant",
    "quant_order",
    "n_frames",
    "n_attempted",
    "coverage",
    "validity",
    "conformity",
    "node_f1_micro",
    "edge_f1_micro",
    "graph_f1_micro",
    "box_mean_iou_micro",
    "latency_mean_s",
    "latency_median_s",
    "latency_p95_s",
    "predicted_tokens_mean",
    "tokens_per_second_median",
    "time_to_first_token_mean_s",
    "raw_outputs",
]


def to_float(value: object) -> float:
    if value is None:
        return math.nan
    text = str(value).strip()
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def finite_values(values: Iterable[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def mean(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return statistics.mean(vals) if vals else math.nan


def median(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return statistics.median(vals) if vals else math.nan


def percentile(values: Iterable[float], p: float) -> float:
    vals = sorted(finite_values(values))
    if not vals:
        return math.nan
    idx = p * (len(vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - idx) + vals[hi] * (idx - lo)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summary_cell(rows: list[dict[str, str]], which: str, column: str) -> float:
    for row in rows:
        if row.get("video_id") == "SUMMARY" and row.get("frame_no", "").upper() == which:
            return to_float(row.get(column))
    return math.nan


def stem_for_latency(row: dict[str, str]) -> str:
    video_id = row.get("video_id", "").strip()
    frame_number = row.get("frame_number", "").strip()
    if video_id and frame_number:
        return f"{video_id}.{frame_number}"
    return row.get("stem", "").strip()


def is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def default_run_root(script_dir: Path) -> Path:
    return (
        script_dir
        / "testing_q35-2b_quant_sweep_outputs_json_structuredoutput"
        / "20260705_042044"
    )


def summarize_quant(
    quant: str,
    quant_dir: Path,
    warnings: list[str],
) -> dict[str, object] | None:
    results_path = quant_dir / RESULTS_NAME
    latency_path = quant_dir / LATENCY_NAME

    if not quant_dir.is_dir():
        warnings.append(f"missing quant directory for {quant}: {quant_dir}")
        return None
    if not results_path.is_file():
        warnings.append(f"missing {RESULTS_NAME} for {quant}: {results_path}")
        return None
    if not latency_path.is_file():
        warnings.append(f"missing {LATENCY_NAME} for {quant}: {latency_path}")
        return None

    result_rows = read_csv(results_path)
    frame_rows = [
        row
        for row in result_rows
        if row.get("video_id") and row.get("video_id") != "SUMMARY"
    ]
    latency_rows = read_csv(latency_path)

    stems = [stem_for_latency(row) for row in latency_rows]
    unique_stems = {stem for stem in stems if stem}
    n_attempted = len(unique_stems) if unique_stems else len(latency_rows)

    if unique_stems and len(unique_stems) != len(latency_rows):
        warnings.append(
            f"duplicate latency frame keys in {latency_path}: "
            f"{len(latency_rows)} rows, {len(unique_stems)} unique frames"
        )

    n_frames = len(frame_rows)
    if n_frames != EXPECTED_FRAMES:
        warnings.append(f"{quant}: n_frames={n_frames}, expected {EXPECTED_FRAMES}")
    if n_attempted != EXPECTED_FRAMES:
        warnings.append(
            f"{quant}: n_attempted={n_attempted}, expected {EXPECTED_FRAMES}"
        )

    node_f1_micro = summary_cell(result_rows, "MICRO", "node_f1")
    edge_f1_micro = summary_cell(result_rows, "MICRO", "edge_f1")
    graph_f1_micro = (
        (node_f1_micro + edge_f1_micro) / 2
        if math.isfinite(node_f1_micro) and math.isfinite(edge_f1_micro)
        else math.nan
    )

    if not math.isfinite(node_f1_micro):
        warnings.append(f"missing SUMMARY MICRO node_f1 in {results_path}")
    if not math.isfinite(edge_f1_micro):
        warnings.append(f"missing SUMMARY MICRO edge_f1 in {results_path}")

    latencies = [to_float(row.get("latency_s")) for row in latency_rows]
    predicted_tokens = [to_float(row.get("predicted_tokens_count")) for row in latency_rows]
    tokens_per_second = [to_float(row.get("tokens_per_second")) for row in latency_rows]
    time_to_first_token = [
        to_float(row.get("time_to_first_token_sec")) for row in latency_rows
    ]
    raw_outputs = sum(1 for row in latency_rows if row.get("status") == "raw")

    return {
        "model_slug": MODEL_SLUG,
        "mode": MODE,
        "ablation": ABLATION,
        "quant": quant,
        "quant_order": QUANT_ORDER.index(quant),
        "n_frames": n_frames,
        "n_attempted": n_attempted,
        "coverage": n_attempted / n_frames if n_frames else math.nan,
        "validity": mean(to_float(row.get("parsed_json")) for row in frame_rows),
        "conformity": mean(
            to_float(row.get("schema_conformant")) for row in frame_rows
        ),
        "node_f1_micro": node_f1_micro,
        "edge_f1_micro": edge_f1_micro,
        "graph_f1_micro": graph_f1_micro,
        "box_mean_iou_micro": summary_cell(result_rows, "MICRO", "box_mean_iou"),
        "latency_mean_s": mean(latencies),
        "latency_median_s": median(latencies),
        "latency_p95_s": percentile(latencies, 0.95),
        "predicted_tokens_mean": mean(predicted_tokens),
        "tokens_per_second_median": median(tokens_per_second),
        "time_to_first_token_mean_s": mean(time_to_first_token),
        "raw_outputs": raw_outputs,
    }


def format_cell(value: object) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.12g}"
    return str(value)


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: format_cell(row[column]) for column in COLUMNS})


def print_acceptance_summary(
    rows: list[dict[str, object]],
    missing_quants: list[str],
    output_path: Path,
) -> None:
    print(f"wrote {len(rows)} rows -> {output_path}")

    if missing_quants:
        print(f"missing quant levels: {', '.join(missing_quants)}")
    else:
        print("missing quant levels: none")

    if not rows:
        print("no complete quant rows available")
        return

    best_graph = max(rows, key=lambda row: float(row["graph_f1_micro"]))
    best_latency = min(rows, key=lambda row: float(row["latency_median_s"]))
    highest_raw = max(rows, key=lambda row: int(row["raw_outputs"]))

    print(
        f"best graph_f1_micro={best_graph['graph_f1_micro']:.6f} "
        f"({best_graph['quant']})"
    )
    print(
        f"best latency_median_s={best_latency['latency_median_s']:.6f} "
        f"({best_latency['quant']})"
    )
    print(
        f"highest raw_outputs={highest_raw['raw_outputs']} "
        f"({highest_raw['quant']})"
    )


def parse_args(script_dir: Path) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=default_run_root(script_dir),
        help="Structured-output run root. Must be inside this script's folder.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=script_dir / OUTPUT_NAME,
        help=f"Output CSV path. Defaults to {OUTPUT_NAME} next to this script.",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail if any expected quant level is missing.",
    )
    return parser.parse_args()


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    args = parse_args(script_dir)

    run_root = args.run_root.resolve()
    output_path = args.out.resolve()

    if not is_inside(run_root, script_dir):
        raise SystemExit(f"error: --run-root must be inside {script_dir}: {run_root}")
    if not is_inside(output_path, script_dir):
        raise SystemExit(f"error: --out must be inside {script_dir}: {output_path}")
    if not run_root.is_dir():
        raise SystemExit(f"error: run root does not exist: {run_root}")

    warnings: list[str] = []
    rows: list[dict[str, object]] = []
    missing_quants: list[str] = []

    for quant in QUANT_ORDER:
        quant_dir = run_root / f"{MODEL_SLUG}.{quant}"
        row = summarize_quant(quant=quant, quant_dir=quant_dir, warnings=warnings)
        if row is None:
            missing_quants.append(quant)
        else:
            rows.append(row)

    rows.sort(key=lambda row: int(row["quant_order"]))

    for warning in warnings:
        print(f"warning: {warning}")

    if args.require_complete and missing_quants:
        raise SystemExit(
            "error: missing expected quant levels under --require-complete: "
            + ", ".join(missing_quants)
        )
    if not rows:
        raise SystemExit("error: no complete quant rows found")

    write_summary(output_path, rows)
    print_acceptance_summary(rows, missing_quants, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
