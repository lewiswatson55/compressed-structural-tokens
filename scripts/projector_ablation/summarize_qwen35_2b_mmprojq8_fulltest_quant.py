#!/usr/bin/env python3
"""Aggregate Qwen3.5 2B CT/JSON full-test results with Q8 mmproj.

This script is CPU/file-I/O only. It does not run frame2kg-eval and does not
touch the GPU. It reads each quant directory's results_testing.csv and
latency_manifest.csv, then writes one compact paper-ready summary CSV.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Iterable


EXPECTED_FRAMES = 2849
RESULTS_NAME = "results_testing.csv"
LATENCY_NAME = "latency_manifest.csv"
OUTPUT_NAME = "qwen35_2b_ct_json_mmprojq8_fulltest_quant_summary.csv"

# Q2_K is not present in the mmproj-q8 full-test export.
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
]
EXPECTED_ROWS = len(QUANT_ORDER) * 2

COLUMNS = [
    "model_slug",
    "mode",
    "mmproj_quant",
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


def summarize_quant(
    mode: str,
    quant: str,
    quant_dir: Path,
    warnings: list[str],
) -> dict[str, object] | None:
    results_path = quant_dir / RESULTS_NAME
    latency_path = quant_dir / LATENCY_NAME

    if not quant_dir.is_dir():
        warnings.append(f"missing quant directory: {quant_dir}")
        return None
    if not results_path.is_file():
        warnings.append(f"missing {RESULTS_NAME}: {results_path}")
        return None
    if not latency_path.is_file():
        warnings.append(f"missing {LATENCY_NAME}: {latency_path}")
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
        warnings.append(f"{quant_dir.name}: n_frames={n_frames}, expected {EXPECTED_FRAMES}")
    if n_attempted != EXPECTED_FRAMES:
        warnings.append(
            f"{quant_dir.name}: n_attempted={n_attempted}, expected {EXPECTED_FRAMES}"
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

    model_slug = quant_dir.name.rsplit(".", 1)[0]
    return {
        "model_slug": model_slug,
        "mode": mode,
        "mmproj_quant": "Q8_0",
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


def print_acceptance_summary(rows: list[dict[str, object]], output_path: Path) -> None:
    print(f"wrote {len(rows)} rows -> {output_path}")

    for mode in ["ct", "json"]:
        mode_rows = [row for row in rows if row["mode"] == mode]
        best_graph = max(mode_rows, key=lambda row: float(row["graph_f1_micro"]))
        best_latency = min(mode_rows, key=lambda row: float(row["latency_median_s"]))
        print(
            f"{mode}: best graph_f1_micro={best_graph['graph_f1_micro']:.6f} "
            f"({best_graph['quant']}); best latency_median_s="
            f"{best_latency['latency_median_s']:.6f} ({best_latency['quant']})"
        )

    if len(rows) == EXPECTED_ROWS:
        print(f"confirmed all {EXPECTED_ROWS} rows were written")


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=script_dir / OUTPUT_NAME,
        help=f"Output CSV path. Defaults to {OUTPUT_NAME} next to this script.",
    )
    args = parser.parse_args()

    runs = {
        "ct": script_dir
        / "testing_q35-2b_quant_sweep_outputs_CT_mmprojq8"
        / "20260628_123736",
        "json": script_dir
        / "testing_q35-2b_quant_sweep_outputs_json_mmprojq8"
        / "20260629_041908",
    }

    warnings: list[str] = []
    rows: list[dict[str, object]] = []

    for mode, run_root in runs.items():
        model_slug = f"frame2kg-qwen3.5-2b-{mode}"
        if not run_root.is_dir():
            warnings.append(f"missing run root: {run_root}")
            continue
        for quant in QUANT_ORDER:
            row = summarize_quant(
                mode=mode,
                quant=quant,
                quant_dir=run_root / f"{model_slug}.{quant}",
                warnings=warnings,
            )
            if row is not None:
                rows.append(row)

    rows.sort(key=lambda row: (str(row["mode"]), int(row["quant_order"])))

    for warning in warnings:
        print(f"warning: {warning}")

    if len(rows) != EXPECTED_ROWS:
        raise SystemExit(f"error: expected {EXPECTED_ROWS} rows, found {len(rows)}")

    write_summary(args.out, rows)
    print_acceptance_summary(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
