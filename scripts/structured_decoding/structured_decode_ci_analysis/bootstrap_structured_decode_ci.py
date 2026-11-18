#!/usr/bin/env python3
"""Bootstrap CIs for the Qwen3.5 2B structured-decoding ablation.

CPU/file-I/O only. This script does not run inference, does not run
frame2kg-eval, and does not touch the GPU.

It reads the structured-decoding per-quant outputs from the parent ablation
folder and writes all generated analysis artifacts into this script's folder.
It also reads the normal Qwen3.5 2B JSON full-test baseline for paired
structured-vs-normal JSON deltas. All generated files stay in this script's
folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


EXPECTED_FRAMES = 2849
MODEL_SLUG = "frame2kg-qwen3.5-2b-json"
MODE = "json"
ABLATION = "structured_decode"
RESULTS_NAME = "results_quant_structureddecode_final.csv"
BASELINE_RESULTS_NAME = "results_testing.csv"
LATENCY_NAME = "latency_manifest.csv"

SUMMARY_NAME = "structured_decode_ci_summary.csv"
PAIRED_NAME = "structured_decode_vs_json_paired_bootstrap.csv"
NOTES_NAME = "structured_decode_ci_notes.md"
DETAILS_NAME = "structured_decode_ci_details.json"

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

SUMMARY_COLUMNS = [
    "model_slug",
    "mode",
    "ablation",
    "quant",
    "quant_order",
    "n_frames",
    "n_attempted",
    "coverage",
    "raw_outputs",
    "validity",
    "conformity",
    "node_f1",
    "node_f1_ci_low",
    "node_f1_ci_high",
    "edge_f1",
    "edge_f1_ci_low",
    "edge_f1_ci_high",
    "graph_f1",
    "graph_f1_ci_low",
    "graph_f1_ci_high",
    "latency_median_s",
    "latency_median_ci_low_s",
    "latency_median_ci_high_s",
    "predicted_tokens_mean",
    "predicted_tokens_mean_ci_low",
    "predicted_tokens_mean_ci_high",
]

PAIRED_COLUMNS = [
    "quant",
    "n_matched_frames",
    "baseline_graph_f1",
    "structured_graph_f1",
    "graph_f1_delta",
    "graph_f1_delta_ci_low",
    "graph_f1_delta_ci_high",
    "baseline_latency_median_s",
    "structured_latency_median_s",
    "latency_median_delta_s",
    "latency_median_delta_ci_low_s",
    "latency_median_delta_ci_high_s",
    "baseline_predicted_tokens_mean",
    "structured_predicted_tokens_mean",
    "predicted_tokens_delta",
    "predicted_tokens_delta_ci_low",
    "predicted_tokens_delta_ci_high",
    "structured_raw_outputs",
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


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def f1_from_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    precision_den = tp + fp
    recall_den = tp + fn
    precision = np.divide(
        tp,
        precision_den,
        out=np.zeros_like(tp, dtype=float),
        where=precision_den != 0,
    )
    recall = np.divide(
        tp,
        recall_den,
        out=np.zeros_like(tp, dtype=float),
        where=recall_den != 0,
    )
    f1_den = precision + recall
    return np.divide(
        2 * precision * recall,
        f1_den,
        out=np.zeros_like(precision, dtype=float),
        where=f1_den != 0,
    )


def ci95(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def stem_for_latency(row: dict[str, str]) -> str:
    video_id = row.get("video_id", "").strip()
    frame_number = row.get("frame_number", "").strip()
    if video_id and frame_number:
        return f"{video_id}.{frame_number}"
    return row.get("stem", "").strip()


def frame_key(video_id: object, frame_value: object) -> tuple[str, int] | None:
    video = str(video_id or "").strip()
    frame_text = str(frame_value or "").strip()
    if not video or not frame_text:
        return None
    try:
        return video, int(float(frame_text))
    except ValueError:
        return None


def result_frame_map(rows: list[dict[str, str]]) -> dict[tuple[str, int], dict[str, str]]:
    out: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        if not row.get("video_id") or row.get("video_id") == "SUMMARY":
            continue
        key = frame_key(row.get("video_id"), row.get("frame_no"))
        if key is not None:
            out[key] = row
    return out


def latency_frame_map(rows: list[dict[str, str]]) -> dict[tuple[str, int], dict[str, str]]:
    out: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        key = frame_key(row.get("video_id"), row.get("frame_number"))
        if key is not None:
            out[key] = row
    return out


def numeric_array(rows: list[dict[str, str]], column: str) -> np.ndarray:
    return np.array([to_float(row.get(column)) for row in rows], dtype=float)


def load_quant_inputs(quant_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    return read_csv(quant_dir / RESULTS_NAME), read_csv(quant_dir / LATENCY_NAME)


def load_baseline_quant_inputs(
    quant_dir: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    return read_csv(quant_dir / BASELINE_RESULTS_NAME), read_csv(quant_dir / LATENCY_NAME)


def summarize_quant(
    quant: str,
    quant_dir: Path,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    result_rows, latency_rows = load_quant_inputs(quant_dir)
    frame_rows = [
        row
        for row in result_rows
        if row.get("video_id") and row.get("video_id") != "SUMMARY"
    ]

    n_frames = len(frame_rows)
    stems = [stem_for_latency(row) for row in latency_rows]
    unique_stems = {stem for stem in stems if stem}
    n_attempted = len(unique_stems) if unique_stems else len(latency_rows)
    raw_outputs = sum(1 for row in latency_rows if row.get("status") == "raw")

    node_tp = numeric_array(frame_rows, "node_tp")
    node_fp = numeric_array(frame_rows, "node_fp")
    node_fn = numeric_array(frame_rows, "node_fn")
    edge_tp = numeric_array(frame_rows, "edge_tp")
    edge_fp = numeric_array(frame_rows, "edge_fp")
    edge_fn = numeric_array(frame_rows, "edge_fn")

    node_point = f1_from_counts(
        np.array([np.nansum(node_tp)]),
        np.array([np.nansum(node_fp)]),
        np.array([np.nansum(node_fn)]),
    )[0]
    edge_point = f1_from_counts(
        np.array([np.nansum(edge_tp)]),
        np.array([np.nansum(edge_fp)]),
        np.array([np.nansum(edge_fn)]),
    )[0]
    graph_point = (node_point + edge_point) / 2

    latency = numeric_array(latency_rows, "latency_s")
    predicted_tokens = numeric_array(latency_rows, "predicted_tokens_count")

    frame_idx = rng.integers(0, n_frames, size=(n_boot, n_frames), endpoint=False)
    node_boot = f1_from_counts(
        np.nansum(node_tp[frame_idx], axis=1),
        np.nansum(node_fp[frame_idx], axis=1),
        np.nansum(node_fn[frame_idx], axis=1),
    )
    edge_boot = f1_from_counts(
        np.nansum(edge_tp[frame_idx], axis=1),
        np.nansum(edge_fp[frame_idx], axis=1),
        np.nansum(edge_fn[frame_idx], axis=1),
    )
    graph_boot = (node_boot + edge_boot) / 2

    latency_idx = rng.integers(
        0, len(latency), size=(n_boot, len(latency)), endpoint=False
    )
    latency_boot = np.nanmedian(latency[latency_idx], axis=1)
    token_boot = np.nanmean(predicted_tokens[latency_idx], axis=1)

    node_lo, node_hi = ci95(node_boot)
    edge_lo, edge_hi = ci95(edge_boot)
    graph_lo, graph_hi = ci95(graph_boot)
    latency_lo, latency_hi = ci95(latency_boot)
    tokens_lo, tokens_hi = ci95(token_boot)

    validity = float(np.nanmean(numeric_array(frame_rows, "parsed_json")))
    conformity = float(np.nanmean(numeric_array(frame_rows, "schema_conformant")))

    return {
        "model_slug": MODEL_SLUG,
        "mode": MODE,
        "ablation": ABLATION,
        "quant": quant,
        "quant_order": QUANT_ORDER.index(quant),
        "n_frames": n_frames,
        "n_attempted": n_attempted,
        "coverage": n_attempted / n_frames if n_frames else math.nan,
        "raw_outputs": raw_outputs,
        "validity": validity,
        "conformity": conformity,
        "node_f1": float(node_point),
        "node_f1_ci_low": node_lo,
        "node_f1_ci_high": node_hi,
        "edge_f1": float(edge_point),
        "edge_f1_ci_low": edge_lo,
        "edge_f1_ci_high": edge_hi,
        "graph_f1": float(graph_point),
        "graph_f1_ci_low": graph_lo,
        "graph_f1_ci_high": graph_hi,
        "latency_median_s": float(np.nanmedian(latency)),
        "latency_median_ci_low_s": latency_lo,
        "latency_median_ci_high_s": latency_hi,
        "predicted_tokens_mean": float(np.nanmean(predicted_tokens)),
        "predicted_tokens_mean_ci_low": tokens_lo,
        "predicted_tokens_mean_ci_high": tokens_hi,
    }


def graph_f1_point(
    node_tp: np.ndarray,
    node_fp: np.ndarray,
    node_fn: np.ndarray,
    edge_tp: np.ndarray,
    edge_fp: np.ndarray,
    edge_fn: np.ndarray,
) -> float:
    node = f1_from_counts(
        np.array([np.nansum(node_tp)]),
        np.array([np.nansum(node_fp)]),
        np.array([np.nansum(node_fn)]),
    )[0]
    edge = f1_from_counts(
        np.array([np.nansum(edge_tp)]),
        np.array([np.nansum(edge_fp)]),
        np.array([np.nansum(edge_fn)]),
    )[0]
    return float((node + edge) / 2)


def graph_f1_boot(
    node_tp: np.ndarray,
    node_fp: np.ndarray,
    node_fn: np.ndarray,
    edge_tp: np.ndarray,
    edge_fp: np.ndarray,
    edge_fn: np.ndarray,
    idx: np.ndarray,
) -> np.ndarray:
    node = f1_from_counts(
        np.nansum(node_tp[idx], axis=1),
        np.nansum(node_fp[idx], axis=1),
        np.nansum(node_fn[idx], axis=1),
    )
    edge = f1_from_counts(
        np.nansum(edge_tp[idx], axis=1),
        np.nansum(edge_fp[idx], axis=1),
        np.nansum(edge_fn[idx], axis=1),
    )
    return (node + edge) / 2


def summarize_paired_delta(
    quant: str,
    structured_quant_dir: Path,
    baseline_quant_dir: Path,
    rng: np.random.Generator,
    n_boot: int,
) -> dict[str, Any]:
    structured_results, structured_latency = load_quant_inputs(structured_quant_dir)
    baseline_results, baseline_latency = load_baseline_quant_inputs(baseline_quant_dir)

    structured_result_map = result_frame_map(structured_results)
    baseline_result_map = result_frame_map(baseline_results)
    structured_latency_map = latency_frame_map(structured_latency)
    baseline_latency_map = latency_frame_map(baseline_latency)

    common_keys = sorted(
        set(structured_result_map)
        & set(baseline_result_map)
        & set(structured_latency_map)
        & set(baseline_latency_map)
    )
    if not common_keys:
        raise ValueError(f"no matched frame keys for {quant}")

    structured_rows = [structured_result_map[key] for key in common_keys]
    baseline_rows = [baseline_result_map[key] for key in common_keys]
    structured_lat_rows = [structured_latency_map[key] for key in common_keys]
    baseline_lat_rows = [baseline_latency_map[key] for key in common_keys]

    structured_node_tp = numeric_array(structured_rows, "node_tp")
    structured_node_fp = numeric_array(structured_rows, "node_fp")
    structured_node_fn = numeric_array(structured_rows, "node_fn")
    structured_edge_tp = numeric_array(structured_rows, "edge_tp")
    structured_edge_fp = numeric_array(structured_rows, "edge_fp")
    structured_edge_fn = numeric_array(structured_rows, "edge_fn")

    baseline_node_tp = numeric_array(baseline_rows, "node_tp")
    baseline_node_fp = numeric_array(baseline_rows, "node_fp")
    baseline_node_fn = numeric_array(baseline_rows, "node_fn")
    baseline_edge_tp = numeric_array(baseline_rows, "edge_tp")
    baseline_edge_fp = numeric_array(baseline_rows, "edge_fp")
    baseline_edge_fn = numeric_array(baseline_rows, "edge_fn")

    structured_graph = graph_f1_point(
        structured_node_tp,
        structured_node_fp,
        structured_node_fn,
        structured_edge_tp,
        structured_edge_fp,
        structured_edge_fn,
    )
    baseline_graph = graph_f1_point(
        baseline_node_tp,
        baseline_node_fp,
        baseline_node_fn,
        baseline_edge_tp,
        baseline_edge_fp,
        baseline_edge_fn,
    )

    structured_latency_arr = numeric_array(structured_lat_rows, "latency_s")
    baseline_latency_arr = numeric_array(baseline_lat_rows, "latency_s")
    structured_tokens_arr = numeric_array(structured_lat_rows, "predicted_tokens_count")
    baseline_tokens_arr = numeric_array(baseline_lat_rows, "predicted_tokens_count")

    idx = rng.integers(
        0, len(common_keys), size=(n_boot, len(common_keys)), endpoint=False
    )

    structured_graph_boot = graph_f1_boot(
        structured_node_tp,
        structured_node_fp,
        structured_node_fn,
        structured_edge_tp,
        structured_edge_fp,
        structured_edge_fn,
        idx,
    )
    baseline_graph_boot = graph_f1_boot(
        baseline_node_tp,
        baseline_node_fp,
        baseline_node_fn,
        baseline_edge_tp,
        baseline_edge_fp,
        baseline_edge_fn,
        idx,
    )
    graph_delta_boot = structured_graph_boot - baseline_graph_boot

    latency_delta_boot = (
        np.nanmedian(structured_latency_arr[idx], axis=1)
        - np.nanmedian(baseline_latency_arr[idx], axis=1)
    )
    tokens_delta_boot = (
        np.nanmean(structured_tokens_arr[idx], axis=1)
        - np.nanmean(baseline_tokens_arr[idx], axis=1)
    )

    graph_lo, graph_hi = ci95(graph_delta_boot)
    latency_lo, latency_hi = ci95(latency_delta_boot)
    tokens_lo, tokens_hi = ci95(tokens_delta_boot)
    raw_outputs = sum(1 for row in structured_lat_rows if row.get("status") == "raw")

    return {
        "quant": quant,
        "n_matched_frames": len(common_keys),
        "baseline_graph_f1": baseline_graph,
        "structured_graph_f1": structured_graph,
        "graph_f1_delta": structured_graph - baseline_graph,
        "graph_f1_delta_ci_low": graph_lo,
        "graph_f1_delta_ci_high": graph_hi,
        "baseline_latency_median_s": float(np.nanmedian(baseline_latency_arr)),
        "structured_latency_median_s": float(np.nanmedian(structured_latency_arr)),
        "latency_median_delta_s": float(
            np.nanmedian(structured_latency_arr) - np.nanmedian(baseline_latency_arr)
        ),
        "latency_median_delta_ci_low_s": latency_lo,
        "latency_median_delta_ci_high_s": latency_hi,
        "baseline_predicted_tokens_mean": float(np.nanmean(baseline_tokens_arr)),
        "structured_predicted_tokens_mean": float(np.nanmean(structured_tokens_arr)),
        "predicted_tokens_delta": float(
            np.nanmean(structured_tokens_arr) - np.nanmean(baseline_tokens_arr)
        ),
        "predicted_tokens_delta_ci_low": tokens_lo,
        "predicted_tokens_delta_ci_high": tokens_hi,
        "structured_raw_outputs": raw_outputs,
    }


def format_cell(value: object) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.12g}"
    return str(value)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: format_cell(row[column]) for column in SUMMARY_COLUMNS})


def write_paired_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PAIRED_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: format_cell(row[column]) for column in PAIRED_COLUMNS})


def ci_text(row: dict[str, Any], metric: str, decimals: int = 3) -> str:
    value = row[metric]
    lo = row[f"{metric}_ci_low"]
    hi = row[f"{metric}_ci_high"]
    return f"{value:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def latency_ci_text(row: dict[str, Any]) -> str:
    return (
        f"{row['latency_median_s']:.3f} "
        f"[{row['latency_median_ci_low_s']:.3f}, "
        f"{row['latency_median_ci_high_s']:.3f}] s"
    )


def delta_ci_text(
    row: dict[str, Any],
    metric: str,
    low_key: str,
    high_key: str,
    decimals: int = 3,
) -> str:
    return (
        f"{row[metric]:+.{decimals}f} "
        f"[{row[low_key]:+.{decimals}f}, {row[high_key]:+.{decimals}f}]"
    )


def write_notes(
    path: Path,
    rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    missing_quants: list[str],
    n_boot: int,
    seed: int,
) -> None:
    best_graph = max(rows, key=lambda row: float(row["graph_f1"]))
    fastest = min(rows, key=lambda row: float(row["latency_median_s"]))
    highest_raw = max(rows, key=lambda row: int(row["raw_outputs"]))

    lines = [
        "# Structured-Decoding Ablation CI Notes",
        "",
        "This summarizes bootstrap confidence intervals for the structured-decoding ablation.",
        "",
        "## Method",
        "",
        f"- Bootstrap replicates: `{n_boot}`",
        f"- Random seed: `{seed}`",
        f"- Frame resample size per replicate: `{EXPECTED_FRAMES}`",
        "- Quality CI: resample frames, pool node/edge TP/FP/FN, recompute micro F1, "
        "then compute `GraphF1 = (Node F1 + Edge F1) / 2`.",
        "- Latency CI: resample frame-level `latency_s` and recompute median latency.",
        "- Output-token CI: resample frame-level `predicted_tokens_count` and recompute mean output tokens.",
        "- Paired deltas: align structured and normal JSON by frame ID, resample matched frames, "
        "and compute `structured - normal_json` deltas per replicate.",
        "",
        "## Current Coverage",
        "",
        f"- Quant rows analysed: `{len(rows)}`",
        f"- Paired baseline rows analysed: `{len(paired_rows)}`",
        "- Missing quant levels: "
        + (", ".join(f"`{q}`" for q in missing_quants) if missing_quants else "none"),
        "",
        "## Headline Results",
        "",
        f"- Best GraphF1: `{best_graph['quant']}` = {ci_text(best_graph, 'graph_f1', 3)}",
        f"- Fastest median latency: `{fastest['quant']}` = {latency_ci_text(fastest)}",
        f"- Highest raw outputs: `{highest_raw['quant']}` = `{highest_raw['raw_outputs']}` raw outputs",
        "",
        "## Per-Quant Summary",
        "",
        "| Quant | GraphF1 95% CI | Median latency 95% CI | Mean output tokens 95% CI | Raw outputs | Validity | Conformity |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['quant']}`",
                    ci_text(row, "graph_f1", 3),
                    latency_ci_text(row),
                    (
                        f"{row['predicted_tokens_mean']:.1f} "
                        f"[{row['predicted_tokens_mean_ci_low']:.1f}, "
                        f"{row['predicted_tokens_mean_ci_high']:.1f}]"
                    ),
                    str(row["raw_outputs"]),
                    f"{row['validity']:.3f}",
                    f"{row['conformity']:.3f}",
                ]
            )
            + " |"
        )

    if paired_rows:
        mean_graph_delta = float(np.mean([row["graph_f1_delta"] for row in paired_rows]))
        mean_latency_delta = float(
            np.mean([row["latency_median_delta_s"] for row in paired_rows])
        )
        mean_token_delta = float(
            np.mean([row["predicted_tokens_delta"] for row in paired_rows])
        )

        lines.extend(
            [
                "",
                "## Paired Delta vs Normal JSON",
                "",
                "Deltas are `structured_decode - normal_json`, matched by quant and frame ID.",
                "",
                f"- Mean GraphF1 delta across matched quants: `{mean_graph_delta:+.3f}`",
                f"- Mean median-latency delta across matched quants: `{mean_latency_delta:+.3f} s`",
                f"- Mean output-token delta across matched quants: `{mean_token_delta:+.1f}`",
                "",
                "| Quant | GraphF1 delta 95% CI | Median latency delta 95% CI | Mean output-token delta 95% CI | Structured raw outputs |",
                "|---|---:|---:|---:|---:|",
            ]
        )

        for row in paired_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{row['quant']}`",
                        delta_ci_text(
                            row,
                            "graph_f1_delta",
                            "graph_f1_delta_ci_low",
                            "graph_f1_delta_ci_high",
                            3,
                        ),
                        delta_ci_text(
                            row,
                            "latency_median_delta_s",
                            "latency_median_delta_ci_low_s",
                            "latency_median_delta_ci_high_s",
                            3,
                        )
                        + " s",
                        delta_ci_text(
                            row,
                            "predicted_tokens_delta",
                            "predicted_tokens_delta_ci_low",
                            "predicted_tokens_delta_ci_high",
                            1,
                        ),
                        str(row["structured_raw_outputs"]),
                    ]
                )
                + " |"
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def write_details(
    path: Path,
    rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    missing_quants: list[str],
    warnings: list[str],
    run_root: Path,
    baseline_root: Path,
    n_boot: int,
    seed: int,
) -> None:
    details = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_slug": MODEL_SLUG,
        "mode": MODE,
        "ablation": ABLATION,
        "run_root": str(run_root),
        "baseline_root": str(baseline_root),
        "results_name": RESULTS_NAME,
        "baseline_results_name": BASELINE_RESULTS_NAME,
        "latency_name": LATENCY_NAME,
        "n_boot": n_boot,
        "seed": seed,
        "expected_frames": EXPECTED_FRAMES,
        "quant_order": QUANT_ORDER,
        "missing_quants": missing_quants,
        "warnings": warnings,
        "rows_written": len(rows),
        "paired_rows_written": len(paired_rows),
    }
    path.write_text(json.dumps(details, indent=2), encoding="utf-8")


def parse_args(script_dir: Path, ablation_root: Path) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=ablation_root
        / "testing_q35-2b_quant_sweep_outputs_json_structuredoutput"
        / "20260705_042044",
        help="Structured-output run root. Must be inside the parent ablation folder.",
    )
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=ablation_root.parent
        / "2.5 Qwen3.5 2b CT JSON Full_Testing"
        / "testing_q35-2b_quant_sweep_outputs_json"
        / "20260627_192002",
        help="Normal JSON full-test baseline run root. Read-only input.",
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail if any expected quant level is missing.",
    )
    return parser.parse_args()


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    ablation_root = script_dir.parent.resolve()
    args = parse_args(script_dir, ablation_root)

    run_root = args.run_root.resolve()
    baseline_root = args.baseline_root.resolve()
    if not is_inside(run_root, ablation_root):
        raise SystemExit(f"error: --run-root must be inside {ablation_root}: {run_root}")
    if not run_root.is_dir():
        raise SystemExit(f"error: run root does not exist: {run_root}")
    if not baseline_root.is_dir():
        raise SystemExit(f"error: baseline root does not exist: {baseline_root}")
    if args.n_boot <= 0:
        raise SystemExit("error: --n-boot must be positive")

    rng = np.random.default_rng(args.seed)
    paired_rng = np.random.default_rng(args.seed + 1)
    rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    missing_quants: list[str] = []
    warnings: list[str] = []

    for quant in QUANT_ORDER:
        quant_dir = run_root / f"{MODEL_SLUG}.{quant}"
        results_path = quant_dir / RESULTS_NAME
        latency_path = quant_dir / LATENCY_NAME

        if not quant_dir.is_dir():
            warnings.append(f"missing quant directory for {quant}: {quant_dir}")
            missing_quants.append(quant)
            continue
        if not results_path.is_file():
            warnings.append(f"missing {RESULTS_NAME} for {quant}: {results_path}")
            missing_quants.append(quant)
            continue
        if not latency_path.is_file():
            warnings.append(f"missing {LATENCY_NAME} for {quant}: {latency_path}")
            missing_quants.append(quant)
            continue

        row = summarize_quant(quant, quant_dir, rng, args.n_boot)
        if row["n_frames"] != EXPECTED_FRAMES:
            warnings.append(
                f"{quant}: n_frames={row['n_frames']}, expected {EXPECTED_FRAMES}"
            )
        if row["n_attempted"] != EXPECTED_FRAMES:
            warnings.append(
                f"{quant}: n_attempted={row['n_attempted']}, expected {EXPECTED_FRAMES}"
            )
        rows.append(row)

        baseline_quant_dir = baseline_root / f"{MODEL_SLUG}.{quant}"
        baseline_results_path = baseline_quant_dir / BASELINE_RESULTS_NAME
        baseline_latency_path = baseline_quant_dir / LATENCY_NAME
        if not baseline_quant_dir.is_dir():
            warnings.append(f"missing baseline quant directory for {quant}: {baseline_quant_dir}")
            continue
        if not baseline_results_path.is_file():
            warnings.append(
                f"missing baseline {BASELINE_RESULTS_NAME} for {quant}: "
                f"{baseline_results_path}"
            )
            continue
        if not baseline_latency_path.is_file():
            warnings.append(
                f"missing baseline {LATENCY_NAME} for {quant}: {baseline_latency_path}"
            )
            continue
        if file_sha256(results_path) == file_sha256(baseline_results_path):
            warnings.append(
                f"{quant}: structured results file is byte-identical to baseline "
                f"results file"
            )
        if file_sha256(latency_path) == file_sha256(baseline_latency_path):
            warnings.append(
                f"{quant}: structured latency file is byte-identical to baseline "
                f"latency file"
            )

        paired_row = summarize_paired_delta(
            quant=quant,
            structured_quant_dir=quant_dir,
            baseline_quant_dir=baseline_quant_dir,
            rng=paired_rng,
            n_boot=args.n_boot,
        )
        if paired_row["n_matched_frames"] != EXPECTED_FRAMES:
            warnings.append(
                f"{quant}: n_matched_frames={paired_row['n_matched_frames']}, "
                f"expected {EXPECTED_FRAMES}"
            )
        paired_rows.append(paired_row)

    rows.sort(key=lambda row: int(row["quant_order"]))
    paired_rows.sort(key=lambda row: QUANT_ORDER.index(str(row["quant"])))

    for warning in warnings:
        print(f"warning: {warning}")

    if args.require_complete and missing_quants:
        raise SystemExit(
            "error: missing expected quant levels under --require-complete: "
            + ", ".join(missing_quants)
        )
    if not rows:
        raise SystemExit("error: no complete quant rows found")

    summary_path = script_dir / SUMMARY_NAME
    paired_path = script_dir / PAIRED_NAME
    notes_path = script_dir / NOTES_NAME
    details_path = script_dir / DETAILS_NAME

    write_summary(summary_path, rows)
    write_paired_summary(paired_path, paired_rows)
    write_notes(notes_path, rows, paired_rows, missing_quants, args.n_boot, args.seed)
    write_details(
        details_path,
        rows,
        paired_rows,
        missing_quants,
        warnings,
        run_root,
        baseline_root,
        args.n_boot,
        args.seed,
    )

    best_graph = max(rows, key=lambda row: float(row["graph_f1"]))
    fastest = min(rows, key=lambda row: float(row["latency_median_s"]))
    highest_raw = max(rows, key=lambda row: int(row["raw_outputs"]))

    print(f"rows written: {len(rows)}")
    print(f"paired rows written: {len(paired_rows)}")
    print("quant levels analysed: " + ", ".join(row["quant"] for row in rows))
    print(
        "missing quant levels: "
        + (", ".join(missing_quants) if missing_quants else "none")
    )
    print(
        f"best GraphF1: {best_graph['quant']} "
        f"{best_graph['graph_f1']:.6f} "
        f"[{best_graph['graph_f1_ci_low']:.6f}, "
        f"{best_graph['graph_f1_ci_high']:.6f}]"
    )
    print(
        f"fastest median latency: {fastest['quant']} "
        f"{fastest['latency_median_s']:.6f}s "
        f"[{fastest['latency_median_ci_low_s']:.6f}, "
        f"{fastest['latency_median_ci_high_s']:.6f}]"
    )
    print(f"highest raw-output quant: {highest_raw['quant']} ({highest_raw['raw_outputs']})")
    if paired_rows:
        mean_graph_delta = float(np.mean([row["graph_f1_delta"] for row in paired_rows]))
        print(f"mean paired GraphF1 delta: {mean_graph_delta:+.6f}")
        print("paired deltas by quant:")
        for paired_row in paired_rows:
            print(
                f"{paired_row['quant']}: "
                f"graph_delta={paired_row['graph_f1_delta']:+.6f} "
                f"[{paired_row['graph_f1_delta_ci_low']:+.6f}, "
                f"{paired_row['graph_f1_delta_ci_high']:+.6f}], "
                f"latency_delta={paired_row['latency_median_delta_s']:+.6f}s, "
                f"token_delta={paired_row['predicted_tokens_delta']:+.3f}"
            )
    print(f"wrote {summary_path}")
    print(f"wrote {paired_path}")
    print(f"wrote {notes_path}")
    print(f"wrote {details_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
