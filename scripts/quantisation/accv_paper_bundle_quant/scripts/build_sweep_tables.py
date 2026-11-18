#!/usr/bin/env python3
"""Aggregate an evaluated quant sweep into ONE paper-ready summary CSV.

Reads what's already on disk -- the per-dir eval results
(<root>/<model>/<quant>/<results-name>) and the per-dir latency_manifest.csv --
and writes a single row per model x quant with the averaged quality + latency
metrics needed for the paper. No re-evaluation, no per-frame dump.

Paths default to the bundle layout (data/quant_sweep next to this scripts/ dir);
override with --results-root / --out. Normally run via build_tables.sh.
"""

import argparse
import glob
import re
from pathlib import Path

import pandas as pd

# Quant levels ordered by decreasing precision/size, for plotting degradation.
QUANT_ORDER = [
    "F16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M",
    "Q4_K_S", "IQ4_XS", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K",
]

# Final column order (paper layout). Graph F1 sits right after Edge F1.
COLUMNS = [
    "model_slug", "model_family", "mode", "quant", "quant_order",
    "n_frames", "n_attempted", "coverage", "validity", "conformity",
    "node_precision_micro", "node_recall_micro", "node_f1_micro",
    "edge_precision_micro", "edge_recall_micro", "edge_f1_micro",
    "graph_f1_micro",
    "node_f1_macro", "edge_f1_macro", "graph_f1_macro",
    "box_mean_iou_micro", "box_iou@0.5_micro", "box_iou@0.75_micro",
    "latency_mean_s", "latency_median_s", "latency_p95_s",
    "tokens_per_second_median", "predicted_tokens_mean", "time_to_first_token_mean_s",
]


def model_family(slug: str) -> str:
    """frame2kg-gemma4-e2b-ct -> gemma4-e2b."""
    return re.sub(r"-(ct|json)$", "", re.sub(r"^frame2kg-", "", slug))


def _cell(df: pd.DataFrame, which: str, col: str) -> float:
    """Pull one value from the SUMMARY MICRO/MACRO footer row (NaN if absent)."""
    row = df[(df["video_id"] == "SUMMARY") & (df["frame_no"].astype(str) == which)]
    if row.empty or col not in df.columns:
        return float("nan")
    return pd.to_numeric(row.iloc[0][col], errors="coerce")


def load_results(results_root: Path, results_name: str) -> pd.DataFrame:
    """One quality row per model x quant from each per-dir results CSV."""
    rows = []
    for path in sorted(results_root.rglob(results_name)):
        model_slug, quant = path.parts[-3], path.parts[-2]
        df = pd.read_csv(path)
        frames = df[df["video_id"].notna() & (df["video_id"] != "SUMMARY")]

        node_f1_micro = _cell(df, "MICRO", "node_f1")
        edge_f1_micro = _cell(df, "MICRO", "edge_f1")
        node_f1_macro = _cell(df, "MACRO", "node_f1")
        edge_f1_macro = _cell(df, "MACRO", "edge_f1")

        rows.append({
            "model_slug": model_slug,
            "model_family": model_family(model_slug),
            "mode": "json" if model_slug.endswith("-json") else "ct",
            "quant": quant,
            "quant_order": QUANT_ORDER.index(quant) if quant in QUANT_ORDER else len(QUANT_ORDER),
            "n_frames": len(frames),
            "validity": pd.to_numeric(frames["parsed_json"], errors="coerce").mean(),
            "conformity": pd.to_numeric(frames["schema_conformant"], errors="coerce").mean(),
            "node_precision_micro": _cell(df, "MICRO", "node_precision"),
            "node_recall_micro": _cell(df, "MICRO", "node_recall"),
            "node_f1_micro": node_f1_micro,
            "edge_precision_micro": _cell(df, "MICRO", "edge_precision"),
            "edge_recall_micro": _cell(df, "MICRO", "edge_recall"),
            "edge_f1_micro": edge_f1_micro,
            "graph_f1_micro": (node_f1_micro + edge_f1_micro) / 2,
            "node_f1_macro": node_f1_macro,
            "edge_f1_macro": edge_f1_macro,
            "graph_f1_macro": (node_f1_macro + edge_f1_macro) / 2,
            "box_mean_iou_micro": _cell(df, "MICRO", "box_mean_iou"),
            "box_iou@0.5_micro": _cell(df, "MICRO", "box_iou@0.5_coverage"),
            "box_iou@0.75_micro": _cell(df, "MICRO", "box_iou@0.75_coverage"),
        })
    return pd.DataFrame(rows)


def load_latency(results_root: Path) -> pd.DataFrame:
    """Per model x quant latency stats from the per-dir latency_manifest.csv files."""
    frames = []
    for m in glob.glob(str(results_root / "**" / "latency_manifest.csv"), recursive=True):
        p = Path(m)
        df = pd.read_csv(m)
        df["model_slug"], df["quant"] = p.parts[-3], p.parts[-2]
        frames.append(df)
    lat = pd.concat(frames, ignore_index=True)
    for c in ["latency_s", "tokens_per_second", "time_to_first_token_sec",
              "predicted_tokens_count"]:
        lat[c] = pd.to_numeric(lat[c], errors="coerce")

    # tokens_per_second uses the MEDIAN: failed 1-token generations get a
    # sentinel tps of 1e6 from the backend, which wrecks the mean. predicted
    # tokens (mean) is the honest runaway signal (high = generating to the cap).
    return lat.groupby(["model_slug", "quant"]).agg(
        n_attempted=("stem", "nunique"),
        latency_mean_s=("latency_s", "mean"),
        latency_median_s=("latency_s", "median"),
        latency_p95_s=("latency_s", lambda s: s.quantile(0.95)),
        tokens_per_second_median=("tokens_per_second", "median"),
        predicted_tokens_mean=("predicted_tokens_count", "mean"),
        time_to_first_token_mean_s=("time_to_first_token_sec", "mean"),
    ).reset_index()


def main():
    here = Path(__file__).resolve().parent
    bundle = here.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=bundle / "data")
    ap.add_argument("--results-name", default="results_quant_valdev_final.csv")
    ap.add_argument("--out", type=Path, default=bundle / "data" / "valdev_quant_summary.csv")
    args = ap.parse_args()

    summary = load_results(args.results_root, args.results_name)
    latency = load_latency(args.results_root)

    out = summary.merge(latency, on=["model_slug", "quant"], how="left")
    out["coverage"] = (out["n_attempted"] / out["n_frames"]).clip(upper=1.0)
    out = out[COLUMNS].sort_values(["model_family", "mode", "quant_order"]).reset_index(drop=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} rows ({out['model_slug'].nunique()} models x "
          f"{out['quant'].nunique()} quants) -> {args.out}")


if __name__ == "__main__":
    main()
