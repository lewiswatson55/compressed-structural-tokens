"""Shared helpers for the Frame2KG backend-eval figures.

Single source of truth for: loading/parsing the summary CSV, the model registry
(family / size / variant), the family colour palette, marker styles, metric display
labels, and figure saving. Change terminology / colours HERE and both figures update.

Read-only w.r.t. the data: nothing in here writes to the CSV.
"""
from __future__ import annotations
import os
import matplotlib.pyplot as plt
import pandas as pd

# --------------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(
    os.path.dirname(HERE), "full_eval_summary_with_runtime.csv"
)
DEFAULT_OUTDIR = HERE

# --------------------------------------------------------------------------- labels
# The ONE place to rename a metric. Old "Avg F1" is now GraphF1 (== graph_f1 column,
# which is exactly (node_micro_f1 + edge_micro_f1) / 2).
METRIC_LABELS = {
    "graph_f1": "GraphF1",
    "node_micro_f1": "Node micro-F1",
    "edge_micro_f1": "Edge micro-F1",
    "mean_wall_time_s": "Mean latency (s / frame)",
    "median_wall_time_s": "Median latency (s / frame)",
}


def label(col: str) -> str:
    return METRIC_LABELS.get(col, col)


# --------------------------------------------------------------------------- registry
# Per-model size label keyed by the raw `model` string. Explicit (not regex) because the
# raw names are inconsistent: smolvlm2-2-2b == 2.2B, lfm2-1-6b == 1.6B, etc. Family and
# variant are derived programmatically below. To add a model: add one line here.
SIZE_LABEL = {
    "Qwen-3.5_27b": "27B",
    "Qwen-3.5_9b": "9B",
    "Qwen-3.5_4B": "4B",
    "Qwen-3.5_2B": "2B",
    "Qwen-3.5_0.8B": "0.8B",
    "Qwen-3.5_CompressedTokens_4b": "4B",
    "Qwen-3.5_CompressedTokens_2b": "2B",
    "Qwen-3.5_CompressedTokens_0.8b": "0.8B",
    "Qwen-2.5_7B": "7B",
    "Qwen-2.5_3B": "3B",
    "gemma4-e4b": "E4B",
    "gemma4-e2b": "E2B",
    "Gemma4_CompressedTokens_e4b": "E4B",
    "Gemma4_CompressedTokens_e2b": "E2B",
    "lfm2-1-6b": "1.6B",
    "lfm2-450m": "450M",
    "LFM2.5-VL_CompressedTokens_1.6b": "1.6B",
    "LFM2.5-VL_CompressedTokens_450m": "450M",
    "smolvlm2-2-2b": "2.2B",
    "smolvlm2-500m": "500M",
    "smolvlm2-256m": "256M",
    "SmolVLM2_CompressedTokens_2.2b": "2.2B",
    "SmolVLM2_CompressedTokens_500m": "500M",
    "SmolVLM2_CompressedTokens_256m": "256M",
    "internvl-4b": "4B",
    "internvl-2b": "2B",
    "internvl-1b": "1B",
    "FastVLM_7b": "7B",
    "FastVLM_1.5b": "1.5B",
    "FastVLM_0.5b": "0.5B",
    "llama32-vision": "11B",
}

# Family display name + colour. Order here = canonical legend / grouping order.
FAMILY_COLORS = {
    "Qwen3.5": "#1f77b4",       # blue
    "Qwen2.5-VL": "#6baed6",    # light blue
    "InternVL3.5": "#e377c2",   # pink
    "SmolVLM2": "#e8a33d",      # gold
    "Gemma4": "#1b9e77",        # teal-green
    "LFM2.5-VL": "#d2622a",     # rust
    "FastVLM": "#e3c800",       # yellow
    "Llama-3.2-V": "#000000",   # black
}

# Marker shape per variant (fill is decided per-figure: dumbbell uses hollow JSON,
# the scatter uses filled JSON).
VARIANT_MARKER = {"JSON": "o", "CT": "^"}

# Legend wording for the two decoding variants (one place to rename).
JSON_LABEL = "JSON (standard)"
CT_LABEL = "Compressed Tokens"


def family_of(model: str) -> str:
    s = model.lower()
    if "qwen-3.5" in s:
        return "Qwen3.5"
    if "qwen-2.5" in s:
        return "Qwen2.5-VL"
    if "gemma4" in s:
        return "Gemma4"
    if "lfm2.5" in s or "lfm2-" in s:
        return "LFM2.5-VL"
    if "smolvlm2" in s:
        return "SmolVLM2"
    if "internvl" in s:
        return "InternVL3.5"
    if "fastvlm" in s:
        return "FastVLM"
    if "llama32" in s:
        return "Llama-3.2-V"
    raise KeyError(f"Unknown family for model {model!r} -- add it to family_of()")


def variant_of(model: str) -> str:
    return "CT" if "compressedtokens" in model.lower() else "JSON"


# --------------------------------------------------------------------------- load
def load_summary(csv_path: str = DEFAULT_CSV) -> pd.DataFrame:
    """Read the summary CSV (read-only) and attach family / variant / size / display."""
    df = pd.read_csv(csv_path)
    missing = sorted(set(df["model"]) - set(SIZE_LABEL))
    if missing:
        raise KeyError(
            f"{len(missing)} model(s) not in SIZE_LABEL registry: {missing}. "
            "Add them to viz_common.SIZE_LABEL."
        )
    df["family"] = df["model"].map(family_of)
    df["variant"] = df["model"].map(variant_of)
    df["size_label"] = df["model"].map(SIZE_LABEL)
    df["display_name"] = df["family"] + " " + df["size_label"]
    df["color"] = df["family"].map(FAMILY_COLORS)
    return df


# --------------------------------------------------------------------------- style/save
def apply_paper_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 13,
        "axes.titlesize": 16,
        "axes.labelsize": 15,
        "legend.fontsize": 13,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "axes.axisbelow": True,
    })


def save_fig(fig, stem: str, outdir: str = DEFAULT_OUTDIR) -> list[str]:
    """Write <stem>.pdf and <stem>.png into outdir. Returns the paths written."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, f"{stem}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        paths.append(p)
    return paths
