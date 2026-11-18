"""Shared helpers for the valdev quantisation-sweep figures (Section 2).

Single source of truth for: loading/parsing the canonical summary CSV, family colours
(matched to Section 1 for a consistent paper look), CT/JSON line styles, metric display
labels, the highlight+faint line drawer, and figure saving.

Read-only w.r.t. the data: nothing here writes to the CSV or any run/model file.
"""
from __future__ import annotations
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

# --------------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(os.path.dirname(HERE), "valdev_quant_summary.csv")
DEFAULT_OUTDIR = HERE

# --------------------------------------------------------------------------- quants
# Ordered least -> most aggressive (matches quant_order 0..11). x-axis goes left->right.
QUANT_SEQUENCE = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M",
                  "Q4_K_S", "IQ4_XS", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K"]

# --------------------------------------------------------------------------- families
# Same hexes as Section 1 (cross-paper consistency). Only 6 families are in the sweep.
FAMILY_COLORS = {
    "Qwen3.5": "#1f77b4",
    "Qwen2.5-VL": "#6baed6",
    "InternVL3.5": "#e377c2",
    "SmolVLM2": "#e8a33d",
    "Gemma4": "#1b9e77",
    "LFM2.5-VL": "#d2622a",
}
FAMILY_ORDER = list(FAMILY_COLORS)

VARIANT_STYLE = {"CT": "-", "JSON": "--"}          # CT solid, JSON dashed
VARIANT_MARKER = {"CT": "o", "JSON": "s"}
JSON_LABEL = "JSON (standard)"
CT_LABEL = "Compressed Tokens"

HEADLINE_KEY = "qwen3.5-2b"                         # the model taken forward

METRIC_LABELS = {
    "graph_f1_micro": "GraphF1",
    "node_f1_micro": "Node F1",
    "edge_f1_micro": "Edge F1",
    "box_mean_iou_micro": "Box mean IoU",
    "validity": "Validity",
    "conformity": "Conformity",
    "coverage": "Coverage",
    "predicted_tokens_mean": "Mean output tokens",
    "latency_median_s": "Median latency (s / frame)",
}
PERCENT_METRICS = {"validity", "conformity", "coverage"}


def label(col: str) -> str:
    return METRIC_LABELS.get(col, col)


def family_of(model_family: str) -> str:
    s = model_family.lower()
    if s.startswith("qwen3.5"):
        return "Qwen3.5"
    if s.startswith("qwen2.5_vl"):
        return "Qwen2.5-VL"
    if s.startswith("internvl3.5"):
        return "InternVL3.5"
    if s.startswith("smolvlm"):
        return "SmolVLM2"
    if s.startswith("gemma4"):
        return "Gemma4"
    if s.startswith("lfm-2.5"):
        return "LFM2.5-VL"
    raise KeyError(f"Unknown family for {model_family!r} -- add it to family_of()")


def load_summary(csv_path: str = DEFAULT_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["broad_family"] = df["model_family"].map(family_of)
    df["variant"] = df["mode"].str.upper().map({"CT": "CT", "JSON": "JSON"})
    df["color"] = df["broad_family"].map(FAMILY_COLORS)
    df["is_headline"] = df["model_slug"].str.contains(HEADLINE_KEY)
    return df.sort_values(["broad_family", "model_slug", "quant_order"])


# --------------------------------------------------------------------------- drawing
def plot_metric_vs_quant(ax, df: pd.DataFrame, metric: str, as_percent: bool | None = None):
    """Highlight+faint line drawer: faint family lines for every model, the headline
    model (Qwen3.5 2B) bold. CT solid / JSON dashed. x = quant (F16->Q2_K)."""
    if as_percent is None:
        as_percent = metric in PERCENT_METRICS
    scale = 100.0 if as_percent else 1.0

    for slug, g in df.groupby("model_slug"):
        g = g.sort_values("quant_order")
        x = g["quant_order"].to_numpy()
        y = g[metric].to_numpy() * scale
        color = g["color"].iloc[0]
        ls = VARIANT_STYLE[g["variant"].iloc[0]]
        if bool(g["is_headline"].iloc[0]):
            ax.plot(x, y, ls=ls, color=color, lw=2.8, alpha=1.0, zorder=6,
                    marker=VARIANT_MARKER[g["variant"].iloc[0]], ms=5,
                    markeredgecolor="black", markeredgewidth=0.5)
        else:
            ax.plot(x, y, ls=ls, color=color, lw=1.2, alpha=0.28, zorder=2)

    ax.set_xticks(range(len(QUANT_SEQUENCE)))
    ax.set_xticklabels(QUANT_SEQUENCE, rotation=45, ha="right", fontsize=9)
    ax.set_title(label(metric) + (" (%)" if as_percent else ""))
    if as_percent:
        ax.set_ylim(-3, 103)
    ax.margins(x=0.02)


def legend_handles(families_present, include_headline=True):
    """Family colours + separator + CT/JSON styles (+ headline) for a separated legend."""
    fam = [Line2D([], [], color=FAMILY_COLORS[f], lw=2.5, label=f)
           for f in FAMILY_ORDER if f in families_present]
    sep = Line2D([], [], linestyle="none", marker="none", label="─" * 11)
    style = [
        Line2D([], [], color="0.35", lw=2.0, ls=VARIANT_STYLE["CT"], label=CT_LABEL),
        Line2D([], [], color="0.35", lw=2.0, ls=VARIANT_STYLE["JSON"], label=JSON_LABEL),
    ]
    head = ([Line2D([], [], color="0.15", lw=2.8, marker="o", ms=5,
                    markeredgecolor="black", label="Qwen3.5 2B (highlight)")]
            if include_headline else [])
    return fam + [sep] + style + head


# --------------------------------------------------------------------------- style/save
def apply_paper_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "font.size": 14,
        "axes.titlesize": 18, "axes.labelsize": 15, "legend.fontsize": 13,
        "xtick.labelsize": 13, "ytick.labelsize": 13,
        "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    })


def save_fig(fig, stem: str, outdir: str = DEFAULT_OUTDIR) -> list[str]:
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, f"{stem}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        paths.append(p)
    return paths


def headline_table(df: pd.DataFrame, metric: str) -> str:
    """Small text dump of the headline model's per-quant values, for sanity-checking."""
    h = df[df["is_headline"]].sort_values(["variant", "quant_order"])
    lines = [f"  headline {label(metric)} by quant:"]
    for variant, g in h.groupby("variant"):
        vals = ", ".join(f"{q}={v:.3f}" for q, v in zip(g["quant"], g[metric]))
        lines.append(f"    {variant}: {vals}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- heatmap / trend
VARIANT_RANK = {"CT": 0, "JSON": 1}

# (col, title, scale, show_as_percent) — the four metrics carrying the three stories.
TREND_METRICS = [
    ("graph_f1_micro", "GraphF1", 1, False),
    ("validity", "Validity (%)", 100, True),
    ("latency_median_s", "Median latency (s / frame)", 1, False),
    ("predicted_tokens_mean", "Mean output tokens", 1, False),
]
HEADLINE_MODELS = [("frame2kg-qwen3.5-2b-ct", "CT", "-"),
                   ("frame2kg-qwen3.5-2b-json", "JSON", "--")]


def size_b(model_family: str) -> float:
    tok = model_family.split("-")[-1].lower().lstrip("e")
    if tok.endswith("m"):
        return float(tok[:-1]) / 1000
    if tok.endswith("b"):
        return float(tok[:-1])
    try:
        return float(tok)
    except ValueError:
        return 0.0


def ordered_slugs(df):
    """Rows grouped by family, big->small, CT before JSON (for heatmap ordering)."""
    fr = {f: i for i, f in enumerate(FAMILY_ORDER)}
    info = df.drop_duplicates("model_slug")[
        ["model_slug", "broad_family", "variant", "model_family"]].copy()
    info["fr"] = info["broad_family"].map(fr)
    info["vr"] = info["variant"].map(VARIANT_RANK)
    info["sz"] = info["model_family"].map(size_b)
    info = info.sort_values(["fr", "sz", "vr"], ascending=[True, False, True])
    return info["model_slug"].tolist()


def heatmap_matrix(df, metric):
    """Return (values[m,q], row_labels, row_families) for a metric, ordered + F16->Q2_K."""
    slugs = ordered_slugs(df)
    piv = (df.pivot(index="model_slug", columns="quant", values=metric)
             .reindex(index=slugs, columns=QUANT_SEQUENCE))
    meta = df.drop_duplicates("model_slug").set_index("model_slug")
    labels = [f"{meta.loc[s, 'model_family']} {meta.loc[s, 'variant']}" for s in slugs]
    fams = [meta.loc[s, "broad_family"] for s in slugs]
    return piv.to_numpy(dtype=float), labels, fams
