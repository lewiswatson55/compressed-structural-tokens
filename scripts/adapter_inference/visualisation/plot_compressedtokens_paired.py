"""Figure 1 - CompressedTokens vs standard JSON decoding, paired by model.

Two panels (Node micro-F1, Edge micro-F1). Each model that exists in BOTH variants at the
same family+size is one row: an open circle (JSON) and a filled triangle (CT) joined by a
line, coloured by family.

Run:  python plot_compressedtokens_paired.py [--csv PATH] [--outdir DIR]
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz_common as vc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Family grouping order, top -> bottom, matching the reference figure.
FAMILY_ORDER = ["Qwen3.5", "SmolVLM2", "Gemma4", "LFM2.5-VL"]
PANELS = [("node_micro_f1", "(a) Node F1"), ("edge_micro_f1", "(b) Edge F1")]
SUPTITLE = "Compressed Tokens vs standard JSON decoding (paired by model)"
STEM = "fig_compressedtokens_paired"


def _size_billions(lbl: str) -> float:
    s = lbl.lstrip("E")
    if s.endswith("M"):
        return float(s[:-1]) / 1000
    if s.endswith("B"):
        return float(s[:-1])
    return float(s)


def build_pairs(df):
    """Return rows (family, size_label, display, json_row, ct_row) for models with both."""
    pairs = []
    for (family, size_label), g in df.groupby(["family", "size_label"]):
        variants = dict(zip(g["variant"], g.to_dict("records")))
        if "JSON" in variants and "CT" in variants:
            pairs.append({
                "family": family,
                "size_label": size_label,
                "display": variants["JSON"]["display_name"],
                "JSON": variants["JSON"],
                "CT": variants["CT"],
            })
    fam_rank = {f: i for i, f in enumerate(FAMILY_ORDER)}
    pairs.sort(key=lambda r: (fam_rank.get(r["family"], 99), _size_billions(r["size_label"])))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=vc.DEFAULT_CSV)
    ap.add_argument("--outdir", default=vc.DEFAULT_OUTDIR)
    args = ap.parse_args()

    vc.apply_paper_style()
    df = vc.load_summary(args.csv)
    pairs = build_pairs(df)
    n = len(pairs)
    ys = list(range(n))  # 0..n-1; invert axis so row 0 sits at the top

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 0.52 * n + 1.5))

    for ax, (metric, title) in zip(axes, PANELS):
        for y, row in zip(ys, pairs):
            color = vc.FAMILY_COLORS[row["family"]]
            xj = row["JSON"][metric]
            xc = row["CT"][metric]
            ax.plot([xj, xc], [y, y], color=color, lw=2, alpha=0.8, zorder=2)
            ax.scatter(xj, y, marker="o", facecolors="none", edgecolors=color,
                       s=95, linewidths=1.9, zorder=3)
            ax.scatter(xc, y, marker="^", color=color, edgecolors="black",
                       s=95, linewidths=0.5, zorder=3)
        ax.set_title(title)
        ax.set_xlabel(vc.label(metric))
        ax.margins(x=0.12)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r["display"] for r in pairs])
    axes[0].set_ylim(-0.6, n - 0.4)
    axes[0].invert_yaxis()

    legend_handles = [
        Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="0.3",
               markersize=10, linestyle="none", label=vc.JSON_LABEL),
        Line2D([], [], marker="^", markerfacecolor="0.3", markeredgecolor="black",
               markersize=10, linestyle="none", label=vc.CT_LABEL),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0), frameon=True)
    fig.suptitle(SUPTITLE, y=0.99, fontsize=17)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))

    paths = vc.save_fig(fig, STEM, args.outdir)
    print(f"{n} paired models plotted")
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
