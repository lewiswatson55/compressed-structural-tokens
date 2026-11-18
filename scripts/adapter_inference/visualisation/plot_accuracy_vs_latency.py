"""Figure 2 - Frame2KG accuracy vs latency (Pareto trade-off).

Scatter of GraphF1 (y) against mean latency (x, log, lower-is-better) for all models.
Colour = family, marker = variant (filled circle JSON, filled triangle CT). The
non-dominated (Pareto) set is joined by a dashed line and labelled.

Run:  python plot_accuracy_vs_latency.py [--csv PATH] [--outdir DIR]
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz_common as vc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter  # noqa: E402

X_COL = "median_wall_time_s"        # median (robust to looping/truncation outliers)
Y_COL = "graph_f1"                  # labelled "GraphF1" via viz_common.METRIC_LABELS
STEM = "fig_accuracy_vs_latency"
X_LOG = True                        # latency spans ~10x; log keeps the fast frontier readable
X_TICKS = [6, 10, 20, 40, 60]       # used when X_LOG (explicit ticks on the log axis)
EXTRA_LABELS = ["Qwen3.5 27B"]      # non-frontier points to also annotate (by display name)


def pareto_front(rows, xcol, ycol):
    """Non-dominated set for minimise-x, maximise-y. Returns rows sorted by x asc."""
    ordered = sorted(rows, key=lambda r: (r[xcol], -r[ycol]))
    front, best_y = [], float("-inf")
    for r in ordered:
        if r[ycol] > best_y:
            front.append(r)
            best_y = r[ycol]
    return front


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=vc.DEFAULT_CSV)
    ap.add_argument("--outdir", default=vc.DEFAULT_OUTDIR)
    args = ap.parse_args()

    vc.apply_paper_style()
    df = vc.load_summary(args.csv)
    rows = df.to_dict("records")

    fig, ax = plt.subplots(figsize=(11.5, 6))

    for r in rows:
        ax.scatter(r[X_COL], r[Y_COL], marker=vc.VARIANT_MARKER[r["variant"]],
                   facecolor=r["color"], edgecolor="black", linewidths=0.6,
                   s=115, zorder=3)

    # Pareto frontier
    front = pareto_front(rows, X_COL, Y_COL)
    ax.plot([r[X_COL] for r in front], [r[Y_COL] for r in front],
            ls="--", color="0.3", lw=1.6, zorder=2)

    # Annotate: the frontier, plus any EXTRA_LABELS (e.g. the 27B). White-backed text +
    # leader lines so labels stay legible over the dense central cluster.
    front_keys = {(r["display_name"], r["variant"]) for r in front}
    to_label = list(front)
    for r in rows:
        key = (r["display_name"], r["variant"])
        if r["display_name"] in EXTRA_LABELS and key not in front_keys:
            to_label.append(r)

    texts = []
    for r in to_label:
        lbl = r["display_name"] + ("+CT" if r["variant"] == "CT" else "")
        texts.append(ax.text(
            r[X_COL], r[Y_COL], lbl, fontsize=9, color="0.12", zorder=5,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.7", lw=0.5, alpha=0.88)))
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, expand=(1.25, 1.7),
                    arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))
    except Exception:
        for t in texts:
            t.set_va("bottom")

    if X_LOG:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([t for t in X_TICKS
                                                 if df[X_COL].min() * 0.9 <= t <= df[X_COL].max() * 1.1]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
    scale_note = "log scale" if X_LOG else "linear"
    ax.set_xlabel(f"{vc.label(X_COL)}  ({scale_note})  -- lower is better")
    ax.set_ylabel(vc.label(Y_COL))

    # Legend: family colours (top), a thin separator, then JSON / CT / Pareto line.
    present = [f for f in vc.FAMILY_COLORS if f in set(df["family"])]
    fam_handles = [Line2D([], [], marker="o", linestyle="none", markersize=9,
                          markerfacecolor=vc.FAMILY_COLORS[f], markeredgecolor="black",
                          label=f) for f in present]
    separator = Line2D([], [], linestyle="none", marker="", label="─" * 11)
    decode_handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=9,
               markerfacecolor="0.45", markeredgecolor="black", label=vc.JSON_LABEL),
        Line2D([], [], marker="^", linestyle="none", markersize=9,
               markerfacecolor="0.45", markeredgecolor="black", label=vc.CT_LABEL),
        Line2D([], [], ls="--", color="0.3", lw=1.6, label="Pareto frontier"),
    ]
    handles = fam_handles + [separator] + decode_handles
    leg = ax.legend(handles=handles, title="Model family", loc="center left",
                    bbox_to_anchor=(1.02, 0.5), frameon=True, borderaxespad=0.0,
                    handletextpad=0.6, labelspacing=0.5)
    leg.get_title().set_fontweight("bold")

    fig.tight_layout()
    paths = vc.save_fig(fig, STEM, args.outdir)
    print("Pareto frontier:",
          " -> ".join(f"{r['display_name']}{'+CT' if r['variant']=='CT' else ''}"
                      f"({r[X_COL]:.1f}s, {r[Y_COL]:.3f})" for r in front))
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
