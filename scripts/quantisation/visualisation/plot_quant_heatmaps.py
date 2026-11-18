"""PAPER FIGURE 1 (key) - quantisation heatmaps.

All 26 models x 12 quants in colour grids: GraphF1 (degradation), Validity (robustness),
Median latency (deployment). Rows = model+variant grouped by family (big->small, CT before
JSON); cols = F16 -> Q2_K. Reads only valdev_quant_summary.csv.

Run:  python plot_quant_heatmaps.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz_common as vc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SPECS = [  # metric, title, cmap (brighter = better), scale, vlim
    ("graph_f1_micro", "GraphF1", "viridis", 1, None),
    ("validity", "Validity (%)", "viridis", 100, (0, 100)),
    ("latency_median_s", "Median latency (s)\nbrighter = faster", "viridis_r", 1, None),
]
TITLE = "Quantisation sweep: per-model GraphF1, validity and latency (F16 → Q2_K)"
STEM = "fig_quant_heatmaps"


def main():
    vc.apply_paper_style()
    df = vc.load_summary()
    fig, axes = plt.subplots(1, 3, figsize=(16, 9))
    for k, (ax, (metric, title, cmap, scale, vlim)) in enumerate(zip(axes, SPECS)):
        M, labels, fams = vc.heatmap_matrix(df, metric)
        M = M * scale
        vmin, vmax = vlim if vlim else (np.nanmin(M), np.nanmax(M))
        im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.grid(False)
        nrows, ncols = M.shape
        ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.6)   # dividers on cell EDGES
        ax.tick_params(which="minor", length=0)
        ax.set_xticks(range(len(vc.QUANT_SEQUENCE)))
        ax.set_xticklabels(vc.QUANT_SEQUENCE, rotation=90, fontsize=13)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if k == 0 else [], fontsize=12)
        ax.set_title(title, fontsize=18)
        prev = None
        for i, f in enumerate(fams):           # thicker separators between families
            if prev is not None and f != prev:
                ax.axhline(i - 0.5, color="white", lw=3.0)
            prev = f
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(TITLE, y=1.0, fontsize=19)
    fig.tight_layout()
    for p in vc.save_fig(fig, STEM):
        print("wrote", p)


if __name__ == "__main__":
    main()
