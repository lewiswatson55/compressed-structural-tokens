"""PAPER FIGURE 2 - Compressed Tokens vs JSON across quantisation.

Median (IQR band) of each metric across all models, split CT vs JSON, with the deployed
Qwen3.5-2B (CT & JSON) overlaid in bold. 2x2: GraphF1, Validity, Latency, Output tokens.
Reads only valdev_quant_summary.csv.

Run:  python plot_quant_trends.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz_common as vc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

AGG = {"CT": ("#1b9e77", "-"), "JSON": ("#d95f02", "--")}   # colourblind-safe, distinct from family blue
TITLE = "Compressed Tokens vs JSON across quantisation\n(matched families; median, IQR; Qwen3.5-2B highlighted)"
STEM = "fig_quant_trends"


def main():
    vc.apply_paper_style()
    df = vc.load_summary()
    # Matched-only aggregation: keep just the model families that exist in BOTH CT and
    # JSON variants, so the CT-vs-JSON medians compare identical family sets.
    per_fam = df.drop_duplicates("model_slug").groupby("model_family")["variant"].apply(set)
    matched = set(per_fam[per_fam == {"CT", "JSON"}].index)
    mdf = df[df.model_family.isin(matched)]
    n_matched = len(matched)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (metric, title, scale, pct) in zip(axes.flat, vc.TREND_METRICS):
        for variant, (color, ls) in AGG.items():
            g = mdf[mdf.variant == variant].groupby("quant_order")[metric]
            med, q1, q3 = g.median() * scale, g.quantile(.25) * scale, g.quantile(.75) * scale
            ax.fill_between(med.index, q1, q3, color=color, alpha=0.15, zorder=1)
            ax.plot(med.index, med, ls=ls, color=color, lw=2.4, zorder=3,
                    label=f"{variant} median (matched, n={n_matched})")
        for slug, vlabel, ls in vc.HEADLINE_MODELS:
            g = df[df.model_slug == slug].sort_values("quant_order")
            ax.plot(g.quant_order, g[metric] * scale, ls=ls, color="black", lw=1.8,
                    marker="o", ms=3.5, zorder=5, label=f"Qwen3.5 2B {vlabel}")
        ax.set_xticks(range(len(vc.QUANT_SEQUENCE)))
        ax.set_xticklabels(vc.QUANT_SEQUENCE, rotation=45, ha="right", fontsize=13)
        ax.set_title(title)
    axes[0, 0].legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    for p in vc.save_fig(fig, STEM):
        print("wrote", p)


if __name__ == "__main__":
    main()
