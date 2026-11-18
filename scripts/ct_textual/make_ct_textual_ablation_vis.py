"""Supplementary visualisation for the CT-Textual ablation (disentanglement).

Reads only the CSVs already produced in this folder:
  ct_textual_summary_with_runtime.csv  (quality + latency + tokens)
  ct_textual_f1_ci.csv                 (bootstrap 95% CIs)
  ct_textual_paired.csv                (paired bootstrap diffs)

Writes (into this folder):
  fig_ct_textual_ablation.png / .pdf   supplementary figure
  supp_ct_textual_ablation_table.tex   supplementary table (self-contained table env)

The point of the figure: disentangle the two ingredients of CT.
  * serialisation structure  (JSON -> CT-Textual): accuracy gain, no new tokens,
    but LONGER targets and slower decoding than JSON;
  * token atomicity          (CT-Textual -> CT):   large token/latency reduction,
    small additional Graph F1 gain.

Run:  python make_ct_textual_ablation_vis.py
"""
from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

SUMMARY_CSV = os.path.join(HERE, "ct_textual_summary_with_runtime.csv")
CI_CSV = os.path.join(HERE, "ct_textual_f1_ci.csv")
PAIRED_CSV = os.path.join(HERE, "ct_textual_paired.csv")

# summary-CSV model name -> (display label, significance-CSV label, colour, marker)
VARIANTS = {
    "Qwen-3.5_2B": ("JSON", "Qwen-3.5_2B JSON", "#7f7f7f", "o"),
    "Qwen3.5_CompressedTokens_TEXTUAL_2b": (
        "CT-Textual", "Qwen-3.5_2b CT-Textual", "#e8a33d", "^"),
    "Qwen-3.5_CompressedTokens_2b": ("CT", "Qwen-3.5_2b CT", "#1f77b4", "^"),
}
ORDER = ["JSON", "CT-Textual", "CT"]  # display order (rows / bars)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_data():
    data = {}  # display label -> dict of everything needed
    for row in read_rows(SUMMARY_CSV):
        if row["model"] not in VARIANTS:
            continue
        label, sig_label, colour, marker = VARIANTS[row["model"]]
        data[label] = {
            "sig_label": sig_label, "colour": colour, "marker": marker,
            "node": float(row["node_micro_f1"]),
            "edge": float(row["edge_micro_f1"]),
            "graph": float(row["graph_f1"]),
            "validity": float(row["validity_rate"]),
            "conformity": float(row["conformity_rate"]),
            "median_s": float(row["median_wall_time_s"]),
            "tokens": float(row["mean_output_tokens"]),
        }
    missing = [l for l in ORDER if l not in data]
    if missing:
        raise SystemExit(f"missing rows in {SUMMARY_CSV}: {missing}")

    for row in read_rows(CI_CSV):
        for d in data.values():
            if row["model"] == d["sig_label"]:
                d[f"{row['metric']}_ci"] = (float(row["ci_lo"]), float(row["ci_hi"]))

    paired = {}  # (label_a, label_b, metric) -> row
    sig_to_disp = {d["sig_label"]: l for l, d in data.items()}
    for row in read_rows(PAIRED_CSV):
        a = sig_to_disp.get(row["model_a"])
        b = sig_to_disp.get(row["model_b"])
        if a and b:
            paired[(a, b, row["metric"])] = {
                "diff": float(row["mean_diff"]),
                "lo": float(row["diff_ci_lo"]),
                "hi": float(row["diff_ci_hi"]),
                "sig": row["significant_0.05"] == "True",
            }
    return data, paired


def get_paired(paired, a, b, metric):
    """Paired diff a-b regardless of stored orientation."""
    if (a, b, metric) in paired:
        return paired[(a, b, metric)]
    r = paired[(b, a, metric)]
    return {"diff": -r["diff"], "lo": -r["hi"], "hi": -r["lo"], "sig": r["sig"]}


# ------------------------------------------------------------------ figure
def make_figure(data, paired):
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # --- Panel A: Graph F1 (95% CI) vs median latency, with effect arrows
    for label in ORDER:
        d = data[label]
        lo, hi = d["graph_ci"]
        ax1.errorbar(
            d["median_s"], d["graph"],
            yerr=[[d["graph"] - lo], [hi - d["graph"]]],
            fmt=d["marker"], color=d["colour"], ecolor=d["colour"],
            elinewidth=1.5, capsize=3.5, ms=9,
            markeredgecolor="black", markeredgewidth=0.6, zorder=5)
    # point labels
    offsets = {"JSON": (0, -18, "center"), "CT-Textual": (10, -14, "left"),
               "CT": (-11, -4, "right")}
    for label in ORDER:
        d = data[label]
        dx, dy, ha = offsets[label]
        ax1.annotate(label, (d["median_s"], d["graph"]),
                     textcoords="offset points", xytext=(dx, dy),
                     ha=ha, fontsize=10, fontweight="bold",
                     color=d["colour"])

    fmt_eff = get_paired(paired, "CT-Textual", "JSON", "graph")
    atom_eff = get_paired(paired, "CT", "CT-Textual", "graph")
    tok_red = 100 * (1 - data["CT"]["tokens"] / data["CT-Textual"]["tokens"])
    lat_red = 100 * (1 - data["CT"]["median_s"] / data["CT-Textual"]["median_s"])
    lo_all = min(d["graph_ci"][0] for d in data.values())
    hi_all = max(d["graph_ci"][1] for d in data.values())

    j, t, c = data["JSON"], data["CT-Textual"], data["CT"]
    # arrow 1: JSON -> CT-Textual (serialisation structure: accuracy, not length)
    # arcs BELOW the direct line so it cannot cross the atomicity arrow above
    ax1.annotate(
        "", xy=(t["median_s"] - 0.55, t["graph"] - 0.0012),
        xytext=(j["median_s"] + 0.45, j["graph"] + 0.0005),
        arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.6,
                        shrinkA=6, shrinkB=6,
                        connectionstyle="arc3,rad=0.18"))
    ax1.text((j["median_s"] + t["median_s"]) / 2 + 1.6,
             (j["graph"] + t["graph"]) / 2 - 0.0095,
             "serialisation structure\n"
             f"$\\Delta$Graph F1 ${fmt_eff['diff']:+.3f}$\n"
             f"$[{fmt_eff['lo']:+.3f}, {fmt_eff['hi']:+.3f}]$",
             fontsize=8.5, color="0.25", ha="left", va="top")
    # arrow 2: CT-Textual -> CT (token atomicity: latency, small accuracy),
    # arcing gently above the two points
    ax1.annotate(
        "", xy=(c["median_s"] + 0.6, c["graph"] + 0.001),
        xytext=(t["median_s"] - 0.5, t["graph"] + 0.001),
        arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.6,
                        shrinkA=6, shrinkB=6,
                        connectionstyle="arc3,rad=0.2"))
    ax1.text((t["median_s"] + c["median_s"]) / 2 + 0.6,
             hi_all + 0.0045,
             "token atomicity\n"
             f"$-${lat_red:.0f}% latency,  "
             f"$\\Delta$Graph F1 ${atom_eff['diff']:+.3f}$",
             fontsize=8.5, color="0.25", ha="center", va="bottom")

    ax1.set_xlabel("Median latency (s / frame)")
    ax1.set_ylabel("Graph F1 (95% bootstrap CI)")
    ax1.set_title("(a) Two separable effects", fontsize=10.5)
    ax1.grid(alpha=0.3)
    ax1.set_xlim(12.5, 32.8)
    ax1.set_ylim(lo_all - 0.009, hi_all + 0.015)

    # --- Panel B: decoding-target length (mean output tokens)
    xs = range(len(ORDER))
    bars = ax2.bar(
        xs, [data[l]["tokens"] for l in ORDER],
        color=[data[l]["colour"] for l in ORDER],
        edgecolor="black", linewidth=0.6, width=0.62)
    for x, label in zip(xs, ORDER):
        ax2.text(x, data[label]["tokens"] + 12, f"{data[label]['tokens']:.0f}",
                 ha="center", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(list(xs))
    ax2.set_xticklabels(ORDER)
    ax2.set_ylabel("Mean output tokens / frame")
    ax2.set_title("(b) CT-Textual is the longest target", fontsize=10.5)
    ax2.set_ylim(0, max(d["tokens"] for d in data.values()) * 1.14)
    ax2.grid(axis="y", alpha=0.3)
    # atomicity bracket on the token panel: arrow lands on the CT bar itself,
    # clear of its value label
    ax2.annotate(
        f"$-${tok_red:.0f}%",
        xy=(1.76, data["CT"]["tokens"] * 0.82),
        xytext=(1.44, data["CT-Textual"]["tokens"] * 0.80),
        fontsize=9.5, color="0.25", ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.3,
                        shrinkA=14, shrinkB=2))

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"fig_ct_textual_ablation.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ table
def fmt_ci(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def make_table(data, paired):
    j, t, c = data["JSON"], data["CT-Textual"], data["CT"]
    fmt_eff = get_paired(paired, "CT-Textual", "JSON", "graph")
    atom_eff = get_paired(paired, "CT", "CT-Textual", "graph")
    d_tok_fmt = t["tokens"] - j["tokens"]
    d_lat_fmt = t["median_s"] - j["median_s"]
    d_tok_atom = c["tokens"] - t["tokens"]
    d_lat_atom = c["median_s"] - t["median_s"]
    tok_red = 100 * (1 - c["tokens"] / t["tokens"])
    lat_red = 100 * (1 - c["median_s"] / t["median_s"])

    def variant_row(name, markers, added, d):
        return (f"{name} & {markers} & {added} & "
                f"{d['node']:.3f} & {d['edge']:.3f} & "
                f"{d['graph']:.3f} {fmt_ci(d['graph_ci'])} & "
                f"{d['validity']:.1f}/{d['conformity']:.1f} & "
                f"{d['tokens']:.0f} & {d['median_s']:.1f} \\\\")

    lines = [
        "% Auto-generated by make_ct_textual_ablation_vis.py -- do not edit by hand.",
        "% Values sourced from ct_textual_summary_with_runtime.csv,",
        "% ct_textual_f1_ci.csv and ct_textual_paired.csv (seed 0, 2000 paired",
        "% bootstrap resamples over the n=2,849-frame held-out test set).",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Textual-marker ablation for Qwen3.5-2B on the held-out test",
        "set ($n=2{,}849$ frames). CT-Textual uses the identical CT serialisation",
        "but emits the structural markers as plain text through the unmodified",
        "tokeniser, adding no new parameters. Graph F1 CIs are 95\\% bootstrap",
        "intervals (2{,}000 frame resamples); the effect rows are paired",
        "bootstrap differences on shared resamples. Latency is median",
        "seconds/frame on the same A6000 adapter+base runtime as the main",
        "benchmark.}",
        "\\label{tab:ct_textual_ablation}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lllcccccc@{}}",
        "\\toprule",
        "\\textbf{Variant} & \\textbf{Structural markers} & \\textbf{Added tok.} &",
        "\\textbf{Node F1} & \\textbf{Edge F1} & \\textbf{Graph F1 (95\\% CI)} &",
        "\\textbf{Val./Conf.} & \\textbf{Mean tok.} & \\textbf{Med. s/f} \\\\",
        "\\midrule",
        variant_row("JSON", "punctuation + repeated keys", "0", j),
        variant_row("CT-Textual", "marker strings as plain text", "0", t),
        variant_row("CT", "learned atomic tokens", "14", c),
        "\\midrule",
        "\\multicolumn{9}{@{}l}{\\textbf{Paired effects} (paired bootstrap,"
        " $\\Delta$Graph F1 with 95\\% CI)} \\\\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{Serialisation structure"
        f" (CT-Textual $-$ JSON)}} & \\multicolumn{{3}}{{l}}{{"
        f"${fmt_eff['diff']:+.4f}$ $[{fmt_eff['lo']:+.4f}, {fmt_eff['hi']:+.4f}]$}}"
        f" & & ${d_tok_fmt:+.0f}$ & ${d_lat_fmt:+.1f}$ \\\\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{Token atomicity"
        f" (CT $-$ CT-Textual)}} & \\multicolumn{{3}}{{l}}{{"
        f"${atom_eff['diff']:+.4f}$ $[{atom_eff['lo']:+.4f}, {atom_eff['hi']:+.4f}]$}}"
        f" & & ${d_tok_atom:+.0f}$ ($-${tok_red:.0f}\\%)"
        f" & ${d_lat_atom:+.1f}$ ($-${lat_red:.0f}\\%) \\\\",
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    out = os.path.join(HERE, "supp_ct_textual_ablation_table.tex")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    data, paired = load_data()
    make_figure(data, paired)
    make_table(data, paired)
    print("wrote fig_ct_textual_ablation.png/.pdf and "
          "supp_ct_textual_ablation_table.tex")
    for label in ORDER:
        d = data[label]
        print(f"  {label:11s} graph={d['graph']:.3f} {fmt_ci(d['graph_ci'])} "
              f"tok={d['tokens']:.0f} med_s={d['median_s']:.1f}")


if __name__ == "__main__":
    main()
