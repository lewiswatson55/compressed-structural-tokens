"""Bootstrap significance of GraphF1 on the FULL test set (n=2852).

Self-contained + reproducible: reads only the per-frame eval CSVs in ../sweep_results,
fixed RNG seed. Computes, for every model:
  * point GraphF1 (micro) and a 95% bootstrap CI (resample frames -> re-pool tp/fp/fn)
  * a PAIRED bootstrap vs a target model (default Qwen-3.5_2b CT) using shared resample
    indices (same frames for both) -> CI of the difference + P(target > other)

Outputs (into this folder):
  full_test_graphf1_ci.csv        per-model point + 95% CI
  full_test_paired_vs_target.csv  target vs every other model (diff CI, p-value)
  full_test_ci_forest.png/.pdf    forest plot

Run:  python full_test_significance.py
"""
from __future__ import annotations
import csv
import glob
import os
import numpy as np
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    HAVE_MPL = True
except Exception as e:          # Anaconda matplotlib has the same numpy-ABI break as pandas
    HAVE_MPL = False
    _MPL_ERR = e

SEED = 0
N_BOOT = 2000
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "sweep_results")
TARGET_STEM = "Qwen-3.5_2b-CT"          # the deployed model (compared against all others)
SUFFIX = "_adapter+base"                # this folder = non-quantised adapter+base eval

# stdlib-csv (not pandas): the repo's Anaconda pandas has a numpy ABI mismatch
# (`numpy.dtype size changed`). numpy-only keeps this runnable + reproducible.

FAMILY_COLORS = {
    "Qwen3.5": "#1f77b4", "Qwen2.5-VL": "#6baed6", "InternVL3.5": "#e377c2",
    "SmolVLM2": "#e8a33d", "Gemma4": "#1b9e77", "LFM2.5-VL": "#d2622a",
    "FastVLM": "#e3c800", "Llama-3.2-V": "#000000",
}


def family_of(name: str) -> str:
    s = name.lower()
    for key, fam in [("qwen-3.5", "Qwen3.5"), ("qwen-2.5", "Qwen2.5-VL"),
                     ("internvl", "InternVL3.5"), ("smolvlm", "SmolVLM2"),
                     ("gemma4", "Gemma4"), ("lfm", "LFM2.5-VL"),
                     ("fastvlm", "FastVLM"), ("llama32", "Llama-3.2-V")]:
        if key in s:
            return fam
    return "Qwen3.5"


def parse_stem(path):
    stem = os.path.basename(path).replace("-fulleval.csv", "")
    model, variant = stem.rsplit("-", 1)        # variant is CT or JSON
    return stem, f"{model} {variant}", variant


COLS = ["node_tp", "node_fp", "node_fn", "edge_tp", "edge_fp", "edge_fn"]


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    def fno(r):
        try:
            return int(r["frame_no"])
        except (ValueError, TypeError, KeyError):
            return None
    # match pandas sort_values(["video_id","frame_no"]) with na_position="last":
    # the single blank row (no video_id/frame_no) sorts last, exactly as before.
    def key(r):
        blank = (r.get("video_id", "") == "" and fno(r) is None)
        return (1 if blank else 0, r.get("video_id", ""), fno(r) if fno(r) is not None else 0)
    rows.sort(key=key)

    def col(c):
        return np.array([float(r[c]) if r.get(c, "") not in ("", "nan", "NaN") else np.nan
                         for r in rows], dtype=float)
    return {c: col(c) for c in COLS}, len(rows)


def graph_f1(a, idx):
    def f1(tp, fp, fn):
        TP, FP, FN = np.nansum(a[tp][idx]), np.nansum(a[fp][idx]), np.nansum(a[fn][idx])
        p = TP / (TP + FP) if TP + FP > 0 else 0.0
        r = TP / (TP + FN) if TP + FN > 0 else 0.0
        return 2 * p * r / (p + r) if p + r > 0 else 0.0
    return (f1("node_tp", "node_fp", "node_fn") + f1("edge_tp", "edge_fp", "edge_fn")) / 2


def main():
    rng = np.random.default_rng(SEED)
    paths = sorted(glob.glob(os.path.join(DATA, "*-fulleval.csv")))
    models = {}   # stem -> dict(label, variant, family, arrays)
    N = None
    for p in paths:
        stem, label, variant = parse_stem(p)
        a, n = load(p)
        N = n if N is None else N
        if n != N:
            print(f"  WARN {label}: {n} frames (expected {N}) — paired test assumes aligned frames")
        models[stem] = dict(label=label, variant=variant, family=family_of(stem), arr=a, n=n)
    print(f"loaded {len(models)} models, n={N} frames, {N_BOOT} bootstrap reps, seed={SEED}")

    # Shared resample indices -> both marginal CIs AND paired diffs come from one set.
    idx_mat = rng.integers(0, N, size=(N_BOOT, N))
    full = np.arange(N)
    for m in models.values():
        m["point"] = graph_f1(m["arr"], full)
        m["boot"] = np.array([graph_f1(m["arr"], idx_mat[b]) for b in range(N_BOOT)])
        m["lo"], m["hi"] = np.percentile(m["boot"], [2.5, 97.5])

    # per-model CSV
    rows = sorted(models.values(), key=lambda m: -m["point"])
    with open(os.path.join(HERE, f"full_test_graphf1_ci{SUFFIX}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "variant", "family", "n", "graph_f1", "ci_lo", "ci_hi"])
        for m in rows:
            w.writerow([m["label"], m["variant"], m["family"], m["n"],
                        round(m["point"], 4), round(m["lo"], 4), round(m["hi"], 4)])

    # paired bootstrap: TARGET vs every other model (same frames each rep)
    tgt = models[TARGET_STEM]
    paired = []
    for m in rows:
        if m["label"] == tgt["label"]:
            continue
        diff = tgt["boot"] - m["boot"]
        paired.append({"vs_model": m["label"],
                       "target_f1": round(tgt["point"], 4), "other_f1": round(m["point"], 4),
                       "mean_diff": round(tgt["point"] - m["point"], 4),
                       "diff_ci_lo": round(np.percentile(diff, 2.5), 4),
                       "diff_ci_hi": round(np.percentile(diff, 97.5), 4),
                       "p_target_better": round(float((diff > 0).mean()), 3),
                       "significant_0.05": bool(np.percentile(diff, 2.5) > 0
                                                or np.percentile(diff, 97.5) < 0)})
    with open(os.path.join(HERE, f"full_test_paired_vs_target{SUFFIX}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["vs_model", "target_f1", "other_f1", "mean_diff",
                                          "diff_ci_lo", "diff_ci_hi", "p_target_better",
                                          "significant_0.05"])
        w.writeheader()
        w.writerows(paired)

    # console summary
    print(f"\nTop 8 by GraphF1 (point [95% CI]):")
    for m in rows[:8]:
        print(f"  {m['label']:28} {m['point']:.3f}  [{m['lo']:.3f}, {m['hi']:.3f}]")
    print(f"\nPaired vs {tgt['label']} (target_f1={tgt['point']:.3f}) — closest rivals:")
    for r in sorted(paired, key=lambda r: -r["other_f1"])[:6]:
        verdict = ("TIE" if not r["significant_0.05"]
                   else ("target better" if r["mean_diff"] > 0 else "target WORSE"))
        print(f"  vs {r['vs_model']:26} diff={r['mean_diff']:+.3f} "
              f"[{r['diff_ci_lo']:+.3f},{r['diff_ci_hi']:+.3f}] "
              f"P(better)={r['p_target_better']:.2f}  -> {verdict}")

    # forest plot (optional: needs a working matplotlib)
    if not HAVE_MPL:
        print(f"\n[skipped forest plot] matplotlib unavailable in this env ({_MPL_ERR}). "
              f"CSVs written. Re-run on an env with working matplotlib to emit "
              f"full_test_ci_forest{SUFFIX}.{{png,pdf}}.")
        return
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 11})
    fig, ax = plt.subplots(figsize=(9, 10))
    order = rows[::-1]    # best at top
    ax.axvspan(tgt["lo"], tgt["hi"], color="0.88", zorder=0,
               label=f"{tgt['label']} 95% CI")
    for y, m in enumerate(order):
        hl = m["label"] == tgt["label"]
        ax.errorbar(m["point"], y, xerr=[[m["point"] - m["lo"]], [m["hi"] - m["point"]]],
                    fmt=("^" if m["variant"] == "CT" else "o"),
                    color=FAMILY_COLORS[m["family"]], ecolor=FAMILY_COLORS[m["family"]],
                    elinewidth=1.5, capsize=3, ms=11 if hl else 6.5,
                    markeredgecolor="black", markeredgewidth=1.4 if hl else 0.4,
                    zorder=6 if hl else 3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([m["label"] for m in order], fontsize=8)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel(f"GraphF1  (point + 95% bootstrap CI, full test n={N})")
    ax.set_title("Full test set — GraphF1 with 95% bootstrap CIs")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color="0.4", label="JSON", ms=8),
                       Line2D([], [], marker="^", ls="none", color="0.4",
                              label="Compressed Tokens", ms=8)],
              loc="lower right", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"full_test_ci_forest{SUFFIX}.{ext}"), bbox_inches="tight")
    print(f"\nwrote full_test_graphf1_ci{SUFFIX}.csv, full_test_paired_vs_target{SUFFIX}.csv, "
          f"full_test_ci_forest{SUFFIX}.{{png,pdf}}")


if __name__ == "__main__":
    main()
