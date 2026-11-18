"""Bootstrap significance for the CT-Textual ablation on the FULL test set.

Same protocol as ../1 vlm_backend_training_and_evals/significance/
full_test_significance.py and full_test_node_edge_significance.py (fixed seed,
2000 reps, SHARED resample indices, micro F1 re-pooled from tp/fp/fn), but
scoped to the three matched Qwen3.5-2B variants:

  * CT-Textual (this folder's eval_results, the ablation: CT layout, no learned vocab)
  * CT atomic  (read-only from folder-1 sweep_results)
  * JSON       (read-only from folder-1 sweep_results)

Reports GraphF1, NodeF1, and EdgeF1 so the two ablation questions separate:
  (a) format alone vs JSON      -> CT-Textual vs JSON
  (b) learned vocab vs format   -> CT atomic vs CT-Textual

Outputs (into this folder):
  ct_textual_f1_ci.csv      per model x metric: point + 95% CI
  ct_textual_paired.csv     every model pair x metric: diff CI + p-value

Run:  python ct_textual_significance.py
"""
from __future__ import annotations

import csv
import itertools
import os

import numpy as np

SEED = 0
N_BOOT = 2000
HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER1 = os.path.join(os.path.dirname(HERE), "1 vlm_backend_training_and_evals")

MODELS = {
    # label -> per-frame eval CSV (folder-1 files are read, never written)
    "Qwen-3.5_2b CT-Textual": os.path.join(
        HERE, "preds_testing", "2b", "4", "eval_results",
        "Qwen3.5_CompressedTokens_TEXTUAL_2b-fulleval.csv"),
    "Qwen-3.5_2b CT": os.path.join(
        FOLDER1, "sweep_results", "Qwen-3.5_2b-CT-fulleval.csv"),
    "Qwen-3.5_2B JSON": os.path.join(
        FOLDER1, "sweep_results", "Qwen-3.5_2B-JSON-fulleval.csv"),
}
TARGET = "Qwen-3.5_2b CT-Textual"

COLS = ["node_tp", "node_fp", "node_fn", "edge_tp", "edge_fp", "edge_fn"]
METRICS = {"node": ("node_tp", "node_fp", "node_fn"),
           "edge": ("edge_tp", "edge_fp", "edge_fn")}

# stdlib-csv + numpy only, matching the folder-1 scripts (the repo's Anaconda
# pandas has a numpy ABI mismatch: `numpy.dtype size changed`).


def load(path):
    """Load per-frame rows sorted by (video_id, frame_no), blanks last.

    Identical ordering to the folder-1 significance scripts so paired
    resample indices line up across files.
    """
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    def fno(r):
        try:
            return int(r["frame_no"])
        except (ValueError, TypeError, KeyError):
            return None

    def key(r):
        blank = (r.get("video_id", "") == "" and fno(r) is None)
        return (1 if blank else 0, r.get("video_id", ""),
                fno(r) if fno(r) is not None else 0)
    rows.sort(key=key)

    keys = [(r.get("video_id", ""), r.get("frame_no", "")) for r in rows]

    def col(c):
        return np.array([float(r[c]) if r.get(c, "") not in ("", "nan", "NaN")
                         else np.nan for r in rows], dtype=float)
    return {c: col(c) for c in COLS}, keys


def micro_f1(a, idx, tp, fp, fn):
    TP, FP, FN = np.nansum(a[tp][idx]), np.nansum(a[fp][idx]), np.nansum(a[fn][idx])
    p = TP / (TP + FP) if TP + FP > 0 else 0.0
    r = TP / (TP + FN) if TP + FN > 0 else 0.0
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def scores(a, idx):
    node = micro_f1(a, idx, *METRICS["node"])
    edge = micro_f1(a, idx, *METRICS["edge"])
    return {"graph": (node + edge) / 2, "node": node, "edge": edge}


def main():
    rng = np.random.default_rng(SEED)

    models = {}
    ref_keys = None
    for label, path in MODELS.items():
        a, keys = load(path)
        if ref_keys is None:
            ref_keys = keys
        elif keys != ref_keys:
            # stronger than the folder-1 row-count warning: exact frame identity,
            # since these files come from two different folders
            n_mismatch = sum(1 for x, y in zip(keys, ref_keys) if x != y)
            raise SystemExit(
                f"frame alignment FAILED for {label}: "
                f"{n_mismatch} mismatched keys, len {len(keys)} vs {len(ref_keys)} "
                f"— paired bootstrap would be invalid")
        models[label] = a
    N = len(ref_keys)
    print(f"loaded {len(models)} models, n={N} rows (frames + summary no-ops), "
          f"{N_BOOT} bootstrap reps, seed={SEED}, frames aligned")

    # Shared resample indices: marginal CIs and paired diffs from one index set.
    idx_mat = rng.integers(0, N, size=(N_BOOT, N))
    full = np.arange(N)

    boot = {}   # label -> metric -> np.array(N_BOOT)
    point = {}  # label -> metric -> float
    for label, a in models.items():
        point[label] = scores(a, full)
        per_metric = {m: np.empty(N_BOOT) for m in ("graph", "node", "edge")}
        for b in range(N_BOOT):
            s = scores(a, idx_mat[b])
            for m in per_metric:
                per_metric[m][b] = s[m]
        boot[label] = per_metric

    # per-model x metric CI CSV
    with open(os.path.join(HERE, "ct_textual_f1_ci.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "metric", "f1", "ci_lo", "ci_hi"])
        for label in MODELS:
            for m in ("graph", "node", "edge"):
                lo, hi = np.percentile(boot[label][m], [2.5, 97.5])
                w.writerow([label, m, round(point[label][m], 4),
                            round(lo, 4), round(hi, 4)])

    # paired bootstrap for every pair x metric (A - B on shared indices)
    paired = []
    for a_label, b_label in itertools.combinations(MODELS, 2):
        for m in ("graph", "node", "edge"):
            diff = boot[a_label][m] - boot[b_label][m]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            paired.append({
                "model_a": a_label, "model_b": b_label, "metric": m,
                "a_f1": round(point[a_label][m], 4),
                "b_f1": round(point[b_label][m], 4),
                "mean_diff": round(point[a_label][m] - point[b_label][m], 4),
                "diff_ci_lo": round(lo, 4), "diff_ci_hi": round(hi, 4),
                "p_a_better": round(float((diff > 0).mean()), 3),
                "significant_0.05": bool(lo > 0 or hi < 0),
            })
    with open(os.path.join(HERE, "ct_textual_paired.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model_a", "model_b", "metric",
                                          "a_f1", "b_f1", "mean_diff",
                                          "diff_ci_lo", "diff_ci_hi",
                                          "p_a_better", "significant_0.05"])
        w.writeheader()
        w.writerows(paired)

    # console summary
    print("\nPoint estimates [95% CI]:")
    for label in MODELS:
        parts = []
        for m in ("graph", "node", "edge"):
            lo, hi = np.percentile(boot[label][m], [2.5, 97.5])
            parts.append(f"{m}={point[label][m]:.3f} [{lo:.3f},{hi:.3f}]")
        print(f"  {label:24} " + "  ".join(parts))

    print(f"\nPaired diffs (A - B, shared resamples):")
    for r in paired:
        verdict = ("TIE" if not r["significant_0.05"]
                   else ("A better" if r["mean_diff"] > 0 else "B better"))
        print(f"  {r['model_a']:24} vs {r['model_b']:20} {r['metric']:5} "
              f"diff={r['mean_diff']:+.3f} [{r['diff_ci_lo']:+.3f},{r['diff_ci_hi']:+.3f}] "
              f"P(A>B)={r['p_a_better']:.3f}  -> {verdict}")

    print(f"\nwrote ct_textual_f1_ci.csv, ct_textual_paired.csv (target={TARGET})")


if __name__ == "__main__":
    main()
