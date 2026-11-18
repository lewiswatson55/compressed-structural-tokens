"""Bootstrap significance of NODE F1 and EDGE F1 (separately) on the FULL test set.

Companion to full_test_significance.py, which bootstraps the averaged GraphF1.
GraphF1 = (NodeF1 + EdgeF1)/2 can be *tied* between two models while the node and
edge components differ in opposite directions and cancel (this is exactly what
happens for 2B-CT vs 27B-JSON), so a GraphF1 CI cannot substantiate a per-component
claim. This script reports the node and edge components on their own.

Same protocol as full_test_significance.py:
  * reads only the per-frame eval CSVs in ../sweep_results
  * micro F1 (pool tp/fp/fn across the resampled frames), 95% bootstrap CI
  * SHARED resample indices (same frames for both models each rep) -> paired diff CI
  * fixed RNG seed -> reproducible

NOTE: deliberately stdlib-csv + numpy only (no pandas). The repo's Anaconda pandas
has a numpy ABI mismatch (`numpy.dtype size changed`); avoiding pandas keeps this
runnable. Frame ordering (video_id, frame_no) matches full_test_significance.py.

Outputs (into this folder):
  full_test_node_edge_f1_ci.csv          per-model node/edge F1 point + 95% CI
  full_test_node_edge_paired_vs_target.csv  target vs every other model, node & edge

Run:  python full_test_node_edge_significance.py
"""
from __future__ import annotations
import csv
import glob
import os
import numpy as np

SEED = 0
N_BOOT = 2000
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "sweep_results")
TARGET_STEM = "Qwen-3.5_2b-CT"          # the deployed model (compared against all others)
SUFFIX = "_adapter+base"                # this folder = non-quantised adapter+base eval

COLS = ["node_tp", "node_fp", "node_fn", "edge_tp", "edge_fp", "edge_fn"]
METRICS = {"node": ("node_tp", "node_fp", "node_fn"),
           "edge": ("edge_tp", "edge_fp", "edge_fn")}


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
    # the single blank row (no video_id/frame_no) sorts last.
    def key(r):
        blank = (r.get("video_id", "") == "" and fno(r) is None)
        return (1 if blank else 0, r.get("video_id", ""), fno(r) if fno(r) is not None else 0)
    rows.sort(key=key)

    def col(c):
        return np.array([float(r[c]) if r.get(c, "") not in ("", "nan", "NaN") else np.nan
                         for r in rows], dtype=float)
    return {c: col(c) for c in COLS}, len(rows)


def micro_f1(a, idx, tp, fp, fn):
    TP, FP, FN = np.nansum(a[tp][idx]), np.nansum(a[fp][idx]), np.nansum(a[fn][idx])
    p = TP / (TP + FP) if TP + FP > 0 else 0.0
    r = TP / (TP + FN) if TP + FN > 0 else 0.0
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def main():
    rng = np.random.default_rng(SEED)
    paths = sorted(glob.glob(os.path.join(DATA, "*-fulleval.csv")))
    models, N = {}, None
    for p in paths:
        stem, label, variant = parse_stem(p)
        a, n = load(p)
        N = n if N is None else N
        if n != N:
            print(f"  WARN {label}: {n} frames (expected {N}) — paired test assumes aligned frames")
        models[stem] = dict(label=label, variant=variant, family=family_of(stem), arr=a, n=n)
    print(f"loaded {len(models)} models, n={N} frames, {N_BOOT} bootstrap reps, seed={SEED}")

    # Shared resample indices: marginal CIs AND paired diffs from one set of frames.
    idx_mat = rng.integers(0, N, size=(N_BOOT, N))
    full = np.arange(N)
    for m in models.values():
        for name, (tp, fp, fn) in METRICS.items():
            m[f"{name}_point"] = micro_f1(m["arr"], full, tp, fp, fn)
            m[f"{name}_boot"] = np.array(
                [micro_f1(m["arr"], idx_mat[b], tp, fp, fn) for b in range(N_BOOT)])
            m[f"{name}_lo"], m[f"{name}_hi"] = np.percentile(m[f"{name}_boot"], [2.5, 97.5])

    rows = sorted(models.values(), key=lambda m: -(m["node_point"] + m["edge_point"]) / 2)

    # per-model CSV
    with open(os.path.join(HERE, f"full_test_node_edge_f1_ci{SUFFIX}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "variant", "family", "n",
                    "node_f1", "node_ci_lo", "node_ci_hi",
                    "edge_f1", "edge_ci_lo", "edge_ci_hi"])
        for m in rows:
            w.writerow([m["label"], m["variant"], m["family"], m["n"],
                        round(m["node_point"], 4), round(m["node_lo"], 4), round(m["node_hi"], 4),
                        round(m["edge_point"], 4), round(m["edge_lo"], 4), round(m["edge_hi"], 4)])

    # paired bootstrap: TARGET vs every other model, for node and edge
    tgt = models[TARGET_STEM]
    with open(os.path.join(HERE, f"full_test_node_edge_paired_vs_target{SUFFIX}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "vs_model", "target_f1", "other_f1", "mean_diff",
                    "diff_ci_lo", "diff_ci_hi", "p_target_better", "significant_0.05"])
        for metric in METRICS:
            for m in rows:
                if m["label"] == tgt["label"]:
                    continue
                diff = tgt[f"{metric}_boot"] - m[f"{metric}_boot"]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                w.writerow([metric, m["label"],
                            round(tgt[f"{metric}_point"], 4), round(m[f"{metric}_point"], 4),
                            round(tgt[f"{metric}_point"] - m[f"{metric}_point"], 4),
                            round(lo, 4), round(hi, 4),
                            round(float((diff > 0).mean()), 3),
                            bool(lo > 0 or hi < 0)])

    # console summary for the key rivals
    rivals = ["Qwen-3.5_27b JSON", "Qwen-3.5_9b JSON", "Qwen-3.5_4b CT",
              "Qwen-3.5_2B JSON", "Qwen-3.5_4B JSON"]
    by_label = {m["label"]: m for m in models.values()}
    for metric in METRICS:
        lo, hi = tgt[f"{metric}_lo"], tgt[f"{metric}_hi"]
        print(f"\nTARGET {metric.upper()} F1 = {tgt[f'{metric}_point']:.4f}  [{lo:.4f}, {hi:.4f}]")
        print(f"  paired vs:            diff       95% CI               P(t>o)  sig")
        for lab in rivals:
            m = by_label[lab]
            diff = tgt[f"{metric}_boot"] - m[f"{metric}_boot"]
            dlo, dhi = np.percentile(diff, [2.5, 97.5])
            sig = dlo > 0 or dhi < 0
            print(f"  {lab:20} {tgt[f'{metric}_point']-m[f'{metric}_point']:+.4f}  "
                  f"[{dlo:+.4f}, {dhi:+.4f}]  {(diff>0).mean():.3f}   {'YES' if sig else 'no'}")

    print(f"\nwrote full_test_node_edge_f1_ci{SUFFIX}.csv, "
          f"full_test_node_edge_paired_vs_target{SUFFIX}.csv")


if __name__ == "__main__":
    main()
