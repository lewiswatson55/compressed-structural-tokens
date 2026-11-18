"""Regenerate the serialisation-ablation table (tab:ct_format_ablation) from raw data.

This is the reproducible source for the four ablation rows reported in the paper. For each
CT layout variant it counts the converted CT tokens under the cl100k reference tokeniser
(the 16 structural markers hard-counted as 1, identical to count_graph_tokens.py) directly
from the converted parquet directories, then expresses the saving against three JSON
baselines:

  * pretty   -- reference JSON with sorted keys and two-space indentation.
  * minified -- compact JSON training target.
  * rawdict  -- str(graph), the unmodified Frame2KG graph dump (kept for provenance only;
                this was an earlier, misleading baseline and is NOT reported).

All variants are evaluated on the same strict-filtered 18,773-graph set. Three of the four
rows are counted directly from their strict parquet dirs; the text-ID + end-marker baseline
was only materialised under the loose filter, so its strict count is derived by removing the
10 strict-only drops (the same derivation as strict_baseline_variant.py).

The cl100k JSON baseline token counts (pretty / minified) are read from
tokenizer_reduction.csv, which token_reduction.py produces from the source dataset.

Run:  python ablation_savings.py
Writes ablation_savings.csv and prints paste-ready LaTeX rows. No network required.
"""

import csv
import glob
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import tiktoken

HERE = Path(__file__).resolve().parent
CONV = HERE.parent / "frame2kg_yc2-ct_dataset_conversion"
TOKENIZER_CSV = HERE / "tokenizer_reduction.csv"
OUT_CSV = HERE / "ablation_savings.csv"

TOKENS = [
    "<|graph|>", "<|nodes|>", "<|node|>", "<|id|>", "<|label|>", "<|bbox|>",
    "<|conf|>", "<|attrs|>", "<|end_node|>", "<|edges|>", "<|edge|>", "<|src|>",
    "<|pred|>", "<|tgt|>", "<|end_edge|>", "<|end_graph|>",
]
SPLIT_RE = re.compile("(" + "|".join(re.escape(t) for t in TOKENS) + ")")
_ENC = tiktoken.get_encoding("cl100k_base")

# Variant parquet directories (relative to the conversion project).
BASELINE_LOOSE = "converted_frame2kg_yc2_graph_tokens"                          # text IDs + end markers, loose
LOOSE_NOEND    = "end_token_test/converted_frame2kg_yc2_no_end_tokens"           # no end markers, loose
NUMERIC_STRICT = "id_test/converted_frame2kg_yc2_numeric_ids"                    # numeric IDs, strict
STRICT_NOEND   = "release_no_end_tokens/converted_frame2kg_yc2_no_end_tokens"    # no end markers, strict
COMPACT_STRICT = "release_compact_tokens/Frame2KG-YC2-special-tokens"            # canonical, strict

# Published converted-token totals, used as a self-check before trusting any output.
KNOWN_CONVERTED = {
    BASELINE_LOOSE: 8526509,
    LOOSE_NOEND:    8015481,
    NUMERIC_STRICT: 8434095,
    STRICT_NOEND:   8009220,
    COMPACT_STRICT: 6506910,
}

# The four paper rows, in order: (label, status, how-to-count).
PAPER_ROWS = [
    ("Text IDs + item end markers",      "Baseline",     "strict_baseline_derived"),
    ("Numeric node IDs",                 "Rejected",     NUMERIC_STRICT),
    ("Text IDs, no item end markers",    "Intermediate", STRICT_NOEND),
    ("Compact whitespace no-end-marker", "Canonical",    COMPACT_STRICT),
]
STRICT_GRAPHS = 18773


def count_tokens(text):
    total = 0
    for part in SPLIT_RE.split(text):
        if not part:
            continue
        total += 1 if part in TOKENS else len(_ENC.encode(part, disallowed_special=()))
    return total


def load_rows(rel_dir):
    rows = []
    for f in sorted(glob.glob(str(CONV / rel_dir / "data" / "*.parquet"))):
        for batch in pq.ParquetFile(f).iter_batches(
            columns=["video_id", "frame_number", "graph_sentence", "graph"]
        ):
            for r in batch.to_pylist():
                key = (r["video_id"], r["frame_number"], r["graph_sentence"])
                rows.append((key, r["graph"]))
    return rows


def converted_total(rows):
    return sum(count_tokens(g) for _, g in rows)


def read_cl100k_baselines():
    with open(TOKENIZER_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["tokenizer"].startswith("cl100k"):
                return int(r["json_pretty_tokens"]), int(r["json_compact_tokens"])
    raise SystemExit("cl100k row not found in tokenizer_reduction.csv")


def main():
    print("Loading converted parquet directories...")
    cache = {d: load_rows(d) for d in
             (BASELINE_LOOSE, LOOSE_NOEND, NUMERIC_STRICT, STRICT_NOEND, COMPACT_STRICT)}

    # --- Self-check converted totals against published values. ---
    print("\nSelf-check converted-token totals:")
    counted = {d: converted_total(rows) for d, rows in cache.items()}
    ok = True
    for d, got in counted.items():
        exp = KNOWN_CONVERTED[d]
        ok &= got == exp
        print(f"  [{'PASS' if got == exp else 'FAIL'}] {d:55s} {got} (exp {exp})")
    if not ok:
        raise SystemExit("Self-check failed; aborting.")

    # --- Derive strict text-ID+end-marker baseline (loose total minus the 10 strict drops). ---
    dropped = Counter(k for k, _ in cache[LOOSE_NOEND]) - Counter(k for k, _ in cache[STRICT_NOEND])
    base_tok = {}
    for k, g in cache[BASELINE_LOOSE]:
        base_tok.setdefault(k, count_tokens(g))
    strict_baseline_ct = counted[BASELINE_LOOSE] - sum(base_tok[k] * n for k, n in dropped.items())
    print(f"\nStrict drops removed from loose baseline: {sum(dropped.values())} rows "
          f"-> strict baseline CT tokens = {strict_baseline_ct}")

    pretty, minified = read_cl100k_baselines()
    rawdict = 10344169  # strict-set str(graph) tokens; provenance only, not reported
    print(f"cl100k JSON baselines: pretty={pretty} minified={minified} rawdict={rawdict}")

    def pct(base, ct):
        return (base - ct) / base * 100

    rows_out = []
    for label, status, how in PAPER_ROWS:
        ct = strict_baseline_ct if how == "strict_baseline_derived" else counted[how]
        rows_out.append({
            "ct_variant": label,
            "status": status,
            "graphs": STRICT_GRAPHS,
            "ct_tokens_cl100k": ct,
            "json_pretty_tokens": pretty,
            "json_minified_tokens": minified,
            "rawdict_tokens": rawdict,
            "saving_vs_pretty_pct": round(pct(pretty, ct), 1),
            "saving_vs_minified_pct": round(pct(minified, ct), 1),
            "saving_vs_rawdict_pct": round(pct(rawdict, ct), 1),
        })

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nWrote {OUT_CSV}")

    # --- Paste-ready LaTeX rows for tab:ct_format_ablation (saving vs pretty JSON). ---
    print("\nLaTeX rows (Saving = reduction vs pretty JSON):")
    for r in rows_out:
        print(f"  {r['ct_variant']:33s} & {r['saving_vs_pretty_pct']:.1f}\\% & {r['status']} \\\\")
    print(f"\n  (canonical vs pretty = {rows_out[-1]['saving_vs_pretty_pct']}% "
          f"matches cl100k 50.3% in tab:ct_token_reduction)")


if __name__ == "__main__":
    main()
