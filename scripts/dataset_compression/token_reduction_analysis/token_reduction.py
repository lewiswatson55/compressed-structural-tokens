"""Measure JSON and CT target lengths under the model tokenizers.

For every kept graph in Frame2KG-YC2 (strict drops applied), serialize it to the
canonical CT string and to both JSON baselines, then count tokens under:
  - each trained CT model tokenizer (Qwen3.5, Gemma4, SmolVLM, LFM2.5) -- the
    14 graph markers each occupy one token;
  - a fixed reference tokenizer (tiktoken cl100k_base), specials hard-counted as 1.

Writes one row per tokenizer to tokenizer_reduction.csv.
"""

import argparse
import csv
import json
from pathlib import Path

from datasets import Image, load_dataset
from tqdm.auto import tqdm

from serialize import (
    DATASET_NAME, SPLITS, SPECIAL_TOKENS, SPECIAL_TOKEN_RE,
    graph_to_token_string, json_pretty, json_compact, invalid_graph_issues,
)

# Supply one trained tokenizer.json per family in the directories below.
BUNDLE = Path(__file__).resolve().parent
CT_TOKENIZERS = {
    "Qwen3.5": BUNDLE / "tokenizers" / "Qwen3.5",
    "Gemma4":  BUNDLE / "tokenizers" / "Gemma4",
    "SmolVLM": BUNDLE / "tokenizers" / "SmolVLM",
    "LFM2.5":  BUNDLE / "tokenizers" / "LFM2.5",
}


def make_counters():
    """Return {name: count_fn(text)->int}; assert specials are single tokens."""
    counters = {}

    # Reference: tiktoken cl100k, special tokens hard-counted as 1.
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")

    def cl100k_count(text):
        total = 0
        for part in SPECIAL_TOKEN_RE.split(text):
            if not part:
                continue
            total += 1 if part in SPECIAL_TOKENS else len(enc.encode(part, disallowed_special=()))
        return total

    counters["cl100k (reference)"] = cl100k_count

    # Trained model tokenizers: load tokenizer.json directly via the `tokenizers`
    # lib. This reads the fast tokenizer (with the 14 added special tokens baked
    # into added_tokens) and sidesteps transformers' config parsing + protobuf.
    from tokenizers import Tokenizer
    for name, path in CT_TOKENIZERS.items():
        tj = Path(path) / "tokenizer.json"
        if not tj.exists():
            print(f"WARN: tokenizer.json missing, skipping {name}: {tj}")
            continue
        tok = Tokenizer.from_file(str(tj))
        # Sanity: every structural token must be exactly one id in this vocab.
        bad = [t for t in SPECIAL_TOKENS if len(tok.encode(t, add_special_tokens=False).ids) != 1]
        if bad:
            print(f"WARN: {name} does not treat these as single tokens: {bad}")
        counters[name] = (lambda tk: (lambda text: len(tk.encode(text, add_special_tokens=False).ids)))(tok)

    return counters


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "tokenizer_reduction.csv")
    ap.add_argument("--splits", nargs="+", default=SPLITS, help="subset of splits (smoke test)")
    args = ap.parse_args()

    counters = make_counters()
    names = list(counters)
    pretty_tot = {n: 0 for n in names}
    compact_tot = {n: 0 for n in names}
    ct_tot = {n: 0 for n in names}
    graphs = 0
    dropped = 0

    for split in args.splits:
        ds = load_dataset(DATASET_NAME, split=split, streaming=True)
        ds = ds.cast_column("image", Image(decode=False)).remove_columns(["image"])
        for row in tqdm(ds, desc=split, unit="row", mininterval=1.0):
            graph = row["graph"]
            if isinstance(graph, str):
                graph = json.loads(graph)
            if invalid_graph_issues(graph):
                dropped += 1
                continue
            pj, cj, ct = json_pretty(graph), json_compact(graph), graph_to_token_string(graph)
            for n in names:
                pretty_tot[n] += counters[n](pj)
                compact_tot[n] += counters[n](cj)
                ct_tot[n] += counters[n](ct)
            graphs += 1

    def pct(a, b):  # reduction from a -> b
        return (a - b) / a * 100 if a else 0.0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tokenizer", "graphs", "rows_dropped",
                    "json_pretty_tokens", "json_compact_tokens", "ct_tokens",
                    "reduction_vs_pretty_pct", "reduction_vs_compact_pct"])
        for n in names:
            w.writerow([n, graphs, dropped, pretty_tot[n], compact_tot[n], ct_tot[n],
                        f"{pct(pretty_tot[n], ct_tot[n]):.2f}",
                        f"{pct(compact_tot[n], ct_tot[n]):.2f}"])

    print(f"\ngraphs={graphs} dropped={dropped} -> {args.out}")
    print(f"  {'tokenizer':20s} {'vs pretty':>10} {'vs compact':>11}")
    for n in names:
        print(f"  {n:20s} {pct(pretty_tot[n], ct_tot[n]):9.2f}% {pct(compact_tot[n], ct_tot[n]):10.2f}%")


if __name__ == "__main__":
    main()
