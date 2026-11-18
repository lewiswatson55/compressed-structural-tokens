import csv
from pathlib import Path

import pyarrow.parquet as pq

from graph_tokens import SPLITS, parse_token_string


LOCAL_DATASET_DIR = Path(__file__).resolve().parent / "Frame2KG-YC2-special-tokens"


def main():
    check_required_files()
    expected_rows = read_expected_rows()

    total = 0
    for split in SPLITS:
        count = verify_split(split)
        expected = expected_rows[split]
        if count != expected:
            raise ValueError(f"{split} row count mismatch: got {count}, expected {expected}")
        total += count

    print(f"verified {total} compact special-token graphs")


def check_required_files():
    required = [
        LOCAL_DATASET_DIR / "README.md",
        LOCAL_DATASET_DIR / "conversion_summary.csv",
        LOCAL_DATASET_DIR / "dropped_rows.csv",
        LOCAL_DATASET_DIR / "token_count_summary.csv",
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing release file: {path}")

    for split in SPLITS:
        path = LOCAL_DATASET_DIR / "data" / f"{split}-00000-of-00001.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing split parquet: {path}")


def read_expected_rows():
    path = LOCAL_DATASET_DIR / "conversion_summary.csv"
    with path.open(encoding="utf-8") as file:
        return {
            row["split"]: int(row["written_rows"])
            for row in csv.DictReader(file)
        }


def verify_split(split):
    path = LOCAL_DATASET_DIR / "data" / f"{split}-00000-of-00001.parquet"
    count = 0
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(columns=["graph"]):
        for row in batch.to_pylist():
            graph = row["graph"]
            if "<|end_node|>" in graph or "<|end_edge|>" in graph:
                raise ValueError(f"Unexpected node/edge end token in {path}")
            if " <|" in graph or "|> " in graph:
                raise ValueError(f"Unexpected space adjacent to special token in {path}")
            parse_token_string(graph)
            count += 1

    print(f"{split}: verified {count} graphs")
    return count


if __name__ == "__main__":
    main()
