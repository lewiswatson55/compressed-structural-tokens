from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path


RUNTIME_COLUMNS = [
    "mean_wall_time_s",
    "median_wall_time_s",
    "p95_wall_time_s",
    "mean_output_tokens",
]
DERIVED_COLUMNS = ["graph_f1"]
DROP_COLUMNS = {"result_path", "pred_dir"}

TOKEN_LINE_RE = re.compile(r"tokens=(\d+),\s*([0-9.]+)s\)")
FULLEVAL_SUFFIX_RE = re.compile(r"[-_]?fulleval$", re.IGNORECASE)
FILE_MODE_SUFFIX_RE = re.compile(r"[-_](json|ct)$", re.IGNORECASE)
COMPRESSED_TOKEN_RE = re.compile(r"[-_]?compressedtokens[-_]?", re.IGNORECASE)


def canonical_id(value: str) -> str:
    """Normalize model/file names enough to match summary rows to copied files."""
    value = value.lower().strip()
    value = value.replace("_", "-")
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-")


def summary_key(model: str) -> str:
    mode = "ct" if re.search(r"compressedtokens", model, re.IGNORECASE) else "json"
    base_model = COMPRESSED_TOKEN_RE.sub("-", model)
    return f"{canonical_id(base_model)}|{mode}"


def sweep_file_key(path: Path) -> str | None:
    stem = path.stem
    if stem.endswith("_infer"):
        stem = stem[: -len("_infer")]

    stem = FULLEVAL_SUFFIX_RE.sub("", stem)
    match = FILE_MODE_SUFFIX_RE.search(stem)
    if not match:
        return None

    mode = match.group(1).lower()
    base_model = stem[: match.start()]
    return f"{canonical_id(base_model)}|{mode}"


def read_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]

    pos = (len(ordered) - 1) * p
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    frac = pos - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * frac


def format_float(value: float | None, digits: int = 3) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def graph_f1(row: dict[str, str]) -> float | None:
    node = read_float(row.get("node_micro_f1"))
    edge = read_float(row.get("edge_micro_f1"))
    if node is None or edge is None:
        return None
    return (node + edge) / 2


def output_columns_from_summary(fieldnames: list[str]) -> list[str]:
    columns = [col for col in fieldnames if col not in DROP_COLUMNS]
    if "graph_f1" not in columns:
        try:
            insert_at = columns.index("edge_micro_f1") + 1
        except ValueError:
            insert_at = len(columns)
        columns.insert(insert_at, "graph_f1")
    columns.extend(
        col for col in [*DERIVED_COLUMNS, *RUNTIME_COLUMNS] if col not in columns
    )
    return columns


def collect_eval_csvs(sweep_results: Path) -> dict[str, Path]:
    by_key: dict[str, Path] = {}
    for path in sorted(sweep_results.glob("*-fulleval.csv")):
        key = sweep_file_key(path)
        if not key:
            print(f"warning: could not parse eval CSV name: {path.name}")
            continue
        if key in by_key:
            print(
                "warning: duplicate eval CSV key "
                f"{key!r}: {by_key[key].name} and {path.name}"
            )
        by_key[key] = path
    return by_key


def collect_infer_logs(sweep_results: Path) -> dict[str, Path]:
    by_key: dict[str, Path] = {}
    for path in sorted(sweep_results.glob("*-fulleval_infer.log")):
        key = sweep_file_key(path)
        if not key:
            print(f"warning: could not parse infer log name: {path.name}")
            continue
        if key in by_key:
            print(
                "warning: duplicate infer log key "
                f"{key!r}: {by_key[key].name} and {path.name}"
            )
        by_key[key] = path
    return by_key


def latency_stats(path: Path) -> dict[str, float | int | None]:
    values: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "gen_wall_time_s" not in (reader.fieldnames or []):
            print(f"warning: missing gen_wall_time_s in {path.name}")
            return {
                "mean_wall_time_s": None,
                "median_wall_time_s": None,
                "p95_wall_time_s": None,
                "latency_frames": 0,
            }
        for row in reader:
            value = read_float(row.get("gen_wall_time_s"))
            if value is not None:
                values.append(value)

    return {
        "mean_wall_time_s": statistics.fmean(values) if values else None,
        "median_wall_time_s": statistics.median(values) if values else None,
        "p95_wall_time_s": percentile(values, 0.95),
        "latency_frames": len(values),
    }


def token_stats(path: Path) -> dict[str, float | int | None]:
    tokens: list[int] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = TOKEN_LINE_RE.search(line)
            if match:
                tokens.append(int(match.group(1)))

    return {
        "mean_output_tokens": statistics.fmean(tokens) if tokens else None,
        "token_frames": len(tokens),
    }


def node_score(row: dict[str, str]) -> float:
    return read_float(row.get("node_micro_f1")) or float("-inf")


def build_summary(
    summary_path: Path, sweep_results: Path
) -> tuple[list[str], list[dict[str, str]]]:
    eval_csvs = collect_eval_csvs(sweep_results)
    infer_logs = collect_infer_logs(sweep_results)

    rows: list[dict[str, str]] = []
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header found in {summary_path}")
        output_columns = output_columns_from_summary(reader.fieldnames)
        for summary_row in reader:
            model = summary_row["model"]
            key = summary_key(model)

            eval_csv = eval_csvs.get(key)
            infer_log = infer_logs.get(key)

            if eval_csv is None:
                print(f"warning: no matched eval CSV for model {model!r}")
                lat = {
                    "mean_wall_time_s": None,
                    "median_wall_time_s": None,
                    "p95_wall_time_s": None,
                    "latency_frames": 0,
                }
            else:
                lat = latency_stats(eval_csv)

            if infer_log is None:
                print(f"warning: no matched infer log for model {model!r}")
                tok = {"mean_output_tokens": None, "token_frames": 0}
            else:
                tok = token_stats(infer_log)

            latency_frames = int(lat["latency_frames"] or 0)
            token_frames = int(tok["token_frames"] or 0)
            if latency_frames != token_frames:
                print(
                    "warning: frame count mismatch for "
                    f"{model!r}: latency_frames={latency_frames}, "
                    f"token_frames={token_frames}"
                )

            out_row = {
                key: value
                for key, value in summary_row.items()
                if key not in DROP_COLUMNS
            }
            out_row.update(
                {
                    "graph_f1": format_float(graph_f1(summary_row), digits=6),
                    "mean_wall_time_s": format_float(
                        lat["mean_wall_time_s"], digits=3
                    ),
                    "median_wall_time_s": format_float(
                        lat["median_wall_time_s"], digits=3
                    ),
                    "p95_wall_time_s": format_float(lat["p95_wall_time_s"], digits=3),
                    "mean_output_tokens": format_float(
                        tok["mean_output_tokens"], digits=1
                    ),
                }
            )
            rows.append(out_row)

    rows.sort(key=node_score, reverse=True)
    return output_columns, rows


def write_summary(
    columns: list[str], rows: list[dict[str, str]], output_path: Path
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Join full_eval_summary.csv with wall-time and output-token "
            "statistics from sweep_results."
        )
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=script_dir / "full_eval_summary.csv",
        help="Path to full_eval_summary.csv.",
    )
    parser.add_argument(
        "--sweep-results",
        type=Path,
        default=script_dir / "sweep_results",
        help="Directory containing *-fulleval.csv and *_infer.log files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "full_eval_summary_with_runtime.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    columns, rows = build_summary(args.summary, args.sweep_results)
    write_summary(columns, rows, args.output)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
