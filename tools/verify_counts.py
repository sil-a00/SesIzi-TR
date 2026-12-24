"""Verify the published FLEURS keyword counts with the Python standard library."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs" / "fleurs"


def evaluate(rows, include_fuzzy):
    tp = fp = fn = 0
    for row in rows:
        expected = int(row["expected"])
        found = int(row["auto_exact"])
        if include_fuzzy:
            found += int(row["auto_fuzzy"])
        tp += min(expected, found)
        fp += max(0, found - expected)
        fn += max(0, expected - found)
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp),
                recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn))


def main():
    summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    with (ROOT / "counts.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    pairs = {(int(r["sample"]), int(r["query"])) for r in rows}
    if len(rows) != 750 or pairs != {(i, j) for i in range(1, 151) for j in range(1, 6)}:
        raise ValueError("Expected 150 samples with five distinct queries each")
    for fuzzy, key in enumerate(("auto_exact_count_metrics",
                                 "auto_exact_plus_fuzzy_candidate_count_metrics")):
        result = evaluate(rows, fuzzy)
        if result != summary[key]:
            raise ValueError(f"Counts and summary disagree for {key}")
        print(key, "F1 = {:.2%}".format(result["f1"]))


if __name__ == "__main__":
    main()
