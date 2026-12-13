"""Rebuild the published accuracy tables from integer counts."""

import argparse
import csv
import statistics
from pathlib import Path

from .data import ROOT, TASKS
from .protocol import SHOTS

METHODS = ("majority", "knn", "logistic", "xgboost", "dpdm")


def read_scores(path):
    scores = {}
    totals = {}
    with path.open() as source:
        for row in csv.DictReader(source):
            task = row["task"]
            key = (task, row["method"], int(row["history"]), row["seed"])
            correct, total = int(row["correct"]), int(row["total"])
            if (
                key in scores
                or not 0 <= correct <= total
                or total != totals.setdefault(task, total)
            ):
                raise ValueError(f"Invalid or duplicate count for {key}")
            scores[key] = 100 * correct / total
    return scores


def table(scores, conditions):
    print("| Method | BFCL | ToolSandbox | ToolACE | Macro |")
    print("|:--|--:|--:|--:|--:|")
    for method, size, seeds in conditions:
        by_task = [
            [scores[task, method, size, seed] for seed in seeds] for task in TASKS
        ]
        macro = [statistics.mean(values) for values in zip(*by_task)]
        cells = []
        for values in [*by_task, macro]:
            cell = f"{statistics.mean(values):.2f}"
            if len(values) > 1:
                cell += f" ± {statistics.stdev(values):.2f}"
            cells.append(cell)
        print(f"| {method} ({size}) | " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="?", default=ROOT / "scores.csv")
    scores = read_scores(parser.parse_args().scores)
    print("### Same four examples (seed 11)\n")
    table(
        scores,
        [("zero", 0, [""]), ("few", SHOTS, ["11"])]
        + [(m, SHOTS, ["11"]) for m in METHODS],
    )
    print("\n### History size (mean ± sample SD across three seeds)\n")
    table(
        scores, [(m, n, ["11", "23", "47"]) for n in (SHOTS, 32, 128) for m in METHODS]
    )


if __name__ == "__main__":
    main()
