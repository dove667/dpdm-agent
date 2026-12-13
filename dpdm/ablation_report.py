"""Rebuild the ablation tables from aggregate counts with the standard library."""

import argparse
import csv
import statistics
from itertools import product
from pathlib import Path

from .data import TASKS

BLOCKS = {
    "A": "Semantic",
    "B": "Lexical",
    "C": "Semantic + lexical",
    "D": "Semantic + structured",
    "E": "All three",
}
METHODS = ("knn", "logistic", "xgboost", "dpdm")
SIZES = (4, 32, 128)
SEEDS = (11, 23, 47)


def read_ablation(path):
    scores = {}
    totals = {}
    with path.open() as source:
        for row in csv.DictReader(source):
            task = row["task"]
            key = (
                task,
                row["variant"],
                row["method"],
                int(row["history"]),
                int(row["seed"]),
            )
            correct, total = int(row["correct"]), int(row["total"])
            if key in scores or not 0 <= correct <= total or total <= 0:
                raise ValueError(f"Invalid or duplicate count for {key}")
            if totals.setdefault(task, total) != total:
                raise ValueError(f"Inconsistent query count for {task}")
            scores[key] = 100 * correct / total
    expected = set(product(TASKS, BLOCKS, METHODS, SIZES, SEEDS))
    if scores.keys() != expected:
        raise ValueError(
            f"Missing {len(expected - scores.keys())} conditions, "
            f"unexpected {len(scores.keys() - expected)}"
        )
    return scores


def summary(scores, variant, method, size):
    tasks = [[scores[t, variant, method, size, s] for s in SEEDS] for t in TASKS]
    macro = [statistics.mean(run) for run in zip(*tasks)]
    return [statistics.mean(values) for values in tasks], macro


def tables(scores):
    for size in reversed(SIZES):
        print(f"### {size} historical examples\n")
        print("| Features | BFCL | ToolSandbox | ToolACE | Macro ± SD |")
        print("|:--|--:|--:|--:|--:|")
        for key, name in BLOCKS.items():
            tasks, macro = summary(scores, key, "dpdm", size)
            cells = " | ".join(f"{x:.2f}" for x in tasks)
            print(
                f"| {key} · {name} | {cells} | {statistics.mean(macro):.2f} ± {statistics.stdev(macro):.2f} |"
            )
        print("\n| Macro accuracy | KNN | Logistic regression | XGBoost | DPDM |")
        print("|:--|--:|--:|--:|--:|")
        for key, name in BLOCKS.items():
            means = [statistics.mean(summary(scores, key, m, size)[1]) for m in METHODS]
            print(f"| {key} · {name} | " + " | ".join(f"{x:.2f}" for x in means) + " |")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scores", type=Path, nargs="?", default=Path("artifacts/ablation.csv")
    )
    tables(read_ablation(parser.parse_args().scores))
