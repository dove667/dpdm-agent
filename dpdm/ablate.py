"""Compare feature blocks while holding the sampled rows and fitted maps fixed."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .data import ROOT, TASKS, load, validate
from .evaluate import BUDGETS, SEEDS
from .features import projections
from .predict import load_limix, predict
from .protocol import fingerprint, sample, select
from .structure import ARGUMENT_COLUMNS, EXTRACTORS


def variants(semantic, lexical, structured):
    return {
        "A": semantic,
        "B": lexical,
        "C": np.column_stack((semantic, lexical)),
        "D": np.column_stack((semantic, structured)),
        "E": np.column_stack((semantic, lexical, structured)),
    }


def evaluate_task(task, model, *, drop_arguments=False):
    rows = load(task)
    validate(rows)
    with np.load(ROOT / f"{task}.npz") as cache:
        if cache["fingerprint"].item() != fingerprint(rows):
            raise ValueError(f"Stale encoder cache for {task}")
        vectors = cache["vectors"]

    prompts = [row.prompt for row in rows]
    labels = np.array([row.label for row in rows])
    structured = np.array([EXTRACTORS[task](text) for text in prompts], dtype=float)
    if drop_arguments:
        if task == "ToolACE":
            raise ValueError("ToolACE does not have paired candidate actions")
        structured = np.delete(structured, ARGUMENT_COLUMNS, axis=1)
    sizes = (128,) if drop_arguments else BUDGETS[::-1]
    query = select(rows, "query")
    for seed in SEEDS:
        order = sample(rows, seed)
        for size in sizes:
            history = order[:size]
            train, test = projections(prompts, vectors, history, query)
            queries = variants(*test, structured[query])
            for variant, x in variants(*train, structured[history]).items():
                if drop_arguments and variant not in ("D", "E"):
                    continue
                for method, pred in predict(
                    model, x, labels[history], queries[variant]
                ):
                    if method == "majority":
                        continue
                    if pred.shape != query.shape:
                        raise ValueError("Incomplete predictions")
                    correct = int((pred == labels[query]).sum())
                    yield (
                        task,
                        variant,
                        method,
                        size,
                        seed,
                        x.shape[1],
                        correct,
                        len(query),
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/LimiX-2.ckpt")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--drop-argument-counts",
        action="store_true",
        help="Repeat D and E for paired tasks at 128 rows without explicit argument counts",
    )
    args = parser.parse_args()
    model = load_limix(args.checkpoint)
    drop = args.drop_argument_counts
    tasks = ("bfcl", "ToolSandbox") if drop else TASKS
    output = args.output or ROOT / ("no_arguments.csv" if drop else "ablation.csv")
    with output.open("w") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "variant",
                "method",
                "history",
                "seed",
                "columns",
                "correct",
                "total",
            ]
        )
        for task in tasks:
            for row in evaluate_task(task, model, drop_arguments=drop):
                writer.writerow(row)
                if row[2] == "dpdm":
                    file.flush()
                    print(*row, flush=True)


if __name__ == "__main__":
    main()
