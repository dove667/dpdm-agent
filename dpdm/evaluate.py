"""Evaluate historical predictors and Qwen prompting on the same queries."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .data import ROOT, TASKS, load, validate
from .features import features
from .predict import load_limix, predict
from .protocol import SHOTS, fingerprint, sample, select

SEEDS = (11, 23, 47)
BUDGETS = (SHOTS, 32, 128)


def evaluate(task, model):
    rows = load(task)
    validate(rows)
    cache = np.load(ROOT / f"{task}.npz")
    if cache["fingerprint"].item() != fingerprint(rows):
        raise ValueError("Records changed. Run the encoder again.")
    labels = np.array([r.label for r in rows])
    prompts = [r.prompt for r in rows]
    query = select(rows, "query")
    target = labels[query]

    def score(name, size, seed, predictions):
        if predictions.shape != target.shape:
            raise ValueError("Missing predictions")
        correct = int((predictions == target).sum())
        print(task, name, size, seed, correct, len(target))
        return task, name, size, seed, correct, len(target)

    yield score("zero", 0, "", cache["zero"][query].argmax(axis=1))
    yield score("few", SHOTS, 11, cache["few"].argmax(axis=1))
    for seed in SEEDS:
        order = sample(rows, seed)
        for size in BUDGETS:
            history = order[:size]
            train, test = features(prompts, cache["vectors"], history, query)
            for name, predictions in predict(model, train, labels[history], test):
                yield score(name, size, seed, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/LimiX-2.ckpt")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--output", type=Path, default=ROOT / "scores.csv")
    args = parser.parse_args()
    model = load_limix(args.checkpoint)
    with args.output.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["task", "method", "history", "seed", "correct", "total"])
        for task in args.tasks:
            for record in evaluate(task, model):
                writer.writerow(record)
                f.flush()


if __name__ == "__main__":
    main()
