"""Guard the published tables against missing runs and drift from the control."""

import csv
import unittest
from itertools import product
from pathlib import Path

from dpdm.ablation_report import read_ablation, summary
from dpdm.report import read_scores

RESULTS = Path(__file__).resolve().parents[1] / "results"


class PublishedResultsTests(unittest.TestCase):
    def test_control_matches_original_scores(self):
        baseline = read_scores(RESULTS / "scores.csv")
        scores = read_ablation(RESULTS / "ablation.csv")
        self.assertEqual(len(scores), 540)
        for (task, variant, method, size, seed), value in scores.items():
            if variant == "C":
                self.assertEqual(value, baseline[task, method, size, str(seed)])

    def test_record_counts_and_dimensions(self):
        with (RESULTS / "ablation.csv").open() as source:
            for row in csv.DictReader(source):
                task = row["task"]
                total = {"bfcl": 111, "ToolSandbox": 130, "ToolACE": 128}[task]
                self.assertEqual(int(row["total"]), total)
                width = min(32, int(row["history"]) - 1)
                structured = 6 if task == "ToolACE" else 9
                expected = {
                    "A": width,
                    "B": width,
                    "C": 2 * width,
                    "D": width + structured,
                    "E": 2 * width + structured,
                }
                self.assertEqual(int(row["columns"]), expected[row["variant"]])

    def test_macro_weights_tasks_equally_within_seed(self):
        scores = {
            (task, "A", "dpdm", 128, seed): score + offset
            for task, score in (("bfcl", 20), ("ToolSandbox", 30), ("ToolACE", 70))
            for seed, offset in ((11, -1), (23, 0), (47, 1))
        }
        tasks, macro = summary(scores, "A", "dpdm", 128)
        self.assertEqual(tasks, [20, 30, 70])
        self.assertEqual(macro, [39, 40, 41])

    def test_argument_control(self):
        with (RESULTS / "no_arguments.csv").open() as source:
            rows = list(csv.DictReader(source))
        keys = set()
        for row in rows:
            self.assertEqual(row["history"], "128")
            self.assertEqual(int(row["columns"]), {"D": 39, "E": 71}[row["variant"]])
            self.assertEqual(
                int(row["total"]), {"bfcl": 111, "ToolSandbox": 130}[row["task"]]
            )
            self.assertTrue(0 <= int(row["correct"]) <= int(row["total"]))
            keys.add((row["task"], row["variant"], row["method"], int(row["seed"])))
        self.assertEqual(len(keys), len(rows))
        self.assertEqual(
            keys,
            set(
                product(
                    ("bfcl", "ToolSandbox"),
                    "DE",
                    ("knn", "logistic", "xgboost", "dpdm"),
                    (11, 23, 47),
                )
            ),
        )
