"""The public score table should be reconstructible from valid integer counts."""

import tempfile
import unittest
from pathlib import Path

from dpdm.report import read_scores


class ScoreTests(unittest.TestCase):
    def test_count_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            base = "task,method,history,seed,correct,total\nbfcl,dpdm,32,11,3,4\n"
            path.write_text(base)
            self.assertEqual(read_scores(path)[("bfcl", "dpdm", 32, "11")], 75)
            for extra in (
                "bfcl,dpdm,32,11,2,4",
                "bfcl,dpdm,32,23,5,4",
                "bfcl,few,4,11,3,5",
            ):
                with self.subTest(row=extra), self.assertRaises(ValueError):
                    path.write_text(base + extra + "\n")
                    read_scores(path)
