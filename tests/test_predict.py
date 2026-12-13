"""Small history prefixes can omit one or more candidate labels."""

import unittest
from unittest.mock import Mock

import numpy as np

from dpdm.predict import predict


class HistoryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.train = rng.normal(size=(4, 6))
        self.query = rng.normal(size=(2, 6))
        self.model = Mock()

    def test_single_label_skips_inference(self):
        results = dict(
            predict(self.model, self.train, np.ones(4, dtype=int), self.query)
        )
        self.model.predict.assert_not_called()
        for values in results.values():
            np.testing.assert_array_equal(values, [1, 1])

    def test_missing_first_label_preserves_candidate_ids(self):
        self.model.predict.return_value = np.array([[0.1, 0.9], [0.8, 0.2]])
        results = dict(predict(self.model, self.train, [1, 2, 2, 1], self.query))
        np.testing.assert_array_equal(
            self.model.predict.call_args.args[1], [0, 1, 1, 0]
        )
        np.testing.assert_array_equal(results["dpdm"], [2, 1])
        for values in results.values():
            self.assertTrue(np.isin(values, [1, 2]).all())
