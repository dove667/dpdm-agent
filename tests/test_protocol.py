"""Small CPU checks for the decisions that affect score validity."""

import unittest
from dataclasses import replace

import numpy as np

from dpdm.data import Record, mode, validate
from dpdm.features import features
from dpdm.protocol import fingerprint, sample, select


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            Record(f"request {i}", i % 2, str(i), "history" if i < 128 else "query")
            for i in range(130)
        ]

    def test_nested_history_excludes_queries(self):
        validate(self.rows)
        order = sample(self.rows, 11)
        self.assertEqual(set(order), set(range(128)))
        np.testing.assert_array_equal(order[:4], sample(self.rows, 11)[:4])
        np.testing.assert_array_equal(select(self.rows, "query"), [128, 129])

    def test_overlap_is_rejected(self):
        for change in ({"group": "0"}, {"prompt": "request 0"}):
            with self.assertRaises(ValueError):
                validate(self.rows[:-1] + [replace(self.rows[-1], **change)])

    def test_cache_identity_depends_on_order(self):
        self.assertNotEqual(fingerprint(self.rows), fingerprint(self.rows[::-1]))

    def test_features_do_not_fit_on_queries(self):
        prompts = [r.prompt for r in self.rows]
        vectors = np.random.default_rng(1).normal(size=(130, 40))
        history = np.arange(128)
        train, queries = features(prompts, vectors, history, [128, 129])
        prompts[-1] = "new words only"
        vectors[-1] *= -100
        changed, updated = features(prompts, vectors, history, [128, 129])
        np.testing.assert_allclose(train, changed)
        np.testing.assert_allclose(queries[0], updated[0])
        self.assertFalse(np.allclose(queries[1], updated[1]))
        self.assertEqual(train.shape, (128, 64))

    def test_toolace_response_structure(self):
        self.assertEqual(mode("Which city?"), 0)
        self.assertEqual(mode('[Weather(city="Beijing", days=2)]'), 1)
        self.assertEqual(mode('[Find places(city="Rome"), Weather(city="Rome")]'), 2)
        with self.assertRaises(ValueError):
            mode("[unknown syntax]")


if __name__ == "__main__":
    unittest.main()
