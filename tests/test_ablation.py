"""Feature membership and input-only structural extraction."""

import unittest

import numpy as np

from dpdm.ablate import variants
from dpdm.structure import action_counts, pair_counts, request_counts


class AblationTests(unittest.TestCase):
    def test_blocks_are_identical_across_variants(self):
        s, l, n = np.eye(3).reshape(3, 3, 1)
        blocks = variants(s, l, n)
        for name, indices in {
            "A": [0],
            "B": [1],
            "C": [0, 1],
            "D": [0, 2],
            "E": [0, 1, 2],
        }.items():
            np.testing.assert_array_equal(blocks[name], np.eye(3)[:, indices])

    def test_candidate_order_is_preserved(self):
        context = (
            'Available tools:\nlookup()\nConversation: [{"role":"user"},{"role":"tool"}]'
            "\nWhich next assistant action better advances the user request?"
        )
        a = '{"tool":{"name":"lookup","arguments":{"city":"Paris"}}}'
        b = '{"content":"When?"}'
        for left, right, expected in (
            (a, b, [1, 1, 0, 0, 0, 5]),
            (b, a, [0, 0, 5, 1, 1, 0]),
        ):
            prompt = f"{context}\nA: {left}\nB: {right}\nAnswer with A or B."
            self.assertEqual(pair_counts(prompt), [1, 0, 1, *expected])

    def test_tool_call_formats(self):
        self.assertEqual(
            action_counts({"name": "get", "parameters": {"key": "x"}}), [1, 1, 0]
        )
        self.assertEqual(
            action_counts({"tool_name": "get", "arguments": {}}), [1, 0, 0]
        )

    def test_toolace_counts_only_request_and_schema(self):
        prompt = (
            'Available tools: [{"parameters":{"properties":{"city":{}}, "required":["city"]}},'
            '{"parameters":{"properties":{}, "required":null}}]. Notes?'
            "\nRequest: How soon?\nWhat should the assistant do next?"
        )
        self.assertEqual(request_counts(prompt), [2, 1, 1, 9, 2, 1])
