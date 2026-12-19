# SPDX-License-Identifier: Apache-2.0

import unittest

from graphwalks import score, score_above_90


class ScoringTests(unittest.TestCase):
    def test_order_duplicates_and_partial_credit(self):
        item = {"answer_nodes": ["node1", "node2"]}
        self.assertEqual(score(item, "work\nFinal Answer: [node2, node1, node1]"), 1.0)
        self.assertAlmostEqual(score(item, "Final Answer: [node2]"), 2 / 3)
        self.assertEqual(score(item, "Final Answer: [node2, node3]"), 0.5)

    def test_empty_and_malformed_responses(self):
        item = {"answer_nodes": []}
        self.assertEqual(score(item, "Final Answer: []"), 1.0)
        self.assertEqual(score(item, "Final Answer: [node1]"), 0.0)
        self.assertEqual(score(item, "Final Answer: []\n"), 0.0)
        self.assertEqual(score(item, "Final Answer: none"), 0.0)
        self.assertEqual(score(item, "[]"), 0.0)
        self.assertEqual(score(item, ""), 0.0)

    def test_strict_threshold(self):
        item = {"answer_nodes": [str(node) for node in range(10)]}
        self.assertEqual(score(item, "Final Answer: [0,1,2,3,4,5,6,7,8,10]"), 0.9)
        self.assertEqual(score_above_90(item, "Final Answer: [0,1,2,3,4,5,6,7,8,10]"), 0.0)
        self.assertEqual(score_above_90(item, "Final Answer: [0,1,2,3,4,5,6,7,8]"), 1.0)

        item = {"answer_nodes": [str(node) for node in range(109)]}
        exactly_90 = "Final Answer: [" + ",".join(str(node) for node in range(19, 110)) + "]"
        self.assertEqual(score_above_90(item, exactly_90), 0.0)


if __name__ == "__main__":
    unittest.main()
