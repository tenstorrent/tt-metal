# SPDX-License-Identifier: Apache-2.0
"""Check that evaluation tables cannot hide missing levels or increase credited solves."""

import unittest
from copy import deepcopy

from ..eval.common import score
from ..report_eval import breakdown


class Levels(unittest.TestCase):
    def test_audit(self):
        rows = [dict(level="A", correct=True, passed=False), dict(level="B", correct=True, passed=True)]
        raw, audited = score(rows), score(rows, "passed")
        table = list(breakdown(raw, audited))
        self.assertEqual(
            [(name, before["correct"], after["correct"]) for name, before, after in table], [("A", 1, 0), ("B", 1, 1)]
        )
        with self.assertRaises(ValueError):
            list(breakdown(audited, raw))
        for key, value in dict(n=0, correct=1, rate=0.1, wilson_95=[0.5, 1]).items():
            broken = deepcopy(audited)
            broken["by_difficulty"]["A"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                list(breakdown(raw, broken))
        with self.assertRaises(ValueError):
            list(breakdown(raw, score(rows[1:])))
