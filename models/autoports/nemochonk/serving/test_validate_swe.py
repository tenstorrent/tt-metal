# SPDX-License-Identifier: Apache-2.0
"""The audit is complete only with exactly one review for each raw solve."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .validate_swe import load, merge


class Review(unittest.TestCase):
    def test_review_partition(self):
        one = {"a": {"verdict": "clean", "evidence": "All calls local."}}
        two = {"b": {"verdict": "used_fetched_fix", "evidence": "Pulled an upstream patch."}}
        self.assertEqual(merge([two, one], {"a", "b"}), {**one, **two})
        for parts in (
            [one],
            [one, two, two],
            [one, two, {"c": one["a"]}],
            [one, {"b": dict(two["b"], evidence=" ")}],
            [one, {"b": dict(two["b"], verdict="unknown")}],
        ):
            with self.assertRaises(ValueError):
                merge(parts, {"a", "b"})

    def test_duplicate_key(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "review.json"
            p.write_text('{"a":1,"a":2}')
            with self.assertRaises(ValueError):
                load(p)
