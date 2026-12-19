# SPDX-License-Identifier: Apache-2.0
"""Synthetic checks for MRCR. No data downloads or inference."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mrcr import prepare, score


class TestMRCR(unittest.TestCase):
    def setUp(self):
        self.item = {"random_string_to_prepend": "X7", "answer": "X7abcd"}

    def test_exact(self):
        self.assertEqual(score(self.item, "X7abcd"), 1.0)

    def test_prefix_must_start_at_character_zero(self):
        for content in ("", "abcd", "x7abcd", " X7abcd", "\nX7abcd", "X7"):
            with self.subTest(content=content):
                self.assertEqual(score(self.item, content), 0.0)

    def test_no_whitespace_normalization(self):
        self.assertEqual(score(self.item, "X7abcd\n"), 8 / 9)
        self.assertEqual(score(self.item, "X7 abcd"), 8 / 9)

    def test_remove_one_prefix(self):
        self.assertEqual(score(self.item, "X7X7abcd"), 8 / 10)
        self.item["answer"] = "X7X7abcd"
        self.assertEqual(score(self.item, "X7abcd"), 8 / 10)

    def test_response_is_left_operand(self):
        self.item["answer"] = "X7diet"
        self.assertEqual(score(self.item, "X7tide"), 0.25)

    def test_autojunk_is_enabled(self):
        self.item["answer"] = "X7a" + "b" * 200
        self.assertEqual(score(self.item, "X7c" + "b" * 200), 0.0)

    def test_unicode_counts_characters(self):
        self.item["answer"] = "X7ππ🙂"
        self.assertEqual(score(self.item, "X7ππ"), 4 / 5)

    def test_tamper_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "mrcr.jsonl").write_bytes(b"{}\n")
            with self.assertRaises(ValueError):
                prepare(root)


if __name__ == "__main__":
    unittest.main()
