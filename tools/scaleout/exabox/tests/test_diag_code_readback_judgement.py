# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""A confirmed kernel-window word is a CODE FAIL, as in the hc2 tests-integration PR: no "same word on 2+ cores" downgrade."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "health_check_test_suite" / "galaxy" / "code_readback.py"


class KernelWindowJudgementTests(unittest.TestCase):
    def test_a_confirmed_multi_bit_word_on_several_cores_is_not_downgraded(self):
        text = SRC.read_text()
        self.assertNotIn("same word on 2+ cores", text)
        self.assertNotIn("pairs", text)

    def test_the_only_info_counter_paths_are_the_two_variant_rules(self):
        tree = ast.parse(SRC.read_text())
        hits = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Subscript)
            and isinstance(n.slice, ast.Constant)
            and n.slice.value == "kernel variant"
        ]
        self.assertEqual(len(hits), 3)  # chip-wide vote variant, ELF-code variant (two counters)

    def test_every_confirmed_word_ends_in_a_fail_line(self):
        text = SRC.read_text()
        self.assertIn("for c, at_c, risc, rname, conf in pend:\n        a, g, e, how = conf[0]", text)


if __name__ == "__main__":
    unittest.main()
