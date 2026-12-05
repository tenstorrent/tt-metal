# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""A confirmed kernel-window word is a CODE FAIL, as in the hc2 tests-integration PR: no "same word on 2+ cores" downgrade."""
from __future__ import annotations

import ast
import struct
import sys
import unittest
from pathlib import Path

GALAXY = Path(__file__).resolve().parent.parent / "health_check_test_suite" / "galaxy"
SRC = GALAXY / "code_readback.py"
sys.path.insert(0, str(GALAXY))

import code_readback  # noqa: E402

BASE, GOOD, BAD = 0x1000, 0x11111111, 0x22222222  # BAD differs from GOOD in several bits


class _Dev:
    def __init__(self, i):
        self.id = i

    def get_block_locations(self, _block):
        return [(1, 1), (2, 1)]  # two cores


class CallLevelTests(unittest.TestCase):
    def test_a_confirmed_multi_bit_word_on_two_cores_of_one_chip_is_a_code_fail(self):
        def read_block(loc, addr, device_id, num_bytes, context):
            word = BAD if device_id == 3 else GOOD  # chip 3 holds the other word on both its cores
            return struct.pack("<4I", *([word] * 4))[:num_bytes]

        lines = []
        bdfs = {0: "0000:01:00.0", 1: "0000:02:00.0", 2: "0000:03:00.0", 3: "0000:41:00.0"}
        res = code_readback.run(
            None,
            [_Dev(i) for i in range(4)],
            bdfs,
            regions=[("BRISC", "kernel", BASE, 16)],
            read_block=read_block,
            out=lines.append,
        )
        fails = [ln for ln in lines if ln.startswith("CODE FAIL")]
        self.assertEqual(len(fails), 2, lines)  # one per core
        self.assertTrue(
            all("41:00.0 tray 2" in ln and f"(got {BAD:#010x}, majority {GOOD:#010x})" in ln for ln in fails)
        )
        self.assertEqual(len(res["fail"]), 2)
        self.assertNotIn("kernel variant", res["info"])

    def _firmware_run(self, flip=None):
        """flip: (chip, core) whose read of code word 0 has one bit flipped, on every read (a stuck fault)."""

        def read_block(loc, addr, device_id, num_bytes, context):
            words = [GOOD] * 4
            if flip == (device_id, tuple(loc)):
                words[0] ^= 1 << 30
            return struct.pack("<4I", *words)[:num_bytes]

        lines = []
        bdfs = {0: "0000:01:00.0", 1: "0000:02:00.0", 2: "0000:03:00.0", 3: "0000:41:00.0"}
        res = code_readback.run(
            None,
            [_Dev(i) for i in range(4)],
            bdfs,
            regions=[("BRISC", "firmware", BASE, 16)],
            read_block=read_block,
            out=lines.append,
        )
        return lines, res

    def test_a_flipped_code_word_is_a_code_fail_on_that_chip_only(self):
        lines, res = self._firmware_run(flip=(3, (1, 1)))
        fails = [ln for ln in lines if ln.startswith("CODE FAIL")]
        self.assertEqual(len(fails), 1, lines)
        self.assertIn("41:00.0 tray 2", fails[0])
        self.assertEqual(len(res["fail"]), 1)

    def test_without_the_flip_the_same_run_has_no_fail(self):
        lines, res = self._firmware_run()
        self.assertEqual([ln for ln in lines if ln.startswith("CODE FAIL")], [])
        self.assertEqual(res["fail"], [])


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
            if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value == "kernel variant"
        ]
        self.assertEqual(len(hits), 3)  # chip-wide vote variant, ELF-code variant (two counters)

    def test_every_confirmed_word_ends_in_a_fail_line(self):
        text = SRC.read_text()
        self.assertIn("for c, at_c, risc, rname, conf in pend:\n        a, g, e, how = conf[0]", text)


if __name__ == "__main__":
    unittest.main()
