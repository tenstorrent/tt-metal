#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""noc_walk.py's lines function, without a device: the NUMERIC FAIL / WARN / summary lines of the seeded per-chip
NOC data check, from a check result dict, including the common-fault fold, and the end open's call into it."""

import sys
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(SUITE_DIR / "galaxy"))

import noc_walk  # noqa: E402
from diag import fabric_open  # noqa: E402
from diag.end_open import judge_open  # noqa: E402
from diag.galaxy import format_bdf  # noqa: E402
from diag.model import FAIL, PASS, WARN  # noqa: E402


def chip(bad=0, unfinished=0, examples=None):
    return dict(bad=bad, unfinished=unfinished, noc_bad={0: bad, 1: unfinished}, examples=examples or [])


CHIPS = {
    i: dict(pci=f"0000:{i:02x}:00.0", tray=(i // 8) + 1, dev=i, name=format_bdf(f"0000:{i:02x}:00.0"))
    for i in range(32)
}


def row(chips=None, **kw):
    """A noc_check() result on CHIPS: every chip clean but those in chips (mesh index -> chip()), kw over the rest."""
    r = dict(passes=3, transfers=12, seed=0x5EED, grid=(10, 8), start=1000.0, end=1010.0, error=None)
    return {**r, **kw, "chips": {i: chip() for i in range(32)} | (chips or {})}


EX = dict(src=3, dst=7, noc=1, done=True, bad=2, off=8, want=0xABCD1234, got=0xABCD1235, pat="PRBS")


class NocWalkLines(unittest.TestCase):
    def test_clean(self):
        out = noc_walk.nocwalk_lines(row(), CHIPS)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].startswith("NUMERIC NOCWALK "))
        self.assertIn("every chip matched", out[0])

    def test_one_chip_flagged(self):
        out = noc_walk.nocwalk_lines(row(chips={5: chip(bad=2, examples=[EX])}), CHIPS)
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0].startswith(f"NUMERIC FAIL {CHIPS[5]['name']} chip 5:"))
        self.assertNotIn("(tray", out[0])
        self.assertNotIn("[c9]", out[0])
        self.assertIn("NOC data check", out[0])
        self.assertTrue(out[1].startswith("NUMERIC NOCWALK "))

    def test_the_end_open_verdict_reads_the_chip_from_the_fail_line(self):
        """judge_open takes '<BDF> (UBBn/Un)' from a FAIL line: a flagged chip is a FAIL part, a clean row passes, a
        walk that could not run is a WARN."""
        out = noc_walk.nocwalk_lines(row(chips={5: chip(bad=2, examples=[EX])}), CHIPS)
        c = judge_open(0, "\n".join(out), False, 360)
        self.assertEqual((c.status, c.parts), (FAIL, [CHIPS[5]["name"]]))
        self.assertEqual(judge_open(0, "\n".join(noc_walk.nocwalk_lines(row(), CHIPS)), False, 360).status, PASS)
        err = noc_walk.nocwalk_lines(row(passes=0, transfers=0, error="RuntimeError: boom"), CHIPS)
        self.assertEqual(judge_open(0, "\n".join(err), False, 360).status, WARN)

    def test_all_chips_flagged_is_a_warn(self):
        out = noc_walk.nocwalk_lines(row(chips={i: chip(bad=1, examples=[EX]) for i in range(32)}), CHIPS)
        self.assertEqual(len(out), 2)  # WARN + summary, no per-chip FAIL
        self.assertTrue(out[0].startswith("NUMERIC WARN "))
        self.assertIn("all 32 chips failed", out[0])
        self.assertIn("every chip mismatched", out[1])

    def test_error_is_a_warn(self):
        out = noc_walk.nocwalk_lines(row(passes=0, transfers=0, error="RuntimeError: boom"), CHIPS)
        self.assertTrue(any(l.startswith("NUMERIC WARN NOC data check") and "not checked" in l for l in out))
        self.assertIn("no chip mismatched", out[-1])

    def test_tray_order(self):
        # chips ordered by tray then BDF, not mesh index
        out = noc_walk.nocwalk_lines(row(chips={20: chip(bad=1, examples=[EX]), 3: chip(bad=1, examples=[EX])}), CHIPS)
        fails = [l for l in out if l.startswith("NUMERIC FAIL")]
        self.assertEqual(len(fails), 2)
        self.assertIn(CHIPS[3]["name"], fails[0])  # tray 1 before tray 3
        self.assertIn(CHIPS[20]["name"], fails[1])

    def test_end_name(self):
        self.assertEqual(noc_walk.end_name(17, 10), "core 7,1")
        self.assertEqual(noc_walk.end_name(-3, 10), "bank 2")


class FakeMesh:
    def get_device_ids(self):
        return [0, 1]

    def dram_grid_size(self):
        return mock.Mock(x=8, y=1)


class EndOpenGlue(unittest.TestCase):
    """diag/fabric_open.py's noc_walk_lines on a fake mesh and a fake noc_check (autospec: its call must bind)."""

    def run_walk(self, **check):
        bdfs = {0: "0000:46:00.0", 1: "0000:86:00.0"}
        with (
            mock.patch("diag.eth_status.sysfs_chip_bdfs", return_value=bdfs),
            mock.patch.object(noc_walk, "noc_check", autospec=True, **check) as nc,
        ):
            return fabric_open.noc_walk_lines(None, None, FakeMesh(), 7), nc

    def test_a_bad_chip_is_a_fail_line_named_for_the_verdict(self):
        r = dict(row(chips={1: chip(bad=1, examples=[EX])}), chips={0: chip(), 1: chip(bad=1, examples=[EX])})
        lines, nc = self.run_walk(return_value=r)
        chips = nc.call_args.args[3]
        self.assertEqual((chips[1]["tray"], chips[1]["name"]), (4, format_bdf("0000:86:00.0")))
        self.assertEqual(nc.call_args.args[4:], (7,))
        c = judge_open(0, "\n".join(lines), False, 360)
        self.assertEqual((c.status, c.parts), (FAIL, [chips[1]["name"]]))

    def test_an_error_is_a_warn_line_never_a_raise(self):
        lines, _ = self.run_walk(side_effect=RuntimeError("boom"))
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("NUMERIC WARN NOC data check not checked: RuntimeError: boom"))


if __name__ == "__main__":
    unittest.main()
