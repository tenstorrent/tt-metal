#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""numeric_pinpoint's deviceless units: targets from a NUMERIC FAIL line, the end-of-run reasons, asic_of."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(SUITE_DIR / "galaxy"))

import numeric_pinpoint as np_  # noqa: E402
import pinpoint_load as pl  # noqa: E402
import pinpoint_verdict as pv  # noqa: E402


class TestTargets(unittest.TestCase):
    def test_a_numeric_fail_line_targets_its_chip(self):
        line = "NUMERIC FAIL 0000:81:00.0 (tray 8) [DRAM]: 12 words read wrong"
        t = pv.targets([line])
        self.assertIn("81:00.0", t)
        self.assertTrue(t["81:00.0"]["c4"])

    def test_asic_of_maps_bus_to_tray_slot(self):
        self.assertEqual(np_.asic_of("81:00.0"), 1)
        self.assertEqual(np_.asic_of("0000:44:00.0"), 4)
        self.assertIsNone(np_.asic_of("tray ?"))

    def test_no_fail_means_no_targets(self):
        self.assertEqual(pv.targets(["all ok"]), {})

    def test_end_reasons(self):
        self.assertEqual(np_.stop_label(0, False, []), "budget")
        self.assertEqual(np_.stop_label(999, True, []), "no split could run")
        self.assertEqual(np_.stop_label(999, False, ["ValueError: x"]), "every split done (1 errored)")
        self.assertEqual(np_.stop_label(999, False, []), "every split done")


class TestLoadArgs(unittest.TestCase):
    def test_parse_off_means_no_load(self):
        class UB:  # the ub0_repro constants the parser reads
            HEAVY_DEFAULT, BURST_STEPS, BURST_GAP_MS, HEAVY_PCIE_MB, SFPU_ACT = "lofi_all", 8, 50.0, 16, "gelu:1"

        self.assertIsNone(pl.parse("off", None, UB))
        a = pl.parse("", None, UB)
        self.assertEqual((a.heavy, a.burst_steps, a.variant), ("lofi_all", 8, ""))

    def test_plaus_bounds(self):
        self.assertEqual(pl.plaus(100.0, 1000.0), 100.0)
        self.assertIsNone(pl.plaus(2000.0, 1000.0))
        self.assertIsNone(pl.plaus("x", 1000.0))


class TestVerdictCalls(unittest.TestCase):
    def test_every_verdict_helper_the_pinpoint_calls_exists(self):
        import re

        src = Path(np_.__file__).read_text()
        missing = sorted({n for n in re.findall(r"\bpv\.(\w+)", src) if not hasattr(pv, n)})
        self.assertEqual(missing, [])

    def test_a_chip_with_no_finding_is_not_isolated(self):
        self.assertFalse(pv.isolated({}))
        self.assertFalse(pv.isolated(None))

    def test_dram_bad_checks_with_no_named_part_want_the_clock_split(self):
        self.assertTrue(pv.wants_clock({"mm_dram": {"bad_checks": ["x"]}}))
        self.assertFalse(pv.wants_clock({"mm_dram": {"bad_checks": []}}))


if __name__ == "__main__":
    unittest.main()
