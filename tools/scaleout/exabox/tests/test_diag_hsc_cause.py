#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A tray whose HSC latched a trip or under-voltage in the step where its chips hung is POWER, judged from the stage-end
reads when the end read of tray_power cannot run. The report is the shape of a weekly run whose two voting HSC reads
were skipped (I2C lock busy) and whose part_mix step hung with no chip named."""

from __future__ import annotations

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))

from diag import sensors  # noqa: E402
from diag.model import FAIL, PASS, SKIP, WARN, Check, Phase  # noqa: E402
from diag.verdict import LOST, attribute_causes, verdict_lines  # noqa: E402

HSC_UNREAD = sensors.HSC_UNREAD
WHY = "I2C lock busy after 10 s"
ALL = [f"{t}:{a}" for t in range(1, 5) for a in ("0x40", "0x42")]


def stage_end(step="part_mix", trips=None, unread=None, read=None):
    """One stage-end record (captures.hsc_record): tray 2's HSC 0x40 latched OFF, IOUT_OC_FAULT and VIN_UV_WARN."""
    trips = {"2:0x40": {"flags": ["OFF", "IOUT_OC_FAULT", "VIN_UV_WARN"], "steps": [step]}} if trips is None else trips
    unread = unread or {}
    return {"step": step, "trips": trips, "unread": unread, "read": [k for k in (read or ALL) if k not in unread]}


class _Skipped(sensors.Bmc):
    def __init__(self):
        super().__init__(dry_run=True)
        self.why = WHY


def weekly(record, hang_data=None):
    """The checks of the weekly with its end read skipped, the verdict lines and the report."""
    busbar = Phase(name="busbar")
    busbar.add(
        Check(
            name="busbar_hang",
            status=FAIL,
            details="a chip hung in part_mix, access stopped -> CHIP/BOARD (log busbar_part_mix.log)",
            data={"load": "part", "seconds": 1301, "step": "part_mix"} if hang_data is None else hang_data,
            ip="asic",
        )
    )
    busbar.add(Check(name="busbar_hsc_poll", status=SKIP, details=f"no HSC reads: {WHY}", ip="other"))
    power = Phase(name="tray_power")
    causes = sensors.check_tray_power(power, _Skipped(), None, "", record)
    report = {"phases": {}}
    for p in (busbar, power):
        p.rollup()
        report["phases"][p.name] = asdict(p)
    attribute_causes(report, causes)
    return report, verdict_lines(report)


def tray_power(report):
    return report["phases"]["tray_power"]["checks"]


class TestHscCause(unittest.TestCase):
    def test_trip_at_the_hang_step_is_power(self):
        report, lines = weekly([stage_end()])
        fails = [c for c in tray_power(report) if c["status"] == FAIL]
        self.assertEqual(len(fails), 1)
        self.assertEqual((fails[0]["cause"], fails[0]["parts"][0][-9:]), ("POWER", "(UBB2/U1)"))
        self.assertEqual(fails[0]["data"]["steps"], ["part_mix"])
        self.assertIn("HSC 0x40: OFF+IOUT_OC_FAULT+VIN_UV_WARN latched during part_mix", fails[0]["details"])
        hang = report["phases"]["busbar"]["checks"][0]
        self.assertEqual(hang["cause"], "POWER")
        self.assertNotIn("CHIP/BOARD", hang["details"])
        self.assertEqual(len(hang["parts"]), 8)

    def test_the_final_verdict_counts_power_and_every_tray_is_judged(self):
        _, lines = weekly([stage_end()])
        text = "\n".join(lines)
        self.assertIn("F01", text)
        self.assertNotIn("F34", text)
        self.assertNotIn("software or fabric", text)
        self.assertNotIn("INCOMPLETE", text)
        self.assertNotIn("HSC not read", text)
        self.assertIn("(POWER 2)", text)  # the tray's own FAIL and the hang it explains
        self.assertTrue(any(ln.startswith("  Repair") and "UBB2" in ln for ln in lines), lines)

    def test_clean_trays_pass_from_the_stage_end_reads(self):
        report, _ = weekly([stage_end()])
        passes = [c for c in tray_power(report) if c["status"] == PASS]
        self.assertEqual(len(passes), 1)
        self.assertTrue(passes[0]["details"].startswith("UBB1, UBB3, UBB4: end read skipped"), passes[0]["details"])
        self.assertFalse([c for c in tray_power(report) if c["status"] == SKIP])

    def test_trip_in_another_step_does_not_explain_the_hang(self):
        report, _ = weekly([stage_end(step="part_qb")])
        hang = report["phases"]["busbar"]["checks"][0]
        self.assertEqual(hang["cause"], "")
        self.assertIn("CHIP/BOARD", hang["details"])
        self.assertEqual(
            [c["cause"] for c in tray_power(report) if c["status"] == FAIL], ["POWER"], "the tray's own FAIL stays"
        )

    def test_no_latch_leaves_the_hang_unexplained_and_every_tray_clean(self):
        report, lines = weekly([stage_end(trips={})])
        self.assertEqual([c["status"] for c in tray_power(report)], [PASS])
        self.assertEqual(report["phases"]["busbar"]["checks"][0]["cause"], "")
        self.assertNotIn("INCOMPLETE (HSC not read)", "\n".join(lines))

    def test_a_trip_outside_any_part_explains_a_hang_in_the_stage(self):
        report, _ = weekly([stage_end(step="busbar")])  # the stage name, as _stage_end records a trip with no part
        self.assertEqual(report["phases"]["busbar"]["checks"][0]["cause"], "POWER")

    def test_comm_fault_is_a_warn_naming_the_hsc(self):
        rec = stage_end(trips={}, unread={"1:0x40": "no answer (comm fault CML set)"})
        report, lines = weekly([rec])
        warn = [c for c in tray_power(report) if c["status"] == WARN]
        self.assertEqual(len(warn), 1)
        self.assertIn(
            f"UBB1: HSC 0x40 {HSC_UNREAD} (no answer (comm fault CML set) at the last stage end)", warn[0]["details"]
        )
        self.assertTrue(warn[0]["parts"])

    def test_one_trays_comm_fault_leaves_another_trays_lost_chips_classified(self):
        rec = stage_end(trips={}, unread={"1:0x40": "no answer (comm fault CML set)"})
        power = Phase(name="tray_power")
        causes = sensors.check_tray_power(power, _Skipped(), None, "", [rec])
        lost = Phase(name="pcie")
        lost.add(Check(name=LOST[0], status=FAIL, details="8 chips missing", parts=sensors.tray_parts(3), ip="pcie"))
        report = {"phases": {}}
        for p in (power, lost):
            p.rollup()
            report["phases"][p.name] = asdict(p)
        attribute_causes(report, causes)
        self.assertEqual(report["phases"]["pcie"]["checks"][0]["cause"], "PCIE/LINK")

    def test_no_stage_end_read_stays_not_read(self):
        report, lines = weekly([])
        power = tray_power(report)
        self.assertEqual([(c["status"], c["parts"]) for c in power], [(SKIP, [])])
        self.assertIn("INCOMPLETE", "\n".join(lines))

    def test_hang_without_a_step_is_left_alone(self):
        report, _ = weekly([stage_end()], hang_data={"load": "part"})
        self.assertEqual(report["phases"]["busbar"]["checks"][0]["cause"], "")


if __name__ == "__main__":
    unittest.main()
