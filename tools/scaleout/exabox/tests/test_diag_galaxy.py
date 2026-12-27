#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The Galaxy chip checks without hardware: a chip is named by BDF/tray/ASIC, the
chip recount after a reset names the missing ones, the thermal and telemetry
checks ignore garbage readings, the AER diff counts the errors over a run, and the
board revision is read from the board ids."""

from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))

from diag import resets  # noqa: E402
from diag.aer import AerWindow, aer_check, aer_new, read_aer_totals  # noqa: E402
from diag.galaxy import (  # noqa: E402
    BOARD_ID_PREFIX_REVAB,
    BOARD_ID_PREFIX_REVC,
    BOARD_ID_PREFIX_UBB_REV4,
    TRAY_TO_UBB_NIBBLE,
    expected_bdf,
    format_bdf,
)
from diag.model import FAIL, PASS, SKIP, WARN, Phase  # noqa: E402
from diag.naming import chip  # noqa: E402
from diag.qsfp import qsfp_rev_crosscheck  # noqa: E402
from diag.snapshot_checks import _thermal_and_telemetry, validate_snapshot  # noqa: E402
from diag.verdict import verdict_lines  # noqa: E402


def all_bdfs():
    return [expected_bdf(t, a) for t in sorted(TRAY_TO_UBB_NIBBLE) for a in range(1, 9)]


def _dev(bdf, **telemetry):
    return {"board_info": {"bus_id": bdf}, "telemetry": telemetry, "limits": {"thm_limit": "100"}}


def _good(bdf):
    return _dev(bdf, asic_temperature="45.0", power="120.0", current="90.0", voltage="0.75")


def _checks(devs):
    phase = Phase(name="snapshot")
    _thermal_and_telemetry(devs, phase)
    return {c.name: c for c in phase.checks}


class TestNaming(unittest.TestCase):
    def test_bdf_to_tray_and_asic(self):
        self.assertEqual(chip("0000:02:00.0"), {"bdf": "0000:02:00.0", "tray": 1, "asic": 2})
        self.assertEqual(chip("0000:c8:00.0"), {"bdf": "0000:c8:00.0", "tray": 3, "asic": 8})
        self.assertEqual(chip("0000:41:00.0")["tray"], 2)
        self.assertEqual(chip("0000:81:00.0")["tray"], 4)

    def test_off_map_bdf_has_no_tray(self):
        self.assertEqual(chip("0000:ff:00.0"), {"bdf": "0000:ff:00.0", "tray": None, "asic": None})


class TestRecount(unittest.TestCase):
    def test_all_back(self):
        c = resets.recount_check("recount_1", all_bdfs())
        self.assertEqual(c.status, PASS)
        self.assertEqual((c.data["actual"], c.data["missing"]), (32, []))

    def test_missing_chips_named(self):
        bdfs = [b for b in all_bdfs() if b not in ("0000:c3:00.0", "0000:84:00.0")]
        c = resets.recount_check("recount_1", bdfs)
        self.assertEqual(c.status, FAIL)
        self.assertEqual(c.data["actual"], 30)
        self.assertEqual(
            sorted(c.data["missing"], key=lambda m: m["bdf"]),
            [{"bdf": "0000:84:00.0", "tray": 4, "asic": 4}, {"bdf": "0000:c3:00.0", "tray": 3, "asic": 3}],
        )
        self.assertIn("0000:c3:00.0 (UBB3/U3)", c.details)
        self.assertIn("0000:84:00.0 (UBB4/U4)", c.details)

    def test_lspci_failure_fails(self):
        self.assertEqual(resets.recount_check("recount_1", None).status, FAIL)


class TestThermalAndTelemetry(unittest.TestCase):
    def test_healthy_unit_passes(self):
        out = _checks([_good(b) for b in all_bdfs()])
        self.assertEqual(out["asic_thermal_precheck"].status, PASS)
        self.assertEqual(out["telemetry_ranges"].status, PASS)
        self.assertEqual(out["asic_thermal_precheck"].data["ignored"], [])

    def test_garbage_readings_are_ignored_not_judged(self):
        devs = [_good(b) for b in all_bdfs()]
        devs[0] = _dev(
            devs[0]["board_info"]["bus_id"], asic_temperature="65535", power="0", current="n/a", voltage="-1"
        )
        out = _checks(devs)
        self.assertEqual(out["telemetry_ranges"].status, PASS)
        self.assertEqual(len(out["asic_thermal_precheck"].data["ignored"]), 4)
        self.assertIn("4 implausible readings ignored", out["asic_thermal_precheck"].details)

    def test_an_ignored_temperature_warns_naming_the_chip(self):
        bdfs = all_bdfs()
        for reading in ("151.0", "65535", "n/a"):  # a real 151 C chip reads like a torn one
            devs = [_good(b) for b in bdfs]
            devs[0] = _dev(bdfs[0], asic_temperature=reading, power="120.0", current="90.0", voltage="0.75")
            c = _checks(devs)["asic_thermal_precheck"]
            self.assertEqual(c.status, WARN, reading)
            self.assertEqual(c.parts, [format_bdf(bdfs[0])])
            self.assertEqual(c.data["blamed_chips"], [chip(bdfs[0])])
            self.assertIn(f"{format_bdf(bdfs[0])} temperature reading outside 1-150", c.details)
            self.assertTrue(c.console_visible)
        # another ignored reading (power) is counted, not a WARN
        devs = [_good(b) for b in bdfs]
        devs[0] = _dev(bdfs[0], asic_temperature="45.0", power="0", current="90.0", voltage="0.75")
        self.assertEqual(_checks(devs)["asic_thermal_precheck"].status, PASS)

    def test_all_garbage_names_no_hottest_chip(self):
        out = _checks([_dev(b, asic_temperature="65535") for b in all_bdfs()])
        self.assertIsNone(out["asic_thermal_precheck"].data["hottest_chip"])
        self.assertEqual(out["asic_thermal_precheck"].status, WARN)  # every chip named, none judged

    def test_over_limit_fails_and_names_chip(self):
        devs = [_good(b) for b in all_bdfs()]
        devs[9] = _dev("0000:42:00.0", asic_temperature="101.0", power="120", current="90", voltage="0.75")
        c = _checks(devs)["asic_thermal_precheck"]
        self.assertEqual(c.status, FAIL)
        self.assertIn("0000:42:00.0 (UBB2/U2)", c.details)
        self.assertEqual(c.data["over"], ["0000:42:00.0"])
        self.assertTrue(c.console_visible)

    def test_within_20c_of_limit_warns(self):
        devs = [_good(b) for b in all_bdfs()]
        devs[0] = _dev(
            devs[0]["board_info"]["bus_id"], asic_temperature="85.0", power="120", current="90", voltage="0.75"
        )
        self.assertEqual(_checks(devs)["asic_thermal_precheck"].status, WARN)

    def test_warm_lists_every_warm_chip(self):
        devs = [_good(b) for b in all_bdfs()]
        for i in (0, 9):
            devs[i] = _dev(
                devs[i]["board_info"]["bus_id"], asic_temperature="85.0", power="120", current="90", voltage="0.75"
            )
        c = _checks(devs)["asic_thermal_precheck"]
        self.assertEqual(c.data["warm"], [all_bdfs()[0], all_bdfs()[9]])
        self.assertIn("0000:01:00.0 (UBB1/U1)", c.details)
        self.assertIn("0000:42:00.0 (UBB2/U2)", c.details)

    def test_telemetry_flags_each_reading_with_tray_and_asic(self):
        devs = [_good(b) for b in all_bdfs()]
        devs[0] = _dev("0000:01:00.0", asic_temperature="76", power="321", current="401", voltage="0.60")
        c = _checks(devs)["telemetry_ranges"]
        self.assertEqual(c.status, WARN)
        self.assertEqual(
            [(f["bdf"], f["tray"], f["asic"], f["why"]) for f in c.data["flagged"]],
            [("0000:01:00.0", 1, 1, w) for w in ("temperature", "power", "current", "vcore")],
        )


class TestBoardRev(unittest.TestCase):
    """board_rev reads one revision from the 32 board ids and gates gddr_speed and pcie_gen."""

    def snapshot(self, prefixes) -> dict:
        devs = []
        for bdf, prefix in zip(all_bdfs(), prefixes):
            board = {"bus_id": bdf, "board_id": prefix + "31831011", "dram_speed": "16G", "pcie_speed": 5}
            devs.append({"board_info": board, "smbus_telem": {}})
        snap = Phase(name="snapshot")
        rev = validate_snapshot({"device_info": devs}, snap)
        return {"rev": rev} | {c.name: c.status for c in snap.checks}

    def test_a_galaxy_of_0x474_boards_is_ubb_rev4(self):
        got = self.snapshot([BOARD_ID_PREFIX_UBB_REV4] * 32)
        self.assertEqual(
            (got["rev"], got["board_rev"], got["gddr_speed"], got["pcie_gen"]), ("UBB-rev4", PASS, PASS, PASS)
        )

    def snapshot_checks_by_name(self, prefixes) -> dict:
        devs = [
            {"board_info": {"bus_id": b, "board_id": p + "31831011", "dram_speed": "16G", "pcie_speed": 5}}
            for b, p in zip(all_bdfs(), prefixes)
        ]
        snap = Phase(name="snapshot")
        validate_snapshot({"device_info": devs}, snap)
        return {c.name: c for c in snap.checks}

    def test_a_galaxy_of_0x473_boards_is_revc(self):
        got = self.snapshot([BOARD_ID_PREFIX_REVC] * 32)
        self.assertEqual((got["rev"], got["board_rev"], got["gddr_speed"], got["pcie_gen"]), ("RevC", PASS, PASS, PASS))

    def test_mixed_0x473_and_0x474_boards_pass(self):
        got = self.snapshot([BOARD_ID_PREFIX_REVC] * 8 + [BOARD_ID_PREFIX_UBB_REV4] * 24)
        self.assertEqual(
            (got["rev"], got["board_rev"], got["gddr_speed"], got["pcie_gen"]),
            ("RevC + UBB-rev4", PASS, PASS, PASS),
        )

    def test_mixed_galaxy_names_both_prefixes_and_counts(self):
        c = self.snapshot_checks_by_name([BOARD_ID_PREFIX_REVC] * 8 + [BOARD_ID_PREFIX_UBB_REV4] * 24)["board_rev"]
        self.assertIn("RevC 8/32 chips, board_id prefix 00000473", c.details)
        self.assertIn("UBB-rev4 24/32 chips, board_id prefix 00000474", c.details)

    def test_mixed_galaxy_still_judges_gddr_speed(self):
        devs = [
            {"board_info": {"bus_id": b, "board_id": p + "31831011", "dram_speed": "16G", "pcie_speed": 5}}
            for b, p in zip(all_bdfs(), [BOARD_ID_PREFIX_REVC] * 8 + [BOARD_ID_PREFIX_UBB_REV4] * 24)
        ]
        devs[3]["board_info"]["dram_speed"] = "14G"
        snap = Phase(name="snapshot")
        validate_snapshot({"device_info": devs}, snap)
        self.assertEqual({c.name: c.status for c in snap.checks}["gddr_speed"], FAIL)

    def test_revisions_that_expect_different_values_fail(self):
        got = self.snapshot([BOARD_ID_PREFIX_REVAB] * 8 + [BOARD_ID_PREFIX_REVC] * 24)
        self.assertEqual((got["rev"], got["board_rev"], got["gddr_speed"], got["pcie_gen"]), (None, FAIL, SKIP, SKIP))

    def test_an_unknown_future_prefix_warns_with_its_raw_value(self):
        checks = self.snapshot_checks_by_name(["00000475"] * 32)
        c = checks["board_rev"]
        self.assertEqual(c.status, WARN)
        self.assertIn("00000475", c.details)
        self.assertIn("newer than the revision table", c.details)
        self.assertIn("board_id 0000047531831011", c.details)
        self.assertEqual((checks["gddr_speed"].status, checks["pcie_gen"].status), (SKIP, SKIP))

    def test_an_unknown_prefix_beside_a_known_one_warns_and_skips(self):
        got = self.snapshot([BOARD_ID_PREFIX_REVC] * 24 + ["00000475"] * 8)
        self.assertEqual((got["rev"], got["board_rev"], got["gddr_speed"], got["pcie_gen"]), (None, WARN, SKIP, SKIP))

    def test_a_newer_ubb_prefix_beside_rev_ab_fails(self):
        checks = self.snapshot_checks_by_name([BOARD_ID_PREFIX_REVAB] * 8 + ["00000475"] * 24)
        self.assertEqual(checks["board_rev"].status, FAIL)
        self.assertIn("RevA/B beside a UBB revision newer than the table", checks["board_rev"].details)
        self.assertEqual((checks["gddr_speed"].status, checks["pcie_gen"].status), (SKIP, SKIP))

    def test_a_prefix_that_is_not_a_ubb_revision_fails(self):
        for prefix in ("00000000", "00000373", "ffffffff"):
            got = self.snapshot([BOARD_ID_PREFIX_REVC] * 31 + [prefix])
            self.assertEqual(
                (got["rev"], got["board_rev"], got["gddr_speed"], got["pcie_gen"]), (None, FAIL, SKIP, SKIP), prefix
            )
        checks = self.snapshot_checks_by_name([BOARD_ID_PREFIX_REVC] * 31 + ["00000373"])
        self.assertIn("board_id prefix not in the revision table: ['00000373']", checks["board_rev"].details)

    def test_a_chip_with_no_board_id_fails(self):
        devs = [
            {"board_info": {"bus_id": b, "board_id": BOARD_ID_PREFIX_REVC + "31831011", "dram_speed": "16G"}}
            for b in all_bdfs()
        ]
        devs[5]["board_info"]["board_id"] = ""
        snap = Phase(name="snapshot")
        rev = validate_snapshot({"device_info": devs}, snap)
        self.assertEqual((rev, {c.name: c.status for c in snap.checks}["board_rev"]), (None, FAIL))


class TestQsfpRevCrosscheck(unittest.TestCase):
    def crosscheck(self, detected, dump_rev):
        from diag.model import Check

        dump = Check(name="qsfp_board_rev", status=PASS, details="", data={"rev": dump_rev})
        return qsfp_rev_crosscheck([dump], detected, gating=True).status

    def test_a_mixed_galaxy_agrees_with_a_rev_c_dump(self):
        self.assertEqual(self.crosscheck("RevC + UBB-rev4", "BH_GALAXY_REV_C"), PASS)

    def test_a_mixed_galaxy_disagrees_with_a_rev_ab_dump(self):
        self.assertEqual(self.crosscheck("RevC + UBB-rev4", "BH_GALAXY_REV_AB"), FAIL)


class TestAer(unittest.TestCase):
    def _sysfs(self, root: Path, bdf: str, vendor="0x1e52", **counts):
        d = root / bdf
        d.mkdir()
        (d / "vendor").write_text(vendor + "\n")
        for kind, fname in (
            ("corr", "aer_dev_correctable"),
            ("nonfatal", "aer_dev_nonfatal"),
            ("fatal", "aer_dev_fatal"),
        ):
            if kind in counts:
                (d / fname).write_text(f"RxErr 0\nTOTAL_ERR_{kind.upper()} {counts[kind]}\n")

    def test_read_aer_only_tenstorrent_chips(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self._sysfs(root, "0000:02:00.0", corr=3, nonfatal=0, fatal=1)
            self._sysfs(root, "0000:05:00.0", vendor="0x8086", corr=9)
            self.assertEqual(
                read_aer_totals(root), {"0000:02:00.0": {"corr": 3, "rxerr": 0, "nonfatal": 0, "fatal": 1}}
            )

    def test_unreadable_counter_is_left_out(self):
        with tempfile.TemporaryDirectory() as t:
            self._sysfs(Path(t), "0000:02:00.0", corr=3)
            self.assertEqual(read_aer_totals(Path(t)), {"0000:02:00.0": {"corr": 3, "rxerr": 0}})

    def test_no_change_passes(self):
        a = {"0000:02:00.0": {"corr": 5, "nonfatal": 0, "fatal": 0}}
        self.assertEqual(aer_check(aer_new(a, a), 1.0).status, PASS)

    def test_uncorrectable_fails_with_tray_and_asic(self):
        before = {"0000:c2:00.0": {"corr": 0, "nonfatal": 0, "fatal": 0}}
        after = {"0000:c2:00.0": {"corr": 0, "nonfatal": 1, "fatal": 0}}
        c = aer_check(aer_new(before, after), 0.01)
        self.assertEqual(c.status, FAIL)
        self.assertEqual(c.data["flagged"], [{"bdf": "0000:c2:00.0", "tray": 3, "asic": 2, "nonfatal": 1}])

    def test_correctable_needs_both_thresholds(self):
        before = {"0000:02:00.0": {"corr": 0}}
        self.assertEqual(
            aer_check(aer_new(before, {"0000:02:00.0": {"corr": 1}}), 0.1).status, PASS
        )  # under the minimum
        self.assertEqual(
            aer_check(aer_new(before, {"0000:02:00.0": {"corr": 5}}), 1.0).status, PASS
        )  # under 6 per hour
        self.assertEqual(aer_check(aer_new(before, {"0000:02:00.0": {"corr": 6}}), 1.0).status, WARN)
        self.assertEqual(aer_check(aer_new(before, {"0000:02:00.0": {"corr": 2}}), 0.1).status, WARN)

    def test_a_chip_that_reappears_has_its_errors_counted(self):
        c = aer_check(aer_new({}, {"0000:02:00.0": {"nonfatal": 4, "corr": 0}}), 1.0)
        self.assertEqual(c.status, FAIL)
        self.assertEqual(c.data["flagged"], [{**chip("0000:02:00.0"), "nonfatal": 4}])

    def _window(self, *nonfatal):
        """An AerWindow over reads of one chip's full set of counters, nonfatal taking the given values in turn."""
        reads = iter([{"0000:02:00.0": {"corr": 0, "nonfatal": n, "fatal": 0}} for n in nonfatal])
        return AerWindow(lambda: next(reads))

    def test_a_reset_restarts_the_counts_and_the_window_keeps_what_came_before(self):
        w = self._window(5, 6, 0, 2)  # opens; marked before a reset; as the reset left it; the end
        w.mark()
        w.rebase()
        self.assertEqual(w.new, {"0000:02:00.0": {"nonfatal": 1}})
        c = w.check()
        self.assertEqual(w.new, {"0000:02:00.0": {"nonfatal": 3}})
        self.assertEqual(c.status, FAIL)

    def test_errors_after_a_reset_count_even_when_they_reach_the_old_total(self):
        for end, total in ((6, 7), (9, 10)):
            with self.subTest(end=end):
                w = self._window(5, 6, 0, end)
                w.mark()
                w.rebase()
                self.assertEqual((w.check().status, w.new["0000:02:00.0"]["nonfatal"]), (FAIL, total))

    def test_a_reset_that_keeps_the_counts_does_not_count_them_twice(self):
        w = self._window(5, 6, 6, 8)
        w.mark()
        w.rebase()
        w.check()
        self.assertEqual(w.new, {"0000:02:00.0": {"nonfatal": 3}})

    def test_no_counter_readable_is_skip_not_pass(self):
        for read in ({}, {"0000:02:00.0": {}}):
            with self.subTest(read=read):
                c = AerWindow(lambda: read).check()
                self.assertEqual(c.status, SKIP)
                self.assertIn("no PCIe AER counter readable", c.details)

    def test_counters_not_read_warn_and_are_named(self):
        full = {"corr": 0, "nonfatal": 0, "fatal": 0}
        reads = iter(
            [
                {"0000:02:00.0": full, "0000:03:00.0": {"corr": 0}},
                {"0000:02:00.0": full, "0000:03:00.0": {"corr": 0}},
            ]
        )
        c = AerWindow(lambda: next(reads)).check()
        self.assertEqual(c.status, WARN)
        self.assertIn("0000:03:00.0: nonfatal, fatal not read", c.details)
        self.assertEqual(c.data["missing"], [{**chip("0000:03:00.0"), "counters": ["nonfatal", "fatal"]}])

    def test_a_chip_gone_at_the_end_has_its_counters_not_read(self):
        full = {"corr": 0, "nonfatal": 0, "fatal": 0}
        reads = iter([{"0000:02:00.0": full, "0000:03:00.0": full}, {"0000:02:00.0": full}])
        c = AerWindow(lambda: next(reads)).check()
        self.assertEqual(c.status, WARN)
        self.assertEqual([m["bdf"] for m in c.data["missing"]], ["0000:03:00.0"])

    def test_uncorrectable_errors_still_fail_with_counters_missing(self):
        self.assertEqual(aer_check({"0000:02:00.0": {"fatal": 1}}, 1.0, 2, {"0000:03:00.0": ["corr"]}).status, FAIL)

    BDF = "0000:c7:00.0"  # tray 3

    def _run(self, *windows, rxerr=True):
        """aer_check over *windows* of ``(minutes, new correctable errors)`` on one chip, all receiver errors or none."""
        ws = [(m / 60, {self.BDF: {"corr": n, "rxerr": n if rxerr else 0}} if n else {}) for m, n in windows]
        new = {self.BDF: {"corr": sum(n for _, n in windows), "rxerr": sum(n for _, n in windows) if rxerr else 0}}
        return aer_check(new, sum(m for m, _ in windows) / 60, 32, windows=ws)

    def test_a_steady_rate_over_the_whole_run_fails_with_the_pcie_repair_line(self):
        # 17.1/h over a 31.6 min run is 9 receiver errors, however the resets split the run.
        for windows in (
            ((31.6, 9),),
            ((10.5, 3), (10.5, 3), (10.6, 3)),
            ((10.5, 5), (10.5, 2), (10.6, 2)),
            ((18.0, 7), (13.6, 2)),
            ((25.0, 7), (6.6, 0)),
        ):
            with self.subTest(windows=windows):
                c = self._run(*windows)
                self.assertEqual(c.status, FAIL)
                self.assertIn("not a one-off burst", c.details)
                self.assertEqual(list(c.data["repeated"]), [self.BDF])
                p = Phase(name="pcie_aer")
                p.add(c)
                p.rollup()
                lines = verdict_lines({"phases": {"pcie_aer": asdict(p)}})
                fault = next(x for x in lines if x.startswith("Fault 1:"))
                self.assertIn(f"{self.BDF} (UBB3/U7)", fault)
                self.assertIn("  Repair: reseat the CC connection to UBB3", lines[lines.index(fault) + 1])

    def test_over_the_rate_in_two_windows_fails_whatever_the_errors(self):
        self.assertEqual(self._run((10, 4), (10, 0), (10, 3), rxerr=False).status, FAIL)

    def test_a_one_off_burst_then_quiet_warns(self):
        for rxerr in (True, False):
            with self.subTest(rxerr=rxerr):
                c = self._run((5, 10), (26.6, 0), rxerr=rxerr)
                self.assertEqual(c.status, WARN)
                self.assertEqual(c.data["repeated"], {})

    def test_three_receiver_errors_in_one_long_window_warn(self):
        for windows in (((28, 3), (2, 0)), ((20, 3),)):
            with self.subTest(windows=windows):
                c = self._run(*windows)
                self.assertEqual(c.status, WARN)
                self.assertEqual(c.data["repeated"], {})

    def test_a_burst_then_too_few_to_keep_the_rate_warns(self):
        self.assertEqual(self._run((10, 8), (21.6, 1)).status, WARN)

    def test_a_window_needs_repeat_min_errors_to_count(self):
        self.assertEqual(self._run((6, 2), (6, 2), rxerr=False).status, WARN)

    def test_a_steady_rate_of_other_correctable_errors_in_one_window_warns(self):
        self.assertEqual(self._run((31.6, 9), rxerr=False).status, WARN)

    def test_the_window_keeps_a_window_per_reset(self):
        reads = iter([{self.BDF: {"corr": n, "rxerr": n}} for n in (0, 3, 0, 3)])
        w = AerWindow(lambda: next(reads))
        w.mark()
        w.rebase()
        c = w.check()
        self.assertEqual([d for _, d in w.windows], [{self.BDF: {"corr": 3, "rxerr": 3}}] * 2)
        self.assertEqual(c.status, FAIL)


if __name__ == "__main__":
    unittest.main()
