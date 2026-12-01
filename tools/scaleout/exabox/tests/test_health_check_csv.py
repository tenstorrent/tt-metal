#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""analyze_health_check_results.py rows: a test that ran no cases is not
executed, the hottest ASIC temperature reaches runs.csv, and a WARN/FAIL row
names its cause class and the chips at fault."""

from __future__ import annotations

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(SUITE_DIR / "test_infrastructure"))

import analyze_health_check_results as A  # noqa: E402
from diag.galaxy import BOARD_ID_PREFIX_REVC, ETH_EXAMAX_BY_ASIC, ETH_INTERNAL_BY_ASIC, expected_bdf  # noqa: E402
from diag.model import FAIL, PASS, WARN, Check, Phase  # noqa: E402
from diag.snapshot_checks import validate_snapshot  # noqa: E402
from utils.health_check_models import CheckRecord  # noqa: E402

BDFS = [expected_bdf(t, a) for t in range(1, 5) for a in range(1, 9)]
HOST = "galaxy-host-01"


def _analyze(*phases: Phase) -> tuple[dict, dict]:
    for p in phases:
        p.rollup()
    report = {"tier": "weekly", "host": HOST, "phases": {p.name: asdict(p) for p in phases}}
    meta = A.machine_meta(report, HOST, "1", "", A.now_iso())
    rows = A.checks_rows(report, meta)
    return {r["check_name"]: r for r in rows}, A.runs_row(report, meta, rows)


class TestTestsPhaseRows(unittest.TestCase):
    def setUp(self):
        tests = Phase(name="tests")
        tests.add(Check(name="eth_link_up", status=PASS, details="filter=f rc=0 dur=1s passed=1 failed=0 skipped=0"))
        tests.add(Check(name="gddr_full", status=FAIL, details="filter=f rc=0 dur=1s passed=0 failed=0 skipped=0"))
        tests.add(Check(name="deployment_binary_present", status=FAIL, details="none found"))
        tests.add(Check(name="busbar_qb", status=PASS, details="qb 5 s", ip="asic"))
        tests.add(
            Check(
                name="busbar_mix",
                status=FAIL,
                details=f"NUMERIC FAIL {'x' * 150} 0000:41:00.0",
                ip="asic",
            )
        )
        tests.add(Check(name="links_pair", status=PASS, ip="eth", details="96 linked pairs, 5 rounds"))
        tests.add(Check(name="links_sweep", status=PASS, ip="eth", details="no sweep: no fault"))
        tests.add(Check(name="tray_power", status=PASS, ip="board", details="4 trays clean"))
        tests.add(Check(name="pcie_enum_count", status=PASS, ip="pcie", details="32/32 chips enumerated"))
        self.rows, self.run = _analyze(tests)

    def test_a_test_that_ran_no_cases_is_still_not_executed(self):
        for name in ("gddr_full", "deployment_binary_present"):
            self.assertEqual((self.rows[name]["executed"], self.rows[name]["is_covered"]), (0, 0), name)

    def test_bus_bar_steps_that_ran_are_executed_stress_tests(self):
        for name, status in (("busbar_qb", "PASS"), ("busbar_mix", "FAIL")):
            r = self.rows[name]
            self.assertEqual(
                (r["category"], r["status"], r["executed"], r["is_covered"]), ("stress_test", status, 1, 1)
            )

    def test_the_checks_around_the_tests_keep_their_own_category(self):
        got = {n: self.rows[n]["category"] for n in ("tray_power", "pcie_enum_count")}
        self.assertEqual(got, {"tray_power": "board", "pcie_enum_count": "pcie"})
        self.assertEqual(self.rows["pcie_enum_count"]["executed"], 1)

    def test_links_checks_are_eth(self):
        self.assertEqual({self.rows[n]["category"] for n in ("links_pair", "links_sweep")}, {"eth"})

    def test_a_failed_step_keeps_the_chip_it_names(self):
        self.assertIn("0000:41:00.0", self.rows["busbar_mix"]["details_short"])

    def test_a_chip_lost_under_the_load_is_a_pcie_failure(self):
        tests = Phase(name="tests")
        tests.add(Check(name="eth_link_up", status=PASS, details="filter=f rc=0 dur=1s passed=1 failed=0 skipped=0"))
        tests.add(Check(name="pcie_enum_count", status=FAIL, ip="pcie", details="31/32 chips enumerated"))
        self.assertEqual(_analyze(tests)[1]["top_fail_category"], "pcie")


def _device(tray: int, asic: int, gen: int = 5) -> dict:
    board = {"bus_id": expected_bdf(tray, asic), "board_id": BOARD_ID_PREFIX_REVC + "0000", "dram_status": True}
    board |= {"dram_speed": "16G", "pcie_width": "8" if asic == 6 else "1", "pcie_speed": gen}
    telem = {"ENABLED_GDDR": "0xff", "HARVESTING_STATE": "0x0", "ASIC_LOCATION": hex(asic), "DDR_STATUS": "0x55555555"}
    return {"board_info": board, "smbus_telem": telem}


class TestEthLinksUp(unittest.TestCase):
    """eth_links_up judges the link-up half of ETH_LIVE_STATUS on on-host ports only."""

    def check(self, live) -> Check:
        devs = [_device(t, a) for t in range(1, 5) for a in range(1, 9)]
        for d in devs:
            d["smbus_telem"].update(ENABLED_ETH="0x3edf", ETH_LIVE_STATUS=hex(live(d)))
        snap = Phase(name="snapshot")
        validate_snapshot({"device_info": devs}, snap)
        return next(c for c in snap.checks if c.name == "eth_links_up")

    def test_links_up_with_the_heartbeats_stopped_pass(self):
        self.assertEqual(self.check(lambda d: 0x3EDF << 16).status, PASS)

    def test_a_down_on_host_port_fails_while_down_qsfp_ports_do_not(self):
        def live(d):
            asic = int(d["smbus_telem"]["ASIC_LOCATION"], 16)
            up = ETH_INTERNAL_BY_ASIC[asic] | ETH_EXAMAX_BY_ASIC[asic]
            if d["board_info"]["bus_id"] == expected_bdf(2, 1):
                up &= ~(1 << 4)
            return up << 16 | 0x3EDF

        c = self.check(live)
        self.assertEqual(c.status, FAIL)
        self.assertEqual([(f["bdf"], f["down_ports"]) for f in c.data["failures"]], [(expected_bdf(2, 1), [4])])


class TestCauseAndPart(unittest.TestCase):
    """Tray 4 gone from the bus and tray 2's U6 trained down to Gen1."""

    def test_rows_name_their_cause_and_part_and_fit_the_schema(self):
        devs = [_device(t, a, gen=1 if (t, a) == (2, 6) else 5) for t in range(1, 4) for a in range(1, 9)]
        snap = Phase(name="snapshot")
        validate_snapshot({"device_info": devs}, snap)
        rows, _ = _analyze(snap)
        lost_tray = ("FAIL", "UNKNOWN", "UBB4 (all 8 chips)")  # named once, cause unknown
        for name, want in (
            ("pcie_enum_count", lost_tray),
            ("asic_location_per_ubb", lost_tray),
            ("pcie_gen", ("WARN", "PCIE/LINK", "0000:46:00.0 (UBB2/U6)")),  # the down-trained link names its chip
            ("dram_status", ("PASS", "", "")),  # passing rows carry no cause
        ):
            with self.subTest(name):
                self.assertEqual((rows[name]["status"], rows[name]["cause"], rows[name]["part"]), want)
        for row in rows.values():
            CheckRecord.model_validate(row)


class TestMaxAsicTemp(unittest.TestCase):
    def test_from_the_thermal_check_or_none(self):
        snap = Phase(name="snapshot")
        self.assertEqual(_analyze(snap)[1]["max_asic_temp_c"], "")
        snap.add(
            Check(
                name="asic_thermal_precheck",
                status=PASS,
                ip="thermal",
                data={"hottest_chip": BDFS[0], "hottest_temp_c": 58.04, "all_temps_c": {BDFS[0]: 58.04}},
            )
        )
        self.assertEqual(_analyze(snap)[1]["max_asic_temp_c"], 58.0)


class TestThermalPrecheck(unittest.TestCase):
    """Each chip is judged against its own thm_limit; torn readings are ignored."""

    def check(self, temps: dict, limits: dict | None = None) -> Check:
        devs = [_device(t, a) for t in range(1, 5) for a in range(1, 9)]
        for d in devs:
            bdf = d["board_info"]["bus_id"]
            d["telemetry"] = {"asic_temperature": temps.get(bdf, 40.0)}
            if limits and bdf in limits:
                d["limits"] = {"thm_limit": limits[bdf]}
        snap = Phase(name="snapshot")
        validate_snapshot({"device_info": devs}, snap)
        return next(c for c in snap.checks if c.name == "asic_thermal_precheck")

    def test_cool_chips_pass(self):
        c = self.check({})
        self.assertEqual((c.status, c.parts), (PASS, []))
        self.assertEqual(c.details, "no chip within 20°C of its limit")

    def test_a_chip_is_judged_against_its_own_limit(self):
        c = self.check({BDFS[0]: 85.0, BDFS[1]: 85.0}, {BDFS[1]: 100})  # 85 is 25 below 110 but 15 below 100
        self.assertEqual(c.status, WARN)
        self.assertEqual((c.data["warm"], c.data["over"]), ([BDFS[1]], []))

    def test_at_the_limit_fails(self):
        c = self.check({BDFS[2]: 110.0, BDFS[3]: 95.0})
        self.assertEqual((c.status, c.data["over"], c.data["warm"]), (FAIL, [BDFS[2]], [BDFS[3]]))
        self.assertEqual(len(c.parts), 2)
        self.assertEqual(c.data["hottest_chip"], BDFS[2])

    def test_implausible_readings_are_ignored(self):
        c = self.check({BDFS[4]: 0.0, BDFS[5]: 4000.0})
        self.assertEqual((c.status, c.data["ignored"]), (PASS, [BDFS[4], BDFS[5]]))
        self.assertIn("2 implausible readings ignored", c.details)
        self.assertNotIn(BDFS[5], c.data["all_temps_c"])

    def test_all_readings_torn_still_writes_the_check(self):
        c = self.check({b: 0.0 for b in BDFS})
        self.assertEqual(
            (c.status, c.details, c.data["hottest_temp_c"]),
            (PASS, "no chip within 20°C of its limit; 32 implausible readings ignored", None),
        )
        snap = Phase(name="snapshot")
        snap.add(c)
        self.assertEqual(_analyze(snap)[1]["max_asic_temp_c"], "")


if __name__ == "__main__":
    unittest.main()
