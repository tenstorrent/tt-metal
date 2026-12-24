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
    def test_a_test_that_ran_no_cases_is_still_not_executed(self):
        tests = Phase(name="tests")
        tests.add(Check(name="eth_link_up", status=PASS, details="filter=f rc=0 dur=1s passed=1 failed=0 skipped=0"))
        tests.add(Check(name="gddr_full", status=FAIL, details="filter=f rc=0 dur=1s passed=0 failed=0 skipped=0"))
        tests.add(Check(name="deployment_binary_present", status=FAIL, details="none found"))
        rows, _ = _analyze(tests)
        for name in ("gddr_full", "deployment_binary_present"):
            self.assertEqual((rows[name]["executed"], rows[name]["is_covered"]), (0, 0), name)

    def test_the_detail_of_a_stage_check_is_kept_past_the_default_cut(self):
        long = "x" * 200
        phases = {
            "busbar": Check(name="busbar_qb", status=FAIL, ip="asic", details=long),
            "links": Check(name="links_pair", status=FAIL, ip="eth", details=long),
            "post_test_reset": Check(name="end_fabric", status=FAIL, ip="eth", details=long),
            "tray_power": Check(name="tray_power", status=WARN, ip="board", details=long),
            "snapshot": Check(name="pcie_enum_count", status=FAIL, ip="pcie", details=long),
        }
        built = []
        for name, check in phases.items():
            built.append(Phase(name=name))
            built[-1].add(check)
        rows, _ = _analyze(*built)
        for check in phases.values():
            self.assertEqual(len(rows[check.name]["details_short"]), 200, check.name)

    def test_every_bus_bar_check_keeps_its_detail(self):
        from diag import busbar
        from diag.busbar_plan import BUSBAR_STEPS

        steps = {s.name for m in BUSBAR_STEPS.values() for s in m}  # every step a tier can run
        names = {busbar.BUSBAR + s for s in (*steps, "part_heavy")}  # and a caller's part step
        names |= {v for k, v in vars(busbar).items() if k.startswith("BUSBAR_") and isinstance(v, str)}
        busbar_phase = Phase(name="busbar")
        for name in sorted(names):
            busbar_phase.add(Check(name=name, status=FAIL, ip="asic", details="x" * 200))
        rows, _ = _analyze(busbar_phase)
        self.assertEqual({n: len(rows[n]["details_short"]) for n in names}, dict.fromkeys(names, 200))


def _device(tray: int, asic: int, gen: int = 5) -> dict:
    board = {"bus_id": expected_bdf(tray, asic), "board_id": BOARD_ID_PREFIX_REVC + "0000", "dram_status": True}
    board |= {"dram_speed": "16G", "pcie_width": "8" if asic == 6 else "1", "pcie_speed": gen}
    telem = {"ENABLED_GDDR": "0xff", "HARVESTING_STATE": "0x0", "ASIC_LOCATION": hex(asic), "DDR_STATUS": "0x55555555"}
    return {"board_info": board, "smbus_telem": telem}


class TestEthLinksUp(unittest.TestCase):
    """eth_links_up judges the link-up half of ETH_LIVE_STATUS on on-host ports only."""

    def check(self, live, phase="snapshot_after_r1_glx_reset") -> Check:
        devs = [_device(t, a) for t in range(1, 5) for a in range(1, 9)]
        for d in devs:
            d["smbus_telem"].update(ENABLED_ETH="0x3edf", ETH_LIVE_STATUS=hex(live(d)))
        snap = Phase(name=phase)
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
        before = self.check(
            live, phase="snapshot"
        )  # the unit as found, before any reset: not trained yet looks the same
        self.assertEqual(before.status, WARN)
        self.assertIn("read before any reset", before.details)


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
        self.assertEqual((c.status, [i["bdf"] for i in c.data["ignored"]]), (WARN, [BDFS[4], BDFS[5]]))
        self.assertEqual(len(c.parts), 2)  # warned, naming both chips
        self.assertIn("2 implausible readings ignored", c.details)
        self.assertNotIn(BDFS[5], c.data["all_temps_c"])

    def test_all_readings_torn_still_writes_the_check(self):
        c = self.check({b: 0.0 for b in BDFS})
        self.assertEqual((c.status, c.data["hottest_temp_c"], len(c.parts)), (WARN, None, 32))
        self.assertTrue(c.details.endswith("32 implausible readings ignored"))
        snap = Phase(name="snapshot")
        snap.add(c)
        self.assertEqual(_analyze(snap)[1]["max_asic_temp_c"], "")


if __name__ == "__main__":
    unittest.main()
