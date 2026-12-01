#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""verdict_lines: each fault's cause and repair, evidence, the verdict and the repair line."""

from __future__ import annotations

import ast
import itertools
import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))

from diag.model import FAIL, PASS, SKIP, WARN, Check, Phase  # noqa: E402
from diag.snapshot_checks import fw_bundles  # noqa: E402
from diag import triage  # noqa: E402
from diag.triage import name_root_ports  # noqa: E402
from diag.external import normalize_external_check  # noqa: E402
from diag.sensors import TrayCause  # noqa: E402
from diag.resets import RECOUNT  # noqa: E402
from diag.verdict import NOT_DETECTED, ROWS, attribute_causes, row_of, verdict_lines  # noqa: E402

CHIP = "0000:46:00.0 (UBB2/U6)"
CHIP2 = "0000:43:00.0 (UBB3/U1)"
TRAY2 = [f"0000:4{u}:00.0 (UBB2/U{u})" for u in range(1, 9)]


def report(*phases: Phase) -> dict:
    for p in phases:
        p.rollup()
    return {"phases": {p.name: asdict(p) for p in phases}}


def phase(name: str, *checks: Check, gates: bool = True, error: str = "") -> Phase:
    p = Phase(name=name, gates=gates, error=error)
    for c in checks:
        p.add(c)
    return p


def body(lines: list[str]) -> list[str]:
    """The verdict lines without the per-tray lines (those have their own tests)."""
    return [x for x in lines if not x.startswith("Tray ")]


def check(name: str, status: str = FAIL, details: str = "bad", **kw) -> Check:
    return Check(name=name, status=status, details=details, **kw)


# Row id -> (a check that reports it, text its repair must hold).
CASES = {
    "F01": (check("tray_power", cause="POWER", parts=TRAY2), "replace UBB2's bus bar set"),
    "F02": (
        check(
            "tray_power",
            FAIL,
            "UBB2: HSC 0x40: VIN_UV_WARN set during the run",
            data={"trip": False},
            cause="POWER",
            parts=TRAY2,
        ),
        "watch UBB2's 12 V feed; if its under-voltage latch sets again",
    ),
    "F03": (check("busbar_brick_vout", WARN, "PSU1 12.00 V"), "12.24 V or 12.35 V"),
    "F04": (check("pcie_enum_count", cause="POWER", parts=[CHIP]), "fix UBB2's 12 V feed"),
    "F05": (check("pcie_enum_count", parts=TRAY2), "reseat UBB2, then replace it"),
    "F06": (check("reset_1_glx_reset", parts=[CHIP]), "lost on reset again, replace UBB2's board"),
    "F07": (check("pcie_enum_count", cause="POWER-DOWNSTREAM", parts=[CHIP]), "power-good is low"),
    "F08": (check("pcie_enum_count", parts=[CHIP]), "swap UBB2's host PCIe cable"),
    "F09": (check("pcie_aer_diff", WARN, parts=[CHIP]), "if the errors follow the tray"),
    "F10": (check("pcie_gen", WARN, "Gen4", parts=[CHIP]), "to see if the fault follows"),
    "F11": (check("pcie_read", parts=[CHIP]), "swap UBB2's host PCIe cable"),
    "F12": (check("busbar_link_fault"), "check the in-box Ethernet links"),
    "F13": (check("eth_status_links_down", details=f"{CHIP} ch4, TRACE port 2 down"), "a trace port stays"),
    "F14": (check("eth_status_links_down", details=f"{CHIP} ch8, QSFP-DD port 5 down"), "QSFP-DD cable on those"),
    "F15": (
        Check(
            name="end_fabric",
            status=FAIL,
            details="exit 1: MESH 4x8 open_mesh_device 4x8: RuntimeError: Device 13: Timed out while waiting for active ethernet core virtual core (0,0) to become active again",
            data={"core_open_timeout": True},
            ip="eth",
            parts=[CHIP],
        ),
        "QSFP-DD cable of the peer",
        Check(
            name="eth_status_links_down",
            status=FAIL,
            details=f"{CHIP} ch4, QSFP-DD port 5 down",
            data={"findings": [{"status": FAIL, "text": f"{CHIP} ch4, QSFP-DD port 5 down"}]},
            parts=[CHIP],
        ),
    ),
    "F16": (check("end_fabric", details="fabric open hung: no exit in 370 s, killed"), "end_fabric.log"),
    "F18": (check("busbar_numeric", data={"vdd_min_mv": {CHIP: 760}}, parts=[CHIP]), "board"),
    "F19": (check("didt_matmul_galaxy_after_reset", parts=[CHIP]), "vdd_min to 760 mV"),
    "F20": (check("busbar_numeric", data={"aiclk_mhz": {CHIP: 1350}, "vdd_min_mv": {CHIP: 700}}), "vdd_min to 760 mV"),
    "F21": (check("gddr_act_c3", parts=[CHIP]), "replace UBB2's board"),
    "F22": (check("gddr_dbi_fw", WARN, "FW bundle 19.16.0.0 is older than 19.17.1"), "flash firmware 19.17.1"),
    "F24": (check("busbar_hang", parts=[CHIP]), "if that chip hangs again, replace UBB2's board"),
    "F25": (check("busbar_reboot", cause="POWER"), "PSUs and power feed"),
    "F26": (check("busbar_quiet_clock", WARN, parts=[CHIP]), "same firmware bundle"),
    "F27": (check("asic_thermal_precheck", WARN, "hot", parts=[CHIP]), "UBB2's fans and airflow"),
    "F28": (check("psu_ac_lost", WARN, cause="POWER"), "AC feed and cord of the PSU"),
    "F29": (check("noc_integrity_after_reset", parts=[CHIP]), "replace UBB2's board"),
    "F30": (check("eth_bandwidth", parts=[CHIP]), "cable on the slow link"),
    "F31": (check("eth_data_integrity", parts=[CHIP]), "cable on the corrupting link"),
    "F32": (check("busbar_hsc_poll", WARN, "3 poll gap(s)"), "BMC's load and its I2C bus"),
    "F34": (check("busbar_hang"), "capture the hung state of every chip before any reset"),
    "F33": (check("sel_thermal_trip", WARN, "1 SEL temperature trip(s)"), "fans and airflow of the part the SEL names"),
}


def _emitted(sources: list[str]) -> set[str]:
    """Strings the stages use and the str constants they read; a module-level definition alone does not count."""
    consts, found, read = {}, set(), set()
    for tree in map(ast.parse, sources):
        skip = set()
        for a in tree.body:  # A = "x", A = B = "x", A, B = "x", "y" and A: str = "x"
            if not isinstance(a, (ast.Assign, ast.AnnAssign)) or a.value is None:
                continue
            for t in a.targets if isinstance(a, ast.Assign) else [a.target]:
                tuples = isinstance(t, ast.Tuple) and isinstance(a.value, ast.Tuple)
                for n, v in zip(t.elts, a.value.elts) if tuples else [(t, a.value)]:
                    if isinstance(n, ast.Name) and isinstance(v, ast.Constant) and type(v.value) is str:
                        consts[n.id] = v.value
                        skip.add(id(v))
        for n in ast.walk(tree):
            if type(getattr(n, "value", 0)) is str and isinstance(n, ast.Constant) and id(n) not in skip:
                found.add(n.value)
            if isinstance(getattr(n, "ctx", None), ast.Load):
                read.add(getattr(n, "id", getattr(n, "attr", "")))
    return found | {v for k, v in consts.items() if k in read}


class TestRows(unittest.TestCase):
    def test_every_row_has_a_case(self):
        self.assertEqual(set(CASES), set(ROWS))

    def test_each_row_prints_its_fault_cause_and_repair(self):
        for rid, (c, repair, *more) in CASES.items():
            with self.subTest(rid):
                lines = body(verdict_lines(report(phase("p", c, *more))))
                lines = lines[next(i for i, x in enumerate(lines) if f" {rid} " in x) :]
                lines = lines[:1] + list(itertools.takewhile(lambda x: not x.startswith("Fault "), lines[1:]))
                self.assertRegex(lines[0], rf"^Fault \d+: {c.status} {rid} {ROWS[rid].fault}: ")
                cause = c.cause or ROWS[rid].cause
                expected = ([f"  Cause: {cause}"] if cause else []) + (
                    [f"  What: {ROWS[rid].why}"] if ROWS[rid].why else []
                )
                stop = next(i for i, l in enumerate(lines) if l.startswith("  Repair"))
                self.assertEqual(lines[1:stop], expected)
                self.assertEqual(len([l for l in lines if l.startswith("  Repair")]), 1)
                self.assertIn(repair, next(l for l in lines if l.startswith("  Repair")))
                do = next(l for l in lines if l.startswith("  Repair"))
                if rid in ("F04", "F05", "F06", "F08"):  # a lost chip is reset and recounted before any repair
                    self.assertIn("tt-smi -glx_reset and recount", do)
                if rid == "F02":  # a latch alone is watched, not reset
                    self.assertNotIn("glx_reset", do)

    def test_every_row_check_has_an_emitter(self):
        """A row's check must be emitted: an exact name, or for "x*" a name starting with x."""
        mods = [*sorted((SUITE_DIR / "diag").glob("*.py")), SUITE_DIR / "diag_runner.py"]
        found = _emitted([m.read_text() for m in mods if m.name != "verdict.py"])
        for rid, row in ROWS.items():
            for name in row.checks:
                with self.subTest(rid=rid, check=name):
                    if name.endswith("*"):
                        self.assertTrue(any(s.startswith(name[:-1]) for s in found))
                    else:
                        self.assertIn(name, found)

    def test_every_fault_id_is_a_row_or_listed_as_not_detected(self):
        self.assertEqual({f"F{i:02}" for i in range(1, 35)} - ROWS.keys(), NOT_DETECTED.keys())
        doc = (SUITE_DIR / "HEALTH_CHECK.md").read_text()
        listed = doc[doc.index("Not detected yet, so no row:") :].split("\n\n")[0]
        for rid in NOT_DETECTED:
            self.assertIn(f"{rid} (", listed)

    def test_a_definition_alone_is_not_an_emit(self):
        for src, want in {
            'A = "x"\nB = C = "y"\nD, E = "z", "w"\nF: str = "v"': set(),
            'A = "x"\nD, E = "z", "w"\nF: str = "v"\nf(A, E, name=F)': {"x", "w", "v"},
            'f("x")': {"x"},
        }.items():
            with self.subTest(src):
                self.assertEqual(_emitted([src]), want)


class TestVerdict(unittest.TestCase):
    def test_pass(self):
        lines = verdict_lines(report(phase("snapshot", check("pcie_enum_count", PASS, "32/32"))))
        self.assertEqual(lines[-2:], ["Final verdict: PASS", "Repair recommendation: none"])
        self.assertEqual(lines[:-2], [f"Tray {t}: PASS" for t in (1, 2, 3, 4)])

    def test_missing_chip_is_one_fault_across_snapshots(self):
        lost = check("pcie_enum_count", details="31/32", ip="pcie", parts=[CHIP])
        lines = body(
            verdict_lines(
                report(
                    phase("snapshot", lost), phase("snapshot_after_r1", lost), phase("tests", check("gddr_full", SKIP))
                )
            )
        )
        self.assertEqual(
            lines[0],
            f"Fault 1: FAIL F08 chip missing: PCIe link never trains: pcie_enum_count: 31/32 | {CHIP}"
            " | dropped 2 times | stage snapshot, snapshot_after_r1",
        )
        repair = next(l for l in lines if l.startswith("  Repair"))
        self.assertTrue(repair.startswith("  Repair: tt-smi -glx_reset and recount; "), repair)
        # The What line (B5) now sits between Cause and Repair: lines[2] is the What, [3] the Repair.
        self.assertEqual(lines[4], "Family PCIe: 1 fault(s)")
        self.assertEqual(
            lines[5:],
            ["Final verdict: FAIL: 1 fault(s) (PCIE/LINK 1)", f"Repair recommendation: Fault 1: {lines[3][10:]}"],
        )

    def test_links_stage_checks_land_on_their_rows(self):
        def lines(name, ip, details="link a <-> b"):
            check = Check(name=name, status=FAIL, details=details, ip=ip, parts=[CHIP])
            return "\n".join(verdict_lines(report(phase("tests", check))))

        self.assertIn("cable on the slow link", lines("eth_bandwidth", "eth", "QSFP-DD port 3"))
        self.assertIn("cable on the corrupting link", lines("eth_data_integrity_after_reset", "eth", "TRACE port 7"))
        self.assertIn("FAIL F11 ", lines("pcie_read", "pcie"))
        self.assertIn("FAIL F29 ", lines("noc_integrity", "asic"))

    def test_non_gating_phases_are_evidence_only(self):
        lines = body(
            verdict_lines(
                report(
                    phase("snapshot", check("pcie_enum_count", PASS, "32/32")),
                    phase("captures", check("kernel_events", WARN, "AER on 46:00.0"), gates=False),
                    phase("sys_triage", check("sys_triage", WARN, "1 section"), gates=False),
                )
            )
        )
        self.assertEqual(
            lines, ["Evidence: kernel_events: AER on 46:00.0", "Final verdict: PASS", "Repair recommendation: none"]
        )

    def test_errored_phase_is_incomplete_not_a_fault(self):
        lines = verdict_lines(report(phase("eth_status", check("eth_status_read", WARN, "Boom()"), error="Boom()")))
        self.assertEqual(
            lines[-2:],
            ["Final verdict: INCOMPLETE (not a fault): eth_status did not finish", "Repair recommendation: none"],
        )

    def test_a_check_no_row_names_falls_back_to_its_ip(self):
        lines = verdict_lines(report(phase("eth", check("eth_status_heartbeat", details="2 stale", ip="eth"))))
        self.assertEqual(lines[0], "Fault 1: FAIL eth_status_heartbeat: 2 stale | host | stage eth")
        self.assertIn("reseat or replace the cable", lines[1])

    def test_root_port_findings_name_the_chip_and_its_tray(self):
        ports = {"0000:40:01.4": "0000:44:00.0", "0000:40:01.1": "0000:41:00.0"}
        bridge = check("triage_hostside_bridge_aer", WARN, "31/32 clean; bridge 0000:40:01.4: 1 correctable", ip="pcie")
        clean = check("triage_hostside_bridge_aer", PASS, "32/32 bridge(s) clean 0000:40:01.4")
        for c in (bridge, clean):
            name_root_ports(c, ports)
        named = "31/32 clean; bridge 0000:40:01.4 (root port of 0000:44:00.0 (UBB2/U4)): 1 correctable"
        self.assertEqual((bridge.details, bridge.parts), (named, ["0000:44:00.0 (UBB2/U4)"]))
        self.assertEqual(
            (clean.details, clean.parts), ("32/32 bridge(s) clean 0000:40:01.4", [])
        )  # a PASS is left as written
        lines = verdict_lines(report(phase("triage", bridge)))
        self.assertTrue(lines[0].endswith(" | 0000:44:00.0 (UBB2/U4) | stage triage"), lines[0])
        self.assertIn("reseat UBB2's host PCIe cable;", lines[1])

    def test_numeric_errors_at_the_quiet_clock_are_f19_and_above_it_f20(self):
        other = "0000:47:00.0 (UBB2/U7)"
        for mhz, want in (({CHIP: 800}, "F19"), ({CHIP: 800, other: 1350}, "F20"), ({CHIP: 801}, "F20")):
            with self.subTest(mhz):
                c = check("busbar_numeric", data={"aiclk_mhz": mhz, "vdd_min_mv": {CHIP: 700}}, parts=[CHIP])
                line = verdict_lines(report(phase("busbar", c)))[0]
                self.assertTrue(line.startswith(f"Fault 1: FAIL {want} "), line)

    def test_triage_names_the_chip_behind_a_root_port_it_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            found = {
                "checks": [{"name": "bridge_aer", "status": "WARN", "details": "bridge 0000:40:01.4: 1 correctable"}]
            }
            (d / "device_side.sh").write_text(f"echo '{json.dumps(found)}' > \"$2\"\n")
            phase = Phase(name="triage")
            with mock.patch.object(triage, "chip_root_ports", lambda: {"0000:44:00.0": "0000:40:01.4"}):
                triage.run_triage(d, ("device_side",), phase, False, d / "logs", False)
        (bridge,) = [c for c in phase.checks if "0000:40:01.4" in c.details]
        self.assertEqual(bridge.parts, ["0000:44:00.0 (UBB2/U4)"])

    def test_warn_only(self):
        lines = verdict_lines(report(phase("snapshot", check("asic_thermal_precheck", WARN, "hot", ip="thermal"))))
        self.assertEqual(lines[-2], "Final verdict: WARN: 1 warning(s)")
        dram = check("dram_status", WARN, "ch3", ip="gddr", parts=[CHIP])
        self.assertIn(
            "Repair: re-run",
            next(l for l in verdict_lines(report(phase("snapshot", dram))) if l.startswith("  Repair")),
        )

    def test_a_test_that_did_not_run_names_no_fault_or_part(self):
        for status in (FAIL, WARN):
            c = check("gddr_full", status, "not run: skipped: no DRAM filter=x passed=0 failed=0 skipped=1", ip="gddr")
            lines = verdict_lines(report(phase("tests", c)))
            fault = (
                f"Fault 1: {status} gddr_full: not run: skipped: no DRAM filter=x passed=0 failed=0 skipped=1 | host"
                " | stage tests"
            )
            self.assertEqual(lines[:2], [fault, "  Repair: see the check's details and its log"])

    def test_one_chip_below_the_raised_vdd_min_still_gets_the_raise(self):
        c = check("busbar_numeric", data={"vdd_min_mv": {CHIP: 760, "0000:c3:00.0 (UBB3/U3)": 700}}, parts=[CHIP])
        self.assertIn("F19", verdict_lines(report(phase("busbar", c)))[0])

    def test_chips_on_several_trays_keep_that_tray(self):
        two = check("pcie_gen", WARN, "Gen4", ip="pcie", parts=[CHIP, "0000:c3:00.0 (UBB3/U3)"])
        self.assertIn(
            "reseat that tray's host PCIe cable",
            next(l for l in verdict_lines(report(phase("snapshot", two))) if l.startswith("  Repair")),
        )

    def test_recommendation_puts_faults_before_warnings_and_merges_repeats(self):
        lines = verdict_lines(
            report(
                phase(
                    "p",
                    check("asic_thermal_precheck", WARN, "hot", parts=[CHIP]),
                    check("gddr_act_c3", parts=[CHIP]),
                    check("gddr_full", parts=[CHIP]),
                )
            )
        )
        self.assertEqual(
            lines[-1],
            "Repair recommendation: Fault 2, 3: re-run; if it repeats on the same chip, replace UBB2's board; "
            "Fault 1: check UBB2's fans and airflow",
        )
        self.assertEqual(lines[-2], "Final verdict: FAIL: 2 fault(s) (CHIP/BOARD 2), 1 warning(s)")


class TestTrays(unittest.TestCase):
    """The per-tray lines, the stage per fault, the cap and the INCOMPLETE reasons."""

    def trays(self, *phases: Phase, known=()) -> list[str]:
        return [x for x in verdict_lines(report(*phases), known) if x.startswith("Tray ")]

    def final(self, *phases: Phase, known=()) -> str:
        return verdict_lines(report(*phases), known)[-2]

    def test_a_fault_fails_only_its_own_tray(self):
        lost = check("tray_power", cause="POWER", parts=TRAY2)
        self.assertEqual(
            self.trays(phase("busbar", lost)),
            ["Tray 1: PASS", "Tray 2: FAIL (1 fault(s))", "Tray 3: PASS", "Tray 4: PASS"],
        )

    def test_a_latch_set_during_the_run_fails_its_tray_one_set_before_it_does_not(self):
        # A smoke run's tray 3: HSC 0x40 STATUS_WORD/STATUS_INPUT 0x0002/0x00 -> 0x2002/0x20.
        tray3 = [f"0000:c{u}:00.0 (UBB3/U{u})" for u in range(1, 9)]
        new = check(
            "tray_power",
            FAIL,
            "UBB3: HSC 0x40: VIN_UV_WARN set during the run (STATUS_WORD/STATUS_INPUT 0x0002/0x00 -> 0x2002/0x20)",
            data={"trip": False},
            cause="POWER",
            parts=tray3,
        )
        held = check("tray_power", WARN, "UBB3: HSC 0x40: VIN_UV_WARN already set before the run", parts=tray3)
        self.assertEqual(self.trays(phase("busbar", new))[2], "Tray 3: FAIL (1 fault(s))")
        self.assertEqual(self.final(phase("busbar", new)).split(" (")[0], "Final verdict: FAIL: 1 fault(s)")
        self.assertEqual(row_of(asdict(new))[0], "F02")
        self.assertEqual(self.trays(phase("busbar", held))[2], "Tray 3: PASS (1 warning(s))")
        # A tray that also lost its 12 V (VIN under the low limit) keeps the bus-bar repair.
        lost = check(
            "tray_power",
            FAIL,
            "UBB3: HSC 0x40: VIN_UV_FAULT, VIN_UV_WARN set during the run",
            data={"trip": True},
            cause="POWER",
            parts=tray3,
        )
        self.assertEqual(row_of(asdict(lost))[0], "F01")

    def test_a_latch_only_fail_does_not_replace_a_lost_chips_bus_bar_repair(self):
        tray3 = [f"0000:c{u}:00.0 (UBB3/U{u})" for u in range(1, 9)]
        latch = check(
            "tray_power",
            FAIL,
            "UBB3: HSC 0x40: VIN_UV_WARN set during the run",
            data={"trip": False},
            cause="POWER",
            parts=tray3,
        )
        lost = check("pcie_enum_count", cause="POWER", parts=[tray3[0]])
        lines = verdict_lines(report(phase("busbar", latch, lost)))
        self.assertIn("Fault 2: fix UBB3's 12 V feed: replace its bus bar set, then", lines[-1])

    def test_warnings_never_fail_a_tray(self):
        warn = check("asic_thermal_precheck", WARN, "hot", parts=[CHIP])
        self.assertEqual(self.trays(phase("snapshot", warn))[1], "Tray 2: PASS (1 warning(s))")
        self.assertEqual(self.final(phase("snapshot", warn)), "Final verdict: WARN: 1 warning(s)")
        fail = check("gddr_full", parts=[CHIP])
        self.assertEqual(self.trays(phase("p", warn, fail))[1], "Tray 2: FAIL (1 fault(s), 1 warning(s))")

    def test_an_hsc_that_was_not_read_is_never_a_pass(self):
        for c in (check("tray_power", SKIP, "no BMC"), check("tray_power", WARN, "HSC 0x40 did not answer")):
            with self.subTest(c.details):
                p = phase("busbar", c, check("pcie_enum_count", PASS, "32/32"))
                self.assertEqual(
                    self.trays(p),
                    [f"Tray {t}: INCOMPLETE (HSC not read: its 12 V feed was not judged)" for t in (1, 2, 3, 4)],
                )
                self.assertEqual(self.final(p), "Final verdict: INCOMPLETE (not a fault): HSC not read")

    def test_a_real_fault_beside_an_unread_hsc_is_still_a_fail(self):
        unread = check("tray_power", SKIP, "no BMC")
        self.assertEqual(
            self.final(phase("busbar", unread), phase("tests", check("gddr_full", parts=[CHIP]))),
            "Final verdict: FAIL: 1 fault(s) (CHIP/BOARD 1)",
        )

    def test_a_known_dropped_tray_is_not_tested_and_its_unread_hsc_is_not_counted(self):
        gone = check("pcie_enum_count", parts=TRAY2)
        self.assertEqual(
            self.trays(phase("snapshot", gone), known=[2])[1], "Tray 2: KNOWN-DROP (known down, not tested)"
        )
        self.assertEqual(self.final(phase("snapshot", gone), known=[2]), "Final verdict: PASS")
        both = check("pcie_enum_count", parts=TRAY2 + [f"0000:c{u}:00.0 (UBB3/U{u})" for u in range(1, 9)])
        shown = self.trays(phase("snapshot", both), known=[2])  # a fault that reaches a second tray stays a fault
        self.assertEqual(shown[1], "Tray 2: KNOWN-DROP (known down, not tested)")
        self.assertTrue(shown[2].startswith("Tray 3: FAIL "), shown[2])
        own = check("tray_power", WARN, "HSC 0x40 did not answer", parts=TRAY2)
        other = check(
            "tray_power", WARN, "HSC 0x41 did not answer", parts=[f"0000:c{u}:00.0 (UBB3/U{u})" for u in range(1, 9)]
        )
        self.assertEqual(self.final(phase("busbar", own), known=[2]), "Final verdict: PASS")
        self.assertEqual(self.trays(phase("busbar", own, other), known=[2])[2][:25], "Tray 3: INCOMPLETE (HSC n")
        self.assertEqual(
            self.final(phase("busbar", own, other), known=[2]), "Final verdict: INCOMPLETE (not a fault): HSC not read"
        )

    def test_a_run_where_no_check_ran_is_not_run(self):
        p = phase("tests", check("gddr_full", SKIP))
        self.assertEqual(self.trays(p), [f"Tray {t}: NOT RUN" for t in (1, 2, 3, 4)])
        self.assertEqual(self.final(p), "Final verdict: NOT RUN: no check ran")

    def test_a_phase_that_did_not_finish_leaves_the_trays_incomplete(self):
        p = phase("eth_status", check("eth_status_read", WARN, "Boom()"), error="Boom()")
        self.assertEqual(self.trays(p)[0], "Tray 1: INCOMPLETE (eth_status did not finish)")

    def test_each_fault_names_its_stage_and_its_chips(self):
        raw = check("pcie_enum_count", parts=["0000:46:00.0"])
        line = verdict_lines(report(phase("snapshot", raw), phase("snapshot_after_r1", raw)))[0]
        self.assertTrue(line.endswith(f" | {CHIP} | dropped 2 times | stage snapshot, snapshot_after_r1"), line)

    def test_chips_are_named_from_the_details_when_the_check_gives_no_parts(self):
        link = check("eth_bandwidth", details=f"link {CHIP} <-> 0000:c3:00.0 (UBB3/U3) 0 Gbps", ip="eth")
        self.assertEqual(
            self.trays(phase("tests", link)),
            ["Tray 1: PASS", "Tray 2: FAIL (1 fault(s))", "Tray 3: FAIL (1 fault(s))", "Tray 4: PASS"],
        )

    def test_a_link_written_without_its_pci_domain_still_fails_both_trays(self):
        pair = check("links_pair", details="84:00.0-c4:00.0 (channels 8,9): rc 1", ip="eth")
        self.assertEqual(
            self.trays(phase("tests", pair)),
            ["Tray 1: PASS", "Tray 2: PASS", "Tray 3: FAIL (1 fault(s))", "Tray 4: FAIL (1 fault(s))"],
        )

    def test_more_than_ten_faults_on_a_tray_are_counted_not_listed(self):
        chips = [f"0000:4{u}:00.0 (UBB2/U{u})" for u in range(1, 9)]
        many = [check(f"gddr_act_c{i}", parts=[chips[i % 8]]) for i in range(12)]
        lines = verdict_lines(report(phase("tests", *many)))
        self.assertEqual(sum(x.startswith("Fault ") for x in lines), 10)
        self.assertIn("  ... 2 more fault(s) on UBB2: all are in the report's checks", lines)
        self.assertTrue(lines[-2].startswith("Final verdict: FAIL: 12 fault(s)"), lines[-2])
        self.assertEqual(self.trays(phase("tests", *many))[1], "Tray 2: FAIL (12 fault(s))")

    def test_a_tray_fault_cap_lists_the_failures_before_the_warnings(self):
        chips = [f"0000:4{u}:00.0 (UBB2/U{u})" for u in range(1, 9)]
        warns = [check(f"gddr_act_c{i}", WARN, parts=[chips[i % 8]]) for i in range(11)]
        drop = check("tray_power", cause="POWER", parts=TRAY2)
        lines = verdict_lines(report(phase("tests", *warns, drop)))
        self.assertEqual(sum(x.startswith("Fault ") for x in lines), 10)
        fail = next(i for i, x in enumerate(lines) if x.startswith("Fault 12: FAIL "))
        self.assertEqual(lines[fail + 1], "  Cause: POWER")
        self.assertIn("replace UBB2's bus bar set", next(l for l in lines[fail:] if l.startswith("  Repair")))
        self.assertIn("  ... 2 more fault(s) on UBB2: all are in the report's checks", lines)
        self.assertFalse([x for x in lines if x.startswith(("Fault 10:", "Fault 11:"))])


class TestCauses(unittest.TestCase):
    """Cause classes, the folds of the repair line and the cause counts."""

    TRAY3 = [f"0000:c{u}:00.0 (UBB3/U{u})" for u in range(1, 9)]
    OK = check("tray_power", PASS, "all HSCs read")

    def causes(self, *checks: Check, power: Check | None = None, trip: dict | None = None) -> list[str]:
        rep = report(phase("tray_power", power or self.OK), phase("snapshot", *checks))
        attribute_causes(rep, trip or {})
        return verdict_lines(rep)

    def test_a_whole_tray_gone_with_its_power_good_is_pcie_link(self):
        lines = self.causes(check("pcie_enum_count", parts=self.TRAY3))
        self.assertIn("  Cause: PCIE/LINK", lines)
        self.assertEqual(lines[-2], "Final verdict: FAIL: 1 fault(s) (PCIE/LINK 1)")

    def test_one_chip_gone_with_its_tray_up_is_chip_board(self):
        lines = self.causes(check("pcie_enum_count", parts=[CHIP]))
        self.assertIn("  Cause: CHIP/BOARD", lines)
        self.assertIn("replace UBB2's board", lines[-1])

    def test_a_chip_lost_on_reset_keeps_its_board_repair(self):
        lines = self.causes(check("reset_1_glx_reset", parts=self.TRAY3))
        self.assertIn("  Cause: PCIE/LINK", lines)
        self.assertIn("lost on reset again, replace UBB3's board", lines[-1])

    def test_a_reset_loss_with_a_power_downstream_cause_is_the_power_good_row(self):
        self.assertEqual(row_of(asdict(check(RECOUNT + "_1", cause="POWER-DOWNSTREAM", parts=[CHIP])))[0], "F07")
        self.assertEqual(row_of(asdict(check(RECOUNT + "_1", cause="CHIP/BOARD", parts=[CHIP])))[0], "F06")
        self.assertEqual(row_of(asdict(check(RECOUNT + "_1", cause="PCIE/LINK", parts=self.TRAY3)))[0], "F06")

    def test_power_that_was_not_read_leaves_the_loss_unattributed(self):
        lines = self.causes(check("pcie_enum_count", parts=self.TRAY3), power=check("tray_power", SKIP, "skipped"))
        self.assertIn("  Cause: UNKNOWN", lines)
        lines = self.causes(
            check("pcie_enum_count", parts=[CHIP]), power=check("tray_power", WARN, "HSC 0x40 did not answer")
        )
        self.assertNotIn("  Cause: CHIP/BOARD", lines)

    def test_a_power_cause_wins_and_leads_the_details(self):
        cause = TrayCause("POWER", "UBB2 12 V: HSC 0x40 OFF", True, {})
        lines = self.causes(check("pcie_enum_count", parts=TRAY2), trip={2: cause})
        self.assertIn("pcie_enum_count: UBB2 12 V: HSC 0x40 OFF", lines[0])
        self.assertIn("  Cause: POWER", lines)

    def test_a_power_loss_takes_the_feed_repair_of_its_tray(self):
        trip = check("tray_power", cause="POWER", parts=TRAY2, details="HSC 0x40 OFF")
        lost = check("busbar_chip_lost", parts=TRAY2, cause="POWER")
        lines = verdict_lines(report(phase("tray_power", trip), phase("busbar", lost)))
        self.assertEqual(sum(x.startswith("  Repair:") for x in lines), 2)
        self.assertEqual(lines[-1].count("Fault 1, 2:"), 1, lines[-1])
        self.assertNotIn("glx_reset", lines[-1])

    def test_a_whole_tray_lost_beside_an_hsc_trip_folds_into_the_feed(self):
        trip = check("tray_power", cause="POWER", parts=TRAY2, details="HSC 0x40 OFF")
        feed = {2: TrayCause("POWER", "UBB2 12 V: HSC 0x40 OFF", True, {})}
        lost = check("pcie_enum_count", parts=TRAY2)
        lines = self.causes(lost, power=trip, trip=feed)
        self.assertTrue(lines[-1].startswith("Repair recommendation: Fault 1, 2: "), lines[-1])
        far = check("pcie_enum_count", parts=self.TRAY3)
        lines = self.causes(far, power=trip, trip=feed)
        self.assertTrue(lines[-1].startswith("Repair recommendation: Fault 1: "), lines[-1])
        self.assertIn("; Fault 2: ", lines[-1])
        hsc = check("busbar_hsc_trip", parts=self.TRAY3, cause="POWER", details="HSC 0x40 OFF")
        lines = self.causes(hsc, check("busbar_chip_lost", parts=self.TRAY3))
        self.assertIn("  Cause: POWER", lines)
        self.assertNotIn("  Cause: PCIE/LINK", lines)
        self.assertTrue(any(x.startswith("Fault 2: FAIL F04 ") for x in lines), lines)
        self.assertIn("busbar_chip_lost: HSC 0x40 OFF — bad", " ".join(lines))

    def test_a_whole_tray_lost_with_its_power_good_low_folds_into_the_feed(self):
        trip = check("tray_power", cause="POWER-DOWNSTREAM", parts=TRAY2, details="UBB2 VR power-good low")
        feed = {2: TrayCause("POWER-DOWNSTREAM", "UBB2 VR power-good low", True, {})}
        lines = self.causes(check("pcie_enum_count", parts=TRAY2 + self.TRAY3[:1]), power=trip, trip=feed)
        self.assertIn("  Cause: POWER-DOWNSTREAM", lines)
        self.assertTrue(lines[-1].startswith("Repair recommendation: Fault 1, 2: "), lines[-1])
        self.assertIn("replace UBB2's board", lines[-1])

    def test_only_a_failed_power_check_lends_its_repair_to_a_chip_loss(self):
        warn = check("tray_power", WARN, "HSC 0x40 input low", parts=TRAY2)
        lost = check("pcie_enum_count", parts=TRAY2)
        lines = verdict_lines(report(phase("tray_power", warn), phase("snapshot", lost)))
        self.assertTrue(lines[-1].startswith("Repair recommendation: Fault 2: tt-smi -glx_reset"), lines[-1])
        self.assertIn("; Fault 1: ", lines[-1])

    def test_the_same_chips_lost_again_are_counted(self):
        lost = check("busbar_chip_lost", parts=[CHIP])
        lines = body(verdict_lines(report(phase("busbar", lost, lost, lost))))
        self.assertIn(" | dropped 3 times | stage busbar", lines[0])
        self.assertNotIn("dropped", body(verdict_lines(report(phase("busbar", lost))))[0])

    def test_links_down_under_a_bad_cable_fold_into_the_cable_fault(self):
        cable = check("eth_status_links_down", details=f"{CHIP} ch8, QSFP-DD port 5 down", ip="eth")
        up = check("eth_link_up", details="link 5 down", ip="eth")
        bandwidth = check("eth_bandwidth", ip="eth", parts=[CHIP])
        trace = check("eth_status_links_down", details=f"{CHIP} ch4, TRACE port 2 down", ip="eth", parts=[CHIP])
        lines = verdict_lines(report(phase("eth", cable, up, bandwidth, trace)))
        self.assertEqual(lines[-1].count("Fault "), 2, lines[-1])
        self.assertTrue(lines[-1].startswith("Repair recommendation: Fault 1, 2, 3: reseat, then replace"), lines[-1])
        self.assertNotIn("slow link", lines[-1])
        self.assertIn("; Fault 4: a trace port stays inside the tray", lines[-1])

    def test_a_cable_fault_lends_its_repair_only_to_faults_on_its_chips(self):
        cable = check("eth_status_links_down", details=f"{CHIP} ch8, QSFP-DD port 5 down", ip="eth")
        near = check("eth_bandwidth", ip="eth", parts=[CHIP])
        far = check("eth_bandwidth", ip="eth", parts=["0000:c1:00.0 (UBB3/U1)"])
        lines = verdict_lines(report(phase("eth", cable, near, far)))
        self.assertTrue(lines[-1].startswith("Repair recommendation: Fault 1, 2: reseat, then replace"), lines[-1])
        self.assertIn("; Fault 3: reseat, then replace, the cable on the slow link", lines[-1])

    def test_without_a_cable_fault_a_link_down_keeps_the_ip_fallback(self):
        lines = verdict_lines(report(phase("eth", check("eth_link_up", details="link 5 down", ip="eth"))))
        self.assertIn("reseat or replace the cable on those ports", lines[-1])

    def test_a_brick_overheat_goes_first(self):
        hot = check("sel_thermal_trip", WARN, "1 SEL temperature trip(s) (power brick): PWRBRK", ip="thermal")
        lines = verdict_lines(report(phase("psu_ac", hot), phase("snapshot", check("pcie_enum_count", parts=[CHIP]))))
        self.assertTrue(lines[-1].startswith("Repair recommendation: Fault 1: check the fans"), lines[-1])

    def test_the_final_line_counts_the_cause_classes(self):
        checks = [
            check("pcie_enum_count", cause="POWER", parts=[CHIP]),
            check("busbar_chip_lost", cause="POWER", parts=TRAY2[:2]),
            check("pcie_read", parts=[CHIP]),
            check("end_fabric", details="hung"),  # a row with no cause class
            check("busbar_quiet_clock", WARN, parts=[CHIP]),
        ]
        final = verdict_lines(report(phase("p", *checks)))[-2]
        self.assertEqual(final, "Final verdict: FAIL: 4 fault(s) (POWER 2, PCIE/LINK 1), 1 warning(s)")

    def test_a_guard_cut_chip_is_chip_board_with_its_tray_named(self):
        hang = check("busbar_hang", parts=["0000:02:00.0 (UBB1/U1)"], details="MCE guard cut 02:00.0")
        lines = verdict_lines(report(phase("busbar", hang)))
        self.assertIn("  Cause: CHIP/BOARD", lines)
        self.assertIn("replace UBB1's board", lines[-1])
        self.assertIn("Tray 1: FAIL (1 fault(s))", lines)

    def test_an_outside_check_brings_its_own_repair(self):
        ext = check("triage_cpld", WARN, "bad", ip="other", repair="reflash the CPLD of that tray")
        self.assertIn("Fault 1: reflash the CPLD of that tray", verdict_lines(report(phase("triage", ext)))[-1])
        got = normalize_external_check({"name": "cpld", "status": "WARN", "repair": "reflash"}, prefix="triage_")
        self.assertEqual((got.name, got.repair), ("triage_cpld", "reflash"))
        self.assertEqual(normalize_external_check({"name": "cpld"}, prefix="triage_").repair, "")

    def test_a_stopped_end_open_warn_is_not_named_a_hang(self):
        warn = check("end_fabric", WARN, "fabric open stopped before it ended")
        self.assertEqual(row_of(asdict(warn))[0], "")
        self.assertEqual(row_of(asdict(check("end_fabric", details="fabric open hung: no exit in 370 s")))[0], "F16")


def test_only_parsed_fw_bundles_older_than_19_17_1_are_old():
    assert fw_bundles(["19.16.0.0", "19.17.1", "N/A", "", None, 19]) == (["19.16.0.0", "19.17.1"], ["19.16.0.0"])


class TestEndOpen(unittest.TestCase):
    OPEN = "exit 1: MESH 4x8 open_mesh_device 4x8: RuntimeError: Device 13: Timed out while waiting for active ethernet core virtual core (0,0) to become active again"

    def _fault_ids(self, *phases):
        return [x.split()[3] for x in verdict_lines(report(*phases)) if x.startswith("Fault ")]

    def test_f15_needs_the_core_timeout_and_a_qsfp_peer_down(self):
        end = lambda: Check(
            name="end_fabric", status=FAIL, details=self.OPEN, data={"core_open_timeout": True}, ip="eth", parts=[CHIP]
        )
        down = lambda chip: Check(
            name="eth_status_links_down",
            status=FAIL,
            details=f"{chip} ch4, QSFP-DD port 5 down",
            data={"findings": [{"status": FAIL, "text": f"{chip} ch4, QSFP-DD port 5 down"}]},
            parts=[chip],
        )
        self.assertIn("F15", self._fault_ids(phase("p", end(), down(CHIP))))
        self.assertNotIn("F15", self._fault_ids(phase("p", end())))
        self.assertNotIn("F15", self._fault_ids(phase("p", end(), down(CHIP2))))
        self.assertNotIn(
            "F15", self._fault_ids(phase("p", end(), check("eth_status_links_down", FAIL, "TRACE port 2 down")))
        )

    def test_a_bus_bar_fault_tag_carries_the_chunk(self):
        c = check(
            "busbar_numeric", data={"chunk": 3, "chunks": 5, "aiclk_mhz": {CHIP: 1350}, "vdd_min_mv": {CHIP: 700}}
        )
        lines = verdict_lines(report(phase("busbar", c)))
        self.assertTrue(any("busbar(chunk3/5, numeric)" in x for x in lines), lines)

    def test_f24_names_a_chip_and_f34_a_hang_with_none(self):
        self.assertIn("F24", self._fault_ids(phase("p", check("busbar_hang", parts=[CHIP]))))
        self.assertIn("F34", self._fault_ids(phase("p", check("busbar_hang"))))

    def test_numeric_faults_are_their_own_family(self):
        c = check("busbar_numeric", data={"aiclk_mhz": {CHIP: 1350}, "vdd_min_mv": {CHIP: 700}})
        self.assertIn("Family numeric: 1 fault(s)", verdict_lines(report(phase("busbar", c))))

    def test_a_numeric_row_prints_the_pinpoint_where_line(self):
        pin = f"NUMERIC-PINPOINT {CHIP} tray 2 component=dram hits 3/5 (split core (1,2); detail)"
        c = check("didt_matmul_galaxy_after_reset", parts=[CHIP], data={"pinpoint": [pin]})
        lines = verdict_lines(report(phase("busbar", c)))
        self.assertIn(f"  Where: {pin.removeprefix('NUMERIC-PINPOINT ')}", lines)


if __name__ == "__main__":
    unittest.main()
