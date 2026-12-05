#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""diag/captures.py on a fake ipmitool, journalctl and sysfs (no BMC, no chip): capture_events WARNs lines of note
and names their chips, a read that cannot run SKIPs, nothing votes; and the captures CLI around each stage."""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(TESTS_DIR))

from diag import aer, captures, common  # noqa: E402
from diag.model import PASS, SKIP, WARN, Phase  # noqa: E402
from diag.verdict import verdict_lines  # noqa: E402
from fixtures import fresh_sudo_cache  # noqa: E402

SEL = """\
   0 | 03/02/2026 | 08:00:00 | Power Unit #0x03 | AC lost | Asserted
   1 | 11/20/2026 | 10:00:01 | Processor #0x01 | FRB3/Processor Startup Init failure | Asserted
   2 | 11/20/2026 | 10:00:02 | System Event #0x02 | Timestamp Clock Sync | Asserted
"""
KERNEL = """\
2026-11-20T10:01:00+0000 galaxy-host-01 kernel: pcieport 0000:40:01.1: AER: Corrected error received: 0000:46:00.0
2026-11-20T10:01:01 galaxy-host-01 kernel: pcieport 0000:c0:01.1: pciehp: Slot(3): Link Down
2026-11-20T10:01:02 galaxy-host-01 kernel: usb 1-1: new high-speed USB device
"""


def fake_run(outputs: dict[str, tuple[int, str]]):
    def run(cmd, dry_run=False, **kw):
        tool = next(c for c in cmd if c in outputs)
        rc, out = outputs[tool]
        return subprocess.CompletedProcess(cmd, rc, stdout=out if rc == 0 else "", stderr="" if rc == 0 else out)

    return run


class TestCaptureEvents(unittest.TestCase):
    def capture(self, run, now=None) -> Phase:
        phase = Phase(name="captures", gates=False)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(captures, "run", run):
            captures.capture_events(phase, False, Path(d), now or datetime(2026, 11, 20, tzinfo=timezone.utc))
            self.logs = sorted(p.name for p in Path(d).iterdir())
        return phase

    def test_lines_of_note_warn_and_name_chips(self):
        phase = self.capture(fake_run({"ipmitool": (0, SEL), "journalctl": (0, KERNEL)}))
        sel, kernel = phase.checks
        self.assertEqual(sel.status, WARN)
        # The AC loss in March is from before the run.
        self.assertEqual(len(sel.data["lines"]), 1)
        self.assertIn("FRB3", sel.details)
        self.assertEqual(kernel.status, WARN)
        self.assertEqual(len(kernel.data["lines"]), 2)
        # The chip is named; the root ports are not chips.
        self.assertEqual(kernel.parts, ["0000:46:00.0 (UBB2/U6)"])
        self.assertEqual(self.logs, ["kernel_events.log", "sel.log"])

    def test_a_read_that_cannot_run_skips(self):
        def raising(cmd, dry_run=False, **kw):
            raise FileNotFoundError(cmd[0])

        def no_journal(cmd, dry_run=False, **kw):
            err = "No journal files were found." if "journalctl" in cmd else ""
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=err)

        bad = {"ipmitool": (1, "Could not open device\nmore"), "journalctl": (1, "sudo: a password is required")}
        for name, run, want in (
            ("unreadable", fake_run(bad), [SKIP, SKIP]),
            ("no journal", no_journal, [PASS, SKIP]),
            ("missing tool", raising, [SKIP, SKIP]),
        ):
            with self.subTest(name):
                phase = self.capture(run)
                self.assertEqual([c.status for c in phase.checks], want)
                if name == "unreadable":
                    self.assertTrue(phase.checks[0].details.endswith("rc=1: Could not open device"))
                    self.assertIn("password is required", phase.checks[1].details)
                    self.assertEqual(self.logs, [])


class TestPsuAc(unittest.TestCase):
    OLD = "   0 | 11/28/2026 | 08:00:00 | Power Supply PS1 | Power Supply AC lost | Asserted"
    NEW = "   1 | 11/28/2026 | 10:30:00 | Power Supply PS2 | Power Supply AC lost | Asserted"

    def psu(self, before, after) -> Phase:
        phase = Phase(name="psu_ac")
        captures.check_psu_ac(phase, before, after)
        return phase

    def test_ac_lost_during_the_run_warns_as_power(self):
        phase = self.psu([self.OLD], [self.OLD, self.NEW])
        c = phase.checks[0]
        self.assertEqual((c.name, c.status, c.cause), (captures.PSU_AC_LOST, WARN, "POWER"))
        self.assertIn("1 PSU AC-lost record", c.details)
        self.assertIn("PS2", c.details)
        phase.rollup()
        lines = verdict_lines({"phases": {"psu_ac": asdict(phase)}})
        self.assertIn("PSU lost AC input", lines[0])
        self.assertIn("AC feed and cord of the PSU", "\n".join(lines))


class TestSelThermal(unittest.TestCase):
    SINCE = datetime(2026, 11, 28, 9, 0)
    HOT = "   3 | 11/28/2026 | 10:30:00 | Temperature PWRBRK_Temp | Upper Critical going high | Asserted"
    OLD = "   2 | 11/20/2026 | 10:30:00 | Temperature PCIe_RT_Temp | Upper Critical going high | Asserted"
    COOL = "   4 | 11/28/2026 | 10:35:00 | Temperature PWRBRK_Temp | Upper Critical going high | Deasserted"

    def thermal(self, sel: str | None) -> Phase:
        phase = Phase(name="psu_ac")
        with mock.patch.object(captures, "_read", lambda cmd, dry: (sel, "" if sel is not None else "no BMC")):
            captures.check_sel_thermal(phase, self.SINCE, False)
        return phase

    def test_a_brick_trip_since_the_run_began_warns_and_names_the_part(self):
        phase = self.thermal("\n".join([self.OLD, self.HOT, self.COOL]))
        c = phase.checks[0]
        self.assertEqual((c.name, c.status), (captures.SEL_THERMAL, WARN))
        self.assertIn("1 SEL temperature trip(s) since the run began (power brick)", c.details)
        phase.rollup()
        lines = verdict_lines({"phases": {"psu_ac": asdict(phase)}})
        text = "\n".join(lines)
        self.assertIn("SEL thermal trip", text)
        self.assertIn("  Note: check the fans and airflow of the part the SEL names (power brick,", text)
        self.assertIn("Final verdict: PASS", text)
        self.assertEqual(lines[-1], "Repair recommendation: none")

    def test_another_part_trip_warns_only(self):
        hot = self.HOT.replace("PWRBRK_Temp", "PCIe_RT_Temp")
        (c,) = self.thermal(hot).checks
        self.assertEqual((c.status, "PCIe retimer" in c.details), (WARN, True))
        phase = self.thermal(hot)
        phase.rollup()
        lines = verdict_lines({"phases": {"psu_ac": asdict(phase)}})
        self.assertIn("  Note: check the fans and airflow of the part the SEL names", "\n".join(lines))

    def test_an_unreadable_sel_skips(self):
        c = self.thermal(None).checks[0]
        self.assertEqual((c.status, c.details), (SKIP, "no BMC"))


# Answers `raw 0x06 0x52 <bus> <addr> <n> <code>` with zeros, `raw 0x04 0x2d <n>` with 10 and `sel elist` with a row.
FAKE = r"""#!/usr/bin/env python3
import sys
a = sys.argv[1:]
if a[:1] == ["sel"]:
    print("1 | SEL entry")
elif a[:3] == ["raw", "0x06", "0x52"] and int(a[5], 16):
    print(" ".join(["00"] * int(a[5], 16)))
elif a[:3] == ["raw", "0x04", "0x2d"]:
    print("0a 00")
"""


def _args(**kw) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    captures.add_args(ap)
    return argparse.Namespace(**{**vars(ap.parse_args([])), **kw})


class Fake:
    """Bmc.raw in-process from regs ("<bus> <addr> <code>" -> bytes, None = no answer; zeros otherwise)."""

    def __init__(self, case: unittest.TestCase):
        common.raw_argv.cache_clear()
        case.addCleanup(common.raw_argv.cache_clear)
        no_rules = mock.patch.object(common, "sudo_rules", lambda: ())  # not the machine's own sudo list
        no_rules.start()
        case.addCleanup(no_rules.stop)
        tmp = tempfile.TemporaryDirectory()
        case.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.ipmi = self.d / "ipmitool"
        self.ipmi.write_text(FAKE)
        self.ipmi.chmod(0o755)
        self.regs, self.calls = {}, []
        self.pci = self.d / "sys" / "bus" / "pci" / "devices"  # links into sys/devices, as in sysfs
        self.pci.mkdir(parents=True)

    def raw(self, _bmc, *a, lock=True):
        self.calls.append("raw " + " ".join(f"{x:#04x}" for x in a))
        if a[:2] != (0x06, 0x52):
            return [10, 0]
        v = self.regs.get(f"{a[2]:#04x} {a[3]:#04x} {a[5 if len(a) > 5 else 4]:#04x}", " ".join(["00"] * a[4]))
        return None if v is None else [int(x, 16) for x in v.split()]

    def set(self, tray, addr, code, value):
        self.regs[f"{captures.HSC_BUS[tray]:#04x} {addr:#04x} {code:#04x}"] = value

    def chip(self, bdf, nonfatal=0, corr=0, port_corr=0):
        """A chip under its own root port 0000:<bus>:01.1."""
        port = f"{bdf[:7]}:01.1"
        c = self.d / "sys" / "devices" / f"pci{bdf[:7]}" / port / bdf
        c.mkdir(parents=True, exist_ok=True)
        for dev, link in ((c.parent, self.pci / port), (c, self.pci / bdf)):
            if not link.is_symlink():
                link.symlink_to(dev)
        (c / "vendor").write_text("0x1e52\n")
        (c / "config").write_bytes(b"\x52\x1e\x00\x00\x00\x00")
        for f, n in (("aer_dev_correctable", corr), ("aer_dev_nonfatal", nonfatal), ("aer_dev_fatal", 0)):
            (c / f).write_text(f"TOTAL_ERR_X {n}\n")
        (c.parent / "aer_dev_correctable").write_text(f"TOTAL_ERR_COR {port_corr}\n")

    def drop(self, bdf):
        shutil.rmtree((self.pci / bdf).resolve())
        (self.pci / bdf).unlink()

    def raw_patch(self):
        return mock.patch.object(captures.Bmc, "raw", lambda b, *x, lock=True: self.raw(b, *x, lock=lock))

    def run(self, event, step="busbar", status="-", **kw):
        a = _args(ipmitool=str(self.ipmi), i2c_lock=str(self.d / "lock"), **kw)
        with mock.patch.object(captures, "PCI", self.pci), mock.patch.object(captures, "_poll_start"), self.raw_patch():
            return captures.run_event(event, step, status, self.d / "out", a)

    def clears(self):
        return [c for c in self.calls if c.endswith(" 0x00 0x03")]


class TestHscJudge(unittest.TestCase):
    def setUp(self):
        self.f = Fake(self)
        for t in captures.HSC_BUS:
            for a in captures.HSC_ADDRS:
                self.f.set(t, a, 0x88, "80 01")  # 12.0 V
                self.f.set(t, a, 0x4A, "db 00")  # warn limit 219 A
                self.f.set(t, a, 0x46, "e4 00")  # trip 228 A

    def test_weakest_feed_warns_and_the_sag_line_lists_every_feed(self):
        self.f.run("stage-start")
        now, rows = time.time() + 1, []
        for t in captures.HSC_BUS:
            for a in captures.HSC_ADDRS:
                loaded = 382 if (t, a) == (4, 0x40) else 390  # 11.94 V against 12.19 V
                rows += [f"{now:.0f}\t{t}\t{a:#04x}\t390\t160"] * 3 + [f"{now:.0f}\t{t}\t{a:#04x}\t{loaded}\t720"] * 3
        (self.f.d / "out" / "captures" / "vin.tsv").write_text("\n".join(rows) + "\n")
        with mock.patch.object(captures, "log") as log:
            out = self.f.run("stage-end")
        self.assertEqual(
            out,
            [
                "HSC WARN tray 4 (81:00.0-88:00.0) HSC 0x40: weakest feed during busbar: VIN median 11.94 V at IOUT >= 40 A, "
                "0.25 V under 12.19 V, the median of the other 7 feed(s) (WARN at >= 0.25 V); WARN only, not a finding"
            ],
        )
        said = [c.args[0] for c in log.call_args_list]
        self.assertIn(
            "HSC sag after busbar: R max mOhm at IOUT >= 40 A t1/0x40 0.0 t1/0x42 0.0 t2/0x40 0.0 t2/0x42 0.0 "
            "t3/0x40 0.0 t3/0x42 0.0 t4/0x40 5.6 t4/0x42 0.0 (WARN over 13.0, information over 11.0)",
            said,
        )

    def test_12_v_sag_warns_over_13_mohm_and_is_information_over_11_mohm(self):
        self.f.run("stage-start")
        now, rows = time.time() + 1, []
        sagged = {
            (1, 0x40): (367, 800),
            (2, 0x40): (377, 760),
            (4, 0x40): (377, 752),
        }  # 11.47 V at 50 A; 11.78 V at 47.5, 47 A
        for t in captures.HSC_BUS:
            for a in captures.HSC_ADDRS:
                v, i = sagged.get((t, a), (394, 2560))
                rows += [f"{now:.0f}\t{t}\t{a:#04x}\t394\t160"] * 3 + [f"{now:.0f}\t{t}\t{a:#04x}\t{v}\t{i}"]
        (self.f.d / "out" / "captures" / "vin.tsv").write_text("\n".join(rows) + "\n")
        with mock.patch.object(captures, "log") as log:
            out = self.f.run("stage-end")
        self.assertEqual(
            [ln for ln in out if "12 V sag" in ln],
            [
                "HSC WARN tray 1 (01:00.0-08:00.0) HSC 0x40: 12 V sag 16.9 mOhm during busbar (VIN 11.47 V at IOUT 50.0 A, "
                "idle VIN 12.31 V), over 13.0 mOhm; WARN only, not a finding"
            ],
        )
        said = [c.args[0] for c in log.call_args_list if "sag information" in c.args[0]]
        self.assertEqual(
            [ln.split(": 12 V sag ")[0] for ln in said],
            [
                "HSC sag information tray 2 (41:00.0-48:00.0) HSC 0x40",
                "HSC sag information tray 4 (81:00.0-88:00.0) HSC 0x40",
            ],
        )
        self.assertIn("over 11.0 mOhm: information only, not a warn", said[0])

    def test_new_latch_fails_once_naming_the_feed_and_a_stage_end_alone_judges_against_the_run_start(self):
        self.f.run("stage-start")
        self.f.set(2, 0x42, 0x79, "40 00")
        self.f.set(4, 0x40, 0x7C, "20")
        out = self.f.run("stage-end")
        self.assertEqual(len(out), 2, out)
        self.assertIn("HSC FAIL tray 2 (41:00.0-48:00.0) HSC 0x42: OFF set during busbar", out[0])
        self.assertTrue(
            out[1].startswith("HSC FAIL tray 4 (81:00.0-88:00.0) HSC 0x40: VIN_UV_WARN latched during busbar")
        )
        self.assertEqual(self.f.run("stage-end", "C9"), [])  # already named
        self.f.set(1, 0x40, 0x7C, "10")
        self.assertEqual(
            self.f.run("stage-end", "C9"),
            [
                "HSC FAIL tray 1 (01:00.0-08:00.0) HSC 0x40: VIN_UV_FAULT latched during C9 "
                "(clear before; STATUS_INPUT 0x00 -> 0x10, STATUS_WORD 0x0000 -> 0x0000)"
            ],
        )

    def test_every_stage_end_logs_each_feed_peak_and_its_warn_and_trip(self):
        self.f.run("stage-start")
        self.f.set(1, 0x40, 0xA6, "b8 0b")  # 3000 x 1/16 = 187.5 A, under the 219 A warn
        self.f.set(1, 0x42, 0xA6, "d8 0d")  # 221.5 A, over the warn
        with mock.patch.object(captures, "log") as lg:
            found = self.f.run("stage-end", "C9")
        self.assertFalse([x for x in found if "HSC peak" in x], found)  # information: never a finding of the run
        live = (self.f.d / "out" / "captures" / "peaks.live").read_text().splitlines()  # what the caller's run log gets
        self.assertEqual(len(live), 2, live)
        self.assertTrue(live[0].startswith("stage-end\tC9\tHSC peak after C9: IOUT peak A (A6h) t1/0x40 187.5 "), live)
        self.assertTrue(
            live[1].startswith("stage-end\tC9\tHSC peak vs limits after C9, A (A6h of 4Ah warn / 46h trip): ")
        )
        said = [c.args[0] for c in lg.call_args_list]
        peak = [x for x in said if x.startswith("HSC peak after C9: IOUT peak A (A6h) ")]
        self.assertEqual(len(peak), 1, said)
        self.assertRegex(peak[0], r"IOUT peak A \(A6h\) t1/0x40 187\.5 t1/0x42 221\.5 .*; TEMP peak C \(AFh\) t1/0x40 ")
        vs = [x for x in said if x.startswith("HSC peak vs limits after C9")]
        self.assertEqual(len(vs), 1, said)
        self.assertIn("t1/0x40 187.5 of warn 219 / trip 228.0 (82% of trip)", vs[0])
        self.assertIn("t1/0x42 221.5 of warn 219 / trip 228.0 (97% of trip)", vs[0])

    def test_bus_bar_peak_near_the_trip_is_the_marginal_12_v_feed(self):
        self.f.run("stage-start")
        self.f.set(1, 0x40, 0xA6, "84 0e")  # 3716 x 1/16 = 232.25 A, over the 228 A trip
        self.f.set(1, 0x42, 0xA6, "d8 0d")  # 221.5 A
        out = self.f.run("stage-end")
        self.assertIn(
            "HSC WARN tray 1 (01:00.0-08:00.0) HSC 0x40: IOUT peak 232.2 A during busbar, at or above its own "
            "IOUT_OC_WARN_LIMIT 219 A (4Ah), marginal 12 V feed, trip IOUT_OC_FAULT_LIMIT 228.0 A (46h), the peak is "
            "4.2 A over it, idle VIN 12.00 V; WARN only, not a finding",
            out,
        )
        self.assertTrue(
            any("HSC 0x42: IOUT peak 221.5 A" in x and "margin to the trip 6.5 A, idle VIN" in x for x in out), out
        )
        self.f.run("stage-start")
        with mock.patch.object(captures, "log") as lg:
            low = self.f.run("stage-end", load_pct=60)
        self.assertFalse([x for x in low if "marginal" in x], low)
        self.assertTrue([x for x in low if "IOUT peak 232.2 A" in x and x.endswith("not a tray verdict")], low)
        said = [c.args[0] for c in lg.call_args_list]
        self.assertIn(
            "HSC feed margin not judged: bus-bar load 60%, under 80% of the planned load; the peak WARNs above are the plain peak WARNs",
            said,
        )
        for a in (0x40, 0x42):
            self.f.set(1, a, 0xA6, "00 04")  # 64 A: no peak WARN
        self.f.run("stage-start")
        with mock.patch.object(captures, "log") as lg:
            self.f.run("stage-end", load_pct=60)
        self.assertFalse([c for c in lg.call_args_list if "feed margin not judged" in c.args[0]])

    def test_bus_bar_vin_floor_is_the_marginal_12_v_feed(self):
        self.f.run("stage-start")
        self.f.set(3, 0x42, 0x88, "64 01")  # 356 / 32 = 11.125 V after the load
        out = self.f.run("stage-end")
        self.assertEqual(
            [x for x in out if "VIN" in x],
            [
                "HSC WARN tray 3 (c1:00.0-c8:00.0) HSC 0x42: marginal 12 V feed: min VIN 11.12 V, below 11.15 V "
                "(idle VIN 12.00 V; bus-bar load) during busbar (0 sample(s)); WARN only, not a finding"
            ],
        )
        self.f.run("stage-start")
        out = self.f.run("stage-end", load_pct=60)
        self.assertFalse([x for x in out if "VIN" in x], out)  # 11.0 V while the load was not reached
        self.f.run("stage-start", "links")
        out = self.f.run("stage-end", "links")
        self.assertFalse([x for x in out if "VIN" in x])  # 11.0 V outside the bus-bar stage
        self.f.run("stage-start", "links")
        self.f.set(3, 0x42, 0x88, "5c 01")  # 348 / 32 = 10.875 V
        self.assertEqual(
            [x for x in self.f.run("stage-end", "links") if "VIN" in x],
            [
                "HSC WARN tray 3 (c1:00.0-c8:00.0) HSC 0x42: min VIN 10.88 V during links, below 11.0 V (0 sample(s)); "
                "WARN only, not a finding"
            ],
        )

    def test_unread_status_input_is_incomplete_not_all_clear(self):  # CML, then STATUS_INPUT not read
        f = Fake(self)
        for t in captures.HSC_BUS:
            for a in captures.HSC_ADDRS:
                f.set(t, a, 0x79, "02 00")  # STATUS_WORD: CML only
                f.set(t, a, 0x7C, None)  # STATUS_INPUT: no answer
        f.set(1, 0x42, 0x79, "02 20")  # 0x2002 as in the log
        with mock.patch.object(captures, "log") as log:
            out = f.run("stage-start", hsc_clear=True)
            end = f.run("stage-end")
        inc = [x for x in out if x.startswith("HSC INCOMPLETE ")]
        self.assertEqual(len(inc), 8)
        self.assertIn(
            "tray 1 (01:00.0-08:00.0) HSC 0x42: STATUS_INPUT not read at the run start, comm fault (CML) set", inc[1]
        )
        self.assertEqual(
            [x for x in end if x.startswith("HSC INCOMPLETE ")], []
        )  # once per HSC, not again at the stage end
        said = [c.args[0] for c in log.call_args_list]
        self.assertFalse([x for x in said if x.endswith("after it: all clear")])
        self.assertTrue(
            [x for x in said if "UV not judged there: 1:0x40 STATUS_INPUT" in x or "1:0x40 STATUS_INPUT" in x]
        )

    def test_clear_faults_opt_in_once_and_never_with_an_hsc_off(self):
        self.f.run("stage-start")
        self.assertFalse(self.f.clears())  # off by default
        f2 = Fake(self)
        f2.run("reset", "C2", hsc_clear=True)
        f2.run("stage-start", hsc_clear=True)
        self.assertEqual(len(f2.clears()), 8)
        f3 = Fake(self)
        f3.set(2, 0x40, 0x79, "40 00")
        f3.run("reset", "C2", hsc_clear=True)
        self.assertFalse(f3.clears())

    def test_no_route_reads_nothing(self):
        a = _args(ipmitool="/nonexistent/ipmitool")
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(captures.run_event("stage-start", "busbar", "-", t, a), [])
            self.assertEqual(captures.run_event("stage-end", "busbar", "-", t, a), [])


class TestBricks(unittest.TestCase):
    def test_vout_by_each_bricks_own_mode_and_the_mux_restored(self):
        f = Fake(self)
        f.regs.update(
            {"0x09 0xec 0x01": "05", "0x09 0xc0 0x20": "16", "0x09 0xc2 0x20": "14"}
        )  # mux byte, 2^-10, 2^-12
        f.regs.update({"0x09 0xc0 0x8b": "00 30", "0x09 0xc2 0x8b": "00 c0"})  # 12288, 49152
        with f.raw_patch():
            rows, notes, fails = captures.brick_pass(captures.Bmc(str(f.ipmi), str(f.d / "lock")), modes := {})
        v = {r[0]: r[1] for r in rows}
        self.assertEqual((v["U1"], v["U2"]), (12.0, 12.0))
        self.assertIn("fan rail current not read: SHUNT_CAL unset", notes)
        self.assertEqual((modes["U1"], modes["U2"], fails), (0x16, 0x14, []))
        mux = [c.split()[-1] for c in f.calls if c.startswith("raw 0x06 0x52 0x09 0xec 0x00")]
        self.assertEqual(mux, ["0x01", "0x05", "0x02", "0x05", "0x04", "0x05", "0x08", "0x05"])

    def test_load_pass_reads_vout_iout_and_vin_by_the_cached_mode_only(self):
        f = Fake(self)
        f.regs.update({"0x09 0xec 0x01": "05", "0x09 0xc0 0x20": "16", "0x09 0xc2 0x20": "14"})
        f.regs.update({"0x09 0xc0 0x8b": "00 30", "0x09 0xc2 0x8b": "00 c0"})
        modes = {f"U{n}": 0x16 for n in range(1, 9) if n != 2}  # U2 not cached yet
        with f.raw_patch():
            rows, _, fails = captures.brick_pass(captures.Bmc(str(f.ipmi), str(f.d / "lock")), modes, load=True)
            self.assertEqual(({r[0]: r[1] for r in rows}["U2"], modes["U2"], fails), (12.0, 0x14, []))
            f.calls.clear()
            captures.brick_pass(captures.Bmc(str(f.ipmi), str(f.d / "lock")), modes, load=True)
        codes = sorted({c.split()[-1] for c in f.calls if c.startswith("raw 0x06 0x52 0x09 0xc")})
        self.assertEqual(codes, ["0x88", "0x8b", "0x8c"])  # no VOUT_MODE once cached, no TEMP
        fan = [c.split()[-1] for c in f.calls if c.startswith("raw 0x06 0x52 0x01 0x80")]
        self.assertEqual(fan, ["0x05"])  # the 54 V rail's VBUS only

    def test_a_timed_out_read_is_not_tried_again_and_is_named_with_its_rc(self):
        f = Fake(self)
        bmc = captures.Bmc(str(f.ipmi), str(f.d / "lock"))
        real, tries = subprocess.run, []

        def run(cmd, *a, **kw):  # the 0xc0 code-0x88 read never answers: a timeout, whatever the clock says
            if cmd[-3:] == ["0xc0", "0x02", "0x88"]:
                tries.append(cmd)
                raise subprocess.TimeoutExpired(cmd, kw["timeout"])
            return real(cmd, *a, **kw)

        with mock.patch.object(captures.subprocess, "run", side_effect=run):
            rows, _, fails = captures.brick_pass(bmc, {}, load=True)
        self.assertEqual(
            fails,
            [f"brick read failed: U{n} bus 0x09 addr 0xc0 code 0x88 (ipmitool rc 124)" for n in (1, 3, 5, 7)],
        )
        self.assertIsNone({r[0]: r[5] for r in rows}["U1"])
        self.assertEqual(len(tries), 4)  # one try per brick: a timeout holds the lock
        with mock.patch.object(captures.subprocess, "run", side_effect=PermissionError):
            self.assertIsNone(bmc.raw(0x06, 0x52, 0x09, 0xEC, 0x00, 0x05))
        self.assertEqual(bmc.failed, "PermissionError")  # the error class, not 'no route'
        self.assertEqual(bmc.raw(0x06, 0x52, 0x09, 0xEC, 0x00, 0x05), [])  # a write's empty answer is a good one
        f.ipmi.write_text("#!/bin/sh\nexit 1\n")
        self.assertEqual((bmc.raw(0x06, 0x52, 0x09, 0xEC, 0x01), bmc.failed), (None, "ipmitool rc 1"))

    def test_poller_load_pass_and_a_stop_that_returns_at_once(self):
        f = Fake(self)
        f.regs.update({"0x09 0xec 0x01": "05"})
        site, d = f.d / "site.tsv", f.d / "out" / "captures"
        site.write_text("brick_mux * every box\n")
        d.mkdir(parents=True)
        (d / "brick_mode.json").write_text(json.dumps({f"U{n}": 0x16 for n in range(1, 9)}))
        a = _args(ipmitool=str(f.ipmi), i2c_lock=str(f.d / "lock"), brick_mux=True, site_data=str(site))
        slow = lambda b, *x, lock=True: (time.sleep(0.02), f.raw(b, *x, lock=lock))[1]  # noqa: E731
        stopped = []

        def stop_after_first_pass():  # the poller's first brick rows, however loaded the host is; 30 s at most
            deadline = time.time() + 30
            while time.time() < deadline and not (d / "brick.tsv").exists():
                time.sleep(0.05)
            time.sleep(0.2)
            stopped.append(time.time())
            (d / "poll.stop").touch()

        stopper = threading.Thread(target=stop_after_first_pass, daemon=True)
        stopper.start()
        t0 = time.time()
        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(
            captures, "BRICK_LOAD_S", 0.3
        ), mock.patch.object(captures.Bmc, "raw", slow), mock.patch.object(captures.signal, "signal"):
            captures.poll(d, os.getpgrp(), a, "busbar")
        stopper.join()
        self.assertLess(time.time() - stopped[0], 1.0)  # the stop is seen between reads, not after a cadence sleep
        rows = [r.split("\t") for r in (d / "brick.tsv").read_text().splitlines()]
        self.assertTrue(rows and all(r[1] == "during busbar" for r in rows), rows[:2])
        line = captures._brick_load(d, "busbar", t0)
        self.assertTrue(line.startswith("bricks during busbar: "), line)
        self.assertIsNone(captures._brick_load(d, "C9", t0))  # a pass is its own stage's
        rows = (("U8", 1.2), ("U2", 1.1))
        (d / "brick.tsv").write_text("".join(f"{time.time():.0f}\tduring busbar\t{n}\t{v}\t1.0\n" for n, v in rows))
        self.assertTrue(
            captures._brick_load(d, "busbar", t0).endswith("min Vout U2 1.100 V, U8 1.200 V")
        )  # by brick name
        mux = [c.split()[-1] for c in f.calls if c.startswith("raw 0x06 0x52 0x09 0xec 0x00")]
        self.assertEqual(mux[-1], "0x05")  # restored, also when the stop came mid-pass

    def test_poller_says_a_failing_brick_read_once_per_stage(self):
        f = Fake(self)
        f.regs["0x09 0xec 0x01"] = None  # the mux cannot be read, on every pass
        site, d = f.d / "site.tsv", f.d / "out" / "captures"
        site.write_text("brick_mux * every box\n")
        d.mkdir(parents=True)
        a = _args(ipmitool=str(f.ipmi), i2c_lock=str(f.d / "lock"), brick_mux=True, site_data=str(site))
        backstop = threading.Timer(30, (d / "poll.stop").touch)  # only if the second pass never comes
        backstop.start()
        self.addCleanup(backstop.cancel)
        passes, real_brick_pass = [], captures.brick_pass

        def brick_pass_then_stop(*args, **kwargs):
            passes.append(1)
            out = real_brick_pass(*args, **kwargs)
            if len(passes) == 2:  # stop once the second pass is done, however slow the host is
                (d / "poll.stop").touch()
            return out

        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(captures, "BRICK_LOAD_S", 0.2), f.raw_patch():
            with mock.patch.object(captures.signal, "signal"), mock.patch.object(captures, "log") as log:
                with mock.patch.object(captures, "brick_pass", brick_pass_then_stop):
                    captures.poll(d, os.getpgrp(), a, "busbar")
        said = [c.args[0] for c in log.call_args_list if c.args[0].startswith("brick mux read or select failed")]
        self.assertGreaterEqual(len(passes), 2)
        self.assertEqual(len(said), 4)  # one line per channel from the first pass, none from the later ones

    def test_run_start_pass_reads_every_brick_once_idle_with_one_line_each(self):
        f = Fake(self)
        f.regs.update({"0x09 0xec 0x01": "05", "0x09 0xc0 0x20": "16", "0x09 0xc0 0x21": "00 30"})
        for code, text in ((0x99, "DELTA"), (0x9A, "Q54"), (0x9B, "R1"), (0x9D, "2026"), (0x9E, "SN0001")):
            f.regs[f"0x09 0xc0 {code:#04x}"] = " ".join(f"{b:02x}" for b in [len(text), *text.encode()] + [0] * 20)
        with mock.patch.object(captures, "log") as log:
            f.run("run", "start", brick_mux=True)  # the run-start pass: only with the flag
            f.run("stage-start")
            f.run("stage-end")
        said = [c.args[0] for c in log.call_args_list if c.args[0].startswith(("brick", "54 V", "WARNING brick"))]
        bricks = [ln for ln in said if ln.startswith("brick U")]
        self.assertEqual([ln.split()[1] for ln in bricks], [f"U{n}" for n in range(1, 9)])
        self.assertIn(
            "MFR_ID DELTA, MFR_MODEL Q54, MFR_REVISION R1, MFR_DATE 2026, MFR_SERIAL SN0001, VOUT_MODE 0x16", bricks[0]
        )
        self.assertIn("VOUT_COMMAND 12.0000 V", bricks[0])
        self.assertEqual(len([ln for ln in said if ln.startswith("54 V rail at run start")]), 1)
        self.assertEqual(len((f.d / "out" / "captures" / "brick_id.txt").read_text().splitlines()), 9)
        self.assertEqual(len([c for c in f.calls if c.startswith("raw 0x06 0x52 0x09 0xec 0x01")]), 4)  # one pass only
        mux = [c.split()[-1] for c in f.calls if c.startswith("raw 0x06 0x52 0x09 0xec 0x00")]
        self.assertEqual(mux, ["0x01", "0x05", "0x02", "0x05", "0x04", "0x05", "0x08", "0x05"])  # restored per channel

    def test_run_start_pass_with_no_route_logs_one_skipped_line_and_a_missing_value_one_warning(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(captures, "log") as log:
            captures.run_event("run", "start", "-", t, _args(ipmitool="/nonexistent/ipmitool", brick_mux=True))
        self.assertEqual(
            [c.args[0] for c in log.call_args_list if "brick" in c.args[0]],
            ["brick reads skipped: /nonexistent/ipmitool not found"],
        )
        f = Fake(self)
        f.regs.update(
            {"0x09 0xec 0x01": "05", "0x09 0xc0 0x99": None, "0x09 0xc2 0x21": None, "0x09 0xc0 0x9a": "00"}
        )  # the last: a block read that answers with a zero length
        with mock.patch.object(captures, "log") as log:
            f.run("run", "start", brick_mux=True)
        said = [c.args[0] for c in log.call_args_list]
        warn = [ln for ln in said if ln.startswith("WARNING brick reads")]
        self.assertEqual(len(warn), 1)
        self.assertIn("U1 bus 0x09 addr 0xc0 code 0x99", warn[0])
        self.assertIn("U2 bus 0x09 addr 0xc2 code 0x21", warn[0])
        self.assertIn("U1 bus 0x09 addr 0xc0 code 0x9a", warn[0])  # an empty answer is not a value
        self.assertIn("MFR_MODEL not read", next(ln for ln in said if ln.startswith("brick U1")))
        self.assertEqual(len([ln for ln in said if ln.startswith("brick U")]), 8)  # the run went on
        with tempfile.TemporaryDirectory() as t, mock.patch.object(
            captures.Bmc, "listed", return_value=False
        ), mock.patch.object(captures, "log") as log:
            captures.run_event("run", "start", "-", t, _args(ipmitool=str(f.ipmi), brick_mux=True))
        self.assertEqual(
            [c.args[0] for c in log.call_args_list if "brick" in c.args[0]],
            ["brick reads skipped: sudo -n -l does not list ipmitool raw 0x06 0x52 0x09 (the brick mux)"],
        )
        g = Fake(self)
        g.regs["0x09 0xec 0x01"] = None  # the mux cannot be read: nothing is selected or read
        with mock.patch.object(captures, "log") as log:
            g.run("run", "start", brick_mux=True)
        said = [c.args[0] for c in log.call_args_list]
        self.assertEqual(len([ln for ln in said if ln.startswith("WARNING brick reads")]), 1)
        self.assertIn("brick U1 at run start: MFR_* not read, Vout -", said)
        self.assertFalse([c for c in g.calls if c.startswith("raw 0x06 0x52 0x09 0xec 0x00")])

    def test_run_start_pass_stops_for_good_after_one_timed_out_read(self):
        f = Fake(self)
        f.regs["0x09 0xec 0x01"] = "05"
        real = f.raw

        def raw(bmc, *a, lock=True):
            r = real(bmc, *a, lock=lock)
            bmc.failed = "ipmitool rc 124" if a[2:4] == (0x09, 0xC0) and a[-1] == 0x20 else ""  # U1's VOUT_MODE hangs
            return None if bmc.failed else r

        with mock.patch.object(captures.Bmc, "raw", lambda b, *x, lock=True: raw(b, *x, lock=lock)), mock.patch.object(
            captures, "log"
        ) as log, tempfile.TemporaryDirectory() as t:
            captures._bricks(captures.Bmc(str(f.ipmi), str(f.d / "lock")), Path(t), "at run start", _args(), idle=True)
        self.assertEqual([c for c in f.calls if " 0x09 0xc2 " in c or " 0x09 0xc4 " in c], [])  # no later brick read
        mux = [c.split()[-1] for c in f.calls if c.startswith("raw 0x06 0x52 0x09 0xec 0x00")]
        self.assertEqual(mux, ["0x01", "0x05"])  # restored
        said = [c.args[0] for c in log.call_args_list]
        self.assertEqual(len([ln for ln in said if ln.startswith("WARNING brick reads")]), 1)
        self.assertEqual(len([ln for ln in said if ln.startswith("brick U")]), 8)  # the unread bricks say "not read"
        self.assertIn("brick U8 at run start: MFR_* not read, Vout -", said)
        self.assertIn("54 V rail at run start: -", said)


class TestEvidence(unittest.TestCase):
    def test_stage_aer_drop_dump_and_cpld_not_installed(self):
        f = Fake(self)
        f.chip("0000:81:00.0")
        f.chip("0000:02:00.0")
        f.run("stage-start")
        f.chip("0000:81:00.0", nonfatal=1)
        f.drop("0000:02:00.0")
        with mock.patch.object(captures, "log") as log:
            f.run("after", "mix", "fail")
        said = " ".join(c.args[0] for c in log.call_args_list)
        for s in ("chips lost during mix: 02:00.0 (tray 1)", "CPLD dump: not installed", "SEL saved:"):
            self.assertIn(s, said)
        self.assertTrue(list((f.d / "out" / "captures").glob("drop_*_tray1.txt")))
        self.assertIn("AER FAIL 81:00.0 (tray 4): nonfatal +1 during busbar", f.run("stage-end", "busbar"))

    def test_vr_pg_fall_two_polls_in_a_row(self):
        d = Fake(self).d
        rows = ["100 400 400 400 400 50 ff ff ff ff", "102 400 400 400 400 50 ff 7f ff ff"]
        rows += ["104 400 400 400 400 50 ff ERR ff ff", "106 400 400 400 400 50 ff 7f ff ff"]
        rows += ["108 400 400 400 400 50 3f ff ff ff", "110 400 400 400 400 50 ff ff ff ff"]
        (d / "power.tsv").write_text("\n".join(rows) + "\n")
        out = captures._power_lines(d, {"t0": 0}, "busbar", {})
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].startswith("12V FAIL tray 2 (41:00.0-48:00.0): vr_pg 7f from"), out)
        self.assertEqual(captures._power_lines(d, {"t0": 0}, "busbar", {"resets": [105]}), [])  # near a reset
        self.assertEqual(captures.vr_pg_fell(d, 0), {2: ("102", "7f")})  # what stops a running part
        (d / "state.json").write_text(json.dumps({"resets": [105]}))
        self.assertEqual(captures.vr_pg_fell(d, 0), {})

    def test_load_line_from_the_power_poll(self):
        d = Path(tempfile.mkdtemp())
        psu_air = "900 900 900 900 25 41"
        rows = [
            f"100 400 410 420 430 1600 ff ff ff ff {psu_air}",
            f"102 600 610 620 630 2400 ff ff ff ff {psu_air[:-2]}47",
        ]
        (d / "power.tsv").write_text("\n".join(rows) + "\n")
        (d / "chips.tsv").write_text("101\t0000:41:00.0\t180.5\t200.0\n103\t0000:01:00.0\t90.0\t95.0\n")
        self.assertEqual(
            captures.load_line(d, 0, "mix"),
            "LOAD mix: tray sum mean 2.06 kW, peak 2.46 kW; tray 1/2/3/4 mean 500/510/520/530 W; outlet air peak 47 C; "
            "peak chip 180 W (0000:41:00.0, tray 2)",
        )
        self.assertEqual((d / "load.txt").read_text().count("LOAD mix"), 1)
        self.assertEqual(captures.load_line(d, 200, "mix"), "")


class TestCpldDumpAndWrites(unittest.TestCase):
    """The CPLD dump runs only from --cpld-dump at its pinned sha256, once per drop, under the I2C lock; no write
    happens without its flag."""

    def setUp(self):
        self.f = Fake(self)
        self.tool = self.f.d / "cpld_dump.sh"
        self.tool.write_text("echo dump $1\n")
        self.bmc = captures.Bmc(str(self.f.ipmi), str(self.f.d / "lock"))
        self.ran = []

    def _run_tool(self, argv, timeout, cwd=None):
        with open(self.bmc.lock, "a") as other:  # the lock must be held by the dump while the tool runs
            with self.assertRaises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.ran.append(argv[-1])
        self.argv = argv
        return 0, f"dump {argv[-1]}\n", ""

    def dump(self, st, trays=(3,), pin=None, root=lambda c: (c, ""), **kw):
        args = _args(**{"cpld_dump": str(self.tool), **kw})
        pin = pin or captures.hashlib.sha256(self.tool.read_bytes()).hexdigest()
        with mock.patch.object(captures, "CPLD_DUMP_SHA256", pin), mock.patch.object(
            captures, "root_cmd", root
        ), mock.patch.object(captures, "run_with_timeout", self._run_tool), self.f.raw_patch():
            return captures._cpld_dump(self.bmc, st, self.f.d, list(trays), args)

    def test_pinned_tool_runs_its_read_actions_once_per_drop_under_the_lock(self):
        st = {}
        out = self.dump(st)
        self.assertTrue(out.startswith("CPLD dump saved: "), out)
        self.assertEqual(self.ran, list(captures.CPLD_DUMP_ACTIONS))
        self.assertTrue(set(self.ran) <= {"DIAG", "PSU", "UBBQ", "BOTH"})
        self.assertIn("not run (same event", self.dump(st))  # the same drop: no second dump
        self.assertEqual(len(self.ran), len(captures.CPLD_DUMP_ACTIONS))
        self.assertTrue(self.dump(st, trays=(1,)).startswith("CPLD dump saved: "))  # a new drop
        restores = [c for c in self.f.calls if c.split()[5:7] == ["0x00", "0x50"]]
        self.assertEqual(len(restores), 2 * len(captures.HSC_BUS))  # index 0x50 written back after each dump

    def test_a_tool_off_its_pin_is_refused_and_absent_is_not_installed(self):
        out = self.dump({}, pin="0" * 64)
        self.assertTrue(out.startswith("CPLD dump: refused, "), out)
        self.assertEqual((self.ran, self.f.calls), ([], []))
        self.assertEqual(captures.CPLD_DUMP_SHA256, "ad0f966b78ba9f810f8add56e0942bad2b9bd02c434d0d66eb3ba687de89fc14")
        self.tool.chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": f"{self.f.d}:{os.environ['PATH']}"}):  # never found from PATH
            self.assertEqual(self.dump({}, cpld_dump=None), "CPLD dump: not installed (no --cpld-dump)")
        self.tool.unlink()
        self.assertEqual(self.dump({}, pin="0" * 64), f"CPLD dump: not installed ({self.tool} missing)")
        self.assertEqual((self.ran, self.f.calls), ([], []))

    def test_no_dump_while_another_holds_the_lock(self):
        with open(self.bmc.lock, "a") as other, mock.patch.object(captures, "LOCK_WAIT_S", 0), mock.patch.object(
            captures.sensors, "LOCK_WAIT_S", 0
        ):
            fcntl.flock(other, fcntl.LOCK_EX)
            out = self.dump({})
        self.assertIn("CPLD dump not run: the I2C lock", out)
        self.assertEqual((self.ran, self.f.calls), ([], []))

    def test_no_dump_without_root_or_a_bmc_route(self):
        self.assertTrue(self.dump({}, root=lambda c: (None, "")).startswith("CPLD dump not run: no root"))
        self.bmc = captures.Bmc("/nonexistent/ipmitool", str(self.f.d / "lock"))
        self.assertTrue(self.dump({}).startswith("CPLD dump not run: "))
        self.assertEqual((self.ran, self.f.calls), ([], []))

    def test_hang_guard_removes_only_with_its_flag(self):
        self.f.chip("0000:c1:00.0")
        remove = self.f.pci / "0000:c1:00.0" / "remove"
        with mock.patch.object(captures, "PCI", self.f.pci), mock.patch.object(captures.os, "geteuid", lambda: 0):
            self.assertEqual(captures._remove("0000:c1:00.0", _args()), "not removed (--hang-guard off)")
            self.assertFalse(remove.exists())
            self.assertEqual(captures._remove("0000:c1:00.0", _args(hang_guard=True)), "removed from PCIe")
        self.assertEqual(remove.read_text(), "1")

    def test_no_write_without_a_flag(self):
        self.f.chip("0000:02:00.0")
        for t in captures.HSC_BUS:  # every HSC answers with faults latched: a clear would be due
            for a in captures.HSC_ADDRS:
                self.f.set(t, a, 0x79, "40 08")
        self.f.run("run", "start")
        self.f.run("stage-start")
        self.f.drop("0000:02:00.0")
        with mock.patch.object(captures, "root_cmd", lambda c: (c, "")):
            self.f.run("after", "mix", "fail", cpld_dump=str(self.tool))  # a drop, the tool off its pin
            self.f.run("reset", "C2")
            self.f.run("stage-end")
        writes = [c for c in self.f.calls if c.startswith("raw 0x06 0x52") and c.split()[5] == "0x00"]
        self.assertEqual(writes, [])
        self.assertFalse((self.f.d / "out" / "captures" / "cpld").exists())

    def test_each_cpld_index_is_written_back_as_read_and_the_tool_is_killed_at_90_s(self):
        for bus in captures.HSC_BUS.values():
            self.f.regs[f"{bus:#04x} {captures.TRAY_CPLD:#04x} 0x50"] = "07"
        self.dump({})
        restores = [c.split()[-1] for c in self.f.calls if c.split()[5:7] == ["0x00", "0x50"]]
        self.assertEqual(restores, ["0x07"] * len(captures.HSC_BUS))
        self.assertEqual(self.argv[:4], ["timeout", "-s", "KILL", "90"])

    def test_at_most_four_dumps_a_run(self):
        st = {}
        out = [self.dump(st, trays=t) for t in ((1,), (2,), (3,), (4,), (1, 2))]
        self.assertEqual([o.startswith("CPLD dump saved: ") for o in out], [True] * 4 + [False])


class TestSudoListing(unittest.TestCase):
    LISTING = """Matching Defaults entries for u on h:
    env_reset

User u may run the following commands on h:
    (ALL : ALL) ALL
    (root) NOPASSWD: /usr/bin/ipmitool raw 0x06 0x52 *, /usr/bin/ipmitool sel list,
        !/usr/bin/ipmitool raw 0x06 0x52 0x09 0x99, /usr/bin/uptime it's
    (ALL) NOPASSWD: /usr/bin/dmesg ""
    (operator) NOPASSWD: ALL
"""

    def setUp(self):
        from diag import common

        self.common = common
        fresh_sudo_cache(self)
        self.calls = []

    def run_(self, argv, **kw):
        self.calls.append(argv)
        out = self.LISTING if argv == ["sudo", "-n", "-l"] else ""
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    def patched(self):
        return (
            mock.patch.object(subprocess, "run", self.run_),
            mock.patch.object(os, "geteuid", return_value=1000),
            mock.patch.object(shutil, "which", lambda c: f"/usr/bin/{c}"),
        )

    def test_the_listing_answers_each_command_by_its_rules(self):
        p1, p2, p3 = self.patched()
        with p1, p2, p3:
            ok = lambda *c: self.common.sudo_allows(list(c))  # noqa: E731
            self.assertTrue(ok("ipmitool", "raw", "0x06", "0x52", "0x11"))
            self.assertTrue(ok("ipmitool", "sel", "list"))
            self.assertFalse(ok("ipmitool", "sel", "clear"), "no rule for these arguments")
            self.assertFalse(ok("ipmitool", "raw", "0x06", "0x52", "0x09", "0x99"), "the last matching rule is a `!`")
            self.assertTrue(ok("uptime", "it's"), "a quote in a rule is a character, not shell quoting")
            self.assertTrue(ok("dmesg"))
            self.assertFalse(ok("dmesg", "-C"), '"" is no arguments')
            self.assertFalse(ok("journalctl"), "(operator) is not root; (ALL : ALL) ALL asks for a password")


class TestListedCase(unittest.TestCase):
    """sudo matches arguments case-sensitively and a node's list mixes cases: lower-case bus and address bytes
    (0x0d), upper-case PMBus codes (0x7C). Every raw call must be sent in a spelling the list has."""

    HSC2 = "79 58 55 57 59 88 8C 8B 97 46 4A FA FB A6 AF".split()
    HSC1 = "7A 7B 7C 7D 7E 80".split()
    CPLD = ("19", "1E", "1e", "2D")

    @classmethod
    def mixed(cls) -> list[str]:
        """The raw rules of a list that spells the tray buses, addresses and CPLD registers in lower case and the HSC
        and brick register codes in upper case; trays 3 and 4 also have their CPLD rows with an upper-case bus."""
        rows = []
        for bus in ("0x11", "0x13", "0x0d", "0x0f"):
            for addr in ("0x40", "0x42"):
                rows += [f"{bus} {addr} 0x02 0x{c}" for c in cls.HSC2] + [f"{bus} {addr} 0x01 0x{c}" for c in cls.HSC1]
            rows += [f"{bus} 0x80 0x01 0x{c}" for c in cls.CPLD]
        rows += [f"{b} 0x80 0x01 0x{c}" for b in ("0x0D", "0x0F") for c in cls.CPLD]
        rows += ["0x09 0xec 0x01"] + [f"0x09 0xec 0x00 0x{1 << i:02x}" for i in range(8)] + ["0x09 0xec 0x00 0x00"]
        rows += [f"0x09 {a} 0x02 0x{c}" for a in ("0xc0", "0xc2") for c in ("8B", "8C", "8D")]
        rows += ["0x01 0x80 0x02 0x02", "0x01 0x80 0x03 0x08"]
        return [f"raw 0x06 0x52 {r}" for r in rows]

    def setUp(self):
        from diag import common, hsc

        self.common, self.hsc = common, hsc
        fresh_sudo_cache(self)
        self.sent, self.denied = [], []
        self.euid = 1000
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def sudo(self, rules: list[str]):
        """subprocess.run for a non-root user whose list is *rules*: `sudo -n -l` prints it, `sudo -n ipmitool raw ...`
        runs only on an exact, case-sensitive match of a listed rule, else exits 1 as sudo does."""
        listing = "User u may run the following commands on h:\n" + "".join(
            f"    (root) NOPASSWD: /usr/bin/ipmitool {r}\n" for r in rules
        )

        def run(argv, **kw):
            if argv == ["sudo", "-n", "-l"]:
                return subprocess.CompletedProcess(argv, 0, stdout=listing, stderr="")
            self.sent.append(argv)
            if argv[:3] == ["sudo", "-n", "ipmitool"] and " ".join(argv[3:]) in rules:
                words = argv[3:]
                n = int(words[5], 16) if len(words) > 6 else 1  # a read's count; a mux call answers one byte
                return subprocess.CompletedProcess(argv, 0, stdout=" ".join(["00"] * (n or 1)) + "\n", stderr="")
            self.denied.append(argv)
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="sudo: a password is required")

        return (
            mock.patch.object(subprocess, "run", run),
            mock.patch.object(os, "geteuid", lambda: self.euid),
            mock.patch.object(shutil, "which", lambda c: f"/usr/bin/{c}"),
        )

    def run_with(self, rules, fn):
        p1, p2, p3 = self.sudo(rules)
        with p1, p2, p3:
            out = fn()
        return out

    def bmc(self):
        return captures.Bmc(lock=str(self.tmp / "i2c.lock"))

    def test_the_mixed_list_allows_every_hsc_register_of_trays_1_to_4(self):
        got = self.run_with(self.mixed(), lambda: captures.read_regs(self.bmc(), list(captures.REG)))
        self.assertEqual(len(got), 8)
        self.assertEqual(self.denied, [])
        for key, regs in got.items():
            self.assertTrue(all(v is not None for v in regs.values()), (key, regs))
        sent = {tuple(a[4:7]) for a in self.sent}
        self.assertIn(("0x06", "0x52", "0x0d"), sent, "tray 3's bus byte is lower case, as listed")
        self.assertNotIn(("0x06", "0x52", "0x0D"), sent)
        self.assertTrue(any(a[-1] == "0x7C" for a in self.sent), "the register code is upper case, as listed")

    def test_the_hsc_check_reads_status_word_and_input_on_every_tray(self):
        def read():
            return {
                (t, a): (
                    self.hsc._read_register(t, a, self.hsc.STATUS_WORD),
                    self.hsc._read_register(t, a, self.hsc.STATUS_INPUT),
                )
                for t in self.hsc.HSC_BUS
                for a in self.hsc.HSC_ADDRS
            }

        got = self.run_with(self.mixed(), read)
        self.assertEqual(self.denied, [])
        self.assertEqual(len(got), 8)
        self.assertTrue(all(w is not None and i is not None for w, i in got.values()), got)

    def test_the_brick_mux_and_brick_reads_are_allowed(self):
        def go():
            bmc = self.bmc()
            ok = all(bmc.listed("raw", *self.common.raw_argv(*a)) for a in captures.BRICK_SUDO)
            mux = [bmc.raw(0x06, 0x52, captures.BRICK_BUS, captures.BRICK_MUX, 0x01)]
            mux += [bmc.raw(0x06, 0x52, captures.BRICK_BUS, captures.BRICK_MUX, 0x00, 1 << ch) for ch in range(4)]
            mux += [bmc.read(captures.BRICK_BUS, a, (c, 2)) for a in (0xC0, 0xC2) for c in (0x8B, 0x8C, 0x8D)]
            return ok, mux

        ok, mux = self.run_with(self.mixed(), go)
        self.assertTrue(ok, "the pass's own gate sees the mux as listed")
        self.assertEqual(self.denied, [])
        self.assertTrue(all(m is not None for m in mux), mux)

    def test_an_all_lower_case_list_gets_lower_case_bytes(self):
        rules = [r.lower() for r in self.mixed()]
        got = self.run_with(rules, lambda: captures.read_regs(self.bmc(), list(captures.REG)))
        self.assertEqual(self.denied, [])
        self.assertTrue(all(v is not None for regs in got.values() for v in regs.values()))
        self.assertTrue(any(a[-1] == "0x7c" for a in self.sent) and not any(a[-1] == "0x7C" for a in self.sent))

    def test_a_list_with_only_upper_case_codes_is_not_sent_upper_case_buses(self):
        rules = [r for r in self.mixed() if " 0x0D " not in r and " 0x0F " not in r]  # the only trays-3-4 rows: lower
        self.run_with(rules, lambda: captures.read_regs(self.bmc(), ["STATUS_WORD", "STATUS_INPUT"], trays=(3, 4)))
        self.assertEqual(self.denied, [])
        self.assertEqual({a[6] for a in self.sent}, {"0x0d", "0x0f"})

    def test_root_sends_lower_case_without_asking_sudo(self):
        self.euid = 0
        got = self.run_with(
            [],
            lambda: [self.common.raw_argv(0x06, 0x52, 0x0D, 0x40, 0x01, 0x7C), self.common.raw_argv(0x06, 0x52, 0x11)],
        )
        self.assertEqual(got, [("0x06", "0x52", "0x0d", "0x40", "0x01", "0x7c"), ("0x06", "0x52", "0x11")])
        self.assertEqual(self.sent, [], "no sudo call")

    def test_an_unlisted_call_falls_back_to_lower_case(self):
        got = self.run_with(self.mixed(), lambda: self.common.raw_argv(0x06, 0x52, 0x0D, 0x40, 0x01, 0x99))
        self.assertEqual(got, ("0x06", "0x52", "0x0d", "0x40", "0x01", "0x99"))

    def test_the_standalone_cpld_reader_sends_a_listed_spelling_on_every_tray(self):
        spec = importlib.util.spec_from_file_location("ub0_repro_t", SUITE_DIR / "galaxy" / "ub0_repro.py")
        ub0 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ub0)
        got = self.run_with(self.mixed(), lambda: ub0.cpld_read("sudo -n ipmitool"))
        self.assertEqual(self.denied, [])
        self.assertEqual(sorted(got), [1, 2, 3, 4])
        self.assertTrue(all(v is not None for regs in got.values() for v in regs.values()), got)


class TestVcore(unittest.TestCase):
    def test_sampler_reads_each_chip_until_its_stop(self):
        f = Fake(self)
        f.chip("0000:01:00.0")
        h = f.pci / "0000:01:00.0" / "hwmon" / "hwmon3"
        h.mkdir(parents=True)
        (h / "in0_input").write_text("790\n")
        c = f.pci / "0000:01:00.0" / "tenstorrent" / "tenstorrent!0"
        c.mkdir(parents=True)
        (c / "tt_aiclk").write_text("1350\n")
        threading.Timer(0.35, (f.d / "vcore.stop").touch).start()
        with mock.patch.object(captures, "PCI", f.pci):
            captures.vcore(f.d, os.getpgrp(), _args(vcore_s=0.01))  # under the 0.1 s floor: 0.1 s
        rows = (f.d / "vcore.tsv").read_text().splitlines()
        self.assertTrue(2 <= len(rows) <= 5, rows)
        self.assertEqual(rows[0].split("\t")[1:], ["0000:01:00.0", "790", "1350"])
        self.assertEqual(rows[1].split("\t")[3], "")  # AICLK every 10th sample

    def test_report_lines(self):
        d = Path(tempfile.mkdtemp()) / "captures"
        d.mkdir()
        rows = [
            f"1.0\t0000:{b}:00.0\t{v}\t1350"
            for b, vs in (("01", (700, 800)), ("02", (780, 790)), ("81", (820, 840)))
            for v in vs
        ]
        (d / "vcore.tsv").write_text("\n".join(rows) + "\n")
        (d.parent / "findings.txt").write_text("NUMERIC FAIL 02:00.0 (tray 1): bad\n")
        self.assertEqual(
            captures.vcore_lines(d),
            [
                "NUMERIC VCORE 02:00.0 (tray 1): min 780 mV, mean 785 mV over 2 samples, numeric hit (numeric verify: heavy chunk)",
                "NUMERIC VCORE 2 chips with no numeric hit: min 700 mV, mean 790 mV (numeric verify: heavy chunk)",
                "VCORE tray 1 under load (heavy chunk; mean [min-max] mV @ AICLK MHz): 01:00.0 750 [700-800] @1350, "
                "02:00.0 785 [780-790] @1350",
                "VCORE tray 4 under load (heavy chunk; mean [min-max] mV @ AICLK MHz): 81:00.0 830 [820-840] @1350",
                "VCORE box under load: 3 chips, median of chip means 785 mV (range 750-830), median AICLK 1350 MHz",
                "VCORE HIGH 81:00.0 (tray 4): mean 830 mV under load, 45 mV over the box median 785 mV (flag at +30 mV), "
                "AICLK 1350; report only",
            ],
        )

    def test_two_writers_on_one_file_are_counted_in_a_warn_line(self):
        d = Path(tempfile.mkdtemp()) / "captures"
        d.mkdir()
        a, b = "1.0\t0000:01:00.0\t790\t1350\n", "1.0\t0000:02:00.0\t800\t1350\n"
        # two samplers appending to one file: rows cut mid-line and glued to the next one
        (d / "vcore.tsv").write_text(a + b[:12] + a + b[12:] + b[:20] + "\n" + a + b)
        out = captures.vcore_lines(d)
        self.assertEqual(
            out[-1],
            "VCORE WARN: 3 vcore.tsv row(s) skipped, torn by a duplicate writer (two vcore samplers on one file)",
        )
        (d / "vcore.tsv").write_text(a + b)
        self.assertFalse([x for x in captures.vcore_lines(d) if "WARN" in x], "a clean file: no WARN")
        # a row cut short is skipped, the rows around it count
        rows = [
            "1.0\t0000:01:00.0\t790\t1350",
            "1.1\t0000:01:00.0\t0000:01:00.0\t",
            "1.2\t0000:01:00.",
            "1.3\t0000:01:00.0\t800\t",
        ]
        (d / "vcore.tsv").write_text("\n".join(rows) + "\n")
        self.assertIn(
            "VCORE tray 1 under load (heavy chunk; mean [min-max] mV @ AICLK MHz): 01:00.0 795 [790-800] @1350",
            captures.vcore_lines(d),
        )


class TestAerRate(unittest.TestCase):
    def test_kernel_events_native_and_firmware_first(self):
        lines = [
            "pcieport 0000:00:01.1: AER: Corrected error message received from 0000:41:00.0",
            "pcieport 0000:00:01.1: PCIe Bus Error: severity=Corrected, type=Physical Layer, (Receiver ID) 0000:41:00.0",
            "{3}[Hardware Error]: event severity: corrected",
            "{3}[Hardware Error]:   device_id: 0000:81:00.0",
            "{4}[Hardware Error]: event severity: fatal",
            "{4}[Hardware Error]:   device_id: 0000:81:00.0",
        ]
        self.assertEqual(aer.kernel_events(lines), {"0000:00:01.1": [1, 0], "0000:81:00.0": [1, 1]})

    def test_kernel_events_apei_lines(self):
        def apei(bdf, what="aer_status: 0x00000001, aer_mask: 0x00000000"):
            return f"tenstorrent {bdf}: AER: {what}"

        def ghes(tag, bdf, severity):
            return [
                f"{{{tag}}}[Hardware Error]: event severity: {severity}",
                f"{{{tag}}}[Hardware Error]:   device_id: {bdf}",
            ]

        a, b = "0000:c5:00.0", "0000:06:00.0"
        # APEI lines alone count one each; aer_uncor_severity makes the one before it uncorrected
        self.assertEqual(
            aer.kernel_events([apei(a)] * 3 + [apei(b), apei(b, "aer_uncor_severity: 0x00062011")]),
            {a: [3, 0], b: [0, 1]},
        )
        # a GHES record and the APEI line it prints count once; the next record resets the pairing
        lines = [*ghes(1, a, "corrected"), apei(a), *ghes(2, b, "corrected"), apei(b), apei(b)]
        self.assertEqual(aer.kernel_events(lines), {a: [1, 0], b: [2, 0]})
        # an APEI-only event, then a GHES-counted uncorrectable one: the severity line is the second's
        lines = [apei(a), *ghes(1, a, "recoverable"), apei(a), apei(a, "aer_uncor_severity: 0x00062011")]
        self.assertEqual(aer.kernel_events(lines), {a: [1, 1]})

    def test_a_count_that_went_down_restarted_and_counts_whole(self):
        before = {"0000:81:00.0": {"chip nonfatal TOTAL_ERR_NONFATAL": 5, "chip correctable TOTAL_ERR_COR": 10}}
        after = {"0000:81:00.0": {"chip nonfatal TOTAL_ERR_NONFATAL": 2, "chip correctable TOTAL_ERR_COR": 3}}
        self.assertEqual(aer.aer_lines(before, after, "x"), ["AER FAIL 81:00.0 (tray 4): corr +3, nonfatal +2 x"])

    def test_a_root_port_over_the_rate_warns(self):
        d = Fake(self).d
        rows = ["100\t0000:40:01.1\t0000:41:00.0\t3\t3", "160\t0000:40:01.1\t0000:41:00.0\t900\t900"]
        (d / "aer_min.tsv").write_text("\n".join([*rows, "160\t0000:80:01.1\t0000:81:00.0\t2\t2"]) + "\n")
        self.assertEqual(
            captures._aer_rate(d, 0, "busbar"),
            [
                "AER WARN weak PCIe link 41:00.0 (tray 2): root port 0000:40:01.1 corrected AER peak 900/min "
                "(over 500/min in 1 of 2 min, +903 in all) during busbar"
            ],
        )

    def test_port_corrected_counts_the_root_port_s_own_errors(self):
        counts = {"0000:41:00.0": {"chip correctable TOTAL_ERR_COR": 1, "root port correctable TOTAL_ERR_COR": 7}}
        self.assertEqual(aer.port_corrected(counts, ["0000:41:00.0"], Fake(self).d / "no-port"), 8)

    def test_any_new_correctable_error_on_a_chip_s_own_link_warns_at_stage_end(self):
        before = {"0000:81:00.0": {"chip correctable TOTAL_ERR_COR": 10}}
        for n, want in ((1, ["AER WARN 81:00.0 (tray 4): corr +1 x"]), (0, [])):
            with self.subTest(n=n):
                after = {"0000:81:00.0": {"chip correctable TOTAL_ERR_COR": 10 + n}}
                self.assertEqual(aer.aer_lines(before, after, "x"), want)
        # The run window keeps its own floor: the same one error is background there.
        self.assertEqual(aer.aer_check({"0000:81:00.0": {"corr": 1}}, 0.0).status, aer.PASS)


class TestJudgeBounds(unittest.TestCase):
    """The judge's thresholds at their exact edge and just past it."""

    def fake(self, warn="db 00", trip="e4 00"):
        f = Fake(self)
        for t in captures.HSC_BUS:
            for a in captures.HSC_ADDRS:
                f.set(t, a, 0x88, "80 01")  # 12.0 V
                f.set(t, a, 0x4A, warn)
                f.set(t, a, 0x46, trip)
        return f

    def test_a_vr_pg_fall_near_a_reset_is_the_resets(self):
        rows = lambda now: "".join(f"{now + s:.0f} 400 400 400 400 50 ff 7f ff ff\n" for s in (1, 3))  # noqa: E731
        for reset in (False, True):
            with self.subTest(reset=reset):
                f = self.fake()
                f.run("stage-start")
                if reset:
                    f.run("reset", "C2")
                (f.d / "out" / "captures" / "power.tsv").write_text(rows(time.time()))
                with mock.patch.object(captures, "log"):
                    out = [x for x in f.run("stage-end") if x.startswith("12V FAIL")]
                self.assertEqual(len(out), 0 if reset else 1, out)

    def test_a_tray_exactly_at_collapse_w_collapsed(self):
        d = Fake(self).d
        for w, want in ((captures.COLLAPSE_W, 1), (captures.COLLAPSE_W + 1, 0)):
            with self.subTest(w=w):
                (d / "power.tsv").write_text(f"100 600 {w} 600 600 50 ff ff ff ff\n")
                out = captures._power_lines(d, {"t0": 0}, "busbar", {})
                self.assertEqual(len(out), want, out)
                if want:
                    self.assertIn(f"12V FAIL tray 2 (41:00.0-48:00.0): Power_UBB1 {w} W", out[0])

    def test_a_feed_peak_over_the_others_median_by_more_than_peak_pct_warns(self):
        # 100 A on seven feeds; 125 A is 25% over (WARN), 120 A is 20% (not over)
        for peak, want in (("d0 07", 1), ("80 07", 0)):
            with self.subTest(peak=peak):
                f = self.fake()
                f.run("stage-start")
                for t in captures.HSC_BUS:
                    for a in captures.HSC_ADDRS:
                        f.set(t, a, 0xA6, "40 06")
                f.set(1, 0x40, 0xA6, peak)
                out = [x for x in f.run("stage-end", "C9") if "above the median" in x]
                self.assertEqual(len(out), want, out)

    def test_peak_at_warn_limit_warns(self):
        f = self.fake()
        f.run("stage-start")
        f.set(1, 0x42, 0xA6, "c0 0d")  # 3520 x 1/16 = 220 A
        out = " | ".join(f.run("stage-end", "C9"))
        self.assertIn("HSC WARN tray 1 (01:00.0-08:00.0) HSC 0x42: IOUT peak 220.0 A during C9", out)
        self.assertIn("margin to the trip 8.0 A; WARN only, not a tray verdict", out)
        self.assertNotIn("marginal", out)

    def test_vin_rows_keep_6_to_15_v_and_up_to_250_a(self):
        d = Fake(self).d
        rows = [(192, "-"), (191, "-"), (480, "-"), (481, "-"), (384, 4000), (384, 4001)]
        (d / "vin.tsv").write_text("".join(f"100\t1\t0x40\t{v}\t{i}\n" for v, i in rows))
        self.assertEqual(captures._vin_rows(d, 0), {"1:0x40": [(6.0, None), (15.0, None), (12.0, 250.0)]})

    def test_poll_keeps_the_lowest_vin_and_the_highest_iout(self):
        stop, seq = threading.Event(), [(12.0, 100.0), (11.5, 200.0), (11.8, 150.0)]

        class Bmc:
            why = ""

            def locked(self, **kw):
                return captures.nullcontext(True)

            def holder(self):
                return ""

        def read(bmc, t, a, lock=True):
            if (t, a) != (1, 0x40):
                return None
            if not seq:
                stop.set()
                return None
            v, i = seq.pop(0)
            return captures.sensors.Hsc(0, 0, v, i)

        poll = captures.sensors.Poll(step="busbar")
        with mock.patch.object(captures, "read_hsc", read), mock.patch.object(captures, "log"):
            captures.poll_hsc(Bmc(), poll, stop, period=0)
        rec = poll.steps["busbar"]
        self.assertEqual((rec.vin_min[(1, 0x40)], rec.peak_a[(1, 0x40)]), (11.5, 200.0))

    def test_stage_start_read_clears_the_peak_registers(self):
        f = self.fake()
        f.run("reset", "C2")  # the run start reads READ_IOUT_PEAK too
        f.calls.clear()
        f.run("stage-start")
        for code in ("0xa6", "0xaf"):
            self.assertEqual(len([c for c in f.calls if c.endswith(f" 0x02 {code}")]), 8, code)

    def test_a_power_row_exactly_reset_mask_s_from_a_reset_is_masked(self):
        d = Fake(self).d
        rows = [f"{t} 400 400 400 400 50 ff ff ff ff" for t in (139, 140, 141)]
        (d / "power.tsv").write_text("\n".join(rows) + "\n")
        self.assertEqual(captures.RESET_MASK_S, 40)
        self.assertEqual([r[0] for r in captures._power_rows(d, 0, [100])], ["141"])

    def test_load_exactly_load_judged_pct_is_judged(self):
        for pct, want in ((captures.LOAD_JUDGED_PCT, 1), (captures.LOAD_JUDGED_PCT - 0.1, 0)):
            with self.subTest(pct=pct):
                f = self.fake()
                f.run("stage-start")
                f.set(3, 0x42, 0x88, "64 01")  # 11.125 V: under the feed floor, over VIN_MIN_V
                out = [x for x in f.run("stage-end", load_pct=pct) if "marginal 12 V feed" in x]
                self.assertEqual(len(out), want, out)

    def test_an_implausible_oc_limit_is_not_used(self):
        for warn, want in ((5, 0), (49, 0), (50, 1), (1000, 1)):  # A; 50-1000 A is plausible
            with self.subTest(warn=warn):
                f = self.fake(warn=f"{warn & 255:02x} {warn >> 8:02x}")
                f.run("stage-start")
                f.set(1, 0x40, 0xA6, "80 3e")  # 1000 A
                out = [x for x in f.run("stage-end", "C9") if "IOUT_OC_WARN_LIMIT" in x]
                self.assertEqual(len(out), want, out)
        f = self.fake(trip="88 13")  # 5000 A: an implausible fault limit reads as not read
        f.run("stage-start")
        f.set(1, 0x40, 0xA6, "c0 0d")  # 220 A, over the 219 A warn limit
        out = [x for x in f.run("stage-end", "C9") if "IOUT_OC_WARN_LIMIT" in x]
        self.assertEqual(len(out), 1, out)
        self.assertIn("IOUT_OC_FAULT_LIMIT (46h) not read", out[0])


class TestOnceAndFlags(unittest.TestCase):
    """Evidence once per drop or reset, before any chip leaves PCIe; each write only from its own flag."""

    def hung_pair(self, f):
        for b in ("0000:02:00.0", "0000:c1:00.0"):
            f.chip(b)
        return f.pci / "0000:02:00.0" / "remove", f.pci / "0000:c1:00.0" / "remove"

    def test_the_guard_removes_only_a_hung_chip_and_only_as_root(self):
        f = Fake(self)
        ok, bad = self.hung_pair(f)
        (bad.parent / "config").write_bytes(b"\xff" * 6)
        st = {"stage": {"chips": ["0000:02:00.0", "0000:c1:00.0"]}}
        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(captures, "log"):
            with mock.patch.object(captures.os, "geteuid", lambda: 1000):
                self.assertEqual(captures._remove("0000:c1:00.0", _args(hang_guard=True)), "not removed: needs root")
            self.assertFalse(bad.exists())
            with mock.patch.object(captures.os, "geteuid", lambda: 0):
                captures._guard(st, f.d, "mix", _args(hang_guard=True))
        self.assertEqual((ok.exists(), bad.read_text()), (False, "1"))

    def test_the_poller_removes_only_a_hung_chip_and_reads_no_brick_without_the_flag(self):
        f = Fake(self)
        ok, bad = self.hung_pair(f)
        (bad.parent / "config").write_bytes(b"\xff" * 6)
        site, d = f.d / "site.tsv", f.d / "out"
        site.write_text("brick_mux * every box\n")
        d.mkdir()
        a = _args(ipmitool=str(f.ipmi), i2c_lock=str(f.d / "lock"), hang_guard=True, site_data=str(site))
        stopper = threading.Timer(0.5, (d / "poll.stop").touch)
        stopper.start()
        self.addCleanup(stopper.cancel)
        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(
            captures, "BRICK_LOAD_S", 0
        ), f.raw_patch(), mock.patch.object(captures.os, "geteuid", lambda: 0), mock.patch.object(
            captures.signal, "signal"
        ):
            captures.poll(d, os.getpgrp(), a, "mix")
        self.assertEqual((ok.exists(), bad.read_text()), (False, "1"))
        self.assertFalse([c for c in f.calls if " 0x09 0xec " in c])

    def test_stage_and_sample_brick_passes_need_the_flag_and_a_site_row(self):
        f = Fake(self)
        site = f.d / "site.tsv"
        site.write_text("brick_mux * every box\n")
        f.run("stage-start")  # the run-start pass reads the bricks on every box
        f.calls.clear()
        f.run("stage-start", site_data=str(site))
        f.run("stage-end", site_data=str(site))
        self.assertFalse([c for c in f.calls if " 0x09 0xec " in c])
        other = f.d / "other.tsv"
        other.write_text("# rows\nbrick_mux other-host why\n")
        f.run("stage-start", brick_mux=True, site_data=str(other))
        self.assertFalse([c for c in f.calls if " 0x09 0xec " in c])  # a row for another host does not count
        f.run("stage-start", brick_mux=True, site_data=str(site))
        self.assertTrue([c for c in f.calls if " 0x09 0xec " in c])
        for kw, want in (
            ({"site_data": str(site)}, False),
            ({"brick_mux": True}, False),
            ({"brick_mux": True, "site_data": str(site)}, True),
        ):
            f.calls.clear()
            with f.raw_patch(), mock.patch("builtins.print"), mock.patch.object(captures, "log"):
                captures.sample(_args(ipmitool=str(f.ipmi), i2c_lock=str(f.d / "lock"), **kw))
            self.assertEqual(bool([c for c in f.calls if " 0x09 0xec " in c]), want, kw)

    def test_the_poller_child_gets_each_flag_only_from_its_own(self):
        f = Fake(self)
        site = f.d / "site.tsv"
        with mock.patch.object(captures.subprocess, "Popen") as p:
            for kw in ({}, {"site_data": str(site)}, {"hang_guard": True, "brick_mux": True, "site_data": str(site)}):
                captures._poll_start({}, f.d, _args(**kw))
        flags = [[x for x in c.args[0] if x in ("--hang-guard", "--brick-mux")] for c in p.call_args_list]
        self.assertEqual(flags, [[], [], ["--hang-guard", "--brick-mux"]])

    def test_poll_stop_touches_the_stop_file_and_ends_a_child_that_ignores_it(self):
        f = Fake(self)
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        st = {"poll_pid": child.pid}
        with mock.patch.object(captures.time, "sleep"), mock.patch.object(captures, "_alive", lambda pid: True):
            captures._poll_stop(st, f.d)
        self.assertEqual(child.wait(10), -15)  # SIGTERM once the stop file went unseen
        self.assertTrue((f.d / "poll.stop").exists())
        self.assertNotIn("poll_pid", st)
        captures._poll_stop(st, f.d)  # nothing started: nothing to do

    def test_clear_faults_skips_an_hsc_that_did_not_answer(self):
        f = Fake(self)
        f.set(2, 0x40, 0x79, None)
        f.run("stage-start", hsc_clear=True)
        bus = f"{captures.HSC_BUS[2]:#04x} 0x40 "
        self.assertEqual((len(f.clears()), [c for c in f.clears() if bus in c]), (7, []))

    def test_the_guard_drops_a_chip_the_poller_saw_mid_reset_once_it_answers_again(self):
        f = Fake(self)
        for b in ("0000:02:00.0", "0000:03:00.0"):
            f.chip(b)  # 04:00.0 was taken off PCIe by the guard: no chip, no config space
        (f.pci / "0000:02:00.0" / "config").write_bytes(b"\x52\x1e\x00\xb1")  # was ffffffff in the reset, answers now
        (f.pci / "0000:03:00.0" / "config").write_bytes(b"\xff" * 6)  # still hung after the reset
        rows = (f"1700000000\t0000:{b}\tnot removed (--hang-guard off)\n" for b in ("02:00.0", "03:00.0", "04:00.0"))
        (f.d / "hung.tsv").write_text("".join(rows))
        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(captures, "log") as log:
            captures._guard({}, f.d, "mix", _args())
        said = " ".join(c.args[0] for c in log.call_args_list)
        self.assertEqual(
            [b for b in ("02:00.0", "03:00.0", "04:00.0") if f"hang guard: 0000:{b}" in said], ["03:00.0", "04:00.0"]
        )

    def test_a_drops_evidence_comes_once_and_before_the_guard_takes_a_chip_off_pcie(self):
        f = Fake(self)
        _, bad = self.hung_pair(f)
        f.chip("0000:41:00.0")
        f.run("stage-start")
        order = []
        ev = lambda *a: order.append(("evidence", a[3], a[4]))  # noqa: E731
        rm = lambda b, a: order.append(("remove", b)) or "removed"  # noqa: E731
        with mock.patch.object(captures, "_evidence", ev), mock.patch.object(captures, "_remove", rm):
            f.run("after", "mix", "pass")  # clean: no evidence
            f.drop("0000:02:00.0")
            (bad.parent / "config").write_bytes(b"\xff" * 6)
            f.run("after", "mix", "-", hang_guard=True)
            f.run("after", "mix", "-")  # the same tray: not again
            f.run("reset", "C2")
            f.run("reset", "C2")  # the same reset step: not again
        self.assertEqual(order[:2], [("evidence", "the end of mix", [1]), ("remove", "0000:c1:00.0")])
        self.assertEqual([o[1] for o in order if o[0] == "evidence"], ["the end of mix", "the C2 reset"])


class TestCli(unittest.TestCase):
    def test_sample_and_a_poller_that_stops(self):
        f = Fake(self)
        env = {**os.environ, "PYTHONPATH": str(SUITE_DIR)}
        flags = ["--ipmitool", str(f.ipmi), "--i2c-lock", str(f.d / "lock")]
        cli = lambda *a, **k: subprocess.run(
            [sys.executable, "-m", "diag.captures", *a, *flags], env=env, cwd=SUITE_DIR, **k
        )  # noqa: E731
        out = cli("sample", capture_output=True, text=True).stdout.splitlines()
        self.assertEqual(out[0], f"#route ok {f.ipmi}")
        self.assertEqual(out[1].split("\t")[1:], ["1", "0x40", "0x88", "0"])
        o = f.d / "out"
        cli("stage-start", "busbar", "-", str(o), check=True)
        pid = json.loads((o / "captures" / "state.json").read_text())["poll_pid"]
        rows = [o / "captures" / "vin.tsv", o / "captures" / "power.tsv"]
        deadline = time.time() + 15 * captures.POWER_S  # the poller's first sweep, however loaded the host is
        while time.time() < deadline and not all(r.exists() and r.read_text().strip() for r in rows):
            time.sleep(0.1)
        cli("stage-end", "busbar", "-", str(o), check=True)
        self.assertFalse(captures._alive(pid))
        vin = (o / "captures" / "vin.tsv").read_text().splitlines()
        self.assertTrue(vin and vin[0].split("\t")[1:4] == ["1", "0x40", "0"], vin[:1])
        row = (o / "captures" / "power.tsv").read_text().splitlines()[0].split()
        self.assertEqual(len(row), 17)
        # t, sensors 0x35-0x38 and 0x60, vr_pg trays 1-4, then 0x31-0x34, 0x1E, 0x1F, 0x3E: the order readers expect
        self.assertEqual(row[1:], ["100"] * 4 + ["20"] + ["00"] * 4 + ["200"] * 4 + ["10"] * 3)


if __name__ == "__main__":
    unittest.main()
