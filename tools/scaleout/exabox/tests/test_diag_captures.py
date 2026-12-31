#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""diag/captures.py on a fake ipmitool, journalctl and sysfs (no BMC, no chip): capture_events WARNs lines of note
and names their chips, a read that cannot run SKIPs, nothing votes; and the captures CLI around each stage."""

from __future__ import annotations

import argparse
import contextlib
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

from diag import aer, captures, sudo  # noqa: E402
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
    def capture(self, run, now=None, before=None) -> Phase:
        phase = Phase(name="captures", gates=False)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(captures, "run", run):
            captures.capture_events(phase, False, Path(d), now or datetime(2026, 11, 20, tzinfo=timezone.utc), before)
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

    def test_sel_records_are_named_by_tray_or_host(self):
        sel = "   3 | 11/20/2026 | 10:05:00 | Voltage UBB2 | Upper Critical going high | Asserted\n" + SEL
        lines = self.capture(fake_run({"ipmitool": (0, sel), "journalctl": (0, "")})).checks[0].data["lines"]
        self.assertTrue(lines[0].startswith("tray 3 (c1:00.0-c8:00.0): "), lines)
        self.assertTrue(lines[1].startswith("host: "), lines)

    def test_a_power_sensor_name_with_an_underscore_still_names_its_tray(self):
        sel = "   3 | 11/20/2026 | 10:05:00 | Power_UBB1 | Lower Critical going low | Asserted\n"
        lines = self.capture(fake_run({"ipmitool": (0, sel), "journalctl": (0, "")})).checks[0].data["lines"]
        self.assertTrue(lines[0].startswith("tray 2 (41:00.0-48:00.0): "), lines)

    def test_records_in_the_start_snapshot_are_old_even_when_dated_today(self):
        old = "4 | 11/20/2026 | 09:00:00 | Voltage UBB0 | Lower Critical going low | Asserted"
        new = "5 | 11/20/2026 | 10:30:00 | Voltage UBB0 | Lower Critical going low | Asserted"
        run = fake_run({"ipmitool": (0, old + "\n" + new + "\n"), "journalctl": (0, "")})
        sel = self.capture(run, before=[old]).checks[0]
        self.assertEqual(sel.data["lines"], ["tray 1 (01:00.0-08:00.0): " + new])
        clean = self.capture(run, before=[old, new]).checks[0]
        self.assertEqual((clean.status, clean.data["lines"]), (PASS, []))

    def test_a_machine_check_in_the_kernel_log_warns(self):
        kern = "2026-11-20T10:02:00 h kernel: mce: [Hardware Error]: Machine check events logged\n" + KERNEL
        kernel = self.capture(fake_run({"ipmitool": (0, ""), "journalctl": (0, kern)})).checks[1]
        self.assertEqual((kernel.status, len(kernel.data["lines"])), (WARN, 3))
        self.assertIn("Machine check", kernel.data["lines"][0])

    def test_without_root_or_sudo_both_scans_skip_and_say_why(self):
        run = fake_run({"sudo": (1, "sudo: a password is required")})
        with mock.patch.object(captures.os, "geteuid", lambda: 1000):
            phase = self.capture(run)
        self.assertEqual([c.status for c in phase.checks], [SKIP, SKIP])
        self.assertTrue(all("password is required" in c.details for c in phase.checks))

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
    SINCE = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    HOT = "   3 | 11/28/2026 | 10:30:00 | Temperature PWRBRK_Temp | Upper Critical going high | Asserted"
    OLD = "   2 | 11/20/2026 | 10:30:00 | Temperature PCIe_RT_Temp | Upper Critical going high | Asserted"
    COOL = "   4 | 11/28/2026 | 10:35:00 | Temperature PWRBRK_Temp | Upper Critical going high | Deasserted"

    def thermal(self, sel: str | None, offset: float | None = 0, before: list[str] | None = None) -> Phase:
        """The SEL read as *sel*, the BMC clock *offset* seconds from the host's, the SEL at the start as *before*."""
        phase = Phase(name="psu_ac")
        with (
            mock.patch.object(captures, "_read", lambda cmd, dry: (sel, "" if sel is not None else "no BMC")),
            mock.patch.object(captures, "bmc_clock_offset", lambda dry: offset),
        ):
            captures.check_sel_thermal(phase, self.SINCE, False, before)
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

    def test_a_record_dated_before_the_run_started_is_not_counted(self):
        early = self.HOT.replace("10:30:00", "08:00:00")  # the same day, an hour before the start
        (c,) = self.thermal("\n".join([early, self.HOT])).checks
        self.assertEqual((c.status, c.details.startswith("1 SEL temperature trip(s)")), (WARN, True))
        (c,) = self.thermal(early).checks
        self.assertEqual((c.status, c.details), (PASS, "0 SEL temperature trip(s) since the run began"))

    def test_a_bmc_clock_hours_off_is_measured_and_named(self):
        ahead = 8 * 3600  # the BMC's clock reads 8 h ahead of the host's
        late = self.HOT.replace("10:30:00", "17:30:00")  # BMC time: 9:30 on the host's clock, after the start
        (c,) = self.thermal("\n".join([self.HOT, late]), offset=ahead).checks
        self.assertEqual(c.status, WARN)
        self.assertTrue(c.details.startswith("1 SEL temperature trip(s)"), c.details)
        self.assertIn("17:30:00", c.details)
        self.assertTrue(
            c.details.endswith("(BMC clock ahead of the host by 8h00m: SEL times are the BMC's)"), c.details
        )

    def test_an_unknown_bmc_clock_is_printed_not_guessed(self):
        (c,) = self.thermal(self.HOT, offset=None).checks
        self.assertEqual(c.status, PASS)
        self.assertIn("0 SEL temperature trip(s)", c.details)
        self.assertIn("BMC clock unknown and no SEL read at the start", c.details)
        (c,) = self.thermal("\n".join([self.OLD, self.HOT]), offset=None, before=[self.OLD]).checks
        self.assertEqual(c.status, WARN)
        self.assertTrue(c.details.startswith("1 SEL temperature trip(s)"), c.details)
        self.assertIn("BMC clock unknown: records counted only if not in the SEL at the start", c.details)

    def test_bmc_clock_offset_reads_the_sel_time(self):
        now = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
        for out, want in (
            ("11/28/2026 17:00:00\n", 8 * 3600),
            ("11/28/2026 08:59:00", -60),
            ("garbage", None),
            (None, None),
        ):
            with self.subTest(out=out), mock.patch.object(captures, "_read", lambda cmd, dry: (out, "")):
                self.assertEqual(captures.bmc_clock_offset(False, now), want)


# Answers `raw 0x06 0x52 <bus> <addr> <n> <code>` with zeros, `raw 0x04 0x2d <n>` with 10 and `sel elist` with a row.
FAKE = r"""#!/usr/bin/env python3
import sys
a = sys.argv[1:]
if a[:1] == ["sel"]:
    print("1 | SEL entry")
elif a[:1] == ["sensor"]:
    print("12V_IN | 12.1 | Volts")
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
        sudo.raw_argv.cache_clear()
        case.addCleanup(sudo.raw_argv.cache_clear)
        no_rules = mock.patch.object(sudo, "sudo_rules", lambda: ())  # not the machine's own sudo list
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
        self.assertEqual(self.f.run("stage-end", "heavy"), [])  # already named
        self.f.set(1, 0x40, 0x7C, "10")
        self.assertEqual(
            self.f.run("stage-end", "heavy"),
            [
                "HSC FAIL tray 1 (01:00.0-08:00.0) HSC 0x40: VIN_UV_FAULT latched during heavy "
                "(clear before; STATUS_INPUT 0x00 -> 0x10, STATUS_WORD 0x0000 -> 0x0000)"
            ],
        )

    def test_stage_ends_keep_what_the_health_check_judges_trays_from(self):
        self.f.run("stage-start")
        self.f.set(2, 0x40, 0x79, "40 00")  # OFF
        self.f.set(4, 0x42, 0x7C, None)  # STATUS_INPUT: no answer
        self.f.run("stage-end", "busbar")
        end = captures.hsc_record(self.f.d / "out")
        self.assertEqual(len(end), 1)
        self.assertEqual(end[0]["step"], "busbar")
        self.assertEqual(end[0]["trips"], {"2:0x40": {"flags": ["OFF"], "steps": ["busbar"]}})
        self.assertEqual(list(end[0]["unread"]), ["4:0x42"])
        self.assertNotIn("4:0x42", end[0]["read"])
        self.assertIn("2:0x40", end[0]["read"])
        self.f.run("stage-end", "heavy")  # a stage end of its own: one more record
        self.assertEqual([r["step"] for r in captures.hsc_record(self.f.d / "out")], ["busbar", "heavy"])

    def test_a_trip_is_kept_with_the_part_whose_read_set_it(self):
        self.f.run("stage-start")
        self.f.run("before", "part_mix")
        self.f.set(2, 0x40, 0x79, "40 00")
        self.f.run("after", "part_mix", "FAIL")
        self.f.run("stage-end", "busbar")
        (rec,) = captures.hsc_record(self.f.d / "out")
        self.assertEqual(rec["trips"]["2:0x40"]["steps"], ["part_mix"])

    def test_no_record_without_a_run(self):
        self.assertEqual(captures.hsc_record(self.f.d / "nothing"), [])

    def test_every_stage_end_logs_each_feed_peak_and_its_warn_and_trip(self):
        self.f.run("stage-start")
        self.f.set(1, 0x40, 0xA6, "b8 0b")  # 3000 x 1/16 = 187.5 A, under the 219 A warn
        self.f.set(1, 0x42, 0xA6, "d8 0d")  # 221.5 A, over the warn
        with mock.patch.object(captures, "log") as lg:
            found = self.f.run("stage-end", "heavy")
        self.assertFalse([x for x in found if "HSC peak" in x], found)  # information: never a finding of the run
        live = (self.f.d / "out" / "captures" / "peaks.live").read_text().splitlines()  # what the caller's run log gets
        self.assertEqual(len(live), 2, live)
        self.assertTrue(
            live[0].startswith("stage-end\theavy\tHSC peak after heavy: IOUT peak A (A6h) t1/0x40 187.5 "), live
        )
        self.assertTrue(
            live[1].startswith("stage-end\theavy\tHSC peak vs limits after heavy, A (A6h of 4Ah warn / 46h trip): ")
        )
        said = [c.args[0] for c in lg.call_args_list]
        peak = [x for x in said if x.startswith("HSC peak after heavy: IOUT peak A (A6h) ")]
        self.assertEqual(len(peak), 1, said)
        self.assertRegex(peak[0], r"IOUT peak A \(A6h\) t1/0x40 187\.5 t1/0x42 221\.5 .*; TEMP peak C \(AFh\) t1/0x40 ")
        vs = [x for x in said if x.startswith("HSC peak vs limits after heavy")]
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
        f2.run("reset", "restart", hsc_clear=True)
        f2.run("stage-start", hsc_clear=True)
        self.assertEqual(len(f2.clears()), 8)
        f3 = Fake(self)
        f3.set(2, 0x40, 0x79, "40 00")
        f3.run("reset", "restart", hsc_clear=True)
        self.assertFalse(f3.clears())

    def test_no_route_reads_nothing(self):
        a = _args(ipmitool="/nonexistent/ipmitool")
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(captures.run_event("stage-start", "busbar", "-", t, a), [])
            self.assertEqual(captures.run_event("stage-end", "busbar", "-", t, a), [])


class TestEvidence(unittest.TestCase):
    def test_stage_aer_drop_and_dump(self):
        f = Fake(self)
        f.chip("0000:81:00.0")
        f.chip("0000:02:00.0")
        f.run("stage-start")
        f.chip("0000:81:00.0", nonfatal=1)
        f.drop("0000:02:00.0")
        with mock.patch.object(captures, "log") as log:
            f.run("after", "mix", "fail")
        said = " ".join(c.args[0] for c in log.call_args_list)
        for s in ("chips lost during mix: 02:00.0 (tray 1)", "SEL saved:"):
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


class TestLoadLow(unittest.TestCase):
    """LOAD LOW: a tray whose chips stayed under 80% of their own limits in the load window (WARN only)."""

    def setUp(self):
        self.f = Fake(self)
        self.d = self.f.d / "out" / "captures"
        self.d.mkdir(parents=True)
        self.chips = [captures.expected_bdf(1, a) for a in range(1, 9)]
        for b in self.chips:
            self.f.chip(b)

    def limit(self, bdf, watts):
        h = self.f.pci / bdf / "hwmon" / "hwmon0"
        h.mkdir(parents=True, exist_ok=True)
        (h / "power1_max").write_text(f"{int(watts * 1e6)}\n")

    def poll(self, watts, n=10, t0=100, early=None):
        """chips.tsv: *early* W for the first 4 s (the ramp), *watts* after, one row per chip every 2 s."""
        rows = [
            f"{t0 + 2 * i}\t{b}\t{early if early and 2 * i < 4 else watts}\t50.0" for i in range(n) for b in self.chips
        ]
        (self.d / "chips.tsv").write_text("\n".join(rows) + "\n")

    def judge(self, t0=100):
        with mock.patch.object(captures, "PCI", self.f.pci), mock.patch.object(captures, "log") as log:
            return captures.load_low(self.d, t0, "mix"), [c.args[0] for c in log.call_args_list]

    def test_low_load_warns_and_names_the_tray(self):
        for b in self.chips:
            self.limit(b, 200)
        self.poll(100, early=190)  # the ramp is high, the load never gets there
        out, _ = self.judge()
        self.assertEqual(len(out), 1)
        self.assertIn("LOAD LOW WARN tray 1 (", out[0])
        self.assertIn("800 W (50%) of their own power limits' sum 1600 W", out[0])
        self.assertIn(captures.tray_bdfs(1), out[0])

    def test_planned_load_is_quiet(self):
        for b in self.chips:
            self.limit(b, 200)
        self.poll(170, early=20)  # a slow ramp does not count against the load
        self.assertEqual(self.judge(), ([], []))

    def test_samples_before_the_load_are_ignored(self):
        for b in self.chips:
            self.limit(b, 200)
        self.poll(20, n=3, t0=0)  # the quiet before the load: not the load's samples
        self.assertEqual(self.judge(t0=100), ([], []))

    def test_unread_limit_or_few_samples_is_not_judged_and_said(self):
        for b in self.chips[:-1]:  # one chip's limit unreadable
            self.limit(b, 200)
        self.poll(100)
        out, said = self.judge()
        self.assertEqual(out, [])
        self.assertIn("LOAD LOW not judged, tray 1", said[0])
        for b in self.chips:
            self.limit(b, 200)
        self.poll(100, n=4)  # 4 rows, the first 5 s the ramp: one sample left, under LOAD_MIN_N
        out, said = self.judge()
        self.assertEqual((out, len(said)), ([], 1))

    def test_after_event_judges_only_a_passed_part_load(self):
        for b in self.chips:
            self.limit(b, 200)
        self.poll(100, t0=0)
        (self.d / "state.json").write_text(
            json.dumps(
                {
                    "run": {},
                    "dropped": [],
                    "stage": {"t0": 0, "part": ["mix", 0], "last": {}, "since": "x", "pset": {}, "chips": self.chips},
                }
            )
        )
        for status, n in (("pass", 1), ("fail", 0), ("skip", 0)):
            self.assertEqual(len(self.f.run("after", "mix", status)), n, status)

    def test_core_checks_have_no_load_to_reach(self):
        for b in self.chips:
            self.limit(b, 200)
        self.poll(100, t0=0)
        for step, n in (("part_heavy", 1), *((c, 0) for c in captures.CORE_CHECKS)):
            stage = {"t0": 0, "part": [step, 0], "last": {}, "since": "x", "pset": {}, "chips": self.chips}
            (self.d / "state.json").write_text(json.dumps({"run": {}, "dropped": [], "stage": stage}))
            self.assertEqual(len(self.f.run("after", step, "pass")), n, step)

    def test_a_chip_with_no_samples_is_not_judged_and_said(self):
        for b in self.chips:
            self.limit(b, 200)
        self.chips = self.chips[:-1]  # the eighth chip never shows up in the poll
        self.poll(100)
        out, said = self.judge()
        self.assertEqual(out, [])
        self.assertIn("LOAD LOW not judged, tray 1", said[0])

    def test_after_event_judges_only_the_step_the_load_marked(self):
        for b in self.chips:
            self.limit(b, 200)
        self.poll(100, t0=0)
        stage = {"t0": 0, "part": ["mix", 0], "last": {}, "since": "x", "pset": {}, "chips": self.chips}
        (self.d / "state.json").write_text(json.dumps({"run": {}, "dropped": [], "stage": stage}))
        self.assertEqual(self.f.run("after", "other", "pass"), [])

    def test_load_event_moves_the_part_start_past_the_quiet(self):
        (self.d / "state.json").write_text(json.dumps({"run": {}, "stage": {"t0": 0, "part": ["mix", 1.0]}}))
        self.f.run("load", "mix", "60")
        self.assertGreater(json.loads((self.d / "state.json").read_text())["stage"]["part"][1], 1.0)


class TestWrites(unittest.TestCase):
    """No write happens without its flag."""

    def setUp(self):
        self.f = Fake(self)

    def test_no_write_without_a_flag(self):
        self.f.chip("0000:02:00.0")
        for t in captures.HSC_BUS:  # every HSC answers with faults latched: a clear would be due
            for a in captures.HSC_ADDRS:
                self.f.set(t, a, 0x79, "40 08")
        self.f.run("run", "start")
        self.f.run("stage-start")
        self.f.drop("0000:02:00.0")
        with mock.patch.object(captures, "root_cmd", lambda c: (c, "")):
            self.f.run("after", "mix", "fail")
            self.f.run("reset", "restart")
            self.f.run("stage-end")
        writes = [c for c in self.f.calls if c.startswith("raw 0x06 0x52") and c.split()[5] == "0x00"]
        self.assertEqual(writes, [])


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
        from diag import sudo

        self.sudo_mod = sudo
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
            ok = lambda *c: self.sudo_mod.sudo_allows(list(c))  # noqa: E731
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
        register codes in upper case; trays 3 and 4 also have their CPLD rows with an upper-case bus."""
        rows = []
        for bus in ("0x11", "0x13", "0x0d", "0x0f"):
            for addr in ("0x40", "0x42"):
                rows += [f"{bus} {addr} 0x02 0x{c}" for c in cls.HSC2] + [f"{bus} {addr} 0x01 0x{c}" for c in cls.HSC1]
            rows += [f"{bus} 0x80 0x01 0x{c}" for c in cls.CPLD]
        rows += [f"{b} 0x80 0x01 0x{c}" for b in ("0x0D", "0x0F") for c in cls.CPLD]
        return [f"raw 0x06 0x52 {r}" for r in rows]

    def setUp(self):
        from diag import hsc, sudo

        self.sudo_mod, self.hsc = sudo, hsc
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
            lambda: [
                self.sudo_mod.raw_argv(0x06, 0x52, 0x0D, 0x40, 0x01, 0x7C),
                self.sudo_mod.raw_argv(0x06, 0x52, 0x11),
            ],
        )
        self.assertEqual(got, [("0x06", "0x52", "0x0d", "0x40", "0x01", "0x7c"), ("0x06", "0x52", "0x11")])
        self.assertEqual(self.sent, [], "no sudo call")

    def test_an_unlisted_call_falls_back_to_lower_case(self):
        got = self.run_with(self.mixed(), lambda: self.sudo_mod.raw_argv(0x06, 0x52, 0x0D, 0x40, 0x01, 0x99))
        self.assertEqual(got, ("0x06", "0x52", "0x0d", "0x40", "0x01", "0x99"))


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
                    f.run("reset", "restart")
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
                out = [x for x in f.run("stage-end", "heavy") if "above the median" in x]
                self.assertEqual(len(out), want, out)

    def test_peak_at_warn_limit_warns(self):
        f = self.fake()
        f.run("stage-start")
        f.set(1, 0x42, 0xA6, "c0 0d")  # 3520 x 1/16 = 220 A
        out = " | ".join(f.run("stage-end", "heavy"))
        self.assertIn("HSC WARN tray 1 (01:00.0-08:00.0) HSC 0x42: IOUT peak 220.0 A during heavy", out)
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
        f.run("reset", "restart")  # the run start reads READ_IOUT_PEAK too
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

    def test_an_implausible_oc_limit_is_not_used(self):
        for warn, want in ((5, 0), (49, 0), (50, 1), (1000, 1)):  # A; 50-1000 A is plausible
            with self.subTest(warn=warn):
                f = self.fake(warn=f"{warn & 255:02x} {warn >> 8:02x}")
                f.run("stage-start")
                f.set(1, 0x40, 0xA6, "80 3e")  # 1000 A
                out = [x for x in f.run("stage-end", "heavy") if "IOUT_OC_WARN_LIMIT" in x]
                self.assertEqual(len(out), want, out)
        f = self.fake(trip="88 13")  # 5000 A: an implausible fault limit reads as not read
        f.run("stage-start")
        f.set(1, 0x40, 0xA6, "c0 0d")  # 220 A, over the 219 A warn limit
        out = [x for x in f.run("stage-end", "heavy") if "IOUT_OC_WARN_LIMIT" in x]
        self.assertEqual(len(out), 1, out)
        self.assertIn("IOUT_OC_FAULT_LIMIT (46h) not read", out[0])


class TestOnceAndFlags(unittest.TestCase):
    """Evidence once per drop or reset, before the hang guard; each write only from its own flag."""

    def hung_pair(self, f):
        for b in ("0000:02:00.0", "0000:c1:00.0"):
            f.chip(b)
        return f.pci / "0000:02:00.0", f.pci / "0000:c1:00.0"

    def test_the_poller_names_only_a_hung_chip(self):
        f = Fake(self)
        _, bad = self.hung_pair(f)
        (bad / "config").write_bytes(b"\xff" * 6)
        d = f.d / "out"
        d.mkdir()
        a = _args(ipmitool=str(f.ipmi), i2c_lock=str(f.d / "lock"))
        stopper = threading.Timer(0.5, (d / "poll.stop").touch)
        stopper.start()
        self.addCleanup(stopper.cancel)
        with mock.patch.object(captures, "PCI", f.pci), f.raw_patch(), mock.patch.object(captures.signal, "signal"):
            captures.poll(d, os.getpgrp(), a, "mix")
        self.assertEqual([ln.split("\t")[1] for ln in (d / "hung.tsv").read_text().splitlines()], ["0000:c1:00.0"])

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
            f.chip(b)  # 04:00.0 is gone from PCIe: no chip, no config space
        (f.pci / "0000:02:00.0" / "config").write_bytes(b"\x52\x1e\x00\xb1")  # was ffffffff in the reset, answers now
        (f.pci / "0000:03:00.0" / "config").write_bytes(b"\xff" * 6)  # still hung after the reset
        rows = (f"1700000000\t0000:{b}\n" for b in ("02:00.0", "03:00.0", "04:00.0"))
        (f.d / "hung.tsv").write_text("".join(rows))
        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(captures, "log") as log:
            captures._guard({}, f.d, "mix", _args())
        said = " ".join(c.args[0] for c in log.call_args_list)
        self.assertEqual(
            [b for b in ("02:00.0", "03:00.0", "04:00.0") if f"hang guard: 0000:{b}" in said], ["03:00.0", "04:00.0"]
        )

    def guard(self, f, root: bool, rules=(), **kw) -> str:
        """The guard's log on a chip that reads all ones, with or without --no-hang-guard and root (or the sudo *rules*);
        its WARN lines in self.warned."""
        f.chip("0000:03:00.0")
        (f.pci / "0000:03:00.0" / "config").write_bytes(b"\xff" * 8)
        (f.d / "hung.tsv").unlink(missing_ok=True)
        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(captures, "log") as log, mock.patch.object(
            captures.os, "geteuid", lambda: 0 if root else 1000
        ), mock.patch.object(captures, "HANG_CONFIRM_S", 0), mock.patch.object(sudo, "sudo_rules", lambda: rules):
            self.warned = captures._guard({"stage": {"chips": ["0000:03:00.0"]}}, f.d, "mix", _args(**kw))
        return " ".join(c.args[0] for c in log.call_args_list)

    def test_the_hang_guard_saves_the_chips_state_then_takes_it_off_pcie(self):
        f = Fake(self)
        f.chip("0000:03:00.0")
        (f.pci / "0000:03:01.1" / "config").write_bytes(b"\x52\x1e\x00\x00")
        said = self.guard(f, True)  # on by default
        self.assertEqual(self.warned, [])
        self.assertEqual((f.pci / "0000:03:00.0" / "remove").read_text(), "1")
        state = (f.d / "hung_0000:03:00.0.txt").read_text()
        self.assertIn("chip 0000:03:00.0 config space:\nffffffff ffffffff", state)
        self.assertIn("upstream port 0000:03:01.1 config space", state)
        self.assertIn("hang guard: 0000:03:00.0 (tray ", said)
        self.assertIn("removed from PCIe", said)

    def test_hold_mode_keeps_the_hung_chip_reachable(self):
        f = Fake(self)
        f.chip("0000:03:00.0")
        (f.pci / "0000:03:00.0" / "config").write_bytes(b"\xff" * 8)
        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(captures.os, "geteuid", lambda: 0):
            with mock.patch.dict(captures.os.environ, {"HOLD_ACTIVE": "1"}):
                how = captures._remove("0000:03:00.0", f.d, _args(hang_guard=True))
        self.assertIn("hold mode", how)
        self.assertFalse((f.pci / "0000:03:00.0" / "remove").exists())
        self.assertFalse((f.d / "removed.txt").exists())

    def test_a_chip_the_guard_removed_is_not_reported_as_lost(self):
        f = Fake(self)
        f.chip("0000:02:00.0")
        f.chip("0000:81:00.0")
        f.run("stage-start")
        f.drop("0000:02:00.0")
        cap = f.d / "out" / "captures"
        (cap / "removed.txt").write_text("0000:02:00.0\n")  # what _remove writes
        with mock.patch.object(captures, "_evidence") as ev, mock.patch.object(captures, "log") as log:
            f.run("after", "mix", "-")
        ev.assert_not_called()
        self.assertNotIn("chips lost", " ".join(c.args[0] for c in log.call_args_list))
        f.run("reset", "restart")
        self.assertFalse((cap / "removed.txt").exists())  # the reset brings it back

    def test_the_hang_guard_is_on_by_default_and_has_an_opt_out(self):
        self.assertTrue(_args().hang_guard)
        ap = argparse.ArgumentParser()
        captures.add_args(ap)
        self.assertFalse(ap.parse_args(["--no-hang-guard"]).hang_guard)
        self.assertTrue(ap.parse_args(["--hang-guard"]).hang_guard)

    def test_without_root_the_hang_guard_removes_through_sudo_tee(self):
        f = Fake(self)
        with mock.patch.object(captures, "run_with_timeout", return_value=(0, "1", "", False)) as tee:
            self.guard(f, False, rules=((True, "", ()),))
        self.assertEqual(tee.call_args.args[0], ["sudo", "-n", "tee", str(f.pci / "0000:03:00.0" / "remove")])
        self.assertEqual(self.warned, [])
        self.assertEqual((f.d / "removed.txt").read_text(), "0000:03:00.0\n")

    def test_the_hang_guard_opt_out_stops_nothing_and_is_no_warning(self):
        f = Fake(self)
        said = self.guard(f, True, hang_guard=False)
        self.assertFalse((f.pci / "0000:03:00.0" / "remove").exists())
        self.assertEqual(list(f.d.glob("hung_*")), [])
        self.assertIn("--no-hang-guard", said)
        self.assertEqual(self.warned, [])

    def test_the_hang_guard_without_root_skips_with_a_warn_naming_bdf_and_tray(self):
        f = Fake(self)
        said = self.guard(f, False)
        self.assertFalse((f.pci / "0000:03:00.0" / "remove").exists())
        self.assertEqual(list(f.d.glob("hung_*")), [])
        self.assertIn("hang guard: 0000:03:00.0 (tray ", said)
        self.assertIn("needs root", said)
        (warn,) = self.warned
        self.assertTrue(warn.startswith("WARN hang guard skipped for 0000:03:00.0 (tray "), warn)
        self.assertIn("needs root", warn)
        self.assertNotIn("FAIL", warn)

    def test_the_hang_guard_skips_with_a_warn_where_sysfs_refuses_and_says_it_once(self):
        f = Fake(self)
        f.chip("0000:03:00.0")
        (f.pci / "0000:03:00.0" / "config").write_bytes(b"\xff" * 8)
        (f.pci / "0000:03:00.0" / "remove").mkdir()  # a write to it raises OSError
        st = {"stage": {"chips": ["0000:03:00.0"]}}
        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(captures, "log"), mock.patch.object(
            captures.os, "geteuid", lambda: 0
        ), mock.patch.object(captures, "HANG_CONFIRM_S", 0):
            first = captures._guard(st, f.d, "mix", _args())
            again = captures._guard(st, f.d, "mix", _args())
        self.assertEqual(len(first), 1)
        self.assertIn("0000:03:00.0 (tray ", first[0])
        self.assertTrue(first[0].startswith("WARN "))
        self.assertEqual(again, [])

    def test_the_after_event_returns_the_guards_warn(self):
        f = Fake(self)
        f.chip("0000:03:00.0")
        (f.pci / "0000:03:00.0" / "config").write_bytes(b"\xff" * 8)
        f.run("stage-start")
        with mock.patch.object(captures.os, "geteuid", lambda: 1000), mock.patch.object(
            captures, "log"
        ), mock.patch.object(sudo, "sudo_rules", lambda: ()):
            lines = f.run("after", "mix", "pass")
        self.assertEqual(len([ln for ln in lines if ln.startswith("WARN hang guard skipped for 0000:03:00.0")]), 1)

    def test_a_chip_that_answers_again_during_the_confirm_wait_is_not_removed(self):
        f = Fake(self)
        f.chip("0000:03:00.0")
        cfg = f.pci / "0000:03:00.0" / "config"
        cfg.write_bytes(b"\xff" * 8)
        wake = lambda _s: cfg.write_bytes(b"\x52\x1e\x00\x00\x00\x00")  # noqa: E731
        with mock.patch.object(captures, "PCI", f.pci), mock.patch.object(captures.os, "geteuid", lambda: 0):
            with mock.patch.object(captures.time, "sleep", wake):
                how = captures._remove("0000:03:00.0", f.d, _args(hang_guard=True))
        self.assertEqual(how, "not removed: answers again")
        self.assertFalse((f.pci / "0000:03:00.0" / "remove").exists())

    def test_the_poller_removes_a_hung_chip_by_default(self):
        f = Fake(self)
        _, bad = self.hung_pair(f)
        (bad / "config").write_bytes(b"\xff" * 6)
        d = f.d / "out"
        d.mkdir()
        a = _args(ipmitool=str(f.ipmi), i2c_lock=str(f.d / "lock"))
        stopper = threading.Timer(0.5, (d / "poll.stop").touch)
        stopper.start()
        self.addCleanup(stopper.cancel)
        with mock.patch.object(captures, "PCI", f.pci), f.raw_patch(), mock.patch.object(
            captures.signal, "signal"
        ), mock.patch.object(captures.os, "geteuid", lambda: 0), mock.patch.object(captures, "HANG_CONFIRM_S", 0):
            captures.poll(d, os.getpgrp(), a, "mix")
        self.assertEqual((bad / "remove").read_text(), "1")
        self.assertIn("removed from PCIe", (d / "hung.tsv").read_text())
        self.assertFalse((f.pci / "0000:02:00.0" / "remove").exists())

    def test_a_drops_evidence_comes_once(self):
        f = Fake(self)
        _, bad = self.hung_pair(f)
        f.chip("0000:41:00.0")
        f.run("stage-start")
        order = []
        ev = lambda *a: order.append(("evidence", a[3], a[4]))  # noqa: E731
        with mock.patch.object(captures, "_evidence", ev):
            f.run("after", "mix", "pass")  # clean: no evidence
            f.drop("0000:02:00.0")
            (bad / "config").write_bytes(b"\xff" * 6)
            f.run("after", "mix", "-")
            f.run("after", "mix", "-")  # the same tray: not again
            f.run("reset", "restart")
            f.run("reset", "restart")  # the same reset step: not again
        self.assertEqual(order[0], ("evidence", "the end of mix", [1]))
        self.assertEqual([o[1] for o in order if o[0] == "evidence"], ["the end of mix", "the restart reset"])


class TestTripDump(unittest.TestCase):
    """A new HSC status bit, or an HSC FAIL at stage end, asks for the CPLD dump on its tray, before any recovery."""

    def test_a_new_status_bit_after_a_step_and_a_fail_at_stage_end_each_dump_their_tray(self):
        f = Fake(self)
        f.run("stage-start")
        f.set(2, 0x42, 0x79, "40 00")  # OFF
        with mock.patch.object(captures, "_cpld_dump", return_value="done") as dump:
            f.run("after", "mix", "-")
            f.run("after", "mix", "-")  # no new bit: not again
        self.assertEqual([c.args[3] for c in dump.call_args_list], [[2]])
        self.assertTrue(dump.call_args.args[5])  # a trip, not a lost chip
        f.set(4, 0x40, 0x79, "40 00")
        with mock.patch.object(captures, "_cpld_dump", return_value="done") as dump:
            out = f.run("stage-end", "mix")
        self.assertTrue(any("HSC FAIL" in x for x in out))
        self.assertEqual([c.args[3] for c in dump.call_args_list], [[2, 4]])

    def test_no_trip_no_dump(self):
        f = Fake(self)
        f.run("stage-start")
        with mock.patch.object(captures, "_cpld_dump") as dump:
            f.run("after", "mix", "-")
            f.run("stage-end", "mix")
        dump.assert_not_called()


class TestCpldDump(unittest.TestCase):
    """The CPLD dump hook: off without a script path, once per drop event with one, saved beside a sensor snapshot."""

    def setUp(self):
        self.f = Fake(self)
        self.tool = self.f.d / "dump.sh"
        self.tool.write_text("")
        self.runs, self.st = [], {}

    def dump(self, trays, root=True, present=(), **kw) -> str:  # *present*: the chips on PCIe; the rest are missing
        def run_with_timeout(argv, timeout, **k):
            if argv[-1] == "sensor":
                return 0, "12V_IN | 12.1 | Volts\n", "", False
            self.runs.append(argv[-1])
            return 0, f"page dump {argv[-1]}\n", "", False

        bmc = captures.Bmc(ipmitool=str(self.f.ipmi), lock=str(self.f.d / "lock"))
        a = _args(cpld_dump=str(self.tool), **kw)
        with self.f.raw_patch(), mock.patch.object(captures, "run_with_timeout", run_with_timeout), mock.patch.object(
            captures, "root_cmd", lambda c: (c if root else None, "")
        ), mock.patch.object(captures, "chips", lambda: list(present)):
            return captures._cpld_dump(bmc, self.st, self.f.d, trays, a, **kw.pop("k", {}))

    def test_the_script_path_defaults_to_the_environment_and_none_is_a_no_op(self):
        with mock.patch.dict(captures.os.environ, {"HC_CPLD_DUMP": "/some/where/dump.sh"}):
            self.assertEqual(_args().cpld_dump, "/some/where/dump.sh")
        with mock.patch.dict(captures.os.environ):
            captures.os.environ.pop("HC_CPLD_DUMP", None)
            self.assertEqual(_args().cpld_dump, "")

    def test_no_script_path_reports_not_installed_and_runs_nothing(self):
        bmc = captures.Bmc(ipmitool=str(self.f.ipmi), lock=str(self.f.d / "lock"))
        self.assertEqual(
            captures._cpld_dump(bmc, self.st, self.f.d, [1], _args(cpld_dump="")),
            "CPLD dump: not installed (no --cpld-dump, no $HC_CPLD_DUMP)",
        )
        self.tool.unlink()
        self.assertIn("not installed", self.dump([1]))
        self.assertEqual((self.f.calls, self.runs), ([], []))

    def test_it_runs_once_per_drop_and_saves_the_dump_beside_a_sensor_snapshot(self):
        said = self.dump([2])
        self.assertEqual(self.runs, ["DIAG", "PSU"])
        out = self.f.d / "cpld"
        dump = next(out.glob("*_tray2.txt")).read_text()
        self.assertIn("=== DIAG\npage dump DIAG", dump)
        self.assertIn("12V_IN | 12.1", next(out.glob("*_sensors.txt")).read_text())
        self.assertIn("CPLD dump saved", said)
        self.assertEqual(
            len([c for c in self.f.calls if c.endswith(" 0x00 0x50 0x00")]), 4
        )  # each tray's page index back
        self.assertIn("not run (same event", self.dump([2]))  # the same drop: not again
        self.assertEqual(self.runs, ["DIAG", "PSU"])
        self.dump([3])  # another tray's drop: again
        self.assertEqual(self.runs, ["DIAG", "PSU", "DIAG", "PSU"])

    def test_a_busy_lock_does_not_use_up_the_event_and_a_new_stage_is_a_new_one(self):
        with mock.patch.object(captures.Bmc, "locked", lambda b, **kw: contextlib.nullcontext(False)):
            self.assertIn("was not free", self.dump([2]))
        self.assertEqual((self.st.get("cpld_open"), self.st.get("cpld_n")), ([], None))
        self.dump([2])
        self.assertEqual(self.runs, ["DIAG", "PSU"])
        self.dump([2])  # still missing in the next stage: the same drop event
        self.assertEqual(self.runs, ["DIAG", "PSU"])
        back = [b for b in captures.ALL_BDFS if captures._tray(b) == 2]
        self.dump([3], present=back)  # tray 2 is back, tray 3 drops: dumped, and tray 2 is no longer open
        self.assertEqual((self.st["cpld_open"], len(self.runs)), ([3], 4))
        self.dump([2], present=[b for b in captures.ALL_BDFS if captures._tray(b) == 3])  # tray 2 drops anew: again
        self.assertEqual((self.st["cpld_open"], len(self.runs)), ([2], 6))

    def test_a_trip_is_its_own_event_even_with_no_chip_missing(self):
        self.dump([2], present=captures.ALL_BDFS, k={"trip": True})
        self.dump([2], present=captures.ALL_BDFS, k={"trip": True})
        self.assertEqual(self.runs, ["DIAG", "PSU", "DIAG", "PSU"])

    def test_a_script_that_cannot_start_does_not_stop_the_page_index_going_back(self):
        def boom(argv, timeout, **k):
            raise OSError("no such file")

        bmc = captures.Bmc(ipmitool=str(self.f.ipmi), lock=str(self.f.d / "lock"))
        with self.f.raw_patch(), mock.patch.object(captures, "run_with_timeout", boom), mock.patch.object(
            captures, "root_cmd", lambda c: (c, "")
        ), mock.patch.object(captures, "chips", lambda: []):
            said = captures._cpld_dump(bmc, self.st, self.f.d, [2], _args(cpld_dump=str(self.tool)))
        self.assertIn("CPLD dump saved", said)
        self.assertIn("not run: OSError", next((self.f.d / "cpld").glob("*_tray2.txt")).read_text())
        self.assertEqual(len([c for c in self.f.calls if c.endswith(" 0x00 0x50 0x00")]), 4)

    def test_the_poller_is_stopped_for_the_dump_and_started_again_after(self):
        self.st["poll_pid"], self.st["poll_step"] = 123, "busbar"
        stopped = []
        with mock.patch.object(captures, "_poll_stop", lambda st, d, mode="poll": stopped.append(st.pop("poll_pid"))):
            with mock.patch.object(captures, "_poll_start") as start:
                self.dump([2])
        self.assertEqual(stopped, [123])
        start.assert_called_once()
        self.assertEqual(start.call_args.kwargs, {"step": "busbar"})

    def test_no_sudo_rule_says_so_and_runs_nothing(self):
        self.assertIn("no root, and sudo -n -l does not list", self.dump([1], root=False))
        self.assertEqual(self.runs, [])


class TestCli(unittest.TestCase):
    def test_a_poller_that_stops(self):
        f = Fake(self)
        env = {**os.environ, "PYTHONPATH": str(SUITE_DIR)}
        flags = ["--ipmitool", str(f.ipmi), "--i2c-lock", str(f.d / "lock")]
        cli = lambda *a, **k: subprocess.run(
            [sys.executable, "-m", "diag.captures", *a, *flags], env=env, cwd=SUITE_DIR, **k
        )  # noqa: E731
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
