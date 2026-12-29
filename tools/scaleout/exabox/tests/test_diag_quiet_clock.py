#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""galaxy/quiet_clock.py against a fake firmware clock: the quiet drops the process's max-clock vote."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "health_check_test_suite" / "galaxy"))

import quiet_clock as qc  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "health_check_test_suite"))

from diag import busbar  # noqa: E402


class FakeChips:
    """The firmware's rule: full clock while the driver holds a max-clock vote or the last clock message was busy."""

    def __init__(self, n, no_fd=(), throttled=()):
        self.vote_on = {c: c not in no_fd for c in range(n)}  # an open mesh holds the vote
        self.msg_busy = {c: c in no_fd for c in range(n)}
        self.no_fd, self.throttled, self.sent = set(no_fd), set(throttled), []

    def read(self, c):
        if c in self.throttled:  # still throttled after the load at the first read, then back to its vote
            self.throttled.discard(c)
            return 800
        return 1350 if self.vote_on[c] or self.msg_busy[c] else 800

    def send(self, cids, code):
        self.sent.append((code, sorted(cids)))
        for c in cids:
            self.msg_busy[c] = code == qc.MSG_GO_BUSY
        return dict(sent=len(cids), failed=[])

    def vote(self, cids, busy):
        done = {c for c in cids if c not in self.no_fd}
        for c in done:
            self.vote_on[c] = busy
        return done


class QuietClockTest(unittest.TestCase):
    def quiet(self, chips):
        t = [0.0]
        return qc.QuietClock(
            {c: f"0000:{0x01 + c:02x}:00.0" for c in chips.vote_on},
            read=chips.read,
            send=chips.send,
            vote=chips.vote,
            say=lambda line: None,
            cap_s=300,
            clock=lambda: t[0],
            sleep=lambda s: t.__setitem__(0, t[0] + s),
        )

    def test_a_quiet_with_the_mesh_open_reaches_idle_and_busy_restores_full_clock(self):
        chips = FakeChips(4, no_fd=(3,))
        q = self.quiet(chips)
        rec = q.settle("q1")
        self.assertEqual((rec["at_idle"], rec["never"]), (4, []))
        self.assertLess(rec["settle_s"], 1)
        clocks = q.busy("q1")
        self.assertEqual(set(clocks.values()), {1350})
        self.assertEqual(chips.sent[-1], (qc.MSG_GO_BUSY, [3]))  # only the chip with no vote to restore

    def test_a_chip_throttled_at_the_first_read_that_rises_later_reaches_idle(self):
        chips = FakeChips(4, throttled=(0,))
        rec = self.quiet(chips).settle("q1")
        self.assertEqual((rec["at_idle"], rec["never"]), (4, []))
        self.assertLess(rec["settle_s"], 1)

    def test_chips_all_throttled_at_the_first_read_stay_at_idle_through_the_quiet(self):
        chips = FakeChips(4, no_fd=(3,), throttled=(0, 1, 2, 3))
        q = self.quiet(chips)
        rec = q.settle("q1")
        self.assertEqual((rec["at_idle"], rec["never"]), (4, []))
        self.assertEqual(set(q.clocks().values()), {800})  # later in the quiet, the vote and busy message gone

    def test_a_chip_named_in_an_earlier_quiet_loses_the_vote_at_the_next_quiet(self):
        chips = FakeChips(4)
        q = self.quiet(chips)
        q.settle("q1")
        q.busy("q1")
        q.stuck[0] = 1350
        rec = q.settle("q2")
        self.assertFalse(chips.vote_on[0])
        self.assertEqual(q.read(0), 800)
        self.assertEqual((rec["at_idle"], rec["still_above_named_earlier"]), (4, []))
        self.assertEqual(chips.sent[-1], (qc.MSG_GO_LONG_IDLE, [1, 2, 3]))  # the idle request only to live chips

    def test_a_chip_named_in_an_earlier_quiet_is_not_reported_above_when_no_other_chip_is_hot(self):
        chips = FakeChips(4)
        q = self.quiet(chips)
        q.settle("q1")
        q.busy("q1")
        q.stuck[0] = 1350
        chips.throttled = {1, 2, 3}  # no poll: the first read is the one reported
        rec = q.settle("q2")
        self.assertEqual((rec["at_idle"], rec["still_above_named_earlier"]), (4, []))

    def test_a_chip_with_no_vote_named_in_an_earlier_quiet_gets_no_busy_request(self):
        chips = FakeChips(4, no_fd=(3,))
        q = self.quiet(chips)
        q.settle("q1")
        q.stuck[3] = 1350
        t0 = q.clock()
        q.busy("q1")
        self.assertLess(q.clock() - t0, qc.BUSY_WAIT_S)  # the wait for clocks to rise skips it
        rec = q.settle("q2")
        self.assertEqual((rec["at_idle"], rec["still_above_named_earlier"]), (4, []))

    def test_the_log_line_says_warn_as_the_report_does(self):
        said = []
        chips = FakeChips(2)
        q = self.quiet(chips)
        q.say = said.append
        q.send = lambda cids, code: dict(sent=0, failed=[])  # the idle request does not help
        q.vote = lambda cids, busy: set()
        for c in chips.vote_on:
            chips.msg_busy[c] = True
        q.settle("before chunk1m")
        line = next(s for s in said if s.startswith("QUIET W"))
        self.assertTrue(line.startswith("QUIET WARN before chunk1m: chip(s) not at idle clock"), line)
        self.assertIn("0000:01:00.0 (tray 1) chip 0 at 1350 MHz", line)
        self.assertNotIn("FAIL", " ".join(said))

    def test_kmd_vote_sets_only_the_read_write_fds_of_the_chips_asked(self):
        with tempfile.TemporaryDirectory() as d:
            for c in ("3", "5", "x"):
                Path(d, c).write_text("")
            fds = {
                "rw3": os.open(os.path.join(d, "3"), os.O_RDWR),
                "ro3": os.open(os.path.join(d, "3"), os.O_RDONLY | os.O_APPEND),
                "rw5": os.open(os.path.join(d, "5"), os.O_RDWR),
                "rwx": os.open(os.path.join(d, "x"), os.O_RDWR),
            }
            self.addCleanup(lambda: [os.close(f) for f in fds.values()])
            with mock.patch.object(qc, "DEV_DIR", os.path.realpath(d)), mock.patch.object(qc.fcntl, "ioctl") as io:
                self.assertEqual(qc.kmd_vote([3, 7], False), {3})
                self.assertEqual(qc.kmd_vote([3], True), {3})
        self.assertEqual([c.args[0] for c in io.call_args_list], [fds["rw3"]] * 2)
        self.assertEqual({c.args[1] for c in io.call_args_list}, {0xFA0F})
        args = [struct.unpack("<IIBBH14H", c.args[2])[:5] for c in io.call_args_list]
        self.assertEqual(args, [(40, 0, 0, 4, 0xE), (40, 0, 0, 4, 0xF)])


class StepQuietTest(unittest.TestCase):
    """The default load's quiets: each step's load is its own process, and its close leaves chips at full clock."""

    def sysfs(self, d, n):
        root = Path(d, "class", "tenstorrent")
        for c in range(n):
            dev = Path(d, "devices", f"0000:{(0x01, 0x41, 0xC1, 0x81)[c]:02x}:00.0")  # trays 1-4
            dev.mkdir(parents=True)
            (root / f"tenstorrent!{c}").mkdir(parents=True)
            (root / f"tenstorrent!{c}" / "device").symlink_to(dev)
            (root / f"tenstorrent!{c}" / "tt_aiclk").write_text("1350\n")
        return root

    def test_a_quiet_after_a_closed_step_sends_the_idle_request_and_reaches_idle(self):
        sent = []

        def send(cids, code, **_kw):  # the firmware drops to idle on the idle request
            sent.append((code, sorted(cids)))
            for c in cids:
                (root / f"tenstorrent!{c}" / "tt_aiclk").write_text("800\n")
            return dict(sent=len(cids), failed=[])

        with tempfile.TemporaryDirectory() as d:
            root = self.sysfs(d, 4)
            with mock.patch.object(qc, "arc_send", send):
                rec = busbar.settle_quiet("before chunk1m", busbar.threading.Event(), Path(d), sys.executable, 5)
        self.assertEqual(sent, [(qc.MSG_GO_LONG_IDLE, [0, 1, 2, 3])])
        self.assertEqual((rec["at_idle"], rec["never"]), (4, []))

    def test_the_idle_request_goes_to_the_node_numbers_when_a_chip_is_missing(self):
        sent = []
        with tempfile.TemporaryDirectory() as d:
            root = self.sysfs(d, 3)
            for p in (root / "tenstorrent!1").iterdir():  # chip 1's node is gone
                p.unlink()
            (root / "tenstorrent!1").rmdir()

            def send(cids, code, **_kw):
                sent.append((code, sorted(cids)))
                for c in cids:
                    (root / f"tenstorrent!{c}" / "tt_aiclk").write_text("800\n")
                return dict(sent=len(cids), failed=[])

            with mock.patch.object(qc, "arc_send", send):
                rec = busbar.settle_quiet("q", busbar.threading.Event(), Path(d), sys.executable, 5)
        self.assertEqual(sent, [(qc.MSG_GO_LONG_IDLE, [0, 2])])
        self.assertEqual((rec["at_idle"], rec["never"]), (2, []))

    def test_a_chip_past_the_cap_is_named_by_bdf_and_tray(self):
        with tempfile.TemporaryDirectory() as d:
            self.sysfs(d, 2)
            with mock.patch.object(qc, "arc_send", lambda *a, **kw: {}):
                rec = busbar.settle_quiet("q", busbar.threading.Event(), Path(d), sys.executable, 0)
        never = [(n["pci"], n["tray"], n["mhz"]) for n in rec["never"]]
        self.assertEqual(never, [("0000:01:00.0", 1, 1350), ("0000:41:00.0", 2, 1350)])

    def test_the_idle_request_runs_under_the_python_asked(self):
        with tempfile.TemporaryDirectory() as d:
            py = Path(d, "py")
            py.write_text("#!/bin/sh\necho 'ARC {\"chip\": 0}'\n")
            py.chmod(0o755)
            self.assertEqual(qc.arc_send([0], qc.MSG_GO_LONG_IDLE, python=str(py)), dict(sent=1, failed=[]))

    def test_a_stop_request_during_the_idle_send_ends_it_promptly(self):
        with tempfile.TemporaryDirectory() as d:
            py = Path(d, "py")
            py.write_text("#!/bin/sh\nexec sleep 30\n")
            py.chmod(0o755)
            stop = threading.Event()
            threading.Timer(0.3, stop.set).start()
            t0 = time.monotonic()
            rec = qc.arc_send([0], qc.MSG_GO_LONG_IDLE, python=str(py), stop=stop)
        self.assertLess(time.monotonic() - t0, 5)
        self.assertEqual(rec["sent"], 0)
        self.assertIn("stop request", rec["error"])

    def test_a_stop_during_the_settle_send_returns_no_record(self):
        with tempfile.TemporaryDirectory() as d:
            self.sysfs(d, 2)
            stop = busbar.threading.Event()
            send = lambda cids, code, stop, **_kw: (stop.set(), dict(sent=0, failed=[], error="stopped"))[1]
            with mock.patch.object(qc, "arc_send", send):
                self.assertIsNone(busbar.settle_quiet("q", stop, Path(d), sys.executable, 5))

    def test_a_stop_set_after_the_chips_reach_idle_still_returns_no_record(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.sysfs(d, 2)
            stop = busbar.threading.Event()

            def send(cids, code, stop, **_kw):  # the chips drop to idle while the stop request comes in
                stop.set()
                for c in cids:
                    (root / f"tenstorrent!{c}" / "tt_aiclk").write_text("800\n")
                return dict(sent=len(cids), failed=[])

            with mock.patch.object(qc, "arc_send", send):
                self.assertIsNone(busbar.settle_quiet("q", stop, Path(d), sys.executable, 5))

    def test_the_stage_log_line_says_warn_for_a_chip_past_the_cap(self):
        with tempfile.TemporaryDirectory() as d:
            self.sysfs(d, 2)
            lines = []
            with mock.patch.object(qc, "arc_send", lambda *a, **kw: {}), mock.patch.object(busbar, "log", lines.append):
                busbar.settle_quiet("before burst1", busbar.threading.Event(), Path(d), sys.executable, 0)
        self.assertTrue(any(ln.startswith("QUIET WARN before burst1") for ln in lines), lines)
        self.assertFalse(any("FAIL" in ln for ln in lines))


if __name__ == "__main__":
    unittest.main()
