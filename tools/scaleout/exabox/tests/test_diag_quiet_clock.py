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
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "health_check_test_suite" / "galaxy"))

import quiet_clock as qc  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
