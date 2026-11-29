#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""captures.poll ends within one HSC read of stage-end's stop file, not after a whole sweep: an 8-HSC sweep takes
~16 s, past _poll_stop's 15 s wait, so every stage start and end waited 15 s and then SIGTERMed the poll, which also
lost its last AER sample. A fake BMC, no device."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "health_check_test_suite"))
from diag import captures  # noqa: E402


class FakeBmc:
    def __init__(self, d: Path):
        self.cmd, self.d, self.reads, self.after_stop = ["fake"], d, 0, 0

    def hsc(self, t, a, reg):
        if (self.d / "poll.stop").exists():
            self.after_stop += 1
        self.reads += 1
        if self.reads == 3:  # stage-end touches the stop file mid-sweep
            (self.d / "poll.stop").touch()
        return 100

    def cpld(self, t, reg):
        return 0xFF

    def sensor(self, n):
        return "0"


class PollStop(unittest.TestCase):
    def test_stop_mid_sweep_ends_the_poll_at_once(self):
        with tempfile.TemporaryDirectory() as td:
            d, samples = Path(td), []
            bmc = FakeBmc(d)
            args = types.SimpleNamespace(ipmitool="fake", i2c_lock="", brick_mux=False)
            with mock.patch.object(captures, "Bmc", lambda *a: bmc), mock.patch.object(
                captures, "chips", lambda: []
            ), mock.patch.object(captures._AerRate, "sample", lambda self, f: samples.append(1)):
                captures.poll(d, os.getpgrp(), args, "x")
            self.assertLessEqual(bmc.after_stop, 1, "at most the started HSC's IOUT read after the stop file")
            self.assertEqual(samples, [1], "the stage's last AER sample is still taken")
            self.assertEqual(len((d / "vin.tsv").read_text().splitlines()), 2, "rows read before the stop are kept")


if __name__ == "__main__":
    unittest.main()
