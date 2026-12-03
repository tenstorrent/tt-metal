#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""galaxy/: the Blackhole galaxy device programs, without a device.

Each program is started as a script from galaxy/ or imported by its flat name with
galaxy/ on sys.path, so every import it makes must be a galaxy/ module, the standard
library, or one of the device stack's own packages. The modules that need no device
package at import time must import cleanly here.
"""

from __future__ import annotations

import ast
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
GALAXY_DIR = TESTS_DIR.parent / "health_check_test_suite" / "galaxy"
sys.path.insert(0, str(GALAXY_DIR))

DEVICE_PACKAGES = {"numpy", "torch", "ttexalens", "ttnn", "tt_umd", "yaml"}
FILES = sorted(GALAXY_DIR.glob("*.py"))
LOCAL = {f.stem for f in FILES}


def imports(path):
    """(top-level imports, all imports) of a file, by root package."""
    top, every = set(), set()
    for n in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(n, ast.Import):
            names = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom) and not n.level:
            names = [n.module]
        else:
            continue
        roots = {m.split(".")[0] for m in names}
        every |= roots
        if n.col_offset == 0:
            top |= roots
    return top, every


class GalaxyPrograms(unittest.TestCase):
    def test_imports_stay_inside(self):
        self.assertGreater(len(FILES), 20)
        for f in FILES:
            out = imports(f)[1] - LOCAL - DEVICE_PACKAGES - set(sys.stdlib_module_names)
            self.assertEqual(out, set(), f"{f.name} imports outside galaxy/")

    def test_no_path_tricks(self):
        sibling = "sys.path.append(os.path.dirname(os.path.realpath(__file__)))"
        for f in FILES:
            lines = [l.strip() for l in f.read_text().splitlines() if "sys.path" in l]
            for l in lines:
                self.assertTrue(l.startswith(sibling), f"{f.name}: {l}")

    def test_import_without_device(self):
        for f in FILES:
            if imports(f)[0] & DEVICE_PACKAGES:
                continue
            with self.subTest(module=f.stem):
                importlib.import_module(f.stem)

    def test_tray_of_bdf(self):
        import chunk_sched as cs

        self.assertEqual(
            [cs.tray_of(b) for b in ("0000:01:00.0", "0000:41:00.0", "0000:c1:00.0", "0000:88:00.0", "zz")],
            [1, 2, 3, 4, None],
        )

    def test_classify_compares_the_wrong_values_not_only_their_places(self):
        import numeric_capture as nc

        first = [((0, 1), 2.5), ((3, 4), "nan")]
        self.assertEqual(nc.classify([first, list(first), list(first)]), "written-wrong")
        self.assertEqual(nc.classify([first, [((0, 1), 2.5), ((3, 4), 7.0)], list(first)]), "transient")
        self.assertEqual(nc.classify([first, [], []]), "read-path")

    def test_fault_cut_by_tray(self):
        import load_line as ll

        with tempfile.TemporaryDirectory() as d:
            tel, faults = os.path.join(d, "c8.txt"), os.path.join(d, "fault_times.tsv")
            with open(tel, "w") as f:
                for t in (100, 110, 120):
                    for b in ("0000:01:00.0", "0000:41:00.0", "0000:c1:00.0"):
                        f.write(f"{t} {b} 50000 100000000\n")
            with open(faults, "w") as f:
                f.write("115\tTRAY DOWN tray 2 lost\n118\tHANG all_gather\n")
            first, box = ll.fault_cut(tel, faults)
        self.assertEqual(first, {"0000:41:00.0": 115.0, "0000:01:00.0": 118.0, "0000:c1:00.0": 118.0})
        self.assertEqual(box, 115.0)

    def test_probe_target_bdf_keeps_the_bus(self):
        import exalens_probe as ep

        self.assertTrue(ep.same_bdf("0000:41:00.0", "41:00.0"))
        self.assertTrue(ep.same_bdf("0000:C1:00.0", "c1:00.0"))
        self.assertFalse(ep.same_bdf("0000:02:00.0", "41:00.0"))  # both end in 00.0
        self.assertFalse(ep.same_bdf(None, "0000:02:00.0"))

    def _arc_send(self, body, cids, timeout_s=10):
        """quiet_clock.arc_send with *body* as the sender program; returns its record and the sender's pid."""
        import quiet_clock as qc

        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "sender.py")
            with open(fake, "w") as f:
                f.write("import os, sys, time\nopen(__file__ + '.pid', 'w').write(str(os.getpid()))\n" + body)
            with mock.patch.object(qc, "__file__", fake):
                rec = qc.arc_send(cids, qc.MSG_GO_LONG_IDLE, timeout_s=timeout_s)
            with open(fake + ".pid") as f:
                return rec, int(f.read())

    def test_arc_send_counts_what_the_sender_reports(self):
        body = 'print(\'ARC {"chip": 3}\')\nprint(\'ARC {"chip": 4, "error": "exit code 0x1"}\')\n'
        rec, _ = self._arc_send(body, [3, 4])
        self.assertEqual(rec, {"sent": 1, "failed": [{"chip": 4, "error": "exit code 0x1"}]})
        rec, _ = self._arc_send("sys.exit('no tt_umd')\n", [3])
        self.assertEqual((rec["sent"], rec["failed"]), (0, []))
        self.assertIn("no tt_umd", rec["error"])

    def test_arc_send_stops_a_late_sender_before_returning(self):
        body = "print('ARC {\"chip\": 3}', flush=True)\ntime.sleep(60)\nprint('ARC {\"chip\": 4}', flush=True)\n"
        rec, pid = self._arc_send(body, [3, 4], timeout_s=2)
        self.assertEqual(rec["sent"], 1)
        self.assertIn("timeout", rec["error"])
        with self.assertRaises(ProcessLookupError):  # killed and reaped: its chip 4 request can never land
            os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()
