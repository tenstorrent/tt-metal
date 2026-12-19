# SPDX-License-Identifier: Apache-2.0
"""Check that evaluation tables cannot hide missing levels or increase credited solves."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from ..eval.common import score
from ..report_eval import breakdown, device_table


class Levels(unittest.TestCase):
    def test_unmarked_controls(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "decode"
            aux = root / "aux"
            plain = job / "unmarked"
            aux.mkdir()
            plain.mkdir(parents=True)
            line = "feedback B16 32768 floor=14.0008ms step=21.1445ms utilization=66.215%"
            (job / "output.log").write_text(line + "\n" + line)
            (plain / "output.log").write_text(line)
            (aux / "output.log").write_text(line.replace("B16", "B4"))
            self.assertEqual(device_table([job, aux]), {("feedback", b): {32768: 21.1445} for b in (4, 16)})
            with self.assertRaises(ValueError):
                device_table([job, job])

    def test_audit(self):
        rows = [dict(level="A", correct=True, passed=False), dict(level="B", correct=True, passed=True)]
        raw, audited = score(rows), score(rows, "passed")
        table = list(breakdown(raw, audited))
        self.assertEqual(
            [(name, before["correct"], after["correct"]) for name, before, after in table], [("A", 1, 0), ("B", 1, 1)]
        )
        with self.assertRaises(ValueError):
            list(breakdown(audited, raw))
        for key, value in dict(n=0, correct=1, rate=0.1, wilson_95=[0.5, 1]).items():
            broken = deepcopy(audited)
            broken["by_difficulty"]["A"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                list(breakdown(raw, broken))
        with self.assertRaises(ValueError):
            list(breakdown(raw, score(rows[1:])))
