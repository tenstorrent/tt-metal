# SPDX-License-Identifier: Apache-2.0
"""Exercise verification of the residual log, including incomplete and inconsistent traces."""

import json
import unittest

from ..report_layers import verify


class LayerLog(unittest.TestCase):
    def test_log(self):
        pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        for n in (1, 16):
            paths = (["B1"] if n == 1 else ["B1", "B2", "B4", "B8", "B16"]) + ["T128", "T4096"]
            rows = [
                dict(path=path, index=i, kind=k, passed=True, same=True, relative=0.003, pcc=0.9999, gain=1.001)
                for path in paths
                for i, k in enumerate(pattern)
            ]

            def record(row):
                return "layer reference " + json.dumps(row)

            lines = [record(r) for r in rows] + [f"verified layer outputs {len(rows)}"]
            self.assertEqual(list(verify(lines, pattern, n)), paths)
            for broken in (lines[:-1], lines[1:], lines + [lines[-1]], lines[:2] + lines[1:]):
                with self.assertRaises(ValueError):
                    verify(broken, pattern, n)
            for field, value in dict(
                path="T4096", kind="E", index=1, relative=0.04, pcc=0.999, gain=1.03, same=False, passed=False
            ).items():
                with self.subTest(field=field, n=n), self.assertRaises(ValueError):
                    verify([record({**rows[0], field: value}), *lines[1:]], pattern, n)
