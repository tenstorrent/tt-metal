# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate per-bank prompt timing against independent stage totals."""

import json
import unittest

from ..tools.bank_report import read


def records(start, rows):
    banks = [dict(sliding=1.2, experts=2.5, **{"global": 1.1}) for _ in range(8)]
    times = dict(other=0.5, attention=18.4, experts=20.0)
    floors = {k: dict(fpu=0.0, dram=0.0) for k in times}
    yield f"bank_ms {start} {rows} {json.dumps(banks)}"
    yield (
        f"chunk_parts {start} {rows} plain_ms 39 observed_ms 39.1 marker_ms 0.001 rank_spread_ms 0.1 "
        f"stage_ms {times} unions {[8]*48} floors {floors}"
    )


class BankReport(unittest.TestCase):
    def test_full(self):
        data = [*records(0, 128), *records(0, 2048), *records(2048, 2048)]
        self.assertEqual(read(data, 128)[0]["global"], 1.1)
        result = read(data, 4096)
        self.assertEqual(len(result), 8)
        self.assertEqual(result[3]["experts"], 5.0)

    def test_invalid(self):
        a, b = records(0, 2048)
        for bad in ([a], [b], [a, b], [a, a, b], [a.replace("1.1", "1.2", 1), b], [a, b, a, b]):
            with self.subTest(lines=len(bad)), self.assertRaises(ValueError):
                read(bad, 4096)
