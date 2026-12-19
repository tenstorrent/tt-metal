# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Timing checks without importing the adapter or opening a device."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from ..serving import timing
from ..serving.timing import Timeline, events
from ..tools.worker_report import estimate, report


class WorkerTiming(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "timing"
        self.curves = {2: ([128, 4096, 32768], [10, 20, 50])}
        worker = SimpleNamespace(
            active=(0, 1), bucket=2, advanced=1, device_chain=True, initial_positions=SimpleNamespace(max=lambda: 128)
        )
        with patch.object(timing, "monotonic_ns", side_effect=[10, 31, 45, 71, 100]):
            writer = Timeline(self.path)
            try:
                writer.append(1, 128, 0, 128, 1, 0, False)
                writer.decode(20, 128, 1, worker, True)
                worker.advanced = 2
                writer.decode(40, 128, 2, worker, False)
                writer.append(50, 256, 2, 256, 1, 0, False)
                worker.advanced = 1
                writer.decode(80, 256, 3, worker, True)
            finally:
                writer.close()

    def test_summary(self):
        data = report(events(self.path), self.curves, (0, 128), (2, 256))
        self.assertEqual(data["bucket_steps"], {2: 2})
        self.assertEqual(data["bucket_position_ranges"], {2: (128, 129)})
        self.assertEqual(data["prefill_tokens"], 128)
        self.assertEqual(data["active_decode_rows"], 4)
        self.assertEqual(data["resident_intervals"], 1)
        self.assertEqual(data["calibrated_ms"], 10)
        self.assertAlmostEqual(data["gap_including_sampler_ms"], 20 / 1e6 - 10)
        self.assertAlmostEqual(data["prefill_forward_s"], 21 / 1e9)
        self.assertEqual(list(events(self.path))[2].position, 129)
        self.assertEqual(report(events(self.path), self.curves)["resident_intervals"], 1)
        self.assertEqual(estimate(self.curves[2], 0), 10)
        self.assertEqual(estimate(self.curves[2], (4096 + 32768) // 2), 35)

    def test_intermediate_calibration(self):
        curve = ([128, 4096, 32768, 65536, 131072, 262144, 1048448], [10, 20, 50, 80, 120, 180, 600])
        self.assertEqual(estimate(curve, 65536), 80)
        self.assertEqual(estimate(curve, 98304), 100)
        self.assertEqual(estimate(curve, 196608), 150)
        self.assertEqual(estimate(curve, 1048448), 600)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            report(events(self.path), self.curves, (1, 128), (9, 256))
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            list(events(self.path))

    def test_invalid_sequence(self):
        with self.path.open("ab") as stream:
            stream.write(self.path.read_bytes()[8:])
        with self.assertRaises(ValueError):
            list(events(self.path))
