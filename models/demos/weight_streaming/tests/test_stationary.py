# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Host-side coverage for local ownership and the two full-K writer argument layouts."""
import unittest
from dataclasses import replace

from models.demos.weight_streaming.config import chip_stream, stationary_stream
from models.demos.weight_streaming.schedule import lane_cycles, lanes, local_weights


class TestStationaryStream(unittest.TestCase):
    def test_galaxy_owns_every_expert_locally(self):
        shape = (8, 4)
        sc = stationary_stream(shape)
        groups = lanes(shape, sc)
        self.assertTrue(local_weights(groups))
        self.assertFalse(sc.place)
        expected = [[divmod(i, 4)] for i in range(32)]
        for group in groups:
            self.assertEqual(lane_cycles(group), expected)
        self.assertTrue(local_weights(lanes((1, 1), chip_stream())))

    def test_forwarded_weights(self):
        shape = (8, 4)
        for size in (4, 8, 32):
            cycles = [[divmod(i, 4) for i in range(start, start + size)] for start in range(0, 32, size)]
            sc = replace(stationary_stream(shape), cycles=cycles)
            self.assertFalse(local_weights(lanes(shape, sc)))
        with self.assertRaises(ValueError):
            local_weights(lanes((1, 2), replace(chip_stream(), cycles=[[(0, 0), (0, 1)]])))

    def test_writer_reads(self):
        sc = stationary_stream((8, 4), fk_t4=True, fk_t4_reads=32)
        self.assertIsNone(sc.fixed_gather_depth())
        fixed = replace(sc, fk_fixed_reads=True)
        self.assertEqual(fixed.fixed_gather_depth(), 32)
        for invalid in (dict(fk_feed=True), dict(fk_t4=False), dict(fk_t4_reads=0), dict(fk_t4_reads=[32] * 4)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                replace(fixed, **invalid).fixed_gather_depth()
