# SPDX-License-Identifier: Apache-2.0
"""Host contract for GDP-to-DSA weight staging."""

import unittest
from types import SimpleNamespace as NS

from .next_projection import NextProjection


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.layer = NS(
            cols=3,
            readers=3,
            bfp8=False,
            rebalance=False,
            weights=NS(buffer_address=lambda: 0x200000),
            assignments=[(NS(x=i % 8, y=i // 8), *divmod(i, 3), i % 4) for i in range(24)],
        )
        self.buf = NS(buffer_address=lambda: 0xB0000)

    def test_blocks(self):
        reserved = {(i % 11, i // 11) for i in range(45)}
        for mode in ("tail", "middle", "raw"):
            lead = NextProjection(self.buf, self.layer, (52000, mode))
            slots = {}
            for index, point, bank, slot, base in lead.placement((11, 10), reserved):
                self.assertNotIn(point, reserved)
                self.assertNotIn(point, slots)
                self.assertEqual(index, bank * 3 + slot)
                slots[point] = base + 96 * slot * 2048
                lead.sources.setdefault(index, []).append(point)
            self.assertEqual(len(slots), 56 if mode == "raw" else 44)
            for index in range(24):
                cols = {21: 1, 23: 2}.get(index, 3)
                addr, first, end, *peers = lead.read(self.layer, index, cols)
                self.assertEqual(addr, self.buf.buffer_address())
                self.assertLessEqual(end, cols * 96)
                self.assertEqual(first % 32, 0)
                self.assertEqual((end - first) % 64, 0)
                for tile in range(first, end):
                    j, t = divmod(tile - first, 64)
                    expected = self.layer.weights.buffer_address() + ((index % 3) * 416 + tile) * 2048
                    self.assertEqual(slots[peers[j]] + t * 2048, expected)
                self.assertTrue(all(p == 0 for p in peers[(end - first) // 64 :]))

    def test_output(self):
        reserved = {(i % 11, i // 11) for i in range(45)}
        for mode in ("output", "both", "later"):
            lead = NextProjection(self.buf, self.layer, (52000, mode))
            pages = 64 if mode == "output" else 80
            self.assertEqual(lead.pages, pages)
            offsets = {}
            for index, point, bank, slot, base in lead.placement((11, 10), reserved):
                self.assertNotIn(point, reserved)
                self.assertNotIn(point, offsets)
                self.assertEqual(index, bank * 3 + slot)
                origin = self.layer.weights.buffer_address() + slot * (416 - 96) * 2048
                self.assertEqual((base - origin) % 2048, 0)
                offsets[point] = (base - origin) // 2048
                lead.sources.setdefault(index, []).append(point)
            self.assertEqual(len(offsets), 48)
            for index in range(24):
                cols = {21: 1, 23: 2}.get(index, 3)
                addr, first, end, peer, *unused = lead.read(self.layer, index, cols)
                self.assertEqual(unused, [0, 0])
                self.assertEqual(addr, self.buf.buffer_address())
                dst, left, right = lead.write(index)
                self.assertEqual(dst, addr)
                self.assertEqual(offsets[left] + (2 * pages - 128), 288)
                self.assertEqual(offsets[right], 416 - pages)
                if pages == 80 and cols == 3:
                    self.assertEqual((first, end, peer), (256, 288, left))
                else:
                    self.assertEqual((first, end, peer), (0, 0, 0))
            # Give both shards of each of twenty readers to different
            # expert relays. Only the projection writer signals reuse.
            targets = list(offsets)[:20] + list(offsets)[24:44]
            streams = [(i, [i], []) for i in range(40)]
            waits = lead.handoff(streams, list(range(100, 140)), targets, object())
            self.assertEqual(list(waits.values()), [(1, 0)] * 40)
            for i in range(24):
                self.assertEqual(len(lead.read(self.layer, i, {21: 1, 23: 2}.get(i, 3))), 6)
                self.assertEqual(lead.write(i)[3:], [2, 100 + i, 120 + i] if i < 20 else [0, 0, 0])

    def test_handoff(self):
        lead = NextProjection(self.buf, self.layer, (48000, "raw"))
        lead.sources = {0: [200, 201, 202], 1: [203, 204, 205], 2: [206, 241, 242]}
        streams = [((i, 0), list(range(4 * i, 4 * i + 2)), list(range(4 * i + 2, 4 * i + 4))) for i in range(10)]
        peers = list(range(100, 110))
        region = object()
        waits = lead.handoff(streams, peers, list(range(200, 240)), region)
        self.assertIs(lead.relays, region)
        self.assertEqual(waits[(0, 0)], (2, 2))
        self.assertEqual(waits[(1, 0)], (2, 2))
        self.assertEqual(waits[(2, 0)], (0, 0))
        self.assertEqual(lead.read(self.layer, 0, 3)[-4:], [1, 100, 0, 0])
        self.assertEqual(lead.read(self.layer, 1, 3)[-4:], [2, 100, 101, 0])
        self.assertEqual(lead.read(self.layer, 2, 3)[-4:], [1, 101, 0, 0])

    def test_invalid(self):
        lead = NextProjection(self.buf, self.layer, (48000, "raw"))
        with self.assertRaises(ValueError):
            list(lead.placement((8, 6), set()))
        with self.assertRaises(AssertionError):
            lead.read(self.layer, 0, 3)
        with self.assertRaises(AssertionError):
            NextProjection(self.buf, self.layer, (48000, "unknown"))
