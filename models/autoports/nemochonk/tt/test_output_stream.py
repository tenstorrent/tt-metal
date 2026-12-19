# SPDX-License-Identifier: Apache-2.0
"""Check reservation, wrap, transfer size and output K order under stalled compute."""

import random
import unittest
from collections import deque

from .output_stream import STREAMS


class OutputStreamTest(unittest.TestCase):
    def test_split(self):
        from .output_stream import weight_plan

        for rows in (1, 2, 4, 8, 16):
            for name in (*STREAMS, "split"):
                self.assertEqual(weight_plan(name, rows, False), STREAMS["control"])
                selected = ("short" if rows == 1 else "narrow") if name == "split" else name
                self.assertEqual(weight_plan(name, rows, True), STREAMS[selected])

    def test_packet_coverage(self):
        rng = random.Random(1167)
        for name, (chunk, depth, window) in STREAMS.items():
            self.assertEqual(96 % chunk, 0)
            self.assertEqual(depth % window, 0)
            self.assertLessEqual(depth, 8)
            self.assertGreaterEqual(depth, window)
            size = chunk * 1088
            packet = max(i for i in range(1, chunk + 1) if chunk % i == 0 and i * 1088 <= 16384) * 1088
            self.assertEqual(size % packet, 0)
            for cols in (32, 64, 72, 128, 256):
                pending, ready = deque(), deque()
                total = cols * 96 // chunk
                slots = [None] * depth
                consumer = 0
                for i in range(total + window):
                    if i >= window:
                        slot = pending.popleft()
                        self.assertEqual(slots[slot], i - window, name)
                        ready.append(slot)
                    while ready and (i >= total or len(ready) + window > depth or rng.random() < 0.4):
                        j = ready.popleft()
                        self.assertEqual(j, consumer % depth)
                        self.assertEqual(slots[j], consumer)
                        slots[j] = None
                        consumer += 1
                    if i < total:
                        j = i % depth
                        self.assertIsNone(slots[j])
                        slots[j] = i
                        pending.append(j)
                        self.assertLessEqual(len(pending), window)
                self.assertEqual(consumer * size, cols * 96 * 1088)
                self.assertEqual(slots, [None] * depth)
