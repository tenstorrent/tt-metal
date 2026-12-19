# SPDX-License-Identifier: Apache-2.0
"""Verify peer input lifetimes, physical column order and burst boundaries."""

import unittest
from types import SimpleNamespace as NS

from ..reference.value_columns import VALUE_SLOTS
from .next_input import NextInput


class NextInputTest(unittest.TestCase):
    def test_streams(self):
        def weight(bank, r):
            hi = VALUE_SLOTS[bank]
            return (0x810000, 0, 1) if r == hi else (0x300000, r - int(r > hi), 0)

        layer = NS(
            shadow_v=True,
            rebalance=False,
            head_waves=False,
            cols=5,
            readers=4,
            stage=NS(pace_output=True, split_values=False, early_gate=True),
            projection_weights=[0, 1, 2],
            up_weight=weight,
        )
        shared = NS(workers=[NS(x=j % 8 + 1, y=j // 8) for j in range(32)], peers=list(range(32)))
        buf = NS(buffer_address=lambda: 0xC0000)
        layer.staged_chunks = None
        with self.assertRaises(AssertionError):
            NextInput(buf, shared, layer, (100000, 6, "ring"))
        short = {1, 2, 7, 10, 11, 12, 15, 16, 17, 22, 25, 26, 31}
        layer.staged_chunks = tuple(32 if j in short else 40 for j in range(32))
        cases = [(86000, d, m) for d in (4, 6) for m in ("front", "spread", "tail")]
        cases.extend((100000, 6, m) for m in ("band", "spare", "stagger", "ring"))
        for time, depth, mode in cases:
            handoff = NextInput(buf, shared, layer, (time, depth, mode))
            self.assertEqual(handoff.ring, mode == "ring")
            payload = 0
            for j in range(32):
                base, slot, hi = source = weight(*divmod(j, 4))
                dst, start, k, high, delay = handoff.written(j)
                self.assertEqual((hi, delay), (high, time))
                # Ordered columns: begin with the column transmitting the gate pair.
                gate = next((g // 32 % 5 for g in range(704, 6 * 784, 784) if g // 160 == j), 0)
                skip = handoff.skip(j)
                active = 32 if mode in ("spare", "stagger", "ring") and j in short else 40
                self.assertLessEqual(skip + depth * (2 - hi), active)
                if mode in ("tail", "spare"):
                    self.assertEqual(skip + depth * (2 - hi), active)
                if mode in ("band", "stagger", "ring"):
                    self.assertEqual(skip, 10 if hi else min(active - 12, 16 + 4 * slot))
                self.assertEqual(handoff.read(j, source, 96 * gate), [j, dst, 12 * skip])
                with self.assertRaises(AssertionError):
                    handoff.read(j, source, 96 * ((gate + 1) % 5))
                length = 12 * (2048 if hi else 1088)
                packet = length // (hi + 1)
                payload += 2 * depth * packet
                self.assertLessEqual(packet, 16384)
                self.assertLessEqual(2 * depth * packet, 80 * 2048)
                for i in range(2 * depth):
                    part = i % 2 if hi else 0
                    expected = (gate * 8 + skip + i // (hi + 1)) % 40
                    self.assertEqual(
                        start + k * length + part * packet, base + (slot * 40 + expected) * length + part * packet
                    )
                    if not hi or part:
                        k = 0 if k == 39 else k + 1
            self.assertEqual(payload, 4939776 * depth // 6)
