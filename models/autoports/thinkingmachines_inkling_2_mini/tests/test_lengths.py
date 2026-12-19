# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check the live range and prompt trace bounds for all scheduler tail lengths."""

import unittest

from ..tt.roofline import VISITS
from ..tt.wide.lengths import EXTRA_WIDTHS, LIVE_STATES, select


class Lengths(unittest.TestCase):
    def test_counts(self):
        base = (32, 64, 128, 256, 512, 1024, 2048)
        for widths, total, peak in ((base, 193, 6), (tuple(sorted((*base, *EXTRA_WIDTHS))), 136, 3)):
            launches = []
            for n in range(1, 4097):
                left = n
                count = 0
                while left:
                    trace, valid = select(left, widths)
                    self.assertIn(trace, widths)
                    self.assertLess(trace - 32, valid)
                    self.assertLessEqual(valid, trace)
                    self.assertTrue(valid == left or valid == trace)
                    left -= valid
                    count += 1
                launches.append(count)
            self.assertEqual(sum(launches[:2048]), total * 32)
            self.assertEqual(max(launches[:2048]), peak)
            self.assertEqual(launches[2048:], [n + 1 for n in launches[:2048]])

    def test_residual_slots(self):
        # Track logical visit outputs separately from physical slots.
        # Include the entry blocks as well as the two recurrent operands.
        state = {0: 0}
        x, blocks, prior, entry = 0, (), (), None
        used = []
        for v, index in enumerate(VISITS):
            if v == 6:
                entry = x, blocks
            if v in (18, 30):
                prior = blocks[-1], x
                x, blocks = entry
            if v == 42:
                prior, entry = (), None
            live = {x, *blocks, *prior}
            if entry:
                live.update((entry[0], *entry[1]))
            occupied = {state[token] for token in live}
            self.assertEqual(len(occupied), len(live))
            used.append(len(live) + 1)
            state[v + 1] = min(set(range(LIVE_STATES)) - occupied)
            if index % 6 == 0:
                blocks = (*blocks, x)
            x = v + 1
        self.assertEqual(max(used), LIVE_STATES)
        self.assertEqual([v for v, n in enumerate(used) if n == LIVE_STATES], [*range(25, 30), *range(37, 42)])
