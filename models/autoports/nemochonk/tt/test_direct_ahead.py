# SPDX-License-Identifier: Apache-2.0
"""Exercise direct and relayed placements without the device runtime."""

import unittest
from random import Random
from types import SimpleNamespace

from .ahead_layout import batch_streams, column_streams, index_targets, remaining_streams
from .compare_schedules import plan
from .next_projection import NextProjection


class DirectAheadTest(unittest.TestCase):
    def test_orders(self):
        for mode in ("direct_ahead", "paired_direct"):
            cases = dict(plan(mode, 1, [32768]))
            self.assertEqual(cases["control"], {})
            self.assertEqual(cases["repeat"], cases["control"])
            self.assertEqual(cases["relays"], cases["relays_again"])
            self.assertEqual("*.projection_ahead" in cases["relays"], mode == "paired_direct")
            for key, policy in [("during", (80, 5)), ("split", (48, 5)), ("cap", (80, 4)), ("after", (0, 5))]:
                self.assertEqual(cases[key], {**cases["relays"], "E.sparse_direct": policy})
            with self.assertRaises(ValueError):
                plan(mode, 16, [32768])

    def test_wave_relays(self):
        rng = Random(339)
        grid = [(x, y) for x in range(11) for y in range(10)]
        for spare in range(10, 22):
            for _ in range(8):
                rng.shuffle(grid)
                targets = rng.sample(grid, 40)
                ordinary = batch_streams((11, 10), set(grid[spare:]), targets)
                aligned = column_streams((11, 10), ordinary, targets)
                self.assertEqual([s[0] for s in ordinary], [s[0] for s in aligned])
                for port in (1, 2):
                    self.assertEqual(
                        sorted(j for s in ordinary for j in s[port]), sorted(j for s in aligned for j in s[port])
                    )
                    self.assertTrue(all(1 <= len(s[port]) <= 2 for s in aligned))
                for i in range(len(aligned)):
                    readers = len(range(i, 64, len(aligned)))
                    self.assertTrue(0 < readers < 64)

    def test_shards(self):
        rng = Random(404)
        grid = [(x, y) for x in range(11) for y in range(10)]
        for cap in (4, 5):
            for _ in range(64):
                rng.shuffle(grid)
                active, spare = grid[:64], grid[64:82]
                reserved = set(grid) - set(spare)
                targets = rng.sample(active, 28) + rng.sample(spare, 6) + rng.sample(grid[82:], 6)
                rng.shuffle(targets)
                joined = index_targets(active, targets, cap)
                self.assertTrue(all(targets[i] in active for i in joined))
                for bank in range(8):
                    lanes = [i for i in range(40) if (i // 2 if i < 16 else (i - 16) // 3) == bank]
                    count = sum(targets[i] in active for i in lanes)
                    self.assertEqual(len(set(lanes) & set(joined)), min(cap, count))
                streams = remaining_streams((11, 10), reserved, targets, joined)
                extra = [i for _, left, right in streams for i in left + right]
                self.assertEqual(sorted(joined + extra), list(range(40)))
                self.assertEqual(len(streams), len({p for p, *_ in streams}))
                for core, left, right in streams:
                    self.assertIn(core, spare)
                    (i,) = left + right
                    self.assertEqual(core == targets[i], bool(left))
                    self.assertEqual(targets[i] in spare, bool(left))

                # A source already retired by the W1 join must never be
                # counted as both a scan worker and a relay destination.
                layer = SimpleNamespace(
                    cols=3, readers=3, bfp8=False, rebalance=False, weights=SimpleNamespace(buffer_address=lambda: 0)
                )
                lead = NextProjection(object(), layer, (52000, "tail"))
                lead.sources = {i: targets[2 * i : 2 * i + 2] for i in range(20)}
                peers = [xy for xy, *_ in streams]
                goals = lead.handoff(streams, peers, targets, object(), joined=joined)
                for core, left, right in streams:
                    (i,) = left + right
                    self.assertEqual(goals[core], (int(bool(left)), int(bool(right))))
                    self.assertIn(core, lead.releases[i // 2])
                with self.assertRaises(AssertionError):
                    lead.handoff(streams, peers, targets, object(), joined=joined[:-1])

    def test_invalid_roles(self):
        grid = [(x, y) for x in range(11) for y in range(10)]
        targets = grid[:40]
        with self.assertRaises(ValueError):
            remaining_streams((11, 10), set(grid[39:]), targets, [])
        with self.assertRaises(AssertionError):
            index_targets(grid[:64], targets, 6)
        with self.assertRaises(AssertionError):
            remaining_streams((11, 10), set(), targets, [0])
