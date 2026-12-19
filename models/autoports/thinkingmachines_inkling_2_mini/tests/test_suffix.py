# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cached prompt cost with shared KV and observed expert sets."""

import unittest

import torch

from ..tt.roofline import FF, GBPS, VISITS, H, K, decode, suffix_bytes
from ..tt.wide.bounds import stage_bounds
from ..tt.wide.routes import unpack_routes


class SuffixTest(unittest.TestCase):
    def test_single_row(self):
        routes = torch.arange(8).expand(len(VISITS), 1, 8)
        self.assertEqual(suffix_bytes(routes, 32768, paired_visits=12), decode(1, 32768, paired_visits=12))

    def test_overlap(self):
        routes = torch.arange(8).expand(len(VISITS), 16, 8).clone()
        routes[0, 1:, :] += 3
        expected = decode(1, 4096, scaled=True)
        expected.update(embed=15 * H * 2, gate_up=3 * H * FF * 4, down=3 * H * FF * 2)
        self.assertEqual(suffix_bytes(routes, 4096, scaled=True), expected)
        routes[1, 0] = 0
        with self.assertRaises(ValueError):
            suffix_bytes(routes, 4096)

    def test_stage_bytes(self):
        base = stage_bounds(2048, 32768)
        pair = stage_bounds(2048, 32768, paired_visits=12, float_ring=True, low_x=True, low_wo=True)
        self.assertEqual([v["fpu"] for v in base.values()], [v["fpu"] for v in pair.values()])

        def extra(key):
            return round((pair[key]["dram"] - base[key]["dram"]) * GBPS * 1e6)

        self.assertEqual(extra("attention"), (32768 * 2 + 1023 * 10 + 3 * 48) * 2 * K * 2)
        self.assertEqual(extra("experts"), 2048 * H * 2 * 48)
        self.assertEqual(extra("project"), 2048 * 768 * 2 * 48)
        with self.assertRaises(ValueError):
            stage_bounds(2048, paired_visits=49)

    def test_mixed_cache(self):
        for start in (0, 1, 1023, 1024, 32768, 1048576 - 128):
            base = stage_bounds(128, start)["attention"]["dram"]
            for n, prefix in ((24, 0), (30, 18), (36, 12), (42, 6), (48, 48)):
                opts = dict(paired_visits=n, byte_kv=True, expanded_prefix=prefix)
                added = stage_bounds(128, start, **opts)["attention"]["dram"] - base
                self.assertEqual(round(added * GBPS * 1e6), decode(1, start, **opts)["low_kv"])
        with self.assertRaises(ValueError):
            stage_bounds(128, 0, paired_visits=12, byte_kv=True, expanded_prefix=13)
        with self.assertRaises(ValueError):
            stage_bounds(128, 0, paired_visits=12, expanded_prefix=1)

    def test_route_layout(self):
        reference = torch.arange(48 * 64, dtype=torch.int32).reshape(48, 64, 1)
        reference = (reference + torch.arange(8)) % 128
        tile = torch.full((48, 2, 64, 16), -1, dtype=torch.int32)
        tile[:, :, :32, :8] = reference.reshape(48, 2, 32, 8)

        def pack():
            return tile.reshape(48, 2, 2, 2, 16, 16).transpose(3, 4).reshape(48, 2, 32, 32)

        self.assertTrue(torch.equal(unpack_routes(pack(), 53), reference[:, :53]))
        tile[0, 0, 0, 0] = tile[0, 0, 0, 1]
        with self.assertRaises(ValueError):
            unpack_routes(pack(), 53)
