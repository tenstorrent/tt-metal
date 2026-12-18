# SPDX-License-Identifier: Apache-2.0
"""Reject stale pages or partial writes before exporting a native replay."""

import unittest

import torch

from .recorded import normalized_projection, valid_cache, verify_native


class Recorded(unittest.TestCase):
    def test_page_order(self):
        table = torch.tensor([[3, 1, 4, 0]], dtype=torch.int32)
        raw = torch.full((5 * 32, 512), torch.nan, dtype=torch.bfloat16)
        for i in [1, 3, 4]:
            raw[i * 32 : (i + 1) * 32] = i
        data = valid_cache(raw, table, 96)
        self.assertEqual(data.untyped_storage().nbytes(), 96 * 512 * 2)
        self.assertEqual(data[::32, 0].tolist(), [3, 1, 4])
        for bad in [0, 1, 2, 4, 5]:
            with self.assertRaises(ValueError):
                valid_cache(raw, torch.tensor([[bad, 1, 4, 0]]), 96)
        with self.assertRaises(ValueError):
            valid_cache(raw, table, 95)

    def test_normalized_window(self):
        projected = torch.zeros(4, 512, 2304, dtype=torch.bfloat16)
        y = torch.ones(4, 512, 128, dtype=torch.bfloat16)
        ready = normalized_projection(projected, y)
        verify_native(projected[0, :, 1024:1536], y[0], ready, 0)
        self.assertFalse(projected.any())
        y[2, 211, 50] = 0
        with self.assertRaisesRegex(ValueError, "disagree"):
            verify_native(projected[0, :, 1024:1536], y[0], normalized_projection(projected, y), 0)
        projected[3, 342, 2112] = 1
        with self.assertRaisesRegex(ValueError, "Raw"):
            normalized_projection(projected, y)

    def test_full_window(self):
        n = 4096
        kv = torch.randn((n, 512), dtype=torch.bfloat16)
        keys = torch.randn((n, 128), dtype=torch.bfloat16)
        projected = torch.zeros(4, 512, 2304, dtype=torch.bfloat16)
        projected[:, :, 1024:1536] = kv[-512:]
        projected[:, :, 2112:2240] = keys[-512:]
        verify_native(kv, keys, projected, n - 512)
        for j in [1024, 1535, 2112, 2239]:
            old = projected[3, 511, j].clone()
            projected[3, 511, j] = 100
            with self.assertRaisesRegex(ValueError, "disagree"):
                verify_native(kv, keys, projected, n - 512)
            projected[3, 511, j] = old
        with self.assertRaisesRegex(ValueError, "Malformed"):
            verify_native(kv, keys[:-1], projected, n - 512)
