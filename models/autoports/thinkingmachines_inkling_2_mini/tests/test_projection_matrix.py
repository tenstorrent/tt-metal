# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check that the expanded projection has the original weights in exactly one class."""

import unittest

import torch

from ..tt.decoder.planes import expand_projection, validate_qkv


class TestProjectionMatrix(unittest.TestCase):
    def test_visit_ownership(self):
        weights = dict(qkv_planes=8, qkv=object())
        self.assertEqual(validate_qkv(weights, 5, True), 8)
        with self.assertRaises(ValueError):
            validate_qkv(weights, 6, True)
        weights.update(deep_qkv=6, controllers=weights["qkv"])
        with self.assertRaises(ValueError):
            validate_qkv(weights, 18, True)
        weights["controllers"] = object()
        for v in (6, 18, 30):
            self.assertEqual(validate_qkv(weights, v, True), 8)
        with self.assertRaises(ValueError):
            validate_qkv(weights, 19, True)
        with self.assertRaises(ValueError):
            validate_qkv(weights, 18, False)

    def test_qkv_planes(self):
        w = torch.randn(70, 2304, 32).bfloat16().float()
        for n in (2, 4, 8):
            result = expand_projection(w, n).view(70, n, 2304, 32)
            self.assertTrue(torch.equal(result.float().sum(1), w))
            for lane in range(n):
                self.assertTrue(torch.equal(result[:, lane, lane::n].float(), w[:, lane::n]))
                self.assertEqual(result[:, lane].count_nonzero(), w[:, lane::n].count_nonzero())
        with self.assertRaises(ValueError):
            expand_projection(w, 3)
        with self.assertRaises(ValueError):
            expand_projection(w + 1e-7, 2)
