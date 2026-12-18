# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check that the expanded projection has the original weights in exactly one class."""

import unittest

import torch

from ..tt.decoder.planes import expand_projection


class TestProjectionMatrix(unittest.TestCase):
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
