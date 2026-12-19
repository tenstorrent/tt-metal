# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify independent K classes and physical stripe order."""

import unittest

import torch

from ..tt.moe.planes import expand


class TestRouterMatrix(unittest.TestCase):
    def test_signed_reconstruction(self):
        w = torch.randn(128, 2304).bfloat16().float()
        banks = expand(w, 8, signs=True)
        self.assertEqual(banks.dtype, torch.bfloat16)
        a, b, c, d = banks.float().view(4, 4, 2, 2304, 32).sum(2).unbind(1)
        merged = (a - b) + (c - d)
        self.assertTrue(torch.equal(w, merged.transpose(1, 2).reshape_as(w)))
        for planes in (2, 4):
            with self.assertRaises(ValueError):
                expand(w, planes, signs=True)

    def test_planes(self):
        w = torch.randn(128, 2304).bfloat16().float()
        for n in (2, 4, 8):
            banks = expand(w, n).float().reshape(4, n, 2304, 32)
            self.assertTrue(torch.equal(w, banks.sum(1).transpose(1, 2).reshape_as(w)))
            count = banks.ne(0).reshape(4, n, 288, 8, 32).sum(3)
            self.assertTrue((count <= 8 // n).all())
            for lane in range(n):
                self.assertTrue(torch.equal(banks[:, lane, lane::n].transpose(1, 2).reshape(128, -1), w[:, lane::n]))
        with self.assertRaises(ValueError):
            expand(w, 3)
