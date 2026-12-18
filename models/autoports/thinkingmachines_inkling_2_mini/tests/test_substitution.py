# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check TP4 plane order and prefix boundaries without a device."""

import unittest

import torch

from ..tt.attention.packing import decode_half, half_rhs
from .substitution import pack, replace, unpack_half


class TestSubstitution(unittest.TestCase):
    def test_layout(self):
        generator = torch.Generator().manual_seed(353)
        for rows in (255, 256):
            x = torch.randn(2, rows, 8, 128, generator=generator)
            for paired, half in ((False, False), (False, True), (True, True)):
                y = pack(x, paired, half)
                dst = torch.full((4, 5, *y.shape[2:]), -3, dtype=torch.bfloat16)
                indices = torch.tensor([4, 1])
                replace(dst, indices, y, 256 - rows)
                self.assertTrue((dst[:, [0, 2, 3]] == -3).all())
                if rows < 256:
                    self.assertTrue((dst[:, 4, :, 0] == -3).all())
                a = dst.index_select(1, indices)
                if paired:
                    a = a[:, :, :4].float() + a[:, :, 4:].float()
                    b = x.bfloat16().float()
                    expected = b + (x - b).bfloat16().float()
                elif half:
                    a = decode_half(a)
                    expected = half_rhs(x).float() / 512
                else:
                    expected = x.bfloat16()
                actual = a.reshape(4, 2, 2, 2, 128, 128).permute(2, 1, 4, 0, 3, 5).reshape(2, 256, 8, 128)
                torch.testing.assert_close(actual[:, -rows:], expected, atol=0, rtol=0)
                with self.assertRaises(ValueError):
                    replace(dst, torch.tensor([4, 4]), y, 0)

    def test_two_half_words(self):
        generator = torch.Generator().manual_seed(541)
        for rows in (1, 127, 128, 129, 256, 1023):
            x = torch.randn(2, rows, 8, 128, generator=generator)
            y = pack(x, True, True, float_attn=True)
            high = half_rhs(x).float() / 512
            expected = high + half_rhs(x - high).float() / 512
            torch.testing.assert_close(unpack_half(y, rows), expected, atol=0, rtol=0)
            self.assertLess((expected - x).norm() / x.norm(), 1e-6)
            for paired, half in [(True, False), (False, True), (False, False)]:
                with self.assertRaises(ValueError):
                    pack(x, paired, half, float_attn=True)
            with self.assertRaises(ValueError):
                unpack_half(y[:, :, :4], rows)
