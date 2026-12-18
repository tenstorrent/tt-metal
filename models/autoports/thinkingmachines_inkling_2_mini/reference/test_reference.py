# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Run with python -m unittest to avoid device fixtures in the repository conftest."""

import unittest

import torch

from .metrics import compare
from .model import attention, dynamic_conv, short_conv
from .weights import dequantize


class TestReference(unittest.TestCase):
    def test_nvfp4(self):
        weight = torch.tensor([[[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]]], dtype=torch.uint8)
        scale = torch.tensor([[[4]]], dtype=torch.float8_e4m3fn)
        decoded = dequantize(weight, scale, torch.tensor([2.0]), torch.tensor([4.0]))
        expected = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12], dtype=torch.float32)
        torch.testing.assert_close(decoded.flatten(), torch.cat((expected, -expected)), rtol=0, atol=0)

    def test_mxfp8(self):
        weight = torch.ones(1, 1, 64).to(torch.float8_e4m3fn)
        scales = torch.tensor([[[126, 129]]], dtype=torch.uint8)
        output = dequantize(weight, scales)
        expected = torch.tensor([0.5, 4.0]).repeat_interleave(32)
        torch.testing.assert_close(output.flatten(), expected, rtol=0, atol=0)

    def test_tap_order(self):
        x = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
        taps = torch.tensor([1.0, 2.0, 3.0, 4.0])
        fixed = short_conv(x, taps.view(1, 1, 4))
        dynamic = dynamic_conv(x, x, taps[:, None], torch.zeros(4, 1))
        torch.testing.assert_close(fixed.flatten(), torch.tensor([5.0, 3, 2, 1]) / 5**0.5)
        torch.testing.assert_close(dynamic.flatten(), torch.tensor([2.0, 2, 3, 4]) / 3)

    def test_query_tiles(self):
        rng = torch.Generator().manual_seed(1)

        def draw(*shape):
            return torch.randn(*shape, generator=rng)

        q, k, v = draw(17, 6, 8), draw(17, 2, 8), draw(17, 2, 8)
        r, proj, sink = draw(17, 6, 3), draw(3, 7), draw(17, 6)
        for window in (None, 7):
            actual = attention(q, k, v, r, proj, sink, window, tile=4)
            for i in range(len(q)):
                start = max(0, i - 6) if window else 0
                keys = k[start : i + 1].repeat_interleave(3, dim=1)
                values = v[start : i + 1].repeat_interleave(3, dim=1)
                scores = (keys * q[i]).sum(-1) / 8**0.5
                for j in range(min(7, len(scores))):
                    scores[-1 - j] += r[i] @ proj[:, j]
                p = torch.cat((scores, sink[i : i + 1]), 0).softmax(0)[:-1]
                expected = (values * p[..., None]).sum(0)
                torch.testing.assert_close(actual[i], expected, atol=1e-6, rtol=1e-6)

    def test_buckets_and_role_mask(self):
        logits = torch.tensor([[1.0, 0.0], [2.0, 0.0], [1.0, 0.0]])
        other = logits.clone()
        other[1:] = other[1:].flip(1)
        result = compare(logits, other, torch.tensor([127, 128, 129]), torch.tensor([True, False, True]))
        self.assertEqual(result["overall"]["top1"], 0.5)
        self.assertEqual(result["buckets"]["0-127"]["kl_mean"], 0.0)
        self.assertAlmostEqual(result["buckets"]["128-255"]["kl_mean"], 0.46211715726)
