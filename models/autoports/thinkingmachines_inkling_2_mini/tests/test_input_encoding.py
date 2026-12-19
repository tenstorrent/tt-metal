# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU identities for alternative input and weight encodings."""

import unittest

import torch

from ..tt.decoder.planes import half_weights, signed_projection
from ..tt.moe.input_format import adjust, encode_weight


class EncodingTest(unittest.TestCase):
    def test_odd_partials(self):
        rng = torch.Generator().manual_seed(923)
        weights = torch.randint(-100, 101, (2, 2304, 32), generator=rng).float() / 256
        inputs = torch.randint(-200, 201, (8, 2304), generator=rng).double() / 512
        expected = inputs @ weights.double()
        for w in (weights, weights.bfloat16()):
            signed = signed_projection(w)
            self.assertEqual(signed.dtype, torch.bfloat16)
            self.assertEqual(signed.element_size() * 32 * 32, 2048)
            self.assertTrue(torch.equal(w, signed_projection(signed)))
            for encoded in (signed.double(), half_weights(signed).view(torch.half).double() / 32768):
                parts = [inputs[:, i::4] @ encoded[:, i::4] for i in range(4)]
                actual = (parts[0] - parts[1]) + (parts[2] - parts[3])
                self.assertTrue(torch.equal(actual, expected))

    def test_signed_weight_precision(self):
        with self.assertRaises(ValueError):
            signed_projection(torch.full((1, 2304, 32), 1.0001))

    def test_outer_scale(self):
        factors = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
        scaled = adjust(factors, 8)
        scaled[:16, :16:2] *= 256
        self.assertTrue(torch.equal(scaled, factors))

    def test_exponent_shift(self):
        data = torch.tensor([0, 2**-22, -3.5, 16], dtype=torch.bfloat16)
        encoded = encode_weight(data, 8)
        self.assertTrue(torch.equal(encoded.view(torch.half).float() / 256, data))
        for shift in (0, 16):
            with self.assertRaises(ValueError):
                encode_weight(data, shift)
