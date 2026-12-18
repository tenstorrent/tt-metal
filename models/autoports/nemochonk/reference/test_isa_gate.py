# SPDX-License-Identifier: Apache-2.0
"""Small, CPU-only tests of gate rounding and instruction order."""

import contextlib
import io
import unittest

import torch

if __package__:
    from .isa_gate import _add, _lanes, candidates, project, replay
else:
    from isa_gate import _add, _lanes, candidates, project, replay


class GateTest(unittest.TestCase):
    def test_all_single_bf16_products(self):
        # Every pair of BF16 significands and signs. One occupied K lane
        # needs no exponent alignment and all products are exactly FP32.
        positive = 1 + torch.arange(128).float() / 128
        v = torch.cat((positive, -positive, torch.zeros(1)))
        x = torch.zeros(len(v), 32)
        x[:, 13] = v
        self.assertTrue(torch.equal(project(x, x), v[:, None] * v[None]))

    def test_alignment(self):
        # The first product fixes the exponent. Exhaust all BF16 mantissa
        # pairs in the second product at every relevant alignment distance.
        m = torch.arange(128)
        v = 1 + m.float() / 128
        a_chunks = (16 + (m >> 3), (m & 7) << 2)
        b_chunks = (64 + (m >> 1), (m & 1) << 6)
        weight = torch.zeros(128, 32)
        weight[:, 0] = 1
        weight[:, 1] = v
        for shift in range(16):
            x = torch.zeros(128, 32)
            x[:, 0] = 1
            x[:, 1] = -v * 2.0**-shift
            pair, scale = _lanes(weight, x)
            for phase, adjustment in enumerate((0, 5, 7, 12)):
                product = b_chunks[phase >> 1][:, None] * a_chunks[phase & 1][None]
                aligned = (((product * 2) >> shift) + 1) >> 1
                total = (1024 if phase == 0 else 0) - aligned
                expected = total.float() * 2.0 ** (-10 - adjustment)
                self.assertTrue(torch.equal(pair[phase * 2, 0], expected), (shift, phase))
                self.assertTrue((scale[phase * 2] == 2.0**-adjustment).all())
            self.assertEqual(pair[:, 1].count_nonzero(), 0)
            self.assertEqual(pair[1::2].count_nonzero(), 0)

    def test_lane_separation_and_order(self):
        # An outlier affects only the seven other products in its own group.
        x = torch.zeros(1, 64)
        weight = torch.ones_like(x)
        x[0, ::8] = torch.arange(1, 9)
        x[0, 1] = 2.0**-11
        x[0, 9] = 2.0**-11
        pair, _ = _lanes(weight, x)
        self.assertEqual(pair[[0, 1, 8, 9], :, 0, 0].tolist(), [[1 + 2.0**-10, 2], [3, 4], [5, 6], [7, 8]])

    def test_tie_directions(self):
        h = 2.0**-24
        # Lane ties go up, destination and final result ties away from zero.
        dst = torch.tensor([1, 1, -h, 1, -1], dtype=torch.float32)
        pairs = torch.tensor([[h, -h, 1, 1, -1], [0, 0, 0, 2 * h, -2 * h]])
        actual = _add(dst, pairs, torch.ones_like(dst))
        self.assertEqual(actual.tolist(), [1 + 2 * h, 1, 1 - 2 * h, 2 + 4 * h, -2 - 4 * h])

    def test_stream_order(self):
        weight = torch.ones(1, 32)
        big = torch.zeros_like(weight)
        big[0, 0] = 1
        small = big * 2.0**-26
        self.assertEqual(project(weight, big, small, -big).item(), 0)
        self.assertEqual(project(weight, big, -big, small).item(), 2.0**-26)

    def test_alternatives(self):
        x = torch.arange(-16, 16).reshape(1, 32).float() / 16
        lo = x / 256
        for label, streams in candidates(x, lo):
            self.assertTrue(all(torch.equal(t, t.bfloat16().float()) for t in streams), label)
            if label.startswith(("stride", "peak", "exchange")):
                self.assertTrue(torch.equal(sum(streams), x + lo), label)
        x[0, :2] = torch.tensor([-0.96875, 0.96875])
        rounded = dict(candidates(x, torch.zeros_like(x)))["round3"][0]
        self.assertEqual(rounded[0, :2].tolist(), [-1.0, 1.0])

    def test_replay_checks_bits(self):
        weight = torch.eye(12, 32)
        x = torch.arange(32).float()[None, :]
        z = x[:, :12].clone()
        q = dict(
            x=torch.stack((x, torch.zeros_like(x)), 1),
            gate=weight,
            projected=z,
            fp32=x,
            bias=torch.zeros(12),
            positions=torch.tensor([0]),
            sigmoid=z.sigmoid(),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            replay(q, compare=True)
        z.view(torch.int32)[0, 5] += 1
        with self.assertRaisesRegex(AssertionError, "1/12"):
            replay(q)

    def test_reject_unmodeled_inputs(self):
        weight = torch.ones(1, 32)
        for x in (weight[:, :-1], weight / 3, weight * 2.0**-41, weight * float("inf")):
            with self.assertRaises(ValueError):
                project(weight, x)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
