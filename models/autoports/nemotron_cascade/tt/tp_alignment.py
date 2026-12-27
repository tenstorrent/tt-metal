# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Blackhole HiFi4 high-phase alignment model for the eight-tap TP repro.

The in-tree tt_metal/tt-llk/tests/python_tests/helpers/golden_generator/
heavyweight/operations/README.md documents a 16-wide MVMUL with a 4-bit
fraction on SrcA (weights) and 6 bits on SrcB (activation). Here we test
an additional inferred alignment step for each half of that instruction.
Gate captures from layers 1, 22 and 38 support independent eight-product
groups inside the 16-wide face. Each group's common exponent is the maximum
sum of input exponents. Each high-phase product
rounds to the nearest aligned product with halfway cases away from zero.
See serving/README.md for its derivation and hardware checks. This is
not a general emulation of Blackhole matmul.
"""

import torch


def high_phase(x, w):
    """Batched [rank,row,K,1] x [rank,1,K,col] high-phase products."""
    assert x.dtype == w.dtype == torch.float32 and x.shape[2] == w.shape[2] <= 16

    def truncate(v, fraction):
        mask = -1 << (23 - fraction)
        return (v.contiguous().view(torch.int32) & mask).view(torch.float32)

    product = truncate(x, 6) * truncate(w, 4)
    exponent = torch.frexp(x)[1] + torch.frexp(w)[1] - 2
    exponent.masked_fill_(product == 0, -1000)
    # Zero groups have no products to align. Use an arbitrary finite
    # quantum to keep division well-defined in entirely inactive groups.
    # The synthetic pair cannot distinguish group width 8 from 16.
    # With all terms nonzero, each half aligns independently.
    if exponent.shape[2] > 8:
        pieces = exponent.split(8, dim=2)
        shared = torch.cat([t.amax(dim=2, keepdim=True).expand_as(t) for t in pieces], dim=2)
    else:
        shared = exponent.amax(dim=2, keepdim=True)
    shared.masked_fill_(shared == -1000, 10)
    quantum = torch.exp2((shared - 10).float())
    aligned = product.sign() * torch.floor(product.abs() / quantum + 0.5) * quantum
    return product, aligned


def eight_tap_partials(values, coefficients):
    """Integer operands [-127,127] scaled by 1/32, two in the first K8 group."""
    assert values.shape[2] == coefficients.shape[1] == 8
    assert values.abs().max() <= 127 and coefficients.abs().max() <= 127
    assert torch.equal(values, values.trunc()) and torch.equal(coefficients, coefficients.trunc())
    # Input has at most six fraction bits, so its low part vanishes.
    # All weights' low-part products are integers, exact even with
    # high-phase quantum 4 reduced by the next four-bit shift. The
    # other six terms are alone in their K8 groups. All intermediate
    # sums fit exactly in binary32 at this scale.
    ideal = values @ coefficients
    projected = ideal.clone()
    for row in range(0, values.shape[1], 32):
        rows = slice(row, row + 32)
        product, aligned = high_phase(values[:, rows, :2, None], coefficients[:, None, :2, :])
        projected[:, rows] += (aligned - product).sum(2)
    return ideal / 1024, projected / 1024


def verify_terms(path):
    """Independently replay every signed product and suffix in test_tp_terms."""
    data = torch.load(path, weights_only=True)
    values = data["a"]
    assert values.shape == (4, 8)
    zeros = torch.zeros_like(values)
    records = dict(data["records"])
    examined = 0

    def compare(name, inputs, skip=0):
        nonlocal examined
        record = records.pop(name)
        ideal, predicted = eight_tap_partials(inputs[:, None, :], data["w"])
        expected = ideal.sum(0)[0] + skip
        actual = record["y"]
        ref = (predicted.sum(0)[0] + skip).expand(4, 2688)
        torch.testing.assert_close(record["expected"], expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        examined += actual.numel()
        if (actual[0] != expected).any():
            diff = (actual[0] - expected).abs()
            print(name, "real-product differences on rank 0", int(diff.count_nonzero()), "maximum", diff.max().item())

    compare("all", values, data["x"])
    compare("all_zero_skip", values)
    compare("only_skip", zeros, data["x"])
    for rank in range(4):
        single = zeros.clone()
        single[rank] = values[rank]
        compare(f"rank_{rank}", single)
        for col in range(8):
            term = zeros.clone()
            term[rank, col] = values[rank, col]
            compare(f"rank_{rank}_term_{col}", term)
            single[rank, col] = 0
            if col < 6:
                compare(f"rank_{rank}_suffix_{col + 1}", single)
    assert not records
    print("Exact outputs vs aligned products", examined)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terms", help="Path to the tp_terms.pt diagnostic capture")
    torch.set_num_threads(1)
    verify_terms(parser.parse_args().terms)
