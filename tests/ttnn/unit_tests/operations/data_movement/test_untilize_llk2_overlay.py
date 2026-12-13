# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Cases for the LLK 2.0 untilize_metal2 overlay (tt_metal/tt-llk/llk2/overlay/...): bf16 rows of 2..8 tiles, the
# widths the port covers (bert_tiny: 2 and 4), through untilize and untilize_with_unpadding. Inputs carry the values
# a data move can change: -0.0, denormals, the smallest normals, inf and nan. The gate compares every read-back tensor
# with LLK 1.0's bit for bit; the asserts here only check the op against torch.

import pytest
import warnings

import torch

import ttnn


def _edge_input(shape, seed):
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32)
    flat = x.view(-1)
    specials = torch.tensor(
        [-0.0, 0.0, 1e-40, -1e-40, 2.0**-126, -(2.0**-126), 2.0**-133, float("inf"), float("-inf"), float("nan")],
        dtype=torch.float32,
    )
    idx = torch.randperm(flat.numel())[: flat.numel() // 8]
    flat[idx] = specials[torch.arange(idx.numel()) % specials.numel()]
    return x.to(torch.bfloat16)


def _same_bits(a, b):
    # Values equal where they are normal (above the smallest exponent), infinite or nan. Denormals, the sign of a zero
    # and the smallest normals may change in LLK 1.0's move (its Src zero flag): the gate's hash comparison decides
    # those, not this assert. Prints how each class of input came out, for the gate log.
    ai, bi = a.contiguous().view(torch.int16).int() & 0xFFFF, b.contiguous().view(torch.int16).int() & 0xFFFF
    exp = (bi >> 7) & 0xFF
    classes = {"neg_zero": bi == 0x8000, "pos_zero": bi == 0, "denormal": (exp == 0) & ((bi & 0x7F) != 0), "min_exp": exp == 1, "nan": (exp == 0xFF) & ((bi & 0x7F) != 0), "other": (exp > 1) & (exp < 0xFF)}
    report = []
    for name, m in classes.items():
        n = int(m.sum())
        changed = int((ai[m] != bi[m]).sum())
        outs = sorted(set(hex(v) for v in ai[m][ai[m] != bi[m]].tolist()))[:6]
        report.append(f"{name}: {n} in, {changed} changed -> {outs}")
    warnings.warn("UNTILIZE_LLK2_CLASSES " + "; ".join(report))
    a, b = a.float(), b.float()
    normal = (b.abs() >= 2.0**-125) | b.isinf()
    return torch.equal(a[normal], b[normal]) and bool(a[b.isnan()].isnan().all())


@pytest.mark.parametrize("shape", [[1, 128, 64], [1, 128, 128], [1, 320, 64], [1, 128, 96], [2, 64, 256], [1, 32, 128]])
def test_untilize_llk2_overlay_untilize(device, shape):
    x = _edge_input(shape, 0)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = ttnn.to_torch(ttnn.untilize(t, use_multicore=True))
    assert _same_bits(y, x)


@pytest.mark.parametrize("shape, out_end", [([1, 128, 128], [0, 100, 127]), ([1, 320, 64], [0, 300, 63]), ([1, 128, 128], [0, 127, 120])])
def test_untilize_llk2_overlay_unpadding(device, shape, out_end):
    x = _edge_input(shape, 1)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = ttnn.to_torch(ttnn.untilize_with_unpadding(t, out_end))
    ref = x[: out_end[0] + 1, : out_end[1] + 1, : out_end[2] + 1]
    assert _same_bits(y, ref)
