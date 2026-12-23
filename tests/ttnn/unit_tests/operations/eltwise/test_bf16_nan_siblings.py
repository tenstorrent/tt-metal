# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Siblings of #70749: bf16 NaN handling through the typecast upcast path.

#70749 covers two surfaces that go wrong when bfloat16 -> float32 typecast runs
without preserve_fp32_precision: ttnn.typecast loses NaN (collapses to +/-inf),
and ttnn.gt / ttnn.lt against an fp32 operand returns True everywhere a bf16
NaN meets the compare. ne and eq happen to still be correct.

This file adds coverage for the natural siblings that go through the same
upcast and also returned wrong values on main before this fix:

  Group B - the other mixed-dtype compares:
    - ge(bf16_nan, fp32_ones)         IEEE: False;  main: True
    - le(bf16_nan, fp32_ones)         IEEE: False;  main: True
    - gt(fp32_ones, bf16_nan)         IEEE: False;  main: True   (operand-flipped form)

  Group C - round-trip typecast:
    - typecast(typecast(bf16_nan, fp32), bf16)   should preserve NaN on every lane

A control pair (eq / ne) stays in the suite; per #70749 those were already
correct on main and must stay correct after the fix.
"""

import pytest
import torch
import ttnn


def _bf16_nan_tile(shape=(32, 32)):
    """Tile of bf16 NaNs built from fp16-visible bit patterns, as in #70749's repro."""
    n = shape[0] * shape[1]
    pattern = torch.tensor([0x7FC0, 0x7FFF, 0xFFC0, 0xFFFF] * (n // 4), dtype=torch.int32)
    return pattern.to(torch.int16).view(torch.bfloat16).reshape(*shape)


def _mixed_cmp_all_false(device, op_name, flip):
    """IEEE: any compare with NaN is False (except ne). Count wrong lanes."""
    nan = _bf16_nan_tile()
    ones_fp32 = torch.ones(32, 32)
    tt_nan = ttnn.from_torch(nan, layout=ttnn.TILE_LAYOUT, device=device)
    tt_ones = ttnn.from_torch(ones_fp32, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    if flip:
        out = getattr(ttnn, op_name)(tt_ones, tt_nan)
    else:
        out = getattr(ttnn, op_name)(tt_nan, tt_ones)
    got = ttnn.to_torch(out).bool()
    return int(got.sum()), got.numel()


def test_ge_bf16_nan_fp32_is_false(device):
    wrong, total = _mixed_cmp_all_false(device, "ge", flip=False)
    assert wrong == 0, f"ge(bf16_nan, fp32_ones) returned True on {wrong}/{total} lanes"


def test_le_bf16_nan_fp32_is_false(device):
    wrong, total = _mixed_cmp_all_false(device, "le", flip=False)
    assert wrong == 0, f"le(bf16_nan, fp32_ones) returned True on {wrong}/{total} lanes"


def test_gt_fp32_bf16_nan_is_false(device):
    wrong, total = _mixed_cmp_all_false(device, "gt", flip=True)
    assert wrong == 0, f"gt(fp32_ones, bf16_nan) returned True on {wrong}/{total} lanes"


def test_roundtrip_typecast_preserves_bf16_nan(device):
    x = _bf16_nan_tile()
    tt_x = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    tt_fp32 = ttnn.typecast(tt_x, ttnn.float32)
    tt_back = ttnn.typecast(tt_fp32, ttnn.bfloat16)
    back = ttnn.to_torch(tt_back).float()
    nan_count = int(torch.isnan(back).sum())
    total = back.numel()
    assert nan_count == total, f"typecast(bf16_nan -> fp32 -> bf16) lost NaN on {total - nan_count}/{total} lanes"


def test_eq_ne_bf16_nan_fp32_still_correct(device):
    """Control from #70749: eq / ne on (bf16_nan, fp32) were already right on main; must stay right."""
    nan = _bf16_nan_tile()
    ones_fp32 = torch.ones(32, 32)
    tt_nan = ttnn.from_torch(nan, layout=ttnn.TILE_LAYOUT, device=device)
    tt_ones = ttnn.from_torch(ones_fp32, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    eq_wrong = int(ttnn.to_torch(ttnn.eq(tt_nan, tt_ones)).bool().sum())
    ne_got = ttnn.to_torch(ttnn.ne(tt_nan, tt_ones)).bool()
    ne_wrong = int((~ne_got).sum())
    assert eq_wrong == 0, f"eq(bf16_nan, fp32_ones) returned True on {eq_wrong} lanes"
    assert ne_wrong == 0, f"ne(bf16_nan, fp32_ones) returned False on {ne_wrong} lanes"
