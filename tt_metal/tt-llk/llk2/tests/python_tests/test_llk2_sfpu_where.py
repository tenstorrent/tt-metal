# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-WHERE (CONTRACT.md §6) in Qwen's fill_pad chain: llk::vec_where(cond, on_true, on_false) (D-10, three
Dest operands, result in place of cond), fed by llk::vec_fill for the padding tile.

LLK 1.0 usage reproduced (Qwen ttnn/.../fill_pad/device/kernels/compute/fill_pad_compute.cpp): copy_tile(data) -> 0,
copy_tile(mask) -> 2, fill_tile_init + fill_tile_bitcast(1, fp32 bits) (float) | fill_tile_int<fmt>(1, v) (int),
where_tile_init + where_tile<FILL_PAD_DATA_FMT>(2, 1, 0, 2), pack tile 2; the corner tile chains a second mask:
where_tile<fmt>(3, 1, 2, 3), pack tile 3. Golden: torch.where(mask != 0, pad, data) [, then where(mask2 != 0, pad,
previous)] on the inputs as the format holds them. A pure selection: exact rule, non-finite data passed through.
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from llk2_common import (
    INT_FORMATS,
    TILE_DIM,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    make_operand,
    result_tensor,
)
from llk2_paths import cpp_source, include_dirs
from llk2_sfpu_common import CPP_DEFINES, FMT, IMPLS, LLK2_TEST_IMPL, f32_bits, fmt_id
from llk2_vec_common import replace_nan, unpack_to_dest

OP = "OP-SFPU-WHERE"
F = DataFormat

# Qwen first: fill_pad runs bf16 tensors in a 16-bit Dest; fp32 / int32 / uint32 are the other FILL_PAD_DATA_FMTs.
FORMATS = ["bf16_d16", "fp32_d32", "int32_d32", "uint32_d32", "bf16_d32"]
PAD = {F.Float16_b: -3.5, F.Float32: float("-inf"), F.Int32: -7, F.UInt32: 0xFFFFFFF0}


def pad_bits(fmt, pad):
    return f32_bits(pad) if fmt not in INT_FORMATS else int(pad) & 0xFFFFFFFF


def operands(fmt, blocks, nonfinite=False):
    shape = (TILE_DIM * blocks, TILE_DIM)
    is_int = fmt in INT_FORMATS
    data = make_operand(
        *shape,
        fmt,
        dist=(-100.0, 100.0),
        seed=1,
        edges=True,
        nonfinite=nonfinite and not is_int,
    )
    if not nonfinite and not is_int:
        data = replace_nan(data, 5.0)

    def mask(seed):
        gen = torch.Generator().manual_seed(seed)
        m = (
            torch.rand(shape, generator=gen, dtype=torch.float64) < 0.4
        ).double()  # 0 / 1, as fill_pad builds it
        from llk2_common import Operand, tilize

        return Operand(
            rm=m, tiled=tilize(m, *shape), fmt=fmt, rows=shape[0], cols=shape[1]
        )

    return data, mask(11), mask(12)


def run_where(impl, key, blocks, corner, pad, nonfinite=False):
    fmt, dest = FMT[key]
    data, m1, m2 = operands(fmt, blocks, nonfinite)
    extra = {"buffer_C": m2.device(), "stimuli_C_format": fmt, "tile_count_C": m2.tiles}
    if fmt == F.Int32:
        extra["twos_complement"] = True
    defines = {"BLOCKS": blocks, "FILL": pad_bits(fmt, pad), "CORNER": int(corner)}
    cfg = TestConfig(
        cpp_source("llk2_sfpu_where_test.cpp"),
        InputOutputFormat(fmt, fmt),
        templates=[LLK2_TEST_IMPL(impl), CPP_DEFINES(defines)],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            data.device(),
            fmt,
            m1.device(),
            fmt,
            fmt,
            tile_count_A=data.tiles,
            tile_count_B=m1.tiles,
            tile_count_res=data.tiles,
            **extra,
        ),
        dest_acc=dest,
        unpack_to_dest=unpack_to_dest(fmt, dest),
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    return data, m1, m2, result_tensor(cfg.run().result, fmt)


def golden(data, m1, m2, pad, corner, fmt, swap=False):
    p = torch.full_like(
        data.rm,
        (
            float(pad)
            if fmt in INT_FORMATS
            else float(torch.tensor(pad, dtype=torch.float32))
        ),
    )
    sel = (
        (lambda m, x: torch.where(m.rm != 0, x, p))
        if swap
        else (lambda m, x: torch.where(m.rm != 0, p, x))
    )
    y = sel(m1, data.rm)
    if corner:
        y = sel(m2, y)
    return golden_out(y, fmt)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("key", [pytest.param(k, id=fmt_id(k)) for k in FORMATS])
@pytest.mark.parametrize("corner", [False, True], ids=["edge", "corner"])
@pytest.mark.parametrize("blocks", [1, 3], ids=["blocks1", "blocks3"])
def test_llk2_sfpu_where_fill_pad(impl, key, corner, blocks):
    fmt, _ = FMT[key]
    pad = PAD[fmt]
    data, m1, m2, res = run_where(impl, key, blocks, corner, pad)
    g = golden(data, m1, m2, pad, corner, fmt)
    assert_matches(g, res, fmt, exact=True)
    equivalence(
        f"{OP}-{key}-{'corner' if corner else 'edge'}-{blocks}",
        impl,
        res,
        fmt,
        bitwise_expected=True,
    )


NF = [pytest.param(k, id=fmt_id(k)) for k in ("bf16_d16", "fp32_d32", "bf16_d32")]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("key", NF)
def test_llk2_sfpu_where_nonfinite(impl, key):
    """+-inf and NaN in the data operand pass through where the mask is 0 (G-13)."""
    fmt, _ = FMT[key]
    pad = PAD[fmt]
    data, m1, m2, res = run_where(impl, key, 1, False, pad, nonfinite=True)
    assert_matches(golden(data, m1, m2, pad, False, fmt), res, fmt, exact=True)
    equivalence(f"{OP}-{key}-nonfinite", impl, res, fmt, bitwise_expected=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "key", [pytest.param(k, id=fmt_id(k)) for k in ("bf16_d16", "int32_d32")]
)
def test_llk2_sfpu_where_negctl_swapped(impl, key):
    """The golden with on_true / on_false swapped must fail (detects a reversed select or the mask read as data)."""
    fmt, _ = FMT[key]
    pad = PAD[fmt]
    data, m1, m2, res = run_where(impl, key, 1, True, pad)
    assert_matches(golden(data, m1, m2, pad, True, fmt), res, fmt, exact=True)
    assert_negative_control(
        golden(data, m1, m2, pad, True, fmt, swap=True), res, fmt, exact=True
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_where_negctl_no_corner(impl):
    """The corner chain's second where must be visible: the single-mask golden must fail on a corner run."""
    key = "bf16_d16"
    fmt, _ = FMT[key]
    pad = PAD[fmt]
    data, m1, m2, res = run_where(impl, key, 1, True, pad)
    assert_negative_control(golden(data, m1, m2, pad, False, fmt), res, fmt, exact=True)
