# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-UNPACK (CONTRACT.md §OP-UNPACK): the unpack walk, reached through llk::copy and llk::add (no API of its own).

LLK 1.0 usage reproduced: llk_unpack_A (copy_tile; unpack to Dest for 32-bit data in a 32-bit Dest) over every
boundary format the contract lists, and llk_unpack_AB (add_tiles) over windows: block b reads cols<TILES> at tile
column C0 of tile row b of GRID_W-tile-wide in0/in1 grids (LLK1: tile addresses with a column offset and a row
stride of GRID_W tiles). Broadcast strides (Row/Col/Scalar) are covered by test_llk2_eltwise_binary_bcast and
test_llk2_copy_bcast. Golden: copy is exact (Float32 into a 16-bit Dest: the unpacker truncates to Float16_b,
bitwise); add as test_llk2_eltwise_binary.
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from llk2_common import (
    CPP_CONSTS,
    LLK2_TEST_IMPL,
    TILE_DIM,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    lossless,
    make_operand,
    quantize,
    result_tensor,
)
from llk2_eltwise_common import dest_format, flush_subnormals, to_src
from llk2_paths import cpp_source, include_dirs

OP = "OP-UNPACK"
HEADERS = (
    "compute_api/copy.h",
    "compute_api/eltwise_binary.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
)
IMPLS = impl_params("fpu", *HEADERS)

F = DataFormat
# (in, out, dest_acc) through copy (llk_unpack_A): every unpack boundary format of the contract.
COPY_FORMATS = [
    (F.Float16_b, F.Float16_b, DestAccumulation.No),
    (F.Float16, F.Float16, DestAccumulation.No),
    (F.Float32, F.Float32, DestAccumulation.Yes),
    (F.Float32, F.Float16_b, DestAccumulation.No),
    (F.Bfp8_b, F.Float16_b, DestAccumulation.No),
    (F.Bfp4_b, F.Float16_b, DestAccumulation.No),
    (F.Int32, F.Int32, DestAccumulation.Yes),
    (F.UInt16, F.UInt16, DestAccumulation.No),
]
# (in, out, dest_acc) through add (llk_unpack_AB) over windows.
ADD_FORMATS = [
    (F.Float16_b, F.Float16_b, DestAccumulation.No),
    (F.Float32, F.Float32, DestAccumulation.Yes),
    (F.Bfp8_b, F.Float16_b, DestAccumulation.No),
]
# (TILES, GRID_W, C0): a window inside the row, the row's last tile, the whole row from column 0.
WINDOWS = [(2, 4, 1), (1, 3, 2), (3, 3, 0)]
ULP_16 = 2  # as test_llk2_eltwise_binary.py


def truncate_bf16(x: torch.Tensor) -> torch.Tensor:
    """Float32 -> Float16_b by dropping the low 16 bits (round toward zero; max finite stays finite)."""
    bits = x.to(torch.float32).view(torch.int32) & ~0xFFFF
    return bits.view(torch.float32).double()


def _ids(fmts):
    return [f"{i.name}_to_{o.name}-dest32_{d.name}" for i, o, d in fmts]


def _window(rm, tiles, c0):
    return rm[:, c0 * TILE_DIM : (c0 + tiles) * TILE_DIM]


def run_unpack(
    impl, mode, in_fmt, out_fmt, dest_acc, tiles, blocks, grid_w=None, c0=0, edges=True
):
    """mode 0: copy of a contiguous [32*blocks, 32*tiles] src; mode 1: add of the windows of two grids."""
    grid_w = tiles if mode == 0 else grid_w
    rows, cols = TILE_DIM * blocks, grid_w * TILE_DIM
    a = make_operand(rows, cols, in_fmt, edges=edges and mode == 0, seed=0)
    b = make_operand(rows, cols, in_fmt, seed=1)
    if mode == 0:
        if lossless(in_fmt, out_fmt):
            golden_rm = a.rm
        else:  # Float32 into a 16-bit Dest: the unpacker truncates to Float16_b (measured, LLK1 on ttsim)
            golden_rm = truncate_bf16(a.rm)
    else:
        x, y = to_src(_window(a.rm, tiles, c0), in_fmt), to_src(
            _window(b.rm, tiles, c0), in_fmt
        )
        golden_rm = flush_subnormals(
            quantize(x + y, dest_format(in_fmt, dest_acc), tiled=False)
        )
    golden = golden_out(golden_rm, out_fmt)

    cfg = TestConfig(
        cpp_source("llk2_unpack_test.cpp"),
        InputOutputFormat(in_fmt, out_fmt),
        templates=[
            LLK2_TEST_IMPL(impl),
            CPP_CONSTS(
                {
                    "TILES": tiles,
                    "BLOCKS": blocks,
                    "MODE": mode,
                    "GRID_W": grid_w,
                    "C0": c0,
                }
            ),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            a.device(),
            in_fmt,
            b.device(),
            in_fmt,
            out_fmt,
            tile_count_A=a.tiles,
            tile_count_B=b.tiles,
            tile_count_res=tiles * blocks,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=mode == 0
        and in_fmt in (F.Float32, F.Int32, F.UInt32)
        and dest_acc == DestAccumulation.Yes,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = result_tensor(cfg.run().result, out_fmt)
    return golden, res, (a, b)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", COPY_FORMATS, ids=_ids(COPY_FORMATS))
def test_llk2_unpack_formats(impl, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    golden, res, _ = run_unpack(impl, 0, in_fmt, out_fmt, dest_acc, 2, 2)
    # Float32 -> 16-bit Dest is a deterministic truncation, so every pair here is held to the exact rule.
    assert_matches(golden, res, out_fmt, exact=True)
    equivalence(
        f"{OP}-copy-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-2x2",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", ADD_FORMATS, ids=_ids(ADD_FORMATS))
@pytest.mark.parametrize(
    "window", WINDOWS, ids=[f"tiles{t}_of{g}_at{c}" for t, g, c in WINDOWS]
)
def test_llk2_unpack_windows(impl, fmt, window):
    in_fmt, out_fmt, dest_acc = fmt
    tiles, grid_w, c0 = window
    golden, res, _ = run_unpack(
        impl, 1, in_fmt, out_fmt, dest_acc, tiles, 2, grid_w, c0
    )
    assert_matches(
        golden,
        res,
        out_fmt,
        exact=False,
        max_ulp=ULP_16 if out_fmt == F.Float16_b else None,
    )
    equivalence(
        f"{OP}-add-window-{tiles}-{grid_w}-{c0}-{in_fmt.name}-{dest_acc.name}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


# ---- negative controls ----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_unpack_negctl_window_offset(impl):
    """A window at C0 = 1 compared against the golden of the window at C0 = 2 must fail (detects a wrong offset)."""
    golden, res, (a, b) = run_unpack(
        impl, 1, F.Float16_b, F.Float16_b, DestAccumulation.No, 2, 2, 4, 1
    )
    assert_matches(golden, res, F.Float16_b, exact=False, max_ulp=ULP_16)
    wrong_rm = quantize(
        _window(a.rm, 2, 2) + _window(b.rm, 2, 2), F.Float16_b, tiled=False
    )
    assert_negative_control(
        golden_out(wrong_rm, F.Float16_b), res, F.Float16_b, exact=False, max_ulp=ULP_16
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_unpack_negctl_row_stride(impl):
    """Block 1 read with a contiguous stride (tiles 2.. of the grid, not tile row 1) must fail (detects a wrong
    tile-row stride)."""
    golden, res, (a, b) = run_unpack(
        impl, 1, F.Float16_b, F.Float16_b, DestAccumulation.No, 2, 2, 4, 0
    )
    flat_a = (
        a.rm.reshape(2, TILE_DIM, 4, TILE_DIM)
        .permute(0, 2, 1, 3)
        .reshape(8, TILE_DIM, TILE_DIM)
    )  # tiles, row-major
    flat_b = (
        b.rm.reshape(2, TILE_DIM, 4, TILE_DIM)
        .permute(0, 2, 1, 3)
        .reshape(8, TILE_DIM, TILE_DIM)
    )
    blocks = [
        torch.cat([flat_a[i] + flat_b[i] for i in (k, k + 1)], dim=1) for k in (0, 2)
    ]  # contiguous tiles 0..3
    wrong = golden_out(
        quantize(torch.cat(blocks, dim=0), F.Float16_b, tiled=False), F.Float16_b
    )
    assert_negative_control(wrong, res, F.Float16_b, exact=False, max_ulp=ULP_16)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_unpack_negctl_int32_one_off(impl):
    """One Int32 datum off by one must fail the exact rule (integer unpack to Dest is bitwise)."""
    golden, res, _ = run_unpack(
        impl, 0, F.Int32, F.Int32, DestAccumulation.Yes, 1, 1, edges=False
    )
    wrong = golden.clone()
    wrong[100] += 1
    assert_negative_control(wrong, res, F.Int32, exact=True)
