# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-COPY (CONTRACT.md §OP-COPY): llk::copy<copy_modifiers{.transpose}>(src, acc), L1 -> Dest, then pack.

LLK 1.0 usage reproduced: copy_init + copy_tile (A2D datacopy, unpack-to-Dest for 32-bit data in a 32-bit Dest),
transpose_wh_init + transpose_wh_tile, inside tile_regs_acquire..commit, pack_tile. Golden: the input as the output
format holds it (copy is exact), each 32x32 tile transposed for .transpose. Integer formats are the recorded
usage-scope deviation D-03 (reference refuses them; Qwen typecast/topk need them).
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
    Impl,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    lossless,
    make_operand,
    result_tensor,
)
from llk2_paths import cpp_source, include_dirs

OP = "OP-COPY"
HEADERS = ("compute_api/copy.h", "compute_api/dest.h", "compute_api/pack.h")
IMPLS = impl_params("fpu", *HEADERS)

F = DataFormat
# (in, out, dest_acc): every boundary format of the op; 32-bit data only with a 32-bit Dest.
FORMATS = [
    (F.Float16_b, F.Float16_b, DestAccumulation.No),
    (F.Float16_b, F.Float16_b, DestAccumulation.Yes),
    (F.Float16_b, F.Float32, DestAccumulation.Yes),
    (F.Float32, F.Float32, DestAccumulation.Yes),
    (F.Bfp8_b, F.Float16_b, DestAccumulation.No),
    (F.Bfp8_b, F.Bfp8_b, DestAccumulation.No),
    (F.Float16_b, F.Bfp8_b, DestAccumulation.No),
    (F.Int32, F.Int32, DestAccumulation.Yes),
    (F.UInt16, F.UInt16, DestAccumulation.No),
]
FORMAT_IDS = [f"{i.name}_to_{o.name}-dest32_{d.name}" for i, o, d in FORMATS]
# (tiles per block, blocks): one tile; a full 16-bit Dest section; blocks that wrap both sections twice.
SHAPES = [(1, 1), (4, 3), (8, 2)]


def _unpack_to_dest(
    fmt: DataFormat, dest_acc: DestAccumulation, transpose: bool
) -> bool:
    return (
        fmt in (F.Float32, F.Int32, F.UInt32)
        and dest_acc == DestAccumulation.Yes
        and not transpose
    )


def _transpose_tiles(rm: torch.Tensor) -> torch.Tensor:
    rows, cols = rm.shape
    g = rm.reshape(rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM)
    return g.permute(0, 3, 2, 1).reshape(
        rows, cols
    )  # every tile transposed in place, the tile grid unchanged


def run_copy(impl, in_fmt, out_fmt, dest_acc, tiles, blocks, transpose, edges=True):
    rows, cols = (
        TILE_DIM,
        tiles * blocks * TILE_DIM,
    )  # BLOCKS tile rows laid one after another in L1
    src = make_operand(
        TILE_DIM * blocks, tiles * TILE_DIM, in_fmt, edges=edges, nonfinite=False
    )
    # The kernel reads block b as tile row b of src.
    golden_rm = _transpose_tiles(src.rm) if transpose else src.rm
    golden = golden_out(golden_rm, out_fmt)

    cfg = TestConfig(
        cpp_source("llk2_copy_test.cpp"),
        InputOutputFormat(in_fmt, out_fmt),
        templates=[
            LLK2_TEST_IMPL(impl),
            CPP_CONSTS({"TILES": tiles, "BLOCKS": blocks, "TRANSPOSE": transpose}),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src.device(),
            in_fmt,
            src.device(),
            in_fmt,
            out_fmt,
            tile_count_A=src.tiles,
            tile_count_B=src.tiles,
            tile_count_res=src.tiles,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=_unpack_to_dest(in_fmt, dest_acc, transpose),
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = result_tensor(cfg.run().result, out_fmt)
    del rows, cols
    return golden, res, golden_rm


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
@pytest.mark.parametrize(
    "shape", SHAPES, ids=[f"tiles{t}xblocks{b}" for t, b in SHAPES]
)
def test_llk2_copy(impl, fmt, shape):
    in_fmt, out_fmt, dest_acc = fmt
    tiles, blocks = shape
    if tiles > (4 if dest_acc == DestAccumulation.Yes else 8):
        pytest.skip("block larger than one Dest section in this Dest mode")
    golden, res, _ = run_copy(
        impl, in_fmt, out_fmt, dest_acc, tiles, blocks, transpose=False
    )
    # Exact where out_fmt holds every in_fmt value; a lossy pack (Float16_b -> Bfp8_b) is PCC + 2 bf16 ULP
    # (the packer's block rounding and the golden's quantizer may differ by a step on a block's datums).
    assert_matches(
        golden,
        res,
        out_fmt,
        exact=lossless(in_fmt, out_fmt),
        max_ulp=None if lossless(in_fmt, out_fmt) else 2,
    )
    equivalence(
        f"{OP}-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


# .transpose: the LLK1 path for 16-bit data (transpose_wh through SrcA). 32-bit data in a 32-bit Dest takes LLK1's
# unpack-to-Dest + transpose_dest path; the contract requires LLK2 to be exact there too (no TF32 round trip).
TRANSPOSE_FORMATS = [FORMATS[0], FORMATS[1], FORMATS[4], FORMATS[3]]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize(
    "fmt",
    TRANSPOSE_FORMATS,
    ids=[f"{i.name}_to_{o.name}-dest32_{d.name}" for i, o, d in TRANSPOSE_FORMATS],
)
def test_llk2_copy_transpose(impl, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    if impl is Impl.LLK1 and in_fmt == F.Float32:
        pytest.skip(
            "LLK1 Float32 transpose_wh_tile is unpack-to-Dest + transpose_dest: covered by test_llk2_copy_dest_transpose"
        )
    golden, res, _ = run_copy(impl, in_fmt, out_fmt, dest_acc, 2, 2, transpose=True)
    assert_matches(golden, res, out_fmt, exact=lossless(in_fmt, out_fmt))


# ---- negative controls: the same kernel, a deliberately wrong golden -------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_copy_negctl_wrong_orientation(impl):
    """A copy compared against the transposed golden must fail (detects a missing/extra transpose)."""
    golden, res, golden_rm = run_copy(
        impl, F.Float16_b, F.Float16_b, DestAccumulation.No, 2, 1, transpose=False
    )
    assert_matches(golden, res, F.Float16_b, exact=True)
    wrong = golden_out(_transpose_tiles(golden_rm), F.Float16_b)
    assert_negative_control(wrong, res, F.Float16_b, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_copy_negctl_one_ulp(impl):
    """One datum one bf16 ULP off must fail the exact rule (detects a single-bit error)."""
    golden, res, _ = run_copy(
        impl,
        F.Float16_b,
        F.Float16_b,
        DestAccumulation.No,
        1,
        1,
        transpose=False,
        edges=False,
    )
    wrong = golden.clone()
    bits = (
        torch.tensor([float(wrong[37])], dtype=torch.bfloat16).view(torch.int16) + 1
    )  # the next bf16 up
    wrong[37] = float(bits.view(torch.bfloat16)[0])
    assert_negative_control(wrong, res, F.Float16_b, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_copy_negctl_tile_shift(impl):
    """Tiles out of order (block 1 where block 0 belongs) must fail."""
    golden, res, _ = run_copy(
        impl, F.Float16_b, F.Float16_b, DestAccumulation.No, 1, 2, transpose=False
    )
    wrong = torch.cat([golden[1024:], golden[:1024]])
    assert_negative_control(wrong, res, F.Float16_b, exact=True)
