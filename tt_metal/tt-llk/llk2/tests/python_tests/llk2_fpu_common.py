# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of the matmul / reduce / pack / pack-untilize / unpack-tilize LLK 2.0 tests."""

from __future__ import annotations

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from llk2_common import CPP_CONSTS, LLK2_TEST_IMPL, TILE_DIM, result_tensor
from llk2_paths import cpp_source, include_dirs

F = DataFormat
D = DestAccumulation


def fmt_id(in_fmt, out_fmt, dest_acc) -> str:
    return f"{in_fmt.name}_to_{out_fmt.name}-dest32_{dest_acc.name}"


def transpose_tiles(rm: torch.Tensor) -> torch.Tensor:
    """Every 32x32 tile transposed in place, the tile grid unchanged."""
    rows, cols = rm.shape
    g = rm.reshape(rows // TILE_DIM, TILE_DIM, cols // TILE_DIM, TILE_DIM)
    return g.permute(0, 3, 2, 1).reshape(rows, cols)


def unpacks_to_dest(fmt: DataFormat, dest_acc: DestAccumulation) -> bool:
    """32-bit data in a 32-bit Dest goes straight to Dest (as tt-metal's copy/tilize do)."""
    return fmt in (F.Float32, F.Int32, F.UInt32) and dest_acc == D.Yes


def run_source(
    source,
    impl,
    in_fmt,
    out_fmt,
    dest_acc,
    consts,
    buf_a,
    buf_b,
    tiles_a,
    tiles_b,
    tiles_res,
    *,
    fmt_b=None,
    unpack_to_dest=False,
    extra_templates=(),
):
    """Build and run one LLK2 test source; returns the result as float64 in out_fmt."""
    cfg = TestConfig(
        cpp_source(source),
        InputOutputFormat(in_fmt, out_fmt),
        templates=[LLK2_TEST_IMPL(impl), CPP_CONSTS(consts), *extra_templates],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            buf_a,
            in_fmt,
            buf_b,
            fmt_b or in_fmt,
            out_fmt,
            tile_count_A=tiles_a,
            tile_count_B=tiles_b,
            tile_count_res=tiles_res,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=unpack_to_dest,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    return result_tensor(cfg.run().result, out_fmt)
