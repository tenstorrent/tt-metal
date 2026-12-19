# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Shared runner for the infrastructure op tests (OP-SYNC, OP-DEST-RING, OP-DATAFLOW, OP-READ-VALUE): one source,
sources/llk2_infra_test.cpp, SCENARIO 0 (copy -> pack chain), 1 (dataflow buffers), 2 (read_value).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import TemplateParameter
from llk2_common import (
    CPP_CONSTS,
    LLK2_TEST_IMPL,
    TILE_DATUMS,
    TILE_DIM,
    Operand,
    golden_out,
    make_operand,
    quantize,
    result_tensor,
    tilize,
)
from llk2_paths import cpp_source, include_dirs

F = DataFormat
CHAIN, DATAFLOW, READ = 0, 1, 2


def param_operand(words: dict[int, int]) -> Operand:
    """One UInt32 tile whose datums 0..15 of row 0 (= L1 words 0..15 in tile order: face 0, row 0) hold `words`."""
    rm = torch.zeros(TILE_DIM, TILE_DIM, dtype=torch.float64)
    for i, v in words.items():
        assert i < 16
        rm[0, i] = v
    return Operand(
        rm=rm,
        tiled=tilize(rm, TILE_DIM, TILE_DIM),
        fmt=F.UInt32,
        rows=TILE_DIM,
        cols=TILE_DIM,
    )


def run_infra(
    impl,
    scenario,
    in_fmt,
    out_fmt,
    dest_acc,
    tiles,
    blocks,
    *,
    sections=2,
    b_operand=None,
    index=0,
    word16=False,
    seed=0,
    src=None,
):
    """Returns (src operand, raw result as float64 in the result's L1 order)."""
    if src is None:
        src = make_operand(
            TILE_DIM * blocks, tiles * TILE_DIM, in_fmt, edges=True, seed=seed
        )
    if (
        b_operand is None
    ):  # the MID buffer (dataflow) or a dummy: one tile row of `tiles` tiles in the input format
        b_operand = make_operand(TILE_DIM, tiles * TILE_DIM, in_fmt, seed=seed + 1)
    cfg = TestConfig(
        cpp_source("llk2_infra_test.cpp"),
        InputOutputFormat(in_fmt, out_fmt),
        templates=[
            LLK2_TEST_IMPL(impl),
            CPP_CONSTS(
                {"TILES": tiles, "BLOCKS": blocks, "SECTIONS": sections, "INDEX": index}
            ),
            _Defines({"SCENARIO": scenario, "WORD16": int(word16)}),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src.device(),
            in_fmt,
            b_operand.device(),
            b_operand.fmt,
            out_fmt,
            tile_count_A=src.tiles,
            tile_count_B=b_operand.tiles,
            tile_count_res=src.tiles,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=in_fmt in (F.Float32, F.Int32, F.UInt32)
        and dest_acc == DestAccumulation.Yes,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    return src, result_tensor(cfg.run().result, out_fmt)


def copy_golden(src: Operand, out_fmt: DataFormat) -> torch.Tensor:
    return golden_out(src.rm, out_fmt)


def tile_slice(t: torch.Tensor, first: int, count: int) -> torch.Tensor:
    return t[first * TILE_DATUMS : (first + count) * TILE_DATUMS]


def reorder_tiles(t: torch.Tensor, order: list[int]) -> torch.Tensor:
    return torch.cat([tile_slice(t, i, 1) for i in order])


@dataclass
class _Defines(TemplateParameter):
    """Preprocessor defines (the source tests them with #if)."""

    values: dict

    def convert_to_cpp(self) -> str:
        return "\n".join(f"#define {k} {int(v)}" for k, v in self.values.items())


__all__ = [
    "CHAIN",
    "DATAFLOW",
    "READ",
    "F",
    "param_operand",
    "run_infra",
    "copy_golden",
    "tile_slice",
    "reorder_tiles",
    "quantize",
]
