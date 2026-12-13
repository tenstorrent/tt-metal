# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 copy<.tilize> through the Compute API: one row-major tile row in, its tiles out, bit-exact.

Float16_b goes through SrcA (llk2.ext.tilize), with a 16- or a 32-bit Dest. Float32 with a 32-bit Dest unpacks
straight to Dest (the buffer unpacks to Dest, as ttnn's tilize configures it) and is packed with
pack<.interleaved_rows> (llk2.ext.tilize32).
"""

from dataclasses import dataclass

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, format_dict
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import DEST_SYNC, TemplateParameter
from helpers.tilize_untilize import tilize_block
from llk2_common import DEST_HALF_TILES, TILE_DIM
from llk2_paths import cpp_source, include_dirs

SECTIONS = 2


@dataclass
class LLK2_TILIZE_SHAPE(TemplateParameter):
    tiles_x: int
    interleaved: bool

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t TILES_X = {self.tiles_x};\n"
            f"constexpr bool INTERLEAVED = {str(self.interleaved).lower()};\n"
            f"constexpr std::uint32_t SECTIONS = {SECTIONS};"
        )


def _cases():
    cases = []
    for fmt, dest_acc, interleaved in (
        (DataFormat.Float16_b, DestAccumulation.No, False),
        (DataFormat.Float16_b, DestAccumulation.No, True),
        (DataFormat.Float16_b, DestAccumulation.Yes, False),
        (DataFormat.Float32, DestAccumulation.Yes, True),  # straight to Dest: interleaved only
    ):
        for tiles_x in (1, 2, 4):
            if tiles_x <= DEST_HALF_TILES[dest_acc]:
                cases.append((fmt, dest_acc, interleaved, tiles_x))
    return cases


@parametrize(case=_cases())
def test_llk2_tilize(case):
    if isinstance(case, tuple) and len(case) == 1:
        (case,) = case
    fmt, dest_acc, interleaved, tiles_x = case
    formats = InputOutputFormat(fmt, fmt)
    unpack_to_dest = fmt == DataFormat.Float32 and dest_acc == DestAccumulation.Yes
    dims = [TILE_DIM, tiles_x * TILE_DIM]
    torch_format = format_dict[fmt]

    generator = torch.Generator().manual_seed(tiles_x)
    # Values whose low mantissa bits are set, so a trip through TF32 would show.
    matrix = (torch.randn(dims, generator=generator, dtype=torch.float64) * 3.0).to(
        torch_format
    )
    src_A = matrix.flatten()  # row-major: the kernel tilizes it
    golden = tilize_block(matrix, dimensions=dims, stimuli_format=fmt).flatten()
    golden = golden.to(torch_format).repeat(SECTIONS)

    configuration = TestConfig(
        cpp_source("llk2_tilize_compute_api_test.cpp"),
        formats,
        templates=[DEST_SYNC(), LLK2_TILIZE_SHAPE(tiles_x, interleaved)],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src_A,
            fmt,
            src_A,
            fmt,
            fmt,
            tile_count_A=tiles_x,
            tile_count_B=tiles_x,
            tile_count_res=tiles_x * SECTIONS,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=unpack_to_dest,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )

    res = configuration.run().result
    res_tensor = torch.tensor(res, dtype=torch_format)
    assert len(res_tensor) == len(golden)
    assert torch.equal(res_tensor, golden), "tilize is not bit-exact"
