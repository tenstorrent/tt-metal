# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A section end that writes the DEST base, observed by a successor that does not write it.

Every other test of the section end runs a successor that writes DEST_TARGET_REG_CFG_MATH_Offset itself (a matmul or datacopy call sets it from the
base and the tile index), so the base the section end wrote is read by nothing and a wrong or missing write passes. Here each section is one tile that
the datacopy MOP copies into DEST without that write: it lands at the base of the previous section end, and the packer reads it from the half it
flipped to. Both half sync section ends are covered (the post-first two stall flip and the single stall end of the matmul kernels) with a 16 bit and a 32
bit DEST, over an odd and an even number of sections.
"""

from dataclasses import dataclass

import pytest
from conftest import blackhole_only
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import DataCopyGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, DestSync, PerfRunType, Tilize
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PERF_RUN_TYPE,
    RELU_CONFIG,
    TILE_COUNT,
    TILIZE,
    TemplateParameter,
    generate_input_dim,
)
from helpers.utils import passed_test, result_tensor


@dataclass
class DEST_FLIP_BASE(TemplateParameter):
    """dest_flip_base_test.cpp: the section end of the kernel (main_end: the post-first two stall flip, else the single stall end) and its next_op_sets_base."""

    main_end: bool
    next_sets_base: bool

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr bool flip_main_end = {str(self.main_end).lower()};\n"
            f"constexpr bool flip_next_sets_base = {str(self.next_sets_base).lower()};"
        )


def run_dest_flip_base(formats, dest_acc, sections, main_end, next_sets_base=False):
    dims = [32, 32 * sections]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dims,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=dims,
    )
    golden = get_golden_generator(DataCopyGolden)(src_A, formats.output_format, 4, dims)
    configuration = TestConfig(
        "sources/dest_flip_base_test.cpp",
        formats,
        templates=[
            generate_input_dim(dims, dims),
            TILIZE(Tilize.No),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            DEST_SYNC(DestSync.Half),
            DEST_FLIP_BASE(main_end, next_sets_base),
            LOOP_FACTOR(1),
        ],
        runtimes=[
            DEST_INDEX(0),
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(4),
            NUM_BLOCKS(sections),
            NUM_TILES_IN_BLOCK(1),
            RELU_CONFIG(0),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            num_faces=4,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=False,
    )
    res = configuration.run().result
    res_tensor = result_tensor(res, formats.output_format, golden)
    assert passed_test(golden, res_tensor, formats.output_format)


FLIP_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
]


@blackhole_only
@parametrize(
    formats=FLIP_FORMATS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    sections=[2, 5],
    main_end=[False, True],
)
def test_dest_flip_base(formats, dest_acc, sections, main_end):
    if formats.input_format == DataFormat.Float32 and dest_acc == DestAccumulation.No:
        pytest.skip("a Float32 tile needs a 32 bit DEST")
    run_dest_flip_base(formats, dest_acc, sections, main_end)
