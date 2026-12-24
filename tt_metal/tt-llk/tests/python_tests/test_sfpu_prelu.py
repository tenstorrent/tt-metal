# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
llk::sfpu::Prelu (``llk_api/sfpu/macro/prelu.h``) out of place, over the whole tile and over parts of it.
test_eltwise_unary_sfpu.py runs it in place.

Four tiles go through Dest. Prelu reads tile 1 or 3 and writes a region of tile 2. That region must hold prelu of the
tile read, and everything else must come back untouched.

In place, a positive lane that Prelu fails to store still holds the right value. Out of place it holds tile 2's.
"""

from dataclasses import dataclass

import torch
from conftest import skip_for_quasar
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, format_dict
from helpers.param_config import input_output_formats, parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    SFPU_UNARY_SCALAR,
    TEST_FACE_DIMS,
    TemplateParameter,
    fp32_bits,
)
from helpers.utils import passed_test

# Quasar has no llk::sfpu::Prelu.
pytestmark = [skip_for_quasar]

# As in sources/sfpu_prelu_test.cpp.
OUTPUT_TILE = 2


@dataclass
class INPUT_TILE(TemplateParameter):
    """Dest tile Prelu reads."""

    input_tile: int = 3

    def convert_to_cpp(self) -> str:
        return f"constexpr std::uint32_t INPUT_TILE = {self.input_tile};"


# 0x3e99999a: not a bf16 value, so a kernel that keeps only the top 16 bits fails.
SLOPE = 0.3

# (face_r_dim, num_faces_r_dim, num_faces_c_dim). The SFPU covers four rows at a time, so with face_r_dim a multiple of
# four the region written is exactly the shape.
SHAPES = [(16, 2, 2), (16, 1, 2), (16, 2, 1), (16, 1, 1), (8, 1, 2), (4, 1, 2)]


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    # Above and below the output tile. Below it, the input's offset is negative and has to wrap around Dest.
    input_tile=[3, 1],
    shape=SHAPES,
)
def test_sfpu_prelu_out_of_place(formats, input_tile, shape):
    face_r_dim, num_faces_r_dim, num_faces_c_dim = shape
    is_fp32 = formats.input_format == DataFormat.Float32

    input_dimensions = [4 * 32, 32]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=StimuliSpec.uniform(low=-5.0, high=5.0),
    )

    configuration = TestConfig(
        "sources/sfpu_prelu_test.cpp",
        formats,
        # The kernel builds a constexpr TensorShape from these, so they must be templates.
        templates=[
            TEST_FACE_DIMS(face_r_dim),
            NUM_FACES_R_DIM(num_faces_r_dim, num_faces_r_dim),
            NUM_FACES_C_DIM(num_faces_c_dim, num_faces_c_dim),
            INPUT_TILE(input_tile),
            SFPU_UNARY_SCALAR(fp32_bits(SLOPE)),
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
        ),
        dest_acc=DestAccumulation.Yes if is_fp32 else DestAccumulation.No,
        unpack_to_dest=is_fp32,
    )
    result = torch.tensor(
        configuration.run().result, dtype=format_dict[formats.output_format]
    )

    # (tile, face row, face column, row, column)
    golden = src_A.clone().view(4, 2, 2, 16, 16)
    region = (slice(num_faces_r_dim), slice(num_faces_c_dim), slice(face_r_dim))
    x = golden[(input_tile, *region)].to(torch.float32)
    golden[(OUTPUT_TILE, *region)] = torch.where(x < 0, x * SLOPE, x).to(golden.dtype)

    # 1 ULP: the Float16_b Dest store truncates where the golden rounds to nearest.
    assert passed_test(golden.flatten(), result, formats.output_format, max_ulp=1)
