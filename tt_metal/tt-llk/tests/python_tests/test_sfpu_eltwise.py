# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
llk::sfpu::eltwise (``llk_lib/sfpu/eltwise.h``). ``eltwise_unary`` / ``eltwise_binary`` /
``eltwise_ternary`` only forward to it, so the kernel calls it directly.

Four tiles go through Dest. The output is tile 2 and the inputs are tiles 3, 1 and 0, so each
operand is addressed on its own. The output tile's walked region must hold the op of the inputs,
and everything else must come back untouched.

Only the walked shape is compile time. The span size and the op are runtime parameters, so the
variants of one shape share an ELF.
"""

import math

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import format_dict
from helpers.param_config import input_output_formats, parametrize, runtime
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    NUM_BLOCKS,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    SFPU_ELTWISE_ARITY,
    SFPU_ELTWISE_COPY,
    SFPU_ELTWISE_SPAN_SIZE,
    SFPU_WALK_FACE_C_DIM,
    SFPU_WALK_FACE_R_DIM,
)
from helpers.utils import passed_test

# L1 tiles of the output and of the inputs, in input order.
OUTPUT_TILE = 2
INPUT_TILES = (3, 1, 0)

# op -> (inputs, copy, golden). load copies the first input through vSpan::load.
OPS = {
    "-a": (1, 0, lambda a: -a),
    "a-b": (2, 0, lambda a, b: a - b),
    "a-b-c": (3, 0, lambda a, b, c: a - b - c),
    "load": (1, 1, lambda a: a),
}


def dest_vectors(tiles: torch.Tensor) -> torch.Tensor:
    # fmt: off
    return (
        tiles.view(4, 2, 2, 16, 16) # (tile, face row, face column, row, column)
        .unflatten(-2, (4, 4))      # row -> (band, row in band)
        .unflatten(-1, (8, 2))      # column -> (column in vector, vector in band)
        .movedim(-1, -3)            # -> (band, vector in band, row in band, column in vector)
        .flatten(-4, -3)            # (band, vector in band) -> vector
        .flatten(-2)                # (row in band, column in vector) -> lane
    )
    # fmt: on


def walk_length(face_r_dim: int, face_c_dim: int) -> int:
    """
    Vectors the walk covers per face, as vector_count in sfpu/traverse.h: 2 per 4-row band, except that a one-column
    face stops at the first vector of its last band, the one holding column 0.
    """
    bands = math.ceil(face_r_dim / 4)
    return 2 * bands - (face_c_dim == 1)


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    num_faces=[(2, 2), (1, 2), (2, 1), (1, 1)],
    walk_face_r_dim=[16, 8, 4, 2, 1],
    walk_face_c_dim=[16, 1],
    span_size=runtime(
        lambda walk_face_r_dim, walk_face_c_dim: (
            [1]
            if walk_face_c_dim == 1
            else [1, 2, 4] if walk_face_r_dim >= 8 else [1, 2]
        )
    ),
    op=runtime(
        lambda span_size: list(OPS) if span_size > 1 else ["-a", "a-b", "a-b-c"]
    ),
)
def test_sfpu_eltwise(
    formats, walk_face_r_dim, num_faces, walk_face_c_dim, span_size, op
):
    arity, copy, golden_op = OPS[op]
    num_faces_r_dim, num_faces_c_dim = num_faces
    input_dimensions = [4 * 32, 32]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    configuration = TestConfig(
        "sources/sfpu_eltwise_test.cpp",
        formats,
        # The kernel builds a constexpr TensorShape from these, so they must be templates.
        templates=[
            NUM_FACES_R_DIM(num_faces_r_dim, num_faces_r_dim),
            NUM_FACES_C_DIM(num_faces_c_dim, num_faces_c_dim),
            SFPU_WALK_FACE_R_DIM(walk_face_r_dim),
            SFPU_WALK_FACE_C_DIM(walk_face_c_dim),
        ],
        runtimes=[
            NUM_BLOCKS(1),
            NUM_TILES_IN_BLOCK(4),
            SFPU_ELTWISE_SPAN_SIZE(span_size),
            SFPU_ELTWISE_ARITY(arity),
            SFPU_ELTWISE_COPY(copy),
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
    )

    torch_format = format_dict[formats.output_format]
    result = dest_vectors(torch.tensor(configuration.run().result, dtype=torch_format))

    walked = (
        slice(num_faces_r_dim),
        slice(num_faces_c_dim),
        slice(walk_length(walk_face_r_dim, walk_face_c_dim)),
    )
    source = dest_vectors(src_A.to(torch.float32))
    golden = source.clone()
    golden[(OUTPUT_TILE, *walked)] = golden_op(
        *(source[(tile, *walked)] for tile in INPUT_TILES[:arity])
    )
    # The SFPU computes in fp32 and the 16-bit Dest store is the only Float16_b rounding. It truncates where the golden
    # rounds to nearest, so the two differ by at most 1 ULP.
    golden = golden.to(torch_format)

    assert passed_test(
        golden.flatten(), result.flatten(), formats.output_format, max_ulp=1
    )
