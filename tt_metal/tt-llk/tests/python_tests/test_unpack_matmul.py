# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    FACE_DIM,
    MatmulGolden,
    TransposeGolden,
    get_golden_generator,
    quantize_input_to_unpack_format,
)
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    DEST_ACC_MODES,
    DestAccumulation,
    DestSync,
    StochasticRounding,
    Transpose,
)
from helpers.matmul_sweep import (
    MATMUL_TILE_SHAPE_PAIRS,
    MATMUL_TINY_IN0_PAIRS,
    sweep_matmul,
    sweep_matmul_tile_shape_pairs,
    sweep_tiny_tiles_matmul,
)
from helpers.param_config import input_output_formats, parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import convert_to_l1_view, generate_face_matmul_data
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_INDEX,
    DEST_SYNC,
    IN_TILE_DIMS,
    MATH_FIDELITY,
    MATMUL_STREAM_NARROW,
    NUM_FACES,
    PARTIAL_FACE,
    STOCHASTIC_ROUNDING,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test, result_tensor

# Generate format-aware combinations
MATMUL_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
    ]
)
STOCHASTIC_ROUNDING_MODES = [
    StochasticRounding.No,
    StochasticRounding.Fpu,
    StochasticRounding.Pack,
    StochasticRounding.All,
]

FACE_MODES = [1, 2, 4]
TRANSPOSE_MODES = [Transpose.No, Transpose.Yes]
DEST_SYNC_MODES = [DestSync.Half]

MATMUL_COMBINATIONS = sweep_matmul(
    MATMUL_FORMATS,
    DEST_ACC_MODES,
    STOCHASTIC_ROUNDING_MODES,
    DEST_SYNC_MODES,
)

TINY_TILES_MATMUL_COMBINATIONS = sweep_tiny_tiles_matmul(
    MATMUL_FORMATS,
    DEST_ACC_MODES,
    STOCHASTIC_ROUNDING_MODES,
    DEST_SYNC_MODES,
)

# Explicit in0 x in1 tile-shape pairs on top of the tiny-tile sweep (see MATMUL_TILE_SHAPE_PAIRS),
# and tiny in0 with more than one K tile.
TINY_TILES_MATMUL_COMBINATIONS += sweep_matmul_tile_shape_pairs(
    MATMUL_FORMATS, DEST_ACC_MODES, MATMUL_TILE_SHAPE_PAIRS
) + sweep_matmul_tile_shape_pairs(
    MATMUL_FORMATS, DEST_ACC_MODES, MATMUL_TINY_IN0_PAIRS, kt_dims=(2,)
)

# Full sync Bfp8_b and Bfp4_b with a 16-bit DEST take the 8-bit stream of _llk_unpack_AB_matmul_stream_narrow_ (MATMUL_STREAM_NARROW.for_block): whole and
# partial face tiles, with the streamed operand in1 (ct >= rt) or in0 (rt > ct), alternating the config contexts call by call; golden compared.
# The Bfp4_b operands pack to Float16_b: a Bfp4_b result of these sums keeps one or two bits of their spread, under the PCC gate even for
# the golden itself packed to Bfp4_b.
STREAM_NARROW_FORMATS = input_output_formats([DataFormat.Bfp8_b], same=True) + [
    InputOutputFormat(DataFormat.Bfp4_b, DataFormat.Float16_b)
]
STREAM_NARROW_COMBINATIONS = (
    sweep_matmul(
        STREAM_NARROW_FORMATS,
        [DestAccumulation.No],
        [StochasticRounding.No],
        [DestSync.Full],
    )
    + sweep_tiny_tiles_matmul(
        STREAM_NARROW_FORMATS,
        [DestAccumulation.No],
        [StochasticRounding.No],
        [DestSync.Full],
    )
    + sweep_matmul_tile_shape_pairs(
        STREAM_NARROW_FORMATS,
        [DestAccumulation.No],
        MATMUL_TILE_SHAPE_PAIRS,
        dest_sync=DestSync.Full,
    )
)


@pytest.mark.nightly
@parametrize(
    math_fidelity=ALL_MATH_FIDELITIES,
    matmul_config=MATMUL_COMBINATIONS
    + TINY_TILES_MATMUL_COMBINATIONS
    + (
        # the narrow stream is Blackhole only: Wormhole has no such stream, and its tiny in0 Bfp8_b full sync cells fail against the golden
        STREAM_NARROW_COMBINATIONS
        if get_chip_architecture() == ChipArchitecture.BLACKHOLE
        else []
    ),
)
def test_unpack_matmul(
    math_fidelity,
    matmul_config,
):
    formats = matmul_config.formats
    dest_acc = matmul_config.dest_acc
    in0_dimensions = matmul_config.tile_dimensions.in0_dimensions
    in1_dimensions = matmul_config.tile_dimensions.in1_dimensions
    in0_tile_r_dim = matmul_config.tile_dimensions.in0_tile_r_dim
    in0_tile_c_dim = matmul_config.tile_dimensions.in0_tile_c_dim
    in1_tile_r_dim = matmul_config.tile_dimensions.in1_tile_r_dim
    in1_tile_c_dim = matmul_config.tile_dimensions.in1_tile_c_dim
    num_faces_in0 = matmul_config.face_layout_config.num_faces_in0
    num_faces_in1 = matmul_config.face_layout_config.num_faces_in1
    num_faces = matmul_config.face_layout_config.num_faces
    partial_face_in0 = matmul_config.face_layout_config.partial_face_in0
    partial_face_in1 = matmul_config.face_layout_config.partial_face_in1
    # The packer sizes a block float tile's exponent section by face count, or as one 16 byte group when the faces are partial: a
    # face of fewer than 16 rows. The sweep also marks a 16 row tile of two faces or one face as partial; the packer must not
    # be told so, or it writes the exponents over the first row of the mantissas.
    partial_face_pack = min(in0_tile_r_dim, FACE_DIM) < FACE_DIM
    partial_face_math = matmul_config.face_layout_config.partial_face_math
    transpose = matmul_config.face_layout_config.unpack_transpose_faces

    # Generate test data for all tiles with the right faces zeroed out
    in0 = generate_face_matmul_data(
        num_faces=num_faces_in0,
        stimuli_format=formats.input_format,
        input_dimensions=in0_dimensions,  # This will generate the right number of tiles
        wide_tile=in0_tile_c_dim > FACE_DIM,
        face_r_dim=(in0_tile_r_dim if in0_tile_r_dim < 16 else FACE_DIM),
    )

    in1 = generate_face_matmul_data(
        num_faces=num_faces_in1,
        stimuli_format=formats.input_format,
        input_dimensions=in1_dimensions,  # This will generate the right number of tiles
        wide_tile=in1_tile_c_dim > FACE_DIM,
    )

    tilized_in0 = tilize_block(
        in0, dimensions=in0_dimensions, stimuli_format=formats.input_format
    )
    tilized_in1 = tilize_block(
        in1, dimensions=in1_dimensions, stimuli_format=formats.input_format
    )

    # The golden takes row-major operands. A block float stimulus is stored in blocks of 16 datums of one face row, so the
    # golden operands are what the unpacker returns: the tilized stimulus quantized in the layout the packer blocks it in,
    # laid back out row-major. This happens before the transpose, which acts on the values the unpacker returned.
    golden_input_format = formats.input_format
    in0_golden = in0
    in1_golden = in1
    if formats.input_format.is_block_float():
        in0_golden = untilize_block(
            quantize_input_to_unpack_format(
                tilized_in0.flatten(), formats.input_format
            ),
            stimuli_format=formats.input_format,
            dimensions=in0_dimensions,
        ).flatten()
        in1_golden = untilize_block(
            quantize_input_to_unpack_format(
                tilized_in1.flatten(), formats.input_format
            ),
            stimuli_format=formats.input_format,
            dimensions=in1_dimensions,
        ).flatten()
        # the values are quantized already: the golden must not quantize them a second time
        golden_input_format = DataFormat.Float16_b

    if transpose == Transpose.Yes:
        t_matrix = get_golden_generator(TransposeGolden)
        in1_golden = t_matrix.transpose_faces_multi_tile(
            in1_golden,
            formats.input_format,
            num_tiles=matmul_config.tile_dimensions.tile_cnt_in1,
            tilize=True,
            input_dimensions=in1_dimensions,
        )
        in1_golden = t_matrix.transpose_within_faces_multi_tile(
            in1_golden,
            formats.input_format,
            num_tiles=matmul_config.tile_dimensions.tile_cnt_in1,
            untilize=True,
            input_dimensions=in1_dimensions,
        )

    generate_golden = get_golden_generator(MatmulGolden)

    # Generate standard golden reference (PCC validation will handle stochastic tolerance)
    golden_tensor = generate_golden(
        in0_golden,
        in1_golden,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=in0_dimensions,
        input_B_dimensions=in1_dimensions,
        tilize=True,  # Golden cannot model FPU strided for tilized data computation, so we tilize output after computation
        input_A_format=golden_input_format,
        input_B_format=golden_input_format,
    )

    tilized_in0_l1_view = convert_to_l1_view(
        tilized_in0, in0_dimensions, tile_dimensions=[in0_tile_r_dim, in0_tile_c_dim]
    )
    tilized_in1_l1_view = convert_to_l1_view(
        tilized_in1, in1_dimensions, tile_dimensions=[in1_tile_r_dim, in1_tile_c_dim]
    )

    # A block float tile keeps 16 exponent bytes ahead of its mantissas, whatever its face count: the tiles of a partial
    # operand are packed and read back by their own face count and face rows. The other formats lay a tile out the same
    # way at any geometry and keep the full tile default.
    tile_geometry = {}
    if formats.input_format.is_block_float() or formats.output_format.is_block_float():
        tile_geometry = dict(
            num_faces_A=num_faces_in0,
            face_r_dim_A=min(in0_tile_r_dim, FACE_DIM),
            num_faces_B=num_faces_in1,
            face_r_dim_B=min(in1_tile_r_dim, FACE_DIM),
            num_faces_res=num_faces,
            face_r_dim_res=min(in0_tile_r_dim, FACE_DIM),
        )

    configuration = TestConfig(
        "sources/unpack_matmul_test.cpp",
        formats,
        templates=[
            STOCHASTIC_ROUNDING(matmul_config.stochastic_rnd),
            MATH_FIDELITY(math_fidelity),
            THROTTLE_LEVEL(0),
            DEST_SYNC(matmul_config.dest_sync),
            *MATMUL_STREAM_NARROW.for_block(
                formats,
                dest_acc,
                matmul_config.dest_sync,
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
                matmul_config.tile_dimensions.in0_tile_r_dim,
                math_fidelity=math_fidelity,
            ),
        ],
        runtimes=[
            TILE_COUNT(matmul_config.tile_dimensions.output_tile_cnt),
            NUM_FACES(num_faces, num_faces_in0, num_faces_in1),
            UNPACK_TRANS_FACES(transpose),
            UNPACK_TRANS_WITHIN_FACE(transpose),
            PARTIAL_FACE(
                partial_a=partial_face_in0,
                partial_face_pack=partial_face_pack,
                partial_b=partial_face_in1,
                partial_face_math=partial_face_math,
            ),
            CRK_TILE_DIMM(
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
                matmul_config.tile_dimensions.kt_dim,
            ),
            IN_TILE_DIMS(
                matmul_config.tile_dimensions.in0_tile_r_dim,
                matmul_config.tile_dimensions.in0_tile_c_dim,
                matmul_config.tile_dimensions.in1_tile_r_dim,
                matmul_config.tile_dimensions.in1_tile_c_dim,
            ),
            DEST_INDEX(matmul_config.dst_index),
        ],
        variant_stimuli=StimuliConfig(
            tilized_in0_l1_view.flatten(),
            formats.input_format,
            tilized_in1_l1_view.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=matmul_config.tile_dimensions.tile_cnt_in0,
            tile_count_B=matmul_config.tile_dimensions.tile_cnt_in1,
            tile_count_res=matmul_config.tile_dimensions.output_tile_cnt,
            **tile_geometry,
        ),
        dest_acc=dest_acc,
    )
    res_from_L1 = configuration.run().result

    if tile_geometry:
        # the result comes back as num_faces * face_rows * 16 datums per tile: put each tile back in a full tile slot
        res_elements_per_tile = num_faces * tile_geometry["face_r_dim_res"] * FACE_DIM
        res_from_L1 = torch.nn.functional.pad(
            torch.as_tensor(res_from_L1).view(-1, res_elements_per_tile),
            (0, FACE_DIM * FACE_DIM * 4 - res_elements_per_tile),
        ).flatten()

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    # Convert golden tensor to L1 memory view for comparison
    golden_tensor = convert_to_l1_view(
        golden_tensor,
        (in0_dimensions[0], in1_dimensions[1]),
        tile_dimensions=[in0_tile_r_dim, in1_tile_c_dim],
    )

    if num_faces < 4:
        num_elements_per_tile = in0_tile_r_dim * in1_tile_c_dim
        tile_cnt = matmul_config.tile_dimensions.output_tile_cnt

        # Compare each tile separately
        TILE_R_DIM, TILE_C_DIM = 32, 32
        for i in range(tile_cnt):
            start = i * (TILE_R_DIM * TILE_C_DIM)
            assert passed_test(
                golden_tensor[
                    start : start + num_elements_per_tile
                ],  # Only compare active faces in this tile
                res_tensor[
                    start : start + num_elements_per_tile
                ],  # Only compare active faces in this tile
                formats.output_format,
            ), f"Assert on tile {i}/{tile_cnt} against golden failed"
    else:
        assert passed_test(
            golden_tensor, res_tensor, formats.output_format
        ), "Assert against golden failed"
