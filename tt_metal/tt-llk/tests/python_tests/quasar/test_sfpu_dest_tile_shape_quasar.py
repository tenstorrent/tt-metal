# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
SFPU ops that name no tile shape must address Dest the way the copy that filled it did.

A Dest section takes two tiles of the swept shape at indices 0 and 1. The kernel negates each
in place and adds them into index 0 or 1, through the macros the Compute API uses, then packs
that index. On a tile shorter than 32x32 the result is only right when the SFPU ops size a Dest
index by the stride the last math init recorded (tt-metal #68137).
"""

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.llk_params import (
    DataCopyType,
    DestAccumulation,
    DestSync,
    UnpackerEngine,
    format_dict,
)
from helpers.param_config import input_output_formats, parametrize, runtime
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DATA_COPY_TYPE,
    DEST_SYNC,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    SFPU_TILE_INDICES,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor

TILES_PER_BLOCK = 2
# Three Dest sections walk bank 0 -> 1 -> 0 under SyncHalf.
NUM_SECTIONS = 3

# (format, Dest width, unpack to Dest): both ways of filling a 16-bit Dest, and the 32-bit Dest.
DEST_FILL_VARIANTS = [
    (DataFormat.Float16_b, DestAccumulation.No, False),
    (DataFormat.Float16_b, DestAccumulation.No, True),
    (DataFormat.Float32, DestAccumulation.Yes, True),
]

# 64-, 32- and 16-row Dest slots: four faces, two faces side by side or stacked, one face.
TILE_DIMENSIONS = [[32, 32], [16, 32], [32, 16], [16, 16]]


@pytest.mark.quasar
@parametrize(
    dest_fill=DEST_FILL_VARIANTS,
    tile_dimensions=runtime(TILE_DIMENSIONS),
    dst_tile_idx=runtime([0, 1]),
)
def test_sfpu_dest_tile_shape_quasar(dest_fill, tile_dimensions, dst_tile_idx):
    data_format, dest_acc, unpack_to_dest = dest_fill
    formats = input_output_formats([data_format], same=True)[0]
    tile_shape = construct_tile_shape(tile_dimensions)
    num_faces = tile_shape.total_num_faces()

    tile_cnt = NUM_SECTIONS * TILES_PER_BLOCK
    input_dimensions = [tile_dimensions[0] * tile_cnt, tile_dimensions[1]]

    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
    )
    assert tile_cnt_A == tile_cnt

    # The ops are elementwise, so the order of the datums inside a tile does not matter.
    tiles = src_A.to(torch.float32).reshape(tile_cnt, -1)
    golden_tensor = (
        (-(tiles[0::TILES_PER_BLOCK] + tiles[1::TILES_PER_BLOCK]))
        .flatten()
        .to(format_dict[formats.output_format])
    )

    configuration = TestConfig(
        "sources/quasar/sfpu_dest_tile_shape_quasar_test.cpp",
        formats,
        templates=[
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(
                UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
            ),
            DEST_SYNC(DestSync.Half),
        ],
        runtimes=[
            TILE_COUNT(tile_cnt),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(tile_shape.face_r_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            NUM_BLOCKS(NUM_SECTIONS),
            SFPU_TILE_INDICES(
                src0_tile_idx=0, src1_tile_idx=1, dst_tile_idx=dst_tile_idx
            ),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=tile_cnt,
            tile_count_res=NUM_SECTIONS,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        unpack_to_dest=unpack_to_dest,
        dest_acc=dest_acc,
    )

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"
