# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Tiny-tile (face_r_dim < 16) cross-op restore test for `_llk_unpack_tilize_uninit_`.

Companion to ``test_unpack_tilize_uninit_restore.py``, which covers the
``num_faces`` axis for full 16-row faces. This one covers ``Tile_x_dim_cntx0``,
which uninit restores as ``canonical_unpA_tile_x_dim_cntx(face_r_dim)``, i.e.
``face_r_dim*16`` packed into both halfwords. The restore it replaced read the
``FACE_DIM_16x16`` GPR (``256 | (256 << 16)``), so the two agree only at
``face_r_dim == 16`` and every tiny tile got full-tile geometry written into the
next operand.

No existing tilize test runs ``unpack_tilize`` with ``face_r_dim < 16``, so this
also serves as the first end-to-end exercise of the tiny-tile tilize path.

Flow (same C++ source as Phase 1, ``face_r_dim`` is threaded through every call):
    1. ``unpack_tilize`` of a tiny [face_r_dim, 32] operand A (num_faces=2).
    2. ``_llk_unpack_tilize_uninit_(dst, num_faces, face_r_dim)`` (restore under test).
    3. a plain ``_llk_unpack_A_`` datacopy of the tilized tile, with NO data-format
       reconfig in between.

Because there is no reconfig, the uninit is the only thing that restores
``Tile_x_dim_cntx0`` back to the tiny-tile baseline programmed by
``configure_unpack_AB``. If uninit restored the old ``256|256`` value instead of
``canonical_unpA_tile_x_dim_cntx(face_r_dim)``, the second datacopy reads the
operand with the wrong per-row datum count and the result diverges from the
tilized golden.
"""

import pytest
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import quantize_input_to_unpack_format
from helpers.llk_params import DestAccumulation, NarrowTile, format_dict
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import NARROW_TILE, NUM_FACES, TEST_FACE_DIMS
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor

# Tiny tiles are always 2 horizontal faces ([face_r_dim, 32] => f0 | f1).
TINY_NUM_FACES = 2


@parametrize(
    # Same input format for both ops, so the uninit restore is the only unpacker state reset;
    # the Bfp8_b output has run 1 reconfigure the packer onto a tiny BFP tile.
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
    ],
    dest_acc=[DestAccumulation.Yes, DestAccumulation.No],
    # All sub-16 face row counts. face_r_dim=16 is the Phase 1 baseline and is
    # covered by test_unpack_tilize_uninit_restore.py.
    face_r_dim=[8, 4, 2, 1],
)
def test_unpack_tilize_uninit_restore_tiny(
    formats,
    dest_acc,
    face_r_dim,
):
    if (
        get_chip_architecture() == ChipArchitecture.WORMHOLE
        and formats.output_format.is_block_float()
    ):
        pytest.skip(
            "Wormhole's run 1 packs with run 0's packer config (no reconfig), so it cannot change the output format"
        )
    torch_format = format_dict[formats.output_format]
    # Tiny tile: a single [face_r_dim, 32] tile (2 horizontal faces).
    input_dimensions = [face_r_dim, 32]

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        face_r_dim=face_r_dim,
        num_faces=TINY_NUM_FACES,
    )

    # Golden: the run-1 datacopy is an identity copy of the run-0 tilized tile,
    # so a correct restore yields exactly the tilized tiny operand A. tile_dimensions
    # drives the horizontal 2-face (Nx32) tilize layout for face_r_dim < 16.
    golden_tensor = tilize_block(
        src_A,
        input_dimensions,
        stimuli_format=formats.output_format,
        tile_dimensions=input_dimensions,
    ).flatten()
    # Compare against the packed values: a tiny tile has too few lanes to absorb BFP error.
    golden_tensor = quantize_input_to_unpack_format(
        golden_tensor, formats.output_format
    )

    L1_to_L1_iterations = 2
    configuration = TestConfig(
        "sources/unpack_tilize_uninit_restore_test.cpp",
        formats,
        templates=[],
        runtimes=[
            NARROW_TILE(NarrowTile.No),
            NUM_FACES(TINY_NUM_FACES),
            TEST_FACE_DIMS(face_r_dim=face_r_dim, face_c_dim=16),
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
            num_faces=TINY_NUM_FACES,
            face_r_dim=face_r_dim,
            # Tiny tile is dense (face_r_dim * 32 row-major elements): no padding to 32x32,
            # and the dense layout also sizes the BFP result readback.
            tile_dimensions=input_dimensions,
            use_dense_tile_dimensions=True,
        ),
        dest_acc=dest_acc,
        L1_to_L1_iterations=L1_to_L1_iterations,
    )

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        L1_to_L1_iterations=L1_to_L1_iterations,
    ), "Assert against golden failed"
