# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the experimental matmul whose input 0 is tilized from row-major L1.

Exercises experimental/llk_unpack_matmul_tilize_in0.h (UNPACKER1 tilizes each input 0 tile into SrcB as it loads it,
at the row pitch of the row-major source) with the ordinary block matmul math and with
experimental/llk_math_matmul_reuse.h (one product at a time, releasing only the source register the next product
reloads). Input 0 goes to L1 as it is, row-major; input 1 tiled. The product equals the ordinary matmul of the two, so
the golden is MatmulGolden.

Walks (MatmulTilizeIn0Walk): Block, the [1, ct_dim] MOP of the unpack with _llk_math_matmul_block_; Snake, the
serpentine over a Dest section that releases SrcA along a row, SrcB at a row change and both at the end of a K step;
SnakeZ, the same with input 0 loaded by UNPACKER1's Z counter.

Dimensions are output grids (rt, ct, kt): a single tile, a full-width row, a full-height column, a snake that turns on
an odd row width, and one output three Dest sections tall (bank 0 -> 1 -> 0). Fidelity changes the math's phase loop,
so it is swept on Float16 (Float16_b caps at LoFi). MX formats are not covered: the metal API above these functions
rejects MxFp4 sources and 2x register formats.

Functional only: the walks are the building blocks of the Quasar conv2d codegen kernels, whose performance is measured
at the op level.
"""

import pytest
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
    get_valid_math_fidelities,
)
from helpers.data_format_inference import data_formats
from helpers.device import BootMode
from helpers.format_config import DataFormat, is_dest_acc_needed
from helpers.golden_generators import MatmulGolden, get_golden_generator
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    MatmulTilizeIn0Walk,
)
from helpers.matmul_sweep import generate_tile_dims
from helpers.param_config import (
    input_output_formats,
    max_dest_tiles,
    parametrize,
    runtime,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    MATH_FIDELITY,
    MATMUL_TILIZE_IN0_WALK,
    NUM_FACES,
    TILE_COUNT,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test, result_tensor

# The tilize-in0 unpack produces full 32x32 tiles only.
NUM_FACES_PER_TILE = 4
TILE_DIM = 32
DEST_SYNC_MODE = DestSync.Half

WALKS = [
    MatmulTilizeIn0Walk.Block,
    MatmulTilizeIn0Walk.Snake,
    MatmulTilizeIn0Walk.SnakeZ,
]


def _grid_dimensions(rt, ct, kt):
    return ([rt * TILE_DIM, kt * TILE_DIM], [kt * TILE_DIM, ct * TILE_DIM])


def _output_grids(dest_acc, formats):
    """(rt, ct, kt) output grids for a Dest section of `capacity` tiles (see the module docstring)."""
    capacity = max_dest_tiles(
        is_dest_acc_needed(formats) or dest_acc == DestAccumulation.Yes,
        DEST_SYNC_MODE,
    )
    grids = [
        (1, 1, 1),
        (1, capacity, 2),
        (capacity, 1, 2),
        (2, 2, 3),
        (2, 3, 2),
        (3 * capacity // 2, 2, 2),
    ]
    return [_grid_dimensions(*grid) for grid in grids]


def _run_matmul_tilize_in0(
    walk,
    math_fidelity,
    formats,
    dest_acc,
    input_A_dimensions,
    input_B_dimensions,
    boot_mode,
):
    stimuli_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=stimuli_spec,
        spec_B=stimuli_spec,
        output_format=formats.output_format,
    )

    # Input 0 stays row-major: the unpacker tilizes it. Input 1 is tiled.
    tilized_B = tilize_block(
        src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
    )

    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    pack_src_format = data_formats(
        input_format=formats.input_format,
        input_format_B=formats.input_format_B,
        output_format=formats.output_format,
        is_fp32_dest_acc_en=dest_acc,
        num_iterations=1,
        unpacking_to_dest=False,
        register_format_hint=formats.register_format_hint,
    )[0].pack_src

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        src_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
        math_format=pack_src_format,
        dest_acc=dest_acc,
    )

    configuration = TestConfig(
        test_name="sources/quasar/matmul_tilize_in0_quasar_test.cpp",
        formats=formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            MATMUL_TILIZE_IN0_WALK(walk),
            DEST_SYNC(DEST_SYNC_MODE),
        ],
        runtimes=[
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            TILE_COUNT(matmul_dims.output_tile_cnt),
            NUM_FACES(NUM_FACES_PER_TILE, NUM_FACES_PER_TILE, NUM_FACES_PER_TILE),
        ],
        variant_stimuli=StimuliConfig(
            src_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt,
            num_faces=NUM_FACES_PER_TILE,
        ),
        unpack_to_dest=False,
        dest_acc=dest_acc,
        boot_mode=boot_mode,
    )

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


@pytest.mark.quasar
@parametrize(
    walk=WALKS,
    math_fidelity=[MathFidelity.LoFi],
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    dimensions=runtime(lambda formats, dest_acc: _output_grids(dest_acc, formats)),
)
def test_matmul_tilize_in0_quasar(
    walk,
    math_fidelity,
    formats,
    dest_acc,
    dimensions,
    boot_mode=BootMode.DEFAULT,
):
    input_A_dimensions, input_B_dimensions = dimensions
    _run_matmul_tilize_in0(
        walk,
        math_fidelity,
        formats,
        dest_acc,
        input_A_dimensions,
        input_B_dimensions,
        boot_mode,
    )


# The reuse math replays the fidelity phases per product; the block walk is the ordinary matmul math.
@pytest.mark.quasar
@parametrize(
    walk=[MatmulTilizeIn0Walk.Block, MatmulTilizeIn0Walk.Snake],
    formats=input_output_formats([DataFormat.Float16]),
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    dest_acc=[DestAccumulation.No],
    dimensions=runtime([_grid_dimensions(2, 3, 2)]),
)
def test_matmul_tilize_in0_quasar_fidelity(
    walk,
    formats,
    math_fidelity,
    dest_acc,
    dimensions,
    boot_mode=BootMode.DEFAULT,
):
    input_A_dimensions, input_B_dimensions = dimensions
    _run_matmul_tilize_in0(
        walk,
        math_fidelity,
        formats,
        dest_acc,
        input_A_dimensions,
        input_B_dimensions,
        boot_mode,
    )
