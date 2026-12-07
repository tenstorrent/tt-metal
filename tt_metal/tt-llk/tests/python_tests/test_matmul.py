# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from typing import List

import pytest
import torch
from helpers.device import BootMode
from helpers.format_config import DataFormat, FormatConfig, is_dest_acc_needed
from helpers.golden_generators import TILE_DIM, MatmulGolden, get_golden_generator
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    DEST_ACC_MODES,
    DestAccumulation,
    DestSync,
    PerfRunType,
    Transpose,
    format_dict,
)
from helpers.matmul_sweep import (
    generate_matmul_dimension_combinations,
    generate_tile_dims,
    matmul_fits_l1,
)
from helpers.param_config import (
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.blaze import compile_only
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_INDEX,
    DEST_SYNC,
    IN_TILE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_ROW_MOP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PARTIAL_FACE,
    PERF_RUN_TYPE,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test


def generate_format_aware_matmul_combinations(
    formats_list: List[FormatConfig],
    dest_acc_modes: List[DestAccumulation],
):
    """
    Generate matmul dimension combinations for multiple tiles.

    Rules:
    1. Format outliers (Float16_b->Float16, Bfp8_b->Float16) MUST use dest_acc=Yes
    2. Running matmul tests on DestSync.Half, max tile count is 8
    3. When dest_acc=Yes: max 4 tiles (32-bit dest register)
    4. When dest_acc=No: max 8 tiles (16-bit dest register)

    Returns: List of (formats, dest_acc, ct_dim, rt_dim, kt_dim) tuples
    """
    combinations = []

    for fmt in formats_list:
        for dest_acc in dest_acc_modes:
            max_tiles = max_dest_tiles(
                dest_acc == DestAccumulation.Yes or is_dest_acc_needed(fmt)
            )
            dimensions_list = generate_matmul_dimension_combinations(max_tiles)
            combinations.extend(
                [
                    (
                        fmt,
                        dest_acc,
                        input_B_dims[1] // TILE_DIM,
                        input_A_dims[0] // TILE_DIM,
                        input_A_dims[1] // TILE_DIM,
                    )
                    for input_A_dims, input_B_dims in dimensions_list
                ]
            )

    return combinations


# Generate format-aware combinations
MATMUL_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b]
)

ALL_MATMUL_COMBINATIONS = generate_format_aware_matmul_combinations(
    MATMUL_FORMATS, DEST_ACC_MODES
)


MATMUL_AXIS_NAMES = ("formats", "dest_acc", "ct_dim", "rt_dim", "kt_dim")


def matmul_parameters(math_fidelity, dest_sync, matmul_dims, loop_factor):
    """Templates and runtimes of matmul_test.cpp, shared by test_matmul and perf_matmul.

    The kernel also reads the dest index, block, tile-shape and partial-face params; perf_matmul's
    report has no columns for them, so they stay compile-only. Parameters with one value per variant
    are templates, so the kernel sees them as constants.
    """
    templates = [
        MATH_FIDELITY(math_fidelity),
        DEST_SYNC(dest_sync),
        THROTTLE_LEVEL(),
        compile_only(MATMUL_ROW_MOP()),
        LOOP_FACTOR(loop_factor),
        UNPACK_TRANS_FACES(Transpose.No),
        NUM_FACES(),
        compile_only(DEST_INDEX()),
        compile_only(PARTIAL_FACE()),
        compile_only(IN_TILE_DIMS()),
        compile_only(NUM_BLOCKS()),
    ]
    runtimes = [
        TILE_COUNT(matmul_dims.rt_dim * matmul_dims.ct_dim * matmul_dims.kt_dim),
        compile_only(UNPACK_TRANS_WITHIN_FACE(Transpose.No)),
        compile_only(NUM_TILES_IN_BLOCK(matmul_dims.rt_dim * matmul_dims.ct_dim)),
        CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
    ]
    return templates, runtimes


@parametrize(
    math_fidelity=ALL_MATH_FIDELITIES,
    **flat_axes(MATMUL_AXIS_NAMES, ALL_MATMUL_COMBINATIONS),
)
# Note: this test is used to test boot modes, that is why it has them piped as default arguments to the test itself
def test_matmul(
    math_fidelity,
    formats,
    dest_acc,
    ct_dim,
    rt_dim,
    kt_dim,
    boot_mode=BootMode.DEFAULT,
):
    torch_format = format_dict[formats.output_format]

    # A, B and the result are addressed through their real L1 buffers
    if not matmul_fits_l1(formats, rt_dim, ct_dim, kt_dim):
        pytest.skip(f"matmul {rt_dim}x{ct_dim}x{kt_dim} does not fit in L1")

    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

    sfpu_false_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

    # Calculate all matmul dimensions using helper function
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        src_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        # Golden cannot model FPU strided for tilized data computation, so we tilize output after computation
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    if formats.input_format != DataFormat.Bfp8_b:
        tilized_A = tilize_block(
            src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
        )
        tilized_B = tilize_block(
            src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
        )
    else:
        # BFP8 format requires special handling for tilization
        tilized_A = src_A
        tilized_B = src_B

    templates, runtimes = matmul_parameters(
        math_fidelity, DestSync.Half, matmul_dims, loop_factor=1
    )
    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[*templates, PERF_RUN_TYPE(PerfRunType.L1_TO_L1)],
        runtimes=runtimes,
        variant_stimuli=StimuliConfig(
            tilized_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        dest_acc=dest_acc,
        boot_mode=boot_mode,
    )

    res_from_L1 = configuration.run().result

    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"
