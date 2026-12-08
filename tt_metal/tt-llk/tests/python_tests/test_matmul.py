# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from typing import List

import pytest
import torch
from conftest import blackhole_only, skip_for_wormhole
from helpers.device import BootMode
from helpers.format_config import DataFormat, FormatConfig, is_dest_acc_needed
from helpers.golden_generators import TILE_DIM, MatmulGolden, get_golden_generator
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    DEST_ACC_MODES,
    DestAccumulation,
    DestSync,
    MathFidelity,
    PerfRunType,
    Transpose,
    format_dict,
)
from helpers.matmul_sweep import (
    generate_matmul_dimension_combinations,
    generate_tile_dims,
)
from helpers.param_config import (
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    parametrize_smoke,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_DYN_SECTIONS,
    MATMUL_DYN_SWITCH,
    MATMUL_NEXT_OP_BASE,
    MATMUL_PHASE_ELIDE,
    MATMUL_ROW_END_FOLD,
    MATMUL_ROW_MOP,
    MATMUL_STREAM_NARROW,
    NUM_FACES,
    PERF_RUN_TYPE,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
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
    row_mop=False,
    dest_sync=DestSync.Half,
    source="sources/matmul_test.cpp",
    dyn_switch=None,
):
    torch_format = format_dict[formats.output_format]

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

    configuration = TestConfig(
        source,
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            *MATMUL_PHASE_ELIDE.for_block(formats, math_fidelity, dest_acc, 0),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            DEST_SYNC(dest_sync),
            THROTTLE_LEVEL(),
            *([MATMUL_ROW_MOP()] if row_mop else []),
            *([MATMUL_DYN_SWITCH()] if dyn_switch else []),
            *MATMUL_STREAM_NARROW.for_block(
                formats,
                dest_acc,
                dest_sync,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                math_fidelity=math_fidelity,
            ),
            *MATMUL_ROW_END_FOLD.for_block(matmul_dims.ct_dim, matmul_dims.rt_dim),
        ],
        runtimes=[
            NUM_FACES(),
            TILE_COUNT(matmul_dims.output_tile_cnt),
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            LOOP_FACTOR(1),
            UNPACK_TRANS_FACES(Transpose.No),
        ],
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


# Full-sync DEST blocks with rows of more than 8 streamed tiles, run in both config contexts (kt_dim 2): the unpack
# MOP's zmask must cover the whole row (a 16-tile DEST). test_matmul keeps half sync, whose blocks stop at 8 tiles.
FULL_SYNC_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Bfp8_b], same=True
)
FULL_SYNC_BLOCKS = [
    ((rt * 32, kt * 32), (kt * 32, ct * 32))
    for rt, ct, kt in [(1, 16, 2), (16, 1, 2), (2, 8, 2), (8, 2, 2), (4, 4, 2)]
]


# Wormhole's unpack AB matmul MOP zmask covers 8 tiles in config context 1, short of the 16-tile rows here.
@skip_for_wormhole
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=FULL_SYNC_FORMATS,
    dims=FULL_SYNC_BLOCKS,
)
def test_matmul_full_sync(math_fidelity, formats, dims):
    torch_format = format_dict[formats.output_format]
    input_A_dimensions = list(dims[0])
    input_B_dimensions = list(dims[1])

    sfpu_false_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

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

    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            DEST_SYNC(DestSync.Full),
            THROTTLE_LEVEL(),
        ],
        runtimes=[
            NUM_FACES(),
            TILE_COUNT(matmul_dims.output_tile_cnt),
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            LOOP_FACTOR(1),
            UNPACK_TRANS_FACES(Transpose.No),
        ],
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
        dest_acc=DestAccumulation.No,
    )

    res_from_L1 = configuration.run().result

    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


# A dynamic throttle change between k steps (matmul_dyn_switch_test.cpp: even steps run the form of the init, odd ones the
# throttled tile MOP), re-initialised by the switch path (dyn_switch) and by the full init, against the golden, on the tile and
# the row form, at both DEST syncs.
DYN_SWITCH_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Bfp8_b], same=True
)
DYN_SWITCH_BLOCKS = [
    ((rt * 32, kt * 32), (kt * 32, ct * 32))
    for rt, ct, kt in [(1, 1, 5), (2, 2, 4), (1, 4, 3), (4, 1, 3), (2, 4, 4), (1, 8, 3)]
]


DYN_SWITCH_SMOKE_BLOCKS = [DYN_SWITCH_BLOCKS[1], DYN_SWITCH_BLOCKS[5]]


# Smoke pairs LoFi with Float16_b and HiFi2 with Bfp8_b and each block with both syncs and both forms, the nightly runs the rest.
def _dyn_switch_smoke(math_fidelity, formats, dims, dest_sync, row_mop, dyn_switch):
    return (math_fidelity == MathFidelity.LoFi) == (
        formats == DYN_SWITCH_FORMATS[0]
    ) and DYN_SWITCH_SMOKE_BLOCKS.index(dims) == (
        (dest_sync == DestSync.Full) != row_mop
    )


@blackhole_only
@parametrize_smoke(
    _dyn_switch_smoke,
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=DYN_SWITCH_FORMATS,
    dims=DYN_SWITCH_SMOKE_BLOCKS,
    dest_sync=[DestSync.Half, DestSync.Full],
    row_mop=[False, True],
    dyn_switch=[False, True],
)
def test_matmul_dyn_switch(
    math_fidelity, formats, dims, dest_sync, row_mop, dyn_switch
):
    _dyn_switch(math_fidelity, formats, dims, dest_sync, row_mop, dyn_switch)


@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=DYN_SWITCH_FORMATS,
    dims=[d for d in DYN_SWITCH_BLOCKS if d not in DYN_SWITCH_SMOKE_BLOCKS],
    dest_sync=[DestSync.Half, DestSync.Full],
    row_mop=[False, True],
    dyn_switch=[False, True],
)
def test_matmul_dyn_switch_rest(
    math_fidelity, formats, dims, dest_sync, row_mop, dyn_switch
):
    _dyn_switch(math_fidelity, formats, dims, dest_sync, row_mop, dyn_switch)


def _dyn_switch(math_fidelity, formats, dims, dest_sync, row_mop, dyn_switch):
    rt_dim, kt_dim = (d // TILE_DIM for d in dims[0])
    ct_dim = dims[1][1] // TILE_DIM
    test_matmul(
        math_fidelity,
        formats,
        DestAccumulation.No,
        ct_dim,
        rt_dim,
        kt_dim,
        row_mop=row_mop,
        dest_sync=dest_sync,
        source="sources/matmul_dyn_switch_test.cpp",
        dyn_switch=dyn_switch,
    )


# Three consecutive half sync DEST sections of the dynamic switch source on the real buffers, each section's result tiles against the golden: the DEST base
# hand-off of the single stall section end with next_op_sets_base 0 and 1 and a 16 bit and a 32 bit DEST (test_matmul fixes the 16 bit DEST, one section and
# derives the flag from the DEST width). Every block fits the four tiles of a half sync 32 bit DEST.
DYN_SECTIONS = 3
DYN_SECTIONS_BLOCKS = DYN_SWITCH_BLOCKS[:4]


# Smoke pairs LoFi with Float16_b and HiFi2 with Bfp8_b on the dynamic switch, a block for each DEST width and flag, both forms, the nightly runs the rest.
def _dyn_sections_smoke(
    math_fidelity, formats, dest_acc, dims, next_op_sets_base, row_mop, dyn_switch
):
    return (
        (math_fidelity == MathFidelity.LoFi) == (formats == DYN_SWITCH_FORMATS[0])
        and dyn_switch
        and DYN_SECTIONS_BLOCKS.index(dims)
        == 2 * (dest_acc == DestAccumulation.Yes) + next_op_sets_base
    )


@blackhole_only
@parametrize_smoke(
    _dyn_sections_smoke,
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=DYN_SWITCH_FORMATS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    dims=DYN_SECTIONS_BLOCKS,
    next_op_sets_base=[0, 1],
    row_mop=[False, True],
    dyn_switch=[False, True],
)
def test_matmul_dyn_switch_sections(
    math_fidelity, formats, dest_acc, dims, next_op_sets_base, row_mop, dyn_switch
):
    rt_dim, kt_dim = (d // TILE_DIM for d in dims[0])
    ct_dim = dims[1][1] // TILE_DIM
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
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))
    golden_tensor = get_golden_generator(MatmulGolden)(
        src_A,
        src_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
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
        tilized_A = src_A
        tilized_B = src_B

    configuration = TestConfig(
        "sources/matmul_dyn_switch_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            *MATMUL_PHASE_ELIDE.for_block(formats, math_fidelity, dest_acc, 0),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            DEST_SYNC(DestSync.Half),
            THROTTLE_LEVEL(),
            MATMUL_DYN_SECTIONS(),
            MATMUL_NEXT_OP_BASE(next_op_sets_base),
            *([MATMUL_ROW_MOP()] if row_mop else []),
            *([MATMUL_DYN_SWITCH()] if dyn_switch else []),
        ],
        runtimes=[
            NUM_FACES(),
            TILE_COUNT(matmul_dims.output_tile_cnt),
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            LOOP_FACTOR(DYN_SECTIONS),
            UNPACK_TRANS_FACES(Transpose.No),
        ],
        variant_stimuli=StimuliConfig(
            tilized_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt * DYN_SECTIONS,
        ),
        dest_acc=dest_acc,
    )
    res_from_L1 = configuration.run().result

    section_len = len(golden_tensor)
    assert (
        len(res_from_L1) == DYN_SECTIONS * section_len
    ), "Result tensor and golden tensors are not of the same length"
    res_tensor = torch.tensor(res_from_L1, dtype=format_dict[formats.output_format])
    for section in range(DYN_SECTIONS):
        assert passed_test(
            golden_tensor,
            res_tensor[section * section_len : (section + 1) * section_len],
            formats.output_format,
        ), f"Section {section} differs from the golden"
