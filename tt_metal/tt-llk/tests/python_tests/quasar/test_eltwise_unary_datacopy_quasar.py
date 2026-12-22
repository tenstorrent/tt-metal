# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from typing import List

import pytest
from helpers.data_format_inference import data_formats
from helpers.format_config import DataFormat, FormatConfig, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    DataCopySpec,
    FoldLayout,
    get_golden,
)
from helpers.llk_params import (
    BlocksCalculationAlgorithm,
    DataCopyType,
    DestAccumulation,
    DestSync,
    PerfRunType,
    UnpackerEngine,
)
from helpers.param_config import (
    DATACOPY_SHARED_INPUT_DIMENSIONS,
    calculate_edgecase_dest_indices,
    flat_axes,
    generate_dest_depth_input_dimensions,
    generate_perf_input_dimensions,
    generate_reduced_input_dimensions,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
    quasar_dest_sync_modes,
    quasar_mx_smoke,
    runtime,
    select_perf_tile_sizes,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import (
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    COPY_BLOCK,
    DATA_COPY_TYPE,
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    generate_input_dim,
)
from helpers.tile_constants import (
    SUPPORTED_TILE_SIZES,
    TINY_NX16_TILE_SIZES,
    is_mx_unsupported_tile_dims,
)
from helpers.tile_shape import construct_tile_shape
from helpers.ulp import has_ulp_gate
from helpers.utils import passed_test, result_tensor

# The shared sizes run on the tiles the WH/BH sweep uses (the 1-row tiles would make them 1000+ tiles),
# once per format and Dest mode: srcA and Half sync are what that sweep exercises.
SHARED_DIMENSION_TILES = [(16, 16), (16, 32), (32, 32)]


def datacopy_dest_acc_modes(fmt: FormatConfig):
    """Dest widths a datacopy of *fmt* can run with."""
    # Int16 in the source registers cannot land in a 32-bit Dest.
    if fmt.input_format == DataFormat.Int16:
        return (DestAccumulation.No,)
    # The packer cannot upcast a 16-bit Dest to a 32-bit output.
    if fmt.output_format.is_32_bit():
        return (DestAccumulation.Yes,)
    return (DestAccumulation.No, DestAccumulation.Yes)


def generate_eltwise_unary_datacopy_combinations(
    formats_list: List[FormatConfig],
    *,
    is_perf=False,
    tile_sizes=SUPPORTED_TILE_SIZES,
    dimensions_fn=None,
    shared_dimensions=False,
):
    """
    Generate eltwise_unary_datacopy combinations.

    Args: List of input-output format pairs

    *dimensions_fn* (dest_acc, dest_sync, tile_shape) overrides the reduced dimension set.
    *shared_dimensions* adds the sizes the WH/BH sweep runs, for the tiles it runs them on.

    Returns: List of (format, dest_acc, data_copy_type, input_dimensions, dest_sync, edgecase_dest_index, tile_dimensions) tuples
    """
    combinations = []
    if is_perf:
        tile_sizes = select_perf_tile_sizes(tile_sizes)

    for fmt in formats_list:
        in_fmt = fmt.input_format

        dest_sync_modes = quasar_dest_sync_modes(is_perf=is_perf)
        data_copy_types = (DataCopyType.A2D, DataCopyType.B2D)

        for dest_acc in datacopy_dest_acc_modes(fmt):
            # Size as get_num_blocks_and_num_tiles_in_block does: a 32-bit input gets 32-bit section capacity.
            sizing_dest_acc = DestAccumulation.Yes if in_fmt.is_32_bit() else dest_acc
            for dest_sync in dest_sync_modes:
                for data_copy_type in data_copy_types:
                    for tile_dims in tile_sizes:
                        if is_mx_unsupported_tile_dims(
                            in_fmt, fmt.output_format, tile_dims
                        ):
                            continue
                        tile_shape = construct_tile_shape(tile_dims)
                        dimensions_list = (
                            generate_perf_input_dimensions(
                                sizing_dest_acc, dest_sync, tile_shape
                            )
                            if is_perf
                            else (dimensions_fn or generate_reduced_input_dimensions)(
                                sizing_dest_acc, dest_sync, tile_shape
                            )
                        )
                        if (
                            shared_dimensions
                            and tile_dims in SHARED_DIMENSION_TILES
                            and dest_sync == DestSync.Half
                            and data_copy_type == DataCopyType.A2D
                            and not in_fmt.is_mx_format()
                        ):
                            dimensions_list = dimensions_list + [
                                dims
                                for dims in DATACOPY_SHARED_INPUT_DIMENSIONS
                                if dims not in dimensions_list
                            ]
                        for dimensions in dimensions_list:
                            # calculate_edgecase_dest_indices returns dest_index = 0 when the
                            # matrix is larger than full dest
                            dest_indices = (
                                [0]
                                if is_perf
                                else [
                                    edgecase_dest_index
                                    for _, edgecase_dest_index in calculate_edgecase_dest_indices(
                                        sizing_dest_acc == DestAccumulation.Yes,
                                        dimensions[0]
                                        // tile_dims[0]
                                        * dimensions[1]
                                        // tile_dims[1],
                                        [dest_sync],
                                    )
                                ]
                            )
                            for dest_index in dest_indices:
                                combinations.append(
                                    (
                                        fmt,
                                        dest_acc,
                                        data_copy_type,
                                        runtime(dimensions),
                                        dest_sync,
                                        runtime(dest_index),
                                        runtime(tile_dims),
                                    )
                                )

    return combinations


# Float32 reaches the copied source register (SrcA for A2D, SrcB for B2D) as Tf32 (32-bit Dest)
# or Float16_b (16-bit Dest). Quasar has no Bfp8_b.
DATACOPY_FORMATS = (
    input_output_formats(
        [
            DataFormat.Float16_b,
        ]
    )
    + [
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    ]
    + quasar_mx_smoke(DataFormat.MxFp4, DataFormat.Float16_b)
)
# Column names of the tuples ``generate_eltwise_unary_datacopy_combinations`` returns.
DATACOPY_FLAT_NAMES = (
    "formats",
    "dest_acc",
    "data_copy_type",
    "input_dimensions",
    "dest_sync",
    "dest_index",
    "tile_dimensions",
)
ALL_DATACOPY_COMBINATIONS = generate_eltwise_unary_datacopy_combinations(
    DATACOPY_FORMATS, shared_dimensions=True
)
PERF_DATACOPY_COMBINATIONS = generate_eltwise_unary_datacopy_combinations(
    DATACOPY_FORMATS,
    is_perf=True,
    shared_dimensions=True,
)

# Identity integer datacopy through SrcA/SrcB. Int32 does not fit the 19-bit source registers, so
# it can only unpack straight to Dest; test_unpack_unary_operand_quasar covers it on UnpDest.
DATACOPY_INT_COMBINATIONS = generate_eltwise_unary_datacopy_combinations(
    input_output_formats(
        [DataFormat.Int8, DataFormat.UInt8, DataFormat.Int16], same=True
    ),
    tile_sizes=[(32, 32)],
)

# One-face Nx16 tiles take one 8-row Dest slot each; several tiles per run catch a wrong
# per-tile Dest stride from the second tile on.
DATACOPY_NX16_COMBINATIONS = generate_eltwise_unary_datacopy_combinations(
    input_output_formats([DataFormat.Float16_b]),
    tile_sizes=TINY_NX16_TILE_SIZES,
)

# 4 and 8 full Dest sections per run, so math/pack hand Dest over 3 and 7 times.
DATACOPY_DEST_DEPTH_COMBINATIONS = generate_eltwise_unary_datacopy_combinations(
    input_output_formats([DataFormat.Float16_b]),
    tile_sizes=[(32, 32)],
    dimensions_fn=generate_dest_depth_input_dimensions,
)


def generate_block_input_dimensions(dest_acc, dest_sync, tile_shape):
    """Reduced sizes plus the multi-section Dest-depth sizes, so one block and several blocks both run."""
    reduced = generate_reduced_input_dimensions(dest_acc, dest_sync, tile_shape)
    return reduced + [
        dims
        for dims in generate_dest_depth_input_dimensions(
            dest_acc, dest_sync, tile_shape
        )
        if dims not in reduced
    ]


# Production copy_block is A2D only, so the block node has no B2D ids.
DATACOPY_BLOCK_COMBINATIONS = [
    combination
    for combination in generate_eltwise_unary_datacopy_combinations(
        [
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
            InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
        ],
        tile_sizes=[(32, 32)],
        dimensions_fn=generate_block_input_dimensions,
    )
    if combination[DATACOPY_FLAT_NAMES.index("data_copy_type")] == DataCopyType.A2D
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(DATACOPY_FLAT_NAMES, ALL_DATACOPY_COMBINATIONS),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_eltwise_unary_datacopy_quasar(
    formats,
    dest_acc,
    data_copy_type,
    input_dimensions,
    dest_sync,
    dest_index,
    tile_dimensions,
    run_types,
    loop_factor,
    *,
    is_perf=False,
    perf_report=None,
    copy_block=False,
):
    tile_shape = construct_tile_shape(tile_dimensions)

    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
    )

    num_faces = tile_shape.total_num_faces()

    num_blocks, tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        input_dimensions,
        tile_dimensions,
        BlocksCalculationAlgorithm.Standard,
    )

    # What the StimuliConfig below writes to L1: the tensors, unless the golden
    # has already packed them.
    stimuli_A, stimuli_B = src_A, src_B
    # Bound either way, so a run mode that reaches the comparison without a
    # golden fails on the assert instead of a NameError.
    golden_tensor = None
    if not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight datacopy golden")
    if not is_perf and should_compute_direct_golden():
        unpack_dst = data_formats(
            input_format=formats.input_format,
            input_format_B=formats.input_format,
            output_format=formats.output_format,
            is_fp32_dest_acc_en=dest_acc,
            num_iterations=1,
            unpacking_to_dest=False,
        )[0].unpack_A_dst
        generate_golden = get_golden(DataCopySpec(data_copy_type), QUASAR)
        # Both packed, so the device reads the bytes the golden read whichever
        # operand it copies.
        stimuli_A, stimuli_B = generate_golden.pack_stimuli(
            [src_A, src_B],
            formats.input_format,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
        )
        golden_tensor = generate_golden.run(
            stimuli_B if data_copy_type == DataCopyType.B2D else stimuli_A,
            formats.input_format,
            formats.output_format,
            dest_acc=(dest_acc == DestAccumulation.Yes),
            # A Float32 input does not name its own register family, so a
            # 16-bit Dest needs the format the harness configured.
            dest_format=None if dest_acc == DestAccumulation.Yes else unpack_dst,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            layout=FoldLayout(),
        )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/eltwise_unary_datacopy_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            DATA_COPY_TYPE(data_copy_type),
            UNPACKER_ENGINE_SEL(
                UnpackerEngine.UnpB
                if data_copy_type == DataCopyType.B2D
                else UnpackerEngine.UnpA
            ),
            DEST_SYNC(dest_sync),
            COPY_BLOCK(copy_block),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(tile_shape.face_r_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            DEST_INDEX(dest_index),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(tiles_in_block),
            generate_input_dim(
                input_dimensions, input_dimensions, tile_dimensions=tile_dimensions
            ),
        ],
        "variant_stimuli": StimuliConfig(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_A,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        # The kernel always unpacks into SrcA (A2D) or SrcB (B2D) and copies with the FPU, so even
        # a 32-bit input at dest_acc=Yes (where unpacks_to_dest() says Dest) goes through SrcA/SrcB.
        "unpack_to_dest": False,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        # The golden matches the device bit for bit. Integers have no ULP gate.
        max_ulp=0 if has_ulp_gate(formats.output_format) else None,
    ), "Assert against golden failed"


@pytest.mark.quasar
@parametrize(
    **flat_axes(DATACOPY_FLAT_NAMES, DATACOPY_INT_COMBINATIONS),
)
def test_eltwise_unary_datacopy_int_quasar(
    formats,
    dest_acc,
    data_copy_type,
    input_dimensions,
    dest_sync,
    dest_index,
    tile_dimensions,
):
    test_eltwise_unary_datacopy_quasar(
        formats,
        dest_acc,
        data_copy_type,
        input_dimensions,
        dest_sync,
        dest_index,
        tile_dimensions,
        [PerfRunType.L1_TO_L1],
        1,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(DATACOPY_FLAT_NAMES, DATACOPY_DEST_DEPTH_COMBINATIONS),
)
def test_eltwise_unary_datacopy_dest_depth_quasar(
    formats,
    dest_acc,
    data_copy_type,
    input_dimensions,
    dest_sync,
    dest_index,
    tile_dimensions,
):
    test_eltwise_unary_datacopy_quasar(
        formats,
        dest_acc,
        data_copy_type,
        input_dimensions,
        dest_sync,
        dest_index,
        tile_dimensions,
        [PerfRunType.L1_TO_L1],
        1,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(DATACOPY_FLAT_NAMES, DATACOPY_NX16_COMBINATIONS),
)
def test_eltwise_unary_datacopy_nx16_quasar(
    formats,
    dest_acc,
    data_copy_type,
    input_dimensions,
    dest_sync,
    dest_index,
    tile_dimensions,
):
    """Functional-only regression for the Nx16 Dest tile stride."""
    test_eltwise_unary_datacopy_quasar(
        formats,
        dest_acc,
        data_copy_type,
        input_dimensions,
        dest_sync,
        dest_index,
        tile_dimensions,
        [PerfRunType.L1_TO_L1],
        1,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(DATACOPY_FLAT_NAMES, DATACOPY_BLOCK_COMBINATIONS),
)
def test_eltwise_unary_datacopy_block_quasar(
    formats,
    dest_acc,
    data_copy_type,
    input_dimensions,
    dest_sync,
    dest_index,
    tile_dimensions,
):
    test_eltwise_unary_datacopy_quasar(
        formats,
        dest_acc,
        data_copy_type,
        input_dimensions,
        dest_sync,
        dest_index,
        tile_dimensions,
        [PerfRunType.L1_TO_L1],
        1,
        copy_block=True,
    )
