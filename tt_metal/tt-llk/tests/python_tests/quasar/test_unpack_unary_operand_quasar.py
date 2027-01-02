# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from typing import List, Optional

import pytest
from helpers.constraints import (
    is_valid_data_format_conversion,
    is_valid_quasar_dest_mode_conversion,
)
from helpers.data_format_inference import infer_data_formats, unpacks_to_dest
from helpers.format_config import DataFormat, FormatConfig, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    DataCopySpec,
    get_golden,
)
from helpers.llk_params import (
    BlocksCalculationAlgorithm,
    DataCopyType,
    DestAccumulation,
    PerfRunType,
    Transpose,
    UnpackerEngine,
)
from helpers.param_config import (
    flat_axes,
    generate_perf_input_dimensions,
    generate_reduced_input_dimensions,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
    quasar_dest_sync_modes,
    runtime,
    select_perf_tile_sizes,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (  # generate_stimuli_w_tile_dimensions
    generate_stimuli,
)
from helpers.test_config import (
    BootMode,
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    DATA_COPY_TYPE,
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    UNPACKER_ENGINE_SEL,
    generate_input_dim,
)
from helpers.tile_constants import (
    SUPPORTED_TILE_SIZES,
    is_mx_unsupported_tile_dims,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor


def generate_unpack_unary_operand_combinations(
    formats_list: List[FormatConfig],
    *,
    is_perf=False,
):
    """
    Generate unpack_unary_operand combinations.

    Rules:
    1. When unpacking to dest, transpose is not yet supported.

    Args: List of input-output format pairs

    Returns: List of (format, dest_acc, transpose_en, unpacker_sel, input_dimensions) tuples
    """
    combinations = []
    dest_sync_modes = quasar_dest_sync_modes(is_perf=is_perf)

    for fmt in formats_list:
        if not is_valid_data_format_conversion(fmt):
            continue
        in_fmt = fmt.input_format

        if in_fmt.is_32_bit():
            dest_acc_modes = (DestAccumulation.Yes,)
        elif in_fmt == DataFormat.Int16:
            # Int16 in the source registers cannot land in a 32-bit Dest.
            dest_acc_modes = (DestAccumulation.No,)
        else:
            dest_acc_modes = (DestAccumulation.No, DestAccumulation.Yes)
        transpose_modes = (
            (Transpose.No,) if in_fmt.is_32_bit() else (Transpose.No, Transpose.Yes)
        )
        unpacker_engines = (
            (UnpackerEngine.UnpDest,)
            if in_fmt.is_32_bit()
            else (UnpackerEngine.UnpA, UnpackerEngine.UnpB)
        )

        if is_perf:
            # Same packer constraint as the correctness path: a non-32-bit input cannot
            # pack to a 32-bit format when dest is in 16-bit mode.
            if not in_fmt.is_32_bit() and fmt.output_format.is_32_bit():
                continue
            dest_acc_modes = (
                dest_acc_modes if in_fmt.is_32_bit() else (DestAccumulation.No,)
            )

        for dest_acc in dest_acc_modes:
            if not is_valid_quasar_dest_mode_conversion(
                in_fmt, fmt.output_format, dest_acc
            ):
                continue
            for dest_sync in dest_sync_modes:
                for transpose_en in transpose_modes:
                    # transpose is not supported for tiny-tiles
                    functional_tile_sizes = (
                        ((32, 32),)
                        if transpose_en == Transpose.Yes
                        else SUPPORTED_TILE_SIZES
                    )
                    tile_sizes = (
                        select_perf_tile_sizes(functional_tile_sizes)
                        if is_perf
                        else functional_tile_sizes
                    )
                    for unpacker_sel in unpacker_engines:
                        for tile_dims in tile_sizes:
                            if is_mx_unsupported_tile_dims(
                                in_fmt, fmt.output_format, tile_dims
                            ):
                                continue
                            tile_shape = construct_tile_shape(tile_dims)
                            dimensions_list = (
                                generate_perf_input_dimensions(
                                    dest_acc, dest_sync, tile_shape
                                )
                                if is_perf
                                else generate_reduced_input_dimensions(
                                    dest_acc, dest_sync=dest_sync, tile_shape=tile_shape
                                )
                            )
                            for dimensions in dimensions_list:
                                combinations.append(
                                    (
                                        fmt,
                                        dest_acc,
                                        dest_sync,
                                        transpose_en,
                                        unpacker_sel,
                                        runtime(dimensions),
                                        runtime(tile_dims),
                                    )
                                )

    return combinations


UNPACK_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
        DataFormat.Int32,
        DataFormat.Int8,
        DataFormat.UInt8,
        DataFormat.Int4,
        DataFormat.UInt4,
        DataFormat.MxFp8R,
        DataFormat.MxFp8P,
        DataFormat.MxFp4,
        DataFormat.MxInt8,
        DataFormat.MxInt4,
        DataFormat.MxInt2,
    ]
) + [
    # Float16 pairs only with Float16_b, the other 16-bit float CB format,
    # so Float16 CBs are covered without a full cross product.
    InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
    InputOutputFormat(DataFormat.Float16, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16),
]
# Column names of the tuples ``generate_unpack_unary_operand_combinations`` returns.
UNPACK_UNARY_OPERAND_FLAT_NAMES = (
    "formats",
    "dest_acc",
    "dest_sync",
    "transpose_en",
    "unpacker_sel",
    "input_dimensions",
    "tile_dimensions",
)
# Int16 only pairs with itself; it is kept out of the perf sweep below.
ALL_UNPACK_UNARY_OPERAND_COMBINATIONS = generate_unpack_unary_operand_combinations(
    UNPACK_FORMATS + input_output_formats([DataFormat.Int16])
)
PERF_UNPACK_UNARY_OPERAND_COMBINATIONS = generate_unpack_unary_operand_combinations(
    UNPACK_FORMATS,
    is_perf=True,
)


def data_copy_type_for(unpacker_sel: UnpackerEngine) -> DataCopyType:
    """The src register the kernel copies through."""
    return DataCopyType.B2D if unpacker_sel == UnpackerEngine.UnpB else DataCopyType.A2D


def dest_format_for(
    formats: FormatConfig, dest_acc: DestAccumulation, unpack_to_dest: bool
) -> Optional[DataFormat]:
    """The 16-bit Dest format the harness configures, or None for a 32-bit Dest."""
    if dest_acc == DestAccumulation.Yes:
        return None
    return infer_data_formats(
        input_format=formats.input_format,
        output_format=formats.output_format,
        is_fp32_dest_acc_en=dest_acc,
        unpacking_to_dest=unpack_to_dest,
    ).unpack_A_dst


@pytest.mark.quasar
@parametrize(
    **flat_axes(UNPACK_UNARY_OPERAND_FLAT_NAMES, ALL_UNPACK_UNARY_OPERAND_COMBINATIONS),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_unpack_unary_operand_quasar(
    formats,
    dest_acc,
    dest_sync,
    transpose_en,
    unpacker_sel,
    input_dimensions,
    tile_dimensions,
    run_types,
    loop_factor,
    boot_mode=BootMode.DEFAULT,
    *,
    is_perf=False,
    perf_report=None,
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

    unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)

    # What the StimuliConfig below writes to L1: the tensors, unless the golden
    # has already packed them.
    stimuli_A, stimuli_B = src_A, src_B
    # Bound either way, so a run mode that reaches the comparison without a
    # golden fails on the assert instead of a NameError.
    golden_tensor = None
    if not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight datacopy golden")
    if not is_perf and should_compute_direct_golden():
        golden = get_golden(
            DataCopySpec(
                None if unpack_to_dest else data_copy_type_for(unpacker_sel),
                transpose=transpose_en,
            ),
            QUASAR,
        )
        stimuli_A, stimuli_B = golden.pack_stimuli(
            [src_A, src_B],
            formats.input_format,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
        )
        golden_tensor = golden.run(
            stimuli_B if unpacker_sel == UnpackerEngine.UnpB else stimuli_A,
            formats.input_format,
            formats.output_format,
            dest_acc=(dest_acc == DestAccumulation.Yes),
            dest_format=dest_format_for(formats, dest_acc, unpack_to_dest),
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
        )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/unpack_unary_operand_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            UNPACKER_ENGINE_SEL(unpacker_sel),
            DATA_COPY_TYPE(data_copy_type_for(unpacker_sel)),
            DEST_SYNC(dest_sync),
            UNPACK_TRANS_FACES(transpose_en),
            UNPACK_TRANS_WITHIN_FACE(transpose_en),
        ],
        "runtimes": [
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                tile_dimensions=tile_dimensions,
            ),
            TEST_FACE_DIMS(tile_shape.face_r_dim),
            NUM_FACES(num_faces),
            TILE_COUNT(tile_cnt_A),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(tiles_in_block),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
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
        "unpack_to_dest": unpack_to_dest,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
        boot_mode=boot_mode,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format, tile_shape=tile_shape
    ), "Assert against golden failed"
