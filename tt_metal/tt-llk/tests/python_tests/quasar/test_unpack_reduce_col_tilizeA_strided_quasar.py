# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import math
from typing import List, Tuple

import pytest
import torch
from helpers.constraints import (
    get_valid_data_format_conversions,
    get_valid_dest_accumulation_modes,
)
from helpers.format_config import DataFormat, FormatConfig
from helpers.golden_generators import (
    ReduceGapoolGolden,
    ReduceGolden,
    TilizeGolden,
    TransposeGolden,
    get_golden_generator,
    quantize_mx_tensor_chunked,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    MathOperation,
    PerfRunType,
    ReduceDimension,
    ReducePool,
)
from helpers.param_config import (
    flat_axes,
    generate_perf_input_dimensions,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    quasar_dest_sync_modes,
    runtime,
    select_perf_tile_sizes,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import BootMode, StimuliMode, TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    TEST_FACE_DIMS,
    TILE_COUNT,
    TILIZEA_REDUCE_REINIT_PER_BLOCK,
    generate_input_dim,
)
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    SUPPORTED_TILE_SIZES,
    is_mx_unsupported_tile_dims,
)
from helpers.tile_shape import TileShape, construct_tile_shape
from helpers.utils import passed_test, result_tensor

UNPACK_REDUCE_COL_TILIZEA_STRIDED_TILE_SIZES = SUPPORTED_TILE_SIZES
# Tolerance against the Tf32 fidelity-phase model. tt-perfsim matches the model bit for bit, and a
# kernel left at LoFi fails it on every Float32 Sum/Average row with a 32-bit dest.
FIDELITY_PHASE_ATOL = 1e-3
FIDELITY_PHASE_RTOL = 1e-3


def generate_corner_case_input_dimensions(
    dest_sync: DestSync, dest_acc: DestAccumulation, tile_shape: TileShape
) -> List[List[int]]:
    """
    Generate input dimensions covering the corner cases of the unpack loop nest.

    The tile counts are 1 tile (minimum), max-wide (stresses block_ct), max-tall (stresses
    block_rt) and max-square (both loops at capacity), where max is the number of tiles that
    fit into dest for the given dest_sync / dest_acc pair.
    """
    max_tiles_in_dest = max_dest_tiles(dest_acc, dest_sync)
    square_side = math.isqrt(max_tiles_in_dest)

    tile_counts = [
        (1, 1),
        (1, max_tiles_in_dest),
        (max_tiles_in_dest, 1),
        (square_side, max_tiles_in_dest // square_side),
    ]

    return [
        [rt_dim * tile_shape.total_row_dim(), ct_dim * tile_shape.total_col_dim()]
        for rt_dim, ct_dim in tile_counts
    ]


def wide_perf_input_dimensions(dimensions_list: List[List[int]]) -> List[int]:
    """The widest (1 x max_tiles) of the dest-fill perf matrices."""
    return max(dimensions_list, key=lambda dims: dims[1])


def unpack_reduce_col_tilizeA_strided_math_fidelity(
    pool_type: ReducePool, formats: FormatConfig
) -> MathFidelity:
    """GMPOOL (Max) ignores fidelity. Float Sum/Average use HiFi4, as on WH/BH; integer
    inputs have no mantissa phases."""
    if pool_type == ReducePool.Max or formats.input_format.is_integer():
        return MathFidelity.LoFi
    return MathFidelity.HiFi4


def runs_fidelity_phases(
    math_fidelity: MathFidelity, formats: FormatConfig, dest_acc: DestAccumulation
) -> bool:
    """Only Float32 unpacked to Tf32 (32-bit dest) gives SrcA/SrcB low mantissa bits, so only then
    does math_fidelity_schedule issue more than the LoFi phase; Float16_b sources run one phase.
    """
    return (
        math_fidelity != MathFidelity.LoFi
        and formats.input_format == DataFormat.Float32
        and dest_acc == DestAccumulation.Yes
    )


def generate_unpack_reduce_col_tilizeA_strided_combinations(
    formats_list: List[FormatConfig],
    *,
    is_perf=False,
):
    """
    Generate unpack_reduce_col_tilizeA_strided test combinations for Quasar.

    Args:
        formats_list: List of input/output format pairs

    Returns:
        List of (format, dest_acc, dest_sync, input_dimensions, pool_type, tile_dimensions) tuples
    """

    def _requires_dest_acc_for_reduce(in_fmt, out_fmt):
        """Int8->Int8 and UInt8->UInt8 reduce ops need 32-bit dest.
        This is in addition to the base constraints which are true for every operation.
        """
        return in_fmt in (DataFormat.Int8, DataFormat.UInt8) and in_fmt == out_fmt

    tile_sizes = (
        select_perf_tile_sizes(UNPACK_REDUCE_COL_TILIZEA_STRIDED_TILE_SIZES)
        if is_perf
        else UNPACK_REDUCE_COL_TILIZEA_STRIDED_TILE_SIZES
    )

    combinations = []

    for fmt in get_valid_data_format_conversions(formats_list):
        in_fmt, out_fmt = fmt.input_format, fmt.output_format

        # Unpack to dest is not supported for unpack tilize operands, so the input cannot be Int32
        if in_fmt == DataFormat.Int32:
            continue
        for acc in get_valid_dest_accumulation_modes(fmt):
            if (
                _requires_dest_acc_for_reduce(in_fmt, out_fmt)
                and acc == DestAccumulation.No
            ):
                continue
            for dest_sync in quasar_dest_sync_modes(is_perf=is_perf):
                for tile_dimensions in tile_sizes:
                    if is_mx_unsupported_tile_dims(in_fmt, out_fmt, tile_dimensions):
                        continue
                    tile_shape = construct_tile_shape(tile_dimensions)
                    # Perf keeps only the wide matrix: WH/BH perf can only run one row of
                    # tiles, so a tall matrix has nothing to compare against there.
                    dimensions_list = (
                        [
                            wide_perf_input_dimensions(
                                generate_perf_input_dimensions(
                                    acc, dest_sync, tile_shape
                                )
                            )
                        ]
                        if is_perf
                        else generate_corner_case_input_dimensions(
                            dest_sync, acc, tile_shape
                        )
                    )
                    for dimensions in dimensions_list:
                        for pool_type in (
                            ReducePool.Max,
                            ReducePool.Sum,
                            ReducePool.Average,
                        ):
                            if pool_type == ReducePool.Average and in_fmt.is_integer():
                                continue
                            combinations.append(
                                (
                                    fmt,
                                    acc,
                                    dest_sync,
                                    runtime(dimensions),
                                    pool_type,
                                    runtime(tile_dimensions),
                                )
                            )

    return combinations


UNPACK_REDUCE_COL_TILIZEA_STRIDED_FORMATS = input_output_formats(
    [
        DataFormat.Float32,
        DataFormat.Float16_b,
        DataFormat.Int8,
        DataFormat.UInt8,
        DataFormat.Int32,
    ],
)
UNPACK_REDUCE_COL_TILIZEA_STRIDED_REINIT_PER_BLOCK = [False, True]


def unpack_reduce_col_tilizeA_strided_reinit_per_block(
    input_dimensions: List[int], tile_dimensions: List[int]
) -> List[bool]:
    """Re-init per block row only when there is more than one block row. With one, True just
    repeats the INIT-zone init with no work in between. The perf twin keeps both values,
    because every loop after the first re-inits after real work."""
    if input_dimensions[0] // tile_dimensions[0] > 1:
        return [False, True]
    return [False]


# Column names of the tuples ``generate_unpack_reduce_col_tilizeA_strided_combinations`` returns.
UNPACK_REDUCE_COL_TILIZEA_STRIDED_FLAT_NAMES = (
    "formats",
    "dest_acc",
    "dest_sync",
    "input_dimensions",
    "pool_type",
    "tile_dimensions",
)
ALL_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS = (
    generate_unpack_reduce_col_tilizeA_strided_combinations(
        UNPACK_REDUCE_COL_TILIZEA_STRIDED_FORMATS
    )
)
PERF_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS = (
    generate_unpack_reduce_col_tilizeA_strided_combinations(
        UNPACK_REDUCE_COL_TILIZEA_STRIDED_FORMATS,
        is_perf=True,
    )
)


def generate_reduce_scaler(
    pool_type: ReducePool, tile_shape: TileShape, tile_dimensions: Tuple[int, int]
) -> torch.Tensor:
    """SrcB scaler tile: 1.0 per element, or 1/rows for Average so the column reduce gives the mean."""
    scaler = 1 / tile_dimensions[0] if pool_type == ReducePool.Average else 1
    return torch.full((tile_shape.total_tile_size(),), scaler)


def reduced_lanes_mask(
    tile_cnt: int, tile_shape: TileShape, reduce_dim: ReduceDimension
) -> torch.Tensor:
    """Lanes the reduce lands on: row 0 of each top face for Column, column 0 of each left face for Row."""
    face_size = tile_shape.face_r_dim * tile_shape.face_c_dim
    tile_mask = torch.zeros(tile_shape.total_tile_size(), dtype=torch.bool)
    if reduce_dim == ReduceDimension.Row:
        for face_row in range(tile_shape.num_faces_r_dim):
            start = face_row * tile_shape.num_faces_c_dim * face_size
            tile_mask[start : start + face_size : tile_shape.face_c_dim] = True
    else:
        for face_col in range(tile_shape.num_faces_c_dim):
            start = face_col * face_size
            tile_mask[start : start + tile_shape.face_c_dim] = True
    return tile_mask.repeat(tile_cnt)


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        UNPACK_REDUCE_COL_TILIZEA_STRIDED_FLAT_NAMES,
        ALL_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS,
    ),
    math_fidelity=unpack_reduce_col_tilizeA_strided_math_fidelity,
    # True re-runs the unpack and math reduce inits before every block row, the
    # tilizeA_B_reduce_init cadence of the Quasar pool kernels.
    reinit_per_block=unpack_reduce_col_tilizeA_strided_reinit_per_block,
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_unpack_reduce_col_tilizeA_strided_quasar(
    formats,
    dest_acc,
    dest_sync,
    input_dimensions,
    pool_type,
    tile_dimensions,
    math_fidelity,
    reinit_per_block,
    run_types,
    loop_factor,
    boot_mode=BootMode.DEFAULT,
    *,
    is_perf=False,
    perf_report=None,
    reduce_dim=ReduceDimension.Column,
):
    tile_shape = construct_tile_shape(tile_dimensions)
    num_faces = tile_shape.total_num_faces()

    src_A, tile_cnt_A, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
    )

    src_B = generate_reduce_scaler(pool_type, tile_shape, tile_dimensions)

    tilize_gen = get_golden_generator(TilizeGolden)

    golden_src_A = src_A
    input_fmt = formats.input_format

    if formats.input_format.is_mx_format():
        golden_src_A = quantize_mx_tensor_chunked(src_A, formats.input_format)
        input_fmt = DataFormat.Float16_b

    golden_A = tilize_gen(
        golden_src_A,
        input_dimensions,
        formats.input_format,
        num_faces=num_faces,
        tile_dimensions=tile_dimensions,
    )

    if not is_perf:
        # The tilize unpack does not transpose SrcA, so a Row pool reads every face transposed.
        reduce_input = (
            get_golden_generator(TransposeGolden).transpose_within_faces_multi_tile(
                golden_A, input_fmt, tile_cnt_A
            )
            if reduce_dim == ReduceDimension.Row
            else golden_A
        )
        reduce_gen = get_golden_generator(ReduceGolden)
        golden_tensor = reduce_gen(
            reduce_input,
            reduce_dim,
            pool_type,
            formats.output_format,
            tile_cnt_A,
            tile_shape=tile_shape,
            input_format=input_fmt,
        )

    mathop = {
        ReduceDimension.Row: MathOperation.ReduceRow,
        ReduceDimension.Column: MathOperation.ReduceColumn,
        ReduceDimension.Scalar: MathOperation.ReduceScalar,
    }[reduce_dim]

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/unpack_reduce_col_tilizeA_strided_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_OP(mathop=mathop, pool_type=pool_type),
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(dest_sync),
            TILIZEA_REDUCE_REINIT_PER_BLOCK(reinit_per_block),
        ],
        "runtimes": [
            generate_input_dim(
                input_dimensions, input_dimensions, tile_dimensions=tile_dimensions
            ),
            TILE_COUNT(tile_cnt_A),
            TEST_FACE_DIMS(tile_shape.face_r_dim, tile_shape.face_c_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            NUM_FACES(num_faces),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=1,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        "unpack_to_dest": False,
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
    # tilizeA_B_reduce_init sets no pack reduce mask, so only the reduced lanes are defined.
    res_tensor = torch.where(
        reduced_lanes_mask(tile_cnt_A, tile_shape, reduce_dim),
        res_tensor,
        torch.zeros_like(res_tensor),
    )

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format, tile_shape=tile_shape
    ), "Assert against golden failed"

    # The exact golden cannot tell the fidelity phases ran; the Tf32 phase model can.
    # Cached-stimuli runs replay only the exact golden, so they skip this check.
    if TestConfig.STIMULI_MODE == StimuliMode.INLINE and runs_fidelity_phases(
        math_fidelity, formats, dest_acc
    ):
        fidelity_golden = get_golden_generator(ReduceGapoolGolden)(
            golden_A,
            src_B,
            DataFormat.Float32,
            reduce_dim,
            math_fidelity,
            tile_cnt_A,
            tile_shape=tile_shape,
            input_format=formats.input_format,
            dest_acc=dest_acc,
        )
        fidelity_golden = torch.where(
            reduced_lanes_mask(tile_cnt_A, tile_shape, reduce_dim),
            fidelity_golden,
            torch.zeros_like(fidelity_golden),
        )
        assert passed_test(
            fidelity_golden,
            res_tensor,
            formats.output_format,
            tile_shape=tile_shape,
            custom_atol=FIDELITY_PHASE_ATOL,
            custom_rtol=FIDELITY_PHASE_RTOL,
        ), f"{math_fidelity.name} phases did not run: result is off the phase model"


# Row Max on a full tile through tilizeA_B_reduce_init, as the Quasar conv2d unpack-tilize probe runs it.
UNPACK_REDUCE_COL_TILIZEA_STRIDED_ROW_MAX_COMBINATIONS = [
    (formats, dest_acc, dest_sync, input_dimensions, pool_type, tile_dimensions)
    for formats, dest_acc, dest_sync, input_dimensions, pool_type, tile_dimensions in ALL_UNPACK_REDUCE_COL_TILIZEA_STRIDED_COMBINATIONS
    if pool_type == ReducePool.Max
    and tile_dimensions.value == (DEFAULT_TILE_R_DIM, DEFAULT_TILE_C_DIM)
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        UNPACK_REDUCE_COL_TILIZEA_STRIDED_FLAT_NAMES,
        UNPACK_REDUCE_COL_TILIZEA_STRIDED_ROW_MAX_COMBINATIONS,
    ),
    math_fidelity=unpack_reduce_col_tilizeA_strided_math_fidelity,
    reinit_per_block=unpack_reduce_col_tilizeA_strided_reinit_per_block,
)
def test_unpack_reduce_col_tilizeA_strided_row_max_quasar(
    formats,
    dest_acc,
    dest_sync,
    input_dimensions,
    pool_type,
    tile_dimensions,
    math_fidelity,
    reinit_per_block,
):
    """The tilize unpack sets one SrcA data valid per face, so the math init must keep the per-face Row Max window."""
    test_unpack_reduce_col_tilizeA_strided_quasar(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        pool_type,
        tile_dimensions,
        math_fidelity,
        reinit_per_block,
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=1,
        reduce_dim=ReduceDimension.Row,
    )
