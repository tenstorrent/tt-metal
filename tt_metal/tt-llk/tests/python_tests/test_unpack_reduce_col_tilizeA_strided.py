# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fused tilize plus column reduce on Wormhole and Blackhole."""

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import ReduceGolden, TilizeGolden, get_golden_generator
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    MathOperation,
    PerfRunType,
    ReduceDimension,
    ReducePool,
)
from helpers.param_config import parametrize
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_variant_parameters import (
    DEST_SYNC,
    IN_FACE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    TILE_COUNT,
)
from helpers.tile_constants import DEFAULT_TILE_C_DIM, get_tile_params
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor

# Tight enough that Average and Sum at LoFi instead of HiFi4 fail (the default rtol of
# 0.05 passes both); HiFi4 passes it on Wormhole.
SUM_AVG_RTOL = 0.005
# A Float16_b input is exact in SrcA and the 32-bit Dest result matches the float32 golden
# bit for bit on Blackhole. A result rounded to bf16 is off by up to 3.9e-3 relative and
# 0.0625 absolute, so this tolerance (and not the default atol of 0.05) catches a 16-bit Dest.
BF16_TO_FP32_SUM_AVG_RTOL = 1e-4
BF16_TO_FP32_SUM_AVG_ATOL = 1e-5
UNPACK_REDUCE_COL_TILIZEA_STRIDED_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
]
UNPACK_REDUCE_COL_TILIZEA_STRIDED_POOL_TYPES = [
    ReducePool.Max,
    ReducePool.Average,
    ReducePool.Sum,
]
UNPACK_REDUCE_COL_TILIZEA_STRIDED_DEST_SYNC = [DestSync.Half, DestSync.Full]
# 32x32 is a full four-face tile. 16x32 is one face-row (two faces), and the shorter 8x32 and 4x32
# tiles are two faces with a partial face height.
UNPACK_REDUCE_COL_TILIZEA_STRIDED_TILE_DIMENSIONS = [
    [32, 32],
    [16, 32],
    [8, 32],
    [4, 32],
    [1, 32],
]


def unpack_reduce_col_tilizeA_strided_dest_acc(formats):
    """Sweep Float32 input or output only with a 32-bit dest, a coverage choice (a Float32 output
    keeps its precision only in a 32-bit dest). bf16 to bf16 runs both modes."""
    if DataFormat.Float32 in (formats.input_format, formats.output_format):
        return [DestAccumulation.Yes]
    return [DestAccumulation.No, DestAccumulation.Yes]


def unpack_reduce_col_tilizeA_strided_tile_cnt(dest_acc):
    """pool_2d reduces 8 tiles per iteration, or 4 when the block must fit a 32-bit half dest."""
    if dest_acc == DestAccumulation.Yes:
        return [4]
    return [4, 8]


def unpack_reduce_col_tilizeA_strided_math_fidelity(pool_type):
    """Max ignores fidelity, so LoFi. Average and Sum need HiFi4 to meet SUM_AVG_RTOL."""
    if pool_type == ReducePool.Max:
        return [MathFidelity.LoFi]
    return [MathFidelity.HiFi4]


def unpack_reduce_col_tilizeA_strided_scaler_face_r_dim(tile_dimensions):
    """Production pool ops store the scaler as 1-row faces. Also keep the scaler at operand A's face height."""
    face_r_dim = get_tile_params(tile_dimensions)[0]
    return sorted({face_r_dim, 1}, reverse=True)


@parametrize(
    formats=UNPACK_REDUCE_COL_TILIZEA_STRIDED_FORMATS,
    dest_acc=unpack_reduce_col_tilizeA_strided_dest_acc,
    tile_cnt=unpack_reduce_col_tilizeA_strided_tile_cnt,
    tile_dimensions=UNPACK_REDUCE_COL_TILIZEA_STRIDED_TILE_DIMENSIONS,
    scaler_face_r_dim=unpack_reduce_col_tilizeA_strided_scaler_face_r_dim,
    pool_type=UNPACK_REDUCE_COL_TILIZEA_STRIDED_POOL_TYPES,
    math_fidelity=unpack_reduce_col_tilizeA_strided_math_fidelity,
    dest_sync=UNPACK_REDUCE_COL_TILIZEA_STRIDED_DEST_SYNC,
)
def test_unpack_reduce_col_tilizeA_strided(
    formats,
    dest_acc,
    tile_cnt,
    tile_dimensions,
    scaler_face_r_dim,
    pool_type,
    math_fidelity,
    dest_sync,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    tile_dimensions = list(tile_dimensions)
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)
    num_faces = num_faces_r_dim * num_faces_c_dim
    tile_shape = construct_tile_shape(tile_dimensions)
    input_dimensions = [tile_dimensions[0], tile_cnt * DEFAULT_TILE_C_DIM]

    # Negative Max values lose to a zeroed unwritten row, so a skipped -inf clear fails.
    spec_A = (
        StimuliSpec.uniform(low=-1.1, high=-0.1)
        if pool_type == ReducePool.Max
        else None
    )
    src_A, tile_cnt_A, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=tile_dimensions,
        spec_A=spec_A,
        tile_dimensions=tile_dimensions,
    )
    # Only face 0 holds the scaler. Average uses SrcB, so a missed reload scales later faces by 0.
    scaler = 1 / tile_dimensions[0] if pool_type == ReducePool.Average else 1
    src_B = torch.zeros(tile_shape.total_tile_size())
    src_B[: scaler_face_r_dim * tile_shape.face_c_dim] = scaler

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    templates = [
        LOOP_FACTOR(loop_factor),
        MATH_OP(mathop=MathOperation.ReduceColumn, pool_type=pool_type),
        MATH_FIDELITY(math_fidelity),
        DEST_SYNC(dest_sync),
    ]
    runtimes = [
        TILE_COUNT(tile_cnt_A),
        NUM_FACES_R_DIM(num_faces_r_dim, num_faces_r_dim),
        NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
        IN_FACE_DIMS(
            face_r_dim, tile_shape.face_c_dim, scaler_face_r_dim, tile_shape.face_c_dim
        ),
    ]
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types or [PerfRunType.L1_TO_L1],
        test_config_kwargs={
            "test_name": "sources/unpack_reduce_col_tilizeA_strided_test.cpp",
            "formats": formats,
            "templates": templates,
            "runtimes": runtimes,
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
                face_r_dim=face_r_dim,
                tile_dimensions=tile_dimensions,
                use_dense_tile_dimensions=True,
            ),
            "unpack_to_dest": False,
            "dest_acc": dest_acc,
        },
    )
    if is_perf:
        configuration.run(perf_report)
        return

    # The device reads operand A row-major, so the golden reduces the tilized block.
    golden_A = get_golden_generator(TilizeGolden)(
        src_A,
        input_dimensions,
        formats.input_format,
        num_faces=num_faces,
        tile_dimensions=tile_dimensions,
    )
    golden_tensor = get_golden_generator(ReduceGolden)(
        golden_A,
        ReduceDimension.Column,
        pool_type,
        formats.output_format,
        tile_cnt_A,
        tile_shape=tile_shape,
        input_format=formats.input_format,
        accumulate_fp32=formats.output_format == DataFormat.Float32,
    )

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    custom_atol, custom_rtol = None, None
    if pool_type != ReducePool.Max:
        custom_rtol = SUM_AVG_RTOL
        if (formats.input_format, formats.output_format) == (
            DataFormat.Float16_b,
            DataFormat.Float32,
        ):
            custom_atol = BF16_TO_FP32_SUM_AVG_ATOL
            custom_rtol = BF16_TO_FP32_SUM_AVG_RTOL
    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        tile_shape=tile_shape,
        custom_atol=custom_atol,
        custom_rtol=custom_rtol,
    ), "Assert against golden failed"
