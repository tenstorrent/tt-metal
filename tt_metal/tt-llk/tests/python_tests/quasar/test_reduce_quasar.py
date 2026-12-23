# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import copy
import math

import pytest
import torch
from helpers.chip_architecture import (
    ChipArchitecture,
    get_chip_architecture,
    is_4row_arch,
)
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
    get_valid_math_fidelities,
)
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    DataCopyGolden,
    ReduceGapoolGolden,
    ReduceGolden,
    get_golden_generator,
    truncate_to_bfloat16,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    MathOperation,
    PerfRunType,
    ReduceDimension,
    ReducePool,
    format_dict,
)
from helpers.param_config import (
    DEST_DEPTH_BLOCK_COUNTS,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    quasar_dest_sync_modes,
    quasar_mx_smoke,
    runtime,
    select_perf_tile_sizes,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.reduce_perf_matrix import reduce_to_one_modes
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    DENSE_TILES,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    REDUCE_MXFP4_2X_AFTER_WHOLE,
    REDUCE_THEN_DATACOPY,
    REDUCE_TO_ONE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    generate_input_dim,
)
from helpers.tile_constants import (
    MX_SUPPORTED_TILE_SIZES,
    SUPPORTED_TILE_SIZES,
    is_mx_unsupported_tile_dims,
)
from helpers.tile_shape import construct_tile_shape, reduce_dense_output_tile_dims
from helpers.utils import passed_test, result_tensor

# Helper dictionary to map reduce dimensions to math operations
mathop_mapping = {
    ReduceDimension.Row: MathOperation.ReduceRow,
    ReduceDimension.Column: MathOperation.ReduceColumn,
    ReduceDimension.Scalar: MathOperation.ReduceScalar,
}

POOL_TYPES = [ReducePool.Max, ReducePool.Sum, ReducePool.Average]

# Per-tile SrcA scales: distinct magnitudes make a re-read SrcA tile miss the golden
DISTINCT_TILE_SCALES = torch.tensor([1.0, 1.25, 1.5, 1.75])

# Int8 data accumulates in an Int32 Dest. An Int8 output only holds a max without overflow.
INT_REDUCE_FORMATS = [
    InputOutputFormat(DataFormat.Int8, DataFormat.Int32),
    InputOutputFormat(DataFormat.Int8, DataFormat.Int8),
]

# Float32 joins only through the two pairs the shared perf matrix uses.
REDUCE_FORMATS = (
    input_output_formats([DataFormat.Float16_b])
    + [
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    ]
    + quasar_mx_smoke(DataFormat.MxFp4, DataFormat.Float16_b)
    + INT_REDUCE_FORMATS
)


def reduce_dest_acc_modes(formats):
    if formats.input_format.is_integer():
        return [DestAccumulation.Yes]
    return get_valid_dest_accumulation_modes(formats)


def reduce_pool_types(formats, reduce_dim):
    if not formats.input_format.is_integer():
        return POOL_TYPES
    # The integer scaler is 1, so there is no AVG. The scalar SUM partials do not fit back into SrcA.
    if (
        formats.output_format != DataFormat.Int32
        or reduce_dim == ReduceDimension.Scalar
    ):
        return [ReducePool.Max]
    return [ReducePool.Max, ReducePool.Sum]


def reduce_tile_dimensions(formats, *, is_perf=False):
    functional_tile_sizes = [
        td
        for td in SUPPORTED_TILE_SIZES
        if not is_mx_unsupported_tile_dims(
            formats.input_format, formats.output_format, td
        )
    ]
    return (
        select_perf_tile_sizes(functional_tile_sizes)
        if is_perf
        else functional_tile_sizes
    )


def reduce_is_reduce_to_one_modes(formats, reduce_dim, pool_type):
    if formats.input_format.is_mx_format():
        return [False]
    return reduce_to_one_modes(reduce_dim, pool_type)


class DenseReduceStimuliConfig(StimuliConfig):
    def __init__(self, *args, res_tile_dimensions, **kwargs):
        super().__init__(*args, **kwargs)
        self.res_tile_dimensions = res_tile_dimensions

    def _res_config(self):
        res_shape = construct_tile_shape(self.res_tile_dimensions)
        res_config = copy.copy(self)
        res_config.tile_dimensions = self.res_tile_dimensions
        res_config.num_faces = res_shape.total_num_faces()
        res_config.face_r_dim = res_shape.face_r_dim
        return res_config

    def collect_results(self, location="0,0"):
        return StimuliConfig.collect_results(self._res_config(), location)

    @property
    def result_buffer_num_bytes(self):
        return StimuliConfig.result_buffer_num_bytes.fget(self._res_config())

    def collect_raw_result_bytes(self, location="0,0"):
        return StimuliConfig.collect_raw_result_bytes(self._res_config(), location)

    def clear_result_buffer(self, location="0,0", fill_byte=0xA5):
        StimuliConfig.clear_result_buffer(self._res_config(), location, fill_byte)


def reduce_input_dimensions():
    return [64, 64]


def reduce_math_fidelities(formats, pool_type):
    # GMPOOL (Max) ignores fidelity, so only LoFi is meaningful.
    if pool_type == ReducePool.Max:
        return [MathFidelity.LoFi]
    # MX inputs decode to Float16_b in the src registers, so LoFi is already full
    # precision for them; get_valid_math_fidelities applies that cap.
    return get_valid_math_fidelities(formats)


@pytest.mark.quasar
@parametrize(
    formats=REDUCE_FORMATS,
    tile_dimensions=runtime(
        lambda formats: reduce_tile_dimensions(formats, is_perf=False)
    ),
    dest_acc=reduce_dest_acc_modes,
    reduce_dim=[ReduceDimension.Row, ReduceDimension.Column, ReduceDimension.Scalar],
    pool_type=reduce_pool_types,
    math_fidelity=reduce_math_fidelities,
    is_reduce_to_one=reduce_is_reduce_to_one_modes,
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
    dense_tiles=[False, True],
)
def test_reduce_quasar(
    formats,
    tile_dimensions,
    dest_acc,
    reduce_dim,
    pool_type,
    math_fidelity,
    is_reduce_to_one,
    dest_sync,
    run_types,
    loop_factor,
    *,
    dense_tiles,
    is_perf=False,
    perf_report=None,
    unpack_num_tiles=1,
    distinct_tile_magnitudes=False,
    input_dimensions=None,
):
    tile_shape = construct_tile_shape(tile_dimensions)
    out_tile_dimensions = (
        reduce_dense_output_tile_dims(tile_dimensions, reduce_dim)
        if dense_tiles
        else tile_dimensions
    )
    out_tile_shape = construct_tile_shape(out_tile_dimensions)

    if input_dimensions is None:
        input_dimensions = [tile_dimensions[0] * 2, tile_dimensions[1] * 2]

    src_A, tile_cnt, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=tile_dimensions,
        tile_dimensions=tile_dimensions,
    )
    assert (
        tile_cnt % unpack_num_tiles == 0
    ), f"tile_cnt {tile_cnt} must be a multiple of unpack_num_tiles {unpack_num_tiles}"

    if distinct_tile_magnitudes:
        tile_scales = DISTINCT_TILE_SCALES[
            torch.arange(tile_cnt) % len(DISTINCT_TILE_SCALES)
        ]
        src_A = (
            src_A * tile_scales.repeat_interleave(tile_shape.total_tile_size())
        ).to(src_A.dtype)

    if pool_type in [
        ReducePool.Max,
        ReducePool.Sum,
    ]:
        src_B = torch.full((tile_shape.total_tile_size(),), 1)
    else:
        # reduce average divides by length of elements in array we reduce
        if reduce_dim == ReduceDimension.Row:
            src_B = torch.full((tile_shape.total_tile_size(),), 1 / tile_dimensions[1])
        elif reduce_dim == ReduceDimension.Column:
            src_B = torch.full((tile_shape.total_tile_size(),), 1 / tile_dimensions[0])
        else:  # Scalar
            src_B = torch.full(
                (tile_shape.total_tile_size(),),
                1 / math.sqrt(tile_dimensions[0] * tile_dimensions[1]),
            )

    output_tile_cnt = 1 if is_reduce_to_one else tile_cnt

    if not is_perf:
        if pool_type == ReducePool.Max:
            generate_golden = get_golden_generator(ReduceGolden)
            golden_src_A = src_A
            if (
                formats.input_format == DataFormat.Float32
                and dest_acc == DestAccumulation.No
            ):
                # A 16-bit Dest truncates the Float32 datum; the golden would round it.
                golden_src_A = truncate_to_bfloat16(src_A)
            golden_tensor = generate_golden(
                golden_src_A,
                reduce_dim,
                pool_type,
                formats.output_format,
                tile_cnt,
                reduce_to_one=is_reduce_to_one,
                tile_shape=tile_shape,
                input_format=formats.input_format,
            )
        else:
            generate_golden = get_golden_generator(ReduceGapoolGolden)
            golden_tensor = generate_golden(
                src_A,
                src_B,
                formats.output_format,
                reduce_dim,
                math_fidelity,
                tile_cnt,
                tile_shape=tile_shape,
                input_format=formats.input_format,
                dest_acc=dest_acc,
            )
            if is_reduce_to_one:
                # Sum the fidelity-masked per-tile results so the golden still tracks fidelity.
                golden_tensor = (
                    golden_tensor.to(torch.float32)
                    .view(tile_cnt, -1)
                    .sum(dim=0)
                    .to(format_dict[formats.output_format])
                )

        if dense_tiles:
            tiles = golden_tensor.view(
                -1,
                tile_shape.total_num_faces(),
                tile_shape.face_r_dim,
                tile_shape.face_c_dim,
            )
            dense = torch.zeros(
                tiles.shape[0],
                out_tile_shape.total_num_faces(),
                out_tile_shape.face_r_dim,
                tile_shape.face_c_dim,
                dtype=tiles.dtype,
            )
            if reduce_dim == ReduceDimension.Column:
                dense[:, :, 0, :] = tiles[:, : tile_shape.num_faces_c_dim, 0, :]
            elif reduce_dim == ReduceDimension.Row:
                dense[:, :, : tile_shape.face_r_dim, 0] = tiles[
                    :, :: tile_shape.num_faces_c_dim, :, 0
                ]
            else:
                dense[:, 0, 0, 0] = tiles[:, 0, 0, 0]
            golden_tensor = dense.flatten()

    mathop = mathop_mapping[reduce_dim]

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/reduce_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(math_fidelity),
            MATH_OP(mathop=mathop, pool_type=pool_type),
            UNPACKER_ENGINE_SEL(),
            DEST_SYNC(dest_sync),
            DENSE_TILES(dense_tiles),
        ],
        "runtimes": [
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                tile_dimensions=tile_dimensions,
            ),
            TILE_COUNT(tile_cnt),
            NUM_TILES_IN_BLOCK(input_num_tiles_in_block=unpack_num_tiles),
            REDUCE_TO_ONE(is_reduce_to_one),
            TEST_FACE_DIMS(tile_shape.face_r_dim, tile_shape.face_c_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            NUM_FACES(tile_shape.total_num_faces()),
        ],
        "variant_stimuli": DenseReduceStimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            res_tile_dimensions=out_tile_dimensions,
            tile_count_A=tile_cnt,
            tile_count_B=1,
            tile_count_res=output_tile_cnt,
            num_faces=tile_shape.total_num_faces(),
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        # Reduce needs its operands in SrcA/SrcB; it never unpacks to Dest.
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
    if (
        dense_tiles
        and reduce_dim == ReduceDimension.Row
        and pool_type == ReducePool.Max
        and tile_shape.face_r_dim < 8
    ):
        # Max on tiles under 8 rows leaves -inf in column 0 of the rows past face_r_dim (see reduce.h).
        # Every other datum, including columns 1 to 15, is still compared against the zero golden.
        res_tensor = res_tensor.clone().view(
            -1,
            out_tile_shape.total_num_faces(),
            out_tile_shape.face_r_dim,
            out_tile_shape.face_c_dim,
        )
        res_tensor[:, :, tile_shape.face_r_dim :, 0] = 0
        res_tensor = res_tensor.flatten()

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        tile_shape=out_tile_shape,
        print_errors=True,
        # 16-bit Dest accumulates tile by tile in bf16, the golden sums in float32
        max_ulp=2 if dest_acc == DestAccumulation.No and is_reduce_to_one else None,
    ), "Assert against golden failed"


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    tile_dimensions=[(32, 32), (16, 32)],
    reduce_dim=[ReduceDimension.Row, ReduceDimension.Column, ReduceDimension.Scalar],
    pool_type=POOL_TYPES,
    unpack_num_tiles=[1, 2, 4],
    dense_tiles=[False, True],
)
def test_reduce_quasar_multi_tile_unpack(
    formats, tile_dimensions, reduce_dim, pool_type, unpack_num_tiles, dense_tiles
):
    test_reduce_quasar(
        formats,
        tile_dimensions,
        DestAccumulation.No,
        reduce_dim,
        pool_type,
        MathFidelity.LoFi,
        is_reduce_to_one=False,
        dest_sync=DEST_SYNC().dest_sync,  # DestSync.Half
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=1,
        unpack_num_tiles=unpack_num_tiles,
        distinct_tile_magnitudes=True,
        dense_tiles=dense_tiles,
    )


# Tiles folded into the single output tile: N >= 8.
REDUCE_TO_ONE_TILE_COUNTS = [8, 16]


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    reduce_dim=[ReduceDimension.Row, ReduceDimension.Column, ReduceDimension.Scalar],
    pool_type=POOL_TYPES,
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    tile_cnt=runtime(REDUCE_TO_ONE_TILE_COUNTS),
    dense_tiles=[False, True],
)
def test_reduce_quasar_multi_tile_to_one(
    formats,
    dest_acc,
    reduce_dim,
    pool_type,
    dest_sync,
    tile_cnt,
    dense_tiles,
):
    """Reduce N > 1 tiles into one DEST tile for every pool type and reduce dimension."""
    test_reduce_quasar(
        formats,
        (32, 32),
        dest_acc,
        reduce_dim,
        pool_type,
        MathFidelity.LoFi,
        True,
        dest_sync,
        [PerfRunType.L1_TO_L1],
        1,
        input_dimensions=[32 * tile_cnt, 32],
        dense_tiles=dense_tiles,
    )


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    reduce_dim=[ReduceDimension.Row, ReduceDimension.Column],
    pool_type=[ReducePool.Max, ReducePool.Sum],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    blocks=runtime(list(DEST_DEPTH_BLOCK_COUNTS)),
    dense_tiles=[False, True],
)
def test_reduce_quasar_dest_depth(
    formats,
    dest_acc,
    reduce_dim,
    pool_type,
    dest_sync,
    blocks,
    dense_tiles,
):
    """Per-tile reduce over 4 and 8 Dest sections of SyncHalf size.

    reduce_quasar_test.cpp sizes sections at the SyncHalf capacity in both sync modes, so the
    DestSync.Full variants repeat the Full dvalid/section-done handshake at Half depth.
    """
    test_reduce_quasar(
        formats,
        (32, 32),
        dest_acc,
        reduce_dim,
        pool_type,
        MathFidelity.LoFi,
        False,
        dest_sync,
        [PerfRunType.L1_TO_L1],
        1,
        input_dimensions=[32 * blocks * max_dest_tiles(dest_acc, DestSync.Half), 32],
        dense_tiles=dense_tiles,
    )


from helpers.chip_architecture import ChipArchitecture, get_chip_architecture

_ARCH = get_chip_architecture()


# 2x-packed FP4 register-format variants for the reduce-GAPOOL pipeline. L1 stays MxFp4;
# the unpacker produces MxFp4_2x_A/B in src registers. GAPOOL is one of the op_mmul-gated
# instructions (alongside MVMUL/MVMULDI per tt_instruction_issue.sv).
# Sub-datum expansion in the SrcA format-mux fires correctly for Sum/Average pool types.
# Max pool uses GMPOOL which is NOT in the op_mmul list and is therefore excluded.
#
# Only Column and Row are tested here because scalar reduce reads its partial results back
# from Dest, which does not work with MXFP4_2x.
@pytest.mark.quasar
@pytest.mark.skipif(
    _ARCH != ChipArchitecture.QUASAR or is_4row_arch(),
    reason="MxFp4_2x register formats do not exist on the 4-row Quasar variant (no FP4 packing in its source registers)",
)
@parametrize(
    register_format_hint=[DataFormat.MxFp4_2x_A, DataFormat.MxFp4_2x_B],
    formats=lambda register_format_hint: [
        InputOutputFormat(
            DataFormat.MxFp4,
            DataFormat.Float16,
            register_format_hint=register_format_hint,
        ),
        InputOutputFormat(
            DataFormat.MxFp4,
            DataFormat.Float16_b,
            register_format_hint=register_format_hint,
        ),
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    reduce_dim=[ReduceDimension.Column, ReduceDimension.Row],
    pool_type=[ReducePool.Sum, ReducePool.Average],
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_reduce_mxfp4_2x_gapool_quasar(
    register_format_hint,
    formats,
    dest_acc,
    reduce_dim,
    pool_type,
    math_fidelity,
    dest_sync,
    run_types,
    loop_factor,
    *,
    is_perf=False,
    perf_report=None,
):
    input_dimensions = reduce_input_dimensions()
    tile_shape = construct_tile_shape((32, 32))

    src_A, tile_cnt, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    # SrcB scale: Sum uses 1.0 per element; Average uses 1/32 so the row/col reduce gives
    # the mean across the 32-element pool dimension.
    if pool_type == ReducePool.Sum:
        src_B = torch.full((tile_shape.total_tile_size(),), 1)
    else:  # Average
        src_B = torch.full((tile_shape.total_tile_size(),), 1 / 32)

    if not is_perf:
        generate_golden = get_golden_generator(ReduceGapoolGolden)
        golden_tensor = generate_golden(
            src_A,
            src_B,
            formats.output_format,
            reduce_dim,
            math_fidelity,
            tile_cnt,
            input_format=formats.input_format,
        )

    mathop = mathop_mapping[reduce_dim]

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/reduce_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(math_fidelity),
            MATH_OP(mathop=mathop, pool_type=pool_type),
            UNPACKER_ENGINE_SEL(),
            DEST_SYNC(dest_sync),
            DENSE_TILES(False),
        ],
        "runtimes": [
            generate_input_dim(input_dimensions, input_dimensions),
            TILE_COUNT(tile_cnt),
            NUM_TILES_IN_BLOCK(),
            REDUCE_TO_ONE(False),
            TEST_FACE_DIMS(tile_shape.face_r_dim, tile_shape.face_c_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            NUM_FACES(tile_shape.total_num_faces()),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=1,
            tile_count_res=tile_cnt,
            num_faces=tile_shape.total_num_faces(),
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=(32, 32),
            use_dense_tile_dimensions=True,
        ),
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

    test_passed = passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        print_errors=False,
    )

    assert test_passed, "Assert against golden failed"


# A column reduce of MxFp4 runs on MxFp4_2x_B; the copy that follows must see the table format again.
# The kernel configures no unpacker format for the copy, so a leaked override corrupts the result.
@pytest.mark.quasar
@pytest.mark.skipif(
    _ARCH != ChipArchitecture.QUASAR or is_4row_arch(),
    reason="MxFp4_2x GAPOOL reduce is not implemented on this architecture",
)
@parametrize(
    formats=[InputOutputFormat(DataFormat.MxFp4, DataFormat.Float16_b)],
    pool_type=[ReducePool.Sum, ReducePool.Average],
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
)
def test_reduce_quasar_mxfp4_col_then_datacopy(
    formats, pool_type, math_fidelity, dest_sync
):
    input_dimensions = reduce_input_dimensions()
    tile_shape = construct_tile_shape((32, 32))

    src_A, tile_cnt, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )
    src_B = torch.full(
        (tile_shape.total_tile_size(),), 1 if pool_type == ReducePool.Sum else 1 / 32
    )

    golden_tensor = get_golden_generator(DataCopyGolden)(
        src_A,
        formats.output_format,
        num_faces=tile_shape.total_num_faces(),
        face_r_dim=tile_shape.face_r_dim,
        input_dimensions=input_dimensions,
        input_format=formats.input_format,
        tile_shape=tile_shape,
    )

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=[PerfRunType.L1_TO_L1],
        test_config_kwargs={
            "test_name": "sources/quasar/reduce_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_FIDELITY(math_fidelity),
                MATH_OP(mathop=MathOperation.ReduceColumn, pool_type=pool_type),
                UNPACKER_ENGINE_SEL(),
                DEST_SYNC(dest_sync),
                DENSE_TILES(False),
                REDUCE_THEN_DATACOPY(),
            ],
            "runtimes": [
                generate_input_dim(input_dimensions, input_dimensions),
                TILE_COUNT(tile_cnt),
                NUM_TILES_IN_BLOCK(),
                REDUCE_TO_ONE(False),
                TEST_FACE_DIMS(tile_shape.face_r_dim, tile_shape.face_c_dim),
                NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
                NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
                NUM_FACES(tile_shape.total_num_faces()),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt,
                tile_count_B=1,
                tile_count_res=tile_cnt,
                num_faces=tile_shape.total_num_faces(),
                face_r_dim=tile_shape.face_r_dim,
                tile_dimensions=(32, 32),
                use_dense_tile_dimensions=True,
            ),
            "unpack_to_dest": False,
            "dest_acc": DestAccumulation.No,
        },
    )

    res = configuration.run().result
    res_tensor = result_tensor(res, formats.output_format, golden_tensor)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format, print_errors=False
    ), "copy after the MxFp4 column reduce differs from golden"


@pytest.mark.quasar
@pytest.mark.skipif(
    _ARCH != ChipArchitecture.QUASAR or is_4row_arch(),
    reason="MxFp4_2x GAPOOL reduce is not implemented on this architecture",
)
@parametrize(
    formats=[InputOutputFormat(DataFormat.MxFp4, DataFormat.Float16_b)],
    tile_dimensions=MX_SUPPORTED_TILE_SIZES,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    pool_type=[ReducePool.Sum, ReducePool.Average],
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
)
def test_reduce_quasar_mxfp4_col_2x_after_whole(
    formats, tile_dimensions, dest_acc, pool_type, math_fidelity, dest_sync
):
    """reduce_init's MxFp4_2x_B column SUM/AVG right after a whole-format pass has written both SrcB banks.

    The 2x scaler unpack writes one half of each SrcB datum and GAPOOL reads both, so the other half must not keep
    the first pass's data. Here that data is the whole-format MxFp4 scaler: the first pass runs on the table format
    (reduce_src_2x is false under REDUCE_MXFP4_2X_AFTER_WHOLE), and the second init is the only MxFp4_2x_B pass.
    The stale half never has exponent 0xFF (an MxFp4 value has one mantissa bit), so it multiplies the cleared SrcA
    half to zero and a missing clear can still match the golden on the Zebu emulator and on hardware. The test pins
    the sequence (whole pass, then the 2x init with its clear, then the 2x reduce) and its result. Only a check of the
    source register reads, which the emulator and hardware do not make, fails it without the clear.
    """
    input_dimensions = [tile_dimensions[0] * 2, tile_dimensions[1] * 2]
    tile_shape = construct_tile_shape(tile_dimensions)

    src_A, tile_cnt, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
    )
    assert tile_cnt >= 2, "the first pass must write both SrcB banks"
    scale = 1 if pool_type == ReducePool.Sum else 1 / tile_dimensions[0]
    src_B = torch.full((tile_shape.total_tile_size(),), scale)

    golden_tensor = get_golden_generator(ReduceGapoolGolden)(
        src_A,
        src_B,
        formats.output_format,
        ReduceDimension.Column,
        math_fidelity,
        tile_cnt,
        tile_shape=tile_shape,
        input_format=formats.input_format,
    )

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=[PerfRunType.L1_TO_L1],
        test_config_kwargs={
            "test_name": "sources/quasar/reduce_quasar_test.cpp",
            "formats": formats,
            "templates": [
                LOOP_FACTOR(1),
                MATH_FIDELITY(math_fidelity),
                MATH_OP(
                    mathop=mathop_mapping[ReduceDimension.Column], pool_type=pool_type
                ),
                UNPACKER_ENGINE_SEL(),
                DEST_SYNC(dest_sync),
                DENSE_TILES(False),
                REDUCE_MXFP4_2X_AFTER_WHOLE(),
            ],
            "runtimes": [
                generate_input_dim(
                    input_dimensions, input_dimensions, tile_dimensions=tile_dimensions
                ),
                TILE_COUNT(tile_cnt),
                NUM_TILES_IN_BLOCK(),
                REDUCE_TO_ONE(False),
                TEST_FACE_DIMS(tile_shape.face_r_dim, tile_shape.face_c_dim),
                NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
                NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
                NUM_FACES(tile_shape.total_num_faces()),
            ],
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt,
                tile_count_B=1,
                tile_count_res=tile_cnt,
                num_faces=tile_shape.total_num_faces(),
                face_r_dim=tile_shape.face_r_dim,
                tile_dimensions=tile_dimensions,
                use_dense_tile_dimensions=True,
            ),
            "unpack_to_dest": False,
            "dest_acc": dest_acc,
        },
    )
    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        tile_shape=tile_shape,
        print_errors=False,
    ), "Assert against golden failed"
