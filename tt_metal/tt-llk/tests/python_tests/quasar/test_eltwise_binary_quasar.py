# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.constraints import get_valid_math_fidelities
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    EltwiseBinarySpec,
    FoldLayout,
    get_golden,
)
from helpers.llk_params import (
    BroadcastType,
    DestAccumulation,
    DestSync,
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
    PerfRunType,
    Transpose,
)
from helpers.param_config import (
    generate_dest_depth_input_dimensions,
    generate_reduced_input_dimensions,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
    quasar_bfp8_analog,
    quasar_dest_sync_modes,
    quasar_mx_smoke,
    runtime,
    select_perf_tile_sizes,
)
from helpers.perf.blaze import compile_only
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import (
    BootMode,
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    ACC_TO_DEST,
    BROADCAST_TYPE,
    DEST_SYNC,
    ENABLE_DIRECT_INDEXING,
    IN_TILE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    MATH_TILE_SHAPE_COMPILE_TIME,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    OUTPUT_TILE_CNT,
    REINIT_DECOY_FORMAT,
    REINIT_LOFI_BETWEEN_RUNS,
    REUSE_DEST_TYPE,
    RUN_TWICE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    generate_input_dim,
)
from helpers.tile_constants import (
    SUPPORTED_TILE_SIZES,
    TINY_NX16_TILE_SIZES,
    is_mx_unsupported_tile_dims,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor


def eltwise_binary_dest_acc(formats):
    """Int8 -> Int32 and Float32 on either side need the 32-bit Dest.

    Float16_b also runs with the 32-bit Dest, which models use for HiFi multiplies.
    """
    if (
        formats.input_format in (DataFormat.Int8, DataFormat.Float32)
        or formats.output_format == DataFormat.Float32
    ):
        return [DestAccumulation.Yes]
    if formats.input_format == DataFormat.Float16_b:
        return [DestAccumulation.No, DestAccumulation.Yes]
    return [DestAccumulation.No]


# For acc_to_dest setting, accumulate two result tiles into dest. Can be extended.
def get_num_tiles_per_accumulation(acc_to_dest: bool) -> int:
    return 2 if acc_to_dest else 1


def runs_tile_shape_paths(
    formats,
    mathop,
    math_fidelity,
    dest_sync,
    enable_direct_indexing,
    *,
    is_perf=False,
):
    """Whether a variant also runs on partial tiles and with direct indexing.

    Full 32x32 tiles without direct indexing keep the complete matrix. The tile-shape and
    direct-indexing paths depend on dest width, LoFi vs HiFi phases and accumulation, so a
    representative slice of the matrix covers them.

    Perf times partial tiles on the rows WH/BH perf also times: Float16_b add, the
    same-format Float16_b multiply, Float32 add, Float32 HiFi3 and HiFi4 multiply, and
    Int8 -> Int32 add and subtract. Direct indexing stays on the Float16_b add row.
    """
    if dest_sync != DestSync.Half:
        return False
    input_format = formats.input_format
    if is_perf:
        if (
            input_format == DataFormat.Float16_b
            and mathop == MathOperation.Elwadd
            and math_fidelity == MathFidelity.LoFi
        ):
            return True
        # The mixed Float16_b/Float32 pairs stay on full tiles, as their functional test does.
        mixed_float_pair = (input_format == DataFormat.Float32) != (
            formats.output_format == DataFormat.Float32
        )
        if enable_direct_indexing or mixed_float_pair:
            return False
    if math_fidelity in (MathFidelity.HiFi3, MathFidelity.HiFi4):
        # Float32 is the only swept input format that keeps HiFi fidelities on Quasar. HiFi3
        # and HiFi4 are the Float32 multiply fidelities WH/BH perf times; each phase adds cost.
        return mathop == MathOperation.Elwmul and input_format == DataFormat.Float32
    if math_fidelity != MathFidelity.LoFi:
        return False
    if input_format == DataFormat.Float32:
        # The 32-bit Dest add, without direct indexing.
        return mathop == MathOperation.Elwadd and not enable_direct_indexing
    if is_perf:
        # Float16_b add returned above. Int8 multiply stays on full tiles, as on WH/BH.
        if input_format == DataFormat.Int8:
            return mathop in (MathOperation.Elwadd, MathOperation.Elwsub)
        return input_format == DataFormat.Float16_b and mathop == MathOperation.Elwmul
    lofi_formats = (
        (DataFormat.Float16_b,)
        if enable_direct_indexing
        else (DataFormat.Float16_b, DataFormat.Int8)
    )
    return input_format in lofi_formats


def eltwise_binary_direct_indexing(
    formats,
    mathop,
    math_fidelity,
    dest_sync,
    *,
    is_perf=False,
):
    if runs_tile_shape_paths(
        formats,
        mathop,
        math_fidelity,
        dest_sync,
        True,
        is_perf=is_perf,
    ):
        return [False, True]
    return [False]


def eltwise_binary_tile_dimensions(
    formats,
    mathop,
    math_fidelity,
    dest_sync,
    enable_direct_indexing,
    *,
    is_perf=False,
):
    if not runs_tile_shape_paths(
        formats,
        mathop,
        math_fidelity,
        dest_sync,
        enable_direct_indexing,
        is_perf=is_perf,
    ):
        return [(32, 32)]
    # 16x32 reduces to the same 2-face, 16-row path as 32x16 on this kernel.
    tile_sizes = [dims for dims in SUPPORTED_TILE_SIZES if dims != (16, 32)]
    # 2/4/8x32 differ from 1x32 only in unpack/pack face stride and descriptor y_dim; their math
    # matches 1x32, so they run on one math combo (Elwadd, no direct indexing) per format and dest_acc.
    # Perf keeps the same filter; the mixed perf-only pairs are checked at 32x32 only.
    if (
        mathop != MathOperation.Elwadd
        or enable_direct_indexing
        or formats not in ELTWISE_FORMATS
    ):
        tile_sizes = [
            dims for dims in tile_sizes if dims not in ((2, 32), (4, 32), (8, 32))
        ]
    if is_perf:
        tile_sizes = select_perf_tile_sizes(tile_sizes)
    return [
        dims
        for dims in tile_sizes
        if not is_mx_unsupported_tile_dims(
            formats.input_format, formats.output_format, dims
        )
    ]


def valid_acc_to_dest(input_dimensions, tile_dimensions) -> list:
    """Pick the acc_to_dest modes worth running for a given input size.

    acc_to_dest=True accumulates `get_num_tiles_per_accumulation(True)` result tiles into
    dest, so it only makes sense when the tile count is a non-zero multiple of that.
    """
    total_tiles = (input_dimensions[0] * input_dimensions[1]) // construct_tile_shape(
        tile_dimensions
    ).total_tile_size()

    per_acc = get_num_tiles_per_accumulation(True)
    if total_tiles >= per_acc and total_tiles % per_acc == 0:
        return [False, True]
    return [False]


# Int32 -> Int32 has no FPU path: Int32 unpacks only to Dest or SrcS, never to the 19-bit
# SrcA/SrcB this op reads. test_eltwise_binary_sfpu_quasar covers Int32 add/sub/mul on the SFPU.
ELTWISE_FORMATS = (
    input_output_formats(
        [
            DataFormat.Float16_b,
        ],
    )
    + [
        # The HiFi carrier: Float16_b, Int8 and MX are capped at LoFi on Quasar.
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Int8, DataFormat.Int32),
    ]
    + quasar_mx_smoke(DataFormat.MxFp4, DataFormat.Float16_b)
    + quasar_bfp8_analog()
)


@pytest.mark.quasar
@parametrize(
    formats=ELTWISE_FORMATS,
    mathop=[
        MathOperation.Elwadd,
        MathOperation.Elwsub,
        MathOperation.Elwmul,
    ],
    math_fidelity=lambda formats, mathop: get_valid_math_fidelities(formats, mathop),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    dest_acc=eltwise_binary_dest_acc,
    enable_direct_indexing=lambda formats, mathop, math_fidelity, dest_sync: eltwise_binary_direct_indexing(
        formats,
        mathop,
        math_fidelity,
        dest_sync,
        is_perf=False,
    ),
    tile_dimensions=runtime(
        lambda formats, mathop, math_fidelity, dest_sync, enable_direct_indexing: eltwise_binary_tile_dimensions(
            formats,
            mathop,
            math_fidelity,
            dest_sync,
            enable_direct_indexing,
            is_perf=False,
        )
    ),
    input_dimensions=runtime(
        lambda dest_acc, dest_sync, tile_dimensions: generate_reduced_input_dimensions(
            dest_acc,
            dest_sync,
            construct_tile_shape(tile_dimensions),
        )
    ),
    acc_to_dest=valid_acc_to_dest,
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_eltwise_binary(
    formats,
    mathop,
    math_fidelity,
    dest_sync,
    dest_acc,
    input_dimensions,
    acc_to_dest,
    tile_dimensions,
    enable_direct_indexing,
    run_types,
    loop_factor,
    boot_mode=BootMode.DEFAULT,
    *,
    is_perf=False,
    perf_report=None,
    run_twice=False,
    decoy_format=None,
    lofi_between_runs=False,
    compile_time_shape=False,
):
    tile_shape = construct_tile_shape(tile_dimensions)
    num_faces = tile_shape.total_num_faces()

    num_tiles_per_accumulation = get_num_tiles_per_accumulation(acc_to_dest)

    num_blocks, input_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        input_dimensions,
        tile_dimensions=tile_dimensions,
    )
    output_tiles_in_block = input_tiles_in_block // num_tiles_per_accumulation

    if formats.input_format == DataFormat.Int8:
        stimuli_spec = StimuliSpec.uniform(low=-127.0, high=127.0)
    else:
        stimuli_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=stimuli_spec,
        spec_B=stimuli_spec,
        output_format=formats.output_format,
        tile_dimensions=tile_dimensions,
    )

    tile_cnt_res = src_A.numel() // (
        tile_shape.total_tile_size() * num_tiles_per_accumulation
    )

    # Only where it will be read. See should_compute_direct_golden.
    # What the StimuliConfig below writes to L1: the tensors, unless the golden
    # has already packed them.
    stimuli_A, stimuli_B = src_A, src_B
    # Bound either way, so a run mode that reaches the comparison without a
    # golden fails on the assert instead of a NameError.
    golden_tensor = None
    if not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight eltwise golden")
    if not is_perf and should_compute_direct_golden():
        generate_golden = get_golden(EltwiseBinarySpec(mathop, math_fidelity), QUASAR)
        # Packed once and shared. The golden reads these images and the
        # StimuliConfig writes the same bytes to L1 verbatim, so the device sees
        # exactly what the golden saw and nothing is packed twice.
        stimuli_A, stimuli_B = generate_golden.pack_stimuli(
            [src_A, src_B],
            formats.input_format,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
        )
        golden_tensor = generate_golden.run(
            [stimuli_A, stimuli_B],
            formats.input_format,
            formats.output_format,
            dest_acc=(dest_acc == DestAccumulation.Yes),
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            layout=FoldLayout(num_tiles_per_output=num_tiles_per_accumulation),
            # No dense_layout: L1 images state their own layout.
        )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/eltwise_binary_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(math_fidelity),
            MATH_OP(mathop=mathop),
            DEST_SYNC(dest_sync),
            ACC_TO_DEST(acc_to_dest),
            ENABLE_DIRECT_INDEXING(enable_direct_indexing),
            # This kernel is a plain binary op: no broadcast and no dest reuse. Stated here so
            # the perf CSV carries the same columns as the other eltwise binary families.
            BROADCAST_TYPE(BroadcastType.None_),
            REUSE_DEST_TYPE(EltwiseBinaryReuseDestType.NONE),
        ]
        + ([compile_only(RUN_TWICE())] if run_twice else [])
        + (
            [
                compile_only(MATH_TILE_SHAPE_COMPILE_TIME()),
                compile_only(
                    IN_TILE_DIMS(
                        tile_shape.tile_dims[0],
                        tile_shape.tile_dims[1],
                        tile_shape.tile_dims[0],
                        tile_shape.tile_dims[1],
                    )
                ),
            ]
            if is_perf or compile_time_shape
            else []
        )
        + ([compile_only(REINIT_DECOY_FORMAT(decoy_format))] if decoy_format else [])
        + ([compile_only(REINIT_LOFI_BETWEEN_RUNS())] if lofi_between_runs else []),
        "runtimes": [
            generate_input_dim(
                input_dimensions, input_dimensions, tile_dimensions=tile_dimensions
            ),
            TILE_COUNT(tile_cnt_A),
            OUTPUT_TILE_CNT(tile_cnt_res),
            NUM_FACES(num_faces, num_faces, num_faces),
            TEST_FACE_DIMS(tile_shape.face_r_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim, tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim, tile_shape.num_faces_c_dim),
            NUM_BLOCKS(num_blocks),
            # The unsuffixed value is output-based, as on WH/BH; the kernel reads the
            # input_/output_ pair.
            NUM_TILES_IN_BLOCK(
                output_tiles_in_block,
                input_num_tiles_in_block=input_tiles_in_block,
                output_num_tiles_in_block=output_tiles_in_block,
            ),
            UNPACK_TRANS_FACES(Transpose.No),
            UNPACK_TRANS_WITHIN_FACE(Transpose.No),
        ],
        "variant_stimuli": StimuliConfig(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_A,
            tile_count_res=tile_cnt_res,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        # Both operands go through SrcA/SrcB, so a 32-bit input does not unpack to Dest.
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

    # Verify results match golden
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    # Float32 sources reach SrcA/SrcB as tf32, and the golden models that. The result lands
    # within 3.1e-5 of it, while bf16-rounded sources miss by up to 3.9e-3, which the
    # 0.05 Float32 default lets through. 1e-4 tells the two apart.
    tight_float32 = (
        dict(custom_atol=1e-4, custom_rtol=1e-4)
        if formats.input_format == formats.output_format == DataFormat.Float32
        else {}
    )
    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        **tight_float32,
    ), "Assert against golden failed"


ELTWISE_BINARY_LOFI_HIFI4 = [MathFidelity.LoFi, MathFidelity.HiFi4]


@pytest.mark.quasar
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
    ],
    mathop=[
        MathOperation.Elwadd,
        MathOperation.Elwsub,
        MathOperation.Elwmul,
    ],
    math_fidelity=lambda formats, mathop: [
        fidelity
        for fidelity in get_valid_math_fidelities(formats, mathop)
        if fidelity in ELTWISE_BINARY_LOFI_HIFI4 or mathop == MathOperation.Elwmul
    ],
    dest_sync=lambda: quasar_dest_sync_modes(),
    dest_acc=eltwise_binary_dest_acc,
    input_dimensions=runtime(
        lambda dest_acc, dest_sync: generate_reduced_input_dimensions(
            dest_acc, dest_sync
        )
    ),
    acc_to_dest=lambda input_dimensions: valid_acc_to_dest(input_dimensions, (32, 32)),
)
def test_eltwise_binary_float32_quasar(
    formats,
    mathop,
    math_fidelity,
    dest_sync,
    dest_acc,
    input_dimensions,
    acc_to_dest,
):
    """Mixed Float32/Float16_b pairs; Float32 -> Float32 runs in test_eltwise_binary."""
    test_eltwise_binary(
        formats,
        mathop,
        math_fidelity,
        dest_sync,
        dest_acc,
        input_dimensions,
        acc_to_dest,
        (32, 32),
        False,
        [PerfRunType.L1_TO_L1],
        1,
    )


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    mathop=[MathOperation.Elwadd, MathOperation.Elwmul],
    dest_sync=lambda: quasar_dest_sync_modes(),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_dimensions=runtime(
        lambda dest_acc, dest_sync: generate_dest_depth_input_dimensions(
            dest_acc, dest_sync
        )
    ),
)
def test_eltwise_binary_dest_depth_quasar(
    formats,
    mathop,
    dest_sync,
    dest_acc,
    input_dimensions,
):
    """4 and 8 full Dest sections per run, in both sync modes and Dest widths."""
    test_eltwise_binary(
        formats,
        mathop,
        MathFidelity.LoFi,
        dest_sync,
        dest_acc,
        input_dimensions,
        False,
        (32, 32),
        False,
        [PerfRunType.L1_TO_L1],
        1,
    )


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    mathop=[MathOperation.Elwadd, MathOperation.Elwsub, MathOperation.Elwmul],
    dest_sync=lambda: quasar_dest_sync_modes(),
    tile_dimensions=TINY_NX16_TILE_SIZES,
    input_dimensions=runtime(
        lambda dest_sync, tile_dimensions: generate_reduced_input_dimensions(
            DestAccumulation.No, dest_sync, construct_tile_shape(tile_dimensions)
        )
    ),
)
def test_eltwise_binary_nx16_quasar(
    formats, mathop, dest_sync, tile_dimensions, input_dimensions
):
    """Functional-only regression for the Nx16 Dest tile stride."""
    test_eltwise_binary(
        formats,
        mathop,
        MathFidelity.LoFi,
        dest_sync,
        DestAccumulation.No,
        input_dimensions,
        False,  # acc_to_dest
        tile_dimensions,
        False,  # enable_direct_indexing
        [PerfRunType.L1_TO_L1],
        1,
    )


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_sync=[DestSync.Half],
    tile_dimensions=[dims for dims in SUPPORTED_TILE_SIZES if dims != (16, 32)]
    + TINY_NX16_TILE_SIZES,
    input_dimensions=runtime(
        lambda dest_sync, tile_dimensions: generate_reduced_input_dimensions(
            DestAccumulation.No, dest_sync, construct_tile_shape(tile_dimensions)
        )
    ),
)
def test_eltwise_binary_compile_time_shape_quasar(
    formats, dest_sync, tile_dimensions, input_dimensions
):
    """One golden-checked Elwadd row per tile shape with the compile-time math and pack tile shape.

    Perf ids build with MATH_TILE_SHAPE_COMPILE_TIME but skip the golden compare, so this
    is what checks the compile-time branch of the kernel.
    """
    test_eltwise_binary(
        formats,
        MathOperation.Elwadd,
        MathFidelity.LoFi,
        dest_sync,
        DestAccumulation.No,
        input_dimensions,
        False,  # acc_to_dest
        tile_dimensions,
        False,  # enable_direct_indexing
        [PerfRunType.L1_TO_L1],
        1,
        compile_time_shape=True,
    )


# The packer clears Dest after every pack, so a multiply that starts from Dest the previous run left is not reached by the
# other ids. With RUN_TWICE every multiply runs twice onto the same Dest tile, init format equal to the data format, so the
# second run starts from the product of the first and only a non-accumulating phase 0 gives the plain product again. The
# phase 0 of a HiFi multiply is issued by the execute only when init chose so, which is what this checks.
@pytest.mark.quasar
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
    ],
    math_fidelity=[MathFidelity.HiFi2, MathFidelity.HiFi3, MathFidelity.HiFi4],
    dest_sync=[DestSync.Half],
    input_dimensions=runtime(
        lambda dest_sync: generate_reduced_input_dimensions(
            DestAccumulation.Yes, dest_sync
        )
    ),
)
def test_eltwise_binary_run_twice_quasar(
    formats,
    math_fidelity,
    dest_sync,
    input_dimensions,
):
    """Elwmul with a 32-bit Dest, each multiply run twice onto the same Dest tile, acc_to_dest false."""
    test_eltwise_binary(
        formats,
        MathOperation.Elwmul,
        math_fidelity,
        dest_sync,
        DestAccumulation.Yes,
        input_dimensions,
        False,
        (32, 32),
        False,
        [PerfRunType.L1_TO_L1],
        1,
        run_twice=True,
    )


# A re-init after a format change: an init for one format, then the init for the data format, the ALU declared the same way at
# each (no data goes through the first). The second init has to rewrite the decision the first one stored: Float16_b data after a
# Float32 init must not issue a phase 0 for a schedule it did not program, and Float32 data after a Float16_b init must.
@pytest.mark.quasar
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    ],
    decoy_format=lambda formats: [
        (
            DataFormat.Float32
            if formats.input_format == DataFormat.Float16_b
            else DataFormat.Float16_b
        )
    ],
    math_fidelity=[MathFidelity.HiFi2, MathFidelity.HiFi3, MathFidelity.HiFi4],
    dest_sync=[DestSync.Half],
    input_dimensions=runtime(
        lambda dest_sync: generate_reduced_input_dimensions(
            DestAccumulation.Yes, dest_sync
        )
    ),
)
def test_eltwise_binary_reinit_quasar(
    formats,
    decoy_format,
    math_fidelity,
    dest_sync,
    input_dimensions,
):
    """Elwmul with a 32-bit Dest, an init for another format before the init of the data format, each multiply run twice."""
    test_eltwise_binary(
        formats,
        MathOperation.Elwmul,
        math_fidelity,
        dest_sync,
        DestAccumulation.Yes,
        input_dimensions,
        False,
        (32, 32),
        False,
        [PerfRunType.L1_TO_L1],
        1,
        run_twice=True,
        decoy_format=decoy_format,
    )


# An init at another fidelity between two HiFi runs of the same tile. The HiFi init stores that the execute issues phase 0 itself; the LoFi
# init after it must clear that, the LoFi execute must agree with it, and the second HiFi init must store it again. The tile ends as the HiFi
# product, so the plain golden applies, and with asserts on an execute whose fidelity differs from the last init's fails the run.
@pytest.mark.quasar
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
    ],
    math_fidelity=[MathFidelity.HiFi2, MathFidelity.HiFi3, MathFidelity.HiFi4],
    dest_sync=[DestSync.Half],
    input_dimensions=runtime(
        lambda dest_sync: generate_reduced_input_dimensions(
            DestAccumulation.Yes, dest_sync
        )
    ),
)
def test_eltwise_binary_lofi_reinit_quasar(
    formats,
    math_fidelity,
    dest_sync,
    input_dimensions,
):
    """Elwmul with a 32-bit Dest: a HiFi run, a LoFi init and run, the HiFi init again and a HiFi run onto the same Dest tile."""
    test_eltwise_binary(
        formats,
        MathOperation.Elwmul,
        math_fidelity,
        dest_sync,
        DestAccumulation.Yes,
        input_dimensions,
        False,
        (32, 32),
        False,
        [PerfRunType.L1_TO_L1],
        1,
        lofi_between_runs=True,
    )
