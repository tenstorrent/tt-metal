# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import hashlib
import os
from dataclasses import dataclass

import pytest
import torch
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
    get_valid_math_fidelities,
)
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    BroadcastGolden,
    EltwiseBinaryGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    BroadcastType,
    DestAccumulation,
    DestSync,
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
    PerfRunType,
)
from helpers.param_config import (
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
from helpers.perf.blaze import compile_only
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import BootMode
from helpers.test_variant_parameters import (
    ACC_TO_DEST,
    BROADCAST_TYPE,
    DEST_SYNC,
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
    REUSE_DEST_TYPE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    TemplateParameter,
    generate_input_dim,
)
from helpers.tile_constants import SUPPORTED_TILE_SIZES, is_mx_unsupported_tile_dims
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor
from quasar.test_eltwise_binary_quasar import (
    get_num_tiles_per_accumulation,
    valid_acc_to_dest,
)

_BINARY_BROADCAST_BASE_FORMATS = [
    DataFormat.Float16_b,
]
_BINARY_BROADCAST_EXPLICIT_FORMATS = [
    InputOutputFormat(DataFormat.Int8, DataFormat.Int32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
]
# Mixed 16-bit/32-bit pairs that WH/BH sweeps; the Quasar packer writes a 32-bit
# output from a 32-bit Dest.
_BINARY_BROADCAST_MIXED_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
]
BINARY_BROADCAST_FORMATS = (
    input_output_formats(_BINARY_BROADCAST_BASE_FORMATS)
    + _BINARY_BROADCAST_EXPLICIT_FORMATS
    + _BINARY_BROADCAST_MIXED_FORMATS
    + quasar_mx_smoke(DataFormat.MxFp4, DataFormat.Float16_b)
)
BINARY_BROADCAST_PERF_FORMATS = (
    input_output_formats(
        _BINARY_BROADCAST_BASE_FORMATS,
        same=True,
    )
    + _BINARY_BROADCAST_EXPLICIT_FORMATS
    + _BINARY_BROADCAST_MIXED_FORMATS
    + quasar_mx_smoke(DataFormat.MxFp4, DataFormat.Float16_b)
)

BROADCAST_TYPES = [
    BroadcastType.Column,
    BroadcastType.Row,
    BroadcastType.Scalar,
]


@dataclass
class MATH_SRC_FORMATS(TemplateParameter):
    """``#define MATH_SRC_A_FORMAT`` and ``MATH_SRC_B_FORMAT``: the source register formats the math thread schedules the fidelity phases from. Equal (the test's math format) unless the two sources have different formats."""

    mixed: bool

    def convert_to_cpp(self) -> str:
        a, b = (
            ("formats.unpack_A_dst", "formats.unpack_B_dst")
            if self.mixed
            else ("formats.math", "formats.math")
        )
        return f"#define MATH_SRC_A_FORMAT {a}\n#define MATH_SRC_B_FORMAT {b}"


# The fidelity one phase short of each fidelity the Float32 phase check compares against.
_FIDELITY_ONE_PHASE_FEWER = {
    MathFidelity.HiFi2: MathFidelity.LoFi,
    MathFidelity.HiFi3: MathFidelity.HiFi2,
    MathFidelity.HiFi4: MathFidelity.HiFi3,
}


def binary_broadcast_tile_dimensions(formats, broadcast_type, *, is_perf=False):
    tile_sizes = (
        select_perf_tile_sizes(SUPPORTED_TILE_SIZES)
        if is_perf
        else SUPPORTED_TILE_SIZES
    )
    return [
        list(tile_dims)
        for tile_dims in tile_sizes
        if not (
            broadcast_type in (BroadcastType.Row, BroadcastType.Column)
            and tuple(tile_dims) == (32, 16)
        )
        and not is_mx_unsupported_tile_dims(
            formats.input_format, formats.output_format, tile_dims
        )
    ]


def binary_broadcast_input_dimensions(
    dest_acc, dest_sync, tile_dimensions, *, is_perf=False
):
    tile_shape = construct_tile_shape(tile_dimensions)
    if is_perf:
        return generate_perf_input_dimensions(dest_acc, dest_sync, tile_shape)
    return generate_reduced_input_dimensions(dest_acc, dest_sync, tile_shape)


def binary_broadcast_acc_to_dest_modes(input_dimensions, tile_dimensions):
    return valid_acc_to_dest(input_dimensions, tile_dimensions)


def binary_broadcast_math_fidelities(format, mathop):
    # Int8 is an exact integer op. Float16_b is full precision at LoFi.
    if format.input_format in (DataFormat.Int8, DataFormat.Float16_b):
        return [MathFidelity.LoFi]
    return get_valid_math_fidelities(format, mathop)


@pytest.mark.quasar
@parametrize(
    formats=BINARY_BROADCAST_FORMATS,
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    mathop=[
        MathOperation.Elwadd,
        MathOperation.Elwsub,
        MathOperation.Elwmul,
    ],
    broadcast_type=BROADCAST_TYPES,
    math_fidelity=lambda formats, mathop: binary_broadcast_math_fidelities(
        formats, mathop
    ),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    unpack_to_dest=[False],
    tile_dimensions=lambda formats, broadcast_type: binary_broadcast_tile_dimensions(
        formats, broadcast_type, is_perf=False
    ),
    input_dimensions=runtime(
        lambda dest_acc, dest_sync, tile_dimensions: binary_broadcast_input_dimensions(
            dest_acc, dest_sync, tile_dimensions, is_perf=False
        )
    ),
    acc_to_dest=lambda input_dimensions, tile_dimensions: binary_broadcast_acc_to_dest_modes(
        input_dimensions, tile_dimensions
    ),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_eltwise_binary_broadcast_quasar(
    formats,
    dest_acc,
    mathop,
    broadcast_type,
    math_fidelity,
    dest_sync,
    unpack_to_dest,
    tile_dimensions,
    input_dimensions,
    acc_to_dest,
    run_types,
    loop_factor,
    boot_mode=BootMode.DEFAULT,
    *,
    is_perf=False,
    perf_report=None,
    compile_time_math_shape=None,
):
    # Perf builds give the math thread its tile shape at compile time, as production does; a functional run can ask for the same build.
    if compile_time_math_shape is None:
        compile_time_math_shape = is_perf
    tile_shape = construct_tile_shape(tile_dimensions)
    num_faces = tile_shape.total_num_faces()
    num_tiles_per_accumulation = get_num_tiles_per_accumulation(acc_to_dest)

    num_blocks, input_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        input_dimensions,
        tile_dimensions,
    )
    output_tiles_in_block = input_tiles_in_block // num_tiles_per_accumulation

    if formats.input_format == DataFormat.Int8:
        stimuli_spec = StimuliSpec.uniform(low=-127.0, high=127.0)
    else:
        stimuli_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format_B,
        input_dimensions_B=input_dimensions,
        spec_A=stimuli_spec,
        spec_B=stimuli_spec,
        output_format=formats.output_format,
        tile_dimensions=tile_dimensions,
    )
    tile_cnt_res = tile_cnt_A // num_tiles_per_accumulation

    generate_broadcast_golden = get_golden_generator(BroadcastGolden)
    bcast_src_B_tensor = generate_broadcast_golden(
        broadcast_type,
        src_B,
        formats.output_format,
        num_faces=num_faces,
        tile_cnt=tile_cnt_A,
        face_r_dim=tile_shape.face_r_dim,
        input_format=formats.input_format_B,
    )

    generate_golden = get_golden_generator(EltwiseBinaryGolden)
    input_format = formats.input_format
    input_format_B = (
        DataFormat.Float16_b
        if formats.input_format.is_mx_format()
        else formats.input_format_B
    )

    def golden_at(fidelity):
        return generate_golden(
            mathop,
            src_A,
            bcast_src_B_tensor,
            formats.output_format,
            fidelity,
            input_format=input_format,
            input_format_B=input_format_B,
            acc_to_dest=acc_to_dest,
            tile_shape=tile_shape,
            num_tiles_per_accumulation=num_tiles_per_accumulation,
            dest_acc=dest_acc,
        )

    golden_tensor = golden_at(math_fidelity)

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    templates = [
        LOOP_FACTOR(loop_factor),
        MATH_FIDELITY(math_fidelity),
        MATH_OP(mathop=mathop),
        BROADCAST_TYPE(broadcast_type),
        DEST_SYNC(dest_sync),
        ACC_TO_DEST(acc_to_dest),
        # Broadcast never reuses Dest; recorded so the perf CSV matches the WH/BH column.
        REUSE_DEST_TYPE(EltwiseBinaryReuseDestType.NONE),
    ]
    templates.append(
        compile_only(MATH_SRC_FORMATS(formats.input_format_B != formats.input_format))
    )
    if compile_time_math_shape:
        tile_rows, tile_cols = tile_shape.tile_dims
        templates += [
            compile_only(MATH_TILE_SHAPE_COMPILE_TIME()),
            compile_only(IN_TILE_DIMS(tile_rows, tile_cols, tile_rows, tile_cols)),
        ]

    test_config_kwargs = {
        "test_name": "sources/quasar/eltwise_binary_broadcast_quasar_test.cpp",
        "formats": formats,
        "templates": templates,
        "runtimes": [
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                tile_dimensions=tile_dimensions,
            ),
            TILE_COUNT(tile_cnt_A),
            OUTPUT_TILE_CNT(tile_cnt_res),
            NUM_BLOCKS(num_blocks),
            # The unsuffixed value is output-based, as on WH/BH; the kernel reads the
            # input_/output_ pair.
            NUM_TILES_IN_BLOCK(
                output_tiles_in_block,
                input_num_tiles_in_block=input_tiles_in_block,
                output_num_tiles_in_block=output_tiles_in_block,
            ),
            NUM_FACES(num_faces),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            TEST_FACE_DIMS(tile_shape.face_r_dim),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format_B,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_A,
            tile_count_res=tile_cnt_res,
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

    # Opt-in: keep each configuration's raw result, so two builds of the same ids can be compared bit for bit. The
    # golden tolerance below cannot see a dropped or mis-stepped low-mantissa fidelity phase.
    dump_dir = os.environ.get("LLK_RESULT_DUMP_DIR")
    if dump_dir:
        key = "|".join(
            str(value)
            for value in (
                formats,
                dest_acc,
                mathop,
                broadcast_type,
                math_fidelity,
                dest_sync,
                tile_dimensions,
                input_dimensions,
                acc_to_dest,
            )
        )
        os.makedirs(dump_dir, exist_ok=True)
        torch.save(
            {"key": key, "result": res_tensor},
            os.path.join(
                dump_dir, hashlib.sha256(key.encode()).hexdigest()[:24] + ".pt"
            ),
        )

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"

    # The Float32 gate above (rtol and atol 0.05) accepts a column or row multiply that dropped one fidelity phase: that moves a result by
    # less than the gate. For the column and row HiFi2, HiFi3 and HiFi4 Float32 multiplies the result must also sit no farther from the
    # golden of its own fidelity than from the golden with one phase fewer (equal when the data gives the last phase no effect).
    one_phase_fewer = _FIDELITY_ONE_PHASE_FEWER.get(math_fidelity)
    if (
        mathop == MathOperation.Elwmul
        and broadcast_type in (BroadcastType.Column, BroadcastType.Row)
        and one_phase_fewer is not None
        and formats.input_format == DataFormat.Float32
        and formats.input_format_B == DataFormat.Float32
        and formats.output_format == DataFormat.Float32
    ):
        result = res_tensor.to(torch.float64)
        error = (result - golden_tensor.to(torch.float64)).abs().sum()
        error_phase_short = (
            (result - golden_at(one_phase_fewer).to(torch.float64)).abs().sum()
        )
        assert error <= error_phase_short, (
            f"Result is farther from the {math_fidelity.name} golden ({error.item():.6g}) "
            f"than from the {one_phase_fewer.name} golden ({error_phase_short.item():.6g}): a fidelity phase is missing"
        )


@pytest.mark.quasar
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32, DataFormat.Float32),
    ],
    dest_acc=[DestAccumulation.Yes],
    mathop=[MathOperation.Elwmul],
    broadcast_type=[BroadcastType.Column, BroadcastType.Row],
    math_fidelity=[MathFidelity.HiFi3, MathFidelity.HiFi4],
    dest_sync=[DestSync.Half],
    unpack_to_dest=[False],
    tile_dimensions=lambda formats, broadcast_type: binary_broadcast_tile_dimensions(
        formats, broadcast_type, is_perf=False
    ),
    input_dimensions=runtime(
        lambda dest_acc, dest_sync, tile_dimensions: binary_broadcast_input_dimensions(
            dest_acc, dest_sync, tile_dimensions, is_perf=False
        )[:2]
    ),
    acc_to_dest=lambda input_dimensions, tile_dimensions: binary_broadcast_acc_to_dest_modes(
        input_dimensions, tile_dimensions
    ),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_eltwise_binary_broadcast_mixed_formats_quasar(
    formats,
    dest_acc,
    mathop,
    broadcast_type,
    math_fidelity,
    dest_sync,
    unpack_to_dest,
    tile_dimensions,
    input_dimensions,
    acc_to_dest,
    run_types,
    loop_factor,
):
    """HiFi3 and HiFi4 column and row multiplies whose two sources have different register formats, so the schedule has two fidelity phases (a wide SrcA with a narrow SrcB, or the reverse with a phase step of two)."""
    test_eltwise_binary_broadcast_quasar(
        formats,
        dest_acc,
        mathop,
        broadcast_type,
        math_fidelity,
        dest_sync,
        unpack_to_dest,
        tile_dimensions,
        input_dimensions,
        acc_to_dest,
        run_types,
        loop_factor,
    )


# The compile-time build changes the tile shape, not the input size, so the first input dimensions of each tile shape are enough.
MATH_TILE_SHAPE_INPUT_DIMS = 3


@pytest.mark.quasar
@parametrize(
    formats=[InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)],
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    mathop=[MathOperation.Elwmul],
    broadcast_type=[BroadcastType.Row],
    math_fidelity=[MathFidelity.HiFi3, MathFidelity.HiFi4],
    dest_sync=[DestSync.Half],
    unpack_to_dest=[False],
    tile_dimensions=lambda formats, broadcast_type: [
        tile_dims
        for tile_dims in binary_broadcast_tile_dimensions(
            formats, broadcast_type, is_perf=False
        )
        if tuple(tile_dims) in ((1, 32), (2, 32), (4, 32), (8, 32))
    ],
    input_dimensions=runtime(
        lambda dest_acc, dest_sync, tile_dimensions: binary_broadcast_input_dimensions(
            dest_acc, dest_sync, tile_dimensions, is_perf=False
        )[:2]
    ),
    acc_to_dest=lambda input_dimensions, tile_dimensions: binary_broadcast_acc_to_dest_modes(
        input_dimensions, tile_dimensions
    ),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_eltwise_binary_broadcast_row_one_phase_quasar(
    formats,
    dest_acc,
    mathop,
    broadcast_type,
    math_fidelity,
    dest_sync,
    unpack_to_dest,
    tile_dimensions,
    input_dimensions,
    acc_to_dest,
    run_types,
    loop_factor,
):
    """HiFi3 and HiFi4 row multiplies of the two-face tiny tiles whose two Float16_b sources lower the schedule to one phase, on several successive tiles with both accumulation modes."""
    test_eltwise_binary_broadcast_quasar(
        formats,
        dest_acc,
        mathop,
        broadcast_type,
        math_fidelity,
        dest_sync,
        unpack_to_dest,
        tile_dimensions,
        input_dimensions,
        acc_to_dest,
        run_types,
        loop_factor,
    )


@pytest.mark.quasar
@parametrize(
    formats=[InputOutputFormat(DataFormat.Float32, DataFormat.Float32)],
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    mathop=[MathOperation.Elwmul, MathOperation.Elwadd],
    broadcast_type=BROADCAST_TYPES,
    math_fidelity=lambda formats, mathop: [
        fidelity
        for fidelity in binary_broadcast_math_fidelities(formats, mathop)
        if fidelity in (MathFidelity.LoFi, MathFidelity.HiFi3)
    ],
    tile_dimensions=lambda formats, broadcast_type: binary_broadcast_tile_dimensions(
        formats, broadcast_type, is_perf=False
    ),
    input_dimensions=runtime(
        lambda dest_acc, tile_dimensions: binary_broadcast_input_dimensions(
            dest_acc, DestSync.Half, tile_dimensions, is_perf=False
        )[:MATH_TILE_SHAPE_INPUT_DIMS]
    ),
    acc_to_dest=lambda input_dimensions, tile_dimensions: binary_broadcast_acc_to_dest_modes(
        input_dimensions, tile_dimensions
    ),
)
def test_eltwise_binary_broadcast_math_tile_shape_quasar(
    formats,
    dest_acc,
    mathop,
    broadcast_type,
    math_fidelity,
    tile_dimensions,
    input_dimensions,
    acc_to_dest,
):
    """The functional test with the math thread's tile shape built in at compile time, as the perf builds do, checked against the same golden."""
    test_eltwise_binary_broadcast_quasar(
        formats,
        dest_acc,
        mathop,
        broadcast_type,
        math_fidelity,
        dest_sync=DestSync.Half,
        unpack_to_dest=False,
        tile_dimensions=tile_dimensions,
        input_dimensions=input_dimensions,
        acc_to_dest=acc_to_dest,
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=1,
        compile_time_math_shape=True,
    )


@pytest.mark.quasar
@parametrize(
    formats=[InputOutputFormat(DataFormat.Float16, DataFormat.Float16)],
    dest_acc=[DestAccumulation.No],
    mathop=[MathOperation.Elwmul],
    broadcast_type=[BroadcastType.Column],
    math_fidelity=[MathFidelity.HiFi3, MathFidelity.HiFi4],
    dest_sync=[DestSync.Half],
    unpack_to_dest=[False],
    tile_dimensions=lambda formats, broadcast_type: [
        tile_dims
        for tile_dims in binary_broadcast_tile_dimensions(
            formats, broadcast_type, is_perf=False
        )
        if tuple(tile_dims) in ((1, 32), (2, 32), (4, 32), (8, 32), (32, 32))
    ],
    input_dimensions=runtime(
        lambda dest_acc, dest_sync, tile_dimensions: binary_broadcast_input_dimensions(
            dest_acc, dest_sync, tile_dimensions, is_perf=False
        )
    ),
    acc_to_dest=lambda input_dimensions, tile_dimensions: binary_broadcast_acc_to_dest_modes(
        input_dimensions, tile_dimensions
    ),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_eltwise_binary_broadcast_float16_dest16_quasar(
    formats,
    dest_acc,
    mathop,
    broadcast_type,
    math_fidelity,
    dest_sync,
    unpack_to_dest,
    tile_dimensions,
    input_dimensions,
    acc_to_dest,
    run_types,
    loop_factor,
):
    """HiFi3 and HiFi4 column multiplies with Float16 sources and a 16-bit Dest, on the two-face tiles that run one face row per pass and on the four-face tile, with both accumulation modes and several successive tiles."""
    test_eltwise_binary_broadcast_quasar(
        formats,
        dest_acc,
        mathop,
        broadcast_type,
        math_fidelity,
        dest_sync,
        unpack_to_dest,
        tile_dimensions,
        input_dimensions,
        acc_to_dest,
        run_types,
        loop_factor,
    )
