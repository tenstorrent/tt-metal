# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    DataCopySpec,
    get_golden,
)
from helpers.llk_params import (
    BroadcastType,
    DataCopyType,
    DestAccumulation,
    PerfRunType,
    UnpackerEngine,
    format_dict,
)
from helpers.param_config import (
    BlocksCalculationAlgorithm,
    generate_perf_input_dimensions,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
    quasar_dest_sync_modes,
    quasar_mx_smoke,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    generate_stimuli,
    signed_cancelling_operands,
)
from helpers.test_config import (
    BootMode,
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    ACC_TO_DEST,
    BROADCAST_TYPE,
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
    FACE_C_DIM,
    SUPPORTED_TILE_SIZES,
    get_tile_params,
    is_mx_unsupported_tile_dims,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor

UNARY_BROADCAST_INPUT_TILES = 16


def unary_broadcast_tile_dimensions(formats, unpack_to_dest, broadcast_type):
    """Tile shapes to sweep. COL supports only 32x32; the LLK asserts it."""
    if broadcast_type == BroadcastType.Column:
        return [[32, 32]]
    return [
        list(dims)
        for dims in SUPPORTED_TILE_SIZES
        if not is_mx_unsupported_tile_dims(
            formats.input_format, formats.output_format, dims
        )
    ]


def perf_unary_broadcast_input_dimensions(dest_acc, dest_sync, tile_dimensions):
    """The tall Dest-full matrix, as in Blackhole's perf_bcast.py, so both measure the same tile count."""
    return generate_perf_input_dimensions(
        dest_acc, dest_sync, construct_tile_shape(tuple(tile_dimensions))
    )[:1]


def unary_broadcast_input_dimensions(dest_acc, dest_sync, tile_dimensions):
    """A 16-tile matrix that spans several Dest blocks, plus the perf geometry, so the shared
    kernel is golden-checked at the shape perf_unary_broadcast_quasar.py measures."""
    tile_rows, tile_cols = tile_dimensions
    dimensions = [[UNARY_BROADCAST_INPUT_TILES * tile_rows, tile_cols]]
    for perf_dimensions in perf_unary_broadcast_input_dimensions(
        dest_acc, dest_sync, tile_dimensions
    ):
        if perf_dimensions not in dimensions:
            dimensions.append(perf_dimensions)
    return dimensions


_FLOAT32_WIDE_RANGE = 10_000.0


def _wide_range_spec(fmt: DataFormat):
    """Return a ``StimuliSpec`` with a wider-than-default range for 32-bit formats.

    The exact bounds are arbitrary but chosen to stress-test with a broader
    range of values than the generator defaults provide.  UInt16 is pinned to its
    full range: it rides the Int16 container, so 0x8000 and above are the values a
    signed path could corrupt.  The default reaches them too, but only because it
    clamps an int32-sized range to 16 bits.  Other non-32-bit formats return
    ``None`` so the generator falls back to its own defaults.
    """
    if fmt == DataFormat.UInt16:
        return StimuliSpec.uniform(low=0, high=65535)
    if not fmt.is_32_bit():
        return None
    if fmt.is_integer():
        hi = float(torch.iinfo(format_dict[fmt]).max) * 0.9
    else:
        hi = _FLOAT32_WIDE_RANGE
    return StimuliSpec.uniform(low=-hi, high=hi)


UNARY_BROADCAST_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
        DataFormat.Int32,
        # Quasar has no UInt16 encoding in the unpacker, register files or packer, so UInt16
        # rides the Int16 path end to end. UInt32 is not a Quasar DataFormat.
        DataFormat.UInt16,
    ],
    same=True,  # input_fmt != output_fmt not tested, ISSUE: #47560
    # This test only runs input_fmt == output_fmt, so its MX pair carries both the
    # unpack decode and the pack encode.
) + quasar_mx_smoke(DataFormat.MxFp4, DataFormat.MxFp4)

BROADCAST_TYPES = [
    BroadcastType.Scalar,
    BroadcastType.Column,
    BroadcastType.Row,
]


def get_valid_dest_acc_unary_broadcast(formats):
    """Valid dest accumulation modes for unary broadcast."""
    if formats.input_format.is_32_bit():
        return [DestAccumulation.Yes]
    if formats.input_format == DataFormat.UInt16:
        # Its Int16 container cannot reach a 32-bit Dest through the FPU path.
        return [DestAccumulation.No]
    return [
        DestAccumulation.No,
        DestAccumulation.Yes,
    ]


def get_valid_unpack_to_dest_unary_broadcast(formats, dest_acc):
    """Valid unpack-to-dest routes: 32-bit input always unpacks to Dest and 16-bit inputs
    unpack to Dest only into a 16-bit Dest (UNP_DEST does not widen), next to its SrcB route.
    """
    if formats.input_format.is_32_bit():
        return [True]
    if formats.input_format == DataFormat.Float16_b and dest_acc == DestAccumulation.No:
        return [False, True]
    return [False]


@pytest.mark.quasar
@parametrize(
    formats=UNARY_BROADCAST_FORMATS,
    dest_acc=lambda formats: get_valid_dest_acc_unary_broadcast(formats),
    unpack_to_dest=get_valid_unpack_to_dest_unary_broadcast,
    broadcast_type=BROADCAST_TYPES,
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    tile_dimensions=runtime(unary_broadcast_tile_dimensions),
    input_dimensions=runtime(unary_broadcast_input_dimensions),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_unary_broadcast_quasar(
    formats,
    dest_acc,
    unpack_to_dest,
    broadcast_type,
    dest_sync,
    tile_dimensions,
    input_dimensions,
    run_types,
    loop_factor,
    boot_mode=BootMode.DEFAULT,
    *,
    is_perf=False,
    perf_report=None,
    acc_to_dest=None,
):
    """Unary broadcast of B, or with acc_to_dest set, a plain broadcast pass of A followed by an acc_to_dest
    broadcast pass of B (sources/quasar/eltwise_unary_broadcast_acc_to_dest_quasar_test.cpp).
    """
    tile_rows, tile_cols = tile_dimensions
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(
        [tile_rows, tile_cols]
    )
    num_faces = num_faces_r_dim * num_faces_c_dim

    rows, cols = input_dimensions
    num_elements = rows * cols
    tile_cnt = (rows // tile_rows) * (cols // tile_cols)

    output_num_blocks, output_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        input_dimensions,
        tile_dimensions,
        BlocksCalculationAlgorithm.Standard,
    )

    spec = _wide_range_spec(formats.input_format)
    src_A, _, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
        tile_dimensions=tile_dimensions,
    )
    if acc_to_dest is not None:
        src_A, src_B = signed_cancelling_operands(src_A, src_B)

    # What the StimuliConfig below writes to L1: the tensors, unless the golden
    # has already packed them.
    stimuli_A, stimuli_B = src_A, src_B
    # Bound either way, so a run mode that reaches the comparison without a
    # golden fails on the assert instead of a NameError.
    golden_tensor = None
    if not is_perf:
        skip_if_direct_golden_unsupported("the heavyweight datacopy golden")
    if not is_perf and should_compute_direct_golden():
        # The kernel reads B through SrcB, or with acc_to_dest seeds Dest
        # from A first.
        golden = get_golden(
            DataCopySpec(
                DataCopyType.B2D,
                unpack_to_dest=unpack_to_dest,
                broadcast=broadcast_type,
                acc_to_dest=acc_to_dest,
            ),
            QUASAR,
        )
        stimuli_A, stimuli_B = golden.pack_stimuli(
            [src_A, src_B],
            formats.input_format,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
        )
        # The golden derives Dest from the input format. That matches the
        # harness, which only labels a UInt16 Dest Int16 because Quasar has no
        # UInt16 encoding.
        golden_tensor = golden.run(
            [stimuli_B] if acc_to_dest is None else [stimuli_A, stimuli_B],
            formats.input_format,
            formats.output_format,
            dest_acc=(dest_acc == DestAccumulation.Yes),
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            num_faces_r_dim=num_faces_r_dim,
        )

    if acc_to_dest is None:
        stimuli_A = stimuli_B

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    unpacker_sel = UnpackerEngine.UnpA if unpack_to_dest else UnpackerEngine.UnpB

    templates = [
        LOOP_FACTOR(loop_factor),
        UNPACKER_ENGINE_SEL(unpacker_sel),
        BROADCAST_TYPE(broadcast_type),
        DEST_SYNC(dest_sync),
    ]
    if acc_to_dest is not None:
        templates.append(ACC_TO_DEST(acc_to_dest))

    test_config_kwargs = {
        "test_name": (
            "sources/quasar/eltwise_unary_broadcast_quasar_test.cpp"
            if acc_to_dest is None
            else "sources/quasar/eltwise_unary_broadcast_acc_to_dest_quasar_test.cpp"
        ),
        "formats": formats,
        "templates": templates,
        "runtimes": [
            generate_input_dim(
                input_dimensions, input_dimensions, tile_dimensions=tile_dimensions
            ),
            TILE_COUNT(tile_cnt),
            NUM_FACES(num_faces),
            NUM_TILES_IN_BLOCK(
                output_tiles_in_block,
                input_num_tiles_in_block=output_tiles_in_block,
                output_num_tiles_in_block=output_tiles_in_block,
            ),
            NUM_BLOCKS(
                output_num_blocks,
                input_num_blocks=output_num_blocks,
                output_num_blocks=output_num_blocks,
            ),
            TEST_FACE_DIMS(face_r_dim=face_r_dim, face_c_dim=FACE_C_DIM),
            NUM_FACES_R_DIM(num_faces_r_dim),
            NUM_FACES_C_DIM(num_faces_c_dim),
        ],
        "variant_stimuli": StimuliConfig(
            stimuli_A,
            formats.input_format,
            stimuli_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=tile_cnt,
            tile_count_res=tile_cnt,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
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

    # acc_to_dest: the Float16_b sum rounds once (1 step); the non-accumulating control copies exactly.
    max_ulp = None if acc_to_dest is None else (1 if acc_to_dest else 0)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format, max_ulp=max_ulp
    ), "Result tensor and golden tensor do not match"


# acc_to_dest broadcasts through ELWADD with dest accumulation; 32-bit inputs unpack straight to Dest instead.
UNARY_BROADCAST_ACC_FORMATS = input_output_formats([DataFormat.Float16_b], same=True)
UNARY_BROADCAST_ACC_INPUT_TILES = 8


@pytest.mark.quasar
@parametrize(
    formats=UNARY_BROADCAST_ACC_FORMATS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    unpack_to_dest=[False],  # the accumulate path never unpacks to dest
    broadcast_type=BROADCAST_TYPES,
    acc_to_dest=[False, True],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    tile_dimensions=runtime(unary_broadcast_tile_dimensions),
)
def test_unary_broadcast_acc_to_dest_quasar(
    formats,
    dest_acc,
    unpack_to_dest,
    broadcast_type,
    acc_to_dest,
    dest_sync,
    tile_dimensions,
):
    """Seed Dest with a plain broadcast of A, then broadcast B with acc_to_dest.

    Accumulating gives bcast(A) + bcast(B); acc_to_dest=False is the matched overwrite control, bcast(B).
    Both operands carry signed and exactly cancelling lanes.
    """
    tile_rows, tile_cols = tile_dimensions
    test_unary_broadcast_quasar(
        formats,
        dest_acc,
        unpack_to_dest,
        broadcast_type,
        dest_sync,
        tile_dimensions,
        [UNARY_BROADCAST_ACC_INPUT_TILES * tile_rows, tile_cols],
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=1,
        acc_to_dest=acc_to_dest,
    )
