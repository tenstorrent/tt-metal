# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from typing import List

import pytest
import torch
from helpers.constraints import is_valid_quasar_dest_mode_conversion
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat, FormatConfig, InputOutputFormat
from helpers.golden_generators import UntilizeGolden, get_golden_generator
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    PerfRunType,
)
from helpers.param_config import (
    flat_axes,
    generate_perf_input_dimensions,
    generate_reduced_input_dimensions,
    generate_unary_input_dimensions,
    input_output_formats,
    parametrize,
    quasar_dest_sync_modes,
    select_perf_tile_sizes,
)
from helpers.perf.blaze import compile_only
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    PACK_TILE_SHAPE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    generate_input_dim,
)
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    MX_SUPPORTED_TILE_SIZES,
    SUPPORTED_TILE_SIZES,
    is_mx_unsupported_tile_dims,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor

PACK_UNTILIZE_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Int8,
        DataFormat.Int16,
        DataFormat.Int32,
        DataFormat.MxFp4,
        DataFormat.MxInt8,
        DataFormat.MxInt4,
        DataFormat.MxInt2,
    ],
) + [InputOutputFormat(DataFormat.UInt16, DataFormat.UInt16)]
# Float32 unpacks straight to a 32-bit Dest, then packs untilized to Float32 or Float16_b.
_PACK_UNTILIZE_FLOAT32_FORMATS = [
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
]

# Full format and dimension sweep: the 32-column shapes with 1, 2 or a full tile of rows.
# Every other supported tile shape runs the reduced sweep below.
PACK_UNTILIZE_FULL_SWEEP_ROWS = (1, 2, DEFAULT_TILE_R_DIM)
PACK_UNTILIZE_FULL_SWEEP_TILE_SIZES = [
    (rows, cols)
    for rows, cols in SUPPORTED_TILE_SIZES
    if cols == DEFAULT_TILE_C_DIM and rows in PACK_UNTILIZE_FULL_SWEEP_ROWS
]

# Reduced sweep: one float, one narrow-integer and one Int8 to Int32 pair, Float32 (unpack to Dest,
# which runs on 16x16 only among these shapes, see MX_SUPPORTED_TILE_SIZES), Half dest sync, and
# the reduced input dimensions. The pairs are looked up in the format lists above, so a pair
# dropped from them fails at import.
_PACK_UNTILIZE_FORMATS_BY_PAIR = {
    (fmt.input_format, fmt.output_format): fmt
    for fmt in PACK_UNTILIZE_FORMATS + _PACK_UNTILIZE_FLOAT32_FORMATS
}
PACK_UNTILIZE_REDUCED_SWEEP_FORMATS = [
    _PACK_UNTILIZE_FORMATS_BY_PAIR[pair]
    for pair in (
        (DataFormat.Float16_b, DataFormat.Float16_b),
        (DataFormat.Int8, DataFormat.Int8),
        (DataFormat.Int8, DataFormat.Int32),
        (DataFormat.Float32, DataFormat.Float32),
    )
]

# Quasar has no UInt16 encoding: UInt16 rides the Int16 datapath (see infer_data_formats).
INT16_FORMATS = (DataFormat.Int16, DataFormat.UInt16)

# Largest magnitude a sign-magnitude Int8 holds. The packer clamps to +/- this.
INT8_SATURATION_BOUND = 127

# UInt16 values whose bit 15 is the SMAG16 sign bit: 0x8000 is -0 there, so a datapath that
# canonicalizes -0 or sign-extends would change them. Seeded at the start of every face.
UINT16_SIGN_BIT_SEEDS = (0x8000, 0x8001, 0xFFFF, 0x7FFF)


def uint16_full_range_face(size, dtype, generator):
    """Uniform over [0, 65535], with the bit-15 edge values seeded at the start of the face.

    The default ramp tops out below 0x8000 here, where UInt16 and Int16 pack the same bytes, so
    the UInt16 rows would only rerun the Int16 ones. This puts bit 15 in about half the data.
    """
    face = torch.randint(0, 1 << 16, (size,), generator=generator, dtype=torch.int32)
    face[: len(UINT16_SIGN_BIT_SEEDS)] = torch.tensor(
        UINT16_SIGN_BIT_SEEDS, dtype=torch.int32
    )
    return face.to(dtype)


def stimuli_spec_for(formats: FormatConfig) -> StimuliSpec:
    """Stimuli that stay distinct across the whole tile for this format pair.

    The default 1, 2, 3, ... ramp clamps at 127 for an Int8 endpoint, so every datum past the
    127th comes back equal and the comparison stops being able to see a misplaced row, face or
    tile. Sweep the signed 8-bit range at random instead, and overshoot it when the pack narrows
    so the saturation at both ends is exercised as well.
    """
    if formats.input_format == DataFormat.UInt16:
        return StimuliSpec(distribution=uint16_full_range_face)
    if DataFormat.Int8 not in (formats.input_format, formats.output_format):
        return StimuliSpec.sequential()
    narrowing = formats.input_format.is_32_bit()
    bound = float(INT8_SATURATION_BOUND) * (1.5 if narrowing else 1.0)
    return StimuliSpec.uniform(low=-bound, high=bound)


# Tiles per side of the block the perf sweep times.
PACK_UNTILIZE_BLOCK_TILES = 2


def pack_untilize_block_dimensions(tile_shape):
    return [
        PACK_UNTILIZE_BLOCK_TILES * tile_shape.total_row_dim(),
        PACK_UNTILIZE_BLOCK_TILES * tile_shape.total_col_dim(),
    ]


def pack_untilize_perf_input_dimensions(dest_acc, dest_sync, tile_shape):
    # Besides the dest-full row and column, time the 2x2-tile block models untilize.
    # The functional sweeps run it too: generate_unary_input_dimensions for the full-sweep shapes,
    # pack_untilize_reduced_input_dimensions for the others.
    return generate_perf_input_dimensions(
        dest_acc, dest_sync, tile_shape, use_largest_fallback=True
    ) + [pack_untilize_block_dimensions(tile_shape)]


def pack_untilize_reduced_input_dimensions(dest_acc, dest_sync, tile_shape):
    # The perf sweep times the 2x2-tile block, so the reduced functional sweep checks it too.
    dimensions = generate_reduced_input_dimensions(
        dest_acc, dest_sync=dest_sync, tile_shape=tile_shape
    )
    block = pack_untilize_block_dimensions(tile_shape)
    return dimensions if block in dimensions else dimensions + [block]


def generate_pack_untilize_combinations(
    formats_list: List[FormatConfig],
    *,
    is_perf=False,
):
    """
    Generate pack_untilize combinations.

    Args:
        formats_list: List of input-output format pairs
        is_perf: Restrict combinations to performance-test dimensions, tile
            sizes, and destination synchronization modes.

    Returns: List of (format, dest_acc, dest_sync, input_dimensions, tile_dimensions) tuples
    """

    def is_supported_format_conversion(in_fmt, out_fmt):
        # Skip if mixing integer and non-integer formats
        if in_fmt.is_integer() ^ out_fmt.is_integer():
            return False
        # A 16-bit integer input packs only to the same 16-bit integer format
        if (in_fmt in INT16_FORMATS or out_fmt in INT16_FORMATS) and in_fmt != out_fmt:
            return False
        return True

    def get_dest_acc_modes(in_fmt):
        # Int16 (and UInt16, which rides the Int16 datapath) requires 16bit mode dest register
        if in_fmt in INT16_FORMATS:
            return (DestAccumulation.No,)
        # Int32, Float32 (unpack_to_dest) requires 32bit mode dest register
        if in_fmt.is_32_bit():
            return (DestAccumulation.Yes,)
        return (DestAccumulation.No, DestAccumulation.Yes)

    dest_sync_modes = quasar_dest_sync_modes(is_perf=is_perf)
    combinations = []
    for fmt in formats_list:
        in_fmt, out_fmt = fmt.input_format, fmt.output_format

        if not is_supported_format_conversion(in_fmt, out_fmt):
            continue

        # MX as output format produces flaky results on Quasar.
        if out_fmt.is_mx_format():
            continue

        for dest_acc in get_dest_acc_modes(in_fmt):
            # A 16-bit Dest cannot feed a 32-bit output: pack_in stays narrow and the packer has
            # no narrow-to-32-bit conversion, so data_format_inference refuses the pair outright.
            if not is_valid_quasar_dest_mode_conversion(in_fmt, out_fmt, dest_acc):
                continue
            for dest_sync in dest_sync_modes:
                tile_sizes = (
                    select_perf_tile_sizes(SUPPORTED_TILE_SIZES)
                    if is_perf
                    else SUPPORTED_TILE_SIZES
                )
                for tile_dims in tile_sizes:
                    reduced = tile_dims not in PACK_UNTILIZE_FULL_SWEEP_TILE_SIZES
                    if reduced and (
                        fmt not in PACK_UNTILIZE_REDUCED_SWEEP_FORMATS
                        or dest_sync != DestSync.Half
                    ):
                        continue
                    if is_mx_unsupported_tile_dims(in_fmt, out_fmt, tile_dims):
                        continue
                    if (
                        unpacks_to_dest(in_fmt, dest_acc)
                        and tile_dims not in MX_SUPPORTED_TILE_SIZES
                    ):
                        continue
                    tile_shape = construct_tile_shape(tile_dims)
                    dimensions_list = (
                        pack_untilize_perf_input_dimensions(
                            dest_acc, dest_sync, tile_shape
                        )
                        if is_perf
                        else (
                            pack_untilize_reduced_input_dimensions
                            if reduced
                            else generate_unary_input_dimensions
                        )(dest_acc, dest_sync=dest_sync, tile_shape=tile_shape)
                    )
                    for dimensions in dimensions_list:
                        combinations.append(
                            (
                                fmt,
                                dest_acc,
                                dest_sync,
                                dimensions,
                                tile_dims,
                            )
                        )

    return combinations


# Column names of the tuples ``generate_pack_untilize_combinations`` returns.
PACK_UNTILIZE_FLAT_NAMES = (
    "formats",
    "dest_acc",
    "dest_sync",
    "input_dimensions",
    "tile_dimensions",
)
ALL_PACK_UNTILIZE_COMBINATIONS = generate_pack_untilize_combinations(
    PACK_UNTILIZE_FORMATS
)
# Output L1 tile index of the last row of tiles (8 * 256 = 2048) exceeds the 11-bit Dst Z counter range,
# which takes the UNTILIZE_DST_ADDR_OFFSET fallback in _llk_pack_untilize_ for 32x32 tiles.
PACK_UNTILIZE_LARGE_L1_OFFSET_COMBINATIONS = [
    combination
    for combination in generate_pack_untilize_combinations(PACK_UNTILIZE_FORMATS)
    if combination[0].input_format == DataFormat.Float16_b
    and combination[0].output_format == DataFormat.Float16_b
    and combination[1] == DestAccumulation.No
    and combination[2] == DestSync.Half
    and combination[4] == (32, 32)
][:1]
ALL_PACK_UNTILIZE_COMBINATIONS += [
    (fmt, dest_acc, dest_sync, [288, 256], tile_dims)
    for fmt, dest_acc, dest_sync, _, tile_dims in PACK_UNTILIZE_LARGE_L1_OFFSET_COMBINATIONS
]
PERF_PACK_UNTILIZE_COMBINATIONS = generate_pack_untilize_combinations(
    PACK_UNTILIZE_FORMATS,
    is_perf=True,
)
PERF_PACK_UNTILIZE_FLOAT32_COMBINATIONS = generate_pack_untilize_combinations(
    _PACK_UNTILIZE_FLOAT32_FORMATS, is_perf=True
)
PACK_UNTILIZE_FLOAT32_COMBINATIONS = generate_pack_untilize_combinations(
    _PACK_UNTILIZE_FLOAT32_FORMATS
)
# The perf sweep must stay inside the functional one, so every timed Float32 row is also checked.
PACK_UNTILIZE_FLOAT32_COMBINATIONS += [
    combination
    for combination in PERF_PACK_UNTILIZE_FLOAT32_COMBINATIONS
    if combination not in PACK_UNTILIZE_FLOAT32_COMBINATIONS
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(PACK_UNTILIZE_FLAT_NAMES, ALL_PACK_UNTILIZE_COMBINATIONS),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_pack_untilize_quasar(
    formats,
    dest_acc,
    dest_sync,
    input_dimensions,
    tile_dimensions,
    run_types,
    loop_factor,
    *,
    is_perf=False,
    perf_report=None,
    pack_shape_at_compile_time=False,
    block_ct_dim=None,
):
    tile_shape = construct_tile_shape(tile_dimensions)

    spec = stimuli_spec_for(formats)
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
        spec_A=spec,
        spec_B=spec,
    )

    generate_golden = get_golden_generator(UntilizeGolden)
    if not is_perf:
        golden_tensor = generate_golden(
            src_A,
            formats.output_format,
            input_dimensions,
            input_format=formats.input_format,
            tile_dimensions=tile_dimensions,
        )

    num_faces = tile_shape.total_num_faces()

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    templates = [
        LOOP_FACTOR(loop_factor),
        generate_input_dim(
            input_dimensions,
            input_dimensions,
            block_ct_dim=block_ct_dim,
            tile_dimensions=tile_dimensions,
        ),
        DEST_SYNC(dest_sync),
        UNPACKER_ENGINE_SEL(),
    ]
    if is_perf or pack_shape_at_compile_time:
        templates.append(
            compile_only(
                PACK_TILE_SHAPE(
                    tile_shape.face_r_dim,
                    tile_shape.face_c_dim,
                    tile_shape.num_faces_r_dim,
                    tile_shape.num_faces_c_dim,
                )
            )
        )

    test_config_kwargs = {
        "test_name": "sources/quasar/pack_untilize_quasar_test.cpp",
        "formats": formats,
        "templates": templates,
        "runtimes": [
            TEST_FACE_DIMS(tile_shape.face_r_dim),
            NUM_FACES(num_faces),
            TILE_COUNT(tile_cnt_A),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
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
        "unpack_to_dest": unpacks_to_dest(formats.input_format, dest_acc),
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
        tile_shape=tile_shape,
    ), "Assert against golden failed"


@pytest.mark.quasar
@parametrize(
    **flat_axes(PACK_UNTILIZE_FLAT_NAMES, PACK_UNTILIZE_FLOAT32_COMBINATIONS),
)
def test_pack_untilize_float32_quasar(
    formats, dest_acc, dest_sync, input_dimensions, tile_dimensions
):
    test_pack_untilize_quasar(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        tile_dimensions,
        [PerfRunType.L1_TO_L1],
        1,
    )


# The perf builds time the pack kernel with the tile shape compiled in; these rows check its results.
# One row per supported tile shape: the block of the Float16_b, 16-bit Dest, SyncHalf rows.
PACK_UNTILIZE_COMPILE_TIME_SHAPE_COMBINATIONS = [
    (
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        DestAccumulation.No,
        DestSync.Half,
        pack_untilize_block_dimensions(construct_tile_shape(tile_dims)),
        tile_dims,
    )
    for tile_dims in SUPPORTED_TILE_SIZES
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        PACK_UNTILIZE_FLAT_NAMES, PACK_UNTILIZE_COMPILE_TIME_SHAPE_COMBINATIONS
    ),
)
def test_pack_untilize_compile_time_shape_quasar(
    formats, dest_acc, dest_sync, input_dimensions, tile_dimensions
):
    test_pack_untilize_quasar(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        tile_dimensions,
        [PerfRunType.L1_TO_L1],
        loop_factor=1,
        pack_shape_at_compile_time=True,
    )


# Single-column blocks of a wider tensor: the 16x16 and 32x16 strided MOP folds its L1 row-group step into PACR_STRIDE
# only when 4 * FULL_CT_DIM is a power of two <= 128 (FULL_CT_DIM 2, 32 fold; 3 and 64 take the start/end-op path),
# and each block after the first packs at a nonzero tile column offset.
PACK_UNTILIZE_SINGLE_COLUMN_BLOCK_COMBINATIONS = [
    (
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        DestAccumulation.No,
        DestSync.Half,
        [2 * tile_dims[0], full_ct_dim * tile_dims[1]],
        tile_dims,
    )
    for tile_dims in [(16, 16), (32, 16)]
    for full_ct_dim in [2, 3, 32, 64]
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        PACK_UNTILIZE_FLAT_NAMES, PACK_UNTILIZE_SINGLE_COLUMN_BLOCK_COMBINATIONS
    ),
)
def test_pack_untilize_single_column_blocks_quasar(
    formats, dest_acc, dest_sync, input_dimensions, tile_dimensions
):
    test_pack_untilize_quasar(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        tile_dimensions,
        [PerfRunType.L1_TO_L1],
        loop_factor=1,
        block_ct_dim=1,
    )
