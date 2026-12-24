# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import functools
from dataclasses import dataclass
from enum import Enum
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
    PackerReluType,
    PerfRunType,
)
from helpers.param_config import (
    flat_axes,
    generate_perf_input_dimensions,
    generate_reduced_input_dimensions,
    generate_unary_input_dimensions,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    quasar_dest_sync_modes,
    select_perf_tile_sizes,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import StimuliMode, TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    RELU_CONFIG,
    RELU_TYPE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    TemplateParameter,
    generate_input_dim,
)
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    FACE_C_DIM,
    MX_SUPPORTED_TILE_SIZES,
    SUPPORTED_TILE_SIZES,
    is_mx_unsupported_tile_dims,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor
from ttexalens.tt_exalens_lib import read_from_device, write_to_device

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
# Float16_b widens to Float32 through a 32-bit Dest only; a 16-bit Dest cannot feed a 32-bit pack.
_PACK_UNTILIZE_FLOAT32_FORMATS = [
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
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
# Narrow rows pack only the first face column of each tile. 32x32 is the production shape (ttnn transpose packs
# one face per output row); 2x32 covers the tiny-tile strided path.
NARROW_ROW_TILE_SIZES = [
    (32, 32),
    (2, 32),
]


@dataclass
class NARROW_ROW(TemplateParameter):
    """Pack only the first face column of each tile: FACE_C_DIM datums per tile in each output row."""

    narrow_row: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool NARROW_ROW = {str(self.narrow_row).lower()};"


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


# (rows, columns) in tiles of rows wider than one Dest section, which the kernel untilizes in
# column blocks: 16 columns split into equal blocks that fill a section, and 9 columns into blocks
# of 3 that do not, over two tile rows so the row and column L1 offsets combine.
WIDE_ROW_TILE_COUNTS = ((1, 16), (2, 9))
# The wide row the perf sweep times, two Dest sections or more per row.
PERF_WIDE_ROW_TILE_COUNT = (1, 16)
# Tiles per side of the block the perf sweep times.
PACK_UNTILIZE_BLOCK_TILES = 2


def pack_untilize_block_ct_dim(full_ct_dim, dest_acc, dest_sync):
    """Largest block that divides the row and fits one Dest section (the LLK packs a block from one section)."""
    max_block_ct_dim = max_dest_tiles(dest_acc, dest_sync)
    return max(
        block_ct_dim
        for block_ct_dim in range(1, min(full_ct_dim, max_block_ct_dim) + 1)
        if full_ct_dim % block_ct_dim == 0
    )


def pack_untilize_block_dimensions(tile_shape):
    return [
        PACK_UNTILIZE_BLOCK_TILES * tile_shape.total_row_dim(),
        PACK_UNTILIZE_BLOCK_TILES * tile_shape.total_col_dim(),
    ]


def wide_row_input_dimensions(dest_acc, dest_sync, tile_shape, tile_counts):
    """Input dimensions for the tile counts whose row does not fit one Dest section."""
    return [
        [rows * tile_shape.total_row_dim(), columns * tile_shape.total_col_dim()]
        for rows, columns in tile_counts
        if columns > max_dest_tiles(dest_acc, dest_sync)
    ]


def pack_untilize_perf_input_dimensions(dest_acc, dest_sync, tile_shape):
    # Besides the dest-full row and column, time the 2x2-tile block models untilize, and a row
    # wider than Dest. The functional sweep runs both (generate_unary_input_dimensions /
    # pack_untilize_reduced_input_dimensions and WIDE_ROW_TILE_COUNTS).
    return (
        generate_perf_input_dimensions(
            dest_acc, dest_sync, tile_shape, use_largest_fallback=True
        )
        + [pack_untilize_block_dimensions(tile_shape)]
        + wide_row_input_dimensions(
            dest_acc, dest_sync, tile_shape, (PERF_WIDE_ROW_TILE_COUNT,)
        )
    )


def pack_untilize_reduced_input_dimensions(dest_acc, dest_sync, tile_shape):
    # The perf sweep times the 2x2-tile block and a wide row, so the reduced sweep checks them too.
    dimensions = generate_reduced_input_dimensions(
        dest_acc, dest_sync=dest_sync, tile_shape=tile_shape
    )
    timed = [pack_untilize_block_dimensions(tile_shape)] + wide_row_input_dimensions(
        dest_acc, dest_sync, tile_shape, (PERF_WIDE_ROW_TILE_COUNT,)
    )
    return dimensions + [dims for dims in timed if dims not in dimensions]


def generate_pack_untilize_combinations(
    formats_list: List[FormatConfig],
    *,
    is_perf=False,
    narrow_row=False,
):
    """
    Generate pack_untilize combinations.

    Args:
        formats_list: List of input-output format pairs
        is_perf: Restrict combinations to performance-test dimensions, tile
            sizes, and destination synchronization modes.
        narrow_row: Narrow-row tile sizes; the functional sweep is one tile plus the
            perf dimensions of each Dest sync mode instead of every unary dimension.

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

        # Narrow rows use PACR_STRIDE, which cannot pack MX.
        if narrow_row and out_fmt.is_mx_format():
            continue

        for dest_acc in get_dest_acc_modes(in_fmt):
            # A 16-bit Dest cannot feed a 32-bit output: pack_in stays narrow and the packer has
            # no narrow-to-32-bit conversion, so data_format_inference refuses the pair outright.
            if not is_valid_quasar_dest_mode_conversion(in_fmt, out_fmt, dest_acc):
                continue
            for dest_sync in dest_sync_modes:
                functional_tile_sizes = (
                    NARROW_ROW_TILE_SIZES if narrow_row else SUPPORTED_TILE_SIZES
                )
                tile_sizes = (
                    select_perf_tile_sizes(functional_tile_sizes)
                    if is_perf
                    else functional_tile_sizes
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
                    perf_dimensions = pack_untilize_perf_input_dimensions(
                        dest_acc, dest_sync, tile_shape
                    )
                    if is_perf:
                        dimensions_list = perf_dimensions
                    elif narrow_row:
                        one_tile = [
                            tile_shape.total_row_dim(),
                            tile_shape.total_col_dim(),
                        ]
                        dimensions_list = [one_tile] + perf_dimensions
                    elif reduced:
                        dimensions_list = pack_untilize_reduced_input_dimensions(
                            dest_acc, dest_sync, tile_shape
                        )
                    else:
                        dimensions_list = generate_unary_input_dimensions(
                            dest_acc, dest_sync=dest_sync, tile_shape=tile_shape
                        ) + wide_row_input_dimensions(
                            dest_acc, dest_sync, tile_shape, WIDE_ROW_TILE_COUNTS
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
# Widening Float16_b to Float32 is lossless, so it compares exactly: the Float32 tolerance would also pass a
# Dest or packer that drops low mantissa bits.
EXACT_CONVERSION_PAIRS = {(DataFormat.Float16_b, DataFormat.Float32)}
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
NARROW_ROW_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Int8, DataFormat.Int8),
]
NARROW_ROW_COMBINATIONS = generate_pack_untilize_combinations(
    NARROW_ROW_FORMATS, narrow_row=True
)
# Int8 is left out of the perf sweep: the narrow-row packer loop is the same for every 16-datum row format.
PERF_NARROW_ROW_COMBINATIONS = generate_pack_untilize_combinations(
    NARROW_ROW_FORMATS[:2], is_perf=True, narrow_row=True
)


# Sentinel byte the narrow-row result region is filled with before the run; clear_result_buffer's default, which the
# --bit-exact-runs re-runs also use.
NARROW_ROW_RESULT_SENTINEL = 0xA5
# Output rows of guard past the result region. A pack that runs past the narrow output by up to one face row can land
# there instead of in the result region: with one row of 2x32 tiles the narrow output is two rows, the region four,
# and the next 4-row group starts at row four.
NARROW_ROW_GUARD_ROWS = 16


class NarrowRowStimuli(StimuliConfig):
    """StimuliConfig that fills the result region and a guard past it with a sentinel once the inputs are written.

    The result region is sized for full tiles and a narrow row writes only its first part, so everything from the end
    of the narrow output to the end of the guard must still hold the sentinel after the run.
    """

    def __init__(self, *args, guard_bytes: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.guard_bytes = guard_bytes

    @property
    def checked_num_bytes(self) -> int:
        return self.result_buffer_num_bytes + self.guard_bytes

    def write(self, location: str = "0,0"):
        super().write(location)
        write_to_device(
            location,
            self.buf_res_addr,
            bytes([NARROW_ROW_RESULT_SENTINEL]) * self.checked_num_bytes,
        )

    def read_past(self, location: str, num_bytes: int) -> bytes:
        """L1 bytes from num_bytes into the result region to the end of the guard."""
        return read_from_device(
            location,
            self.buf_res_addr + num_bytes,
            num_bytes=self.checked_num_bytes - num_bytes,
        )


def narrow_row_golden(untilized, input_dimensions, tile_dimensions):
    """Keep the first face column of every tile in each untilized row."""
    rows, columns = input_dimensions
    tile_columns = tile_dimensions[1]
    return untilized.reshape(rows, columns // tile_columns, tile_columns)[
        :, :, :FACE_C_DIM
    ].flatten()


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
    narrow_row=False,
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
        if narrow_row:
            golden_tensor = narrow_row_golden(
                golden_tensor, input_dimensions, tile_dimensions
            )

    num_faces = tile_shape.total_num_faces()
    full_ct_dim = input_dimensions[1] // tile_dimensions[1]

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    stimuli_cls = StimuliConfig
    if narrow_row:
        output_row_bytes = formats.output_format.num_bytes_per_tile(
            full_ct_dim * FACE_C_DIM
        )
        stimuli_cls = functools.partial(
            NarrowRowStimuli, guard_bytes=NARROW_ROW_GUARD_ROWS * output_row_bytes
        )

    test_config_kwargs = {
        "test_name": "sources/quasar/pack_untilize_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                block_ct_dim=block_ct_dim
                or pack_untilize_block_ct_dim(full_ct_dim, dest_acc, dest_sync),
                tile_dimensions=tile_dimensions,
            ),
            DEST_SYNC(dest_sync),
            UNPACKER_ENGINE_SEL(),
            NARROW_ROW(narrow_row),
        ],
        "runtimes": [
            TEST_FACE_DIMS(tile_shape.face_r_dim),
            NUM_FACES(num_faces),
            TILE_COUNT(tile_cnt_A),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
        ],
        "variant_stimuli": stimuli_cls(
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
    if narrow_row:
        # The result buffer is sized for full tiles; a narrow row writes only its first len(golden) datums,
        # and the rest of the buffer and the guard past it must keep the sentinel NarrowRowStimuli wrote.
        res_from_L1 = res_from_L1[: len(golden_tensor)]
        narrow_bytes = formats.output_format.num_bytes_per_tile(len(golden_tensor))
        past_narrow = configuration.variant_stimuli.read_past(
            TestConfig.TENSIX_LOCATION, narrow_bytes
        )
        overwritten = [
            offset
            for offset, byte in enumerate(past_narrow, start=narrow_bytes)
            if byte != NARROW_ROW_RESULT_SENTINEL
        ]
        assert not overwritten, (
            f"narrow row wrote {len(overwritten)} of the {len(past_narrow)} bytes past its "
            f"{narrow_bytes}-byte output, first at result byte {overwritten[0]}"
        )

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    exact = (
        formats.input_format,
        formats.output_format,
    ) in EXACT_CONVERSION_PAIRS
    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        tile_shape=tile_shape,
        max_ulp=0 if exact else None,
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


class PackAfterMxUntilize(Enum):
    """The pack that follows an odd MX untilize, as (kernel, output format, tiles per row)."""

    WIDER_MX_UNTILIZE = ("pack_untilize_quasar_test", DataFormat.MxInt8, 2)
    PACK = ("pack_quasar_test", DataFormat.Float16_b, 4)
    # Last, because its failure is a packer hang that the cases after it would inherit
    UNTILIZE = ("pack_untilize_quasar_test", DataFormat.Float16_b, 1)


def _one_row_pack_config(kernel, output_format, tiles):
    """A Float16_b input packed as one row of 32x32 tiles, and what L1 must hold after it."""
    formats = InputOutputFormat(DataFormat.Float16_b, output_format)
    tile_shape = construct_tile_shape((32, 32))
    input_dimensions = [32, 32 * tiles]
    src_A, tile_cnt, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=StimuliSpec.sequential(),
        spec_B=StimuliSpec.sequential(),
    )
    templates = [LOOP_FACTOR(1), DEST_SYNC(DestSync.Half)]
    runtimes = [
        TEST_FACE_DIMS(tile_shape.face_r_dim),
        NUM_FACES(tile_shape.total_num_faces()),
        TILE_COUNT(tile_cnt),
        NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
        NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
    ]
    input_dim = generate_input_dim(input_dimensions, input_dimensions)
    if kernel == "pack_quasar_test":
        golden = src_A
        templates.append(RELU_TYPE(PackerReluType.NoRelu))
        runtimes += [
            NUM_BLOCKS(1),
            NUM_TILES_IN_BLOCK(tile_cnt),
            RELU_CONFIG(0),
            input_dim,
        ]
    else:
        golden = get_golden_generator(UntilizeGolden)(
            src_A,
            output_format,
            input_dimensions,
            input_format=formats.input_format,
        )
        templates += [input_dim, UNPACKER_ENGINE_SEL(), NARROW_ROW()]
    config = create_test_or_perf_config(
        is_perf=False,
        run_types=[PerfRunType.L1_TO_L1],
        test_config_kwargs={
            "test_name": f"sources/quasar/{kernel}.cpp",
            "formats": formats,
            "templates": templates,
            "runtimes": runtimes,
            "variant_stimuli": StimuliConfig(
                src_A,
                formats.input_format,
                src_B,
                formats.input_format,
                output_format,
                tile_count_A=tile_cnt,
                tile_count_B=tile_cnt,
                tile_count_res=tile_cnt,
            ),
            "unpack_to_dest": False,
            "dest_acc": DestAccumulation.No,
        },
    )
    return config, golden


@pytest.mark.quasar
@pytest.mark.parametrize("following", list(PackAfterMxUntilize))
def test_pack_after_odd_mx_untilize_quasar(following, monkeypatch):
    """An MX untilize of an odd number of tiles must not affect the pack that runs after it.

    The packer state it could leave behind lasts across kernels and flips with every odd MX
    untilize, so the pair runs twice to cover both states an earlier test could have left.
    """
    if TestConfig.STIMULI_MODE != StimuliMode.INLINE:
        # The stimuli cache keys on the pytest node id, one slot per test
        pytest.skip("this test cannot use the stimuli cache")
    mx_untilize, _ = _one_row_pack_config(
        "pack_untilize_quasar_test", DataFormat.MxInt8, 1
    )
    following_pack, golden = _one_row_pack_config(*following.value)
    # Build every ELF first: under --compile-producer each run skips once it has built its own
    mx_untilize.prepare()
    following_pack.prepare()

    output_format = following_pack.variant_stimuli.stimuli_res_format
    for _ in range(2):
        with monkeypatch.context() as patch:
            # Each bit-exactness rerun untilizes the odd tile again, and an even count hides the bug
            patch.setattr(TestConfig, "BIT_EXACT_RUNS", 1)
            mx_untilize.run()
        following_pack.variant_stimuli.clear_result_buffer(TestConfig.TENSIX_LOCATION)
        result = following_pack.run().result
        assert passed_test(
            golden, result_tensor(result, output_format, golden), output_format
        ), f"{following.name} is wrong after an odd MX untilize"


@pytest.mark.quasar
@parametrize(
    **flat_axes(PACK_UNTILIZE_FLAT_NAMES, NARROW_ROW_COMBINATIONS),
)
def test_pack_untilize_narrow_row_quasar(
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
        narrow_row=True,
    )


# Single-column blocks of a wider tensor: the 16x16 and 32x16 strided MOP folds its L1 row-group step into PACR_STRIDE
# only when 4 * FULL_CT_DIM is a power of two <= 128 (FULL_CT_DIM 2, 32 fold; 3 and 64 take the start/end-op path),
# and each block after the first packs at a nonzero tile column offset. Narrow rows never fold: they rerun the MOP per
# face row.
PACK_UNTILIZE_SINGLE_COLUMN_BLOCK_COMBINATIONS = [
    (
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        DestAccumulation.No,
        DestSync.Half,
        [2 * tile_dims[0], full_ct_dim * tile_dims[1]],
        tile_dims,
        narrow_row,
    )
    for tile_dims in [(16, 16), (32, 16)]
    for full_ct_dim in [2, 3, 32, 64]
    for narrow_row in [False, True]
]


@pytest.mark.quasar
@parametrize(
    **flat_axes(
        PACK_UNTILIZE_FLAT_NAMES + ("narrow_row",),
        PACK_UNTILIZE_SINGLE_COLUMN_BLOCK_COMBINATIONS,
    ),
)
def test_pack_untilize_single_column_blocks_quasar(
    formats, dest_acc, dest_sync, input_dimensions, tile_dimensions, narrow_row
):
    test_pack_untilize_quasar(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        tile_dimensions,
        [PerfRunType.L1_TO_L1],
        1,
        narrow_row=narrow_row,
        block_ct_dim=1,
    )
