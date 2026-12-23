# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_wormhole
from fast_untilize_common import FAST_UNTILIZE_EXTENDED_CT_DIMS, FAST_UNTILIZE_RT_DIMS
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.data_format_inference import (
    effective_dest_acc,
    infer_data_formats,
    unpacks_to_dest,
)
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    UntilizeGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    PackUntilizeBenchmark,
    PerfRunType,
)
from helpers.param_config import (
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_FACES,
    PACK_UNTILIZE_BENCHMARK,
    TEST_FACE_DIMS,
    TILE_COUNT,
    TILE_DST_CT_OFFSET,
    generate_input_dim,
)
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor
from ttexalens.tt_exalens_lib import read_from_device, write_to_device

# Rows wider than one Dest section, as production untilizes them (up to 16 tiles), at
# the row counts fast untilize sweeps. Shared with perf_pack_untilize.py.
PACK_UNTILIZE_WIDE_RT_DIMS = FAST_UNTILIZE_RT_DIMS
PACK_UNTILIZE_WIDE_CT_DIMS = FAST_UNTILIZE_EXTENDED_CT_DIMS
# _llk_pack_untilize_init_ static_asserts block_ct_dim <= 8.
PACK_UNTILIZE_MAX_BLOCK_CT_DIM = 8
PACK_UNTILIZE_FULL_TILE = [32, 32]
# Pool (max_pool2d, avg_pool2d, grid_sample) untilizes 1-row-face tiles with two
# faces (1x32). 16x16 covers the one-face, full-face-height path. Pool's one-face
# 1x16 tile is not a harness tile size, so its 1-row one-face path stays uncovered.
# Shared with perf_pack_untilize.py.
PACK_UNTILIZE_TINY_TILE_DIMENSIONS = [[1, 32], [16, 16]]
PACK_UNTILIZE_TINY_FORMATS = (DataFormat.Float16_b, DataFormat.Float32)
# Tiny-tile rows x tiles per row: one tile, a few rows, and a full 8-tile block.
PACK_UNTILIZE_TINY_RT_DIMS = [1, 4]
PACK_UNTILIZE_TINY_CT_DIMS = [1, 2, 8]
PACK_UNTILIZE_INPUT_DIMENSIONS = [[64, 64], [32, 128], [128, 128], [32, 64]] + [
    [rt * 32, ct * 32]
    for rt in PACK_UNTILIZE_WIDE_RT_DIMS
    for ct in PACK_UNTILIZE_WIDE_CT_DIMS
]
# A tiny-tile pack that runs the full-tile face height writes up to 16 rows per tile
# row. The golden compare misses it: the next tile row overwrites the extra rows, and
# the last tile row's extra rows land past the result. The canary fills that many rows
# past the result and must survive the run.
PACK_UNTILIZE_GUARD_ROWS = 16
PACK_UNTILIZE_CANARY = bytes.fromhex("deadbeef")


class PackUntilizeGuardedStimuli(StimuliConfig):
    """Stimuli that also fill guard_bytes of L1 past the result with a canary."""

    def __init__(self, *args, guard_bytes: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.guard_bytes = guard_bytes

    @property
    def guard_addr(self) -> int:
        return self.buf_res_addr + self.result_buffer_num_bytes

    @property
    def canary(self) -> bytes:
        repeats = -(-self.guard_bytes // len(PACK_UNTILIZE_CANARY))
        return (PACK_UNTILIZE_CANARY * repeats)[: self.guard_bytes]

    def write(self, location: str = "0,0"):
        super().write(location)
        write_to_device(location, self.guard_addr, self.canary)

    def read_guard(self, location: str = "0,0") -> bytes:
        return read_from_device(location, self.guard_addr, num_bytes=self.guard_bytes)


def pack_untilize_tile_dimensions(formats):
    """Full tiles for every format; the pool tiny tiles for its float formats."""
    if (
        formats.input_format in PACK_UNTILIZE_TINY_FORMATS
        and formats.output_format in PACK_UNTILIZE_TINY_FORMATS
    ):
        if get_chip_architecture() == ChipArchitecture.WORMHOLE:
            # TODO: #60993, Wormhole packs one-face 16x16 tiles wrong.
            return [PACK_UNTILIZE_FULL_TILE, [1, 32]]
        return [PACK_UNTILIZE_FULL_TILE] + PACK_UNTILIZE_TINY_TILE_DIMENSIONS
    return [PACK_UNTILIZE_FULL_TILE]


def pack_untilize_input_dimensions(tile_dimensions):
    if tile_dimensions == PACK_UNTILIZE_FULL_TILE:
        return PACK_UNTILIZE_INPUT_DIMENSIONS
    tile_r_dim, tile_c_dim = tile_dimensions
    return [
        [rt * tile_r_dim, ct * tile_c_dim]
        for rt in PACK_UNTILIZE_TINY_RT_DIMS
        for ct in PACK_UNTILIZE_TINY_CT_DIMS
    ]


def pack_untilize_block_ct_dim(formats, dest_acc, full_ct_dim, dest_sync=DestSync.Half):
    """Largest block that divides the row and fits one Dest section at the Dest
    width the kernel runs with (the kernel static_asserts both)."""
    dest_acc = effective_dest_acc(formats.input_format, formats.output_format, dest_acc)
    cap = min(max_dest_tiles(dest_acc, dest_sync), PACK_UNTILIZE_MAX_BLOCK_CT_DIM)
    return max(d for d in range(1, min(full_ct_dim, cap) + 1) if full_ct_dim % d == 0)


@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
            DataFormat.Float32,  # Test Float32 with both 32bit mode dest (full precision) and 16bit mode dest (precision loss)
            DataFormat.Int32,
            DataFormat.Bfp8_b,
            DataFormat.Fp8_e4m3,
        ]  # Pack Untilize doesn't work for block float formats (Bfp8_b); we only include as input format in our test
    ),
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    tile_dimensions=pack_untilize_tile_dimensions,
    input_dimensions=pack_untilize_input_dimensions,
    # pack_untilize_block_ct_dim caps blocks at 8 tiles, so Full sync fits the kernel's
    # static_assert; test_pack_untilize_wide_blocks runs it with a 32-bit Dest.
    dest_sync=[DestSync.Half],
    tile_dst_ct_offset=[0],  # Non-zero offsets are tracked in #1449
)
def test_pack_untilize(
    formats,
    dest_acc,
    tile_dimensions,
    input_dimensions,
    dest_sync,
    tile_dst_ct_offset,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    block_ct_dim=None,
    compile_time_formats=False,
    benchmark=PackUntilizeBenchmark.Functional,
):
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    benchmark_is_perf = benchmark != PackUntilizeBenchmark.Functional
    if is_perf != benchmark_is_perf:
        raise ValueError(f"is_perf={is_perf} does not match benchmark={benchmark!r}")
    if not is_perf and loop_factor != 1:
        raise ValueError("Functional pack-untilize runs require loop_factor=1")
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    tile_shape = construct_tile_shape(tile_dimensions)
    num_faces = tile_shape.total_num_faces()
    tiny_tile = tile_dimensions != PACK_UNTILIZE_FULL_TILE
    full_ct_dim = input_dimensions[1] // tile_dimensions[1]
    if block_ct_dim is None:
        block_ct_dim = pack_untilize_block_ct_dim(
            formats, dest_acc, full_ct_dim, dest_sync
        )
    multi_block_row = block_ct_dim < full_ct_dim

    if TestConfig.WITH_COVERAGE and multi_block_row:
        pytest.skip(
            "Skipping multi-block rows in coverage mode, check issue: #1063 on TT-LLK repo"
        )

    if get_chip_architecture() != ChipArchitecture.BLACKHOLE and (
        formats.input_format == DataFormat.Fp8_e4m3
        or formats.output_format == DataFormat.Fp8_e4m3
    ):
        pytest.skip(
            "Pack Untilize does not support Fp8_e4m3 on non-Blackhole architectures"
        )

    if formats.output_format == DataFormat.Bfp8_b:
        pytest.skip("Pack Untilize does not support Bfp8_b format")

    if (formats.input_format == DataFormat.Int32) ^ (
        formats.output_format == DataFormat.Int32
    ):
        pytest.skip("Pack Untilize does not support mixing Int32 with other formats")

    data_formats = infer_data_formats(
        formats.input_format,
        formats.output_format,
        dest_acc,
        False,
    )

    # Handling a hardware limitation: cannot convert 8-bit exponent datums to Float16 without storing them as intermediate Float32 in dest register.
    # For wormhole architecture, gasket cannot perform this conversion and packer takes input Float32 (from dest register) converting to Float16_A.
    # For blackhole architecture, gasket is able to convert Float32 to Float16_A before packing (reduces work on packer).`
    if (
        formats.input_format == DataFormat.Float16
        and data_formats.pack_src.is_32_bit()
        and dest_acc == DestAccumulation.No
    ):
        pytest.skip(
            "Due to hardware limitation, cannot convert 8-bit exponent datums to Float16 without storing them as intermediate Float32 in dest register. Therefore using dest_acc=No is not supported in this case."
        )

    # TODO: Checkout issue #59140. Blackhole pads each block row slice to 64 B, so an
    # odd block of Fp8_e4m3 tiles zeroes the first tile of the next row.
    block_row_bytes = block_ct_dim * tile_dimensions[1] * formats.output_format.size
    if multi_block_row and block_row_bytes % 64 != 0:
        pytest.skip(
            "Blackhole pack_untilize overwrites the next row when a block's row slice is not a multiple of 64 B."
        )

    sfpu_false_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

    generate_golden = get_golden_generator(UntilizeGolden)

    golden_tensor = generate_golden(
        src_A,
        formats.output_format,
        input_dimensions,
        tile_dimensions=tile_dimensions,
    )

    functional_unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)

    # Full tiles already run the full face height, so only tiny tiles need the guard.
    check_guard = tiny_tile and not is_perf
    stimuli_cls, stimuli_kwargs = StimuliConfig, {}
    if check_guard:
        output_row_bytes = int(input_dimensions[1] * formats.output_format.size)
        stimuli_cls = PackUntilizeGuardedStimuli
        stimuli_kwargs = {"guard_bytes": PACK_UNTILIZE_GUARD_ROWS * output_row_bytes}

    test_config_kwargs = {
        "test_name": "sources/pack_untilize_test.cpp",
        "formats": formats,
        "templates": [
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                block_ct_dim,
                tile_dimensions=tile_dimensions,
            ),
            DEST_SYNC(dest_sync),
            TILE_DST_CT_OFFSET(tile_dst_ct_offset),
            PACK_UNTILIZE_BENCHMARK(benchmark),
            NUM_FACES(num_faces),
            # Compile time, like NUM_FACES: a runtime face_r_dim keeps the Wormhole
            # pack row loop from unrolling and slows the full-tile rows.
            TEST_FACE_DIMS(face_r_dim=tile_shape.face_r_dim),
            TILE_COUNT(tile_cnt_A),
            LOOP_FACTOR(loop_factor),
        ],
        "runtimes": [],
        "variant_stimuli": stimuli_cls(
            None if is_perf else src_A,
            formats.input_format,
            None if is_perf else src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            sfpu=False,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=tiny_tile,
            **stimuli_kwargs,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": (
            # Match perf_fast_untilize: its Float32 baseline unpacks through
            # SrcA and performs A2D datacopy instead of unpacking to Dest.
            False
            if benchmark == PackUntilizeBenchmark.FastUntilizeBaseline
            else functional_unpack_to_dest
        ),
        "compile_time_formats": compile_time_formats,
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

    if check_guard:
        stimuli = configuration.variant_stimuli
        guard = stimuli.read_guard(TestConfig.TENSIX_LOCATION)
        overwritten = [
            i for i, (a, b) in enumerate(zip(guard, stimuli.canary)) if a != b
        ]
        assert not overwritten, (
            f"Pack wrote past the result: {len(overwritten)} of {len(guard)} guard "
            f"bytes changed, first at result end + {overwritten[0]}"
        )

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


# Rows split into blocks of 6 and 8 tiles of 4-byte output datums (tt-llk#1405): Float32
# out of a 16-bit Dest in Half sync, and Float32 and Int32 out of a 32-bit Dest, which
# only reaches blocks this wide in Full sync. test_pack_untilize already runs Float16_b
# and Bfp8_b to Float32 at these dimensions; Float16 is not in its format sweep.
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Int32, DataFormat.Int32),
    ],
    dest_acc=lambda formats: [
        (
            DestAccumulation.Yes
            if formats.input_format in (DataFormat.Float32, DataFormat.Int32)
            else DestAccumulation.No
        )
    ],
    dest_sync=lambda dest_acc: [
        DestSync.Full if dest_acc == DestAccumulation.Yes else DestSync.Half
    ],
    input_dimensions=[[64, 384], [64, 512]],
)
def test_pack_untilize_wide_blocks(formats, dest_acc, dest_sync, input_dimensions):
    test_pack_untilize(
        formats,
        dest_acc,
        PACK_UNTILIZE_FULL_TILE,
        input_dimensions,
        dest_sync,
        0,
    )


# Two blocks per row of 4 and 5 tiles packing Float32 out of a 16-bit Dest (tt-llk#1405):
# blocks of 4 tiles failed intermittently before the packer was drained between rows for
# every block width. The block sizes are forced, as pack_untilize_block_ct_dim would
# pick 8 and 5 for these rows.
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float16, DataFormat.Float32),
        InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float32),
    ],
    dest_acc=[DestAccumulation.No],
    dest_sync=[DestSync.Half],
    input_dimensions=[[64, 256], [64, 320]],
    block_ct_dim=lambda input_dimensions: [input_dimensions[1] // 64],
)
def test_pack_untilize_fp32_block_boundary(
    formats, dest_acc, dest_sync, input_dimensions, block_ct_dim
):
    test_pack_untilize(
        formats,
        dest_acc,
        PACK_UNTILIZE_FULL_TILE,
        input_dimensions,
        dest_sync,
        0,
        block_ct_dim=block_ct_dim,
    )


_ALL_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float16,
        DataFormat.Float32,
        DataFormat.Int32,
        DataFormat.Bfp8_b,
        DataFormat.Fp8_e4m3,
    ]
)
_SMOKE_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Fp8_e4m3),
]
# Full and split rows, output rows not contiguous in L1; the 68-tile row exceeds the packer's output offset window for 32-bit data.
_ROW_DIMENSIONS = [
    [32, 32],
    [64, 32],
    [32, 96],
    [32, 256],
    [32, 512],
    [32, 64],
    [32, 192],
    [32, 320],
    [64, 128],
    [32, 2176],
]


def _row_block_ct_dim(input_dimensions):
    return [
        {32: 1, 96: 0, 256: 0, 512: 0, 64: 1, 192: 3, 320: 5, 128: 2, 2176: 4}[
            input_dimensions[1]
        ]
    ]


@skip_for_wormhole
@parametrize(
    formats=_SMOKE_FORMATS,
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    input_dimensions=_ROW_DIMENSIONS,
    block_ct_dim=_row_block_ct_dim,
)
def test_pack_untilize_rows(formats, dest_acc, input_dimensions, block_ct_dim):
    _check_pack_untilize_rows(formats, dest_acc, input_dimensions, block_ct_dim)


@pytest.mark.nightly
@skip_for_wormhole
@parametrize(
    formats=_ALL_FORMATS,
    dest_acc=lambda formats: get_valid_dest_accumulation_modes(formats),
    input_dimensions=_ROW_DIMENSIONS,
    block_ct_dim=_row_block_ct_dim,
)
def test_pack_untilize_rows_all_formats(
    formats, dest_acc, input_dimensions, block_ct_dim
):
    _check_pack_untilize_rows(formats, dest_acc, input_dimensions, block_ct_dim)


def _check_pack_untilize_rows(formats, dest_acc, input_dimensions, block_ct_dim):
    if dest_acc == DestAccumulation.Yes and block_ct_dim > 4:
        pytest.skip("A 32-bit DEST half holds four tiles")
    if (
        formats.output_format == DataFormat.Fp8_e4m3
        and block_ct_dim == 1
        and block_ct_dim * 32 < input_dimensions[1]
    ):
        pytest.skip(
            "An Fp8_e4m3 block row of one tile pads the next 32 bytes, https://github.com/tenstorrent/tt-metal/issues/59140"
        )
    if (
        formats.output_format == DataFormat.Fp8_e4m3
        and block_ct_dim % 2 == 1
        and block_ct_dim > 1
        and block_ct_dim * 32 < input_dimensions[1]
    ):
        pytest.skip(
            "An Fp8_e4m3 odd block of a wider row pads the next block, https://github.com/tenstorrent/tt-metal/issues/59140"
        )
    test_pack_untilize(
        formats,
        dest_acc,
        PACK_UNTILIZE_FULL_TILE,
        input_dimensions,
        DestSync.Half,
        0,
        block_ct_dim=block_ct_dim or None,
    )
