# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Full fast-tilize test: unpack + math + pack → standard tilized output.

Input: row-major bf16 tensor [height, width].
Expected output: standard tilized tiles (4 faces of 16x16 per tile).
Uses TilizeGolden from the existing test infrastructure.
"""

import torch
from conftest import blackhole_only
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import TilizeGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, PerfRunType
from helpers.param_config import input_output_formats, parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CONFIGURE_REMAP,
    LOOP_FACTOR,
    NUM_FACES,
    NUM_GUARD_TILES,
    PERF_RUN_TYPE,
    REINIT_PER_ROW,
    TILE_COUNT,
    generate_input_dim,
)
from helpers.utils import passed_test, result_tensor

pytestmark = blackhole_only

# Warm reset is no longer needed per-test: _llk_pack_fast_tilize_uninit_ now
# restores all modified config (strides, addr_mods, X counter, MOP, replay buf).


TILE_R = 32
TILE_C = 32

# Shared with perf_fast_tilize_full.py so the two sweeps stay aligned. The kernel
# is row-only (rt_dim=1); ct_dim reaches 64, the most its MAX_UNITS_PER_ROW=16
# four-tile units cover.
FAST_TILIZE_FORMATS = [
    *input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp4_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Bfp8_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Bfp4_b),
]
FAST_TILIZE_DEST_ACC = [DestAccumulation.No, DestAccumulation.Yes]
FAST_TILIZE_CT_DIMS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 32, 64]

# Shared with perf_fast_tilize_full.py: init -> one tile row -> uninit inside
# TILE_LOOP, the cycle pool2d runs per tile row, with the default and the
# skip-remap math init. ct 5 is the unit_dim 2 + 3 row (chunk state reset by
# the per-row init).
FAST_TILIZE_REINIT_PER_ROW_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
    dest_acc=FAST_TILIZE_DEST_ACC,
    ct_dim=[2, 4, 5, 8],
    configure_remap=[True, False],
)
# Two rows in the functional run, so the second row re-inits after an uninit.
FAST_TILIZE_REINIT_PER_ROW_LOOP_FACTOR = 2


@parametrize(
    formats=FAST_TILIZE_FORMATS,
    dest_acc=FAST_TILIZE_DEST_ACC,
    dimensions=[(1, ct_dim) for ct_dim in FAST_TILIZE_CT_DIMS],
)
def test_fast_tilize_full(formats, dest_acc, dimensions):
    _run_fast_tilize_full(formats, dest_acc, dimensions)


@parametrize(**FAST_TILIZE_REINIT_PER_ROW_SWEEP)
def test_fast_tilize_reinit_per_row(formats, dest_acc, ct_dim, configure_remap):
    _run_fast_tilize_full(
        formats,
        dest_acc,
        (1, ct_dim),
        reinit_per_row=True,
        configure_remap=configure_remap,
        loop_factor=FAST_TILIZE_REINIT_PER_ROW_LOOP_FACTOR,
    )


def _run_fast_tilize_full(
    formats,
    dest_acc,
    dimensions,
    reinit_per_row=False,
    configure_remap=True,
    loop_factor=1,
):
    input_height_tiles, input_width_tiles = dimensions
    assert input_width_tiles >= 1, "ct_dim must be >= 1"

    input_dimensions = [input_height_tiles * TILE_R, input_width_tiles * TILE_C]
    tile_count = input_height_tiles * input_width_tiles

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    # Standard tilize golden: row-major → tile format
    generate_golden = get_golden_generator(TilizeGolden)
    golden_tensor = generate_golden(src_A, input_dimensions, formats.output_format)

    configuration = TestConfig(
        "sources/fast_tilize_bh_test.cpp",
        formats,
        templates=[
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            REINIT_PER_ROW(reinit_per_row),
            CONFIGURE_REMAP(configure_remap),
        ],
        runtimes=[
            generate_input_dim(input_dimensions, input_dimensions),
            TILE_COUNT(tile_count),
            LOOP_FACTOR(loop_factor),
            NUM_FACES(4),
            NUM_GUARD_TILES(0),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_count,
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
    )

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    # For Bfp4_b, _bfp_block_aware_compare inside passed_test tilizes its
    # inputs to align BFP blocks, but our golden/result are already tilized.
    # Compare directly on the tilized data using the block-aware ULP comparator
    # without the extra tilize step.
    if formats.output_format == DataFormat.Bfp4_b:
        import math

        BLOCK = 16
        BFP4_MANTISSA_BITS = 3
        MAX_ULP_DIFF = 2
        g = golden_tensor.float()
        r = res_tensor.float()
        n = g.numel()
        all_ok = True
        for blk in range(0, n, BLOCK):
            g_blk = g[blk : blk + BLOCK]
            r_blk = r[blk : blk + BLOCK]
            finite = torch.cat(
                [g_blk[torch.isfinite(g_blk)].abs(), r_blk[torch.isfinite(r_blk)].abs()]
            )
            if finite.numel() == 0:
                continue
            bmax = finite.max().item()
            if bmax == 0:
                if not (g_blk == r_blk).all():
                    all_ok = False
                continue
            one_ulp = 2.0 ** (math.floor(math.log2(bmax)) - BFP4_MANTISSA_BITS + 1)
            if not ((g_blk - r_blk).abs() <= MAX_ULP_DIFF * one_ulp).all():
                all_ok = False
                break
        assert all_ok, "Bfp4_b output doesn't match golden (block-aware ULP check)"
    else:
        assert passed_test(
            golden_tensor, res_tensor, formats.output_format
        ), "Output doesn't match TilizeGolden"


# ============================================================
# Large-dimension fast tilize accuracy.
# Tests wide tile rows (20×4 to 120×4) to catch address overflow
# or configuration bugs that only manifest with many tiles.
# ============================================================
@parametrize(
    formats=[*input_output_formats([DataFormat.Float16_b], same=True)],
    dest_acc=[DestAccumulation.No],
    dimensions=[
        (1, 1),
        (1, 2),
        (1, 4),
        (1, 8),
        (1, 16),
        (1, 20),
        (1, 32),
        (1, 40),
        (1, 50),
    ],
)
def test_fast_tilize_large(formats, dest_acc, dimensions):
    input_height_tiles, input_width_tiles = dimensions
    input_dimensions = [input_height_tiles * TILE_R, input_width_tiles * TILE_C]
    tile_count = input_height_tiles * input_width_tiles

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    generate_golden = get_golden_generator(TilizeGolden)
    golden_tensor = generate_golden(src_A, input_dimensions, formats.output_format)

    configuration = TestConfig(
        "sources/fast_tilize_bh_test.cpp",
        formats,
        templates=[
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            REINIT_PER_ROW(False),
            CONFIGURE_REMAP(True),
        ],
        runtimes=[
            generate_input_dim(input_dimensions, input_dimensions),
            TILE_COUNT(tile_count),
            LOOP_FACTOR(1),
            NUM_FACES(4),
            NUM_GUARD_TILES(0),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_count,
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
    )

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), f"Output doesn't match TilizeGolden for {dimensions}"


# ============================================================
# Fast tilize with L1 overflow detection.
# Allocates 1 extra guard tile after the result buffer.
# After tilize, checks the guard tile is all zeros (untouched).
# Catches PACR_FLUSH overflow that writes beyond the last tile.
# ============================================================
@parametrize(
    formats=[
        *input_output_formats([DataFormat.Float16_b], same=True),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp4_b),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    dimensions=[
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 8),
    ],
)
def test_fast_tilize_overflow_guard(formats, dest_acc, dimensions):
    input_height_tiles, input_width_tiles = dimensions
    input_dimensions = [input_height_tiles * TILE_R, input_width_tiles * TILE_C]
    tile_count = input_height_tiles * input_width_tiles
    guard_tiles = (
        5  # enough to capture full ct_dim overflow + 1 sentinel validation tile
    )

    # Use constant input (0.5) so corrupted values are identifiable:
    # if guard has 0.5 → tilize output data leaked; if 0.0 → ZeroWrite from PACR_FLUSH
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=StimuliSpec.constant(0.5),
        spec_B=StimuliSpec.constant(1),
    )

    configuration = TestConfig(
        "sources/fast_tilize_bh_test.cpp",
        formats,
        templates=[
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            REINIT_PER_ROW(False),
            CONFIGURE_REMAP(True),
        ],
        runtimes=[
            generate_input_dim(input_dimensions, input_dimensions),
            TILE_COUNT(tile_count),
            LOOP_FACTOR(1),
            NUM_FACES(4),
            NUM_GUARD_TILES(guard_tiles),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_count + guard_tiles,  # extra guard tile
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
    )

    configuration.run().result

    # Skip accuracy check here — test_fast_tilize_full already covers that.
    # This test only checks for L1 overflow via sentinel guard.

    # Read corruption counts from the last guard tile.
    # C++ checks sentinel at raw uint16 level and writes:
    #   word[0] = 0x4680 (marker), word[1..4] = corrupted count per guard tile.
    import struct

    from ttexalens.tt_exalens_lib import read_from_device

    stim = configuration.variant_stimuli
    last_g_addr = (
        stim.buf_res_addr + (tile_count + guard_tiles - 1) * stim.buf_res_tile_size
    )
    core_loc = TestConfig.TENSIX_LOCATION
    raw = read_from_device(core_loc, last_g_addr, num_bytes=10)
    marker = struct.unpack_from("<H", raw, 0)[0]
    assert (
        marker == 0x4680
    ), f"Sentinel check marker missing (got 0x{marker:04x}), C++ check didn't run"
    for g in range(guard_tiles - 1):
        count = struct.unpack_from("<H", raw, (g + 1) * 2)[0]
        tile_words = stim.buf_res_tile_size // 2
        assert (
            count == 0
        ), f"L1 overflow: Guard[{g}] has {count}/{tile_words} corrupted uint16 words (dims={dimensions})"
