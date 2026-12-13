# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, PerfRunType
from helpers.param_config import input_output_formats, parametrize
from test_unpack_tilize import (
    UNPACK_TILIZE_32BIT_DEST_INPUT_DIMENSIONS,
    UNPACK_TILIZE_FLOAT32_LOSSLESS_FORMATS,
    UNPACK_TILIZE_FLOAT32_LOSSLESS_INPUT_DIMENSIONS,
    UNPACK_TILIZE_INT_DEST_ACC,
    UNPACK_TILIZE_REINIT_FORMATS,
    UNPACK_TILIZE_REINIT_INPUT_DIMENSIONS,
    UNPACK_TILIZE_TILE_DIMENSIONS,
    skip_wormhole_tiny_tile_to_dest,
    unpack_tilize,
    unpack_tilize_float_dest_acc,
    unpack_tilize_input_dimensions,
    unpack_tilize_one_row_tiny_tile_dimensions,
)

_PERF_RUN_TYPES = [
    PerfRunType.L1_TO_L1,
    PerfRunType.UNPACK_ISOLATE,
    PerfRunType.PACK_ISOLATE,
]
PERF_LOOP_FACTOR = 256


@pytest.mark.perf
@parametrize(
    formats=input_output_formats(
        [
            DataFormat.Float16_b,
            DataFormat.Float32,
            DataFormat.Bfp8_b,
            DataFormat.Fp8_e4m3,
        ]
    ),
    dest_acc=unpack_tilize_float_dest_acc,
    input_dimensions=unpack_tilize_input_dimensions(8, 8),
    # Documented subset: the 8x32 tiny tile only at one tile row.
    tile_dimensions=unpack_tilize_one_row_tiny_tile_dimensions,
    run_types=[_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_unpack_tilize_float(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    if (
        formats.input_format == DataFormat.Fp8_e4m3
        or formats.output_format == DataFormat.Fp8_e4m3
    ) and get_chip_architecture() != ChipArchitecture.BLACKHOLE:
        pytest.skip(
            "Unpack Tilize does not support Fp8_e4m3 format on non-BLACKHOLE architectures"
        )

    if formats.input_format == DataFormat.Bfp8_b:
        pytest.skip("Bfp8_b input not supported for unpack_tilize")

    if formats.output_format == DataFormat.Bfp8_b and tile_dimensions != [32, 32]:
        pytest.skip("Bfp8_b output format only works with 32x32 tiles (num_faces=4)")

    unpack_tilize(
        formats,
        dest_acc=dest_acc,
        tile_dimensions=tile_dimensions,
        input_dimensions=input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@parametrize(
    formats=UNPACK_TILIZE_FLOAT32_LOSSLESS_FORMATS,
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=UNPACK_TILIZE_FLOAT32_LOSSLESS_INPUT_DIMENSIONS,
    # Documented subset: the 8x32 tiny tile only at one tile row.
    tile_dimensions=unpack_tilize_one_row_tiny_tile_dimensions,
    run_types=[_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_unpack_tilize_float32_lossless(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    if formats.output_format == DataFormat.Bfp8_b and tile_dimensions != [32, 32]:
        pytest.skip("Bfp8_b output format only works with 32x32 tiles (num_faces=4)")
    skip_wormhole_tiny_tile_to_dest(tile_dimensions)

    unpack_tilize(
        formats,
        unpack_to_dest=True,
        dest_acc=dest_acc,
        tile_dimensions=tile_dimensions,
        input_dimensions=input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@parametrize(
    formats=UNPACK_TILIZE_REINIT_FORMATS,
    dest_acc=unpack_tilize_float_dest_acc,
    input_dimensions=UNPACK_TILIZE_REINIT_INPUT_DIMENSIONS,
    run_types=[_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_unpack_tilize_reinit_per_block(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    unpack_tilize(
        formats,
        dest_acc=dest_acc,
        input_dimensions=input_dimensions,
        reinit_per_block=True,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@parametrize(
    formats=input_output_formats([DataFormat.Int32]),
    dest_acc=UNPACK_TILIZE_INT_DEST_ACC,
    input_dimensions=UNPACK_TILIZE_32BIT_DEST_INPUT_DIMENSIONS,
    tile_dimensions=UNPACK_TILIZE_TILE_DIMENSIONS,
    run_types=[_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_unpack_tilize_int(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    skip_wormhole_tiny_tile_to_dest(tile_dimensions)
    unpack_tilize(
        formats,
        unpack_to_dest=True,
        dest_acc=dest_acc,
        tile_dimensions=tile_dimensions,
        input_dimensions=input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@parametrize(
    formats=input_output_formats([DataFormat.Int8]),
    dest_acc=[DestAccumulation.Yes],
    input_dimensions=UNPACK_TILIZE_32BIT_DEST_INPUT_DIMENSIONS,
    tile_dimensions=UNPACK_TILIZE_TILE_DIMENSIONS,
    run_types=[_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_unpack_tilize_int8(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    unpack_tilize(
        formats,
        unpack_to_dest=False,
        dest_acc=dest_acc,
        tile_dimensions=tile_dimensions,
        input_dimensions=input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
