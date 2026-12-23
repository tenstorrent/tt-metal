# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_wormhole
from helpers.format_config import DataFormat
from helpers.llk_params import DestSync, Tilize
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_eltwise_unary_datacopy import (
    DATACOPY_SUB_BYTE_SWEEP,
    DATACOPY_SWEEP,
    _run_unary_datacopy_test,
    get_valid_dest_accumulation_modes,
)

# Perf measures Half sync only, the production default: a Full-sync copy runs
# the same per-tile code with twice the tiles per section, and sweeping it would
# double the perf build count. The functional test covers both.
DATACOPY_PERF_SWEEP = {**DATACOPY_SWEEP, "dest_sync": [DestSync.Half]}

DATACOPY_BLOCK_PERF_FORMATS = input_output_formats(
    [
        DataFormat.Float32,
        DataFormat.Float16,
        DataFormat.Float16_b,
        DataFormat.Bfp8_b,
        DataFormat.Fp8_e4m3,
    ],
    same=True,
) + [
    fmt
    for fmt in input_output_formats(
        [DataFormat.Bfp8_b, DataFormat.Float16_b, DataFormat.Float32]
    )
    if fmt.input_format != fmt.output_format
]


@pytest.mark.perf
@parametrize(
    **DATACOPY_PERF_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_eltwise_unary_datacopy(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    tile_dimensions,
    tilize,
    input_dimensions,
    reinit_per_tile,
    run_types,
    loop_factor,
    is_perf,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        dest_sync,
        tile_dimensions,
        tilize,
        input_dimensions,
        reinit_per_tile=reinit_per_tile,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@skip_for_wormhole
@parametrize(
    formats=DATACOPY_BLOCK_PERF_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=[[16, 16], [16, 32], [32, 32]],
    tilize=Tilize.No,
    input_dimensions=[[128, 256]],
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_eltwise_unary_datacopy_block(
    perf_report,
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        DestSync.Half,
        tile_dimensions,
        tilize,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        unpack_block=True,
    )


# The early context poll of the per tile unpack (the plain A2D copy and Float32 unpack to dest), alone and with main's unpack to dest handshake (the production one);
# the handshake without the poll is the copy a kernel with the poll off runs.
@pytest.mark.perf
@skip_for_wormhole
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=[[32, 32]],
    tilize=Tilize.No,
    input_dimensions=[[128, 256]],
    early_poll_and_ack=[(True, False), (False, True), (True, True)],
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_eltwise_unary_datacopy_early_poll(
    perf_report,
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    early_poll_and_ack,
    run_types,
    loop_factor,
    is_perf,
):
    early_poll, math_risc_ack = early_poll_and_ack
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        DestSync.Half,
        tile_dimensions,
        tilize,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        early_poll=early_poll,
        math_risc_ack=math_risc_ack,
    )


@pytest.mark.perf
@parametrize(
    **DATACOPY_SUB_BYTE_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_eltwise_unary_datacopy_sub_byte_bfp(
    perf_report,
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        DestSync.Half,
        tile_dimensions,
        tilize,
        input_dimensions,
        quantize_golden_input=True,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
