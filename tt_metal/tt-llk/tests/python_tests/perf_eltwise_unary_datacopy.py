# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, DestSync, PerfRunType
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_eltwise_unary_datacopy import (
    DATACOPY_SUB_BYTE_SWEEP,
    DATACOPY_SWEEP,
    _run_unary_datacopy_test,
    get_valid_tilize_datacopy,
)

# Perf measures Half sync only, the production default: a Full-sync copy runs
# the same per-tile code with twice the tiles per section, and sweeping it would
# double the perf build count. The functional test covers both.
DATACOPY_PERF_SWEEP = {**DATACOPY_SWEEP, "dest_sync": [DestSync.Half]}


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


# The MOVA2D datacopy (16-bit dest) waits for the zeroed SrcB dvalid unpack posts with every SrcA
# handshake, so the MATH_ISOLATE unpack mock must post SrcB at 16-bit dest too or math hangs.
@pytest.mark.perf
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No],
    tilize=get_valid_tilize_datacopy,
    run_types=[[PerfRunType.MATH_ISOLATE]],
    loop_factor=[4],
    is_perf=[True],
)
def test_perf_eltwise_unary_datacopy_math_isolate_mova2d(
    perf_report,
    formats,
    dest_acc,
    tilize,
    run_types,
    loop_factor,
    is_perf,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        DestSync.Half,
        [32, 32],
        tilize,
        [64, 64],
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
