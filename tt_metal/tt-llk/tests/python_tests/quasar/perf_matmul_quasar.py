# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
)
from helpers.param_config import flat_axes, parametrize
from quasar.test_matmul_quasar import (
    MATMUL_CASE_AXES,
    QUASAR_DEST_HANDOFF_CASES,
    QUASAR_PERF_LONG_MATMUL_CASES,
    QUASAR_PERF_MATH_MATMUL_CASES,
    QUASAR_TILE_MODE_MATMUL_CASES,
    _run_matmul_case,
    perf_dest_sync_twins,
)

# SyncFull is timed only as a twin of a SyncHalf row; see perf_dest_sync_twins.
PERF_LONG_MATMUL_CASES = perf_dest_sync_twins(QUASAR_PERF_LONG_MATMUL_CASES)
PERF_MATH_MATMUL_CASES = perf_dest_sync_twins(QUASAR_PERF_MATH_MATMUL_CASES)
PERF_DEST_HANDOFF_CASES = perf_dest_sync_twins(QUASAR_DEST_HANDOFF_CASES)
PERF_TILE_MODE_MATMUL_CASES = perf_dest_sync_twins(QUASAR_TILE_MODE_MATMUL_CASES)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(MATMUL_CASE_AXES, PERF_LONG_MATMUL_CASES),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_matmul_quasar(
    perf_report,
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    math_fidelity,
    dest_sync,
    dest_acc,
    formats,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
    is_perf,
):
    _run_matmul_case(
        input_tile_dimensions,
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        rt_dim,
        ct_dim,
        kt_dim,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(MATMUL_CASE_AXES, PERF_MATH_MATMUL_CASES),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_math_matmul_quasar(
    perf_report,
    input_tile_dimensions,
    math_fidelity,
    dest_sync,
    dest_acc,
    ct_dim,
    rt_dim,
    kt_dim,
    formats,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
    is_perf,
):
    _run_matmul_case(
        input_tile_dimensions,
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        rt_dim,
        ct_dim,
        kt_dim,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(MATMUL_CASE_AXES, PERF_DEST_HANDOFF_CASES),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
    repeat_blocks=[4],
)
def test_perf_math_matmul_dest_handoff_quasar(
    perf_report,
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_sync,
    dest_acc,
    rt_dim,
    ct_dim,
    kt_dim,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
    is_perf,
    repeat_blocks,
):
    _run_matmul_case(
        input_tile_dimensions,
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        rt_dim,
        ct_dim,
        kt_dim,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        repeat_blocks=repeat_blocks,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(MATMUL_CASE_AXES, PERF_TILE_MODE_MATMUL_CASES),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
    matmul_tile_mode=[True],
)
def test_perf_matmul_tile_mode_quasar(
    perf_report,
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_sync,
    dest_acc,
    rt_dim,
    ct_dim,
    kt_dim,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
    is_perf,
    matmul_tile_mode,
):
    _run_matmul_case(
        input_tile_dimensions,
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        rt_dim,
        ct_dim,
        kt_dim,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        matmul_tile_mode=matmul_tile_mode,
    )
