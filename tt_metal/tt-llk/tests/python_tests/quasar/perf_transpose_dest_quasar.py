# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import PERF_LOOP_FACTOR_QUASAR, PERF_RUN_TYPES_QUASAR
from helpers.param_config import flat_axes, parametrize
from quasar.test_transpose_dest_quasar import (
    PERF_TRANSPOSE_DEST_BLOCK_COMBINATIONS,
    PERF_TRANSPOSE_DEST_COMBINATIONS,
    TRANSPOSE_DEST_FLAT_NAMES,
    TRANSPOSE_REINIT_NONE,
    TRANSPOSE_REINIT_PER_SECTION,
    run_transpose_dest,
)

# The WH/BH perf test has a float and an int function; split the Quasar sweep the
# same way so the comparer pairs them by name.
_FLOAT_COMBINATIONS = [
    combo
    for combo in PERF_TRANSPOSE_DEST_COMBINATIONS
    if not combo[0].input_format.is_integer()
]
_INT_COMBINATIONS = [
    combo
    for combo in PERF_TRANSPOSE_DEST_COMBINATIONS
    if combo[0].input_format.is_integer()
]


def _run_perf_transpose_dest(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
    transpose_block=False,
    transpose_reinit=TRANSPOSE_REINIT_NONE,
):
    run_transpose_dest(
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        transpose_block=transpose_block,
        transpose_reinit=transpose_reinit,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(TRANSPOSE_DEST_FLAT_NAMES, _FLOAT_COMBINATIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_transpose_dest_float_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_perf_transpose_dest(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        is_perf,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(TRANSPOSE_DEST_FLAT_NAMES, _INT_COMBINATIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_transpose_dest_int_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_perf_transpose_dest(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        is_perf,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(
        TRANSPOSE_DEST_FLAT_NAMES,
        [
            combo
            for combo in PERF_TRANSPOSE_DEST_BLOCK_COMBINATIONS
            if not combo[0].input_format.is_integer()
        ],
    ),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_transpose_dest_block_float_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_perf_transpose_dest(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        is_perf,
        transpose_block=True,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(
        TRANSPOSE_DEST_FLAT_NAMES,
        [
            combo
            for combo in PERF_TRANSPOSE_DEST_BLOCK_COMBINATIONS
            if combo[0].input_format.is_integer()
        ],
    ),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_transpose_dest_block_int_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_perf_transpose_dest(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        is_perf,
        transpose_block=True,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(
        TRANSPOSE_DEST_FLAT_NAMES,
        [
            combo
            for combo in PERF_TRANSPOSE_DEST_BLOCK_COMBINATIONS
            if not combo[0].input_format.is_integer()
        ],
    ),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_transpose_dest_reinit_float_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_perf_transpose_dest(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        is_perf,
        transpose_reinit=TRANSPOSE_REINIT_PER_SECTION,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(
        TRANSPOSE_DEST_FLAT_NAMES,
        [
            combo
            for combo in PERF_TRANSPOSE_DEST_BLOCK_COMBINATIONS
            if combo[0].input_format.is_integer()
        ],
    ),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_transpose_dest_reinit_int_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    math_transpose_faces,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    _run_perf_transpose_dest(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        math_transpose_faces,
        input_dimensions,
        run_types,
        loop_factor,
        is_perf,
        transpose_reinit=TRANSPOSE_REINIT_PER_SECTION,
    )
