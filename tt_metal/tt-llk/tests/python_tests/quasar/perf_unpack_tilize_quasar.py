# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import PERF_LOOP_FACTOR_QUASAR, PERF_RUN_TYPES_QUASAR
from helpers.param_config import flat_axes, parametrize
from quasar.test_unpack_tilize_quasar import (
    PERF_UNPACK_TILIZE_COMBINATIONS,
    UNPACK_TILIZE_FLAT_NAMES,
)
from quasar.test_unpack_tilize_quasar import (
    test_unpack_tilize_quasar as run_unpack_tilize,
)

# The WH/BH perf test has a float and an int function; split the Quasar sweep the
# same way so the comparer pairs them by name.
_FLOAT_COMBINATIONS = [
    combo
    for combo in PERF_UNPACK_TILIZE_COMBINATIONS
    if not combo[0].input_format.is_integer()
]
_INT_COMBINATIONS = [
    combo
    for combo in PERF_UNPACK_TILIZE_COMBINATIONS
    if combo[0].input_format.is_integer()
]


def _run_perf_unpack_tilize(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    unpacker_sel,
    input_dimensions,
    tile_dimensions,
    block_ct_dim,
    run_types,
    loop_factor,
    is_perf,
):
    run_unpack_tilize(
        formats,
        dest_acc,
        dest_sync,
        unpacker_sel,
        input_dimensions,
        tile_dimensions,
        block_ct_dim,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(UNPACK_TILIZE_FLAT_NAMES, _FLOAT_COMBINATIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_unpack_tilize_float_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    unpacker_sel,
    input_dimensions,
    tile_dimensions,
    block_ct_dim,
    run_types,
    loop_factor,
    is_perf,
):
    _run_perf_unpack_tilize(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        unpacker_sel,
        input_dimensions,
        tile_dimensions,
        block_ct_dim,
        run_types,
        loop_factor,
        is_perf,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(UNPACK_TILIZE_FLAT_NAMES, _INT_COMBINATIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_unpack_tilize_int_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    unpacker_sel,
    input_dimensions,
    tile_dimensions,
    block_ct_dim,
    run_types,
    loop_factor,
    is_perf,
):
    _run_perf_unpack_tilize(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        unpacker_sel,
        input_dimensions,
        tile_dimensions,
        block_ct_dim,
        run_types,
        loop_factor,
        is_perf,
    )
