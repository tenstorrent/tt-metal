# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import PERF_LOOP_FACTOR_QUASAR, PERF_RUN_TYPES_QUASAR
from helpers.param_config import flat_axes, parametrize
from quasar.test_pack_untilize_quasar import (
    PACK_UNTILIZE_FLAT_NAMES,
    PERF_NARROW_ROW_COMBINATIONS,
    PERF_PACK_UNTILIZE_COMBINATIONS,
    PERF_PACK_UNTILIZE_FLOAT32_COMBINATIONS,
)
from quasar.test_pack_untilize_quasar import (
    test_pack_untilize_quasar as run_pack_untilize,
)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(
        PACK_UNTILIZE_FLAT_NAMES,
        PERF_PACK_UNTILIZE_COMBINATIONS + PERF_PACK_UNTILIZE_FLOAT32_COMBINATIONS,
    ),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_pack_untilize_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    input_dimensions,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack_untilize(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        tile_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(PACK_UNTILIZE_FLAT_NAMES, PERF_NARROW_ROW_COMBINATIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_pack_untilize_narrow_row_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    input_dimensions,
    tile_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack_untilize(
        formats,
        dest_acc,
        dest_sync,
        input_dimensions,
        tile_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        narrow_row=True,
    )
