# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import PERF_LOOP_FACTOR_QUASAR, PERF_RUN_TYPES_QUASAR
from helpers.param_config import flat_axes, parametrize, quasar_dest_sync_modes
from quasar.test_pack_l1_acc_quasar import (
    ALL_PACK_L1_ACC_COMBINATIONS,
    INPUT_DIMENSIONS,
    L1_ACC_MODES,
    PACK_L1_ACC_FLAT_NAMES,
    SAME_TILE_AXES,
    SAME_TILE_INPUT_DIMENSIONS,
)
from quasar.test_pack_l1_acc_quasar import test_pack_l1_acc_quasar as run_pack_l1_acc


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(PACK_L1_ACC_FLAT_NAMES, ALL_PACK_L1_ACC_COMBINATIONS),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=True),
    l1_acc=L1_ACC_MODES,
    input_dimensions=INPUT_DIMENSIONS,
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_pack_l1_acc_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    l1_acc,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack_l1_acc(
        formats,
        dest_acc,
        dest_sync,
        l1_acc,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(PACK_L1_ACC_FLAT_NAMES, ALL_PACK_L1_ACC_COMBINATIONS),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=True),
    **SAME_TILE_AXES,
    input_dimensions=SAME_TILE_INPUT_DIMENSIONS,
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_pack_l1_acc_same_tile_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    l1_acc,
    l1_acc_dst,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack_l1_acc(
        formats,
        dest_acc,
        dest_sync,
        l1_acc,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        l1_acc_dst=l1_acc_dst,
    )
