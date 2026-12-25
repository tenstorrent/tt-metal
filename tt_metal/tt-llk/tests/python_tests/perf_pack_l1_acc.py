# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_pack_l1_acc import (
    PACK_L1_ACC_RECONFIG_SWEEP,
    PACK_L1_ACC_SAME_TILE_SWEEP,
    PACK_L1_ACC_SWEEP,
    _run_pack_l1_acc_test,
    pack_l1_acc_blocks,
)


@pytest.mark.perf
@parametrize(
    **PACK_L1_ACC_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
)
def test_perf_pack_l1_acc(
    perf_report,
    formats,
    dest_acc,
    l1_acc,
    tile_dimensions,
    tilize,
    dest_index,
    input_dimensions,
    run_types,
    loop_factor,
):
    _run_pack_l1_acc_test(
        formats,
        dest_acc,
        l1_acc,
        tile_dimensions,
        tilize,
        dest_index,
        input_dimensions,
        is_perf=True,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )


def _multi_block_input_dimensions(formats, dest_acc, tilize):
    """The reconfig sizes that pack more than one block.

    A single block only ever writes with accumulation off, so it times a plain pack against an
    accumulating baseline, not the toggle. Measurement-only narrowing: test_pack_l1_acc_reconfig
    still checks every size.
    """
    return [
        dims
        for dims in PACK_L1_ACC_RECONFIG_SWEEP["input_dimensions"]
        if pack_l1_acc_blocks(formats, dest_acc, tilize, dims)[0] > 1
    ]


# The baseline is the matching test_perf_pack_l1_acc point (pack_reconfig=No, l1_acc=Yes), which
# accumulates on every block. The delta is what one production K loop pays for the toggle: the
# reconfig calls, block 0 writing without accumulation and, on Blackhole, the
# pack_disable_fast_tile_end_drain switch that reconfigure_packer_l1_acc makes with it. It is not
# the cost of the reconfig instruction alone.
@pytest.mark.perf
@parametrize(
    **{
        **PACK_L1_ACC_RECONFIG_SWEEP,
        "input_dimensions": _multi_block_input_dimensions,
    },
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
)
def test_perf_pack_l1_acc_reconfig(
    perf_report,
    formats,
    dest_acc,
    l1_acc,
    tile_dimensions,
    tilize,
    dest_index,
    input_dimensions,
    pack_reconfig,
    run_types,
    loop_factor,
):
    _run_pack_l1_acc_test(
        formats,
        dest_acc,
        l1_acc,
        tile_dimensions,
        tilize,
        dest_index,
        input_dimensions,
        is_perf=True,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        pack_reconfig=pack_reconfig,
    )


@pytest.mark.perf
@parametrize(
    **PACK_L1_ACC_SAME_TILE_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
)
def test_perf_pack_l1_acc_same_tile(
    perf_report,
    formats,
    dest_acc,
    l1_acc,
    tile_dimensions,
    tilize,
    dest_index,
    input_dimensions,
    l1_acc_dst,
    run_types,
    loop_factor,
):
    _run_pack_l1_acc_test(
        formats,
        dest_acc,
        l1_acc,
        tile_dimensions,
        tilize,
        dest_index,
        input_dimensions,
        is_perf=True,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        l1_acc_dst=l1_acc_dst,
    )
