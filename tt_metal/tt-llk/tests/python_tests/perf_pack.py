# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_wormhole
from helpers.param_config import generate_perf_input_dimensions, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_pack import PACK_BLOCK_PERF_SWEEP, PACK_SWEEP
from test_pack import test_pack as run_pack

# Dest-full tall and wide blocks, as in the Quasar pack perf sweep, so both
# architectures time the same input_dimensions.
PERF_PACK_SWEEP = {
    **PACK_SWEEP,
    "input_dimensions": lambda dest_acc, dest_sync: generate_perf_input_dimensions(
        dest_acc, dest_sync
    ),
    "dest_index": [0],
}


@pytest.mark.perf
@parametrize(
    **PERF_PACK_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_pack(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@skip_for_wormhole
@parametrize(
    **PACK_BLOCK_PERF_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_pack_block(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        pack_block=True,
    )
