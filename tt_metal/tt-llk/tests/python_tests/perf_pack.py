# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.param_config import generate_perf_input_dimensions, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_pack import PACK_SWEEP
from test_pack import test_pack as run_pack

# Dest-full tall and wide matrices, the same shapes the Quasar pack perf sweep
# uses (quasar/test_pack_quasar.py), so both architectures launch comparable
# input_dimensions. The functional PACK_SWEEP keeps its small shapes.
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
