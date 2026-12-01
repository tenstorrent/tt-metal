# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_pack_l1_acc import PACK_L1_ACC_SWEEP, _run_pack_l1_acc_test

# The Quasar pack-L1-accumulate perf sweep runs [512, 64] and [192, 512] (quasar/test_pack_l1_acc_quasar.py).
# WH/BH add them to the functional sizes so both architectures launch a common point.
PERF_PACK_L1_ACC_SWEEP = {
    **PACK_L1_ACC_SWEEP,
    "input_dimensions": [*PACK_L1_ACC_SWEEP["input_dimensions"], [512, 64], [192, 512]],
}


@pytest.mark.perf
@parametrize(
    **PERF_PACK_L1_ACC_SWEEP,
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
