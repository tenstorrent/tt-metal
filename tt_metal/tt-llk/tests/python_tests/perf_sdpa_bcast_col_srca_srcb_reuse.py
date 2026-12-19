# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import blackhole_only
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_sdpa_bcast_col_srca_srcb_reuse import (
    SDPA_BCAST_COL_SRCA_SRCB_REUSE_SWEEP,
    _run_sdpa_bcast_col_srca_srcb_reuse,
)


# Narrowing vs the functional sweep: cancellation only changes stimuli values, not the measured kernel.
@pytest.mark.perf
@blackhole_only
@parametrize(
    **SDPA_BCAST_COL_SRCA_SRCB_REUSE_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_sdpa_bcast_col_srca_srcb_reuse(
    perf_report,
    formats,
    mathop,
    math_fidelity,
    num_tiles,
    dest_acc,
    run_types,
    loop_factor,
    is_perf,
):
    _run_sdpa_bcast_col_srca_srcb_reuse(
        formats,
        mathop,
        math_fidelity,
        num_tiles,
        dest_acc,
        False,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
