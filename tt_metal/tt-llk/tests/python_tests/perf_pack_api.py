# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import blackhole_only
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_pack import test_pack as run_pack
from test_pack_api import PACK_API_SLICE, PACK_API_SWEEP, pack_api_config

PERF_LOOP_FACTOR = 32

# The slice is part of the study: a run that selects both (LLK_SWEEP_ALL=1, LLK_SWEEP_STRIDE=n) times each configuration once, in the study
# (helpers/llk_pytest_plugin.py _yield_slices); a directory run leaves the study out and runs the whole slice.
LLK_SLICE_OF = {"test_perf_pack_api_slice": "test_perf_pack_api"}


@pytest.mark.perf
@pytest.mark.llk_sweep  # the full study: LLK_SWEEP_ALL=1 runs it; the slice below runs without it
@blackhole_only
@parametrize(
    **PACK_API_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_pack_api(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    api_arm,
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
        block_tiles=block_tiles,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        make_config=pack_api_config(
            api_arm, input_dimensions, dest_sync, is_perf=is_perf, run_types=run_types
        ),
    )


@pytest.mark.perf
@blackhole_only
@parametrize(
    **PACK_API_SLICE,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)
def test_perf_pack_api_slice(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    block_tiles,
    api_arm,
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
        block_tiles=block_tiles,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        make_config=pack_api_config(
            api_arm, input_dimensions, dest_sync, is_perf=is_perf, run_types=run_types
        ),
    )
