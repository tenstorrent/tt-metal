# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_bcast import (
    BCAST_FORMATS,
    _run_unpack_bcast_test,
    get_perf_input_dimensions_bcast,
    get_valid_broadcast_types,
    get_valid_dest_acc_bcast,
    get_valid_exact_col_bcast,
    get_valid_one_tile_per_section_bcast,
    get_valid_perf_tile_dimensions_bcast,
    get_valid_reinit_per_tile_bcast,
    get_valid_unpack_to_dest_bcast,
)

PERF_LOOP_FACTOR = 32


@pytest.mark.perf
@parametrize(
    formats=BCAST_FORMATS,
    dest_acc=get_valid_dest_acc_bcast,
    tile_dimensions=get_valid_perf_tile_dimensions_bcast,
    broadcast_type=get_valid_broadcast_types,
    input_dimensions=get_perf_input_dimensions_bcast,
    exact_col_bcast=get_valid_exact_col_bcast,
    unpack_to_dest=get_valid_unpack_to_dest_bcast,
    reinit_per_tile=get_valid_reinit_per_tile_bcast,
    one_tile_per_section=get_valid_one_tile_per_section_bcast,
)
def test_perf_unpack_bcast(
    perf_report,
    formats,
    dest_acc,
    tile_dimensions,
    broadcast_type,
    input_dimensions,
    exact_col_bcast,
    unpack_to_dest,
    reinit_per_tile,
    one_tile_per_section,
):
    _run_unpack_bcast_test(
        formats,
        dest_acc,
        tile_dimensions,
        broadcast_type,
        input_dimensions,
        run_types=ALL_PERF_RUN_TYPES,
        loop_factor=PERF_LOOP_FACTOR,
        is_perf=True,
        perf_report=perf_report,
        exact_col_bcast=exact_col_bcast,
        unpack_to_dest=unpack_to_dest,
        reinit_per_tile=reinit_per_tile,
        one_tile_per_section=one_tile_per_section,
    )
