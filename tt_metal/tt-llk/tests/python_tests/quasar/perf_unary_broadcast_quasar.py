# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
)
from helpers.param_config import parametrize, quasar_dest_sync_modes, runtime
from quasar.test_unary_broadcast_quasar import (
    BROADCAST_TYPES,
    UNARY_BROADCAST_FORMATS,
    get_valid_dest_acc_unary_broadcast,
    get_valid_unpack_to_dest_unary_broadcast,
    perf_unary_broadcast_input_dimensions,
)
from quasar.test_unary_broadcast_quasar import (
    test_unary_broadcast_quasar as run_unary_broadcast,
)
from quasar.test_unary_broadcast_quasar import (
    unary_broadcast_tile_dimensions,
)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    formats=UNARY_BROADCAST_FORMATS,
    dest_acc=get_valid_dest_acc_unary_broadcast,
    unpack_to_dest=get_valid_unpack_to_dest_unary_broadcast,
    broadcast_type=BROADCAST_TYPES,
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=True),
    tile_dimensions=runtime(unary_broadcast_tile_dimensions),
    input_dimensions=runtime(perf_unary_broadcast_input_dimensions),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_unary_broadcast_quasar(
    perf_report,
    formats,
    dest_acc,
    unpack_to_dest,
    broadcast_type,
    dest_sync,
    tile_dimensions,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_unary_broadcast(
        formats,
        dest_acc,
        unpack_to_dest,
        broadcast_type,
        dest_sync,
        tile_dimensions,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
