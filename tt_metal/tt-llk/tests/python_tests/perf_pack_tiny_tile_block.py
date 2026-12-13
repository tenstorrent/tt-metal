# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_wormhole
from helpers.param_config import parametrize
from helpers.perf.blaze import PERF_MEASUREMENT_AXES
from test_pack_tiny_tile_block import (
    PACK_TINY_TILE_BLOCK_SWEEP,
    block_mop_packs_wrong,
)
from test_pack_tiny_tile_block import (
    test_pack_tiny_tile_block as _test_pack_tiny_tile_block,
)


def _measured_pack_block_methods(formats, num_tiles):
    """Perf narrowing: skip the Bfp8_b block-MOP variants the functional test marks xfail
    (BFP8_BLOCK_MOP_REASON), because a timing of a pack that writes wrong data is no baseline.
    """
    return [
        method
        for method in PACK_TINY_TILE_BLOCK_SWEEP["pack_block_method"]
        if not block_mop_packs_wrong(formats, num_tiles, method)
    ]


PERF_PACK_TINY_TILE_BLOCK_SWEEP = dict(
    PACK_TINY_TILE_BLOCK_SWEEP, pack_block_method=_measured_pack_block_methods
)


@pytest.mark.perf
@skip_for_wormhole
@parametrize(**PERF_PACK_TINY_TILE_BLOCK_SWEEP, **PERF_MEASUREMENT_AXES)
def test_perf_pack_tiny_tile_block(
    request,
    perf_report,
    formats,
    dest_acc,
    tile_dims,
    num_tiles,
    pack_block_method,
    run_types,
    loop_factor,
    is_perf,
):
    _test_pack_tiny_tile_block(
        formats,
        dest_acc,
        tile_dims,
        num_tiles,
        pack_block_method,
        request,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
