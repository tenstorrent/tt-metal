# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""high_bw_all_gather on all 8 LoudBox chips opened as a 1 x 8 mesh with FABRIC_1D_RING (one ring through every chip,
2 links, both directions), timed by test_hbag_qb.hbag_perf (wall clock over HBAG_ITERS calls; effective receive
bandwidth a chip = shard bytes x 7 / median time; the WORKLOG's numbers used the op test's realtime-profiler helper). A ring all-gather moves 7 shards into every chip over 4 link directions (2 links x 2
directions), so a link direction carries 1.75 shards: link-direction rate = receive rate / 4."""

import pytest

import ttnn
from models.demos.ws_expert.tests.test_hbag_qb import _params, hbag_perf

ROWS = [8192, 14400, 65536]


@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [_params(14 * 1024, ttnn.FabricConfig.FABRIC_1D_RING)], ids=["ring1d"], indirect=True
)
@pytest.mark.parametrize("rows", ROWS, ids=[f"rows{r}" for r in ROWS])
@pytest.mark.parametrize("fmt", ["bf16_rows", "bfp8_tiles"])
def test_hbag_ring8(mesh_device, rows, fmt):
    med, recv, link, _ = hbag_perf(mesh_device, fmt, rows, axis=1)
    print(
        f"HBAG_RING8 rows {rows} {fmt}: {med / 1e6:.3f} ms, receive {recv:.1f} GB/s a chip = {link:.1f} GB/s a link direction"
    )
