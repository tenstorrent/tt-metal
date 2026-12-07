# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""high_bw_all_gather on the whole 2 x 4 tray (cluster_axis None: one snake ring over all 8 chips, 2 links, both
directions - the lane design's cycle and links) as a fabric reference for the weight lanes. Timed by
test_hbag_qb.hbag_perf (wall clock over HBAG_ITERS calls, effective receive bandwidth a chip = shard bytes x 7 / median
time; the WORKLOG's numbers used the op test's realtime-profiler helper)."""

import pytest

import ttnn
from models.demos.ws_expert.tests.test_hbag_qb import _params, hbag_perf

ROWS = [8192, 14400, 65536]  # 14400 bf16 rows = 16.6 MB a chip: one lane launch (4 own experts x 4.15 MB)


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [_params(14 * 1024, ttnn.FabricConfig.FABRIC_2D)], ids=["pay14336"], indirect=True
)
@pytest.mark.parametrize("rows", ROWS, ids=[f"rows{r}" for r in ROWS])
@pytest.mark.parametrize("fmt", ["bf16_rows", "bfp8_tiles"])
def test_hbag_tray_ring(mesh_device, rows, fmt):
    med, recv, link, _ = hbag_perf(mesh_device, fmt, rows, axis=None)
    print(
        f"HBAG_TRAY rows {rows} {fmt}: {med / 1e6:.3f} ms, receive {recv:.1f} GB/s a chip = {link:.1f} GB/s a link direction"
    )
