# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The TP reduce_scatter of the layer outputs (attention wo, routed experts, shared expert / dense MLP).

ttnn.reduce_scatter keeps one set of global semaphores per compiled program, so every layer's call of the same shape
shares it. Its ring kernels reset those semaphores to 0 at the end of a launch; in a replayed trace a fast chip's
credits for the next call can arrive first and are lost or counted early (wrong sums, not a hang). TP_REDUCE_SCATTER
"cycled<N>" runs reduce_scatter_minimal_async on N semaphore sets taken in turn, so back-to-back calls never share one.
That cuts the race about 4x but does not remove it; TRACE_RS_SYNC (a device sync before each call in a captured trace)
does, for either op.
"""

from __future__ import annotations

import ttnn
from models.demos.deepseek_v3_d_p.tt.mistral_large_4 import sub_device
from models.demos.deepseek_v3_d_p.tt.mistral_large_4.settings import settings

_sets = {}  # (id(mesh), depth) -> [next index, [(rs semaphores, barrier semaphore)]]


def _next(mesh, depth: int):
    st = _sets.get((id(mesh), depth))
    if st is None:
        grid = mesh.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        sem = lambda: ttnn.create_global_semaphore(mesh, crs, 0)  # noqa: E731
        st = _sets[(id(mesh), depth)] = [0, [([sem() for _ in range(3)], sem()) for _ in range(depth)]]
    i = st[0]
    st[0] = (i + 1) % depth
    return st[1][i]


def reduce_scatter(x: ttnn.Tensor, *, cluster_axis: int, num_links: int, topology) -> ttnn.Tensor:
    """Sum over cluster_axis, scattered on dim 3."""
    if settings.get("TRACE_RS_SYNC") and sub_device.capturing():
        sub_device.cut_capture("sync")
    mode = settings.get("TP_REDUCE_SCATTER")
    if mode == "stock":
        return ttnn.reduce_scatter(x, dim=3, cluster_axis=cluster_axis, num_links=num_links, topology=topology)
    rs, barrier = _next(x.device(), int(mode.removeprefix("cycled")))
    return ttnn.experimental.reduce_scatter_minimal_async(
        x,
        persistent_output_buffers=None,
        dim=3,
        multi_device_global_semaphore=rs,
        barrier_semaphore=barrier,
        num_links=num_links,
        memory_config=x.memory_config(),
        topology=topology,
        cluster_axis=cluster_axis,
    )
