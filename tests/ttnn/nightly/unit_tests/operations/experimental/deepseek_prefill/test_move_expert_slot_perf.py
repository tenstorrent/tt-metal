# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""move_expert_slot rate on a 4x8 FABRIC_1D galaxy, for one full Ergo up projection ([8192, 4096] bfp4_b, DRAM
ND-sharded, as the expert op reads it).

Each case enqueues ``MOVES`` back-to-back moves of the same shard after one warm-up move, then waits for the device;
the rate is the shard's packed bytes per move over the wall time. A cached move costs far less host time to enqueue
than the device spends copying the shard, so the device's copy rate bounds the wall time. Cases cover 1 and 2 fabric
links, partners on one mesh row at 1 and 7 hops, on one column at 1 and 3 hops, and a copy on one chip (one lane
per DRAM bank). Each case prints one ``[ergo-pf]`` line; the test gates nothing.
"""

import time

import pytest
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import routed_expert_weight_memory_config

MESH_SHAPE = (4, 8)
DEVICE_PARAMS = {"fabric_config": ttnn.FabricConfig.FABRIC_1D}
HIDDEN, INTER = 8192, 4096
MOVES = 20
# (name, src, dst)
ROUTES = [
    ("row-1hop", (0, 0), (0, 1)),
    ("row-7hop", (0, 0), (0, 7)),
    ("col-1hop", (0, 0), (1, 0)),
    ("col-3hop", (0, 0), (3, 0)),
]


def time_moves(mesh_device, src_coord, dst_coord, num_links):
    """Seconds per move and bytes per move of one up-projection shard from ``src_coord`` to ``dst_coord``."""
    spec = ttnn.TensorSpec(
        shape=ttnn.Shape([HIDDEN, INTER]),
        dtype=ttnn.bfloat4_b,
        layout=ttnn.TILE_LAYOUT,
        memory_config=routed_expert_weight_memory_config(mesh_device, INTER, True),
    )
    src, dst = (ttnn.allocate_tensor_on_device(spec, mesh_device) for _ in range(2))
    grid = mesh_device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    ready, done = (ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(2))
    args = (src, dst, ttnn.MeshCoordinate(src_coord), ttnn.MeshCoordinate(dst_coord), ready, done)
    ttnn.experimental.deepseek_prefill.move_expert_slot(*args, num_links=num_links)
    ttnn.synchronize_device(mesh_device)
    start = time.perf_counter()
    for _ in range(MOVES):
        ttnn.experimental.deepseek_prefill.move_expert_slot(*args, num_links=num_links)
    ttnn.synchronize_device(mesh_device)
    return (time.perf_counter() - start) / MOVES, spec.compute_packed_buffer_size_bytes()


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_move_expert_slot_rate(mesh_device, device_params):
    cases = [(name, src, dst, links) for links in (1, 2) for name, src, dst in ROUTES]
    cases.append(("local", (0, 0), (0, 0), 1))
    for name, src, dst, links in cases:
        seconds, nbytes = time_moves(mesh_device, src, dst, links)
        lanes = "one lane per bank" if src == dst else f"links={links}"
        logger.info(
            f"[ergo-pf] move_expert_slot {name} {lanes} {src}->{dst}: {nbytes / 2**20:.2f} MiB in "
            f"{seconds * 1e6:.1f} us = {nbytes / seconds / 1e9:.2f} GB/s"
        )
