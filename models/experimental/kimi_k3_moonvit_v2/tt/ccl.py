# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ring setup for sequence parallelism.

`ParallelFactor` names how many devices a dimension is split over and along which mesh axis.
`TT_CCL` owns what ring attention needs across calls: `num_links`, the topology, and per slot a set of
global semaphores and a pair of persistent K/V gather buffers. Semaphores are hardware resources, so
one `TT_CCL` is built per mesh and shared by every layer.

Why slots: `ring_joint_scaled_dot_product_attention` has no start barrier. A device's K/V all-gather
writes its shard into its neighbours' gather buffers and increments their semaphores as soon as the
op starts, and each device zeroes its own semaphores when it finishes. A device that is one call
ahead of a neighbour would overwrite K/V the neighbour is still reading, and could have its
increments wiped by the neighbour's end-of-op reset (the neighbour then hangs on the next call). If
consecutive calls use different slots this cannot happen: to start the call after next, a device
must have finished the next call, which needs every neighbour's shard for it, so every neighbour has
finished the current call.

Each layer's slot is fixed when the model is built (`ccl_slot_for_layer`), not picked per call: a trace
records the slot of each call, so a slot that depended on how many calls ran before would differ
between traced and untraced runs, and an odd number of calls per trace would put the last call of
one replay and the first of the next on the same slot.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import ttnn

# Semaphores per ring attention call: one per all-gather direction (forward, backward).
RING_ATTENTION_SEMAPHORES = 2
# The ring: 4 Blackhole chips along one mesh axis, 2 links between neighbours. `FABRIC_2D_TORUS_X`, not
# `FABRIC_1D_RING`, because a 1D ring cannot route the wraparound link of a LoudBox or Galaxy row.
RING_FABRIC_CONFIG = ttnn.FabricConfig.FABRIC_2D_TORUS_X
RING_NUM_LINKS = 2
# Fabric packets of up to 15232 bytes, the Blackhole maximum (14 Bfp8_b tiles), instead of the default 4352. The ring
# attention's K/V all-gather moves each chip's whole padded K and V on every call; in a sweep on a LoudBox ring the op
# was faster with the larger packets, most of all at small images, and its outputs were unchanged.
RING_MAX_PACKET_PAYLOAD_BYTES = 15232
# Slots for the encoder's layers: alternating 0, 1, and the last layer on 2 when the count is odd.
CCL_SLOTS = 3


def ccl_slot_for_layer(layer: int, num_layers: int) -> int:
    """The slot of `layer` out of `num_layers` ring attention calls per forward, such that any two
    consecutive calls use different slots, including the last call of one forward and the first of
    the next. A single call per forward always uses slot 0: back-to-back forwards then share it."""
    if not 0 <= layer < num_layers:
        raise ValueError(f"layer {layer} not in [0, {num_layers})")
    if num_layers % 2 == 1 and num_layers > 1 and layer == num_layers - 1:
        return 2
    return layer % 2


def ring_fabric_router_config() -> ttnn.FabricRouterConfig:
    """The fabric router config to open the ring's mesh with (`ttnn.set_fabric_config(..., router_config=...)`):
    packets of up to `RING_MAX_PACKET_PAYLOAD_BYTES`."""
    config = ttnn.FabricRouterConfig()
    config.max_packet_payload_size_bytes = RING_MAX_PACKET_PAYLOAD_BYTES
    return config


def check_ring(mesh_device: ttnn.MeshDevice, mesh_axis: int) -> None:
    """Raise ValueError unless `mesh_device` is one row of chips along `mesh_axis`, wired as a ring. The row's
    width is the caller's to check.

    On a ring every chip reaches its two neighbours through different ethernet directions. On a line the end
    chips have one neighbour, so the fabric routes the wraparound hop out through the same direction as the
    inward hop, and ring attention then waits forever on data that never arrives. The fabric type does not tell
    the two apart: a Galaxy ring of 4 opens as a 2x2 MESH, the same type as a line."""
    shape = tuple(mesh_device.shape)
    width = shape[mesh_axis]
    if math.prod(shape) != width:
        raise ValueError(f"ring attention runs on one row of chips along mesh axis {mesh_axis}, got a {shape} mesh")
    coords = [[0, 0] for _ in range(width)]
    for column, coord in enumerate(coords):
        coord[mesh_axis] = column
    nodes = [mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord)) for coord in coords]
    for column in range(width):
        forward = ttnn.get_eth_forwarding_direction(mesh_device, nodes[column], nodes[(column + 1) % width])
        backward = ttnn.get_eth_forwarding_direction(mesh_device, nodes[column], nodes[(column - 1) % width])
        if forward is None or backward is None or forward == backward:
            raise ValueError(
                f"the {width} chips along mesh axis {mesh_axis} are not wired as a ring: chip {column} reaches "
                f"chips {(column + 1) % width} and {(column - 1) % width} through ethernet directions {forward} "
                f"and {backward}. Open device ids that form a ring"
            )


class ParallelFactor(NamedTuple):
    factor: int
    mesh_axis: int


class TT_CCL:
    def __init__(self, mesh_device: ttnn.MeshDevice, *, num_links: int, topology: ttnn.Topology) -> None:
        self.mesh_device = mesh_device
        self.num_links = num_links
        self.topology = topology

        # Sub-device 0 is the whole worker grid; no sub-device manager is loaded.
        self.sub_device_id = ttnn.SubDeviceId(0)
        self._semaphores: dict[int, list[ttnn.GlobalSemaphore]] = {}
        self._buffers: dict[tuple, tuple[ttnn.Tensor, ttnn.Tensor]] = {}

    def ring_attention_semaphores(self, slot: int) -> list[ttnn.GlobalSemaphore]:
        """`RING_ATTENTION_SEMAPHORES` global semaphores for `ring_joint_scaled_dot_product_attention`
        in `slot`, created on first use."""
        _check_slot(slot)
        if slot not in self._semaphores:
            grid = self.mesh_device.compute_with_storage_grid_size()
            cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
            self._semaphores[slot] = [
                ttnn.create_global_semaphore(self.mesh_device, cores, 0) for _ in range(RING_ATTENTION_SEMAPHORES)
            ]
            # Every device must have zeroed its semaphores before any device starts the op, or an
            # increment from a fast neighbour lands first and is overwritten.
            ttnn.synchronize_device(self.mesh_device)
        return self._semaphores[slot]

    def ring_attention_buffers(self, slot: int, shape, dim: int, mesh_axis: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Persistent (K, V) gather buffers in `slot` for K and V shards of `shape`, gathered along
        `dim` over `mesh_axis`; allocated once per slot and shape.

        Allocated uninitialized: the gather overwrites all of it, so no zero fill is needed.
        """
        _check_slot(slot)
        gathered = list(shape)
        gathered[dim] = shape[dim] * tuple(self.mesh_device.shape)[mesh_axis]
        key = (slot, tuple(gathered))
        if key not in self._buffers:
            ttnn.synchronize_device(self.mesh_device)
            self._buffers[key] = tuple(
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape(gathered), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh_device, ttnn.DRAM_MEMORY_CONFIG
                )
                for _ in range(2)
            )
            ttnn.synchronize_device(self.mesh_device)
        return self._buffers[key]


def _check_slot(slot: int) -> None:
    if not 0 <= slot < CCL_SLOTS:
        raise ValueError(f"CCL slot {slot} not in [0, {CCL_SLOTS})")
