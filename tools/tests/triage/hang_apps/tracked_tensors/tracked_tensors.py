#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Triage app: tracks tensors holding known values, so dump_tracked_tensors has live state to read.

Nothing hangs here: the dump only needs the tensors to be allocated. The tensors and their values are listed
in tracked_tensor_cases.py. Every chip of the machine is opened, so on a multi-chip machine each chip holds the
same tensors. The app also checks that tracking a tensor that is not on a device is refused, and stops if it is not.

Needs TT_METAL_ALLOCATOR_MODE_HYBRID=1 for the per-core allocated tensor. Prints READY_LINE once the tensors
are on the device, then holds the device open until SIGINT.
"""

import ctypes
import signal
import time

import torch
import ttnn

from tracked_tensor_cases import (
    CLOSED_SUBMESH,
    COPIED,
    COPIED_UNTRACKED,
    FREED,
    INTERLEAVED,
    NAME_PREFIX,
    OLD_NAME,
    PER_CORE_VIEW,
    PER_CORE_VIEW_OWNER,
    PER_CORE_VIEW_ROWS,
    READY_LINE,
    RENAMED,
    SHARDED,
    SHORT_LIVED_VIEW,
    SMALL,
    UNDECODED,
    UNTRACKED,
    VIEW_OF_FREED,
    VIEW_SHAPE,
    Case,
    copied_values,
    values,
)

TYPES = {
    "UINT8": (torch.uint8, ttnn.uint8),
    "INT8": (torch.int8, ttnn.int8),
    "UINT16": (torch.uint16, ttnn.uint16),
    "UINT32": (torch.uint32, ttnn.uint32),
    "INT32": (torch.int32, ttnn.int32),
    "FLOAT32": (torch.float32, ttnn.float32),
    "BFLOAT16": (torch.float32, ttnn.bfloat16),
    "BFLOAT8_B": (torch.float32, ttnn.bfloat8_b),
}
SHARDED_LAYOUTS = {
    "HEIGHT_SHARDED": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    "WIDTH_SHARDED": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    "BLOCK_SHARDED": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
}
HOLD_SECONDS = 1800
# Takes L1 on core 0,0 alone, so that a per-core allocated tensor gets another address there than on its other cores.
SPACER = Case("spacer", "UINT32", "ROW_MAJOR", (1, 40), "L1", "HEIGHT_SHARDED", (1, 40), (1, 1), per_core=True)


def memory_config(case: Case) -> ttnn.MemoryConfig:
    buffer_type = ttnn.BufferType.DRAM if case.buffer == "DRAM" else ttnn.BufferType.L1
    if case.sharding is None:
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
    last_core = ttnn.CoreCoord(case.shard_grid[0] - 1, case.shard_grid[1] - 1)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), last_core)})
    if case.sharding == "ND_SHARDED":
        return ttnn.MemoryConfig(
            buffer_type=buffer_type,
            nd_shard_spec=ttnn.NdShardSpec(
                shard_shape=[1] * (len(case.shape) - 2) + list(case.shard_shape),
                grid=grid,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
            ),
        )
    config = ttnn.MemoryConfig(
        SHARDED_LAYOUTS[case.sharding],
        buffer_type,
        ttnn.ShardSpec(grid, case.shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    if case.per_core:
        config.experimental_set_per_core_allocation(True)
    return config


def allocate(mesh, case: Case) -> ttnn.Tensor:
    """Put the case's tensor on the device."""
    torch_type, ttnn_type = TYPES[case.data_type]
    data = torch.tensor(values(case), dtype=torch_type).reshape(case.shape)
    layout = ttnn.TILE_LAYOUT if case.layout == "TILE" else ttnn.ROW_MAJOR_LAYOUT
    if case.single_device:
        host = ttnn.from_torch(data, dtype=ttnn_type, layout=layout)
        coord = ttnn.MeshCoordinate(0, 0)
        tensor = ttnn._ttnn.tensor.experimental_to_single_device(host, mesh, coord, memory_config(case))
        assert tensor.device_coords() == [coord], f"{case.name} is not on one device"
        return tensor
    tensor = ttnn.from_torch(
        data,
        dtype=ttnn_type,
        layout=layout,
        tile=ttnn.Tile(case.tile, transpose_tile=case.transpose_tile) if case.tile else None,
        device=mesh,
        memory_config=memory_config(case),
    )
    assert tensor.memory_config().experimental_is_per_core_allocation() == case.per_core
    assert tensor.tile.transpose_within_face == case.transpose_tile, f"{case.name} lost its transposed tile"
    return tensor


def plant(mesh, case: Case, name: str | None = None) -> ttnn.Tensor:
    """Put the case's tensor on the device and track it."""
    tensor = allocate(mesh, case)
    tracked = ttnn.experimental.inspector.track_tensor(tensor, name=NAME_PREFIX + (name or case.name))
    assert tracked, f"{name or case.name} was not tracked"
    return tensor


def per_core_view(mesh, owner: ttnn.Tensor, case: Case, rows: int) -> ttnn.Tensor:
    """A view of the owner's first rows on the owner's grid, so the cores past them hold no data."""
    _, ttnn_type = TYPES[case.data_type]
    spec = ttnn.TensorSpec([rows, case.shape[1]], ttnn_type, ttnn.ROW_MAJOR_LAYOUT, memory_config(case))
    coord = ttnn.MeshCoordinate(0, 0)
    row_bytes = case.shape[1] * owner.element_size()
    spans = {
        ttnn.CoreCoord(x, 0): ttnn.NodeLocalSpan(
            owner.experimental_per_core_buffer_address(coord, ttnn.CoreCoord(x, 0)), row_bytes
        )
        for x in range(rows)
    }
    memory = ttnn.PerNodeMeshDeviceMemorySpan({coord: ttnn.PerNodeDeviceLocalMemorySpan(spans)})
    return ttnn.experimental_create_sram_tensor_view(mesh, spec, memory)


def is_refused(action, reason: str) -> bool:
    """Whether the action fails with an error that gives the reason."""
    try:
        action()
    except RuntimeError as error:
        return reason in str(error)
    return False


def main() -> int:
    # Die with the test that started this app, so a test run that crashes does not keep the device.
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    mesh = ttnn.open_mesh_device()
    inspector = ttnn.experimental.inspector

    tensors = [allocate(mesh, SPACER)]
    planted = {case.name: plant(mesh, case) for case in [*INTERLEAVED, *SHARDED, UNDECODED]}
    tensors += planted.values()

    freed = plant(mesh, SMALL, FREED)
    ttnn.deallocate(freed)
    host = ttnn.from_torch(torch.zeros(2, 8, dtype=torch.int32), dtype=ttnn.uint32)
    # A tensor that is not on a device is refused, with an error that names it and says why.
    assert is_refused(
        lambda: inspector.track_tensor(freed, name=NAME_PREFIX + FREED), f"'{NAME_PREFIX}{FREED}' has been deallocated"
    ), "Freed tensor not refused"
    assert is_refused(
        lambda: inspector.track_tensor(host, name=NAME_PREFIX + "host"), f"'{NAME_PREFIX}host' is on the host"
    ), "Host tensor not refused"
    # Untracking them is not an error: they are not tracked.
    inspector.untrack_tensor(freed)
    inspector.untrack_tensor(host)

    untracked = plant(mesh, SMALL, UNTRACKED)
    inspector.untrack_tensor(untracked)

    renamed = plant(mesh, SMALL, OLD_NAME)
    tracked_again = inspector.track_tensor(renamed, name=NAME_PREFIX + RENAMED)
    assert tracked_again, f"{RENAMED} was not tracked"
    tensors += [untracked, renamed]

    # Writing new values moves the tensor's memory to a new buffer object.
    copied = plant(mesh, SMALL, COPIED)
    copied_untracked = plant(mesh, SMALL, COPIED_UNTRACKED)
    torch_type, ttnn_type = TYPES[SMALL.data_type]
    new_values = torch.tensor(copied_values(), dtype=torch_type).reshape(SMALL.shape)
    for tensor in (copied, copied_untracked):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(new_values, dtype=ttnn_type), tensor)
    inspector.untrack_tensor(copied_untracked)
    tensors += [copied, copied_untracked]

    # A reshape view owns no memory: it is tracked while its owner's memory is.
    owner = allocate(mesh, SMALL)
    view = ttnn.reshape(owner, VIEW_SHAPE)
    assert inspector.track_tensor(view, name=NAME_PREFIX + VIEW_OF_FREED), f"{VIEW_OF_FREED} was not tracked"
    ttnn.deallocate(owner)
    live_owner = allocate(mesh, SMALL)
    short_lived = inspector.track_tensor(ttnn.reshape(live_owner, VIEW_SHAPE), name=NAME_PREFIX + SHORT_LIVED_VIEW)
    assert short_lived, f"{SHORT_LIVED_VIEW} was not tracked"
    tensors += [view, live_owner]

    owner_case = next(case for case in SHARDED if case.name == PER_CORE_VIEW_OWNER)
    spare_core_view = per_core_view(mesh, planted[owner_case.name], owner_case, PER_CORE_VIEW_ROWS)
    assert inspector.track_tensor(spare_core_view, name=NAME_PREFIX + PER_CORE_VIEW), f"{PER_CORE_VIEW} was not tracked"
    tensors.append(spare_core_view)

    # Under graph capture without dispatch, a tensor gets no device memory, so tracking it is refused.
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        captured = allocate(mesh, SMALL)
        refused = not inspector.track_tensor(captured, name=NAME_PREFIX + "captured")
    finally:
        ttnn.graph.end_graph_capture()
    assert refused, "A tensor allocated under graph capture was tracked"

    # On a submesh that is then closed: the close frees its memory, so it is not dumped, and the tensors above still
    # are. Never written, so the close sends nothing to the device. In DRAM: an L1 buffer would stay reserved after it.
    submesh = mesh.create_submesh(ttnn.MeshShape(1, 1))
    spec = ttnn.TensorSpec(list(SMALL.shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, memory_config(SMALL))
    tensors.append(ttnn.allocate_tensor_on_device(spec, submesh))
    assert inspector.track_tensor(tensors[-1], name=NAME_PREFIX + CLOSED_SUBMESH), f"{CLOSED_SUBMESH} was not tracked"
    ttnn.close_mesh_device(submesh)
    assert not inspector.track_tensor(tensors[-1], name=NAME_PREFIX + CLOSED_SUBMESH), "Tracked on a closed submesh"

    ttnn.synchronize_device(mesh)
    print(READY_LINE, flush=True)

    # The test stops this app with SIGINT (KeyboardInterrupt).
    try:
        time.sleep(HOLD_SECONDS)
    except KeyboardInterrupt:
        pass
    tensors.clear()
    del freed, host, untracked, renamed, submesh
    ttnn.close_mesh_device(mesh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
