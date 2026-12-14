#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Triage app: puts tensors holding known values on the device, so dump_tensors has live state to read.

The tensors and their values are listed in device_tensor_cases.py. Every chip of the machine is opened, so on a
multi-chip machine each chip holds the same tensors. The Inspector records every device tensor; the app prints each
one's id as a TENSOR_LINE, including those that must not be dumped because their memory is gone.

It then leaves an op running for good (see RUNNING_CORE in device_tensor_cases.py), so that tt-triage finds it
running and can name the tensors it uses.

Needs TT_METAL_ALLOCATOR_MODE_HYBRID=1 for the per-core allocated tensor. Prints READY_LINE once the tensors
are on the device, then holds the device open until SIGINT.
"""

import ctypes
import os
import signal
import time

import torch
import ttnn

from device_tensor_cases import (
    ACCUMULATED,
    ADDED,
    BLAZE_NAMED_ARG,
    NAMED_ARG,
    NAMED_ARGS,
    NAMED_BY_COMMON_ARG,
    NAMED_BY_COMPILE_ARG,
    NAMED_BY_CORE_ARG,
    NAMED_LINE,
    NAMED_REPLACED,
    BASE_NAMED_ARG,
    RUNNING_CORE,
    RUNNING_INPUT,
    RUNNING_NAN,
    RUNNING_OUTPUT,
    RUNNING_WEIGHT,
    ACCUMULATED_SHAPE,
    CAPTURED,
    CLOSED_SUBMESH,
    COPIED,
    DELETED,
    FREED,
    FREED_PER_CORE_VIEW,
    NEW_ID,
    RENAMED,
    RENAMED_NEW_ID,
    RESHAPED,
    RESHAPED_SHAPE,
    INTERLEAVED,
    PER_CORE_VIEW,
    PER_CORE_VIEW_OWNER,
    PER_CORE_VIEW_ROWS,
    READY_LINE,
    SHARDED,
    SMALL,
    TENSOR_LINE,
    VIEW,
    VIEW_OF_FREED,
    VIEW_SHAPE,
    WRITTEN_VIEW,
    Case,
    accumulated_input,
    copied_values,
    running_nan_values,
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


def announce(name: str, tensor: ttnn.Tensor) -> ttnn.Tensor:
    """Print the tensor's id, which the test looks it up by."""
    print(f"{TENSOR_LINE} {name} {tensor.tensor_id}", flush=True)
    return tensor


def plant(mesh, case: Case, name: str | None = None) -> ttnn.Tensor:
    """Put the case's tensor on the device and print its id."""
    return announce(name or case.name, allocate(mesh, case))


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


# Spins, so that its op never finishes.
SPINNING_KERNEL = """
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    while (true) {
        asm volatile("" ::: "memory");
    }
}
"""


# Returns right away: its op is done before the app is ready.
EMPTY_KERNEL = """
#include "api/dataflow/dataflow_api.h"

void kernel_main() {}
"""


def run_named_op(mesh) -> list:
    """Run an op to its end twice, its kernel getting tensors' addresses as named args, and make a tensor between the
    launches. Return the tensors that must stay alive."""
    tensors = {name: allocate(mesh, SMALL) for name in (NAMED_BY_COMPILE_ARG, NAMED_BY_CORE_ARG, NAMED_REPLACED)}
    core = ttnn.CoreCoord(0, 0)
    kept = []

    def launch(common_arg_tensor: ttnn.Tensor) -> None:
        kernel = ttnn.KernelDescriptor(
            kernel_source=EMPTY_KERNEL,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
            config=ttnn.ReaderConfigDescriptor(),
            blaze_named_compile_time_args=[
                (NAMED_ARGS[NAMED_BY_COMPILE_ARG], tensors[NAMED_BY_COMPILE_ARG].buffer_address()),
            ],
        )
        kernel.blaze_named_common_runtime_args = [(NAMED_ARGS[NAMED_BY_COMMON_ARG], common_arg_tensor.buffer_address())]
        kernel.blaze_named_per_core_runtime_args = [
            (NAMED_ARGS[NAMED_BY_CORE_ARG], {core: tensors[NAMED_BY_CORE_ARG].buffer_address()}),
        ]
        io_tensors = [allocate(mesh, SMALL), allocate(mesh, SMALL)]  # generic_op takes an input and an output
        ttnn.generic_op(io_tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[], semaphores=[]))
        ttnn.synchronize_device(mesh)
        kept.extend(io_tensors)

    launch(tensors[NAMED_REPLACED])
    tensors[NAMED_BY_COMMON_ARG] = allocate(mesh, SMALL)
    launch(tensors[NAMED_BY_COMMON_ARG])  # the same program again, with another tensor for its common arg
    for name, tensor in tensors.items():
        print(f"{NAMED_LINE} {name} {tensor.tensor_id}", flush=True)
    return [*tensors.values(), *kept]


def start_running_op(mesh, per_core) -> list:
    """Leave an op running for good, and return its tensors. Nothing queued after it runs, so it goes last."""
    running_input = plant(mesh, RUNNING_INPUT)
    added = announce(ADDED, ttnn.add(running_input, running_input))
    # A new id, as ttnn's logging mode gives every op output: the op below still lists it by the id it was made with.
    added.tensor_id = NEW_ID + 1
    reshaped = announce(RESHAPED, ttnn.reshape(ttnn.add(running_input, running_input), RESHAPED_SHAPE))
    nan_values = torch.tensor(running_nan_values(), dtype=torch.float32).reshape(RUNNING_NAN.shape)
    nan_input = ttnn.from_torch(nan_values, dtype=ttnn.float32, device=mesh)
    announce(RUNNING_NAN.name, nan_input)
    weight = plant(mesh, RUNNING_WEIGHT)
    output = plant(mesh, RUNNING_OUTPUT)
    (arg_name, arg_case), (blaze_arg_name, blaze_arg_case) = NAMED_ARG, BLAZE_NAMED_ARG
    named = plant(mesh, arg_case)
    blaze_named = plant(mesh, blaze_arg_case)
    base_named = plant(mesh, BASE_NAMED_ARG[1])
    core = ttnn.CoreCoord(*RUNNING_CORE)
    kernel = ttnn.KernelDescriptor(
        kernel_source=SPINNING_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
        named_compile_time_args=[(arg_name, named.buffer_address())],
        config=ttnn.ReaderConfigDescriptor(),
        blaze_named_compile_time_args=[
            (blaze_arg_name, blaze_named.buffer_address()),
            (BASE_NAMED_ARG[0], base_named.buffer_address()),
        ],
    )
    # The last io tensor is the output.
    io_tensors = [added, weight, nan_input, per_core, output]
    ttnn.generic_op(io_tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[], semaphores=[]))
    return [running_input, added, reshaped, weight, nan_input, output, named, blaze_named, base_named]


def main() -> None:
    # Die with the test that started this app, so a test run that crashes does not keep the device.
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    mesh = ttnn.open_mesh_device()

    tensors = [allocate(mesh, SPACER)]
    planted = {case.name: plant(mesh, case) for case in [*INTERLEAVED, *SHARDED]}
    tensors += planted.values()

    freed = plant(mesh, SMALL, FREED)
    ttnn.deallocate(freed)
    tensors.append(freed)
    plant(mesh, SMALL, DELETED)  # dropped right away
    renamed = announce(RENAMED, allocate(mesh, SMALL))
    renamed.tensor_id = NEW_ID
    tensors.append(announce(RENAMED_NEW_ID, renamed))

    # Writing new values moves the tensor's memory to a new buffer object.
    copied = plant(mesh, SMALL, COPIED)
    torch_type, ttnn_type = TYPES[SMALL.data_type]
    new_values = torch.tensor(copied_values(), dtype=torch_type).reshape(SMALL.shape)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(new_values, dtype=ttnn_type), copied)
    tensors.append(copied)

    # A reshape view owns no memory: it is dumped while the memory it reads is allocated.
    live_owner = allocate(mesh, SMALL)
    tensors += [live_owner, announce(VIEW, ttnn.reshape(live_owner, VIEW_SHAPE))]
    owner = allocate(mesh, SMALL)
    tensors.append(announce(VIEW_OF_FREED, ttnn.reshape(owner, VIEW_SHAPE)))
    ttnn.deallocate(owner)
    written_owner = allocate(mesh, SMALL)
    written_view = announce(WRITTEN_VIEW, ttnn.reshape(written_owner, VIEW_SHAPE))
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(new_values.reshape(VIEW_SHAPE), dtype=ttnn_type), written_view)
    tensors += [written_owner, written_view]

    # The op replaces the storage of its out= tensor with its result's.
    source = ttnn.from_torch(
        torch.tensor(accumulated_input(), dtype=torch.float32).reshape(ACCUMULATED_SHAPE),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
    )
    accumulated = announce(ACCUMULATED, ttnn.zeros_like(source))
    ttnn.cumsum(source, 0, out=accumulated)
    tensors += [source, accumulated]

    owner_case = next(case for case in SHARDED if case.name == PER_CORE_VIEW_OWNER)
    spare_core_view = per_core_view(mesh, planted[owner_case.name], owner_case, PER_CORE_VIEW_ROWS)
    tensors.append(announce(PER_CORE_VIEW, spare_core_view))
    # Freed while held; a tensor made after it may get its memory or its buffer object's address.
    freed_view = announce(
        FREED_PER_CORE_VIEW, per_core_view(mesh, planted[owner_case.name], owner_case, PER_CORE_VIEW_ROWS)
    )
    ttnn.deallocate(freed_view)
    tensors += [freed_view, allocate(mesh, SMALL)]

    # Under graph capture without dispatch, a tensor gets no device memory, and a new id: print every id given meanwhile.
    before = ttnn._ttnn.fetch_and_increment_tensor_id()
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        tensors.append(allocate(mesh, SMALL))
    finally:
        ttnn.graph.end_graph_capture()
    after = ttnn._ttnn.fetch_and_increment_tensor_id()
    for k, tensor_id in enumerate(range(before + 1, after)):
        print(f"{TENSOR_LINE} {CAPTURED}_{k} {tensor_id}", flush=True)

    # On a submesh that is then closed, which frees its memory. Never written, so the close sends nothing to the device;
    # in DRAM, since an L1 buffer would stay reserved after it.
    submesh = mesh.create_submesh(ttnn.MeshShape(1, 1))
    spec = ttnn.TensorSpec(list(SMALL.shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, memory_config(SMALL))
    tensors.append(announce(CLOSED_SUBMESH, ttnn.allocate_tensor_on_device(spec, submesh)))
    ttnn.close_mesh_device(submesh)

    tensors += run_named_op(mesh)

    ttnn.synchronize_device(mesh)
    tensors += start_running_op(mesh, planted[PER_CORE_VIEW_OWNER])
    print(READY_LINE, flush=True)

    # The test stops this app with SIGINT (KeyboardInterrupt).
    try:
        time.sleep(HOLD_SECONDS)
    except KeyboardInterrupt:
        pass
    os._exit(0)  # closing the device would wait for the op forever


if __name__ == "__main__":
    main()
