#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Triage app: puts the tensors of device_tensor_cases.py on every chip, prints their ids as TENSOR_LINEs, leaves an
op running for good, prints READY_LINE, and holds the device until SIGINT. Needs TT_METAL_ALLOCATOR_MODE_HYBRID=1.
"""

import ctypes
import os
import signal
import time

import torch
import ttnn

import device_tensor_cases as cases

HOLD_SECONDS = 1800
# Takes L1 on core 0,0 alone, so that a per-core allocated tensor gets another address there than on its other cores.
SPACER = cases.Case("spacer", "UINT32", "ROW_MAJOR", (1, 40), "L1", "HEIGHT_SHARDED", (1, 40), (1, 1), per_core=True)


def types(data_type: str) -> tuple:
    """The torch and ttnn types of a data type as triage prints it. A bfloat16 tensor is made from float32."""
    torch_type = "float32" if data_type == "BFLOAT16" else data_type.lower()
    return getattr(torch, torch_type), getattr(ttnn, data_type.lower())


def memory_config(case: cases.Case) -> ttnn.MemoryConfig:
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
        getattr(ttnn.TensorMemoryLayout, case.sharding),
        buffer_type,
        ttnn.ShardSpec(grid, case.shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    if case.per_core:
        config.experimental_set_per_core_allocation(True)
    return config


def allocate(mesh, case: cases.Case) -> ttnn.Tensor:
    torch_type, ttnn_type = types(case.data_type)
    data = torch.tensor(cases.values(case), dtype=torch_type).reshape(case.shape)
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
    print(f"{cases.TENSOR_LINE} {name} {tensor.tensor_id}", flush=True)
    return tensor


def plant(mesh, case: cases.Case, name: str | None = None) -> ttnn.Tensor:
    return announce(name or case.name, allocate(mesh, case))


def per_core_view(mesh, owner: ttnn.Tensor, case: cases.Case, rows: int) -> ttnn.Tensor:
    """A view of the owner's first rows on the owner's grid, so the cores past them hold no data."""
    _, ttnn_type = types(case.data_type)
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
    tensors = {
        name: allocate(mesh, cases.SMALL)
        for name in (cases.NAMED_BY_COMPILE_ARG, cases.NAMED_BY_CORE_ARG, cases.NAMED_REPLACED)
    }
    core = ttnn.CoreCoord(0, 0)
    kept = []

    def launch(common_arg_tensor: ttnn.Tensor) -> None:
        kernel = ttnn.KernelDescriptor(
            kernel_source=EMPTY_KERNEL,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
            config=ttnn.ReaderConfigDescriptor(),
            blaze_named_compile_time_args=[
                (cases.NAMED_ARGS[cases.NAMED_BY_COMPILE_ARG], tensors[cases.NAMED_BY_COMPILE_ARG].buffer_address()),
            ],
        )
        kernel.blaze_named_common_runtime_args = [
            (cases.NAMED_ARGS[cases.NAMED_BY_COMMON_ARG], common_arg_tensor.buffer_address())
        ]
        kernel.blaze_named_per_core_runtime_args = [
            (cases.NAMED_ARGS[cases.NAMED_BY_CORE_ARG], {core: tensors[cases.NAMED_BY_CORE_ARG].buffer_address()}),
        ]
        # generic_op takes an input and an output.
        io_tensors = [allocate(mesh, cases.SMALL), allocate(mesh, cases.SMALL)]
        ttnn.generic_op(io_tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[], semaphores=[]))
        ttnn.synchronize_device(mesh)
        kept.extend(io_tensors)

    launch(tensors[cases.NAMED_REPLACED])
    tensors[cases.NAMED_BY_COMMON_ARG] = allocate(mesh, cases.SMALL)
    launch(tensors[cases.NAMED_BY_COMMON_ARG])  # the same program again, with another tensor for its common arg
    for name, tensor in tensors.items():
        announce(name, tensor)
    return [*tensors.values(), *kept]


def start_running_op(mesh, per_core) -> list:
    """Leave an op running for good, and return its tensors. Nothing queued after it runs, so it goes last."""
    running_input = plant(mesh, cases.RUNNING_INPUT)
    added = announce(cases.ADDED, ttnn.add(running_input, running_input))
    # A new id, as ttnn's logging mode gives every op output: the op below still lists it by the id it was made with.
    added.tensor_id = cases.NEW_ID + 1
    reshaped = announce(cases.RESHAPED, ttnn.reshape(ttnn.add(running_input, running_input), cases.RESHAPED_SHAPE))
    nan_values = torch.tensor(cases.running_nan_values(), dtype=torch.float32).reshape(cases.RUNNING_NAN.shape)
    nan_input = ttnn.from_torch(nan_values, dtype=ttnn.float32, device=mesh)
    announce(cases.RUNNING_NAN.name, nan_input)
    output = plant(mesh, cases.RUNNING_OUTPUT)
    (arg_name, arg_case), (blaze_arg_name, blaze_arg_case) = cases.NAMED_ARG, cases.BLAZE_NAMED_ARG
    named = plant(mesh, arg_case)
    blaze_named = plant(mesh, blaze_arg_case)
    core = ttnn.CoreCoord(*cases.RUNNING_CORE)
    kernel = ttnn.KernelDescriptor(
        kernel_source=SPINNING_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
        named_compile_time_args=[(arg_name, named.buffer_address())],
        config=ttnn.ReaderConfigDescriptor(),
        blaze_named_compile_time_args=[(blaze_arg_name, blaze_named.buffer_address())],
    )
    # The last io tensor is the output.
    io_tensors = [added, nan_input, per_core, output]
    ttnn.generic_op(io_tensors, ttnn.ProgramDescriptor(kernels=[kernel], cbs=[], semaphores=[]))
    return [running_input, added, reshaped, nan_input, output, named, blaze_named]


def main() -> None:
    # Die with the test that started this app, so a test run that crashes does not keep the device.
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    mesh = ttnn.open_mesh_device()

    tensors = [allocate(mesh, SPACER)]
    planted = {case.name: plant(mesh, case) for case in [*cases.INTERLEAVED, *cases.SHARDED]}
    tensors += planted.values()

    freed = plant(mesh, cases.SMALL, cases.FREED)
    ttnn.deallocate(freed)
    tensors.append(freed)
    plant(mesh, cases.SMALL, cases.DELETED)  # dropped right away
    renamed = announce(cases.RENAMED, allocate(mesh, cases.SMALL))
    renamed.tensor_id = cases.NEW_ID
    tensors.append(announce(cases.RENAMED_NEW_ID, renamed))

    # New values written into its buffer after it was made, as blaze writes weights: the dump must show them.
    copied = plant(mesh, cases.SMALL, cases.COPIED)
    torch_type, ttnn_type = types(cases.SMALL.data_type)
    new_values = torch.tensor(cases.copied_values(), dtype=torch_type).reshape(cases.SMALL.shape)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(new_values, dtype=ttnn_type), copied)
    tensors.append(copied)

    # A reshape view owns no memory: it is dumped while the memory it reads is allocated.
    live_owner = allocate(mesh, cases.SMALL)
    tensors += [live_owner, announce(cases.VIEW, ttnn.reshape(live_owner, cases.VIEW_SHAPE))]
    owner = allocate(mesh, cases.SMALL)
    tensors.append(announce(cases.VIEW_OF_FREED, ttnn.reshape(owner, cases.VIEW_SHAPE)))
    ttnn.deallocate(owner)
    written_owner = allocate(mesh, cases.SMALL)
    written_view = announce(cases.WRITTEN_VIEW, ttnn.reshape(written_owner, cases.VIEW_SHAPE))
    view_values = ttnn.from_torch(new_values.reshape(cases.VIEW_SHAPE), dtype=ttnn_type)
    ttnn.copy_host_to_device_tensor(view_values, written_view)
    tensors += [written_owner, written_view]

    # The op replaces the storage of its out= tensor with its result's.
    source = ttnn.from_torch(
        torch.tensor(cases.accumulated_input(), dtype=torch.float32).reshape(cases.ACCUMULATED_SHAPE),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
    )
    accumulated = announce(cases.ACCUMULATED, ttnn.zeros_like(source))
    ttnn.cumsum(source, 0, out=accumulated)
    tensors += [source, accumulated]

    view_args = (planted[cases.PER_CORE_VIEW_OWNER.name], cases.PER_CORE_VIEW_OWNER, cases.PER_CORE_VIEW_ROWS)
    tensors.append(announce(cases.PER_CORE_VIEW, per_core_view(mesh, *view_args)))
    # Freed while held; a tensor made after it may get its memory or its buffer object's address.
    freed_view = announce(cases.FREED_PER_CORE_VIEW, per_core_view(mesh, *view_args))
    ttnn.deallocate(freed_view)
    tensors += [freed_view, allocate(mesh, cases.SMALL)]

    # Under graph capture without dispatch, a tensor gets no device memory, and a new id: print every id given meanwhile.
    before = ttnn._ttnn.fetch_and_increment_tensor_id()
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        tensors.append(allocate(mesh, cases.SMALL))
    finally:
        ttnn.graph.end_graph_capture()
    after = ttnn._ttnn.fetch_and_increment_tensor_id()
    for k, tensor_id in enumerate(range(before + 1, after)):
        print(f"{cases.TENSOR_LINE} {cases.CAPTURED}_{k} {tensor_id}", flush=True)

    # On a submesh that is then closed, which frees its memory. Never written, so the close sends nothing to the device;
    # in DRAM, since an L1 buffer would stay reserved after it.
    submesh = mesh.create_submesh(ttnn.MeshShape(1, 1))
    spec = ttnn.TensorSpec(list(cases.SMALL.shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, memory_config(cases.SMALL))
    tensors.append(announce(cases.CLOSED_SUBMESH, ttnn.allocate_tensor_on_device(spec, submesh)))
    ttnn.close_mesh_device(submesh)

    tensors += run_named_op(mesh)
    tensors += start_running_op(mesh, planted[cases.PER_CORE_VIEW_OWNER.name])
    print(cases.READY_LINE, flush=True)

    # The test stops this app with SIGINT (KeyboardInterrupt).
    try:
        time.sleep(HOLD_SECONDS)
    except KeyboardInterrupt:
        pass
    os._exit(0)  # closing the device would wait for the op forever


if __name__ == "__main__":
    main()
