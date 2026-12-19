# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""generic_op compiled ahead of time (ttnn.experimental.compile_generic_op) and run with
ttnn.experimental.run_compiled_program, optionally from a kernel config buffer.

The kernel-config-buffer test needs slow dispatch and the HYBRID allocator, both set before pytest
starts: TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_ALLOCATOR_MODE_HYBRID=1.
"""

import os

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

NUM_TILES = 8
TILE_BYTES = 2 * 1024  # one bfloat16 tile
CORES = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))])
SHAPE = [1, NUM_TILES, 32, 32]

needs_kernel_config_buffer = pytest.mark.skipif(
    os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") != "1" or os.environ.get("TT_METAL_ALLOCATOR_MODE_HYBRID") != "1",
    reason="a kernel config buffer needs TT_METAL_SLOW_DISPATCH_MODE=1 and TT_METAL_ALLOCATOR_MODE_HYBRID=1",
)


def make_io(device):
    """Random input data, its DRAM tensor, and an empty DRAM output tensor."""
    data = torch.rand(SHAPE).to(torch.bfloat16)
    input_tensor = ttnn.from_torch(
        data, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(SHAPE), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    return data, input_tensor, output_tensor


def plain_cb():
    return ttnn.CBDescriptor(
        total_size=2 * TILE_BYTES,
        core_ranges=CORES,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=TILE_BYTES)],
    )


def l1_backed_cb(device):
    """CB 0 backed by an L1 tensor sharded over CORES (two tiles per core), and that tensor."""
    shard_spec = ttnn.ShardSpec(CORES, [64, 32], ttnn.ShardOrientation.ROW_MAJOR)
    memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 64 * CORES.num_cores(), 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config
    )
    return ttnn.cb_descriptor_from_sharded_tensor(0, tensor), tensor


def copy_descriptor(input_tensor, output_tensor, cb, compile_time_arg=0):
    """A DRAM-to-DRAM copy of NUM_TILES tiles over CORES: a reader and a writer sharing CB 0 (`cb`).

    `compile_time_arg` is the writer's CB index argument; changing it changes the program cache key."""
    tiles_per_core = NUM_TILES // CORES.num_cores()
    reader_args = ttnn.RuntimeArgs()
    writer_args = ttnn.RuntimeArgs()
    start = 0
    for core_range in CORES.ranges():
        for x in range(core_range.start.x, core_range.end.x + 1):
            for y in range(core_range.start.y, core_range.end.y + 1):
                reader_args[x][y] = [input_tensor.buffer_address(), tiles_per_core, start]
                writer_args[x][y] = [output_tensor.buffer_address(), tiles_per_core, start]
                start += tiles_per_core

    kernels = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow"
    reader = ttnn.KernelDescriptor(
        kernel_source=f"{kernels}/reader_unary_interleaved_start_id.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=CORES,
        compile_time_args=ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args(),
        runtime_args=reader_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=f"{kernels}/writer_unary_interleaved_start_id.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=CORES,
        compile_time_args=[compile_time_arg] + ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args(),
        runtime_args=writer_args,
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=[cb])


def output_of(device, output_tensor):
    ttnn.synchronize_device(device)
    return ttnn.to_torch(output_tensor)


def test_run_compiled_program(device):
    data, input_tensor, output_tensor = make_io(device)
    compiled = ttnn.experimental.compile_generic_op(
        [input_tensor, output_tensor], copy_descriptor(input_tensor, output_tensor, plain_cb())
    )
    assert "GenericOpDeviceOperation" in compiled.operation_name

    # Compiling enqueues nothing.
    ttnn.synchronize_device(device)
    assert not torch.equal(ttnn.to_torch(output_tensor), data)

    ttnn.experimental.run_compiled_program(
        compiled, [input_tensor, output_tensor], copy_descriptor(input_tensor, output_tensor, plain_cb())
    )
    assert torch.equal(output_of(device, output_tensor), data)

    # Run again with other tensors: their addresses are runtime args, so the program is the same.
    other_data, other_input, other_output = make_io(device)
    ttnn.experimental.run_compiled_program(
        compiled, [other_input, other_output], copy_descriptor(other_input, other_output, plain_cb())
    )
    assert torch.equal(output_of(device, other_output), other_data)


def test_compile_leaves_the_program_cache_alone(device):
    """Compiled programs share their program with each other, not with the program cache."""
    device.clear_program_cache()
    data, input_tensor, output_tensor = make_io(device)
    io_tensors = [input_tensor, output_tensor]
    compiled = ttnn.experimental.compile_generic_op(
        io_tensors, copy_descriptor(input_tensor, output_tensor, plain_cb())
    )
    other_data, other_input, other_output = make_io(device)
    other_io = [other_input, other_output]
    other = ttnn.experimental.compile_generic_op(other_io, copy_descriptor(other_input, other_output, plain_cb()))
    assert device.num_program_cache_entries() == 0

    # generic_op of the same key builds its own program, in the program cache.
    generic_data, generic_input, generic_output = make_io(device)
    ttnn.generic_op([generic_input, generic_output], copy_descriptor(generic_input, generic_output, plain_cb()))
    assert device.num_program_cache_entries() == 1
    assert torch.equal(output_of(device, generic_output), generic_data)

    # Compiled programs that share a program each run with their own tensors.
    ttnn.experimental.run_compiled_program(
        compiled, io_tensors, copy_descriptor(input_tensor, output_tensor, plain_cb())
    )
    assert torch.equal(output_of(device, output_tensor), data)
    ttnn.experimental.run_compiled_program(other, other_io, copy_descriptor(other_input, other_output, plain_cb()))
    assert torch.equal(output_of(device, other_output), other_data)


def test_run_rejects_a_different_program(device, expect_error):
    _, input_tensor, output_tensor = make_io(device)
    io_tensors = [input_tensor, output_tensor]
    compiled = ttnn.experimental.compile_generic_op(
        io_tensors, copy_descriptor(input_tensor, output_tensor, plain_cb())
    )

    # A different compile-time arg needs a different program.
    different = copy_descriptor(input_tensor, output_tensor, plain_cb(), compile_time_arg=1)
    with expect_error(RuntimeError, "different program cache key"):
        ttnn.experimental.run_compiled_program(compiled, io_tensors, different)


def test_kernel_config_layout_and_static_circular_buffer_ends(device):
    data, input_tensor, output_tensor = make_io(device)
    io_tensors = [input_tensor, output_tensor]
    descriptor = copy_descriptor(input_tensor, output_tensor, plain_cb())
    compiled = ttnn.experimental.compile_generic_op(io_tensors, descriptor)
    coord = ttnn.MeshCoordinate(0, 0)

    # A reader and a writer with three runtime args each, no semaphores and one CB.
    layout = compiled.kernel_config_layout(coord)
    assert layout.crta_offset - layout.rta_offset >= 2 * 3 * 4
    assert layout.crta_offset <= layout.sem_offset
    assert layout.sem_size == 0
    assert layout.cb_size > 0
    assert layout.kernel_text_size > 0
    assert layout.kernel_text_offset + layout.kernel_text_size == layout.size

    # Nothing persistent sits in L1, so the CB starts where the allocator's L1 does and ends its size above that.
    cb_end = ttnn.get_allocator_base_address(device, ttnn.BufferType.L1) + 2 * TILE_BYTES
    ends = compiled.static_circular_buffer_ends(device, coord)
    assert ends == {ttnn.CoreCoord(0, 0): cb_end, ttnn.CoreCoord(1, 0): cb_end}

    # Running it places the CB where the query said.
    ttnn.experimental.run_compiled_program(compiled, io_tensors, descriptor)
    assert torch.equal(output_of(device, output_tensor), data)
    assert compiled.static_circular_buffer_ends(device, coord) == ends


def test_static_circular_buffer_ends_refuses_a_device_outside_the_mesh(device, expect_error):
    _, input_tensor, output_tensor = make_io(device)
    io_tensors = [input_tensor, output_tensor]
    compiled = ttnn.experimental.compile_generic_op(
        io_tensors, copy_descriptor(input_tensor, output_tensor, plain_cb())
    )
    with expect_error(RuntimeError, "is not in the mesh of shape"):
        compiled.static_circular_buffer_ends(device, ttnn.MeshCoordinate(0, 1))


@needs_kernel_config_buffer
@pytest.mark.parametrize("bottom_up", [False, True])
def test_run_from_kernel_config_buffer(mesh_device, bottom_up):
    data, input_tensor, output_tensor = make_io(mesh_device)
    # A bottom-up buffer takes the bottom of L1, where static CBs go, so the CB lives in an L1 tensor.
    cb, cb_tensor = l1_backed_cb(mesh_device)
    io_tensors = [input_tensor, cb_tensor, output_tensor]
    # A program per device, so a mesh of several devices compiles them in parallel.
    descriptor = ttnn.MeshProgramDescriptor(
        {
            ttnn.MeshCoordinateRange(coord, coord): copy_descriptor(input_tensor, output_tensor, cb)
            for coord in ttnn.MeshCoordinateRange(mesh_device.shape)
        }
    )
    compiled = ttnn.experimental.compile_generic_op(io_tensors, descriptor)
    buffer = ttnn.experimental.create_kernel_config_buffer(mesh_device, compiled, bottom_up=bottom_up)
    assert buffer.max_size > 0

    ttnn.experimental.run_compiled_program(compiled, io_tensors, descriptor, kernel_config_buffer=buffer)
    ttnn.synchronize_device(mesh_device)
    for device_output in ttnn.get_device_tensors(output_tensor):
        assert torch.equal(ttnn.to_torch(device_output), data)


@needs_kernel_config_buffer
def test_kernel_config_buffer_at_addresses(device, expect_error):
    data, input_tensor, output_tensor = make_io(device)
    io_tensors = [input_tensor, output_tensor]
    descriptor = copy_descriptor(input_tensor, output_tensor, plain_cb())
    compiled = ttnn.experimental.compile_generic_op(io_tensors, descriptor)
    coord = ttnn.MeshCoordinate(0, 0)
    core0, core1 = ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0)
    # Each core's binaries go just above its static CB; on core1 a tile higher (a multiple of every alignment), so the
    # two addresses differ.
    ends = compiled.static_circular_buffer_ends(device, coord)
    addresses = {coord: {core0: ends[core0], core1: ends[core1] + TILE_BYTES}}

    buffer = ttnn.experimental.create_kernel_config_buffer(device, compiled, addresses=addresses)
    assert buffer.region(coord, core0).address == ends[core0]
    assert buffer.region(coord, core1).address == ends[core1] + TILE_BYTES
    with expect_error(RuntimeError, "per-core buffer"):
        ttnn.experimental.create_kernel_config_buffer(device, compiled, addresses=addresses)

    ttnn.experimental.run_compiled_program(compiled, io_tensors, descriptor, kernel_config_buffer=buffer)
    output = output_of(device, output_tensor)
    # Freed while the device is open, also when the check below fails and pytest keeps this frame.
    del buffer
    assert torch.equal(output, data)


@needs_kernel_config_buffer
def test_run_from_kernel_config_buffer_shared_program(device):
    """Compiled programs of one key share a program, but each runs from its own kernel config buffer."""
    compiled_programs = []
    for _ in range(2):
        _, input_tensor, output_tensor = make_io(device)
        io_tensors = [input_tensor, output_tensor]
        compiled = ttnn.experimental.compile_generic_op(
            io_tensors, copy_descriptor(input_tensor, output_tensor, plain_cb())
        )
        buffer = ttnn.experimental.create_kernel_config_buffer(device, compiled)
        compiled_programs.append((compiled, buffer))

    # Interleaved, so each run follows one from the other buffer. New random data each run, so a run that wrote nothing
    # cannot pass.
    for compiled, buffer in compiled_programs + compiled_programs:
        data, input_tensor, output_tensor = make_io(device)
        io_tensors = [input_tensor, output_tensor]
        ttnn.experimental.run_compiled_program(
            compiled,
            io_tensors,
            copy_descriptor(input_tensor, output_tensor, plain_cb()),
            kernel_config_buffer=buffer,
        )
        assert torch.equal(output_of(device, output_tensor), data)


@skip_for_slow_dispatch()
@pytest.mark.parametrize("device_params", [{"trace_region_size": 32768}], indirect=True)
def test_run_rejects_trace_capture(device, expect_error):
    _, input_tensor, output_tensor = make_io(device)
    io_tensors = [input_tensor, output_tensor]
    descriptor = copy_descriptor(input_tensor, output_tensor, plain_cb())
    compiled = ttnn.experimental.compile_generic_op(io_tensors, descriptor)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        with expect_error(RuntimeError, "while a trace is being captured"):
            ttnn.experimental.run_compiled_program(compiled, io_tensors, descriptor)
    finally:
        ttnn.end_trace_capture(device, trace_id, cq_id=0)
        ttnn.release_trace(device, trace_id)
