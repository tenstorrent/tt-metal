# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""generic_op calls with declared work, profiled by test_perf_op_report.py::TestGenericOpDeclaredPerformance.

All calls run the same program (one program hash), so the op profiler's op-info cache sees them as one op; only the
tensor shapes and the declared work change from call to call. The checks are in test_perf_op_report.py.
"""

import torch

import ttnn

# Same program for every call: 2 tiles on one core.
NUM_TILES = 2
TALL = [1, 1, 64, 32]
WIDE = [1, 2, 32, 32]

# The declarations of the calls, in order. The FLOPs are large enough that rounding to whole cycles does not matter.
FLOPS = 1 << 40
CALLS = [
    # (shape, performance)
    (TALL, dict(dram_bytes_read=1 << 20, dram_bytes_written=1 << 19, flops=FLOPS)),
    # Same program and shapes, other declared values: must not report the first call's.
    (TALL, dict(dram_bytes_read=1 << 24, dram_bytes_written=1 << 23, flops=4 * FLOPS)),
    # Same program, other shapes, the first call's declared values.
    (WIDE, dict(dram_bytes_read=1 << 20, dram_bytes_written=1 << 19, flops=FLOPS)),
    # An explicit LoFi fidelity, as a per-range declaration: a quarter of the inferred HiFi4's compute time.
    (TALL, dict(dram_bytes_read=1 << 24, dram_bytes_written=1 << 23, flops=4 * FLOPS, math_fidelity="LoFi")),
    # Only the bytes read: the bytes written and the FLOPs are not declared, so reported as unknown, not zero.
    (TALL, dict(dram_bytes_read=1 << 20)),
    # A default declaration declares nothing: reported as no declaration.
    (TALL, dict()),
    # No declaration.
    (TALL, None),
]


def _exp_program(input_tensor, output_tensor):
    core = ttnn.CoreCoord(0, 0)
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    page_size = 2 * 1024
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * page_size,
            core_ranges=core_grid,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=page_size)
            ],
        )
        for index in (0, 16)
    ]
    reader_rt_args = ttnn.RuntimeArgs()
    writer_rt_args = ttnn.RuntimeArgs()
    reader_rt_args[0][0] = [input_tensor.buffer_address(), NUM_TILES, 0]
    writer_rt_args[0][0] = [output_tensor.buffer_address(), NUM_TILES, 0]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source="ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_interleaved_start_id.cpp",
            core_ranges=core_grid,
            compile_time_args=ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args(),
            runtime_args=reader_rt_args,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source="ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
            core_ranges=core_grid,
            compile_time_args=[16] + ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args(),
            runtime_args=writer_rt_args,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source="tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
            core_ranges=core_grid,
            compile_time_args=[NUM_TILES, 1],
            defines=[("SFPU_OP_EXP_INCLUDE", "1"), ("SFPU_OP_CHAIN_0", "exp_tile_init(); exp_tile(0);")],
            runtime_args=[],
            # Default fidelity HiFi4: what a declaration without one is priced at
            config=ttnn.ComputeConfigDescriptor(),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def test_generic_op_declared_performance(device):
    torch.manual_seed(0)
    for shape, performance in CALLS:
        data = torch.rand(shape).to(torch.bfloat16)
        input_tensor = ttnn.from_torch(data, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        output_tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        program = _exp_program(input_tensor, output_tensor)
        io_tensors = [input_tensor, output_tensor]
        if performance is None:
            output = ttnn.generic_op(io_tensors, program)
        elif "math_fidelity" in performance:
            performance = dict(performance)
            performance["math_fidelity"] = getattr(ttnn.MathFidelity, performance["math_fidelity"])
            declared = ttnn.experimental.ProgramPerformanceDescriptor(**performance)
            mesh_program = ttnn.MeshProgramDescriptor()
            whole_mesh = ttnn.MeshCoordinateRange(device.shape)
            mesh_program[whole_mesh] = program
            output = ttnn.generic_op(io_tensors, mesh_program, performance={whole_mesh: declared})
        else:
            declared = ttnn.experimental.ProgramPerformanceDescriptor(**performance)
            output = ttnn.generic_op(io_tensors, program, performance=declared)
        assert torch.allclose(torch.exp(data.float()), ttnn.to_torch(output).float(), rtol=0.05, atol=0.05)
