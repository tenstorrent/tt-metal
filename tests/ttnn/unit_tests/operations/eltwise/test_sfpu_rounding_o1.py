# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


def test_floor_and_frac_at_o1(device):
    if device.arch() != ttnn.Arch.BLACKHOLE:
        pytest.skip("Covers the Blackhole SFPU inlining failure")

    values = torch.tensor([-1.75, -2.0, 1.75, 2.0], dtype=torch.float32).repeat(256).reshape(1, 1, 32, 32)
    input_tensor = ttnn.from_torch(values, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.allocate_tensor_on_device(input_tensor.spec, device)
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    tile_bytes = 32 * 32 * values.element_size()
    input_cb, output_cb = 0, 16
    cbs = [
        ttnn.CBDescriptor(
            total_size=tile_bytes,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=tile_bytes)
            ],
        )
        for index in (input_cb, output_cb)
    ]
    reader_args = ttnn.RuntimeArgs()
    reader_args[0][0] = [input_tensor.buffer_address(), 1, 0]
    writer_args = ttnn.RuntimeArgs()
    writer_args[0][0] = [output_tensor.buffer_address(), 1, 0]
    dataflow = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow"
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{dataflow}/reader_unary_interleaved_start_id.cpp",
            core_ranges=cores,
            compile_time_args=ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args(),
            runtime_args=reader_args,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source="tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
            core_ranges=cores,
            compile_time_args=[1, 1],
            defines=[
                ("SFPU_OP_ROUND_FAMILY_INCLUDE", "1"),
                ("SFPU_OP_CHAIN_0", "rounding_op_tile_init(); frac_tile(0); floor_tile(0);"),
            ],
            opt_level=ttnn.experimental.KernelBuildOptLevel.O1,
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{dataflow}/writer_unary_interleaved_start_id.cpp",
            core_ranges=cores,
            compile_time_args=[output_cb] + ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args(),
            runtime_args=writer_args,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    result = ttnn.generic_op([input_tensor, output_tensor], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    torch.testing.assert_close(ttnn.to_torch(result), torch.floor(torch.frac(values)), atol=0, rtol=0)
