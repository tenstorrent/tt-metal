# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Descriptor helpers for custom device programs run with ``ttnn.generic_op``."""

from __future__ import annotations

from collections.abc import Sequence

import ttnn

TILE_BYTES_BF16 = 2048
NUM_CIRCULAR_BUFFERS = 64  # length of the unpack-to-dest mode list a compute kernel takes


def core_grid(mesh_device: ttnn.MeshDevice) -> tuple[int, int, ttnn.CoreRangeSet]:
    """The compute grid's width, height and the range set of all its cores."""
    grid = mesh_device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    return grid.x, grid.y, cores


def cb_descriptor(
    index: int,
    pages: int,
    cores: ttnn.CoreRangeSet,
    page_size: int = TILE_BYTES_BF16,
    dtype: ttnn.DataType = ttnn.bfloat16,
) -> ttnn.CBDescriptor:
    """A circular buffer of ``pages`` pages of one data format (default: bf16 tiles)."""
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
    return ttnn.CBDescriptor(total_size=pages * page_size, core_ranges=cores, format_descriptors=[fmt])


def kernel_descriptor(
    path: str,
    cores: ttnn.CoreRangeSet,
    compile_time_args: list[int],
    common_runtime_args: list[int],
    config,
    runtime_args=None,
) -> ttnn.KernelDescriptor:
    """A kernel from a source file; ``config`` is a reader, writer or compute config descriptor."""
    return ttnn.KernelDescriptor(
        kernel_source=path,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=list(compile_time_args),
        runtime_args=[] if runtime_args is None else runtime_args,
        common_runtime_args=list(common_runtime_args),
        config=config,
    )


def accessor_args(*tensors: ttnn.Tensor) -> list[int]:
    """The compile-time tensor accessor args of each tensor, concatenated."""
    return [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def compute_config(
    *,
    full_sync: bool,
    math_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4,
    unpack_to_dest_fp32: Sequence[int] = (),
) -> ttnn.ComputeConfigDescriptor:
    """fp32 accumulation, no approximate math; ``full_sync`` gives the math thread the whole DST (8 fp32 tiles
    instead of 4 per half). The circular buffers in ``unpack_to_dest_fp32`` unpack straight to DST in fp32."""
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=full_sync,
    )
    if unpack_to_dest_fp32:
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
        for i in unpack_to_dest_fp32:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes
    return config
