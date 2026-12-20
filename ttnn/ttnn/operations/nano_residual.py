# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fused Nano three-stream wide-residual programs built with ``generic_op``.

The host API takes fixed-address tensors for the fused full read and stream writes.
The benchmarked hybrid read keeps its mix at a fixed address and uses the optimized
TTNN RMSNorm primitive for the final normalized output.
Residual logits are converted to their constant factors on the host, once per
connection, rather than evaluated in the device kernels.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence

import ttnn

HIDDEN = 3072
TILE_WIDTH = 32
WIDTH_TILES = HIDDEN // TILE_WIDTH
KERNEL_DIR = "ttnn/cpp/ttnn/operations/experimental/nano_residual/device/kernels"


def _float_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _bf16_bits(value: float) -> int:
    # Round-to-nearest-even when narrowing the host float32 value.
    bits = _float_bits(value)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16) & 0xFFFF


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def prepare_read_factors(read_logits: Sequence[float]) -> tuple[float, float, float]:
    """Return sigmoid(read_logit_s), the only read constants needed on device."""
    factors = tuple(_sigmoid(float(x)) for x in read_logits)
    if len(factors) != 3:
        raise ValueError("Nano wide residual requires exactly three read logits")
    return factors


def prepare_write_factors(
    write_logits: Sequence[float], retention_logits: Sequence[float]
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return write=2*sigmoid(logit) and retention=1-0.1*sigmoid(-logit)."""
    write = tuple(2.0 * _sigmoid(float(x)) for x in write_logits)
    retention = tuple(1.0 - 0.1 * _sigmoid(-float(x)) for x in retention_logits)
    if len(write) != 3 or len(retention) != 3:
        raise ValueError("Nano wide residual requires exactly three write and retention logits")
    return write, retention


def _single_core() -> ttnn.CoreRangeSet:
    core = ttnn.CoreCoord(0, 0)
    return ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])


def _all_cores(device) -> tuple[ttnn.CoreRangeSet, list[ttnn.CoreCoord]]:
    grid = device.compute_with_storage_grid_size()
    end = ttnn.CoreCoord(grid.x - 1, grid.y - 1)
    ranges = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), end)])
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    return ranges, cores


def _cb(index: int, tiles: int, cores: ttnn.CoreRangeSet) -> ttnn.CBDescriptor:
    page_size = ttnn.tile_size(ttnn.bfloat16)
    return ttnn.CBDescriptor(
        total_size=page_size * tiles,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=page_size)
        ],
    )


def _accessor_args(*tensors) -> list[int]:
    args: list[int] = []
    for tensor in tensors:
        args.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    return args


def _validate_tensor(tensor, logical_rows: int, name: str) -> None:
    shape = tuple(tensor.shape)
    if shape[-2:] != (logical_rows, HIDDEN):
        raise ValueError(f"{name} must have trailing shape ({logical_rows}, {HIDDEN}), got {shape}")
    if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{name} must be BF16 TILE layout")


def read_program(streams, norm_weight, read_factors: Sequence[float], output) -> ttnn.ProgramDescriptor:
    """Build one single-core fused mix + RMSNorm program.

    A [3, 3072] tile row contains the three streams in rows 0, 1 and 2. The
    reader generates a tile with the three read factors in those rows. Compute
    scales that tile, column-reduces the three rows, then performs RMSNorm over
    all 96 resulting tiles without spilling the mixed activation to DRAM.
    """
    _validate_tensor(streams, 3, "streams")
    _validate_tensor(norm_weight, 1, "norm_weight")
    _validate_tensor(output, 1, "output")
    if len(read_factors) != 3:
        raise ValueError("read_factors must contain three prepared factors")

    cores = _single_core()
    cbs = [
        _cb(0, 2, cores),  # stream tiles
        _cb(1, 2, cores),  # norm weights
        _cb(2, 1, cores),  # per-row read factors
        _cb(3, 1, cores),  # REDUCE_COL scaler
        _cb(4, 1, cores),  # reserved RMS scaler tile
        _cb(5, 1, cores),  # epsilon
        _cb(6, 2, cores),  # scaled stream tile
        _cb(7, WIDTH_TILES, cores),  # retained mixed tiles
        _cb(8, WIDTH_TILES, cores),  # squared mixed tiles
        _cb(9, 1, cores),  # mean square
        _cb(10, 1, cores),  # inverse RMS
        _cb(16, 2, cores),  # output
    ]
    reader_rt = ttnn.RuntimeArgs()
    reader_rt[0][0] = [
        streams.buffer_address(),
        norm_weight.buffer_address(),
        *(_bf16_bits(x) for x in read_factors),
        _bf16_bits(1e-5),
    ]
    writer_rt = ttnn.RuntimeArgs()
    writer_rt[0][0] = [output.buffer_address(), WIDTH_TILES, 0]
    compute_rt = ttnn.RuntimeArgs()
    compute_rt[0][0] = [_float_bits(1.0 / HIDDEN)]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/reader_read.cpp",
            core_ranges=cores,
            compile_time_args=[WIDTH_TILES] + _accessor_args(streams, norm_weight),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/writer.cpp",
            core_ranges=cores,
            compile_time_args=[16] + _accessor_args(output),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/compute_read.cpp",
            core_ranges=cores,
            compile_time_args=[WIDTH_TILES],
            runtime_args=compute_rt,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
            ),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])


def mix_program(streams, read_factors: Sequence[float], output) -> ttnn.ProgramDescriptor:
    """Build the fused three-stream mix used by the hybrid RMSNorm path."""
    _validate_tensor(streams, 3, "streams")
    _validate_tensor(output, 1, "output")
    if len(read_factors) != 3:
        raise ValueError("read_factors must contain three prepared factors")
    cores = _single_core()
    cbs = [
        _cb(0, 2, cores),
        _cb(2, 1, cores),
        _cb(3, 1, cores),
        _cb(6, 2, cores),
        _cb(7, WIDTH_TILES, cores),
        _cb(16, 2, cores),
    ]
    reader_rt = ttnn.RuntimeArgs()
    reader_rt[0][0] = [streams.buffer_address(), *(_bf16_bits(x) for x in read_factors)]
    writer_rt = ttnn.RuntimeArgs()
    writer_rt[0][0] = [output.buffer_address(), WIDTH_TILES, 0]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/reader_mix.cpp",
            core_ranges=cores,
            compile_time_args=[WIDTH_TILES] + _accessor_args(streams),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/writer.cpp",
            core_ranges=cores,
            compile_time_args=[16] + _accessor_args(output),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/compute_mix.cpp",
            core_ranges=cores,
            compile_time_args=[WIDTH_TILES],
            runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True
            ),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])


def read(streams, norm_weight, read_factors: Sequence[float], output):
    """Fused read into a caller-owned fixed-address ``output`` tensor."""
    program = read_program(streams, norm_weight, read_factors, output)
    ttnn.generic_op([streams, norm_weight, output], program)
    return output


def write_program(
    streams,
    update,
    write_factors: Sequence[float],
    retention_factors: Sequence[float],
) -> tuple[ttnn.ProgramDescriptor, list]:
    """Build the multicore fused in-place stream-update program."""
    _validate_tensor(streams, 3, "streams")
    _validate_tensor(update, 1, "update")
    if len(write_factors) != 3 or len(retention_factors) != 3:
        raise ValueError("write_factors and retention_factors must each contain three values")

    cores, core_list = _all_cores(streams.device())
    cbs = [
        _cb(0, 2, cores),
        _cb(1, 1, cores),
        _cb(2, 1, cores),
        _cb(3, 1, cores),
        _cb(16, 2, cores),
    ]
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    base, extra = divmod(WIDTH_TILES, len(core_list))
    start = 0
    runtime_by_core = {}
    for index, core in enumerate(core_list):
        count = base + (index < extra)
        args = [
            streams.buffer_address(),
            update.buffer_address(),
            start,
            count,
            *(_bf16_bits(x) for x in retention_factors),
            *(_bf16_bits(x) for x in write_factors),
        ]
        reader_rt[core.x][core.y] = args
        writer_rt[core.x][core.y] = [streams.buffer_address(), count, start]
        compute_rt[core.x][core.y] = [count]
        runtime_by_core[(core.x, core.y)] = (start, count)
        start += count

    common_ct = _accessor_args(streams, update)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/reader_write.cpp",
            core_ranges=cores,
            compile_time_args=common_ct,
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/writer.cpp",
            core_ranges=cores,
            compile_time_args=[16] + _accessor_args(streams),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/compute_write.cpp",
            core_ranges=cores,
            compile_time_args=[],
            runtime_args=compute_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]), runtime_by_core


def write(streams, update, write_factors: Sequence[float], retention_factors: Sequence[float]):
    """Apply all three stream updates in place, with no output allocation."""
    program, _ = write_program(streams, update, write_factors, retention_factors)
    ttnn.generic_op([streams, update, streams], program)
    return streams


class NanoResidualPrograms:
    """Fixed-address residual programs; construct once per decode connection."""

    def __init__(self, streams, norm_weight, output, read_factors, write_factors, retention_factors):
        self.streams = streams
        self.norm_weight = norm_weight
        self.output = output
        self.read_factors = tuple(read_factors)
        self.write_factors = tuple(write_factors)
        self.retention_factors = tuple(retention_factors)
        self._read_program = mix_program(streams, self.read_factors, output)
        self._write_program = None
        self.update = None

    def bind_update(self, update):
        """Prebuild the write program for a fixed-address update tensor."""
        self.update = update
        self._write_program, _ = write_program(self.streams, update, self.write_factors, self.retention_factors)
        return self

    def read(self):
        # Fuse the three-stream mix, then reuse the optimized TTNN RMSNorm.
        ttnn.generic_op([self.streams, self.output], self._read_program)
        return ttnn.rms_norm(self.output, weight=self.norm_weight, epsilon=1e-5)

    def write(self):
        if self._write_program is None:
            raise RuntimeError("bind_update must be called before write")
        ttnn.generic_op([self.streams, self.update, self.streams], self._write_program)
        return self.streams
