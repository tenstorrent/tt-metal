# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""attn * sigmoid(gate) as one ttnn.generic_op (attn role, -PPLX): the attention output gate.

    out = gate_mul(attn, gate, out_dtype=ttnn.bfloat8_b, approx=False)

attn, gate: same shape, TILE, DRAM interleaved (same page layout). Every core takes a contiguous tile range
(balanced over the whole grid); per block of 8 tiles: gate -> DST, SFPU sigmoid, DST * attn on the FPU, pack.
Kernels: tt/kernels/gate_mul/.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor, _cb, _split_rows

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "gate_mul"
BLK = 8


def gate_mul(attn, gate, out_dtype=ttnn.bfloat8_b, approx: bool = False, blocks_in_flight: int = 3, mode: int = 0,
             memory_config=None):
    """mode 1: bf16 DST, block-float SFPU sigmoid * attn (gated_proj's sigmoid), 4-tile blocks; needs a
    block-float out_dtype. memory_config: output placement (default DRAM)."""
    if tuple(attn.shape) != tuple(gate.shape):
        raise ValueError(f"gate_mul: shapes differ {tuple(attn.shape)} vs {tuple(gate.shape)}")
    device = attn.device()
    shape = attn.shape
    n_tiles = math.prod(attn.padded_shape) // (32 * 32)
    if mode == 1 and out_dtype not in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        raise ValueError("gate_mul mode 1: block-float output only")
    blk = 4 if mode == 1 else BLK  # mode 1: gate + attn tiles share the 8-tile bf16 DST half
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), out_dtype, ttnn.TILE_LAYOUT, device,
                                         memory_config or ttnn.DRAM_MEMORY_CONFIG)
    cores, work = _split_rows(device, n_tiles)
    depth = blk * blocks_in_flight
    cbs = [_cb(0, depth, attn.dtype, cores), _cb(1, depth, gate.dtype, cores), _cb(16, depth, out_dtype, cores)]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[blk, *_accessor(attn), *_accessor(gate)],
        runtime_args=[((c.x, c.y), [attn.buffer_address(), gate.buffer_address(), cnt, start]) for c, cnt, start in work],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[blk, *_accessor(out)],
        runtime_args=[((c.x, c.y), [out.buffer_address(), cnt, start]) for c, cnt, start in work],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[blk, int(approx), int(mode)],
        runtime_args=[((c.x, c.y), [cnt]) for c, cnt, _ in work],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=approx, fp32_dest_acc_en=False
        ),
    )
    ttnn.generic_op([attn, gate, out], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], cbs=cbs))
    return out
