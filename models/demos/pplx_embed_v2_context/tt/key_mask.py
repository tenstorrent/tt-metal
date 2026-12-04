# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Key-padding mask [B, 1, S, S] (bfp4) from TextInputs.key_bias [B, 1, 1, S] fp32, one ttnn.generic_op
(attn role, -PPLX). Replaces ttnn.add(zeros [1, 1, S, S] bf16, key_bias) (reads a bf16 zero tile per
output tile). Unit u = b * St + j: the reader row-broadcasts key_bias tile (b, j) into a bf16 tile, compute packs
it once to bfp4, the writer stores it to all St query tile rows. Trace-safe (no host writes).
Kernels: tt/kernels/key_mask/.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor, _cb, _split_rows

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "key_mask"


def key_mask(key_bias, s_pad: int, dtype=ttnn.bfloat4_b):
    b = key_bias.shape[0]
    if key_bias.shape[-1] != s_pad or s_pad % 32 or key_bias.dtype != ttnn.float32:
        raise ValueError(f"key_mask: key_bias {tuple(key_bias.shape)} {key_bias.dtype} vs s_pad {s_pad}")
    device = key_bias.device()
    st = s_pad // 32
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([b, 1, s_pad, s_pad]), dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    cores, work = _split_rows(device, b * st)
    cbs = [_cb(0, 2, ttnn.bfloat16, cores), _cb(1, 1, ttnn.float32, cores), _cb(16, 2, dtype, cores)]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[*_accessor(key_bias)],
        runtime_args=[((c.x, c.y), [key_bias.buffer_address(), cnt, start]) for c, cnt, start in work],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[st, *_accessor(out)],
        runtime_args=[((c.x, c.y), [out.buffer_address(), cnt, start]) for c, cnt, start in work],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[],
        runtime_args=[((c.x, c.y), [cnt]) for c, cnt, _ in work],
        config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False),
    )
    ttnn.generic_op([key_bias, out], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], cbs=cbs))
    return out
