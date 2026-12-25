# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Head split + 2D rotary of the vision attention as one ttnn.generic_op (kernels: tt/vision/kernels/heads_rope/).

    q, k, v = heads_rope(qkv, rot, batch, num_heads, dtype=ttnn.bfloat8_b, memory_config=...)

qkv  [1, 1, B * S, 3 * H * 64] TILE bf16 or bfp8 interleaved, columns [q heads | k heads | v heads] (HF order)
rot  [1, 1, S, 128] TILE bf16 interleaved: [cos | sin | -sin | 1] of the 32 rotary angles of each row (rope_table)
out  q, k, v [B, H, S, 64] TILE `dtype`; q and k rotated (x cos + rotate_half(x) sin), v copied.
One unit of work is one head of one tile row (q, k and v), spread evenly over the whole grid."""

from __future__ import annotations

from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor, _cb, _split_rows

TILE = 32
KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "heads_rope"


def rope_table(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """[S, 32] cosines and sines -> the [1, 1, S, 128] table of heads_rope."""
    return torch.cat([cos, sin, -sin, torch.ones_like(cos)], dim=-1).reshape(1, 1, cos.shape[0], -1)


def heads_rope(qkv, rot, batch: int, num_heads: int, dtype=ttnn.bfloat8_b, memory_config=None, units: int = 1):
    device = qkv.device()
    rows, width = qkv.shape[-2], qkv.shape[-1]
    s = rows // batch
    if width != 3 * num_heads * 2 * TILE or s * batch != rows or s % TILE or tuple(rot.shape)[-2:] != (s, 4 * TILE):
        raise ValueError(f"heads_rope: qkv {tuple(qkv.shape)}, rot {tuple(rot.shape)}, batch {batch}")
    mem = memory_config or ttnn.DRAM_MEMORY_CONFIG
    outs = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([batch, num_heads, s, 2 * TILE]), dtype, ttnn.TILE_LAYOUT, device, mem
        )
        for _ in range(3)
    ]
    st = s // TILE
    cores, work = _split_rows(device, rows // TILE * num_heads)
    cbs = [
        _cb(0, 2 * 6 * units, qkv.dtype, cores),
        _cb(1, 4 * (units + 1), rot.dtype, cores),
        _cb(16, 6 * units, dtype, cores),
    ]

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=config,
        )

    in_addr = [qkv.buffer_address(), rot.buffer_address()]
    out_addr = [t.buffer_address() for t in outs]
    ct_out = [x for t in outs for x in _accessor(t)]
    kernels = [
        kernel(
            "reader.cpp",
            [num_heads, st, units, *_accessor(qkv), *_accessor(rot)],
            [((c.x, c.y), [*in_addr, cnt, start]) for c, cnt, start in work],
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            "writer.cpp",
            [num_heads, st, *ct_out],
            [((c.x, c.y), [*out_addr, cnt, start]) for c, cnt, start in work],
            ttnn.WriterConfigDescriptor(),
        ),
        kernel(
            "compute.cpp",
            [num_heads, units],
            [((c.x, c.y), [cnt, start]) for c, cnt, start in work],
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False
            ),
        ),
    ]
    ttnn.generic_op([qkv, rot, *outs], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return outs
