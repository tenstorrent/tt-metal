# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gelu_tanh from a six-segment table, one ttnn.generic_op: y = gelu_lut(x, dtype, memory_config).

y = x * (0.5 + T(x)), the table approximates T (tt/vision/kernels/gelu_lut/compute.cpp); largest error 0.0073 against
0.023 of ttnn.gelu's fast mode, at the same cost."""

from __future__ import annotations

import math
from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor, _cb, _split_rows

TT_DIR = Path(__file__).resolve().parent.parent
KERNEL_DIR = TT_DIR / "vision" / "kernels" / "gelu_lut"
BLK = 8


def gelu_lut(x, dtype=ttnn.bfloat8_b, memory_config=None):
    device = x.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)), dtype, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    cores, work = _split_rows(device, math.prod(tuple(x.padded_shape)) // 1024)

    def kernel(path, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(path),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=config,
        )

    kernels = [
        kernel(
            KERNEL_DIR / "reader.cpp",
            [BLK, *_accessor(x)],
            [((c.x, c.y), [x.buffer_address(), n, start]) for c, n, start in work],
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            TT_DIR / "kernels" / "gate_mul" / "writer.cpp",
            [BLK, *_accessor(out)],
            [((c.x, c.y), [out.buffer_address(), n, start]) for c, n, start in work],
            ttnn.WriterConfigDescriptor(),
        ),
        kernel(
            KERNEL_DIR / "compute.cpp",
            [BLK],
            [((c.x, c.y), [n]) for c, n, _ in work],
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False
            ),
        ),
    ]
    cbs = [_cb(0, 3 * BLK, x.dtype, cores), _cb(16, 3 * BLK, dtype, cores)]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return out
