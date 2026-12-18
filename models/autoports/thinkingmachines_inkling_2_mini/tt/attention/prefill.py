# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Single-program attention over contiguous rows of the TP4 prefill projections."""

import ttnn

from ..layer import buffer, kernel, workers
from ..rectangles import cover
from .buffers import attention_buffers


def run(
    mesh,
    x,
    coeff,
    raw,
    pages,
    kv,
    profiles,
    out,
    *,
    start,
    valid_rows,
    full,
    wide=False,
    audit=False,
    grouped=False,
    profile=False,
    fixed=False,
):
    """Update this layer's K/V cache and ring, then return the gated BF16 output.

    x is a tiled FP32 [padded_rows, 2240] tensor per rank in projection column order.
    out is tiled BF16 [padded_rows, 768] per rank. Supply a one-row page table.
    start is the absolute position of the first input. The program consumes valid_rows
    contiguous tokens and zeros any padding through the end of the last 32-row tile.
    """
    rows = ((valid_rows + 31) // 32) * 32
    if start < 0 or valid_rows <= 0 or start + valid_rows > 1048576:
        raise ValueError((start, valid_rows))
    if x.shape[-1] != 2240 or out.shape[-1] != 768 or min(x.shape[-2], out.shape[-2]) < rows:
        raise ValueError((x.shape, out.shape, rows))
    if pages.shape[-1] % 8 or pages.shape[-1] * 128 < start + valid_rows:
        raise ValueError(pages.shape)
    if wide:
        from .wide import launch

        return launch(
            mesh, x, coeff, raw, pages, kv, profiles, out, start, valid_rows, full, audit, grouped, profile, fixed
        )
    coords, cores = workers(72)
    xy = [p.x | (p.y << 8) for p in (mesh.worker_core_from_logical_core(c) for c in coords)]
    cfg = ttnn.ComputeConfigDescriptor(
        fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    cfg.enable_trisc2_rvv = True

    def stage(name, config, tensors):
        args = [t.buffer_address() for t in tensors]
        if tensors:
            args.extend(xy)
            if name == "writer":
                routes = cover([(n & 255, n >> 8) for n in xy])
                args.append(len(routes))
                args.extend(int.from_bytes(bytes(r), "little") for r in routes)
        runtime = [(c, [i, start, valid_rows, int(full), *args]) for i, c in enumerate(coords)]
        return kernel(
            f"../attention/prefill_{name}.cpp",
            cores,
            tensors,
            config,
            runtime,
            defines=[("INKLING_FIXED_SPLITS", "1")] if fixed else [],
        )

    desc = ttnn.ProgramDescriptor(
        kernels=[
            stage("reader", ttnn.ReaderConfigDescriptor(), [x, coeff, raw, pages, kv, profiles]),
            stage("writer", ttnn.WriterConfigDescriptor(), [raw, kv, out]),
            stage("compute", cfg, []),
        ],
        cbs=[buffer(cores, 16, ttnn.float32, 1), *attention_buffers(cores, fixed=fixed)],
        semaphores=[ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in (0, 1)],
    )
    ttnn.generic_op([x, coeff, raw, pages, kv, profiles, out], desc)
    return out
