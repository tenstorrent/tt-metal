# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP4 attention output projection with 24-way context sharing."""

import ttnn

from ..layer import buffer, kernel, workers
from ..rectangles import cover


def project(mesh, x, w, out):
    rows = x.shape[0]
    assert rows % 32 == 0 and 32 <= rows <= 2048
    assert x.shape[1] == 768 and tuple(out.shape) == (rows, 2304)
    coords, cores = workers(72)
    xy = [(p.x, p.y) for p in (mesh.worker_core_from_logical_core(c) for c in coords)]
    b = rows // 32
    read = []
    for i, c in enumerate(coords):
        group = xy[i // 24 * 24 : i // 24 * 24 + 24]
        rects = cover(group)
        read.append(
            (
                c,
                [
                    b,
                    i,
                    x.buffer_address(),
                    w.buffer_address(),
                    *[u | (v << 8) for u, v in group],
                    len(rects),
                    *[int.from_bytes(bytes(r), "little") for r in rects],
                ],
            )
        )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    name = "../wide/output.cpp"
    desc = ttnn.ProgramDescriptor(
        kernels=[
            kernel(name, cores, [x], ttnn.ReaderConfigDescriptor(), read),
            kernel(
                name,
                cores,
                [out],
                ttnn.WriterConfigDescriptor(),
                [(c, [b, i, out.buffer_address()]) for i, c in enumerate(coords)],
            ),
            kernel(name, cores, [], cfg, [(c, [b]) for c in coords]),
        ],
        cbs=[
            buffer(cores, 0, ttnn.bfloat16, 384),
            buffer(cores, 1, ttnn.bfloat16, 24),
            buffer(cores, 2, ttnn.bfloat16, 8),
            buffer(cores, 16, ttnn.float32, 16),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)],
    )
    ttnn.generic_op([x, w, out], desc)
    return out
