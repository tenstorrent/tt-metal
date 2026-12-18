# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP4 attention output projection with staggered 24-way context sharing."""

import ttnn

from ..layer import buffer, kernel, workers


def project(mesh, x, w, out, *, low=None, planes=1, local=False):
    extra = [] if low is None else [low]
    flags = [("INKLING_LOW_WO", "1")] if extra else []
    if local:
        from ..controller.planes import validate_local_output

        validate_local_output(w, planes, bool(extra))
        flags.append(("INK_LOCAL_WO", "1"))
    if planes != 1:
        if planes not in (2, 4, 8) or not extra:
            raise ValueError("Expected corrected WO inputs for two, four or eight planes")
        flags.append(("INK_WO_PLANES", str(planes)))
    rows = x.shape[0]
    assert rows % 32 == 0 and 32 <= rows <= 2048
    assert x.shape[1] == 768 and tuple(out.shape) == (rows, 2304)
    coords, cores = workers(72)
    xy = [(p.x, p.y) for p in (mesh.worker_core_from_logical_core(c) for c in coords)]
    b = rows // 32
    read = []
    for i, c in enumerate(coords):
        group = xy[i // 24 * 24 : i // 24 * 24 + 24]
        read.append(
            (
                c,
                [
                    b,
                    i,
                    x.buffer_address(),
                    w.buffer_address(),
                    *[u | (v << 8) for u, v in group],
                    *[t.buffer_address() for t in extra],
                ],
            )
        )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    cfg.enable_trisc2_rvv = bool(extra)
    if local:
        cfg.dst_full_sync_en = True
    name = "../wide/output.cpp"
    desc = ttnn.ProgramDescriptor(
        kernels=[
            kernel(name, cores, [x], ttnn.ReaderConfigDescriptor(), read, flags),
            kernel(
                name,
                cores,
                [out],
                ttnn.WriterConfigDescriptor(),
                [(c, [b, i, out.buffer_address()]) for i, c in enumerate(coords)],
                flags,
            ),
            kernel(name, cores, [], cfg, [(c, [b]) for c in coords], flags),
        ],
        cbs=[
            # With eight passes keep one full 24x8 activation wave.
            buffer(cores, 0, ttnn.bfloat16, 192 if local or planes == 8 else 384),
            buffer(cores, 1, ttnn.bfloat16, 24 * planes),
            *([buffer(cores, 60, ttnn.bfloat16, 192)] if local else []),
            buffer(cores, 2, ttnn.bfloat16, 8),
            buffer(cores, 16, ttnn.float32, 16),
            *([buffer(cores, 17, ttnn.float32, 8)] if extra else []),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)],
    )
    ttnn.generic_op([x, w, out, *extra], desc)
    return out
