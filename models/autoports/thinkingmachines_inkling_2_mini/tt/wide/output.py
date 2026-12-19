# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP4 attention output projection with staggered 24-way context sharing."""

import ttnn

from ..layer import buffer, kernel, workers

MASK_MODES = ("INK_WO_MASK_BLOCK", "INK_WO_MASK_PAIR", "INK_WO_MASK_WAVE")


def project(mesh, x, w, out, *, low=None, planes=1, local=False, variant=()):
    extra = [] if low is None else [low]
    flags = [("INKLING_LOW_WO", "1")] if extra else []
    if "INK_HALF_WO" in variant:
        if not (local and extra):
            raise ValueError("Half WO needs both input terms and local masks")
        flags.append(("INK_HALF_WO", "1"))
    modes = [k for k in MASK_MODES if k in variant]
    overlap = "INK_WO_MASK_PIPE" in variant
    fused = "INK_WO_FUSE" in variant
    if fused:
        if not (local and extra) or overlap:
            raise ValueError("Fused WO needs local masks, paired inputs and its own double buffer")
        flags.append(("INK_WO_FUSE", "1"))
    if len(modes) > 1 or ((modes or overlap) and not local):
        raise ValueError("Select at most one grouped kernel and enable INK_LOCAL_WO for mask options")
    if local:
        from ..controller.planes import validate_local_output

        validate_local_output(w, planes, bool(extra))
        flags.append(("INK_LOCAL_WO", "1"))
        flags.extend((k, "1") for k in modes)
    if planes != 1:
        if planes not in (2, 4, 8) or not extra:
            raise ValueError("Expected corrected WO inputs for two, four or eight planes")
        flags.append(("INK_WO_PLANES", str(planes)))
    rows = x.shape[0]
    assert rows % 32 == 0 and 32 <= rows <= 2048
    assert x.shape[1] == 768 and tuple(out.shape) == (rows, 2304)
    grid = "INK_WO_GRID" in variant and rows > 256
    if grid:
        if not fused:
            raise ValueError("Balanced output projection requires interleaved high and low inputs")
        flags.append(("INK_WO_GRID", "1"))
    peers = 12 if grid else 24
    if grid:
        coords = [ttnn.CoreCoord(i % 11, i // 11) for i in range(110) if i not in (99, 100)]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(coords[0], coords[98]), ttnn.CoreRange(coords[99], coords[-1])])
    else:
        coords, cores = workers(72)
    xy = [(p.x, p.y) for p in (mesh.worker_core_from_logical_core(c) for c in coords)]
    b = rows // 32
    read, write, compute = [], [], []
    # Split only between 4-tile waves, allowing the second bank to pad its last wave.
    boundary = 4 * ((2 * ((b + 3) // 4) + 2) // 3)
    for i, c in enumerate(coords):
        group = xy[i // peers * peers : i // peers * peers + peers]
        if i < 72:
            args = [boundary, i, 0] if grid else [b, i]
        else:
            column = 24 * ((i - 72) // 12) + i % 12
            args = [b - boundary, column, boundary]
        compute.append((c, args if grid else [b]))
        write.append((c, [*args, out.buffer_address()]))
        read.append(
            (
                c,
                [
                    *args,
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
    # Trading eight FP32 output pages for another complete activation
    # wave leaves 1280 KiB of CBs with the resident mask bank.
    # Combining both terms in DST also frees 32 KiB, from CB17.
    one_wave = (local or planes == 8) and not (overlap or fused)
    desc = ttnn.ProgramDescriptor(
        kernels=[
            kernel(name, cores, [x], ttnn.ReaderConfigDescriptor(), read, flags),
            kernel(
                name,
                cores,
                [out],
                ttnn.WriterConfigDescriptor(),
                write,
                flags,
            ),
            kernel(name, cores, [], cfg, compute, flags),
        ],
        cbs=[
            buffer(cores, 0, ttnn.bfloat16, 192 if one_wave else 384),
            buffer(cores, 1, ttnn.bfloat16, 24 * planes),
            *([buffer(cores, 60, ttnn.bfloat16, 192)] if local else []),
            buffer(cores, 2, ttnn.bfloat16, 16 if grid else 8),
            buffer(cores, 16, ttnn.float32, 8 if overlap or grid else 16),
            *([buffer(cores, 17, ttnn.float32, 8)] if extra and not fused else []),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (0, 1)],
    )
    ttnn.generic_op([x, w, out, *extra], desc)
    return out
