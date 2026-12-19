# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Wide residual attention, message gates and input projection for causal prompt chunks."""

import ttnn

from ..decoder.planes import validate_qkv
from ..layer import buffer, kernel
from ..roofline import VISITS
from ..stripe.program import buffers


def front(mesh, visit, w, states, prior, out, *, mlp, variant=(), low_x=None, counters=None):
    index = VISITS[visit]
    controlled = 18 <= visit < 42
    groups = 3 if not mlp and (controlled or index % 6 == 5) else 1
    rows = out.shape[0]
    assert len(prior) == 2 * int(controlled) and 1 <= len(states) <= 5
    assert 32 <= rows <= 2048 and rows % 32 == 0
    assert all(x.shape[0] == rows and x.shape[1] == 2304 for x in (*states, *prior))
    assert out.shape[1] == (2304 if mlp else 2240)
    qkv = w["qkv"]
    ctrl = w["controllers"]
    if mlp and ("INK_MOE_LOW_X" in variant) != (low_x is not None):
        raise ValueError("Missing or unexpected low X plane")
    metrics = [] if counters is None else [counters]
    low = [low_x] if low_x is not None else []
    params = w["message" if controlled else "post" if mlp else "front"]
    participants = min(4, rows // 32 * groups)
    coords = [ttnn.CoreCoord(i % 11, i // 11) for i in range(participants * 24)]
    stop = (len(coords) // 11) * 11
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(coords[0], coords[stop - 1]), ttnn.CoreRange(coords[stop], coords[-1])])
    xy = [(p.x, p.y) for p in (mesh.worker_core_from_logical_core(c) for c in coords)]
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    compute.enable_trisc2_rvv = True
    a, b, cargs = [], [], []
    inputs = [*states, *prior, *([states[-1]] * (7 - len(states) - len(prior))), params, out]
    split = "INK_LOW_QKV" in variant and not mlp
    pipe = "INK_WIDE_PIPE" in variant
    share = not mlp and participants == 4 and "INK_WIDE_SHARE_W" in variant and "qkv_planes" not in w
    extras = [t.buffer_address() for t in inputs[:8]] if pipe else []
    strips = buffers(cores)
    if pipe:
        strips[0] = ttnn.CBDescriptor(
            total_size=22 * 6144,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=6, data_format=ttnn.float32, page_size=6144)],
        )
        strips[-1] = buffer(cores, 15, ttnn.bfloat16, 48 if split else 96)
    for i, c in enumerate(coords):
        group = i // 24
        members = xy[group * 24 : (group + 1) * 24]
        args = [i % 24, group, rows // 32, len(states), int(controlled), int(mlp), groups, participants]
        peer_args = []
        if share:
            peer_args = [0] * (8 - len(extras)) + [x | (y << 8) for x, y in xy[i % 24 :: 24]]
        a.append((c, [*args, qkv.buffer_address(), ctrl.buffer_address(), *extras, *peer_args]))
        b.append(
            (
                c,
                [
                    *args,
                    *[t.buffer_address() for t in inputs],
                    *[x | (y << 8) for x, y in members],
                    *[t.buffer_address() for t in low],
                    *(t.buffer_address() for t in metrics),
                ],
            )
        )
        cargs.append((c, args))
    flags = [(flag, "1") for flag in variant if not (flag == "INK_LOW_QKV" and mlp)]
    if "INK_SIX_QKV" in variant and "INK_HALF_QKV" not in variant:
        raise ValueError("Six-bit QKV leading terms need binary16 operands")
    if "INK_HALF_QKV" in variant or "half_qkv" in w or "INK_QKV_SIGNS" in variant or "qkv_signs" in w:
        from ..decoder.planes import validate_half

        validate_half(w, variant)
    local_qkv = "INK_LOCAL_QKV" in variant and not mlp
    if local_qkv:
        compute.dst_full_sync_en = True
    if mlp:
        excluded = {"INK_LOCAL_QKV"}
        if "INK_HALF_MLP" not in variant:
            excluded.add("INK_HALF_QKV")
        flags = [f for f in flags if f[0] not in excluded]
    if local_qkv and (not split or "qkv_planes" in w):
        raise ValueError("Local K masks require ordinary weights and paired inputs")
    if not share:
        flags = [f for f in flags if f[0] != "INK_WIDE_SHARE_W"]
    local_ctrl = "INK_LOCAL_CTRL" in variant and controlled
    if local_ctrl:
        from ..controller.planes import validate_local_controller

        validate_local_controller(w, variant)
        if "INK_CTRL_UP_INPUT" in variant:
            from ..stripe.program import alias_up_inputs

            alias_up_inputs(cores, strips)
    else:
        flags = [f for f in flags if f[0] != "INK_LOCAL_CTRL"]
    if controlled and "ctrl_planes" in w:
        from ..controller.planes import controller_flag

        flags.append(controller_flag(w, variant))
    if "qkv_planes" in w and not mlp:
        flags.append(("INK_QKV_PLANES", str(validate_qkv(w, visit, split))))
    desc = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../wide/reader.cpp",
                cores,
                [qkv, states[0]] if pipe else [qkv],
                ttnn.ReaderConfigDescriptor(),
                a,
                flags,
            ),
            kernel(
                "../wide/writer.cpp",
                cores,
                [states[0], out, *metrics],
                ttnn.WriterConfigDescriptor(),
                b,
                flags + ([("INK_STRIPE_COUNTERS", "1")] if metrics else []),
            ),
            kernel("../wide/compute.cpp", cores, [], compute, cargs, flags),
        ],
        cbs=[
            buffer(cores, 0, ttnn.bfloat16, 144 if split else 72),
            *([buffer(cores, 18, ttnn.float32, 2)] if split else []),
            buffer(cores, 1, ttnn.bfloat16, 216),
            *strips,
            *([buffer(cores, 60, ttnn.bfloat16, 16)] if local_qkv or local_ctrl else []),
            *([buffer(cores, 39, ttnn.uint32, 1)] if metrics else []),
            *([buffer(cores, 19, ttnn.bfloat16, 2)] if pipe else []),
            buffer(cores, 16, ttnn.float32, 1),
            buffer(cores, 17, ttnn.float32, 3),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(8)],
    )
    ttnn.generic_op([qkv, ctrl, *inputs, *low, *metrics], desc)
    return out
