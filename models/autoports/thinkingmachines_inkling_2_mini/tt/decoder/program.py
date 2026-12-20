# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One program per visit. No host round trips between block attention and the MoE residual."""

import ttnn

from ..attention.buffers import attention_buffers
from ..controller.program import buffers as controller_buffers
from ..fabric import fp32_compute_config
from ..layer import buffer, kernel, workers
from ..moe.program import FP32_COPIES
from ..moe.program import buffers as moe_buffers
from ..moe.program import semaphores
from ..rectangles import front_routes
from ..roofline import VISITS
from .planes import validate_qkv
from .variants import expert_schedule, float_history, paired_cache


def buffers(
    cores,
    stripe=False,
    fixed=False,
    dual=False,
    resident=False,
    paired=False,
    float_ring=False,
    tiny=False,
    tiny_heads=False,
    cache_heads=False,
    prefetch_heads=False,
    expert_planes=False,
    local_wo=False,
    up_input=False,
    fold=False,
    expert_rows=False,
    key_scope=None,
    sliding=False,
):
    if stripe:
        from ..stripe.program import buffers as front_buffers
    else:
        front_buffers = controller_buffers
    # CB2 receives normalized activations. CB47 is used only after every worker has consumed CB2.
    shared = ttnn.CBDescriptor(
        total_size=72 * 2048,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (2, 47)
        ],
    )
    weights = buffer(cores, 1, ttnn.bfloat16, 16)
    if dual:
        # All four router projections retire before the schedule is broadcast.
        # Each worker then uses either CB1 (reader) or CB51 (writer) for W13.
        weights = ttnn.CBDescriptor(
            total_size=16 * 2048,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (1, 51)
            ],
        )
    front = front_buffers(cores, tiny=True) if tiny else front_buffers(cores)
    if float_ring:
        # Corrected inputs already occupy three high/low tiles per branch.
        # The 36-tile legacy row conversion never runs on this path.
        front[-3] = buffer(cores, 13, ttnn.bfloat16, 6)
    options = {"paired": True} if paired else {}
    if float_ring:
        options["float_ring"] = True
    if tiny_heads:
        options.update(low_gate=True, tiny_heads=True, cache_heads=cache_heads, prefetch_heads=prefetch_heads)
    attention = attention_buffers(cores, fixed=fixed, **options)
    if sliding:
        if expert_rows or not (resident and key_scope is not None and float_ring and paired):
            raise ValueError("Sliding helpers require the resident B1 value and prologue buffers")
        # CB21 is shared below. The same addresses for CB22 and CB26
        # let each helper write V and read the current prologue output.
        attention[2] = buffer(key_scope, 22, ttnn.bfloat16, 32)
        attention[5] = buffer(key_scope, 26, ttnn.bfloat16, 9)
    if expert_rows:
        # SDPA has released CB22 before the expert exchange starts.
        # Keep two 9-tile rows available while CB60 reuses CB3.
        attention[2] = ttnn.CBDescriptor(
            total_size=32 * 2048,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (22, 55)
            ],
        )
    if fold:
        # SDPA releases CB31 after its four BF16 stripes have been
        # gathered into WO inputs. Its two FP32 tiles then stage the
        # folded W13 results, with an independent PACK-to-UNPACK CB.
        attention[6] = ttnn.CBDescriptor(
            total_size=8192,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=31, data_format=ttnn.bfloat16, page_size=2048),
                ttnn.CBFormatDescriptor(buffer_index=62, data_format=ttnn.float32, page_size=4096),
            ],
        )
    if resident:
        if not stripe:
            raise ValueError("Resident projections require the striped input layout")
        # CB7 holds exactly three half tiles. The older non-striped
        # controller needs room for whole 2304-channel rows here.
        front[1] = buffer(cores, 7, ttnn.float32, 3)
        # The KV publish barrier precedes all CB21 reads. CB15 is dead
        # at QKV, then reused only after the attention TP reduction.
        # 48 accommodates both 6-tile control and 16-tile key streams.
        front[-1] = ttnn.CBDescriptor(
            total_size=48 * 2048,
            # The helper writer needs the same CB21 base as the owner.
            # Its spare CB15 alias has no producer or consumer.
            core_ranges=cores if key_scope is None else key_scope,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (15, 21)
            ],
        )
        attention.pop(1)
    # The attention output retires before the first expert projection.
    # Its tiles can hold one sparse K class of the active expert.
    activation = ttnn.CBDescriptor(
        total_size=24 * 2048,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)
            for i in ((3, 60) if expert_planes else (3,))
        ],
    )
    if up_input:
        from ..stripe.program import alias_up_inputs

        assert stripe and not tiny
        alias_up_inputs(cores, front)
    experts = moe_buffers(cores, fold=fold)
    # The complete QKV input retires before SDPA. Its next producer
    # waits for WO and the attention TP reduction before the MLP.
    inputs = buffer(cores, 0, ttnn.bfloat16, 72)
    if local_wo:
        inputs = ttnn.CBDescriptor(
            total_size=72 * 2048,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048) for i in (0, 61)
            ],
        )
    return [
        inputs,
        weights,
        shared,
        activation,
        *front,
        buffer(cores, 16, ttnn.float32, 1),
        buffer(cores, 17, ttnn.float32, 1),
        *attention,
        *[buffer(cores, i, ttnn.float32, n) for i, n in ((32, 3), (33, 1), (34, 1), (35, 1))],
        *experts[:5],
        *experts[6:],
    ]


def descriptor(
    fabric, visit, weights, states, prior, positions, pages, cache, residual, output, *, chunk, stats=None, variant=()
):
    variant = expert_schedule(variant)
    compact_send = "INK_FOLD_SEND_B1" in variant
    if compact_send:
        variant = tuple(k for k in variant if k != "INK_FOLD_SEND_B1")
    sliding_requested = "INK_SLIDING_KV" in variant
    if sliding_requested:
        variant = tuple(k for k in variant if k != "INK_SLIDING_KV")
    key_requested = "INK_KEY_GLOBAL" in variant
    if key_requested:
        variant = tuple(k for k in variant if k != "INK_KEY_GLOBAL")
    fold = "INK_MOE_FOLD" in variant
    index = VISITS[visit]
    ctrl = 18 <= visit < 42
    save = index % 6 == 0
    full = index % 6 == 5
    batch = fabric.valid_rows
    if fold and batch == 1:
        variant = tuple(k for k in variant if k != "INK_MOE_ROWSEND")
    assert batch in (1, 2, 4, 8, 16) and (not chunk or batch > 1)
    if batch in (2, 4, 8):
        if not {"INK_STRIPE", "INK_DIRECT", "INKLING_FIXED_SPLITS"}.issubset(variant):
            raise ValueError("Intermediate batches require tiled stripes and fixed attention")
        variant = (*variant, "INK_HALF_FACES")
    assert len(prior) == (2 if ctrl else 0) and len(states) == 1 + (index + 5) // 6
    assert 1 <= len(states) + int(save) <= 5
    raw, kv, attn_history, mlp_history = cache
    float_ring = float_history(variant)
    if float_ring and not {"INK_CORRECT_CTRL", "INK_TILED_PAIR", "INK_STRIPE"}.issubset(variant):
        raise ValueError("Full history needs the compact two-term controller bank")
    if raw.dtype != (ttnn.float32 if float_ring else ttnn.bfloat16):
        raise ValueError("Raw cache dtype and attention history mode disagree")
    paired = paired_cache(variant, visit, raw, kv)
    if paired:
        variant = (*variant, "INK_PAIRED_ATTN")
    elif "INK_BYTE_KV" in variant:
        variant = tuple(
            k
            for k in variant
            if k
            not in (
                "INK_BYTE_KV",
                "INK_NINTH_BIT",
                "INK_OFFSET_KV",
                "INK_PIPE_BYTES",
                "INK_WIDE_BYTES",
                "INK_CARRY_BYTES",
                "INK_SAT_BYTES",
                "INK_FLOAT_ATTN",
                "INK_TYPED_PLANES",
                "INK_TINY_HEADS",
                "INK_HEAD_CACHE",
                "INK_PREFETCH_HEAD_PLANES",
                "INK_DENSE_HEADS",
                "INK_HEAD_PLANES",
                "INK_HEAD_VECTOR",
                "INK_HALF_RNE",
                "INK_ALIGNED_HALF_RNE",
            )
        )
    coords, cores = workers(72)
    xy = [p.x | p.y << 8 for p in fabric.workers]
    routes = front_routes([(p.x, p.y) for p in fabric.workers])
    copies = (*FP32_COPIES, 42) if "INK_MOE_GROUP" in variant else FP32_COPIES
    compute = fp32_compute_config(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        unpack_to_dest_fp32=(*copies, 62) if fold else copies,
        math_approx_mode=False,
    )
    compute.enable_trisc2_rvv = True
    w = weights
    r = [
        w["controllers"],
        w["qkv"],
        w["unfolded" if "INK_PRECISE_HISTORY" in variant else "coeff"],
        raw,
        positions,
        pages,
        kv,
        w["paired_profiles" if "INK_LOW_REL" in variant else "profiles"],
        w["o"],
        w["router"],
        w["bias"],
        w["w13"],
        w["w2"],
    ]
    read_tensors = [
        w["qkv"],
        w["unfolded" if "INK_PRECISE_HISTORY" in variant else "coeff"],
        raw,
        positions,
        pages,
        kv,
        w["bias"],
    ]
    write_tensors = [states[-1], raw, kv, positions, pages, w["attn_taps"]]

    def pad(xs):
        return [*xs, *prior, *([states[-1]] * (7 - len(xs) - len(prior)))]

    reads = pad(states)
    mlp = pad([*(states if save else states[:-1]), residual])
    params = [w["message"]] * 2 if ctrl else [w["front"], w["post"]]
    wr = [
        *reads,
        *mlp,
        states[-1],
        residual,
        output,
        *params,
        raw,
        kv,
        positions,
        pages,
        attn_history,
        mlp_history,
        w["attn_taps"],
        w["mlp_taps"],
    ]
    assert len(wr) == 27
    scaled = "factors" in w
    if scaled:
        r.append(w["factors"])
    elif any(flag in variant for flag in ("INK_MOE_LOW_X", "INK_MOE_LOW_A", "INK_MOE_OUTER")):
        raise ValueError("Two-term MoE variants require separately scaled expert weights")
    read_args = [t.buffer_address() for t in r]
    if "INK_PULL_STRIPES" in variant:
        if not {"INK_DIRECT", "INK_STRIPE"}.issubset(variant) or {"INK_FACECAST", "INK_HALF_FACES"}.intersection(
            variant
        ):
            raise ValueError("The pull path needs contiguous producer stripes")
    if "INK_LOW_QKV" in variant and not {"INK_DIRECT", "INK_RESIDENT", "INK_STRIPE"}.issubset(variant):
        raise ValueError("QKV correction requires resident direct stripes")
    if "INK_STRIPE_REUSE" in variant and "INK_STRIPE_VECTOR" not in variant:
        raise ValueError("Stripe reuse requires the row-vector reductions")
    dual = "INK_MOE_DUAL" in variant
    expert_planes = "INK_MOE_PLANES" in variant
    expert_rows = expert_planes and "INK_MOE_ROWSEND" in variant
    if expert_planes and "INK_MOE_ROWCAST" in variant:
        raise ValueError("The row exchange and expert planes need the same workspace")
    if expert_rows and not (fold and batch > 1):
        raise ValueError("The extra row buffer is reserved for folded multirow experts")
    # The fused four-tile wave uses the wide WO kernel exclusively.
    # Leave the narrow control masks on the original accumulation order.
    compute_flags = [
        (name, "8" if name == "INK_MOE_PLANES" else "1")
        for name in variant
        if not (name == "INK_WO_MASK_WAVE" and "INK_WO_FUSE" in variant)
    ]
    # With contiguous input, the DM is the sole producer of CB2.
    # fold_tiled requires PACK ownership of a previously unused CB2.
    if {"INK_BATCH_STRIPES", "INK_FOLD_BATCH"}.issubset(variant) and "INK_FOLD_COMPACT" not in variant:
        raise ValueError("Fold contiguous stripes directly to avoid dual CB2 producers")
    if "INK_QKV_PIPE" in variant and not (
        (batch == 1 and "INK_FOLD_QKV" in variant)
        or (batch in (2, 4) and {"INK_FOLD_COMPACT", "INK_BATCH_READ"}.issubset(variant))
    ):
        raise ValueError("Pipelined QKV needs folded stripes pulled into disjoint regions")
    if "INK_MASK_QKV_FACES" in variant and not {"INK_MASK_QKV_ROWS", "INK_BATCH_READ"}.issubset(variant):
        raise ValueError("Face-major stripes require compact multirow QKV pulls")
    if "INK_MASK_QKV_ROWS" in variant and "INK_FOLD_COMPACT" not in variant:
        raise ValueError("Vector QKV masks require direct folding of compact stripes")
    if "INK_FOLD_COMPACT" in variant and not {"INK_BATCH_STRIPES", "INK_FOLD_BATCH"}.issubset(variant):
        raise ValueError("Direct folding requires contiguous stripes and the two-bank projection")
    if "INK_BATCH_READ" in variant and "INK_BATCH_STRIPES" not in variant:
        raise ValueError("Batch reads need contiguous multirow stripes")
    if "INK_BATCH_STRIPES" in variant:
        required = {"INK_LOW_QKV", "INK_MOE_LOW_X", "INK_DIRECT", "INK_STRIPE", "INK_HALF_FACES"}
        if batch not in (2, 4) or not required.issubset(variant) or "INK_FACECAST" in variant:
            raise ValueError("Compact stripes need two or four rows and both activation terms")
        compute_flags.append(("INK_COMPACT_ROWS", str(batch)))
    local_wo = "INK_LOCAL_WO" in variant
    local_ctrl = "INK_LOCAL_CTRL" in variant
    if local_wo:
        from ..controller.planes import validate_local_output

        validate_local_output(w["o"], w.get("wo_planes", 1), "INKLING_LOW_WO" in variant)
    if local_ctrl and ctrl:
        from ..controller.planes import validate_local_controller

        if not {"INK_STRIPE", "INK_RESIDENT"}.issubset(variant):
            raise ValueError("Local controller masks require resident striped projections")
        validate_local_controller(w, variant)
    if "wo_planes" in w:
        n = w["wo_planes"]
        if "INKLING_LOW_WO" not in variant or n not in (2, 4, 8):
            raise ValueError("WO planes require corrected projection inputs")
        compute_flags.append(("INK_WO_PLANES", str(n)))
    if ctrl and "ctrl_planes" in w:
        from ..controller.planes import controller_flag

        if not {"INK_STRIPE", "INK_RESIDENT"}.issubset(variant):
            raise ValueError("Controller planes require resident striped projection buffers")
        # An expanded stream has to be consumed before it fits. Starting
        # it ahead of TP release would prevent the residual from arriving.
        early = {"INK_CTRL_STAGE", "INK_CTRL_BALANCE", "INK_CTRL_PRIORITY", "INK_CTRL_AHEAD"}
        compute_flags = [(k, v) for k, v in compute_flags if k not in early]
        compute_flags.append(controller_flag(w, variant))
    if "INK_LANE_QKV" in variant and "INK_LOCAL_QKV" not in variant:
        raise ValueError("Lane sums require local QKV")
    if "INK_FOLD_BATCH" in variant:
        required = {"INK_LANE_QKV", "INK_LOCAL_QKV", "INK_LOW_QKV", "INK_DIRECT", "INK_RESIDENT", "INK_HALF_FACES"}
        if batch not in (2, 4) or not required.issubset(variant):
            raise ValueError("Folding multiple QKV rows needs two or four split, tiled inputs")
        compute_flags.append(("INK_FOLD_ROWS", str(batch)))
    if "INK_FOLD_QKV" in variant:
        if batch != 1 or not {
            "INK_LANE_QKV",
            "INK_STRIPE_LINEAR",
            "INK_PULL_STRIPES",
            "INK_DIRECT",
            "INK_RESIDENT",
        }.issubset(variant):
            raise ValueError("Folded inputs require single-row contiguous high and low stripes")
        if {"INK_HALF_FACES", "INK_FACECAST"}.intersection(variant):
            raise ValueError("Folded inputs require untiled stripe delivery")
    if w.get("half_wo", False) != ("INK_HALF_WO" in variant):
        raise ValueError("WO weight format mismatch")
    if w.get("half_mlp", False) != ("INK_HALF_MLP" in variant):
        raise ValueError("W13 and router precision mismatch")
    if "INK_SIX_QKV" in variant and "INK_HALF_QKV" not in variant:
        raise ValueError("Six-bit QKV leading terms need binary16 operands")
    if "INK_HALF_QKV" in variant or "half_qkv" in w or "INK_QKV_SIGNS" in variant or "qkv_signs" in w:
        from .planes import validate_half

        validate_half(w, variant)
    if "INK_LOCAL_QKV" in variant and ("qkv_planes" in w or "INK_LOW_QKV" not in variant):
        raise ValueError("Local K masks require ordinary weights and corrected input stripes")
    if not expert_planes and {"INK_MOE_FINE_A", "INK_MOE_CACHE", "INK_MOE_SUM", "INK_MOE_AHEAD"}.intersection(variant):
        raise ValueError("Packed activation tails and mask reuse require the split expert path")
    if "qkv_planes" in w:
        n = validate_qkv(w, visit, "INK_LOW_QKV" in variant)
        compute_flags.append(("INK_QKV_PLANES", str(n)))
    if w.get("route_signs", False) != ("INK_ROUTE_SIGNS" in variant):
        raise ValueError("Router weights and partial sum signs disagree")
    if "INK_GROUP_AHEAD" in variant and ("INK_MOE_GROUP" not in variant or "INK_ROUTER_AHEAD" in variant):
        raise ValueError("Prefetch either the ordinary or the grouped router with its own scheduler")
    if "INK_MOE_GROUP" in variant and not {"INK_MOE_BLOCK", "INK_ROUTE_SUM"}.issubset(variant):
        raise ValueError("Distributed router needs two planes per worker and blocked reads")
    if "INK_ROUTE_SUM" in variant and w.get("route_planes") != 8:
        raise ValueError("Four router partials require eight planes")
    if "route_planes" in w:
        n = w["route_planes"]
        if n not in (2, 4, 8) or tuple(w["router"].shape) != (4 * n, 2304, 32):
            raise ValueError("Wrong router bank size")
        compute_flags.append(("INK_ROUTE_PLANES", str(n)))
    tiny = "INK_CTRL_TINY" in variant and batch <= 4 and not local_ctrl
    if tiny:
        if not {"INK_STRIPE", "INK_TILED_PAIR", "INK_CORRECT_CTRL"}.issubset(variant):
            raise ValueError("Eight-row down tiles require two-term controller stripes")
        compute_flags.append(("INK_TINY_DOWN", "1"))
    if scaled and "INK_MOE_OUTER" not in variant:
        compute_flags.append(("INK_MOE_OUTER", "1"))
    if fold:
        compute_flags.append(("INK_MOE_FOLD_PAIR", "1"))
        if compact_send and batch == 1 and not chunk:
            compute_flags.extend((("INK_MOE_FOLD_ACT", "1"), ("INK_MOE_FOLD_ONE", "1"), ("INK_MOE_ONE_SEND", "1")))
        elif batch > 1 or "INK_MOE_ALL_ACT" in variant:
            compute_flags.append(("INK_MOE_FOLD_ACT", "1"))
    if dual:
        compute_flags.append(("INK_MOE_WRITER_ROWS", "3"))
    # Only non-chunk decode against an actual six-plane cache. The outer
    # segments of visit_schedule have already removed INK_BYTE_KV.
    key_scope, extra_buffers, helpers = None, [], []
    if key_requested and full and paired and not chunk and "INK_BYTE_KV" in variant:
        from ..attention.key_support import setup

        if not {"INK_RESIDENT", "INKLING_DUAL_KV", "INKLING_FIXED_SPLITS", "INKLING_FAST_DECODE"}.issubset(variant):
            raise ValueError("Global key helpers need the 48-tile ring and independent V reader")
        # Append the helper coordinate after the weights, keeping every
        # existing offset unchanged. Helpers use no rank-specific operands.
        compute_flags.append(("INK_FUSED_KEY_HELPER", str(len(read_args))))
        key_scope, helper_xy, helpers = setup(
            fabric.mesh,
            cores,
            xy,
            batch,
            True,
            [*compute_flags, ("INKLING_TIMING", "1")],
            positions,
            pages,
            kv,
            None,
            extra_buffers,
        )
    sliding = sliding_requested and not full and batch == 1 and paired and not chunk and "INK_BYTE_KV" in variant
    if sliding:
        from ..attention.sliding import sliding_setup

        compute_flags.append(("INK_FUSED_SLIDING", str(len(read_args))))
        key_scope, page_routes, helpers = sliding_setup(
            fabric.mesh, cores, xy, compute_flags, positions, pages, kv, extra_buffers
        )
    flags = compute_flags.copy()
    if stats is not None:
        flags.append(("INK_PROFILE", "1"))
        write_tensors.append(stats)
        wr.append(stats)
    if dual:
        wr.append(w["w13"])
    write_args = [t.buffer_address() for t in wr] + routes
    static = [batch, len(states), int(full), int(ctrl), int(save), int(chunk)]
    cargs = [(c, [i, *static]) for i, c in enumerate(coords)]

    def kernels(rank):
        common = [(c, [*args, *fabric.worker_args(rank, i), *xy]) for i, (c, args) in enumerate(cargs)]
        requests = [(c, [*a, *read_args]) for c, a in common]
        if sliding:
            for i, (_, args) in enumerate(requests):
                args.extend(page_routes.get(i, (0, 0)))
        elif helpers:
            for i, (_, args) in enumerate(requests):
                args.append(helper_xy[(i // 32) * 16 + i % 16] if i < 64 else 0)
        return [
            kernel(
                "../decoder/reader.cpp",
                cores,
                read_tensors,
                ttnn.ReaderConfigDescriptor(),
                requests,
                flags,
            ),
            kernel(
                "../decoder/writer.cpp",
                cores,
                write_tensors,
                ttnn.WriterConfigDescriptor(),
                [(c, [*a, *write_args]) for c, a in common],
                flags,
            ),
            kernel("../decoder/compute.cpp", cores, [], compute, cargs, compute_flags),
            *helpers,
        ]

    scope = cores if key_scope is None else key_scope
    sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=scope, initial_value=0) for i in range(3)]
    program = fabric.program(
        kernels,
        buffers(
            cores,
            "INK_STRIPE" in variant,
            "INKLING_FIXED_SPLITS" in variant,
            dual=dual,
            resident="INK_RESIDENT" in variant,
            paired=paired,
            float_ring=float_ring,
            tiny=tiny,
            tiny_heads="INK_TINY_HEADS" in variant,
            cache_heads="INK_HEAD_CACHE" in variant,
            prefetch_heads="INK_PREFETCH_HEAD_PLANES" in variant,
            expert_planes=expert_planes or "INK_LOCAL_QKV" in variant or local_ctrl,
            local_wo=local_wo,
            up_input=local_ctrl and "INK_CTRL_UP_INPUT" in variant,
            fold=fold,
            expert_rows=expert_rows,
            key_scope=key_scope,
            sliding=sliding,
        )
        + extra_buffers,
        sem,
        extra_semaphores=semaphores(cores),
        variant=variant,
    )
    return [*r, *wr, output], program
