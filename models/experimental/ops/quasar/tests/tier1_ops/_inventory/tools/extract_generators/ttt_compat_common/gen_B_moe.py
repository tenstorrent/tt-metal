# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json

OUT = "/tmp/claude-1211405880/s/892938608155/scratchpad/parts/B_moe.json"
P = "models/demos/gpt_oss/tt/"
DS = "models/demos/deepseek_v3_d_p/tt/moe/"
TU = "models/demos/gpt_oss/tests/unit/"
H = 2880
E = 128
K = 4

DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
L1 = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}


def T(shape, dtype="BFLOAT16", layout="TILE", mem=DRAM):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": dict(mem)}


def M(mem):
    d = dict(mem)
    d["k"] = "mem"
    return d


def lit(v):
    return {"k": "lit", "v": v}


def dt(v):
    return {"k": "dtype", "v": v}


def lay(v):
    return {"k": "layout", "v": v}


def expr(v):
    return {"k": "expr", "v": v}


def cfg(kind, fields):
    return {"k": "cfg", "kind": kind, "fields": fields}


def tl(*ts):
    return {"k": "tlist", "v": list(ts)}


def retag(t, **kw):
    n = json.loads(json.dumps(t))
    for k, v in kw.items():
        if k == "mem":
            n["mem"] = dict(v)
        else:
            n[k] = v
    return n


SOFTMAX_CFG = cfg(
    "WormholeComputeKernelConfig",
    {"math_fidelity": "HiFi3", "math_approx_mode": False, "fp32_dest_acc_en": True, "packer_l1_acc": False},
)
TILE32 = lit("ttnn.Tile([32, 32])")

records = []


class Ctx:
    def __init__(self, shape, skus, arch, reached, phase, tp, ep, sp, links):
        self.shape, self.skus, self.arch, self.reached, self.phase = shape, skus, arch, reached, phase
        self.tp, self.ep, self.sp, self.links = tp, ep, sp, links


def emit(ctx, op, src, args, kwargs=None, outs=None, conf="resolved", notes="", ccl=None, count_hint=None):
    r = {
        "op": op,
        "source": src,
        "reached_from": list(ctx.reached),
        "models": ["gpt-oss-120b"],
        "phase": ctx.phase,
        "mesh": {"shape": list(ctx.shape), "skus": list(ctx.skus)},
        "multi_device": ccl is not None,
        "args": args,
        "kwargs": kwargs or {},
        "outs": outs or [],
        "confidence": conf,
        "notes": notes,
    }
    if ccl is not None:
        r["ccl"] = ccl
    if count_hint:
        r["count_hint"] = count_hint
    records.append(r)


def ccl(axis, topo, links, dim, ring):
    return {"cluster_axis": axis, "topology": topo, "num_links": links, "dim": dim, "ring_size": ring}


# ----------------------------------------------------------------------------------------------- router
def router_weights(e=E):
    return T([H, e]), T([1, e])


def topk_router(ctx, g, use_tp, e=E, conf="resolved"):
    """topk.py topk_router: g = logits [T, e]."""
    Tn = g["shape"][0]
    if g["dtype"] != "BFLOAT16":
        emit(ctx, "ttnn.typecast", P + "topk.py:29", [g], {"dtype": dt("BFLOAT16")}, [retag(g, dtype="BFLOAT16")], conf)
        g = retag(g, dtype="BFLOAT16")
    vals = T([Tn, K], "BFLOAT16", "TILE", g["mem"])
    idx = T([Tn, K], "UINT16", "TILE", g["mem"])
    emit(ctx, "ttnn.topk", P + "topk.py:31", [g], {"k": lit(K), "dim": lit(-1), "sorted": lit(True)}, [vals, idx], conf)
    if not use_tp:
        emit(ctx, "ttnn.zeros_like", P + "topk.py:34", [g], {}, [g], conf)
    emit(
        ctx,
        "ttnn.softmax",
        P + "topk.py:46",
        [vals],
        {"dim": lit(1), "numeric_stable": lit(True), "compute_kernel_config": SOFTMAX_CFG},
        [vals],
        conf,
        notes="compute config from ttnn.init_device_compute_kernel_config(arch, HiFi3, approx=False, fp32_dest_acc_en=True, packer_l1_acc=False)",
    )
    if use_tp:
        return idx, vals
    dense = T([Tn, e], "BFLOAT16", "TILE", g["mem"])
    emit(ctx, "ttnn.scatter", P + "topk.py:52", [g], {"dim": lit(1), "index": idx, "src": vals}, [dense], conf)
    return idx, dense


def router_call(ctx, x, use_tp, conf="resolved", e=E, batch_size=1):
    """TopKRouter.__call__ for the 120b config (128 experts): generic linear path or WH fused op."""
    W, B = router_weights(e)
    Tn = 1
    for d in x["shape"][:-1]:
        Tn *= d
    # batched branch (only reached with 32 experts; handled in test_batched_prefill section)
    x2 = retag(x, shape=[Tn, H])
    emit(ctx, "ttnn.reshape", P + "topk.py:298", [x, lit([-1, H])], {}, [x2], conf)
    fused = e == 128 and ctx.arch == "WH" and Tn == 32 and use_tp
    if fused:
        h = x2
        if x2["dtype"] != "BFLOAT16":
            h = retag(x2, dtype="BFLOAT16")
            emit(ctx, "ttnn.typecast", P + "topk.py:448", [x2], {"dtype": dt("BFLOAT16")}, [h], conf)
        idx = T([32, K], "UINT16", "ROW_MAJOR", L1)
        w = T([32, K], "BFLOAT16", "ROW_MAJOR", L1)
        emit(
            ctx,
            "ttnn.experimental.topk_router_gpt",
            P + "topk.py:459",
            [h],
            {"weight_tensor": W, "bias_tensor": T([32, e]), "k": lit(K), "num_experts": lit(e)},
            [idx, w],
            conf,
            notes="WH fused matmul+topk+softmax (use_fused_op: 128 experts, not Blackhole, 32 tokens, throughput experts); outputs L1 RM per topk_router_gpt_device_operation.cpp",
        )
        return idx, w
    mem = L1 if Tn <= 128 else DRAM
    logits = T([Tn, e], x["dtype"], "TILE", mem)
    emit(
        ctx,
        "ttnn.linear",
        P + "topk.py:307",
        [x2, W],
        {"bias": B, "memory_config": M(mem), "compute_kernel_config": lit(None)},
        [logits],
        conf,
        notes="program config auto-selected (shape dependent); output dtype = input dtype; L1 when tokens<=128 else DRAM",
    )
    return topk_router(ctx, logits, use_tp, e, conf)


# ----------------------------------------------------------------------------------------------- low-throughput experts
def inter(tp):
    return H // tp


def mm_cfg(cores, in0_block_w, m, n, k):
    nc = cores[0] * cores[1]
    Nt = -(-n // 32)
    per_core_N = -(-Nt // nc)
    Kt = -(-k // 32)
    if Kt % in0_block_w != 0:
        ds = [d for d in range(2, in0_block_w + 1) if Kt % d == 0]
        in0_block_w = max(ds) if ds else Kt
    return cfg(
        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
        {
            "compute_with_storage_grid_size": list(cores),
            "in0_block_w": in0_block_w,
            "out_subblock_h": 1,
            "out_subblock_w": 1,
            "out_block_h": 1,
            "out_block_w": 1,
            "per_core_M": max(32, m) // 32,
            "per_core_N": per_core_N,
            "fuse_batch": False,
            "fused_activation": None,
            "mcast_in0": True,
        },
    )


def lt_weights(tp):
    I = inter(tp)
    return dict(
        gate=T([1, E, H, I], "BFLOAT4_B"),
        up=T([1, E, H, I], "BFLOAT4_B"),
        gb=T([1, E, I]),
        ub=T([1, E, I]),
        down=T([1, E, I, H], "BFLOAT4_B"),
        db=T([1, E, H]),
    )


def allreduce_tp(ctx, t, src=P + "experts/operations.py:96"):
    emit(
        ctx,
        "ttnn.all_reduce",
        src,
        [t],
        {"num_links": lit(ctx.links), "topology": lit("Ring"), "cluster_axis": lit(1)},
        [t],
        ccl=ccl(1, "Ring", ctx.links, None, ctx.shape[1]),
    )


def decode_lt(ctx, x, rw, conf="resolved"):
    """experts/decode.py decode_forward (one token)."""
    tp, ep = ctx.tp, ctx.ep
    I = inter(tp)
    w = lt_weights(tp)
    D = P + "experts/decode.py:"
    rw4 = retag(rw, shape=[1, 1, 1, E])
    emit(ctx, "ttnn.unsqueeze_to_4D", D + "57", [rw], {}, [rw4], conf)
    sp = retag(rw4, layout="ROW_MAJOR")
    emit(ctx, "ttnn.to_layout", D + "57", [rw4, lay("ROW_MAJOR")], {}, [sp], conf)
    if ep > 1:
        sp2 = retag(sp, shape=[1, E])
        emit(ctx, "ttnn.reshape", D + "62", [sp, lit([1, E])], {}, [sp2], conf)
        emit(
            ctx,
            "ttnn.moe_routing_remap",
            D + "61",
            [sp2, lit(K), lit(ep), lit(0)],
            {},
            [sp2],
            "inferred",
            notes="decode EP=mesh rows (4); remaps dense routing row to this row's experts; output shape assumed [1,128]",
        )
        sp = sp2
        rw = retag(sp2, layout="TILE")
        emit(ctx, "ttnn.tilize_with_zero_padding", D + "67", [sp2], {"use_multicore": lit(True)}, [rw], "inferred")
    gu_cfg = mm_cfg((3, 4), 30, 1, I, H)
    go = T([1, 1, 1, E, 1, I], "BFLOAT8_B", "TILE", L1)
    for proj, line, bias, bl, rl in (("gate", "73", "gb", "96", 93), ("up", "99", "ub", "123", 120)):
        emit(
            ctx,
            "ttnn.sparse_matmul",
            D + line,
            [x, w[proj]],
            {
                "sparsity": sp,
                "nnz": lit(None),
                "memory_config": M(L1),
                "output_tile": TILE32,
                "program_config": gu_cfg,
                "dtype": dt("BFLOAT8_B"),
            },
            [go],
            conf,
        )
        r1 = T([1, E, 1, I], "BFLOAT8_B", "TILE", L1)
        emit(ctx, "ttnn.reshape", D + str(rl), [go, lit([1, E, 1, I])], {}, [r1], conf)
        r2 = T([1, 1, E, I], "BFLOAT8_B", "TILE", L1)
        emit(ctx, "ttnn.transpose", D + str(rl + 1), [r1, lit(1), lit(2)], {}, [r2], conf)
        r3 = T([1, E, I], "BFLOAT8_B", "TILE", L1)
        emit(ctx, "ttnn.reshape", D + str(rl + 2), [r2, lit([1, E, I])], {}, [r3], conf)
        emit(ctx, "ttnn.add", D + bl, [r3, w[bias]], {"output_tensor": r3}, [r3], conf)
    g = T([1, E, I], "BFLOAT8_B", "TILE", L1)
    swiglu_ops(ctx, g, P + "experts/operations.py:", conf)
    di = T([E, 1, I], "BFLOAT8_B", "TILE", L1)
    emit(ctx, "ttnn.transpose", D + "128", [g, lit(1), lit(0)], {}, [di], conf)
    di2 = T([1, E, 1, I], "BFLOAT8_B", "TILE", L1)
    emit(ctx, "ttnn.reshape", D + "129", [di, lit([1, E, 1, I])], {}, [di2], conf)
    do = T([1, E, 1, H], "BFLOAT8_B", "TILE", L1)
    emit(
        ctx,
        "ttnn.sparse_matmul",
        D + "131",
        [di2, w["down"]],
        {
            "sparsity": sp,
            "nnz": lit(None),
            "memory_config": M(L1),
            "output_tile": TILE32,
            "is_input_a_sparse": lit(True),
            "program_config": mm_cfg((5, 6), 12, 1, H, I),
            "dtype": dt("BFLOAT8_B"),
        },
        [do],
        conf,
    )
    p = T([1, 1, E, H], "BFLOAT8_B", "TILE", L1)
    emit(ctx, "ttnn.permute", D + "156", [do, lit([0, 2, 1, 3])], {}, [p], conf)
    n3 = T([1, E, H], "BFLOAT8_B", "TILE", L1)
    emit(ctx, "ttnn.reshape", D + "157", [p, lit([1, E, H])], {}, [n3], conf)
    emit(ctx, "ttnn.add", D + "158", [n3, w["db"]], {"output_tensor": n3}, [n3], conf)
    rwp = retag(rw, shape=[E, 1])
    emit(ctx, "ttnn.permute", D + "159", [rw, lit([1, 0])], {}, [rwp], conf)
    rw3 = retag(rw, shape=[1, E, 1])
    emit(ctx, "ttnn.reshape", D + "160", [rwp, lit([1, E, 1])], {}, [rw3], conf)
    emit(ctx, "ttnn.mul", D + "162", [n3, rw3], {"output_tensor": n3}, [n3], conf)
    s = T([1, H], "BFLOAT8_B", "TILE", L1)
    emit(ctx, "ttnn.sum", D + "166", [n3], {"dim": lit(1)}, [s], conf)
    s4 = T([1, 1, 1, H], "BFLOAT8_B", "TILE", L1)
    emit(ctx, "ttnn.unsqueeze_to_4D", D + "168; " + D + "175", [s], {}, [s4], conf)
    if ep > 1:
        emit(
            ctx,
            "ttnn.all_reduce",
            P + "experts/operations.py:71",
            [s4],
            {"num_links": lit(ctx.links), "topology": lit("Ring"), "cluster_axis": lit(0)},
            [s4],
            conf,
            ccl=ccl(0, "Ring", ctx.links, None, ctx.shape[0]),
        )
        emit(ctx, "ttnn.unsqueeze_to_4D", D + "175", [s4], {}, [s4], conf)
    if tp > 1:
        allreduce_tp(ctx, s4)
    emit(ctx, "ttnn.reshape", D + "190", [s4, lit([1, 1, 1, H]), lit([1, 1, 32, H])], {}, [s4], conf)


def swiglu_ops(ctx, g, src, conf, out_gate=None):
    """experts/operations.py apply_swiglu (decode)."""
    lim, alpha = 7.0, 1.702
    emit(ctx, "ttnn.clamp", src + "24", [g], {"min": lit(None), "max": lit(lim), "output_tensor": g}, [g], conf)
    emit(ctx, "ttnn.clamp", src + "25", [g], {"min": lit(-lim), "max": lit(lim), "output_tensor": g}, [g], conf)
    emit(ctx, "ttnn.mul", src + "28", [g, lit(alpha)], {}, [g], conf)
    emit(ctx, "ttnn.sigmoid", src + "29", [g], {}, [g], conf)
    emit(ctx, "ttnn.mul", src + "32", [g, g], {"output_tensor": g}, [g], conf)
    emit(ctx, "ttnn.add", src + "35", [g, lit(1)], {"output_tensor": g}, [g], conf)
    emit(ctx, "ttnn.mul", src + "36", [g, g], {"output_tensor": g}, [g], conf)


def prefill_lt(ctx, x, rw, conf="resolved"):
    """experts/prefill.py prefill_forward; x [1,1,S,H], rw [S,128]."""
    tp, sp_ = ctx.tp, ctx.sp
    I = inter(tp)
    w = lt_weights(tp)
    S = x["shape"][2]
    F = P + "experts/prefill.py:"
    if sp_ > 1:
        xs = retag(x, shape=[1, 1, S // sp_, H])
        rs = retag(rw, shape=[S // sp_, E])
        emit(
            ctx,
            "ttnn.reduce_scatter",
            F + "35",
            [x],
            {
                "dim": lit(2),
                "cluster_axis": lit(0),
                "memory_config": M(x["mem"]),
                "topology": lit("Ring"),
                "num_links": lit(ctx.links),
            },
            [xs],
            conf,
            ccl=ccl(0, "Ring", ctx.links, 2, ctx.shape[0]),
            notes="_reshard_for_sequence_parallel: replicated input -> SP rows, rescaled by 1/sp",
        )
        emit(
            ctx,
            "ttnn.reduce_scatter",
            F + "43",
            [rw],
            {
                "dim": lit(0),
                "cluster_axis": lit(0),
                "memory_config": M(rw["mem"]),
                "topology": lit("Ring"),
                "num_links": lit(ctx.links),
            },
            [rs],
            conf,
            ccl=ccl(0, "Ring", ctx.links, 0, ctx.shape[0]),
        )
        emit(ctx, "ttnn.mul", F + "52", [xs, lit(1.0 / sp_)], {"output_tensor": xs}, [xs], conf)
        emit(ctx, "ttnn.mul", F + "53", [rs, lit(1.0 / sp_)], {"output_tensor": rs}, [rs], conf)
        x, rw = xs, rs
    s = x["shape"][2]
    G = s // 32
    emit(ctx, "ttnn.unsqueeze_to_4D", F + "79", [x], {}, [x], conf)
    h4 = retag(x, shape=[1, G, 32, H])
    emit(ctx, "ttnn.reshape", F + "80", [x, lit([1, G, 32, H])], {}, [h4], conf)
    ps = T([1, 1, 1, E], "BFLOAT16", "ROW_MAJOR", DRAM)
    psr = T([1, 1, G, E], "BFLOAT16", "ROW_MAJOR", DRAM)
    emit(
        ctx,
        "ttnn.repeat",
        F + "85",
        [ps, lit([1, 1, G, 1])],
        {},
        [psr],
        conf,
        notes="prefill_sparsity: [1,1,ep=1,128] ones, ROW_MAJOR bf16 (from_torch default DRAM)",
    )
    gu_cfg = mm_cfg((3, 4), 30, 32, I, H)
    go = T([1, G, 1, E, 32, I], "BFLOAT8_B", "TILE", DRAM)
    gt = T([1, E, 1, G, 32, I], "BFLOAT8_B", "TILE", DRAM)
    g4 = T([1, E, s, I], "BFLOAT8_B", "TILE", DRAM)
    for proj, l_mm, l_t, l_r, l_bt, l_add, bias in (
        ("gate", 91, 104, 105, 106, 107, "gb"),
        ("up", 120, 137, 138, 139, 140, "ub"),
    ):
        emit(
            ctx,
            "ttnn.sparse_matmul",
            F + str(l_mm),
            [h4, w[proj]],
            {
                "sparsity": psr,
                "nnz": lit(E * G),
                "memory_config": M(DRAM),
                "output_tile": TILE32,
                "program_config": gu_cfg,
                "dtype": dt("BFLOAT8_B"),
            },
            [go],
            conf,
        )
        emit(
            ctx,
            "ttnn.transpose",
            F + str(l_t),
            [go, lit(1), lit(3)],
            {},
            [gt],
            "inferred",
            notes="rank-6 sparse_matmul output [1,G,1,E,32,I]",
        )
        emit(ctx, "ttnn.reshape", F + str(l_r), [gt, lit([1, E, s, I])], {}, [g4], "inferred")
        bt = T([E, 1, I])
        emit(ctx, "ttnn.transpose", F + str(l_bt), [w[bias], lit(1), lit(0)], {}, [bt], conf)
        emit(ctx, "ttnn.add", F + str(l_add), [g4, bt], {"output_tensor": g4}, [g4], conf)
        if proj == "gate":
            emit(
                ctx, "ttnn.clamp", F + "111", [g4], {"min": lit(None), "max": lit(7.0), "output_tensor": g4}, [g4], conf
            )
            emit(ctx, "ttnn.mul", F + "112", [g4, lit(1.702)], {}, [g4], conf)
            emit(ctx, "ttnn.sigmoid", F + "113", [g4], {}, [g4], conf)
            emit(ctx, "ttnn.mul", F + "115", [g4, g4], {"output_tensor": g4}, [g4], conf)
    emit(ctx, "ttnn.clamp", F + "145", [g4], {"min": lit(-7.0), "max": lit(7.0), "output_tensor": g4}, [g4], conf)
    emit(ctx, "ttnn.add", F + "146", [g4, lit(1)], {"output_tensor": g4}, [g4], conf)
    emit(ctx, "ttnn.mul", F + "147", [g4, g4], {"output_tensor": g4}, [g4], conf)
    emit(ctx, "ttnn.reshape", F + "154", [g4, lit([1, E, s, I])], {}, [g4], conf)
    ps2 = T([1, E], "BFLOAT16", "ROW_MAJOR", DRAM)
    emit(ctx, "ttnn.reshape", F + "158", [ps, lit([1, E])], {}, [ps2], conf)
    emit(ctx, "ttnn.mul", F + "159", [rw, ps2], {"output_tensor": rw}, [rw], conf)
    rwp = retag(rw, shape=[E, s])
    emit(ctx, "ttnn.permute", F + "166", [rw, lit([1, 0])], {}, [rwp], conf)
    rw4 = retag(rw, shape=[1, E, s, 1])
    emit(ctx, "ttnn.reshape", F + "167", [rwp, lit([1, E, s, 1])], {}, [rw4], conf)
    split = 1024
    if s > split:
        emit(
            ctx,
            "ttnn.split",
            F + "172",
            [g4, lit(split)],
            {"dim": lit(2)},
            [T([1, E, split, I], "BFLOAT8_B", "TILE", DRAM)] * (s // split),
            conf,
        )
        emit(
            ctx,
            "ttnn.split",
            F + "174",
            [rw4, lit(split)],
            {"dim": lit(2)},
            [retag(rw4, shape=[1, E, split, 1])] * (s // split),
            conf,
        )
        parts = s // split
        m = split
    else:
        parts = 1
        m = s
    dinp = T([1, E, m, I], "BFLOAT8_B", "TILE", DRAM)
    dout = T([1, E, m, H], "BFLOAT8_B", "TILE", DRAM)
    rws = retag(rw4, shape=[1, E, m, 1])
    emit(
        ctx,
        "ttnn.sparse_matmul",
        F + "183",
        [dinp, w["down"]],
        {
            "sparsity": ps,
            "nnz": lit(E),
            "memory_config": M(DRAM),
            "output_tile": TILE32,
            "is_input_a_sparse": lit(True),
            "program_config": mm_cfg((5, 6), 12, m, H, I),
            "dtype": dt("BFLOAT8_B"),
        },
        [dout],
        conf,
        count_hint=f"x{parts} splits per layer" if parts > 1 else None,
    )
    emit(ctx, "ttnn.reshape", F + "201", [dout, lit([1, E, m, H])], {}, [dout], conf)
    dbt = T([E, 1, H])
    emit(ctx, "ttnn.transpose", F + "202", [w["db"], lit(1), lit(0)], {}, [dbt], conf)
    emit(ctx, "ttnn.add", F + "203", [dout, dbt], {"output_tensor": dout}, [dout], conf)
    emit(ctx, "ttnn.mul", P + "experts/operations.py:53", [dout, rws], {"output_tensor": dout}, [dout], conf)
    red = T([1, 1, m, H], "BFLOAT8_B", "TILE", DRAM)
    emit(
        ctx, "ttnn.experimental.fast_reduce_nc", P + "experts/operations.py:66", [dout], {"dims": lit([1])}, [red], conf
    )
    emit(ctx, "ttnn.unsqueeze_to_4D", P + "experts/operations.py:66", [red], {}, [red], conf)
    for i in range(1, parts):
        a = T([1, 1, m * i, H], "BFLOAT8_B", "TILE", DRAM)
        emit(
            ctx,
            "ttnn.concat",
            F + "214",
            [tl(a, red)],
            {"dim": lit(2)},
            [T([1, 1, m * (i + 1), H], "BFLOAT8_B", "TILE", DRAM)],
            conf,
        )
    out = T([1, 1, s, H], "BFLOAT8_B", "TILE", DRAM)
    if tp > 1:
        allreduce_tp(ctx, out)
    if sp_ > 1:
        full = T([1, 1, S, H], "BFLOAT8_B", "TILE", DRAM)
        emit(
            ctx,
            "ttnn.all_gather",
            P + "experts/operations.py:106",
            [out],
            {"dim": lit(-2), "num_links": lit(ctx.links), "topology": lit("Ring"), "cluster_axis": lit(0)},
            [full],
            conf,
            ccl=ccl(0, "Ring", ctx.links, -2, ctx.shape[0]),
        )
        out = full
    emit(ctx, "ttnn.reshape", F + "336", [out, lit([1, 1, S, H]), lit([1, 1, max(32, S), H])], {}, [out], conf)


# ----------------------------------------------------------------------------------------------- throughput (WH 4x8)
def fused_decode_forward(ctx, x, idx, sc, conf="resolved"):
    FD = P + "experts_throughput/fused_decode.py:"
    links = ctx.links
    if x["layout"] != "ROW_MAJOR":
        xr = retag(x, layout="ROW_MAJOR", dtype="BFLOAT16")
        emit(
            ctx,
            "ttnn.to_layout",
            FD + "66",
            [x, lay("ROW_MAJOR")],
            {},
            [xr],
            conf,
            notes="bf8 TILE -> RM yields bf16" if x["dtype"] == "BFLOAT8_B" else "",
        )
        x = xr
    if x["mem"]["buffer"] != "L1":
        xl = retag(x, mem=L1)
        emit(ctx, "ttnn.to_memory_config", FD + "70", [x], {"memory_config": M(L1)}, [xl], conf)
        x = xl
    xr = retag(x, shape=[32, 1, 1, H])
    emit(ctx, "ttnn.reshape", FD + "84", [x, lit([32, 1, 1, H])], {}, [xr], conf)
    if sc["layout"] != "ROW_MAJOR":
        scr = retag(sc, layout="ROW_MAJOR")
        emit(ctx, "ttnn.to_layout", FD + "93", [sc, lay("ROW_MAJOR")], {}, [scr], conf)
    else:
        scr = sc
    sc_copy = retag(scr, shape=[32, 1, 1, K])
    emit(ctx, "ttnn.reshape", FD + "96", [scr, lit([32, 1, 1, K])], {}, [sc_copy], conf)
    if idx["layout"] != "ROW_MAJOR":
        ir = retag(idx, layout="ROW_MAJOR", mem=L1)
        emit(ctx, "ttnn.to_layout", FD + "101", [idx, lay("ROW_MAJOR")], {"memory_config": M(L1)}, [ir], conf)
    else:
        ir = idx
    if ir["mem"]["buffer"] != "L1":
        il = retag(ir, mem=L1)
        emit(ctx, "ttnn.clone", FD + "106", [ir], {"memory_config": M(L1)}, [il], conf)
        ir = il
    ir4 = retag(ir, shape=[32, 1, 1, K])
    emit(ctx, "ttnn.reshape", FD + "107", [ir, lit([32, 1, 1, K])], {}, [ir4], conf)
    if sc["layout"] != "ROW_MAJOR":
        sd = retag(sc, layout="ROW_MAJOR", mem=L1)
        emit(ctx, "ttnn.to_layout", FD + "111", [sc, lay("ROW_MAJOR")], {"memory_config": M(L1)}, [sd], conf)
    else:
        sd = sc
    if sd["mem"]["buffer"] != "L1":
        sl = retag(sd, mem=L1)
        emit(ctx, "ttnn.clone", FD + "118", [sd], {"memory_config": M(L1)}, [sl], conf)
        sd = sl
    sd4 = retag(sd, shape=[32, 1, 1, K])
    emit(ctx, "ttnn.reshape", FD + "119", [sd, lit([32, 1, 1, K])], {}, [sd4], conf)
    comb = T([K, 32, H], "BFLOAT16", "ROW_MAJOR", DRAM)
    emit(
        ctx,
        "ttnn.moreh_full",
        FD + "122",
        [],
        {
            "shape": lit([K, 32, H]),
            "fill_value": lit(0),
            "layout": lay("ROW_MAJOR"),
            "dtype": dt("BFLOAT16"),
            "memory_config": M(DRAM),
        },
        [comb],
        conf,
        notes="device=mesh_device kwarg omitted",
    )
    hs_meta = {
        "layout": "HEIGHT_SHARDED",
        "buffer": "L1",
        "shard": {"grid": [[6, 9, 6, 9]], "shape": [128, K], "orientation": "ROW_MAJOR"},
    }
    mapping = T([32, E], "UINT16", "ROW_MAJOR", DRAM)
    out_sparse = T([1, 128, H], "BFLOAT16", "ROW_MAJOR", DRAM)
    out_idx = T([1, 128, K], "UINT16", "ROW_MAJOR", hs_meta)
    out_sc = T([1, 128, K], "BFLOAT16", "ROW_MAJOR", hs_meta)
    emit(
        ctx,
        "ttnn.experimental.all_to_all_dispatch_metadata",
        FD + "134",
        [xr, ir4, sd4, mapping],
        {
            "cluster_axis": lit(0),
            "num_links": lit(links),
            "output_tensors": tl(out_sparse, out_idx, out_sc),
            "dispatch_algorithm": lit("DispatchAlgorithm.SPARSE_UNICAST"),
        },
        [out_sparse, out_idx, out_sc],
        "inferred",
        notes="cross_device_semaphore omitted; metadata shard core = bottom-right compute core (grid.x-1, grid.y-1), (6,9) assumed for a 7x10 Galaxy WH grid",
        ccl=ccl(0, None, links, None, ctx.shape[0]),
    )
    spl1 = retag(out_sparse, mem=L1)
    emit(ctx, "ttnn.to_memory_config", FD + "152", [out_sparse], {"memory_config": M(L1)}, [spl1], conf)
    sp2 = T([128, H], "BFLOAT16", "ROW_MAJOR", L1)
    emit(ctx, "ttnn.reshape", FD + "153", [spl1, lit([128, H])], {}, [sp2], conf)
    w0w1 = T(
        [12, 1, 4, 4, H + 32, 128],
        "BFLOAT4_B",
        "TILE",
        {
            "layout": "HEIGHT_SHARDED",
            "buffer": "DRAM",
            "shard": {
                "grid": "12 DRAM-bank-adjacent cores (optimal_dram_bank_to_logical_worker_assignment)",
                "shape": [4 * 4 * (H + 32), 128],
                "orientation": "ROW_MAJOR",
            },
        },
    )
    w2 = T(
        [12, 1, 4, 2, H + 32, 128],
        "BFLOAT4_B",
        "TILE",
        {
            "layout": "HEIGHT_SHARDED",
            "buffer": "DRAM",
            "shard": {
                "grid": "12 DRAM-bank-adjacent cores",
                "shape": [4 * 2 * (H + 32), 128],
                "orientation": "ROW_MAJOR",
            },
        },
    )
    emit(
        ctx,
        "ttnn.experimental.moe_gpt",
        FD + "158",
        [sp2],
        {
            "expert_indices": out_idx,
            "expert_scores": out_sc,
            "expert_mapping": T([32, E], "UINT16", "ROW_MAJOR", L1),
            "w0_w1_tensor": w0w1,
            "w2_tensor": w2,
            "cluster_axis": lit(0),
        },
        [],
        "inferred",
        notes="fused W0/W1/SwiGLU/A2A-ring/W2/combine; 4 experts per device; packed weight shapes inferred from create_fused_moe_gpt_config (12 WH DRAM banks)",
        ccl=ccl(0, None, None, None, ctx.shape[0]),
    )
    emit(
        ctx,
        "ttnn.experimental.selective_reduce_combine",
        FD + "174",
        [
            expr("moe_gpt_outputs[4]"),
            expr("moe_gpt_outputs[1]"),
            expr("moe_gpt_outputs[2]"),
            expr("moe_gpt_outputs[0]"),
        ],
        {
            "hidden_size": lit(H),
            "batch_size": lit(128),
            "seq_size": lit(1),
            "select_experts_k": lit(K),
            "cluster_axis": lit(0),
            "topology": lit("Ring"),
            "num_links": lit(links),
            "token_parallel_core_dim": lit(4),
            "data_parallel_core_dim": lit(3),
            "worker_cores": expr("12 combine cores from get_moe_gpt_combine_core_range(mesh, 3, 4)"),
            "mux_core_range_set": expr("2-column mux range right of combine cores"),
            "output_tensor": comb,
        },
        [comb],
        "inferred",
        ccl=ccl(0, "Ring", links, None, ctx.shape[0]),
        notes="optional_cross_device_semaphore omitted",
    )
    ct = retag(comb, layout="TILE")
    emit(ctx, "ttnn.to_layout", FD + "205", [comb, lay("TILE")], {}, [ct], conf)
    c4 = T([K, 1, 32, H], "BFLOAT16", "TILE", DRAM)
    emit(ctx, "ttnn.unsqueeze", FD + "208", [ct], {"dim": lit(1)}, [c4], conf)
    sct = retag(sc_copy, layout="TILE")
    emit(ctx, "ttnn.to_layout", FD + "218", [sc_copy, lay("TILE")], {}, [sct], conf)
    s1 = retag(sct, shape=[K, 1, 1, 32])
    emit(ctx, "ttnn.transpose", FD + "220", [sct, lit(0), lit(3)], {}, [s1], conf)
    s2 = retag(sct, shape=[K, 1, 32, 1])
    emit(ctx, "ttnn.transpose", FD + "222", [s1, lit(2), lit(3)], {}, [s2], conf)
    emit(ctx, "ttnn.mul", FD + "225", [c4, s2], {}, [c4], conf)
    sm = T([1, 1, 32, H], "BFLOAT16", "TILE", DRAM)
    emit(ctx, "ttnn.sum", FD + "229", [c4], {"dim": lit(0), "keepdim": lit(True)}, [sm], conf)
    sm8 = retag(sm, dtype="BFLOAT8_B")
    emit(ctx, "ttnn.typecast", FD + "231", [sm, dt("BFLOAT8_B")], {}, [sm8], conf)
    emit(
        ctx,
        "ttnn.all_reduce",
        FD + "233",
        [sm8],
        {"num_links": lit(links), "topology": lit("Ring"), "cluster_axis": lit(1), "memory_config": M(L1)},
        [retag(sm8, mem=L1)],
        conf,
        ccl=ccl(1, "Ring", links, None, ctx.shape[1]),
    )


def deepseek_prefill(ctx, x, idx, w, conf="inferred"):
    """experts_throughput/prefill.py _forward_prefill_deepseek_chunk, seq_per_device == seq_len_per_chip == 1024."""
    F = P + "experts_throughput/prefill.py:"
    S = 1024
    links = ctx.links
    xr = retag(x, layout="ROW_MAJOR")
    emit(ctx, "ttnn.to_layout", F + "310", [x, lay("ROW_MAJOR")], {}, [xr], conf)
    ir = retag(idx, layout="ROW_MAJOR")
    emit(ctx, "ttnn.to_layout", F + "317; " + F + "334", [idx, lay("ROW_MAJOR")], {}, [ir], conf)
    emit(ctx, "ttnn.to_layout", DS + "tt_moe_routing_setup.py:255", [ir, lay("TILE")], {}, [idx], conf)
    hist = expr("expert_histograms (per-device, 128 experts)")
    emit(
        ctx,
        "ttnn.experimental.deepseek_prefill.masked_bincount",
        DS + "tt_moe_routing_setup.py:262",
        [idx, expr("experts_in_dispatch_group [1,128] (from_torch, DRAM RM)"), lit(E), lit(K)],
        {},
        [],
        conf,
    )
    emit(
        ctx,
        "ttnn.experimental.deepseek_prefill.offset_cumsum",
        DS + "tt_moe_routing_setup.py:271",
        [hist],
        {
            "cluster_axis": lit(0),
            "num_links": lit(links),
            "experts_per_chip": lit(4),
            "memory_config": M(DRAM),
            "use_l1_small_for_semaphores": lit(False),
        },
        [],
        conf,
        ccl=ccl(0, None, links, None, ctx.shape[0]),
        notes="internal all-gather over the dispatch (SP) axis",
    )
    wr = retag(w, layout="ROW_MAJOR")
    emit(ctx, "ttnn.to_layout", F + "335", [w, lay("ROW_MAJOR")], {}, [wr], conf)
    emit(ctx, "ttnn.clone", F + "336", [wr], {"memory_config": M(DRAM)}, [wr], conf)
    x3 = retag(xr, shape=[1, S, H])
    emit(ctx, "ttnn.reshape", F + "339", [xr, lit([1, S, H])], {}, [x3], conf)
    w3 = retag(wr, shape=[1, S, K])
    emit(ctx, "ttnn.reshape", F + "340", [wr, lit([1, S, K])], {}, [w3], conf)
    i3 = retag(ir, shape=[1, S, K])
    emit(ctx, "ttnn.reshape", F + "341", [ir, lit([1, S, K])], {}, [i3], conf)
    MAXBUF = 8288  # 4*1024*2 + 32*(4-1)
    MAXE = 4096
    disp = T([1, 1, MAXBUF, H], "BFLOAT16", "ROW_MAJOR", DRAM)
    meta = T([1, 1, MAXBUF, 3], "INT32", "ROW_MAJOR", DRAM)
    emit(
        ctx,
        "ttnn.experimental.deepseek_prefill.dispatch",
        DS + "tt_dispatch.py:281",
        [],
        {
            "input_tensor": x3,
            "indices_tensor": i3,
            "expert_offsets_tensor": expr("global_dispatch_offsets from offset_cumsum"),
            "expert_dispatch_table_tensor": expr("[1,128] int32 RM dispatch table (sharded by dispatch group)"),
            "padding_config": lit(None),
            "scales_tensor": lit(None),
            "fp8_scaled_input": lit(False),
            "dispatch_group_size": lit(4),
            "experts_per_chip": lit(4),
            "num_routed_experts": lit(E),
            "num_experts_per_tok": lit(K),
            "metadata_len": lit(3),
            "max_dispatch_buffer_token_size": lit(MAXBUF),
            "cluster_axis": lit(0),
            "num_links": lit(links),
            "topology": lit("Linear"),
            "fp8_output": lit(False),
            "subdevice_id": lit(None),
            "num_workers_per_sender": lit(1),
        },
        [disp, meta],
        conf,
        ccl=ccl(0, "Linear", links, None, ctx.shape[0]),
    )
    b1 = T([1, MAXBUF, H], "BFLOAT16", "ROW_MAJOR", DRAM)
    emit(ctx, "ttnn.squeeze", F + "358", [disp], {"dim": lit(0)}, [b1], conf)
    b2 = T([MAXBUF, H], "BFLOAT16", "ROW_MAJOR", DRAM)
    emit(ctx, "ttnn.squeeze", F + "360", [b1], {"dim": lit(0)}, [b2], conf)
    bt = retag(b2, layout="TILE")
    emit(ctx, "ttnn.to_layout", F + "361", [b2, lay("TILE")], {"memory_config": M(DRAM)}, [bt], conf)
    bw = retag(bt, dtype="BFLOAT8_B")
    emit(ctx, "ttnn.typecast", F + "364", [bt, dt("BFLOAT8_B")], {}, [bw], conf)
    I = H
    pw = dict(
        w13=T([1, 4, H, 2 * I], "BFLOAT4_B"),
        w13b=T([1, 4, 1, 2 * I]),
        w2=T([1, 4, I, H], "BFLOAT4_B"),
        w2b=T([1, 4, 1, H]),
    )
    for e in range(4):
        emit(
            ctx,
            "ttnn.slice",
            F + "160",
            [pw["w13"], lit([0, e, 0, 0]), lit([1, e + 1, H, 2 * I]), lit([1, 1, 1, 1])],
            {},
            [T([1, 1, H, 2 * I], "BFLOAT4_B")],
            conf,
        )
        emit(
            ctx,
            "ttnn.slice",
            F + "161",
            [pw["w13b"], lit([0, e, 0, 0]), lit([1, e + 1, 1, 2 * I]), lit([1, 1, 1, 1])],
            {},
            [T([1, 1, 1, 2 * I])],
            conf,
        )
        emit(
            ctx,
            "ttnn.slice",
            F + "162",
            [pw["w2"], lit([0, e, 0, 0]), lit([1, e + 1, I, H]), lit([1, 1, 1, 1])],
            {},
            [T([1, 1, I, H], "BFLOAT4_B")],
            conf,
        )
        emit(
            ctx,
            "ttnn.slice",
            F + "163",
            [pw["w2b"], lit([0, e, 0, 0]), lit([1, e + 1, 1, H]), lit([1, 1, 1, 1])],
            {},
            [T([1, 1, 1, H])],
            conf,
        )
        emit(
            ctx,
            "ttnn.experimental.deepseek_prefill.extract",
            F + "374",
            [
                bw,
                expr("expert_region_offsets"),
                expr("total_counts_per_expert"),
                expr("global_expert_idx_table [32? ,4] uint32 RM"),
            ],
            {"local_expert_id": lit(e), "max_dispatched_tokens_per_expert": lit(MAXE)},
            [T([MAXE, H], "BFLOAT8_B")],
            conf,
        )
        emit(
            ctx,
            "ttnn.experimental.deepseek_prefill.insert",
            F + "433",
            [
                bw,
                T([MAXE, H], "BFLOAT8_B"),
                expr("expert_region_offsets"),
                expr("total_counts_per_expert"),
                expr("global_expert_idx_table"),
            ],
            {"local_expert_id": lit(e)},
            [bw],
            conf,
        )
    tok = T([MAXE, H], "BFLOAT8_B")
    emit(
        ctx,
        "ttnn.typecast",
        F + "383",
        [tok, dt("BFLOAT16")],
        {},
        [retag(tok, dtype="BFLOAT16")],
        conf,
        count_hint="x4 local experts",
    )
    t4 = T([1, 1, MAXE, H])
    emit(ctx, "ttnn.reshape", F + "385", [retag(tok, dtype="BFLOAT16"), lit([1, 1, MAXE, H])], {}, [t4], conf)
    o13 = T([1, 1, MAXE, 2 * I])
    emit(
        ctx,
        "ttnn.matmul",
        F + "390",
        [t4, T([1, 1, H, 2 * I], "BFLOAT4_B")],
        {"memory_config": M(DRAM)},
        [o13],
        conf,
        count_hint="x4 local experts",
        notes="program config auto-selected",
    )
    emit(ctx, "ttnn.add", F + "394", [o13, T([1, 1, 1, 2 * I])], {"output_tensor": o13}, [o13], conf)
    g = T([1, 1, MAXE, I])
    emit(ctx, "ttnn.slice", F + "397", [o13, lit([0, 0, 0, 0]), lit([1, 1, MAXE, I]), lit([1, 1, 1, 1])], {}, [g], conf)
    emit(
        ctx,
        "ttnn.slice",
        F + "398",
        [o13, lit([0, 0, 0, I]), lit([1, 1, MAXE, 2 * I]), lit([1, 1, 1, 1])],
        {},
        [g],
        conf,
    )
    SD = P + "experts_throughput/decode.py:"
    emit(ctx, "ttnn.clamp", SD + "77", [g], {"min": lit(None), "max": lit(7.0)}, [g], conf)
    emit(ctx, "ttnn.clamp", SD + "81", [g], {"min": lit(-7.0), "max": lit(7.0)}, [g], conf)
    emit(ctx, "ttnn.mul", SD + "85", [g, lit(1.702)], {}, [g], conf)
    emit(ctx, "ttnn.sigmoid", SD + "88", [g], {}, [g], conf)
    emit(ctx, "ttnn.mul", SD + "92", [g, g], {"memory_config": M(DRAM)}, [g], conf)
    emit(ctx, "ttnn.add", SD + "97", [g, lit(1.0)], {"output_tensor": g}, [g], conf)
    emit(ctx, "ttnn.mul", SD + "100", [g, g], {"memory_config": M(DRAM)}, [g], conf)
    eo = T([1, 1, MAXE, H])
    emit(ctx, "ttnn.matmul", F + "417", [g, T([1, 1, I, H], "BFLOAT4_B")], {"memory_config": M(DRAM)}, [eo], conf)
    emit(ctx, "ttnn.add", F + "420", [eo, T([1, 1, 1, H])], {"output_tensor": eo}, [eo], conf)
    e2 = T([MAXE, H])
    emit(ctx, "ttnn.reshape", F + "424", [eo, lit([MAXE, H])], {}, [e2], conf)
    emit(ctx, "ttnn.typecast", F + "426", [e2, dt("BFLOAT8_B")], {}, [retag(e2, dtype="BFLOAT8_B")], conf)
    emit(ctx, "ttnn.typecast", F + "447", [bw, dt("BFLOAT16")], {}, [bt], conf)
    er = retag(bt, layout="ROW_MAJOR")
    emit(ctx, "ttnn.to_layout", F + "449", [bt, lay("ROW_MAJOR")], {"memory_config": M(DRAM)}, [er], conf)
    er4 = T([1, 1, MAXBUF, H], "BFLOAT16", "ROW_MAJOR", DRAM)
    emit(ctx, "ttnn.reshape", F + "452", [er, lit([1, 1, MAXBUF, H])], {}, [er4], conf)
    combined = T([1, 1, S, K, H], "BFLOAT16", "ROW_MAJOR", DRAM)
    emit(
        ctx,
        "ttnn.experimental.deepseek_prefill.combine",
        DS + "tt_combine.py:144",
        [er4, meta, expr("total_counts_per_expert"), expr("expert_region_offsets")],
        {
            "dispatch_group_size": lit(4),
            "experts_per_chip": lit(4),
            "num_experts_per_tok": lit(K),
            "seq_len_per_chip": lit(S),
            "cluster_axis": lit(0),
            "num_links": lit(links),
            "topology": lit("Linear"),
            "memory_config": M(DRAM),
            "init_zeros": lit(True),
            "use_fp8_combine": lit(False),
        },
        [combined],
        conf,
        ccl=ccl(0, "Linear", links, None, ctx.shape[0]),
        notes="output shape assumed [1,1,S,K,H]",
    )
    wr4 = T([1, 1, S, K], "BFLOAT16", "ROW_MAJOR", DRAM)
    emit(ctx, "ttnn.reshape", F + "462", [wr, lit([1, 1, S, K])], {}, [wr4], conf)
    w5 = T([1, 1, S, K, 1], "BFLOAT16", "ROW_MAJOR", DRAM)
    emit(ctx, "ttnn.unsqueeze", F + "463", [wr4], {"dim": lit(-1)}, [w5], conf)
    summed = T([1, 1, S, H])
    emit(
        ctx,
        "ttnn.experimental.deepseek_prefill.post_combine_reduce",
        F + "470",
        [combined, w5],
        {"output_memory_config": M(DRAM)},
        [summed],
        conf,
    )
    emit(
        ctx,
        "ttnn.all_reduce",
        F + "497",
        [summed],
        {"cluster_axis": lit(1), "num_links": lit(links), "topology": lit("Linear")},
        [summed],
        conf,
        ccl=ccl(1, "Linear", links, None, ctx.shape[1]),
    )


# ================================================================================================ combos
TD = TU + "test_modules.py::test_decoder"
TM = TU + "test_modules.py::test_model"
DEMO = "models/demos/gpt_oss/demo/text_demo.py::test_gpt_oss_demo"

MESH = {
    "WH18": dict(shape=[1, 8], arch="WH", tp=8, ep=1, sp=1, links=1),
    "WH48": dict(shape=[4, 8], arch="WH", tp=8, ep=4, sp=4, links=4),
    "BH14": dict(shape=[1, 4], arch="BH", tp=4, ep=1, sp=1, links=1),
    "BH48": dict(shape=[4, 8], arch="BH", tp=8, ep=4, sp=4, links=2),
    "BH11": dict(shape=[1, 1], arch="BH", tp=1, ep=1, sp=1, links=1),
    "WH11": dict(shape=[1, 1], arch="WH", tp=1, ep=1, sp=1, links=1),
}


def mk(mesh, skus, reached, phase):
    m = MESH[mesh]
    return Ctx(m["shape"], skus, m["arch"], reached, phase, m["tp"], m["ep"], m["sp"], m["links"])


def mid(mesh):
    s = MESH[mesh]["shape"]
    return f"{s[0]}x{s[1]}"


# ---- low-latency decode (one token) ----
for mesh, skus in (("WH18", ["wh_llmbox"]), ("WH48", ["wh_galaxy"]), ("BH48", ["bh_galaxy"])):
    rid = f"[unpaged-layer_0-decode_low_latency-{mid(mesh)}]"
    rid_p = f"[paged-layer_0-decode_low_latency-{mid(mesh)}]"
    # router component
    c = mk(mesh, skus, [TD + rid + " (router)"], "decode")
    router_call(c, T([1, 1, 1, H], "BFLOAT16", "TILE", DRAM), False)
    # experts component
    c = mk(mesh, skus, [TD + rid + " (experts)"], "decode")
    decode_lt(c, T([1, 1, 1, H], "BFLOAT16", "TILE", DRAM), T([1, E], "BFLOAT16", "TILE", DRAM))
    # mlp component
    c = mk(mesh, skus, [TD + rid + " (mlp)"], "decode")
    _, rw = router_call(c, T([1, 1, 1, H], "BFLOAT8_B", "TILE", DRAM), False)
    decode_lt(c, T([1, 1, 1, H], "BFLOAT8_B", "TILE", DRAM), rw)
    # decoder layer MLP
    reached = [TD + rid + " (decoder)", TD + rid_p + " (decoder)"]
    c = mk(mesh, skus, reached, "decode")
    x = T([1, 1, 1, H], "BFLOAT8_B", "TILE", L1)
    _, rw = router_call(c, x, False, conf="inferred")
    decode_lt(c, x, rw, conf="inferred")

# demo prefill_128 decode (batch 1) on all three e2e skus
for mesh, skus in (("WH48", ["wh_galaxy_perf"]), ("BH48", ["bh_galaxy"]), ("BH14", ["bh_quietbox_2"])):
    c = mk(mesh, skus, [DEMO + f"[{mid(mesh)}-prefill_128]"], "decode")
    x = T([1, 1, 1, H], "BFLOAT8_B", "TILE", L1)
    _, rw = router_call(c, x, False, conf="inferred")
    decode_lt(c, x, rw, conf="inferred")

# ---- low-throughput prefill ----
pref = [
    ("WH18", ["wh_llmbox"], [128, 1024, 4096], True),
    ("WH48", ["wh_galaxy"], [128, 1024, 4096], True),
    ("BH14", ["bh_quietbox_2"], [128, 1024, 4096], True),
]
for mesh, skus, seqs, _ in pref:
    for S in seqs:
        rid = f"[unpaged-layer_0-prefill_{S}-{mid(mesh)}]"
        rid_p = f"[paged-layer_0-prefill_{S}-{mid(mesh)}]"
        rmem = L1 if S <= 128 else DRAM
        c = mk(mesh, skus, [TD + rid + " (experts)"], "prefill")
        prefill_lt(c, T([1, 1, S, H], "BFLOAT16", "TILE", DRAM), T([S, E], "BFLOAT16", "TILE", DRAM))
        c = mk(mesh, skus, [TD + rid + " (mlp)"], "prefill")
        _, rw = router_call(c, T([1, 1, S, H], "BFLOAT8_B", "TILE", DRAM), False)
        prefill_lt(c, T([1, 1, S, H], "BFLOAT8_B", "TILE", DRAM), rw)
        c = mk(mesh, skus, [TD + rid + " (decoder)", TD + rid_p + " (decoder)"], "prefill")
        x = T([1, 1, S, H], "BFLOAT16", "TILE", DRAM)
        _, rw = router_call(c, x, False, conf="inferred")
        prefill_lt(c, x, rw, conf="inferred")

# test_model prefill_b1_s128 + demo prefill_128 prefill
model_pref = [
    ("WH18", ["wh_llmbox"], [TM + "[1_layer-prefill_b1_s128-1x8]"]),
    ("WH48", ["wh_galaxy"], [TM + "[1_layer-prefill_b1_s128-4x8]"]),
    ("WH48", ["wh_galaxy_perf"], [DEMO + "[4x8-prefill_128]"]),
    ("BH11", ["bh_quietbox_2"], [TM + "[1_layer-prefill_b1_s128-1x1]"]),
    ("BH48", ["bh_galaxy"], [TM + "[1_layer-prefill_b1_s128-4x8]", DEMO + "[4x8-prefill_128]"]),
    ("BH14", ["bh_quietbox_2"], [DEMO + "[1x4-prefill_128]"]),
]
for mesh, skus, reached in model_pref:
    c = mk(mesh, skus, reached, "prefill")
    x = T([1, 1, 128, H], "BFLOAT16", "TILE", DRAM)
    _, rw = router_call(c, x, False, conf="inferred")
    prefill_lt(c, x, rw, conf="inferred")

# ---- throughput decode (WH 4x8, 32 tokens / device) ----
rid = "[unpaged-layer_0-decode_high_throughput-4x8]"
rid_p = "[paged-layer_0-decode_high_throughput-4x8]"
c = mk("WH48", ["wh_galaxy"], [TD + rid + " (router)"], "decode")
router_call(c, T([1, 1, 32, H], "BFLOAT16", "TILE", DRAM), True)
c = mk("WH48", ["wh_galaxy"], [TD + rid + " (fused_experts)"], "decode")
fused_decode_forward(
    c,
    T([32, 1, 1, H], "BFLOAT16", "ROW_MAJOR", DRAM),
    T([32, 1, 1, K], "UINT16", "ROW_MAJOR", DRAM),
    T([32, 1, 1, K], "BFLOAT16", "ROW_MAJOR", DRAM),
)
c = mk("WH48", ["wh_galaxy"], [TD + rid + " (experts)"], "decode")
fused_decode_forward(
    c,
    T([1, 1, 32, H], "BFLOAT16", "TILE", DRAM),
    T([32, K], "UINT16", "TILE", DRAM),
    T([32, K], "BFLOAT16", "TILE", DRAM),
)
c = mk("WH48", ["wh_galaxy"], [TD + rid + " (mlp)"], "decode")
x = T([32, 1, 1, H], "BFLOAT8_B", "TILE", DRAM)
i, w = router_call(c, x, True)
fused_decode_forward(c, x, i, w)
c = mk(
    "WH48",
    ["wh_galaxy", "wh_galaxy_perf"],
    [TD + rid + " (decoder)", TD + rid_p + " (decoder)", TM + "[1_layer-decode_b128_s1-4x8]", DEMO + "[4x8-batch128]"],
    "decode",
)
x = T([1, 1, 32, H], "BFLOAT8_B", "TILE", L1)
i, w = router_call(c, x, True, conf="inferred")
fused_decode_forward(c, x, i, w, conf="inferred")

# ---- throughput prefill (demo batch128, WH 4x8: row-sharded batched prefill, 8 users x 128 tokens per row) ----
c = mk("WH48", ["wh_galaxy_perf"], [DEMO + "[4x8-batch128]"], "prefill")
x = T([1, 1, 1024, H], "BFLOAT16", "TILE", DRAM)
i, w = router_call(c, x, True, conf="inferred")
deepseek_prefill(c, x, i, w)

# ---- test_topk_router_fused (WH 1x1) ----
c = mk(
    "WH11", ["wh_llmbox", "wh_galaxy"], [TU + "test_topk_router_fused.py::test_topk_router_fused_decode[1x1]"], "decode"
)
i, w = router_call(c, T([1, 1, 32, H], "BFLOAT16", "TILE", DRAM), True)
for t in (i, w):
    emit(
        c,
        "ttnn.reshape",
        TU + "test_topk_router_fused.py:43",
        [t, lit([32, 1, 1, K])],
        {},
        [retag(t, shape=[32, 1, 1, K])],
    )

# ---- test_batched_prefill (BH 1x4 only) ----
TB = TU + "test_batched_prefill.py::"
BP = P + "batched_prefill.py:"
for B, S, scatter in ((32, 128, False), (32, 256, False), (4, 1024, True)):
    c = mk("BH14", ["bh_quietbox_2"], [TB + f"test_per_user_reduce_matches_batch1[1x4-{B}-{S}-{scatter}]"], "prefill")
    x = T([1, 1, B * S, H], "BFLOAT8_B")
    xb = T([B, 1, S, H], "BFLOAT8_B")
    emit(c, "ttnn.reshape", BP + "53", [x, lit([B, 1, S, H])], {}, [xb])
    direct = S == 128
    rsb = T([B, 1, S // 4, H], "BFLOAT8_B")
    if direct:
        emit(
            c,
            "ttnn.experimental.reduce_scatter_minimal_direct",
            BP + "142",
            [xb, lit(2)],
            {"cluster_axis": lit(1), "num_links": lit(2), "memory_config": M(DRAM)},
            [rsb],
            ccl=ccl(1, None, 2, 2, 4),
        )
    else:
        emit(
            c,
            "ttnn.reduce_scatter",
            BP + "93",
            [xb, lit(2)],
            {
                "cluster_axis": lit(1),
                "num_links": lit(2),
                "topology": lit("Ring"),
                "chunks_per_sync": lit(128),
                "memory_config": M(DRAM),
            },
            [rsb],
            ccl=ccl(1, "Ring", 2, 2, 4),
        )
    if scatter:
        emit(
            c, "ttnn.reshape", BP + "58", [rsb, lit([1, 1, B * S // 4, H])], {}, [T([1, 1, B * S // 4, H], "BFLOAT8_B")]
        )
        xu = T([1, 1, S, H], "BFLOAT8_B")
        emit(
            c,
            "ttnn.reduce_scatter",
            TU + "test_batched_prefill.py:85",
            [xu, lit(2)],
            {"cluster_axis": lit(1), "num_links": lit(1), "topology": lit("Ring")},
            [T([1, 1, S // 4, H], "BFLOAT8_B")],
            ccl=ccl(1, "Ring", 1, 2, 4),
            notes="batch-1 reference per user (3 users, same shape)",
        )
    else:
        emit(
            c,
            "ttnn.all_gather",
            BP + "153",
            [rsb, lit(2)],
            {"cluster_axis": lit(1), "memory_config": M(DRAM)},
            [xb],
            ccl=ccl(1, None, None, 2, 4),
        )
        emit(c, "ttnn.reshape", BP + "58", [xb, lit([1, 1, B * S, H])], {}, [x])
        xu = T([1, 1, S, H], "BFLOAT8_B")
        emit(
            c,
            "ttnn.all_reduce",
            TU + "test_batched_prefill.py:91",
            [xu],
            {"num_links": lit(1), "topology": lit("Ring"), "cluster_axis": lit(1)},
            [xu],
            ccl=ccl(1, "Ring", 1, None, 4),
            notes="batch-1 reference per user (3 users, same shape)",
        )


def batched_router_linear(c, x4, per_core_M):
    W, Bb = router_weights(32)
    kc = cfg(
        "WormholeComputeKernelConfig",
        {"math_fidelity": "HiFi2", "math_approx_mode": False, "fp32_dest_acc_en": False, "packer_l1_acc": True},
    )
    pc = cfg(
        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
        {
            "compute_with_storage_grid_size": [11, 10],
            "in0_block_w": 90,
            "out_subblock_h": max(h for h in (1, 2, 4) if per_core_M % h == 0),
            "out_subblock_w": 1,
            "per_core_M": per_core_M,
            "per_core_N": 1,
            "fuse_batch": True,
            "fused_activation": None,
            "mcast_in0": False,
        },
    )
    out = retag(x4, shape=x4["shape"][:-1] + [32])
    emit(
        c,
        "ttnn.linear",
        P + "topk.py:252",
        [x4, W],
        {"bias": Bb, "program_config": pc, "memory_config": M(DRAM), "compute_kernel_config": kc},
        [out],
        "inferred",
        notes="BH compute grid assumed 11x10 (per_core_M=ceil(M_tiles/110))",
    )
    return out


for S in (128, 256):
    c = mk("BH14", ["bh_quietbox_2"], [TB + f"test_batched_router_matches_batch1[1x4-{S}]"], "prefill")
    B = 32
    xt = T([1, 1, B * S, H], "BFLOAT8_B")
    if S == 128:
        x4 = T([B, 1, S, H], "BFLOAT8_B")
        emit(c, "ttnn.reshape", P + "topk.py:273", [xt, lit([B, 1, S, H])], {}, [x4])
        lg = batched_router_linear(c, x4, 2)
        lg2 = T([B * S, 32], "BFLOAT8_B")
        emit(c, "ttnn.reshape", P + "topk.py:274", [lg, lit([B * S, 32])], {}, [lg2])
        topk_router(c, lg2, True, 32)
        # batch-1 per user: second branch (BH, 32 < 128 <= 128, 32 experts)
        xu = T([1, 1, S, H], "BFLOAT8_B")
        emit(c, "ttnn.reshape", P + "topk.py:291", [xu, lit([1, 1, S, H])], {}, [xu])
        lg = batched_router_linear(c, xu, 1)
        lg2 = T([S, 32], "BFLOAT8_B")
        emit(c, "ttnn.reshape", P + "topk.py:292", [lg, lit([S, 32])], {}, [lg2])
        topk_router(c, lg2, True, 32)
    else:
        for xin in (xt, T([1, 1, S, H], "BFLOAT8_B")):
            router_call(c, xin, True, e=32)

# test_last_token_rows
for spar in (False, True):
    c = mk("BH14", ["bh_quietbox_2"], [TB + f"test_last_token_rows[1x4-{spar}]"], "prefill")
    B, S = 32, 1024
    hk = cfg(
        "WormholeComputeKernelConfig",
        {"math_fidelity": "HiFi4", "math_approx_mode": False, "fp32_dest_acc_en": True, "packer_l1_acc": False},
    )
    if not spar:
        ht = T([1, 1, B * S, H], "BFLOAT8_B")
        emit(
            c,
            "ttnn.matmul",
            BP + "245",
            [T([1, 1, 32, B * S]), ht],
            {"dtype": dt("BFLOAT8_B"), "memory_config": M(DRAM), "compute_kernel_config": hk},
            [T([1, 1, 32, H], "BFLOAT8_B")],
        )
    else:
        ht = T([1, 1, B * S, H], "BFLOAT8_B")
        hv = T([B, 1, S, H], "BFLOAT8_B")
        emit(c, "ttnn.reshape", BP + "53", [ht, lit([B, 1, S, H])], {}, [hv])
        hp = T([B, 1, S // 4, H], "BFLOAT8_B")
        emit(
            c,
            "ttnn.mesh_partition",
            BP + "192",
            [hv, lit(2)],
            {"cluster_axis": lit(1)},
            [hp],
            ccl=ccl(1, None, None, 2, 4),
        )
        hf = T([1, 1, B * S // 4, H], "BFLOAT8_B")
        emit(c, "ttnn.reshape", BP + "58", [hp, lit([1, 1, B * S // 4, H])], {}, [hf])
        pk = T([1, 1, 32, H], "BFLOAT8_B")
        emit(
            c,
            "ttnn.matmul",
            BP + "245",
            [T([1, 1, 32, B * S // 4]), hf],
            {"dtype": dt("BFLOAT8_B"), "memory_config": M(DRAM), "compute_kernel_config": hk},
            [pk],
        )
        emit(
            c,
            "ttnn.all_reduce",
            BP + "259",
            [pk],
            {"topology": lit("Ring"), "cluster_axis": lit(1), "memory_config": M(DRAM)},
            [pk],
            ccl=ccl(1, "Ring", None, None, 4),
        )

# ================================================================================================ dedupe
merged = {}
order = []
rank = {"resolved": 0, "inferred": 1, "unresolved": 2}
for r in records:
    key = json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"]["shape"]], sort_keys=True)
    if key not in merged:
        merged[key] = r
        r["_src"] = [r["source"]]
        r["_phase"] = [r["phase"]]
        order.append(key)
        continue
    m = merged[key]
    for s in r["source"].split("; "):
        if s not in m["_src"]:
            m["_src"].append(s)
    for x in r["reached_from"]:
        if x not in m["reached_from"]:
            m["reached_from"].append(x)
    for s in r["mesh"]["skus"]:
        if s not in m["mesh"]["skus"]:
            m["mesh"]["skus"].append(s)
    if r["phase"] not in m["_phase"]:
        m["_phase"].append(r["phase"])
    if rank[r["confidence"]] < rank[m["confidence"]]:
        m["confidence"] = r["confidence"]
    if r["notes"] and r["notes"] not in m["notes"]:
        m["notes"] = (m["notes"] + " | " + r["notes"]).strip(" |")
out = []
for k in order:
    r = merged[k]
    srcs = []
    for s in r.pop("_src"):
        for p in s.split("; "):
            if p not in srcs:
                srcs.append(p)
    r["source"] = "; ".join(srcs)
    r["phase"] = "/".join(r.pop("_phase"))
    out.append(r)

skipped = [
    {
        "op": "ttnn.generic_op",
        "source": P + "topk.py:344",
        "reason": "TopKRouter._dense_route (dense batched decode) only for 32-expert models; not reached by 120b",
    },
    {
        "op": "(all ops)",
        "source": TU + "test_routed_prefill_experts.py",
        "reason": "every test calls _routed_setup which skips: num_local_experts=128 != ROUTED_PREFILL_NUM_EXPERTS=32 (gpt-oss-20b only)",
    },
    {
        "op": "(all ops)",
        "source": TU + "test_prefill_sequence_parallel.py:79",
        "reason": "skips for 120b (routed prefill built for 32 experts)",
    },
    {
        "op": "(all ops)",
        "source": TU + "test_batched_prefill.py:200-340",
        "reason": "model-level batched tests need a real checkpoint (HF_MODEL is a config dir in CI) and 32 experts -> skip",
    },
]
notes = (
    "Fork B (MoE MLP) static extraction for gpt-oss-120b. Key branch decisions: 128 experts => fused_decode, dense_moe_decode "
    "and routed prefill (all require num_local_experts==32) are never taken; the GPTQ padded-routed prefill is off. "
    "Low-throughput Experts (sparse_matmul) on every mesh except WH 4x8 with 32 users/row (decode_high_throughput, test_model "
    "decode_b128, demo batch128), which uses ThroughputExperts: WH fused TopK op (topk_router_gpt) + fused_decode_forward "
    "(all_to_all_dispatch_metadata -> moe_gpt -> selective_reduce_combine) for decode and DeepSeek prefill (dispatch/extract/"
    "matmul/insert/combine/post_combine_reduce) for the demo batch128 prefill (assumed upr=8 users x 128 tokens = 1024 rows/device, "
    "== seq_len_per_chip so no padding/chunking). BH never uses throughput experts. Mesh config from TestFactory: decode tp=cols, "
    "ep=rows; prefill tp=cols, sp=rows, ep=1; CCL topology Ring, num_links 1 (single-row), 4 (WH 4x8), 2 (BH 4x8). "
    "MLP input dtype/mem inside decoder layer: decode bf8 L1 (in-place residual add onto bf8 L1 attention output); prefill bf16 DRAM "
    "(post-attention add with dtype=bf16); these come from fork A/C code and are marked inferred. Expert weights per device: gate/up "
    "[1,128,2880,2880/tp] bf4, down [1,128,2880/tp,2880] bf4 (TP over columns, replicated over rows). sparse_matmul program configs "
    "computed from GPTOSSProgramConfig._build_matmul_config incl. in0_block_w snapping (tp4 down Kt=23 -> 23; tp1 down -> 10). "
    "Output shapes of sparse_matmul follow the op doc table. View-like ops (reshape/unsqueeze_to_4D/transpose/permute on tile tensors) "
    "are recorded as called. Not covered: weight-loading as_tensor/from_torch, semaphore args (omitted). Galaxy dispatch-metadata "
    "shard core assumed (6,9); moe_gpt packed weight shapes inferred; deepseek routing/dispatch intermediate tensors given as expr."
)
json.dump({"cluster": "gpt_oss", "records": out, "skipped": skipped, "notes": notes}, open(OUT, "w"), indent=1)
print(len(records), len(out), sorted({r["op"] for r in out}))
