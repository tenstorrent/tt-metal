# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json

OUT = "/tmp/claude-1211405880/s/892938608155/scratchpad/demo_moe.json"
P = "models/demos/deepseek_v3/"
MESH = {"shape": [4, 8], "skus": ["wh_galaxy_perf"]}
MODEL = ["deepseek-v3-tg"]
T_STRESS = "models/demos/deepseek_v3/demo/test_demo.py::test_demo[tg_stress]"
T_UPR8 = "models/demos/deepseek_v3/demo/test_demo.py::test_demo[tg_upr8]"
H = 7168
HTP = 896
S = 8  # prefill per-device seq (global padded 32 / 4 rows) -- unresolved

records = []


def mem(layout="INTERLEAVED", buffer="DRAM", grid=None, shape=None, orient="ROW_MAJOR"):
    return {
        "layout": layout,
        "buffer": buffer,
        "shard": None if grid is None else {"grid": grid, "shape": shape, "orientation": orient},
    }


DRAM = mem()
L1 = mem(buffer="L1")
L1WS = mem("WIDTH_SHARDED", "L1")  # ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG (no shard spec)
WS56 = mem("WIDTH_SHARDED", "L1", [[0, 0, 6, 7]], [32, 128])
WS28 = mem("WIDTH_SHARDED", "L1", [[0, 0, 6, 3]], [32, 32])
NORM_WS = mem("WIDTH_SHARDED", "L1", [[0, 0, 3, 6]], [32, 32])
HS70 = mem("HEIGHT_SHARDED", "L1", [[0, 0, 6, 9]], [32, 32])
HS32 = mem("HEIGHT_SHARDED", "L1", [[0, 0, 6, 3], [0, 4, 3, 4]], [32, 32])
HS8 = mem("HEIGHT_SHARDED", "L1", [[0, 0, 6, 0], [0, 1, 0, 1]], [32, 32])


def hs(n):
    return {32: HS32, 8: HS8}[n]


def dram_ws(k, n_shard):
    return mem("WIDTH_SHARDED", "DRAM", [[0, 0, 11, 0]], [k, n_shard])


def t(shape, dtype="BFLOAT16", layout="TILE", m=DRAM):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": m}


def M(m):
    d = dict(m)
    d["k"] = "mem"
    return d


def lit(v):
    return {"k": "lit", "v": v}


def dt(v):
    return {"k": "dtype", "v": v}


def lay(v):
    return {"k": "layout", "v": v}


def cfg(kind, **f):
    return {"k": "cfg", "kind": kind, "fields": f}


def sl(*v):
    return {"k": "slices", "v": [list(x) for x in v]}


HIFI2 = cfg(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi2",
    math_approx_mode=True,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
LOFI = cfg(
    "WormholeComputeKernelConfig",
    math_fidelity="LoFi",
    math_approx_mode=False,
    fp32_dest_acc_en=False,
    packer_l1_acc=True,
)


def dram_pc(in0_block_w, per_core_N):
    return cfg(
        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
        in0_block_w=in0_block_w,
        per_core_M=1,
        per_core_N=per_core_N,
        fused_activation=None,
    )


def mc_pc(in0_block_w, sub_w, per_core_N, per_core_M=1):
    return cfg(
        "MatmulMultiCoreReuseMultiCastProgramConfig",
        compute_with_storage_grid_size=[7, 10],
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=sub_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


def ccl(axis, dim, ring, topo="Linear", links=4):
    return {"cluster_axis": axis, "topology": topo, "num_links": links, "dim": dim, "ring_size": ring}


AG_SEM = lit("GlobalSemaphore x2 (ag ping-pong)")
RS_SEM = lit("GlobalSemaphore x3 (rs ping-pong)")
BAR = lit("GlobalSemaphore (barrier)")


def rec(
    op,
    source,
    phase,
    args,
    kwargs=None,
    outs=None,
    reached=None,
    conf="resolved",
    notes="",
    count="",
    md=False,
    ccl_blk=None,
):
    r = {
        "op": op,
        "source": source,
        "reached_from": reached,
        "models": MODEL,
        "phase": phase,
        "mesh": MESH,
        "multi_device": md,
    }
    if md:
        r["ccl"] = ccl_blk
    r.update(
        {
            "args": args,
            "kwargs": kwargs or {},
            "outs": outs or [],
            "count_hint": count,
            "confidence": conf,
            "notes": notes,
        }
    )
    records.append(r)


def ag(src, phase, x, out_mem, reached, conf, notes, count):
    out = dict(x)
    out["shape"] = x["shape"][:-1] + [x["shape"][-1] * 8]
    out["mem"] = out_mem
    rec(
        "ttnn.experimental.all_gather_async",
        src,
        phase,
        [x],
        {
            "dim": lit(-1),
            "cluster_axis": lit(1),
            "mesh_device": lit("MeshDevice[4, 8]"),
            "topology": lit("Linear"),
            "multi_device_global_semaphore": AG_SEM,
            "num_links": lit(4),
            "memory_config": M(out_mem),
            "barrier_semaphore": BAR,
        },
        [out],
        reached,
        conf,
        notes,
        count,
        md=True,
        ccl_blk=ccl(1, 3, 8),
    )


def rs(src, phase, x, out_mem, reached, conf, notes, count):
    out = dict(x)
    out["shape"] = x["shape"][:-1] + [x["shape"][-1] // 8]
    out["mem"] = out_mem
    rec(
        "ttnn.experimental.reduce_scatter_minimal_async",
        src,
        phase,
        [x],
        {
            "dim": lit(3),
            "multi_device_global_semaphore": RS_SEM,
            "num_links": lit(4),
            "memory_config": M(out_mem),
            "topology": lit("Linear"),
            "cluster_axis": lit(1),
            "barrier_semaphore": BAR,
        },
        [out],
        reached,
        conf,
        notes,
        count,
        md=True,
        ccl_blk=ccl(1, 3, 8),
    )


def lin(src, phase, x, w, out_shape, out_mem, ckc, reached, conf, notes, count, pc=None, transpose_b=False):
    kw = {}
    if transpose_b:
        kw["transpose_b"] = lit(True)
    kw["memory_config"] = M(out_mem)
    kw["compute_kernel_config"] = ckc
    if pc is not None:
        kw["program_config"] = pc
    rec("ttnn.linear", src, phase, [x, w], kw, [t(out_shape, m=out_mem)], reached, conf, notes, count)


def mul_silu(src, phase, a, b, out_mem, reached, conf, notes, count):
    rec(
        "ttnn.multiply",
        src,
        phase,
        [a, b],
        {"memory_config": M(out_mem), "input_tensor_a_activations": {"k": "acts", "v": ["silu"]}},
        [t(a["shape"], m=out_mem)],
        reached,
        conf,
        notes,
        count,
    )


# ---------------------------------------------------------------------------------------------
# Weights (per device)
W_DENSE_13 = t([H, 2304], "BFLOAT8_B", m=dram_ws(H, 192))
W_DENSE_2 = t([2304, H], "BFLOAT8_B", m=dram_ws(2304, 608))
W_SE_13 = t([H, 256], "BFLOAT8_B", m=dram_ws(H, 32))
W_SE_2 = t([256, H], "BFLOAT8_B", m=dram_ws(256, 608))
W_GATE = t([1, 1, 256, H], "BFLOAT16", m=DRAM)
W_EXP_13 = t([1, 8, 2048, H], "BFLOAT4_B", m=DRAM)
W_EXP_2 = t([1, 8, H, 2048], "BFLOAT8_B", m=DRAM)
EXPERT_MAP = t([1, 1, 256, 32], "UINT16", "ROW_MAJOR", DRAM)
BIAS = t([70, 32, 32], "BFLOAT16", "TILE", HS70)

DENSE_CNT = "per dense layer x 3 layers (0-2)"
MOE_CNT = "per MoE layer x 2 layers (3-4)"
DEC_STEP = " x decode steps (128 new tokens x 2 repeat_batches + warmup)"
PRE_STEP = " x prefill users (56 tg_stress / 32 tg_upr8, x2 repeat_batches + warmup)"

# ---------------------------------------------------------------------------------------------
# DENSE MLP (NonExpert = MLPDequant = MLP), decode
for B, reached in ((32, [T_STRESS]), (8, [T_UPR8])):
    ph = "decode"
    cnt = DENSE_CNT + DEC_STEP
    nb = f"decode tokens per device = max_users_per_row = {B} (embedding reduce_scatter over 4 rows)"
    x_in = t([1, 1, B, HTP], m=WS56)
    ag(
        P + "tt/mlp/mlp.py:442",
        ph,
        x_in,
        WS56,
        reached,
        "inferred",
        nb
        + "; input mem = decoder glue mlp_reshard -> MLP input_memory_config (7168-wide config: WIDTH_SHARDED [32,128] on 56 cores of 7x10) applied to 896-wide TP shard (only 7 shards populated); all_gather output uses same input_memory_config",
        cnt,
    )
    xg = t([1, 1, B, H], m=WS56)
    for wsrc, w in (("tt/mlp/mlp.py:460", W_DENSE_13), ("tt/mlp/mlp.py:461", W_DENSE_13)):
        lin(
            P + wsrc,
            ph,
            xg,
            w,
            [1, 1, B, 2304],
            L1WS,
            HIFI2,
            reached,
            "resolved",
            nb
            + "; w1/w3 bfp8 DRAM WIDTH_SHARDED over 12 DRAM banks; DRAM-sharded PC: k=224 tiles/56 input shards, n=72 tiles/36 inner shards -> per_core_N 2, in0_block_w 16 (dram_decode_in0_block_w); TT_DRAM_SHARDED_MULTICORE unset so no num_workers_per_dram_bank",
            cnt,
            pc=dram_pc(16, 2),
        )
    a = t([1, 1, B, 2304], m=L1WS)
    mul_silu(P + "tt/mlp/mlp.py:475", ph, a, a, L1WS, reached, "resolved", nb + "; silu(w1)*w3", cnt)
    lin(
        P + "tt/mlp/mlp.py:489",
        ph,
        a,
        W_DENSE_2,
        [1, 1, B, H],
        L1WS,
        HIFI2,
        reached,
        "resolved",
        nb + "; w2: k=72 tiles/36 shards, n=224 tiles/28 output shards -> per_core_N 8, in0_block_w 8",
        cnt,
        pc=dram_pc(8, 8),
    )
    rs(
        P + "tt/mlp/mlp.py:496",
        ph,
        t([1, 1, B, H], m=L1WS),
        WS28,
        reached,
        "resolved",
        nb + "; output_memory_config WIDTH_SHARDED [32,32] on 28 cores (896/28)",
        cnt,
    )

# DENSE MLP prefill
PRE_REACHED = [T_STRESS, T_UPR8]
pn = (
    f"prefill per-device seq = {S} (UNRESOLVED: prompt tokens padded to TILE=32 by align_prefill_padded_seq_len on TG, "
    "then Embedding2D reduce_scatter(dim2, axis0) splits seq over 4 rows; test_prompts.json prompts <=66 chars so chat-templated prompt assumed <=32 tokens)"
)
ph = "prefill"
cnt = DENSE_CNT + PRE_STEP
ag(P + "tt/mlp/mlp.py:442", ph, t([1, 1, S, HTP]), DRAM, PRE_REACHED, "inferred", pn, cnt)
xg = t([1, 1, S, H])
for wsrc in ("tt/mlp/mlp.py:457", "tt/mlp/mlp.py:458"):
    lin(
        P + wsrc,
        ph,
        xg,
        W_DENSE_13,
        [1, 1, S, 2304],
        DRAM,
        HIFI2,
        PRE_REACHED,
        "inferred",
        pn
        + "; _get_prefill_pc(seq_len<=1024 no chunking): per_core_M=ceil(S/320)=1, K=224 tiles -> in0_block_w 8, per_core_N=ceil(2304/224)=11, subblock_w 1; grid 7x10 assumed (WH galaxy, dispatch on COL)",
        cnt,
        pc=mc_pc(8, 1, 11),
    )
a = t([1, 1, S, 2304])
mul_silu(P + "tt/mlp/mlp.py:475", ph, a, a, DRAM, PRE_REACHED, "inferred", pn, cnt)
lin(
    P + "tt/mlp/mlp.py:487",
    ph,
    a,
    W_DENSE_2,
    [1, 1, S, H],
    DRAM,
    HIFI2,
    PRE_REACHED,
    "inferred",
    pn
    + "; w2 PC: K=72 tiles, per_core_N=32, subblock_w 4; in0_block_w=find_largest_divisor(72, min(8, L1-bound)) = 8 assuming ~1.3MB unreserved L1 (would be 6 if L1 budget <~1.1MB)",
    cnt,
    pc=mc_pc(8, 4, 32),
)
rs(P + "tt/mlp/mlp.py:496", ph, t([1, 1, S, H]), DRAM, PRE_REACHED, "inferred", pn, cnt)

# ---------------------------------------------------------------------------------------------
# MoE decoder block glue + SharedExpert + MoE + gate + experts
MOE_SRC = P + "tt/decoder_block/moe_decoder_block_2d.py:"


def moe_block(mode, B, reached):
    dec = mode == "decode"
    ph = mode
    cnt = MOE_CNT + (DEC_STEP if dec else PRE_STEP)
    conf = "inferred" if dec else "unresolved"
    nb = f"decode tokens per device = {B}" if dec else pn
    MEMX = L1 if dec else DRAM  # MoE intermediate memory (L1_MEMORY_CONFIG decode / DRAM prefill)
    # all_gather revert_tp
    x_in = t([1, 1, B, HTP], m=(WS56 if dec else DRAM))
    ag(
        MOE_SRC + ("209" if dec else "150"),
        ph,
        x_in,
        MEMX,
        reached,
        conf,
        nb
        + "; MoE cfg revert_tp all_gather (decoder-block glue). Decode input mem = mlp_reshard -> SharedExpert input_memory_config (WIDTH_SHARDED [32,128] 56 cores) applied to 896-wide shard",
        cnt,
    )
    xg = t([1, 1, B, H], m=MEMX)

    # ---------------- Shared expert
    if dec:
        rec(
            "ttnn.to_memory_config",
            P + "tt/mlp/shared_expert.py:62",
            ph,
            [xg, M(WS56)],
            {},
            [t([1, 1, B, H], m=WS56)],
            reached,
            conf,
            nb + "; all_gather out is L1 interleaved != SharedExpert input_memory_config",
            cnt,
        )
        xs = t([1, 1, B, H], m=WS56)
        for wsrc in ("tt/mlp/mlp.py:460", "tt/mlp/mlp.py:461"):
            lin(
                P + wsrc,
                ph,
                xs,
                W_SE_13,
                [1, 1, B, 256],
                L1WS,
                HIFI2,
                reached,
                conf,
                nb
                + "; shared expert (moe_intermediate 2048/8=256 per device) w1/w3 bfp8 DRAM-sharded: k=224/56, n=8 tiles/8 inner shards -> per_core_N 1, in0_block_w 16",
                cnt,
                pc=dram_pc(16, 1),
            )
        a = t([1, 1, B, 256], m=L1WS)
        mul_silu(P + "tt/mlp/mlp.py:475", ph, a, a, L1WS, reached, conf, nb + "; shared expert", cnt)
        lin(
            P + "tt/mlp/mlp.py:489",
            ph,
            a,
            W_SE_2,
            [1, 1, B, H],
            L1WS,
            HIFI2,
            reached,
            conf,
            nb + "; shared expert w2: k=8 tiles/8 shards, n=224/28 -> per_core_N 8, in0_block_w 8",
            cnt,
            pc=dram_pc(8, 8),
        )
        se_out = t([1, 1, B, H], m=L1WS)
    else:
        for wsrc in ("tt/mlp/mlp.py:457", "tt/mlp/mlp.py:458"):
            lin(
                P + wsrc,
                ph,
                xg,
                W_SE_13,
                [1, 1, B, 256],
                DRAM,
                HIFI2,
                reached,
                conf,
                nb + "; shared expert prefill PC: K=224 -> in0_block_w 8, per_core_N=ceil(256/224)=2, subblock_w 2",
                cnt,
                pc=mc_pc(8, 2, 2),
            )
        a = t([1, 1, B, 256])
        mul_silu(P + "tt/mlp/mlp.py:475", ph, a, a, DRAM, reached, conf, nb + "; shared expert", cnt)
        lin(
            P + "tt/mlp/mlp.py:487",
            ph,
            a,
            W_SE_2,
            [1, 1, B, H],
            DRAM,
            HIFI2,
            reached,
            conf,
            nb + "; shared expert w2 PC: K=8 tiles -> in0_block_w 8, per_core_N 32, subblock_w 4",
            cnt,
            pc=mc_pc(8, 4, 32),
        )
        se_out = t([1, 1, B, H])

    # ---------------- MoE gate (tt/moe_gate.py)
    G = P + "tt/moe_gate.py:"
    gn = nb + "; MoEGate"
    if dec:
        gpc = cfg(
            "MatmulMultiCoreReuseMultiCastProgramConfig",
            compute_with_storage_grid_size=[7, 10],
            in0_block_w=32,
            out_subblock_h=1,
            out_subblock_w=2,
            out_block_h=1,
            out_block_w=2,
            per_core_M=1,
            per_core_N=2,
            transpose_mcast=False,
            fused_activation=None,
        )
        lin(
            G + "302",
            ph,
            xg,
            W_GATE,
            [1, 1, B, 256],
            L1,
            HIFI2,
            reached,
            conf,
            gn + " gate_proj bf16 weight replicated",
            cnt,
            pc=gpc,
            transpose_b=True,
        )
    else:
        lin(
            G + "302",
            ph,
            xg,
            W_GATE,
            [1, 1, B, 256],
            DRAM,
            HIFI2,
            reached,
            conf,
            gn + " gate_proj; no program_config (auto)",
            cnt,
            transpose_b=True,
        )
    logits = t([1, 1, B, 256], m=MEMX)
    IO = hs(B)
    gnote = (
        gn
        + f"; num_iters=1 (B<=70 cores), batch_size_per_iter={B}, io mem HEIGHT_SHARDED [32,32] on num_cores_to_corerangeset({B}, 7x10)"
    )
    rec(
        "ttnn.slice",
        G + "343",
        ph,
        [BIAS],
        {"slice_start": lit([0, 0, 0]), "slice_end": lit([B, 16, 16]), "memory_config": M(IO)},
        [t([B, 16, 16], m=IO)],
        reached,
        conf,
        gnote + "; e_score_correction_bias [70 cores,16->32 pad,..] replicated",
        cnt,
    )
    if dec:
        rec(
            "ttnn.slice",
            G + "360",
            ph,
            [t([32, 32, 32], "BFLOAT16", "ROW_MAJOR", HS32)],
            {"slice_start": lit([0, 0, 0]), "slice_end": lit([B, 32, 32]), "memory_config": M(IO)},
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", IO)],
            reached,
            conf,
            gnote + "; shared-state output buffer slice",
            cnt,
        )
        rec(
            "ttnn.slice",
            G + "396",
            ph,
            [t([32, 32, 32], "UINT16", "ROW_MAJOR", HS32)],
            {"slice_start": lit([0, 0, 0]), "slice_end": lit([B, 32, 32]), "memory_config": M(IO)},
            [t([B, 32, 32], "UINT16", "ROW_MAJOR", IO)],
            reached,
            conf,
            gnote + "; output indices buffer slice",
            cnt,
        )
        rec(
            "ttnn.slice",
            G + "377",
            ph,
            [t([32, 16, 16], "UINT16", "TILE", HS32)],
            {"slice_start": lit([0, 0, 0]), "slice_end": lit([B, 16, 16]), "memory_config": M(IO)},
            [t([B, 16, 16], "UINT16", "TILE", IO)],
            reached,
            conf,
            gnote + "; input indices slice",
            cnt,
        )
    else:
        L1I = L1
        # output tensor
        rec(
            "ttnn.to_memory_config",
            G + "354",
            ph,
            [t([32, 32, 32], "BFLOAT16", "ROW_MAJOR", HS32)],
            {"memory_config": M(L1I)},
            [t([32, 32, 32], "BFLOAT16", "ROW_MAJOR", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.Tensor.__getitem__",
            G + "355",
            ph,
            [t([32, 32, 32], "BFLOAT16", "ROW_MAJOR", L1I), sl([0, 1, None], [None, None, None], [None, None, None])],
            {},
            [t([32, 32], "BFLOAT16", "ROW_MAJOR", L1I)],
            reached,
            conf,
            gnote + "; [0,:,:] int index drops dim0",
            cnt,
        )
        rec(
            "ttnn.unsqueeze",
            G + "356",
            ph,
            [t([32, 32], "BFLOAT16", "ROW_MAJOR", L1I)],
            {"dim": lit(0)},
            [t([1, 32, 32], "BFLOAT16", "ROW_MAJOR", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.repeat",
            G + "357",
            ph,
            [t([1, 32, 32], "BFLOAT16", "ROW_MAJOR", L1I), lit([B, 1, 1])],
            {},
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_memory_config",
            G + "358",
            ph,
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", L1I)],
            {"memory_config": M(IO)},
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", IO)],
            reached,
            conf,
            gnote,
            cnt,
        )
        # input indices
        rec(
            "ttnn.typecast",
            G + "369",
            ph,
            [t([32, 16, 16], "UINT16", "TILE", HS32)],
            {"dtype": dt("INT32")},
            [t([32, 16, 16], "INT32", "TILE", HS32)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_memory_config",
            G + "370",
            ph,
            [t([32, 16, 16], "INT32", "TILE", HS32)],
            {"memory_config": M(L1I)},
            [t([32, 16, 16], "INT32", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.Tensor.__getitem__",
            G + "371",
            ph,
            [t([32, 16, 16], "INT32", "TILE", L1I), sl([0, 1, None], [None, None, None], [None, None, None])],
            {},
            [t([16, 16], "INT32", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.unsqueeze",
            G + "372",
            ph,
            [t([16, 16], "INT32", "TILE", L1I)],
            {"dim": lit(0)},
            [t([1, 16, 16], "INT32", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.repeat",
            G + "373",
            ph,
            [t([1, 16, 16], "INT32", "TILE", L1I), lit([B, 1, 1])],
            {},
            [t([B, 16, 16], "INT32", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.typecast",
            G + "374",
            ph,
            [t([B, 16, 16], "INT32", "TILE", L1I)],
            {"dtype": dt("UINT16")},
            [t([B, 16, 16], "UINT16", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_memory_config",
            G + "375",
            ph,
            [t([B, 16, 16], "UINT16", "TILE", L1I)],
            {"memory_config": M(IO)},
            [t([B, 16, 16], "UINT16", "TILE", IO)],
            reached,
            conf,
            gnote,
            cnt,
        )
        # output indices
        rec(
            "ttnn.to_layout",
            G + "386",
            ph,
            [t([32, 32, 32], "UINT16", "ROW_MAJOR", HS32), lay("TILE")],
            {},
            [t([32, 32, 32], "UINT16", "TILE", HS32)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.typecast",
            G + "387",
            ph,
            [t([32, 32, 32], "UINT16", "TILE", HS32)],
            {"dtype": dt("INT32")},
            [t([32, 32, 32], "INT32", "TILE", HS32)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_memory_config",
            G + "388",
            ph,
            [t([32, 32, 32], "INT32", "TILE", HS32)],
            {"memory_config": M(L1I)},
            [t([32, 32, 32], "INT32", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.Tensor.__getitem__",
            G + "389",
            ph,
            [t([32, 32, 32], "INT32", "TILE", L1I), sl([0, 1, None], [None, None, None], [None, None, None])],
            {},
            [t([32, 32], "INT32", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.unsqueeze",
            G + "390",
            ph,
            [t([32, 32], "INT32", "TILE", L1I)],
            {"dim": lit(0)},
            [t([1, 32, 32], "INT32", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.repeat",
            G + "391",
            ph,
            [t([1, 32, 32], "INT32", "TILE", L1I), lit([B, 1, 1])],
            {},
            [t([B, 32, 32], "INT32", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.typecast",
            G + "392",
            ph,
            [t([B, 32, 32], "INT32", "TILE", L1I)],
            {"dtype": dt("UINT16")},
            [t([B, 32, 32], "UINT16", "TILE", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_layout",
            G + "393",
            ph,
            [t([B, 32, 32], "UINT16", "TILE", L1I), lay("ROW_MAJOR")],
            {},
            [t([B, 32, 32], "UINT16", "ROW_MAJOR", L1I)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_memory_config",
            G + "394",
            ph,
            [t([B, 32, 32], "UINT16", "ROW_MAJOR", L1I)],
            {"memory_config": M(IO)},
            [t([B, 32, 32], "UINT16", "ROW_MAJOR", IO)],
            reached,
            conf,
            gnote,
            cnt,
        )

    rec(
        "ttnn.Tensor.__getitem__",
        G + "408",
        ph,
        [logits, sl([None, None, None], [None, None, None], [0, B, None], [None, None, None])],
        {},
        [t([1, 1, B, 256], m=MEMX)],
        reached,
        conf,
        gnote + "; full-range slice (single iteration)",
        cnt,
    )
    rec(
        "ttnn.reshape",
        G + "409",
        ph,
        [t([1, 1, B, 256], m=MEMX), lit([B, 16, 16])],
        {},
        [t([B, 16, 16], m=MEMX)],
        reached,
        conf,
        gnote,
        cnt,
    )
    rec(
        "ttnn.to_memory_config",
        G + "410",
        ph,
        [t([B, 16, 16], m=MEMX)],
        {"memory_config": M(IO)},
        [t([B, 16, 16], m=IO)],
        reached,
        conf,
        gnote,
        cnt,
    )
    rec(
        "ttnn.experimental.deepseek.moe.deepseek_moe_gate",
        P + "tt/deepseek_moe_gate/op.py:73",
        ph,
        [t([B, 16, 16], m=IO)],
        {
            "bias_tensor": t([B, 16, 16], m=IO),
            "input_indices_tensor": t([B, 16, 16], "UINT16", "TILE", IO),
            "output_tensor": t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", IO),
            "output_indices_tensor": t([B, 32, 32], "UINT16", "ROW_MAJOR", IO),
            "eps": lit(1e-20),
            "scaling_factor": lit(2.5),
            "enable_sigmoid": lit(True),
        },
        [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", IO), t([B, 32, 32], "UINT16", "ROW_MAJOR", IO)],
        reached,
        conf,
        gnote
        + "; grouped top-k routing (n_group 8 = 16x16 tile, topk_group 4, top8, sigmoid, routed_scaling_factor 2.5); writes into preallocated output tensors",
        cnt,
    )
    if dec:
        rec(
            "ttnn.to_memory_config",
            G + "426",
            ph,
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", IO)],
            {"memory_config": M(L1)},
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", L1)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_memory_config",
            G + "428",
            ph,
            [t([B, 32, 32], "UINT16", "ROW_MAJOR", IO)],
            {"memory_config": M(L1)},
            [t([B, 32, 32], "UINT16", "ROW_MAJOR", L1)],
            reached,
            conf,
            gnote,
            cnt,
        )
        wt = t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", L1)
        it = t([B, 32, 32], "UINT16", "ROW_MAJOR", L1)
        idt, ilay = "UINT16", "ROW_MAJOR"
    else:
        rec(
            "ttnn.typecast",
            G + "425",
            ph,
            [t([B, 32, 32], "UINT16", "ROW_MAJOR", IO)],
            {"dtype": dt("INT32")},
            [t([B, 32, 32], "INT32", "ROW_MAJOR", IO)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_memory_config",
            G + "426",
            ph,
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", IO)],
            {"memory_config": M(L1)},
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", L1)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_memory_config",
            G + "428",
            ph,
            [t([B, 32, 32], "INT32", "ROW_MAJOR", IO)],
            {"memory_config": M(L1)},
            [t([B, 32, 32], "INT32", "ROW_MAJOR", L1)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_layout",
            G + "430",
            ph,
            [t([B, 32, 32], "INT32", "ROW_MAJOR", L1), lay("TILE")],
            {},
            [t([B, 32, 32], "INT32", "TILE", L1)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.to_layout",
            G + "431",
            ph,
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", L1), lay("TILE")],
            {},
            [t([B, 32, 32], "BFLOAT16", "TILE", L1)],
            reached,
            conf,
            gnote,
            cnt,
        )
        rec(
            "ttnn.concat",
            G + "439",
            ph,
            [{"k": "tlist", "v": [t([B, 32, 32], "BFLOAT16", "TILE", L1)]}],
            {"dim": lit(0)},
            [t([B, 32, 32], "BFLOAT16", "TILE", L1)],
            reached,
            conf,
            gnote + "; single-element list",
            cnt,
        )
        rec(
            "ttnn.concat",
            G + "440",
            ph,
            [{"k": "tlist", "v": [t([B, 32, 32], "INT32", "TILE", L1)]}],
            {"dim": lit(0)},
            [t([B, 32, 32], "INT32", "TILE", L1)],
            reached,
            conf,
            gnote + "; single-element list",
            cnt,
        )
        rec(
            "ttnn.to_layout",
            G + "441",
            ph,
            [t([B, 32, 32], "BFLOAT16", "TILE", L1), lay("ROW_MAJOR")],
            {},
            [t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", L1)],
            reached,
            conf,
            gnote,
            cnt,
        )
        wt = t([B, 32, 32], "BFLOAT16", "ROW_MAJOR", L1)
        it = t([B, 32, 32], "INT32", "TILE", L1)
        idt, ilay = "INT32", "TILE"
    sk = sl([None, B, None], [0, 1, None], [None, 8, None])
    rec(
        "ttnn.Tensor.__getitem__",
        G + "443",
        ph,
        [wt, sk],
        {},
        [t([B, 8], "BFLOAT16", "ROW_MAJOR", L1)],
        reached,
        conf,
        gnote + "; [:B, 0, :8] (int index drops dim1)",
        cnt,
    )
    rec(
        "ttnn.Tensor.__getitem__",
        G + "444",
        ph,
        [it, sk],
        {},
        [t([B, 8], idt, ilay, L1)],
        reached,
        conf,
        gnote + "; [:B, 0, :8]",
        cnt,
    )
    rec(
        "ttnn.view",
        G + "445",
        ph,
        [t([B, 8], "BFLOAT16", "ROW_MAJOR", L1), lit([1, 1, B, 8])],
        {},
        [t([1, 1, B, 8], "BFLOAT16", "ROW_MAJOR", L1)],
        reached,
        conf,
        gnote,
        cnt,
    )
    rec(
        "ttnn.view",
        G + "446",
        ph,
        [t([B, 8], idt, ilay, L1), lit([1, 1, B, 8])],
        {},
        [t([1, 1, B, 8], idt, ilay, L1)],
        reached,
        conf,
        gnote,
        cnt,
    )
    if not dec:
        rec(
            "ttnn.to_layout",
            G + "448",
            ph,
            [t([1, 1, B, 8], "INT32", "TILE", L1), lay("TILE")],
            {},
            [t([1, 1, B, 8], "INT32", "TILE", L1)],
            reached,
            conf,
            gnote + "; already TILE (no-op call)",
            cnt,
        )
        rec(
            "ttnn.typecast",
            G + "449",
            ph,
            [t([1, 1, B, 8], "INT32", "TILE", L1)],
            {"dtype": dt("UINT16")},
            [t([1, 1, B, 8], "UINT16", "TILE", L1)],
            reached,
            conf,
            gnote,
            cnt,
        )
        idx = t([1, 1, B, 8], "UINT16", "TILE", L1)
    else:
        idx = t([1, 1, B, 8], "UINT16", "ROW_MAJOR", L1)
    wts = t([1, 1, B, 8], "BFLOAT16", "ROW_MAJOR", L1)

    # ---------------- MoE._fwd_moe (tt/moe.py)
    Mo = P + "tt/moe.py:"
    mn = (
        nb
        + "; MoE (non-optimized: _moe_cls -> MoE since mesh is not QUAD 16x8 and fabric FABRIC_1D); experts/device = 256/32 = 8; dispatch rows D=4"
    )
    rec(
        "ttnn.to_layout",
        Mo + "404",
        ph,
        [xg, lay("ROW_MAJOR")],
        {},
        [t([1, 1, B, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.reshape",
        Mo + "405",
        ph,
        [t([1, 1, B, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        {"shape": lit([B, 1, 1, H])},
        [t([B, 1, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.to_layout",
        Mo + "410",
        ph,
        [idx, lay("ROW_MAJOR")],
        {},
        [t([1, 1, B, 8], "UINT16", "ROW_MAJOR", L1)],
        reached,
        conf,
        mn + ("; decode indices already ROW_MAJOR (no-op call)" if dec else ""),
        cnt,
    )
    rec(
        "ttnn.reshape",
        Mo + "411",
        ph,
        [t([1, 1, B, 8], "UINT16", "ROW_MAJOR", L1)],
        {"shape": lit([B, 1, 1, 8])},
        [t([B, 1, 1, 8], "UINT16", "ROW_MAJOR", L1)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.slice",
        Mo + "439",
        ph,
        [t([B, 1, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX), lit([0, 0, 0, 0]), lit([B, 1, 1, H])],
        {},
        [t([B, 1, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn + "; single batch chunk (B<=256), full-range slice",
        cnt,
    )
    rec(
        "ttnn.slice",
        Mo + "444",
        ph,
        [t([B, 1, 1, 8], "UINT16", "ROW_MAJOR", L1), lit([0, 0, 0, 0]), lit([B, 1, 1, 8])],
        {},
        [t([B, 1, 1, 8], "UINT16", "ROW_MAJOR", L1)],
        reached,
        conf,
        mn,
        cnt,
    )
    BD = 4 * B
    rec(
        "ttnn.all_to_all_dispatch",
        Mo + "450",
        ph,
        [t([B, 1, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX), t([B, 1, 1, 8], "UINT16", "ROW_MAJOR", L1), EXPERT_MAP],
        {
            "cluster_axis": lit(0),
            "memory_config": M(MEMX),
            "num_links": lit(4),
            "topology": lit("Linear"),
            "subdevice_id": lit(None),
        },
        [t([1, BD, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX), t([1, BD, 1, 8], "UINT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn
        + "; expert_mapping [1,1,256,32] uint16 RM DRAM (eye(32) repeat_interleave 8); num_links = ccl.get_max_links(axis 0) assumed 4",
        cnt,
        md=True,
        ccl_blk=ccl(0, None, 4),
    )
    rec(
        "ttnn.reshape",
        Mo + "459",
        ph,
        [t([1, BD, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        {"shape": lit([1, 1, BD, H])},
        [t([1, 1, BD, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.repeat",
        Mo + "463",
        ph,
        [t([1, 1, BD, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        {"repeat_dims": lit([1, 8, 1, 1])},
        [t([1, 8, BD, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn + "; activations_repeat (one copy per local expert)",
        cnt,
    )
    rec(
        "ttnn.to_layout",
        Mo + "465",
        ph,
        [t([1, 8, BD, H], "BFLOAT16", "ROW_MAJOR", MEMX), lay("TILE")],
        {},
        [t([1, 8, BD, H], "BFLOAT16", "TILE", MEMX)],
        reached,
        conf,
        mn,
        cnt,
    )
    # experts
    E = P + "tt/experts.py:"
    en = (
        mn
        + "; Experts._forward (default non-quad path): batched linear over 8 local experts, w1/w3 bfp4, w2 bfp8, DRAM interleaved, transpose_b; no program_config (auto)"
    )
    xe = t([1, 8, BD, H], m=MEMX)
    lin(
        E + "421; " + E + "422",
        ph,
        xe,
        W_EXP_13,
        [1, 8, BD, 2048],
        MEMX,
        LOFI,
        reached,
        conf,
        en,
        cnt,
        transpose_b=True,
    )
    ae = t([1, 8, BD, 2048], m=MEMX)
    mul_silu(E + "427", ph, ae, ae, MEMX, reached, conf, en, cnt)
    lin(E + "433", ph, ae, W_EXP_2, [1, 8, BD, H], MEMX, HIFI2, reached, conf, en, cnt, transpose_b=True)
    rec(
        "ttnn.permute",
        E + "438",
        ph,
        [t([1, 8, BD, H], m=MEMX), lit([1, 0, 2, 3])],
        {},
        [t([8, 1, BD, H], m=MEMX)],
        reached,
        conf,
        en,
        cnt,
    )
    rec(
        "ttnn.reshape",
        E + "439",
        ph,
        [t([8, 1, BD, H], m=MEMX)],
        {"shape": lit([1, 8, BD, H])},
        [t([1, 8, BD, H], m=MEMX)],
        reached,
        conf,
        en,
        cnt,
    )
    rec(
        "ttnn.to_layout",
        Mo + "472",
        ph,
        [t([1, 8, BD, H], m=MEMX), lay("ROW_MAJOR")],
        {},
        [t([1, 8, BD, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.reshape",
        Mo + "473",
        ph,
        [t([1, 8, BD, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        {"shape": lit([8, BD, 1, H])},
        [t([8, BD, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.reshape",
        Mo + "477",
        ph,
        [t([1, BD, 1, 8], "UINT16", "ROW_MAJOR", MEMX)],
        {"shape": lit([1, BD, 1, 8])},
        [t([1, BD, 1, 8], "UINT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn + "; metadata reshape (same shape)",
        cnt,
    )
    rec(
        "ttnn.all_to_all_combine",
        Mo + "482",
        ph,
        [t([8, BD, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX), t([1, BD, 1, 8], "UINT16", "ROW_MAJOR", MEMX), EXPERT_MAP],
        {"cluster_axis": lit(0), "memory_config": M(MEMX), "num_links": lit(4), "topology": lit("Linear")},
        [t([8, B, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn + "; output [K=8, B_local, 1, H]",
        cnt,
        md=True,
        ccl_blk=ccl(0, None, 4),
    )
    rec(
        "ttnn.reshape",
        Mo + "491",
        ph,
        [t([8, B, 1, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        {"shape": lit([8, 1, B, H])},
        [t([8, 1, B, H], "BFLOAT16", "ROW_MAJOR", MEMX)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.to_layout",
        Mo + "496",
        ph,
        [t([8, 1, B, H], "BFLOAT16", "ROW_MAJOR", MEMX), lay("TILE")],
        {},
        [t([8, 1, B, H], m=MEMX)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.slice",
        Mo + "422",
        ph,
        [wts, lit([0, 0, 0, 0]), lit([1, 1, B, 8])],
        {},
        [wts],
        reached,
        conf,
        mn + "; topk weights chunk (full range)",
        cnt,
    )
    rec(
        "ttnn.to_layout",
        Mo + "427",
        ph,
        [wts, lay("ROW_MAJOR")],
        {},
        [wts],
        reached,
        conf,
        mn + "; already ROW_MAJOR (no-op call)",
        cnt,
    )
    rec(
        "ttnn.repeat",
        Mo + "428",
        ph,
        [wts],
        {"repeat_dims": lit([H, 1, 1, 1])},
        [t([H, 1, B, 8], "BFLOAT16", "ROW_MAJOR", L1)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.permute",
        Mo + "429",
        ph,
        [t([H, 1, B, 8], "BFLOAT16", "ROW_MAJOR", L1), lit([3, 1, 2, 0])],
        {},
        [t([8, 1, B, H], "BFLOAT16", "ROW_MAJOR", L1)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.to_layout",
        Mo + "430",
        ph,
        [t([8, 1, B, H], "BFLOAT16", "ROW_MAJOR", L1), lay("TILE")],
        {},
        [t([8, 1, B, H], "BFLOAT16", "TILE", L1)],
        reached,
        conf,
        mn,
        cnt,
    )
    rec(
        "ttnn.multiply",
        Mo + "500",
        ph,
        [t([8, 1, B, H], m=MEMX), t([8, 1, B, H], m=L1)],
        {"memory_config": M(MEMX)},
        [t([8, 1, B, H], m=MEMX)],
        reached,
        conf,
        mn + "; expert outputs x routing weights",
        cnt,
    )
    rec(
        "ttnn.sum",
        Mo + "506",
        ph,
        [t([8, 1, B, H], m=MEMX)],
        {"dim": lit(0), "keepdim": lit(True)},
        [t([1, 1, B, H], m=MEMX)],
        reached,
        conf,
        mn + "; sum over top-k",
        cnt,
    )
    moe_out = t([1, 1, B, H], m=MEMX)

    # ---------------- decoder glue post
    if dec:
        rec(
            "ttnn.to_memory_config",
            MOE_SRC + "228",
            ph,
            [se_out, M(L1)],
            {},
            [t([1, 1, B, H], m=L1)],
            reached,
            conf,
            nb + "; decoder glue",
            cnt,
        )
        rec(
            "ttnn.concat",
            MOE_SRC + "229",
            ph,
            [{"k": "tlist", "v": [moe_out, t([1, 1, B, H], m=L1)]}],
            {"dim": lit(0)},
            [t([2, 1, B, H], m=L1)],
            reached,
            conf,
            nb + "; [moe_out, shared_out] concat for single reduce",
            cnt,
        )
        rec(
            "ttnn.sum",
            MOE_SRC + "256",
            ph,
            [t([2, 1, B, H], m=L1)],
            {"dim": lit(0), "keepdim": lit(True), "memory_config": M(L1)},
            [t([1, 1, B, H], m=L1)],
            reached,
            conf,
            nb + "; non-ring branch (FABRIC_1D: deepseek_moe_fast_reduce_nc / deepseek_moe_reduce_scatter NOT used)",
            cnt,
        )
        rs(
            MOE_SRC + "260",
            ph,
            t([1, 1, B, H], m=L1),
            NORM_WS,
            reached,
            conf,
            nb + "; final_output_reduce_scatter -> WIDTH_SHARDED [32,32] on CoreGrid(x=4,y=7)",
            cnt,
        )
    else:
        rec(
            "ttnn.sum",
            MOE_SRC + "171",
            ph,
            [moe_out],
            {"dim": lit(0), "keepdim": lit(True), "memory_config": M(DRAM)},
            [moe_out],
            reached,
            conf,
            nb + "; sum over dim0 of size 1",
            cnt,
        )
        rec(
            "ttnn.add",
            MOE_SRC + "172",
            ph,
            [moe_out, se_out],
            {},
            [moe_out],
            reached,
            conf,
            nb + "; moe + shared expert",
            cnt,
        )
        rs(MOE_SRC + "180", ph, moe_out, DRAM, reached, conf, nb, cnt)


moe_block("decode", 32, [T_STRESS])
moe_block("decode", 8, [T_UPR8])
moe_block("prefill", S, PRE_REACHED)

# ---------------------------------------------------------------------------------------------
# Setup (MoEGate.create_shared_state, per MoE layer / once)
G = P + "tt/moe_gate.py:"
ph = "setup"
cnt = "once at model setup (MoE shared state)"
sn = "MoEGate.create_shared_state: preallocated gate routing buffers on 32 cores (num_cores_to_corerangeset(32, 7x10))"
R = PRE_REACHED
for dtp, srcz, srcr, srcm in (("BFLOAT16", "135", "142", "143"), ("UINT16", "147", "154", "155")):
    rec(
        "ttnn.zeros",
        G + srcz,
        ph,
        [],
        {
            "shape": lit([1, 32, 32]),
            "dtype": dt(dtp),
            "layout": lay("ROW_MAJOR"),
            "device": lit("MeshDevice[4, 8]"),
            "memory_config": M(L1),
        },
        [t([1, 32, 32], dtp, "ROW_MAJOR", L1)],
        R,
        "resolved",
        sn,
        cnt,
    )
    rec(
        "ttnn.repeat",
        G + srcr,
        ph,
        [t([1, 32, 32], dtp, "ROW_MAJOR", L1), lit([32, 1, 1])],
        {},
        [t([32, 32, 32], dtp, "ROW_MAJOR", L1)],
        R,
        "resolved",
        sn,
        cnt,
    )
    rec(
        "ttnn.to_memory_config",
        G + srcm,
        ph,
        [t([32, 32, 32], dtp, "ROW_MAJOR", L1)],
        {"memory_config": M(HS32)},
        [t([32, 32, 32], dtp, "ROW_MAJOR", HS32)],
        R,
        "resolved",
        sn,
        cnt,
    )
rec(
    "ttnn.arange",
    G + "159",
    ph,
    [],
    {
        "start": lit(0),
        "end": lit(256),
        "step": lit(1),
        "dtype": dt("INT32"),
        "device": lit("MeshDevice[4, 8]"),
        "memory_config": M(L1),
        "layout": lay("TILE"),
    },
    [t([256], "INT32", "TILE", L1)],
    R,
    "inferred",
    sn,
    cnt,
)
rec(
    "ttnn.unsqueeze",
    G + "168",
    ph,
    [t([256], "INT32", "TILE", L1)],
    {"dim": lit(0)},
    [t([1, 256], "INT32", "TILE", L1)],
    R,
    "inferred",
    sn,
    cnt,
)
rec(
    "ttnn.reshape",
    G + "169",
    ph,
    [t([1, 256], "INT32", "TILE", L1), lit([1, 16, 16])],
    {},
    [t([1, 16, 16], "INT32", "TILE", L1)],
    R,
    "inferred",
    sn,
    cnt,
)
rec(
    "ttnn.transpose",
    G + "170",
    ph,
    [t([1, 16, 16], "INT32", "TILE", L1)],
    {"dim1": lit(-2), "dim2": lit(-1)},
    [t([1, 16, 16], "INT32", "TILE", L1)],
    R,
    "inferred",
    sn,
    cnt,
)
rec(
    "ttnn.typecast",
    G + "171",
    ph,
    [t([1, 16, 16], "INT32", "TILE", L1)],
    {"dtype": dt("UINT16")},
    [t([1, 16, 16], "UINT16", "TILE", L1)],
    R,
    "inferred",
    sn,
    cnt,
)
rec(
    "ttnn.to_layout",
    G + "172",
    ph,
    [t([1, 16, 16], "UINT16", "TILE", L1), lay("ROW_MAJOR")],
    {},
    [t([1, 16, 16], "UINT16", "ROW_MAJOR", L1)],
    R,
    "inferred",
    sn,
    cnt,
)
rec(
    "ttnn.repeat",
    G + "173",
    ph,
    [t([1, 16, 16], "UINT16", "ROW_MAJOR", L1), lit([32, 1, 1])],
    {},
    [t([32, 16, 16], "UINT16", "ROW_MAJOR", L1)],
    R,
    "inferred",
    sn,
    cnt,
)
rec(
    "ttnn.to_layout",
    G + "174",
    ph,
    [t([32, 16, 16], "UINT16", "ROW_MAJOR", L1), lay("TILE")],
    {},
    [t([32, 16, 16], "UINT16", "TILE", L1)],
    R,
    "inferred",
    sn,
    cnt,
)
rec(
    "ttnn.to_memory_config",
    G + "175",
    ph,
    [t([32, 16, 16], "UINT16", "TILE", L1)],
    {"memory_config": M(HS32)},
    [t([32, 16, 16], "UINT16", "TILE", HS32)],
    R,
    "inferred",
    sn,
    cnt,
)

# ---------------------------------------------------------------------------------------------
# collapse identical records
merged = {}
order = []
for r in records:
    key = json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"]], sort_keys=True)
    if key not in merged:
        merged[key] = r
        order.append(key)
    else:
        m = merged[key]
        for s in r["source"].split("; "):
            if s not in m["source"].split("; "):
                m["source"] += "; " + s
        for x in r["reached_from"]:
            if x not in m["reached_from"]:
                m["reached_from"].append(x)
        if r["phase"] not in m["phase"].split("/"):
            m["phase"] += "/" + r["phase"]
        if r["count_hint"] not in m["count_hint"]:
            m["count_hint"] += " | " + r["count_hint"]
        if r["notes"] not in m["notes"]:
            m["notes"] += " | " + r["notes"]
        rank = {"resolved": 0, "inferred": 1, "unresolved": 2}
        if rank[r["confidence"]] > rank[m["confidence"]]:
            m["confidence"] = r["confidence"]
out_records = [merged[k] for k in order]

skipped = [
    {
        "op": "MoEOptimized (ttnn.experimental.moe_compute / all_to_all_dispatch_metadata / selective_reduce_combine / deepseek_moe_post_combine_tilize ...)",
        "source": P + "tt/moe_optimized.py",
        "reason": "_moe_cls picks MoEOptimized only for QUAD mesh (16x8) AND FABRIC_1D_RING (USE_TORUS_MODE); TG is (4,8) and USE_TORUS_MODE unset -> MoE",
    },
    {
        "op": "ttnn.experimental.deepseek_moe_fast_reduce_nc / ttnn.experimental.deepseek_moe_reduce_scatter",
        "source": P + "tt/decoder_block/moe_decoder_block_2d.py:243-250; " + P + "tt/moe.py:589-595",
        "reason": "requires fabric_config == FABRIC_1D_RING; demo uses get_fabric_config() = FABRIC_1D (USE_TORUS_MODE unset)",
    },
    {
        "op": "ttnn.reduce_scatter / all_gather_async in MoE.forward_*(handle_tensor_parallel=True), SharedExpert/MLP standalone CCL path",
        "source": P + "tt/moe.py:523,545,564,599; " + P + "tt/mlp/shared_expert.py:38,59",
        "reason": "handle_tensor_parallel defaults False from decoder block (standalone-test-only path)",
    },
    {
        "op": "MLP prefill chunking ttnn.pad / reshape / slice",
        "source": P + "tt/mlp/mlp.py:522-554,619-621",
        "reason": "only when seq_len > SEQ_LEN_CHUNK_SIZE=1024; demo prefill per-device seq ~8",
    },
    {
        "op": "MoE._forward_chunked_prefill slice/concat; multi-chunk concat in _fwd_moe; MoEGate pad (num_iters>1)",
        "source": P + "tt/moe.py:331,337,513; " + P + "tt/moe_gate.py:323",
        "reason": "only for global tokens > 16384 / local batch > 256 / tokens > 70 cores; not reached",
    },
    {
        "op": "MoEGate.linear_fallback_op (host torch)",
        "source": P + "tt/moe_gate.py:462",
        "reason": "linear_fallback=False",
    },
    {
        "op": "Experts._convert_weights_quad_ring / quad_ring_* weights",
        "source": P + "tt/experts.py:155",
        "reason": "quad mesh + ring only",
    },
    {
        "op": "MoEDecoderBlock2D prefill reshape (batch_size>1)",
        "source": P
        + "tt/decoder_block/moe_decoder_block_2d.py:160,186; "
        + P
        + "tt/decoder_block/decoder_block_2d.py:80-86",
        "reason": "prefill input batch dim x.shape[1]==1 in demo (per-user prefill)",
    },
    {
        "op": "weight conversion / from_torch / shard_and_save / ttnn.as_tensor",
        "source": P
        + "tt/mlp/mlp.py:129; "
        + P
        + "tt/experts.py:120; "
        + P
        + "tt/moe_gate.py:68; "
        + P
        + "tt/moe.py:89-117",
        "reason": "host->device upload, not recorded per brief",
    },
]

notes = (
    "Scope: feed-forward internals for pytest models/demos/deepseek_v3/demo/test_demo.py -k 'tg_stress or tg_upr8' on wh_galaxy_perf, MESH_DEVICE=TG -> mesh (4,8) WH, "
    "DeepSeek-R1-0528 (hidden 7168, intermediate 18432, moe_intermediate 2048, 256 routed experts, 8/token, n_group 8, topk_group 4, scaling 2.5), override_num_layers=5 -> layers 0-2 dense MLP "
    "(DecoderBlock2D -> NonExpert=MLPDequant=MLP), layers 3-4 MoE (MoEDecoderBlock2D -> SharedExpert + MoE). Both covered tests: tg_stress (max_users_per_row=32, 56 prompts) and tg_upr8 (8 upr, 32 prompts); "
    "enable_trace False, sample_on_device True, real weights (no shape effect). "
    "MoE class: moe.py MoE (NOT moe_optimized.py): _moe_cls returns MoEOptimized only if is_quad_mesh (16x8) AND is_ring_fabric(get_fabric_config()); get_fabric_config = FABRIC_1D_RING iff env USE_TORUS_MODE set (not set in CI) -> FABRIC_1D, "
    "and CCL default topology (config_dataclass.optimal_topology) = Linear. num_links: ccl.get_max_links via get_num_links (fabric query) assumed 4 on WH galaxy (both axes). "
    "Compute grid assumed 7x10 (WH galaxy 8x10 with DispatchCoreType.WORKER on COL axis; consistent with CoreCoord(6,9) used elsewhere in deepseek configs). "
    "BOUNDARY SPECS (per device). Decode input to forward_mlp_decode: DistributedRMSNorm decode output [1,1,B,896] bf16 TILE WIDTH_SHARDED L1 shard [32,32] on CoreGrid(x=4,y=7) ([[0,0,3,6]]), "
    "then decoder glue ttnn.to_memory_config(mlp_reshard) to the MLP/SharedExpert input_memory_config = WIDTH_SHARDED L1 shard [32,128] on 56 cores [[0,0,6,7]] (a 7168-wide config applied to an 896-wide tensor; recorded as the all_gather input mem) -- sibling owns that to_memory_config. "
    "B = max_users_per_row (32 tg_stress / 8 tg_upr8): decode tokens [1,1,4*upr] replicated -> Embedding2D reduce_scatter dim2 over 4 rows. "
    "Decode output of MLP/MoE block: [1,1,B,896] bf16 TILE; dense: WIDTH_SHARDED L1 [32,32] on 28 cores [[0,0,6,3]] (MLP output_memory_config); MoE: WIDTH_SHARDED L1 [32,32] on [[0,0,3,6]] (MoE input_output_memory_config). Residual add (x += mlp_out) is sibling glue. "
    "Prefill input to forward_mlp_prefill: [1,1,S,896] bf16 TILE DRAM interleaved (norm prefill output DRAM; mlp_reshard not applied in prefill); output [1,1,S,896] bf16 TILE DRAM. "
    "S (per-device prefill seq) UNRESOLVED: generator _pad_batch pads all prompts to align_prefill_padded_seq_len(max_len, 4) = roundup to 32 on TG (TILE*rows only for 16-row QUAD); Embedding2D reduce_scatter(dim=2, cluster_axis=0) divides seq over 4 rows; "
    "test_prompts.json prompts are <=66 chars so chat-templated length assumed <=32 tokens -> global 32, S=8 (S=16 if any prompt >32 tokens). Prefill is per-user ([1,1,seq] tokens), batch dim 1. "
    "Decoder-block MoE glue (all_gather_async revert_tp, sum/concat/add, reduce_scatter_minimal_async) recorded here since it uses MoE cfg; sibling may also record -> dedupe. "
    "Dense decode linears use MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig from get_dram_sharded_matmul_config (with_dram_sharded_cores_per_bank is a no-op unless TT_DRAM_SHARDED_MULTICORE=1; NOTE that helper is not present in this checkout's models/common/tensor_utils.py). "
    "Prefill MLP linears use MatmulMultiCoreReuseMultiCastProgramConfig from MLP._get_prefill_pc; MoE gate prefill + routed experts linears have no program_config (auto). "
    "Weights: dense/shared w1,w2,w3 BFLOAT8_B DRAM WIDTH_SHARDED over 12 WH DRAM banks (dram_sharded_weight_config), per-device 2D [in,out_tp]; routed experts w1/w3 BFLOAT4_B, w2 BFLOAT8_B, DRAM interleaved [1,8,out,in] with transpose_b; gate weight bf16 [1,1,256,7168] replicated. No fp8 on device (dequantized checkpoint). "
    "MoE gate uses ttnn.experimental.deepseek.moe.deepseek_moe_gate on HEIGHT_SHARDED [32,32] 16x16-token tiles (one token per core). Gate-routing prefill path re-materializes buffers via typecast/repeat each forward. "
    "Setup-phase records: MoEGate.create_shared_state device ops (zeros/repeat/arange/transpose/typecast...). Count: dense records x3 layers, MoE records x2 layers, per decode step / prefill user."
)

json.dump({"cluster": "deepseek", "records": out_records, "skipped": skipped, "notes": notes}, open(OUT, "w"), indent=1)
print(len(records), len(out_records))
print(sorted(set(r["op"] for r in out_records)))
