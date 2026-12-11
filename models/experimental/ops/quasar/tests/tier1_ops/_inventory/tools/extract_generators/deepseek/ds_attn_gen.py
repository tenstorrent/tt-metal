# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, math, sys

OUT = "/tmp/claude-1211405880/s/892938608155/scratchpad/demo_attn.json"
MODEL = "deepseek-v3-tg"
MESH = {"shape": [4, 8], "skus": ["wh_galaxy_perf"]}
T_STRESS = "models/demos/deepseek_v3/demo/test_demo.py::test_demo[tg_stress]"
T_UPR8 = "models/demos/deepseek_v3/demo/test_demo.py::test_demo[tg_upr8]"
BOTH = [T_STRESS, T_UPR8]
GX, GY = 7, 10  # assumed WH galaxy compute_with_storage_grid_size with DispatchCoreAxis.COL
NUM_LINKS = 4
EPS = 1e-6

P = "models/demos/deepseek_v3/"
EMB1 = P + "tt/embedding/embedding1d.py"
EMB2 = P + "tt/embedding/embedding2d.py"
RMS = P + "tt/rms_norm/rms_norm.py"
DRMS = P + "tt/rms_norm/distributed_rms_norm.py"
DB = P + "tt/decoder_block/decoder_block_2d_base.py"
MLA2 = P + "tt/mla/mla2d.py"
MLA1 = P + "tt/mla/mla1d.py"
LMH = P + "tt/lm_head1d.py"
ROPE = P + "tt/rope.py"
RBM = P + "tt/model/row_batched_model.py"
GEN = P + "tt/generator.py"
SMP = "models/common/sampling/tt_sampling.py"

# ---------------- encoders ----------------
DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
L1 = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}
L1W = {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}


def sh(layout, buf, grid, shape, orient="ROW_MAJOR"):
    return {"layout": layout, "buffer": buf, "shard": {"grid": grid, "shape": list(shape), "orientation": orient}}


def T(shape, dtype="BFLOAT16", layout="TILE", mem=DRAM):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": mem}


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


def cfg(kind, **fields):
    return {"k": "cfg", "kind": kind, "fields": fields}


def grid_rw(n, gx=GX):
    r, rem = divmod(n, gx)
    g = []
    if r:
        g.append([0, 0, gx - 1, r - 1])
    if rem:
        g.append([0, r, rem - 1, r])
    return g


def wkc(fid, approx, fp32, l1acc):
    return cfg(
        "WormholeComputeKernelConfig",
        math_fidelity=fid,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=l1acc,
    )


CK_MLA = wkc("LoFi", True, True, True)
CK_RED = wkc("HiFi4", False, True, True)
CK_SDPA = wkc("HiFi4", False, False, False)
CK_NORM = wkc("HiFi4", False, False, True)  # COMPUTE_KERNEL_CONFIG_HIFI4_NOFP32_ACC
CK_HIFI2 = wkc("HiFi2", True, True, True)  # COMPUTE_KERNEL_CONFIG_HIFI2

records = []
skipped = []


def rec(
    op,
    source,
    phase,
    args,
    kwargs=None,
    outs=None,
    conf="resolved",
    notes="",
    reached=BOTH,
    multi=False,
    ccl=None,
    count=None,
):
    r = {
        "op": op,
        "source": source,
        "reached_from": list(reached),
        "models": [MODEL],
        "phase": phase,
        "mesh": MESH,
        "multi_device": multi,
    }
    if multi:
        r["ccl"] = ccl
    r["args"] = args
    r["kwargs"] = kwargs or {}
    r["outs"] = outs or []
    if count:
        r["count_hint"] = count
    r["confidence"] = conf
    r["notes"] = notes
    records.append(r)


def cclb(axis, dim):
    return {
        "cluster_axis": axis,
        "topology": "Linear",
        "num_links": NUM_LINKS,
        "dim": dim,
        "ring_size": 4 if axis == 0 else 8,
    }


def ag(src, phase, x, out, axis, dim, mem=None, extra=None, reached=BOTH, notes="", count=None, conf="resolved"):
    kw = {"dim": lit(dim), "cluster_axis": lit(axis), "topology": lit("Linear"), "num_links": lit(NUM_LINKS)}
    if mem is not None:
        kw["memory_config"] = M(mem)
    if extra:
        kw.update(extra)
    rec(
        "ttnn.experimental.all_gather_async",
        src,
        phase,
        [x],
        kw,
        [out],
        conf,
        "num_links from runtime CCL.get_max_links (WH galaxy assumed 4); Linear = optimal_topology (USE_TORUS_MODE unset); semaphores omitted. "
        + notes,
        reached,
        True,
        cclb(axis, dim),
        count,
    )


def rs(src, phase, x, out, axis, dim, mem, reached=BOTH, notes="", count=None):
    kw = {
        "dim": lit(dim),
        "cluster_axis": lit(axis),
        "topology": lit("Linear"),
        "num_links": lit(NUM_LINKS),
        "memory_config": M(mem),
    }
    rec(
        "ttnn.experimental.reduce_scatter_minimal_async",
        src,
        phase,
        [x],
        kw,
        [out],
        "resolved",
        "num_links runtime (assumed 4); semaphores omitted. " + notes,
        reached,
        True,
        cclb(axis, dim),
        count,
    )


# ---------------- prefill matmul program config replica ----------------
def prefill_pc(seq_len, k, n, batch=1, grid=(GX, GY)):
    M_t, K_t, N_t = seq_len // 32, k // 32, n // 32
    gx_ = 1
    for x in range(min(grid[0], N_t), 0, -1):
        if N_t % x == 0:
            gx_ = x
            break
    gy_ = 1
    for y in range(min(grid[1], M_t), 0, -1):
        if M_t % y == 0:
            gy_ = y
            break
    in0_block_h = M_t // gy_
    out_block_h = in0_block_h
    out_block_w = N_t // gx_
    per_core_M, per_core_N = in0_block_h, out_block_w
    mx = 256
    bw = K_t
    while bw > 1:
        if K_t % bw == 0 and bw * out_block_w * 2 <= mx:
            break
        bw -= 1
    while bw > 1 and in0_block_h * bw * 2 > mx:
        bw = bw // 2
        if K_t % bw != 0:
            while bw > 1 and K_t % bw != 0:
                bw -= 1
    actual_h = out_block_h
    for ch in range(out_block_h, 0, -1):
        if out_block_h % ch:
            continue
        tot = ch * bw * 2 * 2048 + out_block_w * bw * 2 * 1088 + ch * out_block_w * 4096 + ch * out_block_w * 2048
        if tot <= 1200 * 1024:
            actual_h = ch
            break
    sw = 1
    for s in range(min(out_block_w, 4), 0, -1):
        if out_block_w % s == 0:
            sw = s
            break
    msh = 4 // sw
    shh = 1
    for s in range(min(actual_h, msh), 0, -1):
        if actual_h % s == 0:
            shh = s
            break
    return cfg(
        "MatmulMultiCoreReuseMultiCastProgramConfig",
        compute_with_storage_grid_size=[gx_, gy_],
        in0_block_w=bw,
        out_subblock_h=shh,
        out_subblock_w=sw,
        out_block_h=actual_h,
        out_block_w=out_block_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=(batch == 1),
    )


# ---------------- weights (per device) ----------------
DSH = [[0, 0, 11, 0]]  # 12 WH DRAM banks
W_QKV_A = T([1, 896, 2112], "BFLOAT8_B", "TILE", sh("WIDTH_SHARDED", "DRAM", DSH, [896, 192]))
W_Q_B = T([1, 1536, 3072], "BFLOAT8_B", "TILE", sh("WIDTH_SHARDED", "DRAM", DSH, [1536, 256]))
W_KV_B1 = T([1, 16, 128, 512], "BFLOAT8_B", "TILE", sh("HEIGHT_SHARDED", "DRAM", DSH, [256, 512]))
W_KV_B2 = T([1, 128, 512, 128], "BFLOAT8_B", "TILE", sh("HEIGHT_SHARDED", "DRAM", DSH, [5632, 128]))
W_O = T([1, 16384, 896], "BFLOAT8_B", "TILE", sh("WIDTH_SHARDED", "DRAM", DSH, [16384, 96]))
W_QNORM = T([1, 1, 48, 32], "BFLOAT16", "ROW_MAJOR", DRAM)
W_KVNORM = T([1, 1, 16, 32], "BFLOAT16", "ROW_MAJOR", DRAM)
W_DNORM = T([1, 1, 28, 32], "BFLOAT16", "ROW_MAJOR", DRAM)
W_EMB = T([129280, 224], "BFLOAT16", "ROW_MAJOR", DRAM)
W_LMH = T([1, 1, 16160, 7168], "BFLOAT8_B", "TILE", DRAM)
COS_TAB = T([1, 1, 2048, 64], "BFLOAT16", "TILE", DRAM)
COS_P = T([1, 1, 32, 64], "BFLOAT16", "TILE", DRAM)
TRANS_P = T([1, 1, 32, 32], "BFLOAT16", "TILE", DRAM)

S = 32  # global padded prefill seq len (assumed)
SL = S // 4  # per-row seq after embedding reduce_scatter
H = 896
VOC = 16160

# ===================== PREFILL (per-user, identical shapes for both cases except page table / cache) =====================
PH = "prefill"
tok = T([1, 1, S], "UINT32", "ROW_MAJOR", DRAM)
rec(
    "ttnn.slice",
    RBM + ":404",
    PH,
    [tok, lit([0, 0, 0]), lit([1, 1, S])],
    {},
    [tok],
    "inferred",
    "model_chunk=2048 > S so one chunk; S=32 assumed (prompt padded to multiple of 32)",
    count="per user",
)
# embedding
rec(
    "ttnn.embedding",
    EMB1 + ":177",
    PH,
    [tok],
    {"weight": W_EMB, "memory_config": M(DRAM), "layout": lay("TILE")},
    [T([1, S, 224])],
    "inferred",
    "Embedding2D: weight [vocab, 7168/32] per device (rows x cols sharded hidden); seq%32==0 so no pad",
    count="per user",
)
rec("ttnn.unsqueeze", EMB1 + ":216", PH, [T([1, S, 224]), lit(0)], {}, [T([1, 1, S, 224])], "inferred", "")
rec(
    "ttnn.typecast",
    EMB1 + ":218",
    PH,
    [T([1, 1, S, 224])],
    {"dtype": dt("BFLOAT16")},
    [T([1, 1, S, 224])],
    "inferred",
    "prefill TypecastConfig(bf16) (no-op cast)",
)
ag(
    EMB1 + ":197",
    PH,
    T([1, 1, S, 224]),
    T([1, 1, S, H]),
    0,
    -1,
    None,
    notes="embedding AG over rows: hidden 224->896 per device (TP over cols)",
    conf="inferred",
)
rs(
    EMB2 + ":77",
    PH,
    T([1, 1, S, H]),
    T([1, 1, SL, H]),
    0,
    2,
    DRAM,
    notes="seq split across 4 rows (prefill seq-parallel)",
)
rec(
    "ttnn.multiply",
    EMB2 + ":80",
    PH,
    [T([1, 1, SL, H]), lit(0.25)],
    {},
    [T([1, 1, SL, H])],
    "inferred",
    "x * (1/num_rows)",
)


def dnorm_prefill(src_pre, src_ag, src_post, count):
    x = T([1, 1, SL, H])
    st = T([1, 1, SL, 32])
    pc = cfg("LayerNormDefaultProgramConfig")
    rec(
        "ttnn.rms_norm_pre_all_gather",
        src_pre,
        PH,
        [x],
        {"program_config": pc, "dtype": dt("BFLOAT16"), "compute_kernel_config": CK_NORM},
        [st],
        "inferred",
        "DistributedRMSNorm prefill: DRAM interleaved -> LayerNormDefaultProgramConfig",
        count=count,
    )
    ag(src_ag, PH, st, T([1, 1, SL, 256]), 1, 3, DRAM, notes="norm stats AG", count=count, conf="inferred")
    rec(
        "ttnn.rms_norm_post_all_gather",
        src_post,
        PH,
        [x, T([1, 1, SL, 256])],
        {
            "program_config": pc,
            "epsilon": lit(EPS),
            "weight": W_DNORM,
            "dtype": dt("BFLOAT16"),
            "compute_kernel_config": CK_NORM,
        },
        [x],
        "inferred",
        "weight [1,1,224/8,32] RM (tile-width sticks)",
        count=count,
    )


dnorm_prefill(DRMS + ":188", DRMS + ":202", DRMS + ":219", "x2 per layer x5 layers + final norm, per user")

# MLA2D prefill
ag(
    MLA2 + ":192",
    PH,
    T([1, 1, SL, H]),
    T([1, 1, S, H]),
    0,
    2,
    None,
    notes="seq_ag_prefill: regather full seq per row",
    count="per layer x5, per user",
)
x_full = T([1, 1, S, H])
rec(
    "ttnn.slice",
    MLA1 + ":2056",
    PH,
    [x_full, lit([0, 0, 0, 0]), lit([1, 1, S, H])],
    {},
    [x_full],
    "inferred",
    "mla_chunk=2048 -> single chunk",
    count="per layer",
)
rec(
    "ttnn.slice",
    MLA1 + ":2061; " + MLA1 + ":2064",
    PH,
    [COS_P, lit([0, 0, 0, 0]), lit([1, 1, S, 64])],
    {},
    [COS_P],
    "inferred",
    "cos/sin chunk slice (x2 per layer); cos/sin from RotarySetup.get_rot_mats_table(S) (from_torch, DRAM)",
    count="x2 per layer",
)
pc_qkva = prefill_pc(S, 896, 2112, 1, grid=(6, 6))
rec(
    "ttnn.linear",
    MLA1 + ":2653",
    PH,
    [x_full],
    {"input_tensor_b": W_QKV_A, "memory_config": M(DRAM), "compute_kernel_config": CK_MLA, "program_config": pc_qkva},
    [T([1, 1, S, 2112])],
    "inferred",
    "fused wq_a|wkv_a; program config build_prefill_matmul_program_config with override grid 6x6 (#41501)",
    count="per layer",
)
ag(
    MLA1 + ":2664",
    PH,
    T([1, 1, S, 2112]),
    T([1, 8, S, 2112]),
    1,
    1,
    DRAM,
    notes="AR via AG + fast_reduce_nc",
    count="per layer",
    conf="inferred",
)
rec(
    "ttnn.experimental.fast_reduce_nc",
    MLA1 + ":2667",
    PH,
    [T([1, 8, S, 2112])],
    {"dims": lit([1]), "output": lit(None), "compute_kernel_config": CK_RED},
    [T([1, 1, S, 2112])],
    "inferred",
    "",
    count="per layer",
)
qkv = T([1, 1, S, 2112])
for a, b, src in [(0, 1536, 2670), (1536, 2048, 2671), (2048, 2112, 2677)]:
    o = T([1, 1, S, b - a])
    rec(
        "ttnn.slice",
        MLA1 + ":%d" % src,
        PH,
        [qkv, lit([0, 0, 0, a]), lit([1, 1, S, b])],
        {"output_tensor": o},
        [o],
        "inferred",
        "output_tensor preallocated via allocate_tensor_on_device (DRAM bf16 TILE)",
        count="per layer",
    )
rec(
    "ttnn.rms_norm",
    RMS + ":88",
    PH,
    [T([1, 1, S, 512])],
    {
        "program_config": cfg("LayerNormDefaultProgramConfig"),
        "epsilon": lit(EPS),
        "weight": W_KVNORM,
        "compute_kernel_config": CK_NORM,
    },
    [T([1, 1, S, 512])],
    "inferred",
    "kv_a_layernorm",
    count="per layer",
)
rec(
    "ttnn.experimental.rotary_embedding_llama",
    MLA1 + ":2085",
    PH,
    [T([1, 1, S, 64]), COS_P, COS_P, TRANS_P],
    {"is_decode_mode": lit(False)},
    [T([1, 1, S, 64])],
    "inferred",
    "k rope; trans_matrix = transformation_mat_prefill [1,1,32,32] DRAM",
    count="per layer",
)
rec(
    "ttnn.concat",
    MLA1 + ":2093",
    PH,
    [{"k": "tlist", "v": [T([1, 1, S, 512]), T([1, 1, S, 64])]}],
    {"dim": lit(-1)},
    [T([1, 1, S, 576])],
    "inferred",
    "kvpe",
    count="per layer",
)
rec(
    "ttnn.typecast",
    MLA1 + ":2098",
    PH,
    [T([1, 1, S, 576])],
    {"dtype": dt("BFLOAT8_B")},
    [T([1, 1, S, 576], "BFLOAT8_B")],
    "inferred",
    "cast to kvpe_cache dtype",
    count="per layer",
)
for bpr, reach, nblk in [(32, [T_STRESS], 256), (8, [T_UPR8], 64)]:
    bps = bpr // 8
    pt = T([bps, 64], "INT32", "ROW_MAJOR", DRAM)
    cpt = T([bps, 1], "INT32", "ROW_MAJOR", DRAM)
    cache = T([nblk, 1, 32, 576], "BFLOAT8_B", "TILE", DRAM)
    rec(
        "ttnn.slice",
        MLA1 + ":2103",
        PH,
        [pt, lit([0, 0]), lit([bps, S // 32])],
        {},
        [cpt],
        "inferred",
        "page table per device [batch_per_shard=%d, max_num_blocks/bps=64]; replicated" % bps,
        reach,
        count="per layer",
    )
    rec(
        "ttnn.experimental.paged_fill_cache",
        MLA1 + ":2144",
        PH,
        [cache, T([1, 1, S, 576], "BFLOAT8_B")],
        {"page_table": cpt, "batch_idx": lit(0), "mesh_coords": lit("{MeshCoordinate(row,col)} single target device")},
        [],
        "inferred",
        "non-row-batched prefill; batch_idx = user_id%%%d//... local idx in 0..%d; kvpe_cache per device [max_num_blocks=%d,1,32,576] bf8"
        % (bpr, bps - 1, nblk),
        reach,
        count="per layer",
    )
q_c = T([1, 1, S, 1536])
rec(
    "ttnn.slice",
    MLA1 + ":2157",
    PH,
    [q_c, lit([0, 0, 0, 0]), lit([1, 1, S, 1536])],
    {},
    [q_c],
    "inferred",
    "per-user slice (batch=1)",
    count="per layer",
)
rec(
    "ttnn.slice",
    MLA1 + ":2189",
    PH,
    [T([1, 1, S, 576], "BFLOAT8_B"), lit([0, 0, 0, 0]), lit([1, 1, S, 576])],
    {},
    [T([1, 1, S, 576], "BFLOAT8_B")],
    "inferred",
    "",
    count="per layer",
)
rec(
    "ttnn.rms_norm",
    RMS + ":88",
    PH,
    [q_c],
    {
        "program_config": cfg("LayerNormDefaultProgramConfig"),
        "epsilon": lit(EPS),
        "weight": W_QNORM,
        "compute_kernel_config": CK_NORM,
    },
    [q_c],
    "inferred",
    "q_a_layernorm",
    count="per layer",
)
rec(
    "ttnn.linear",
    MLA1 + ":1636",
    PH,
    [q_c],
    {
        "input_tensor_b": W_Q_B,
        "memory_config": M(DRAM),
        "compute_kernel_config": CK_MLA,
        "program_config": prefill_pc(S, 1536, 3072),
    },
    [T([1, 1, S, 3072])],
    "inferred",
    "wq_b (16 local heads x 192)",
    count="per layer",
)
rec(
    "ttnn.reshape",
    MLA1 + ":1638",
    PH,
    [T([1, 1, S, 3072]), lit([1, S, 16, 192])],
    {},
    [T([1, S, 16, 192])],
    "inferred",
    "",
    count="per layer",
)
rec(
    "ttnn.permute",
    MLA1 + ":1639",
    PH,
    [T([1, S, 16, 192]), lit([0, 2, 1, 3])],
    {},
    [T([1, 16, S, 192])],
    "inferred",
    "",
    count="per layer",
)
rec(
    "ttnn.slice",
    MLA1 + ":1641",
    PH,
    [T([1, 16, S, 192]), lit([0, 0, 0, 0]), lit([1, 16, S, 128])],
    {},
    [T([1, 16, S, 128])],
    "inferred",
    "q_nope",
    count="per layer",
)
rec(
    "ttnn.slice",
    MLA1 + ":1642",
    PH,
    [T([1, 16, S, 192]), lit([0, 0, 0, 128]), lit([1, 16, S, 192])],
    {},
    [T([1, 16, S, 64])],
    "inferred",
    "q_rope",
    count="per layer",
)
rec(
    "ttnn.linear",
    MLA1 + ":1653",
    PH,
    [T([1, 16, S, 128])],
    {
        "input_tensor_b": W_KV_B1,
        "memory_config": M(DRAM),
        "compute_kernel_config": CK_MLA,
        "program_config": prefill_pc(S, 128, 512, batch=24),
    },
    [T([1, 16, S, 512])],
    "inferred",
    "wkv_b1 batched (program config batch=24 padded heads)",
    count="per layer",
)
rec(
    "ttnn.experimental.rotary_embedding_llama",
    MLA1 + ":1657",
    PH,
    [T([1, 16, S, 64]), COS_P, COS_P, TRANS_P],
    {"is_decode_mode": lit(False)},
    [T([1, 16, S, 64])],
    "inferred",
    "q rope",
    count="per layer",
)
rec(
    "ttnn.concat",
    MLA1 + ":1665",
    PH,
    [{"k": "tlist", "v": [T([1, 16, S, 512]), T([1, 16, S, 64])]}],
    {"dim": lit(-1)},
    [T([1, 16, S, 576])],
    "inferred",
    "",
    count="per layer",
)
qk_head = 192
mscale = 0.1 * 1.0 * math.log(40) + 1.0
SCALE = qk_head**-0.5 * mscale * mscale
rec(
    "ttnn.transformer.flash_mla_prefill",
    MLA1 + ":1667",
    PH,
    [T([1, 16, S, 576]), T([1, 1, S, 576], "BFLOAT8_B")],
    {
        "head_dim_v": lit(512),
        "scale": lit(SCALE),
        "program_config": cfg(
            "SDPAProgramConfig",
            compute_with_storage_grid_size=[GX, GY],
            q_chunk_size=128,
            k_chunk_size=64,
            exp_approx_mode=False,
        ),
        "compute_kernel_config": CK_SDPA,
        "memory_config": M(DRAM),
        "attn_mask": lit(None),
        "is_causal": lit(True),
    },
    [T([1, 16, S, 512])],
    "inferred",
    "K_CHUNK_SIZE env default 64; yarn mscale applied to scale",
    count="per layer",
)
rec(
    "ttnn.slice",
    MLA1 + ":1721",
    PH,
    [T([1, 16, S, 512]), lit([0, 0, 0, 0]), lit([1, 16, S, 512])],
    {},
    [T([1, 16, S, 512])],
    "inferred",
    "wkv_b2_chunk=2048 -> single chunk",
    count="per layer",
)
ag(
    MLA1 + ":1726",
    PH,
    T([1, 16, S, 512]),
    T([1, 128, S, 512]),
    1,
    1,
    DRAM,
    notes="gather heads",
    count="per layer",
    conf="inferred",
)
rec(
    "ttnn.linear",
    MLA1 + ":1695",
    PH,
    [T([1, 128, S, 512])],
    {
        "input_tensor_b": W_KV_B2,
        "memory_config": M(DRAM),
        "compute_kernel_config": CK_MLA,
        "program_config": prefill_pc(S, 512, 128, batch=132),
    },
    [T([1, 128, S, 128])],
    "inferred",
    "wkv_b2 batched over all 128 heads (weights replicated)",
    count="per layer",
)
rec(
    "ttnn.permute",
    MLA1 + ":1732",
    PH,
    [T([1, 128, S, 128]), lit([0, 2, 1, 3])],
    {},
    [T([1, S, 128, 128])],
    "inferred",
    "",
    count="per layer",
)
rec(
    "ttnn.reshape",
    MLA1 + ":1741",
    PH,
    [T([1, S, 128, 128]), lit([1, 1, S, 16384])],
    {},
    [T([1, 1, S, 16384])],
    "inferred",
    "",
    count="per layer",
)
rec(
    "ttnn.linear",
    MLA1 + ":1748",
    PH,
    [T([1, 1, S, 16384])],
    {
        "input_tensor_b": W_O,
        "memory_config": M(DRAM),
        "compute_kernel_config": CK_MLA,
        "program_config": prefill_pc(S, 16384, 896),
    },
    [T([1, 1, S, H])],
    "inferred",
    "wo (row-parallel over cols, output hidden/8 per device)",
    count="per layer",
)
rec(
    "ttnn.experimental.slice_write",
    MLA1 + ":1754; " + MLA1 + ":2212",
    PH,
    [T([1, 1, S, H]), T([1, 1, S, H]), lit([0, 0, 0, 0]), lit([1, 1, S, H]), lit([1, 1, 1, 1])],
    {},
    [],
    "inferred",
    "x2 per layer (inner out + outer out, both allocate_tensor_on_device DRAM bf16)",
    count="x2 per layer",
)
rs(MLA2 + ":206", PH, T([1, 1, S, H]), T([1, 1, SL, H]), 0, 2, DRAM, notes="seq_rs_prefill", count="per layer")
rec(
    "ttnn.multiply",
    MLA2 + ":209",
    PH,
    [T([1, 1, SL, H]), lit(0.25)],
    {},
    [T([1, 1, SL, H])],
    "inferred",
    "x_rs * 1/num_rows",
)
rec(
    "ttnn.add",
    DB + ":105; " + DB + ":116",
    PH,
    [T([1, 1, SL, H]), T([1, 1, SL, H])],
    {},
    [T([1, 1, SL, H])],
    "inferred",
    "residual `x += out` (Tensor has no __iadd__ -> ttnn.add); 2nd add uses MLP/MoE prefill output (assumed bf16 DRAM [1,1,8,896])",
    count="x2 per layer",
)
# final norm + lm head (prefill_len given)
rec(
    "ttnn.slice",
    RBM + ":582",
    PH,
    [T([1, 1, SL, H]), lit([0, 0, 0, 0]), lit([1, 1, 1, H])],
    {},
    [T([1, 1, 1, H])],
    "inferred",
    "row_local_idx=(prompt_len-1)%8 (start varies); only target token goes to LM head",
)
ag(
    RBM + ":586",
    PH,
    T([1, 1, 1, H]),
    T([1, 1, 1, 7168]),
    1,
    -1,
    DRAM,
    notes="lm_head all_gather (prefill)",
    conf="inferred",
)
rec(
    "ttnn.linear",
    LMH + ":243",
    PH,
    [T([1, 1, 1, 7168])],
    {"input_tensor_b": W_LMH, "transpose_b": lit(True), "memory_config": M(DRAM), "compute_kernel_config": CK_HIFI2},
    [T([1, 1, 1, VOC])],
    "inferred",
    "LMHead1D prefill: vocab sharded over 8 cols (16160/device), replicated over rows; program config auto",
)
ag(RBM + ":608", PH, T([1, 1, 1, VOC]), T([1, 1, 4, VOC]), 0, 2, DRAM, notes="row gather of target-token logits")
rec(
    "ttnn.slice",
    RBM + ":610",
    PH,
    [T([1, 1, 4, VOC]), lit([0, 0, 0, 0]), lit([1, 1, 1, VOC])],
    {},
    [T([1, 1, 1, VOC])],
    "inferred",
    "target_row = (prompt_len-1)//8",
)
rec(
    "ttnn.concat",
    RBM + ":434",
    PH,
    [{"k": "tlist", "v": [T([1, 1, 1, VOC])]}],
    {"dim": lit(2)},
    [T([1, 1, 1, VOC])],
    "inferred",
    "single-chunk concat",
)
for bpr, reach in [(32, [T_STRESS]), (8, [T_UPR8])]:
    rec(
        "ttnn.repeat",
        GEN + ":2886",
        PH,
        [T([1, 1, 1, VOC]), lit([1, 1, bpr, 1])],
        {},
        [T([1, 1, bpr, VOC])],
        "inferred",
        "expand prefill logit to batch_size_per_row for device sampling",
        reach,
    )

# ===================== DECODE =====================
PD = "decode"
WGRID = [[0, 0, 3, 6]]  # CoreGrid(x=4,y=7)


def decode_case(B, reach, nblk):
    bps = B // 8  # users per device for attention (DP over cols)
    Bg = B * 4  # global batch tokens
    ch = "per decode step"
    cl = "per layer x5 per decode step"
    tokd = T([1, 1, Bg], "UINT32", "ROW_MAJOR", DRAM)
    rec(
        "ttnn.embedding",
        EMB1 + ":177",
        PD,
        [tokd],
        {"weight": W_EMB, "memory_config": M(L1), "layout": lay("TILE")},
        [T([1, Bg, 224], mem=L1)],
        "inferred",
        "decode tokens [1,1,%d] replicated" % Bg,
        reach,
        count=ch,
    )
    rec(
        "ttnn.unsqueeze",
        EMB1 + ":216",
        PD,
        [T([1, Bg, 224], mem=L1), lit(0)],
        {},
        [T([1, 1, Bg, 224], mem=L1)],
        "inferred",
        "",
        reach,
        count=ch,
    )
    rec(
        "ttnn.typecast",
        EMB1 + ":218",
        PD,
        [T([1, 1, Bg, 224], mem=L1)],
        {"dtype": dt("FLOAT32")},
        [T([1, 1, Bg, 224], "FLOAT32", mem=L1)],
        "inferred",
        "decode residual stream is fp32",
        reach,
        count=ch,
    )
    ag(
        EMB1 + ":197",
        PD,
        T([1, 1, Bg, 224], "FLOAT32", mem=L1),
        T([1, 1, Bg, H], "FLOAT32", mem=L1),
        0,
        -1,
        L1,
        reached=reach,
        count=ch,
        conf="inferred",
    )
    rs(
        EMB2 + ":77",
        PD,
        T([1, 1, Bg, H], "FLOAT32", mem=L1),
        T([1, 1, B, H], "FLOAT32", mem=L1),
        0,
        2,
        L1,
        reach,
        "batch split over rows",
        ch,
    )
    rec(
        "ttnn.multiply",
        EMB2 + ":80",
        PD,
        [T([1, 1, B, H], "FLOAT32", mem=L1), lit(0.25)],
        {},
        [T([1, 1, B, H], "FLOAT32", mem=L1)],
        "inferred",
        "",
        reach,
        count=ch,
    )

    # rope for decode
    ri = T([1, B], "UINT32", "ROW_MAJOR", DRAM)
    bgrid = grid_rw(B)
    rec(
        "ttnn.embedding",
        ROPE + ":288; " + ROPE + ":289",
        PD,
        [ri, COS_TAB],
        {"layout": lay("TILE")},
        [T([1, B, 64])],
        "inferred",
        "cos/sin lookup (x2); rot_idxs [1,%d] row-sharded (positions [%d] padded to tile)" % (B, Bg),
        reach,
        count="x2 " + ch,
    )
    rec(
        "ttnn.unsqueeze_to_4D",
        ROPE + ":291; " + ROPE + ":292",
        PD,
        [T([1, B, 64])],
        {},
        [T([1, 1, B, 64])],
        "inferred",
        "",
        reach,
        count="x2 " + ch,
    )
    rec(
        "ttnn.transpose",
        ROPE + ":294; " + ROPE + ":295",
        PD,
        [T([1, 1, B, 64]), lit(1), lit(2)],
        {},
        [T([1, B, 1, 64])],
        "inferred",
        "",
        reach,
        count="x2 " + ch,
    )
    if B % 32:
        rec(
            "ttnn.Tensor.__getitem__",
            ROPE + ":298; " + ROPE + ":299",
            PD,
            [
                T([1, B, 1, 64]),
                {"k": "slices", "v": [[None, None, None], [None, B, None], [None, None, None], [None, None, None]]},
            ],
            {},
            [T([1, B, 1, 64])],
            "inferred",
            "batch_size_per_row %% 32 != 0",
            reach,
            count="x2 " + ch,
        )
    rope_mem = sh("HEIGHT_SHARDED", "L1", bgrid, [32, 64])
    rec(
        "ttnn.to_memory_config",
        ROPE + ":309; " + ROPE + ":310",
        PD,
        [T([1, B, 1, 64]), M(rope_mem)],
        {},
        [T([1, B, 1, 64], mem=rope_mem)],
        "inferred",
        "batch_grid = num_cores_to_corerangeset(find_largest_divisor(%d, 70), 7x10, row_wise)" % B,
        reach,
        count="x2 " + ch,
    )
    cos_d = T([1, B, 1, 64], mem=rope_mem)
    trans_d = T([1, 1, 32 * B, 32], mem=sh("HEIGHT_SHARDED", "L1", bgrid, [32, 32]))

    # decoder block glue
    xres = T([1, 1, B, H], "FLOAT32", mem=L1)
    nmem = sh("WIDTH_SHARDED", "L1", WGRID, [32, 32])
    xn = T([1, 1, B, H], "FLOAT32", mem=nmem)
    rec(
        "ttnn.to_memory_config",
        DB + ":131; " + DB + ":146; " + RBM + ":358",
        PD,
        [xres],
        {"memory_config": M(nmem)},
        [xn],
        "inferred",
        "mla_norm_reshard / mlp_norm_reshard / final norm_reshard (DistributedRMSNorm decode input mem: WIDTH 4x7 cores [32,32])",
        reach,
        count="x2 per layer + 1, per step",
    )
    pcs = cfg(
        "LayerNormShardedMultiCoreProgramConfig",
        compute_with_storage_grid_size=[4, 7],
        subblock_w=1,
        block_h=1,
        block_w=1,
        inplace=False,
    )
    st = T([1, 1, B, 32], mem=nmem)
    rec(
        "ttnn.rms_norm_pre_all_gather",
        DRMS + ":188",
        PD,
        [xn],
        {"program_config": pcs, "dtype": dt("BFLOAT16"), "compute_kernel_config": CK_NORM},
        [T([1, 1, B, 32])],
        "inferred",
        "stats output mem not derivable statically",
        reach,
        count="x2 per layer + 1, per step",
    )
    stmem = sh("WIDTH_SHARDED", "L1", [[0, 0, 0, 0]], [32, 256])
    ag(
        DRMS + ":202",
        PD,
        T([1, 1, B, 32]),
        T([1, 1, B, 256], mem=stmem),
        1,
        3,
        stmem,
        reached=reach,
        count="x2 per layer + 1, per step",
        conf="inferred",
    )
    xnb = T([1, 1, B, H], mem=nmem)
    rec(
        "ttnn.rms_norm_post_all_gather",
        DRMS + ":219",
        PD,
        [xn, T([1, 1, B, 256], mem=stmem)],
        {
            "program_config": pcs,
            "epsilon": lit(EPS),
            "weight": W_DNORM,
            "dtype": dt("BFLOAT16"),
            "compute_kernel_config": CK_NORM,
        },
        [xnb],
        "inferred",
        "",
        reach,
        count="x2 per layer + 1, per step",
    )
    rec(
        "ttnn.to_memory_config",
        DB + ":137",
        PD,
        [xnb],
        {"memory_config": M(nmem)},
        [xnb],
        "inferred",
        "mla_reshard: MLA input_memory_config == same WIDTH 4x7 [32,32] spec (effectively no-op)",
        reach,
        count=cl,
    )

    # ---- MLA decode ----
    in0 = sh("WIDTH_SHARDED", "L1", [[0, 0, 6, 0]], [32, 128])
    rec(
        "ttnn.to_memory_config",
        MLA1 + ":2246",
        PD,
        [xnb],
        {"memory_config": M(in0)},
        [T([1, 1, B, H], mem=in0)],
        "inferred",
        "wq_kv_a in0 WIDTH 7x1 cores",
        reach,
        count=cl,
    )
    rec(
        "ttnn.linear",
        MLA1 + ":2250",
        PD,
        [T([1, 1, B, H], mem=in0)],
        {
            "input_tensor_b": W_QKV_A,
            "memory_config": M(L1W),
            "compute_kernel_config": CK_MLA,
            "program_config": cfg(
                "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                in0_block_w=4,
                per_core_M=1,
                per_core_N=9,
                fused_activation=None,
            ),
        },
        [T([1, 1, B, 2112], mem=L1W)],
        "inferred",
        "fused wq_a|wkv_a DRAM-sharded",
        reach,
        count=cl,
    )
    ag(
        MLA1 + ":2254",
        PD,
        T([1, 1, B, 2112], mem=L1W),
        T([1, 8, B, 2112], mem=L1),
        1,
        1,
        L1,
        {"num_workers_per_link": lit(1)},
        reach,
        count=cl,
        conf="inferred",
    )
    rec(
        "ttnn.experimental.fast_reduce_nc",
        MLA1 + ":2257",
        PD,
        [T([1, 8, B, 2112], mem=L1)],
        {"dims": lit([1]), "output": lit(None), "compute_kernel_config": CK_RED, "memory_config": M(L1)},
        [T([1, 1, B, 2112], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    qmem = sh("WIDTH_SHARDED", "L1", [[0, 0, 3, 3]], [32, 96])
    kvnmem = sh("WIDTH_SHARDED", "L1", [[5, 0, 6, 7]], [32, 32])
    qkv = T([1, 1, B, 2112], mem=L1)
    rec(
        "ttnn.slice",
        MLA1 + ":2263",
        PD,
        [qkv, lit([0, 0, 0, 0]), lit([1, 1, B, 1536])],
        {"memory_config": M(qmem)},
        [T([1, 1, B, 1536], mem=qmem)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.slice",
        MLA1 + ":2264",
        PD,
        [qkv, lit([0, 0, 0, 1536]), lit([1, 1, B, 2048])],
        {"memory_config": M(kvnmem)},
        [T([1, 1, B, 512], mem=kvnmem)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.slice",
        MLA1 + ":2267",
        PD,
        [qkv, lit([0, 0, 0, 2048]), lit([1, 1, B, 2112])],
        {"memory_config": M(L1)},
        [T([1, 1, B, 64], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.rms_norm",
        RMS + ":88",
        PD,
        [T([1, 1, B, 1536], mem=qmem)],
        {
            "program_config": cfg(
                "LayerNormShardedMultiCoreProgramConfig",
                compute_with_storage_grid_size=[4, 4],
                subblock_w=1,
                block_h=1,
                block_w=3,
                inplace=False,
            ),
            "epsilon": lit(EPS),
            "weight": W_QNORM,
            "compute_kernel_config": CK_NORM,
        },
        [T([1, 1, B, 1536], mem=qmem)],
        "inferred",
        "q_norm",
        reach,
        count=cl,
    )
    rec(
        "ttnn.rms_norm",
        RMS + ":88",
        PD,
        [T([1, 1, B, 512], mem=kvnmem)],
        {
            "program_config": cfg(
                "LayerNormShardedMultiCoreProgramConfig",
                compute_with_storage_grid_size=[2, 8],
                subblock_w=1,
                block_h=1,
                block_w=1,
                inplace=False,
            ),
            "epsilon": lit(EPS),
            "weight": W_KVNORM,
            "compute_kernel_config": CK_NORM,
        },
        [T([1, 1, B, 512], mem=kvnmem)],
        "inferred",
        "kv_norm",
        reach,
        count=cl,
    )
    rec(
        "ttnn.transpose",
        MLA1 + ":2293",
        PD,
        [T([1, 1, B, 64], mem=L1), lit(1), lit(2)],
        {"memory_config": M(rope_mem)},
        [T([1, B, 1, 64], mem=rope_mem)],
        "inferred",
        "kv_rope_reshard HEIGHT [32,64] on %d cores" % B,
        reach,
        count=cl,
    )
    rec(
        "ttnn.experimental.rotary_embedding_llama",
        MLA1 + ":2296",
        PD,
        [T([1, B, 1, 64], mem=rope_mem), cos_d, cos_d, trans_d],
        {"is_decode_mode": lit(True)},
        [T([1, B, 1, 64], mem=rope_mem)],
        "inferred",
        "k rope decode; trans_mat [1,1,32*%d,32] HEIGHT [32,32]" % B,
        reach,
        count=cl,
    )
    rec(
        "ttnn.transpose",
        MLA1 + ":2304",
        PD,
        [T([1, B, 1, 64], mem=rope_mem), lit(1), lit(2)],
        {"memory_config": M(L1)},
        [T([1, 1, B, 64], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.to_memory_config",
        MLA1 + ":2308",
        PD,
        [T([1, 1, B, 512], mem=kvnmem)],
        {"memory_config": M(L1)},
        [T([1, 1, B, 512], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.concat",
        MLA1 + ":2310",
        PD,
        [{"k": "tlist", "v": [T([1, 1, B, 512], mem=L1), T([1, 1, B, 64], mem=L1)]}],
        {"dim": lit(-1), "memory_config": M(L1)},
        [T([1, 1, B, 576], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.transpose",
        MLA1 + ":2312",
        PD,
        [T([1, 1, B, 576], mem=L1), lit(1), lit(2)],
        {},
        [T([1, B, 1, 576], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    kvpe_mem = sh("HEIGHT_SHARDED", "L1", grid_rw(bps), [32, 576])
    rec(
        "ttnn.mesh_partition",
        MLA1 + ":2314",
        PD,
        [T([1, B, 1, 576], mem=L1)],
        {"dim": lit(1), "cluster_axis": lit(1), "memory_config": M(kvpe_mem)},
        [T([1, bps, 1, 576], mem=kvpe_mem)],
        "inferred",
        "split row batch across 8 cols (DP for attention)",
        reach,
        True,
        {"cluster_axis": 1, "topology": "Linear", "num_links": None, "dim": 1, "ring_size": 8},
        cl,
    )
    cache = T([nblk, 1, 32, 576], "BFLOAT8_B", "TILE", DRAM)
    pos = T([bps], "INT32", "ROW_MAJOR", DRAM)
    pt = T([bps, 64], "INT32", "ROW_MAJOR", DRAM)
    rec(
        "ttnn.experimental.paged_update_cache",
        MLA1 + ":2354",
        PD,
        [cache, T([1, bps, 1, 576], mem=kvpe_mem)],
        {"update_idxs_tensor": pos, "page_table": pt, "mesh_coords": lit("all 32 mesh coords")},
        [],
        "inferred",
        "alias mask all-False (distinct base page-table rows) -> single update; positions from_torch ShardTensorToMesh(dim0) [%d]->[%d]/device int32 RM"
        % (Bg, bps),
        reach,
        count=cl,
    )
    # q path
    qin = T([1, 1, B, 1536], mem=qmem)
    if B < 32:
        rec(
            "ttnn.pad",
            MLA1 + ":2437",
            PD,
            [qin],
            {"padding": lit([[0, 0], [0, 0], [0, 32 - B], [0, 0]]), "value": lit(0.0)},
            [T([1, 1, 32, 1536], mem=qmem)],
            "inferred",
            "bsz<32 -> pad to tile (output mem assumed = input)",
            reach,
            count=cl,
        )
        qin = T([1, 1, 32, 1536], mem=qmem)
    qbm = sh("WIDTH_SHARDED", "L1", [[0, 0, 1, 7]], [32, 96])
    rec(
        "ttnn.to_memory_config",
        MLA1 + ":2446",
        PD,
        [qin],
        {"memory_config": M(qbm)},
        [T([1, 1, 32, 1536], mem=qbm)],
        "inferred",
        "wq_b in0 WIDTH 2x8 cores",
        reach,
        count=cl,
    )
    rec(
        "ttnn.linear",
        MLA1 + ":2448",
        PD,
        [T([1, 1, 32, 1536], mem=qbm)],
        {
            "input_tensor_b": W_Q_B,
            "memory_config": M(L1W),
            "compute_kernel_config": CK_MLA,
            "program_config": cfg(
                "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                in0_block_w=3,
                per_core_M=1,
                per_core_N=6,
                fused_activation=None,
            ),
        },
        [T([1, 1, 32, 3072], mem=L1W)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    umem = sh("HEIGHT_SHARDED", "L1", [[0, 0, 3, 7]], [1, 3072])
    rec(
        "ttnn.untilize",
        MLA1 + ":2451",
        PD,
        [T([1, 1, 32, 3072], mem=L1W)],
        {"memory_config": M(umem)},
        [T([1, 1, 32, 3072], layout="ROW_MAJOR", mem=umem)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.experimental.view",
        MLA1 + ":2463",
        PD,
        [T([1, 1, 32, 3072], layout="ROW_MAJOR", mem=umem), lit([1, 32, 16, 192])],
        {},
        [T([1, 32, 16, 192], layout="ROW_MAJOR", mem=umem)],
        "inferred",
        "padded_bsz=32",
        reach,
        count=cl,
    )
    rec(
        "ttnn.to_memory_config",
        MLA1 + ":2464",
        PD,
        [T([1, 32, 16, 192], layout="ROW_MAJOR", mem=umem)],
        {"memory_config": M(L1)},
        [T([1, 32, 16, 192], layout="ROW_MAJOR", mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.tilize_with_zero_padding",
        MLA1 + ":2465",
        PD,
        [T([1, 32, 16, 192], layout="ROW_MAJOR", mem=L1)],
        {},
        [T([1, 32, 16, 192], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    qq = T([1, 32, 16, 192], mem=L1)
    rec(
        "ttnn.slice",
        MLA1 + ":2468",
        PD,
        [qq, lit([0, 0, 0, 0]), lit([1, B, 16, 128])],
        {},
        [T([1, B, 16, 128], mem=L1)],
        "inferred",
        "q_nope",
        reach,
        count=cl,
    )
    qrm = sh("HEIGHT_SHARDED", "L1", grid_rw(B), [32, 64])
    rec(
        "ttnn.slice",
        MLA1 + ":2470",
        PD,
        [qq, lit([0, 0, 0, 128]), lit([1, B, 16, 192])],
        {"memory_config": M(qrm)},
        [T([1, B, 16, 64], mem=qrm)],
        "inferred",
        "q_rope_slice HEIGHT [32,64] on batch_size_per_row cores",
        reach,
        count=cl,
    )
    b1in = sh("HEIGHT_SHARDED", "L1", None, [64, 128])
    rec(
        "ttnn.transpose",
        MLA1 + ":2477",
        PD,
        [T([1, B, 16, 128], mem=L1), lit(1), lit(2)],
        {"memory_config": M(b1in)},
        [T([1, 16, B, 128], mem=b1in)],
        "inferred",
        "shard grid = 12 single cores from get_optimal_dram_bank_to_logical_worker_assignment(NOC_0) (not statically known -> grid null)",
        reach,
        count=cl,
    )
    b1out = sh("HEIGHT_SHARDED", "L1", None, [64, 512])
    rec(
        "ttnn.linear",
        MLA1 + ":2481",
        PD,
        [T([1, 16, B, 128], mem=b1in)],
        {
            "input_tensor_b": W_KV_B1,
            "memory_config": M(b1out),
            "compute_kernel_config": CK_MLA,
            "program_config": cfg(
                "MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig",
                in0_block_w=4,
                per_core_M=1,
                per_core_N=16,
                fused_activation=None,
            ),
        },
        [T([1, 16, B, 512], mem=b1out)],
        "inferred",
        "wkv_b1 batched DRAM-sharded (16 heads padded to 24 in shard layout); grid = optimal DRAM workers",
        reach,
        count=cl,
    )
    rec(
        "ttnn.transpose",
        MLA1 + ":2482",
        PD,
        [T([1, 16, B, 512], mem=b1out), lit(1), lit(2)],
        {"memory_config": M(L1)},
        [T([1, B, 16, 512], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.experimental.rotary_embedding_llama",
        MLA1 + ":2489",
        PD,
        [T([1, B, 16, 64], mem=qrm), cos_d, cos_d, trans_d],
        {"is_decode_mode": lit(True)},
        [T([1, B, 16, 64], mem=qrm)],
        "inferred",
        "q rope decode",
        reach,
        count=cl,
    )
    rec(
        "ttnn.to_memory_config",
        MLA1 + ":2497",
        PD,
        [T([1, B, 16, 64], mem=qrm)],
        {"memory_config": M(L1)},
        [T([1, B, 16, 64], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.concat",
        MLA1 + ":2502",
        PD,
        [{"k": "tlist", "v": [T([1, B, 16, 512], mem=L1), T([1, B, 16, 64], mem=L1)]}],
        {"dim": lit(-1), "memory_config": M(L1)},
        [T([1, B, 16, 576], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    qncores = min(bps * 128, GX * GY)
    bh = int(math.ceil(((bps * 128) // qncores) / 32.0) * 32)
    fqm = sh("HEIGHT_SHARDED", "L1", grid_rw(qncores), [bh, 576])
    rec(
        "ttnn.experimental.all_to_all_async_generic",
        MLA1 + ":2511",
        PD,
        [T([1, B, 16, 576], mem=L1)],
        {
            "in_dim": lit(2),
            "out_dim": lit(1),
            "cluster_axis": lit(1),
            "topology": lit("Linear"),
            "num_links": lit(4),
            "memory_config": M(fqm),
        },
        [T([1, bps, 128, 576], mem=fqm)],
        "inferred",
        "heads gathered / batch scattered across cols; num_links=4 config default",
        reach,
        True,
        {"cluster_axis": 1, "topology": "Linear", "num_links": 4, "dim": 1, "ring_size": 8},
        cl,
    )
    fom = sh("HEIGHT_SHARDED", "L1", grid_rw(qncores), [bh, 512])
    rec(
        "ttnn.transformer.paged_flash_multi_latent_attention_decode",
        MLA1 + ":2525",
        PD,
        [T([1, bps, 128, 576], mem=fqm), cache],
        {
            "page_table_tensor": pt,
            "cur_pos_tensor": pos,
            "head_dim_v": lit(512),
            "scale": lit(SCALE),
            "program_config": cfg(
                "SDPAProgramConfig",
                compute_with_storage_grid_size=[GX, GY],
                q_chunk_size=0,
                k_chunk_size=64,
                exp_approx_mode=False,
            ),
            "compute_kernel_config": CK_SDPA,
            "memory_config": M(fom),
        },
        [T([1, bps, 128, 512], mem=fom)],
        "inferred",
        "q_num_cores=min(bps*128, 70)",
        reach,
        count=cl,
    )
    b2in = sh("HEIGHT_SHARDED", "L1", None, [352, 512])
    rec(
        "ttnn.transpose",
        MLA1 + ":2539",
        PD,
        [T([1, bps, 128, 512], mem=fom), lit(1), lit(2)],
        {"memory_config": M(b2in)},
        [T([1, 128, bps, 512], mem=b2in)],
        "inferred",
        "wkv_b2 in0 HEIGHT [352,512] on 12 optimal DRAM worker cores (grid null)",
        reach,
        count=cl,
    )
    b2out = sh("HEIGHT_SHARDED", "L1", None, [352, 128])
    rec(
        "ttnn.linear",
        MLA1 + ":2542",
        PD,
        [T([1, 128, bps, 512], mem=b2in)],
        {
            "input_tensor_b": W_KV_B2,
            "memory_config": M(b2out),
            "compute_kernel_config": CK_MLA,
            "program_config": cfg(
                "MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig",
                in0_block_w=16,
                per_core_M=1,
                per_core_N=4,
                fused_activation=None,
            ),
            "output_tile": lit([32, 32]),
        },
        [T([1, 128, bps, 128], mem=b2out)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    tm = sh("HEIGHT_SHARDED", "L1", [[0, 0, 1, 1]], [128, 128])
    rec(
        "ttnn.transpose",
        MLA1 + ":2548",
        PD,
        [T([1, 128, bps, 128], mem=b2out), lit(1), lit(2)],
        {"memory_config": M(tm)},
        [T([1, bps, 128, 128], mem=tm)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.untilize",
        MLA1 + ":2577",
        PD,
        [T([1, bps, 128, 128], mem=tm)],
        {},
        [T([1, bps, 128, 128], layout="ROW_MAJOR", mem=tm)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.experimental.view",
        MLA1 + ":2578",
        PD,
        [T([1, bps, 128, 128], layout="ROW_MAJOR", mem=tm), lit([1, 1, bps, 16384])],
        {},
        [T([1, 1, bps, 16384], layout="ROW_MAJOR", mem=tm)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.to_memory_config",
        MLA1 + ":2580",
        PD,
        [T([1, 1, bps, 16384], layout="ROW_MAJOR", mem=tm)],
        {"memory_config": M(L1)},
        [T([1, 1, bps, 16384], layout="ROW_MAJOR", mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    ag(
        MLA1 + ":2581",
        PD,
        T([1, 1, bps, 16384], layout="ROW_MAJOR", mem=L1),
        T([1, 1, B, 16384], layout="ROW_MAJOR", mem=L1),
        1,
        2,
        L1,
        {"use_broadcast": lit(True)},
        reach,
        "wo_ag_decode (ROW_MAJOR input)",
        cl,
        "inferred",
    )
    rec(
        "ttnn.tilize_with_zero_padding",
        MLA1 + ":2583",
        PD,
        [T([1, 1, B, 16384], layout="ROW_MAJOR", mem=L1)],
        {},
        [T([1, 1, B, 16384], mem=L1)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    wom = sh("WIDTH_SHARDED", "L1", [[0, 0, 1, 7]], [32, 1024])
    rec(
        "ttnn.to_memory_config",
        MLA1 + ":2598",
        PD,
        [T([1, 1, B, 16384], mem=L1)],
        {"memory_config": M(wom)},
        [T([1, 1, B, 16384], mem=wom)],
        "inferred",
        "",
        reach,
        count=cl,
    )
    rec(
        "ttnn.linear",
        MLA1 + ":2599",
        PD,
        [T([1, 1, B, 16384], mem=wom)],
        {
            "input_tensor_b": W_O,
            "memory_config": M(L1W),
            "compute_kernel_config": CK_MLA,
            "program_config": cfg(
                "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                in0_block_w=16,
                per_core_M=1,
                per_core_N=3,
                fused_activation=None,
            ),
        },
        [T([1, 1, B, H], mem=L1W)],
        "inferred",
        "wo; output N padded 896->1152 in shard layout",
        reach,
        count=cl,
    )
    rec(
        "ttnn.add",
        DB + ":142",
        PD,
        [xres, T([1, 1, B, H], mem=L1W)],
        {},
        [xres],
        "inferred",
        "residual x += mla_out (fp32 + bf16)",
        reach,
        count=cl,
    )
    # mlp boundary reshard
    mlpm = sh("WIDTH_SHARDED", "L1", grid_rw(56), [32, 128])
    rec(
        "ttnn.to_memory_config",
        DB + ":152",
        PD,
        [xnb],
        {"memory_config": M(mlpm)},
        [T([1, 1, B, H], mem=mlpm)],
        "inferred",
        "mlp_reshard = MLP/SharedExpert decode input_memory_config computed for width 7168 on 56 cores (shard [32,128]); applied to 896-wide tensor (only 7 shards populated) -- sibling to confirm",
        reach,
        count=cl,
    )
    mlpout = sh("WIDTH_SHARDED", "L1", grid_rw(28), [32, 32])
    rec(
        "ttnn.add",
        DB + ":157",
        PD,
        [xres, T([1, 1, B, H], mem=mlpout)],
        {},
        [xres],
        "inferred",
        "residual x += mlp_out; mlp_out spec = dense MLP output_memory_config (WIDTH 28 cores [32,32]); MoE layers' output spec owned by sibling (assumed same)",
        reach,
        count=cl,
    )

    # final: norm (covered above, +1) then lm head
    ag(
        RBM + ":363",
        PD,
        xnb,
        T([1, 1, B, 7168], mem=L1),
        1,
        -1,
        L1,
        reached=reach,
        notes="lm_head all_gather",
        count=ch,
        conf="inferred",
    )
    pcl = cfg(
        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
        compute_with_storage_grid_size=[GX, GY],
        in0_block_w=32,
        out_subblock_h=1,
        out_subblock_w=4,
        per_core_M=1,
        per_core_N=8,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )
    rec(
        "ttnn.linear",
        LMH + ":201",
        PD,
        [T([1, 1, B, 7168], mem=L1)],
        {
            "input_tensor_b": W_LMH,
            "transpose_b": lit(True),
            "memory_config": M(L1),
            "compute_kernel_config": CK_HIFI2,
            "program_config": pcl,
        },
        [T([1, 1, B, VOC], mem=L1)],
        "inferred",
        "N_tiles=505 over 70 cores -> per_core_N=8",
        reach,
        count=ch,
    )


decode_case(32, [T_STRESS], 256)
decode_case(8, [T_UPR8], 64)

# ===================== SAMPLING =====================
PS = "sampling"


def sampling(mem, reach, label):
    x = T([1, 1, 32, VOC], mem=mem)
    xp = T([1, 1, 32, 16384], mem=mem)
    rec(
        "ttnn.pad",
        SMP + ":1338",
        PS,
        [x, lit([[0, 0], [0, 0], [0, 0], [0, 16384 - VOC]])],
        {"value": lit(-sys.float_info.max), "sub_core_grids": lit(None)},
        [xp],
        "inferred",
        label + ": pad_logits_to_power_of_2; sampling_dp=4, all-gather axis 1, max_batch_size 32 (rounded up)",
        reach,
    )
    tv = T([1, 1, 32, 32], mem=mem)
    ti = T([1, 1, 32, 32], "UINT16", mem=mem)
    rec(
        "ttnn.topk",
        SMP + ":1355",
        PS,
        [xp],
        {"k": lit(32), "dim": lit(-1), "sub_core_grids": lit(None), "stable": lit(False)},
        [tv, ti],
        "inferred",
        label + ": index dtype UINT16 assumed (width<65536)",
        reach,
    )
    for t, o, ln in [(tv, T([1, 1, 32, 256]), 1371), (ti, T([1, 1, 32, 256], "UINT16"), 1397)]:
        rec(
            "ttnn.all_gather",
            SMP + ":835 (via :%d)" % ln,
            PS,
            [t],
            {"dim": lit(3), "memory_config": M(DRAM), "cluster_axis": lit(1)},
            [o],
            "inferred",
            label + ": CCL (deepseek CCL has no line_all_gather) -> ttnn.all_gather",
            reach,
            True,
            {"cluster_axis": 1, "topology": None, "num_links": None, "dim": 3, "ring_size": 8},
        )


sampling(L1, [T_STRESS, T_UPR8], "decode logits (L1)")
sampling(DRAM, [T_STRESS, T_UPR8], "prefill logits (DRAM)")
V = T([1, 1, 32, 256])
I16 = T([1, 1, 32, 256], "UINT16")
I32 = T([1, 1, 32, 256], "INT32")
U32 = T([1, 1, 32, 256], "UINT32")
rec(
    "ttnn.typecast",
    SMP + ":1421",
    PS,
    [I16],
    {"dtype": dt("INT32"), "sub_core_grids": lit(None)},
    [I32],
    "inferred",
    "",
)
rec(
    "ttnn.add",
    SMP + ":1434",
    PS,
    [I32, I32],
    {"dtype": dt("UINT32"), "memory_config": M(DRAM)},
    [U32],
    "inferred",
    "tt_indices_device_offsets [1,1,32,256] int32 + gathered idx",
)
rec("ttnn.to_memory_config", SMP + ":1443", PS, [U32, M(DRAM)], {}, [U32], "inferred", "no-op DRAM->DRAM")
rec(
    "ttnn.untilize",
    SMP + ":1446",
    PS,
    [U32],
    {"use_multicore": lit(True), "sub_core_grids": lit(None)},
    [T([1, 1, 32, 256], "UINT32", "ROW_MAJOR")],
    "inferred",
    "",
)
c1 = T([1, 1, 32, 1])
c1i = T([1, 1, 32, 1], "INT32")
NG = {"sub_core_grids": lit(None)}
rec("ttnn.max", SMP + ":999", PS, [V], {"dim": lit(3), "keepdim": lit(True), **NG}, [c1], "inferred", "tiebreak")
rec("ttnn.eq", SMP + ":1000", PS, [V, c1], NG, [V], "inferred", "tiebreak")
rec("ttnn.lt", SMP + ":1001", PS, [V, c1], NG, [V], "inferred", "tiebreak")
rec("ttnn.abs", SMP + ":1004", PS, [c1], NG, [c1], "inferred", "tiebreak")
rec("ttnn.multiply", SMP + ":1006", PS, [c1, lit(2**-6)], NG, [c1], "inferred", "tiebreak")
rec("ttnn.add", SMP + ":1008", PS, [c1, lit(1e-30)], NG, [c1], "inferred", "tiebreak")
rec("ttnn.typecast", SMP + ":1024", PS, [U32, dt("INT32")], NG, [I32], "inferred", "tiebreak")
rec("ttnn.multiply", SMP + ":1025", PS, [V, lit(2**24)], NG, [V], "inferred", "tiebreak")
rec("ttnn.typecast", SMP + ":1027", PS, [V, dt("INT32")], NG, [I32], "inferred", "tiebreak")
rec("ttnn.add", SMP + ":1029", PS, [I32, I32], NG, [I32], "inferred", "tiebreak")
rec(
    "ttnn.min",
    SMP + ":1031",
    PS,
    [I32],
    {"dim": lit(3), "keepdim": lit(True), **NG},
    [c1i],
    "inferred",
    "tiebreak (int32 SFPU reduce)",
)
rec("ttnn.eq", SMP + ":1034", PS, [I32, c1i], NG, [I32], "inferred", "tiebreak")
rec("ttnn.typecast", SMP + ":1037", PS, [I32, dt("BFLOAT16")], NG, [V], "inferred", "tiebreak")
rec("ttnn.multiply", SMP + ":1039", PS, [V, V], NG, [V], "inferred", "tiebreak")
rec(
    "ttnn.multiply",
    SMP + ":1044",
    PS,
    [V, c1],
    NG,
    [V],
    "inferred",
    "tiebreak; _greedy_col [1,1,32,1] bf16 TILE (row-sharded)",
)
rec("ttnn.multiply", SMP + ":1046", PS, [V, c1], NG, [V], "inferred", "tiebreak boost*delta")
rec("ttnn.add", SMP + ":1050", PS, [V, V], NG, [V], "inferred", "tiebreak")
rec(
    "ttnn.manual_seed",
    SMP + ":1465",
    PS,
    [],
    {"seeds": T([32], "UINT32", "ROW_MAJOR"), "user_ids": T([32], "UINT32", "ROW_MAJOR"), "sub_core_grids": lit(None)},
    [],
    "inferred",
    "seeds [128] sharded over rows -> [32]/device",
)
rec(
    "ttnn.sampling",
    SMP + ":1470",
    PS,
    [V, T([1, 1, 32, 256], "UINT32", "ROW_MAJOR")],
    {
        "k": T([32], "UINT32", "ROW_MAJOR"),
        "p": T([32], "BFLOAT16", "ROW_MAJOR"),
        "temp": T([32], "BFLOAT16", "ROW_MAJOR"),
        "sub_core_grids": lit(None),
        "output_tensor": lit(None),
    },
    [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")],
    "inferred",
    "temp 0.6, top_p 0.95, top_k 32 (demo defaults); output shape assumed",
)
# upr8 filler path (logits batch 8 < 32)
for mem, ph, lbl in [(L1, PS, "decode"), (DRAM, PS, "prefill")]:
    rec(
        "ttnn.slice",
        GEN + ":1206",
        ph,
        [T([1, 1, 8, VOC], mem=mem), lit([0, 0, 7, 0]), lit([1, 1, 8, VOC])],
        {},
        [T([1, 1, 1, VOC], mem=mem)],
        "inferred",
        lbl + " upr8: filler row",
        [T_UPR8],
    )
    rec(
        "ttnn.repeat",
        GEN + ":1211",
        ph,
        [T([1, 1, 1, VOC], mem=mem), lit([1, 1, 24, 1])],
        {},
        [T([1, 1, 24, VOC], mem=mem)],
        "inferred",
        lbl + " upr8 filler",
        [T_UPR8],
    )
    rec(
        "ttnn.concat",
        GEN + ":1213",
        ph,
        [{"k": "tlist", "v": [T([1, 1, 8, VOC], mem=mem), T([1, 1, 24, VOC], mem=mem)]}],
        {"dim": lit(2)},
        [T([1, 1, 32, VOC], mem=mem)],
        "inferred",
        lbl + " upr8: pad logits batch to sampling max_batch_size 32",
        [T_UPR8],
    )

# ---------------- collapse ----------------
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
        for t in r["reached_from"]:
            if t not in m["reached_from"]:
                m["reached_from"].append(t)
        if r["phase"] not in m["phase"].split("/"):
            m["phase"] += "/" + r["phase"]
        if r["notes"] and r["notes"] not in m["notes"]:
            m["notes"] += " | " + r["notes"]
        if r.get("count_hint") and r.get("count_hint") != m.get("count_hint"):
            m["count_hint"] = (m.get("count_hint", "") + " | " + r["count_hint"]).strip(" |")
final = [merged[k] for k in order]

skipped = [
    {
        "op": "MLP/MoE internals (tt/mlp/*, tt/moe*.py, tt/experts.py, tt/moe_gate.py, MoEDecoderBlock2D.forward_mlp_*)",
        "source": DB + ":111,153",
        "reason": "owned by sibling agent",
    },
    {
        "op": "MTP (MTP2D, forward_mtp_*), return_hidden clone",
        "source": RBM + ":365,588; " + GEN + ":2910-2995",
        "reason": "enable_mtp=False (run_demo default); num_nextn_predict_layers forced 0",
    },
    {
        "op": "trace capture/execute, copy_host_to_device_tensor, allocate_tensor_on_device/host",
        "source": GEN + ":3270-3440; " + GEN + ":1216-1233",
        "reason": "enable_trace=False for tg_stress/tg_upr8; allocation not an op",
    },
    {
        "op": "ttnn.experimental.all_gather_async + reduce_scatter_minimal_async + permute/reshape (_redistribute_chunked_seq)",
        "source": RBM + ":491-512",
        "reason": "single prefill chunk (S<=2048)",
    },
    {
        "op": "chunked_flash_mla_prefill / all_reduce / multiply mask (_fwd_prefill_output_from_q_and_kvpe_chunked)",
        "source": MLA1 + ":1761-1976",
        "reason": "do_chunked only when abs_chunk_start>0; single chunk",
    },
    {
        "op": "row-batched prefill paged_fill_cache loop",
        "source": MLA1 + ":2128-2142",
        "reason": "prefill is per-user (batch=1)",
    },
    {
        "op": "alias split paged_update_cache (add/multiply masks, full_like)",
        "source": MLA1 + ":2393-2416",
        "reason": "MTP alias mask all False for arange base page table",
    },
    {
        "op": "ttnn.pad (embedding)",
        "source": EMB1 + ":179",
        "reason": "token count is multiple of 32 in both prefill (S=32) and decode (128/32 tokens)",
    },
    {
        "op": "force-argmax sampling path (all_gather_async, untilize, argmax)",
        "source": SMP + ":1128-1245",
        "reason": "temperature 0.6/top_k 32 and no SAMPLING_AG_CONFIG -> not force_argmax",
    },
    {
        "op": "penalties / log_probs / grammar",
        "source": "models/common/sampling/generator.py:412-446",
        "reason": "default penalties -> _penalties_active False; log probs off; no grammar",
    },
    {"op": "LMHead1D prefill chunk pad/reshape", "source": LMH + ":236-252", "reason": "LM head input is 1 token"},
    {
        "op": "_slice_last_token_logits",
        "source": GEN + ":3006-3042",
        "reason": "not called on demo path (forward_prefill already returns target-token logits)",
    },
]

notes = (
    "Scope: deepseek-v3 demo test_demo.py -k 'tg_stress or tg_upr8' on wh_galaxy_perf, MESH_DEVICE=TG -> mesh (4,8), dp_factor=8 cols, FABRIC_1D, Linear topology (USE_TORUS_MODE unset). "
    "Covered: tg_stress (56 prompts, 32 users/row -> 128-user batch, 4/device for attention) and tg_upr8 (32 prompts, 8 users/row -> 32 batch, 1/device). Both: override_num_layers=5 (3 dense + 2 MoE), "
    "enable_trace=False, sample_on_device=True, enable_mtp=False, max_seq_len=2048, repeat 2, 128 new tokens (1 prefill token + 127 decode steps). Other test_demo params are DUAL/QUAD/profile (not in -k). "
    "Ownership: everything except MLP/MoE internals (sibling). "
    "ASSUMPTIONS: (1) prefill padded seq = 32: prompts from test_prompts.json are <=66 chars (~15-20 tokens + chat template), _pad_batch aligns to TILE (32) for 4-row mesh; same length for warmup (LINEAR_ADDITIVE warmup lens == [32]). If any prompt >32 tokens, S becomes 64 (per-row 16). "
    "Prefill is per-user (loop over users with lengths>0, batch=1), prompt_len given -> LM head only on target token. "
    "(2) WH galaxy compute_with_storage_grid_size assumed (7,10) (DispatchCoreAxis.COL on unharvested 8x10) -> affects num_cores_to_corerangeset grids, LM-head 1D program config (per_core_N=8), SDPA grid, q_mem_config (70 cores), prefill matmul program configs. "
    "(3) num_links=4 (runtime ttnn.get_num_links on WH galaxy). (4) 12 WH DRAM banks -> DRAM-sharded weight shard shapes; HEIGHT-sharded wkv_b1/wkv_b2 activation shard grids come from get_optimal_dram_bank_to_logical_worker_assignment -> recorded grid null. "
    "Per-device shapes: hidden TP over 8 cols (896); prefill seq split over 4 rows (8 rows/device after embedding RS, regathered to 32 inside MLA); decode residual stream FP32 [1,1,B,896] L1 interleaved with B=32 (upr32) / 8 (upr8) users per row; attention DP: B/8 users per device for KV cache + flash MLA. "
    "KV cache per device [256 (upr32) / 64 (upr8) blocks,1,32,576] bf8; page table [B/8,64] int32 RM DRAM. "
    "BOUNDARY with MLP/MoE sibling: "
    "(a) DECODE input to forward_mlp_decode: [1,1,B,896] bf16 TILE, L1 WIDTH_SHARDED shard [32,128] on 56-core grid [[0,0,6,7]] (mlp_reshard = MLP/SharedExpert decode input_memory_config built for width 7168; tensor is only 896 wide -> 7 shards) -- produced by DistributedRMSNorm (WIDTH [32,32] on 4x7) then to_memory_config. "
    "(b) DECODE output expected: [1,1,B,896] bf16 TILE L1 (dense MLP output_memory_config: WIDTH_SHARDED [32,32] on 28 cores [[0,0,6,3]]); added to fp32 residual via ttnn.add. "
    "(c) PREFILL input to forward_mlp_prefill: [1,1,8,896] bf16 TILE DRAM interleaved (seq-split across rows; S=32 global). (d) PREFILL output expected: [1,1,8,896] bf16 TILE DRAM. "
    "Embedding weight [129280,224] bf16 RM DRAM; LM head weight [1,1,16160,7168] bf8 (vocab sharded over cols, replicated over rows); sampling per row over 8-col vocab shards with padded logits 16160->16384. "
    "Sampling records are shared by prefill (first token) and decode; pad/topk/all_gather have L1 (decode) vs DRAM (prefill) variants. "
    "Not recorded: allocate_tensor_on_device, from_torch/as_tensor/to_torch, deallocate, semaphore/global-CB creation, synchronize_device."
)

out = {"cluster": "deepseek", "records": final, "skipped": skipped, "notes": notes}
with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print(len(records), len(final))
from collections import Counter

print(sorted(Counter(r["op"] for r in final).items()))
