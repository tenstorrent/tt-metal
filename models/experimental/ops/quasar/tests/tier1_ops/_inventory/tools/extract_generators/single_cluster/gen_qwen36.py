# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, math, sys
from collections import OrderedDict

OUT = sys.argv[1]
Q = "models/demos/blackhole/qwen36/"
TT = Q + "tt/"
DRA = "models/experimental/gated_attention_gated_deltanet/tt/"
CC = "models/ttt_compat/tt/"


# ---------------- encoders ----------------
def M(layout="INTERLEAVED", buffer="DRAM", shard=None):
    return {"layout": layout, "buffer": buffer, "shard": shard}


DRAM = M()
L1 = M(buffer="L1")


def SH(layout, grid, shape, orient="ROW_MAJOR"):
    return M(layout, "L1", {"grid": grid, "shape": shape, "orientation": orient})


def T(shape, dtype="BFLOAT16", mem=DRAM, layout="TILE"):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": mem}


def MC(m):
    d = dict(m)
    d["k"] = "mem"
    return d


def L(v):
    return {"k": "lit", "v": v}


def DT(v):
    return {"k": "dtype", "v": v}


def LY(v):
    return {"k": "layout", "v": v}


def ACT(*v):
    return {"k": "acts", "v": list(v)}


def SL(*v):
    return {"k": "slices", "v": [list(x) for x in v]}


def EX(v):
    return {"k": "expr", "v": v}


def CFG(kind, **f):
    return {"k": "cfg", "kind": kind, "fields": f}


def TL(*ts):
    return {"k": "tlist", "v": list(ts)}


HIFI2 = CFG(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi2",
    math_approx_mode=True,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
HIFI2_NOACC = CFG(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi2",
    math_approx_mode=True,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
HIFI4 = CFG(
    "WormholeComputeKernelConfig",
    math_fidelity="HiFi4",
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
LOFI_DEC = CFG(
    "WormholeComputeKernelConfig",
    math_fidelity="LoFi",
    math_approx_mode=True,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)

MESH4 = {"shape": [1, 4], "skus": ["bh_quietbox_2"]}
MESH1 = {"shape": [1, 1], "skus": ["bh_quietbox_2"]}

# ---------------- tests ----------------
D = Q + "demo/text_demo.py::test_demo_text"
DA = Q + "demo/text_demo.py::test_demo_text_accuracy"
VD = Q + "demo/vision_demo.py::test_demo_vision[traced_single_image]"
E27 = [D + "[traced_128]", D + "[determinism_128]", DA + "[accuracy_512]"]
E35 = [D + "[traced_128]", D + "[traced_4k]", D + "[determinism_128]", DA + "[accuracy_512]"]
TS = Q + "tests/"
U_ATT = [
    TS + "test_attention_tp.py::test_attention_tp",
    TS + "test_attention_tp.py::test_attention_tp_paged",
    TS + "test_attention_tp.py::test_attention_tp_paged_peruser",
]
U_ATT_PF = [TS + "test_attention_tp.py::test_attention_tp_prefill"]
U_GDN = [
    TS + "test_gdn_tp.py::test_gdn_tp",
    TS + "test_gdn_tp.py::test_gdn_tp_decode_recurrence_state",
    TS + "test_gdn_tp.py::test_gdn_tp_peruser_state",
    TS + "test_gdn_tp.py::test_gdn_tp_write_slot_and_remap",
]
U_GDN_PF = [TS + "test_gdn_tp.py::test_gdn_tp_prefill"]  # 35B only (27B deselects it)
U_MLP = [TS + "test_mlp_tp.py::test_mlp_tp"]
U_MLP_PF = [TS + "test_mlp_tp.py::test_mlp_tp_prefill"]
U_MODEL = [
    TS + "test_model_tp.py::test_model_tp_contract",
    TS + "test_model_tp.py::test_model_tp_long_prefill",
    TS + "test_model_tp.py::test_prefill_warmup_no_recompile",
]
U_DB = [
    TS + "test_decode_bucketing.py::test_vllm_warmup_leaves_no_late_allocations",
    TS + "test_decode_bucketing.py::test_all_buckets_fit_trace_region",
]
U_MTP = [
    TS + "test_mtp_tp.py::test_mtp_head_tp_pcc",
    TS + "test_mtp_tp.py::test_mtp_head_on_real_features",
    TS + "test_mtp_tp.py::test_mtp_sharded_argmax_matches_gathered",
]
U_SPEC = [
    TS + "test_spec_lossless.py::test_spec_decode_matches_plain_greedy_up_to_near_ties",
    TS + "test_spec_determinism.py::test_spec_decode_is_deterministic[130]",
    TS + "test_spec_determinism.py::test_spec_sampling_is_deterministic",
    TS + "test_spec_batched.py::test_spec_batched_lossless[8]",
]
U_FR = TS + "test_fused_recurrent_gdn.py"
U_MOE = [TS + "test_moe_tp.py::test_moe_tp", TS + "test_moe_tp.py::test_moe_routed_experts_batch"]
U_MOE1 = [TS + "unit/test_moe.py::test_moe_pcc"]
U_VB = [
    TS + "test_vision_block.py::test_vision_block_inference",
    TS + "test_wrapped_model.py::test_wrapped_vision_model_inference[two_layers]",
]
U_PM = [
    TS + "test_patch_merger.py::test_patch_merger_inference",
    TS + "test_wrapped_model.py::test_wrapped_vision_model_inference[two_layers]",
]


# ---------------- model dims (per device, TP=4) ----------------
def mk(name, H, NH, Nv, inter, vocab_shard, layers, n_full, n_gdn):
    d = dict(
        name=name,
        H=H,
        dfrac=H // 4,
        NH=NH,
        NKV=1,
        HD=256,
        Nk=4,
        Nv=Nv,
        Dk=128,
        Dv=128,
        inter=inter,
        vs=vocab_shard,
        layers=layers,
        n_full=n_full,
        n_gdn=n_gdn,
    )
    d["kd"] = d["Nk"] * 128
    d["vd"] = Nv * 128
    d["qkv"] = 2 * d["kd"] + d["vd"]
    d["qkvz"] = d["qkv"] + d["vd"]
    d["qkvzab"] = d["qkvz"] + 2 * Nv
    d["qkv3"] = (NH + 2) * 256
    d["gate"] = NH * 256
    d["qkvf"] = d["qkv3"] + d["gate"]
    d["ao"] = NH * 256
    return d


M27 = mk("qwen3.6-27b", 5120, 6, 12, 4352, 62080, 64, 16, 48)
M35 = mk("qwen3.6-35b-a3b", 2048, 4, 8, None, 62080, 40, 10, 30)

recs = []


def R(
    op,
    src,
    reached,
    models,
    phase,
    args,
    kwargs=None,
    outs=None,
    conf="resolved",
    notes="",
    count=None,
    mesh=MESH4,
    ccl=None,
):
    r = OrderedDict(
        op=op,
        source=src,
        reached_from=list(reached),
        models=list(models),
        phase=phase,
        mesh=mesh,
        multi_device=ccl is not None,
        args=args,
        kwargs=kwargs or {},
        outs=outs or [],
    )
    if count:
        r["count_hint"] = count
    r["confidence"] = conf
    r["notes"] = notes
    if ccl is not None:
        r["ccl"] = ccl
    recs.append(r)


def ring(dim, links=None, axis=1, topo="Ring"):
    return {"cluster_axis": axis, "topology": topo, "num_links": links, "dim": dim, "ring_size": 4}


def tile(x):
    return math.ceil(x / 32)


def div_le(n, m=8):
    for d in range(m, 0, -1):
        if n % d == 0:
            return d
    return 1


def sbw(pcn, h=1):
    for w in range(min(pcn, 4 // h), 0, -1):
        if pcn % w == 0:
            return w
    return 1


def prog1d(K, N, cores, grid_w, act=None):
    cols = min(grid_w, cores)
    rows = math.ceil(cores / cols)
    pcn = math.ceil(tile(N) / cores)
    f = dict(
        compute_with_storage_grid_size=[cols, rows],
        in0_block_w=div_le(tile(K)),
        out_subblock_h=1,
        out_subblock_w=sbw(pcn),
        per_core_M=1,
        per_core_N=pcn,
        fuse_batch=True,
        fused_activation=act,
        mcast_in0=True,
    )
    return CFG("MatmulMultiCoreReuseMultiCast1DProgramConfig", **f)


def prog2d(m, k, n, cols, rows=10, divisor=False):
    pcm = max(1, math.ceil(m / 32 / rows))
    pcn = max(1, math.ceil(n / 32 / cols))
    ib = div_le(tile(k), 4) if divisor else min(4, max(1, tile(k) // cols))
    f = dict(
        compute_with_storage_grid_size=[cols, rows],
        in0_block_w=ib,
        out_subblock_h=1,
        out_subblock_w=sbw(pcn),
        out_block_h=pcm,
        per_core_M=pcm,
        per_core_N=pcn,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )
    conf = "inferred"
    if m > 2048:
        f["per_core_M"] = EX(
            "_large_m_blocking(m_tiles=%d, rows=%d, per_core_N=%d, in0_block_w=%d)[0]" % (tile(m), rows, pcn, ib)
        )
        f["out_block_h"] = EX("_large_m_blocking(...)[1]")
        conf = "unresolved"
    return CFG("MatmulMultiCoreReuseMultiCastProgramConfig", **f), conf


def best_cols(n, maxc=11):
    nt = tile(n)
    best = None
    bc = 1
    for c in range(1, maxc + 1):
        key = (sbw(math.ceil(nt / c)), c)
        if best is None or key > best:
            best, bc = key, c
    return bc


def agmm_k_block(k):
    return div_le(tile(k), 8)


# test/phase sets
def dec_sets(m):
    """(B, reached, phase-note) for decode"""
    if m is M27:
        return [
            (1, E27 + U_ATT + U_GDN + U_MLP + U_MODEL + U_DB, ""),
            (8, U_ATT + U_GDN + U_DB + U_SPEC, ""),
            (2, U_DB, ""),
            (4, U_DB, ""),
            (32, U_ATT + U_GDN, ""),
        ]
    return [(1, E35 + U_ATT + U_GDN, ""), (8, U_ATT + U_GDN, ""), (32, U_ATT + U_GDN, "")]


def pf_buckets(m):
    """masked-bucket prefill widths (FIR conv + masks), warmed at trace capture"""
    base = E27 + U_MODEL + U_DB if m is M27 else E35
    return [(S, base) for S in (128, 256, 512, 1024, 2048)]


def pf_full(m):
    """full 2048 chunk-trace (KDA conv) S values"""
    if m is M27:
        return [(2048, U_MODEL + U_DB)]
    return [(2048, [D + "[traced_4k]"]), (2048, U_GDN_PF)]


def red_scatter(src, reached, models, phase, S, m, inmem=DRAM, outmem=None, workers=2, notes="", count=None):
    outmem = outmem or inmem
    R(
        "ttnn.experimental.reduce_scatter_minimal_async",
        src,
        reached,
        models,
        phase,
        [T([1, 1, S, m["H"]], mem=inmem)],
        dict(
            dim=L(3),
            num_links=EX("tt_ccl.get_num_links(0)"),
            memory_config=MC(outmem),
            intermediate_memory_config=MC(DRAM),
            topology=L("Ring"),
            chunks_per_sync=L(10),
            num_workers_per_link=L(workers),
            num_buffers_per_channel=L(2),
        ),
        [T([1, 1, S, m["dfrac"]], mem=outmem)],
        "inferred",
        "tt_all_reduce on 1xN mesh -> reduce_scatter (output fractured). num_links unresolved statically. " + notes,
        count,
        ccl=ring(3),
    )


def all_gather(
    src,
    reached,
    models,
    phase,
    shape_in,
    dim,
    outmem,
    links=EX("tt_ccl.get_num_links(1)"),
    notes="",
    count=None,
    dtype="BFLOAT16",
    inmem=DRAM,
    conf="inferred",
):
    so = list(shape_in)
    so[dim] *= 4
    R(
        "ttnn.experimental.all_gather_async",
        src,
        reached,
        models,
        phase,
        [T(shape_in, dtype, inmem)],
        dict(
            dim=L(dim),
            num_links=links,
            topology=L("Ring"),
            memory_config=MC(outmem),
            chunks_per_sync=L(10),
            num_workers_per_link=L(2),
            num_buffers_per_channel=L(2),
        ),
        [T(so, dtype, outmem)],
        conf,
        notes,
        count,
        ccl=ring(dim, links["v"] if links.get("k") == "lit" else None),
    )


def agmm(
    src, reached, models, phase, S, Kloc, N, wdtype, persist, outmem, notes="", swiglu=False, count=None, grid=(8, 9)
):
    cfg = CFG(
        "MinimalMatmulConfig",
        compute_with_storage_grid_size=list(grid),
        M_block_size=8 if swiglu else 4,
        N_block_size=16 if swiglu else 8,
        K_block_size=agmm_k_block(Kloc),
        subblock_h=1,
        subblock_w=4,
    )
    kw = dict(
        persistent_output_buffer=T([1, 1, S, Kloc * 4], mem=DRAM),
        dim=L(3),
        multi_device_global_semaphore=EX("tt_ccl sems"),
        num_links=L(2),
        memory_config=MC(outmem),
        topology=L("Ring"),
        cluster_axis=L(1),
        config=cfg,
        compute_kernel_config=HIFI2,
        num_workers_per_link=L(4),
        force_transpose=L(True),
        num_buffers_per_channel=L(8),
        dtype=DT("BFLOAT16"),
    )
    if swiglu:
        kw["fuse_swiglu"] = L(True)
    Nout = N // 2 if swiglu else N
    R(
        "ttnn.experimental.all_gather_minimal_matmul_async",
        src,
        reached,
        models,
        phase,
        [T([1, 1, S, Kloc], mem=DRAM if S > 2048 else L1), T([Kloc * 4, N], wdtype)],
        kw,
        [T([1, 1, S, Nout], mem=outmem)],
        "inferred",
        "fused all-gather(K) + minimal matmul; persistent gather buffer [1,1,S,K]; K_block=agmm_k_block_size(K_local). "
        + notes,
        count,
        ccl=ring(3, 2),
    )


def dist_norm_prefill(src, reached, models, phase, S, m, outmem, notes):
    # rms_norm_pre_all_gather -> all_gather(stats) -> rms_norm_post_all_gather
    R(
        "ttnn.to_memory_config",
        CC + "distributed_norm.py",
        reached,
        models,
        phase,
        [T([1, 1, S, m["dfrac"]], mem=DRAM if S > 2048 else L1), MC(DRAM)],
        {},
        [T([1, 1, S, m["dfrac"]])],
        "inferred",
        "distributed prefill norm stages input to DRAM",
    )
    R(
        "ttnn.rms_norm_pre_all_gather",
        "models/common/rmsnorm.py",
        reached,
        models,
        phase,
        [T([1, 1, S, m["dfrac"]])],
        dict(dtype=DT("BFLOAT16"), compute_kernel_config=L(None), memory_config=MC(DRAM)),
        [T([1, 1, S, 32])],
        "inferred",
        notes,
    )
    all_gather(
        "models/common/rmsnorm.py",
        reached,
        models,
        phase,
        [1, 1, S, 32],
        3,
        DRAM,
        links=L(1),
        notes="rms stats gather. " + notes,
    )
    R(
        "ttnn.rms_norm_post_all_gather",
        "models/common/rmsnorm.py",
        reached,
        models,
        phase,
        [T([1, 1, S, m["dfrac"]]), T([1, 1, S, 128])],
        dict(
            epsilon=L(1e-6),
            weight=T([1, 1, m["dfrac"] // 32, 32], layout="ROW_MAJOR"),
            memory_config=MC(outmem),
            compute_kernel_config=L(None),
        ),
        [T([1, 1, S, m["dfrac"]], mem=outmem)],
        "inferred",
        notes,
    )


for m in (M27, M35):
    mods = [m["name"]]
    H, df = m["H"], m["dfrac"]
    nl = m["layers"]
    is35 = m is M35
    ah = "x %d full-attn layers" % m["n_full"]
    gh = "x %d GDN layers" % m["n_gdn"]
    lh = "x %d layers" % nl

    # ======================= DECODE =======================
    for B, reached, _ in dec_sets(m):
        ph = "decode"
        grid_h = SH("WIDTH_SHARDED", [[0, 0, 7, 3]], [32, H // 32])
        # embedding
        R(
            "ttnn.embedding",
            CC + "embedding.py:70",
            reached,
            mods,
            ph,
            [T([1, B], "UINT32", DRAM, "ROW_MAJOR"), T([248320, df], "BFLOAT16", DRAM, "ROW_MAJOR")],
            dict(layout=LY("TILE"), memory_config=MC(DRAM)),
            [T([1, B, df])],
            "inferred",
            "vocab replicated, hidden sharded dim 3 (dfrac per device)",
        )
        R(
            "ttnn.reshape",
            TT + "model.py",
            reached,
            mods,
            ph,
            [T([1, B, df]), L([1, 1, B, df])],
            {},
            [T([1, 1, B, df])],
            "inferred",
            "embedding -> [1,1,B,dfrac]",
        )
        R(
            "ttnn.Tensor.__getitem__",
            TT + "model.py",
            reached,
            mods,
            ph,
            [T([2, B, 1, 64]), SL([0, 1, 1])],
            {},
            [T([1, B, 1, 64])],
            "inferred",
            "unpack_rope: packed cos/sin -> cos / sin",
            "x2 per step",
        )
        # decoder norm: all_gather -> rms_norm sharded
        for nn in ("attention_norm", "ffn_norm"):
            all_gather(
                CC + "distributed_norm.py",
                reached,
                mods,
                ph,
                [1, 1, B, df],
                3,
                grid_h,
                notes="decode norm gathers fractured residual into attn-input WIDTH-sharded L1 (find_grid -> 8x4 cores)",
                count="x2 per layer " + lh,
            )
        pcf = CFG(
            "LayerNormShardedMultiCoreProgramConfig",
            compute_with_storage_grid_size=[8, 4],
            subblock_w=2 if is35 else 1,
            block_h=1,
            block_w=tile(H) // 32,
            inplace=False,
        )
        R(
            "ttnn.rms_norm",
            "models/common/rmsnorm.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, H], mem=grid_h)],
            dict(
                epsilon=L(1e-6),
                weight=T([1, 1, H // 32, 32], layout="ROW_MAJOR"),
                program_config=pcf,
                memory_config=MC(grid_h),
                compute_kernel_config=HIFI2,
            ),
            [T([1, 1, B, H], mem=grid_h)],
            "inferred",
            "decode RMSNorm sharded (not distributed in decode)",
            "x2 per layer " + lh,
        )
        R(
            "ttnn.add",
            TT + "layer.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, df]), T([1, 1, B, df])],
            {},
            [T([1, 1, B, df])],
            "inferred",
            "residual add (fractured)",
            "x2 per layer " + lh,
        )

        # ---------- attention decode ----------
        qp = prog1d(H, m["qkvf"], 64, 8)
        R(
            "ttnn.to_memory_config",
            TT + "tp_common.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, H], mem=grid_h), MC(L1)],
            {},
            [T([1, 1, B, H], mem=L1)],
            "inferred",
            "matmul_1d_decode: input to L1 interleaved",
            "per 1D decode matmul",
        )
        R(
            "ttnn.linear",
            TT + "tp_common.py; " + TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, H], mem=L1), T([H, m["qkvf"]], "BFLOAT8_B")],
            dict(program_config=qp, memory_config=MC(DRAM), compute_kernel_config=HIFI2),
            [T([1, 1, B, m["qkvf"]])],
            "inferred",
            "fused q|k|v|gate projection, attn_qkv 1D progcfg (64 cores, grid_w 8)",
            ah,
        )
        R(
            "ttnn.Tensor.__getitem__",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, m["qkvf"]]), SL([0, 1, 1], [0, 1, 1], [0, B, 1], [0, m["qkv3"], 1])],
            {},
            [T([1, 1, B, m["qkv3"]])],
            "inferred",
            "qkv3 slice",
            ah,
        )
        R(
            "ttnn.Tensor.__getitem__",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, m["qkvf"]]), SL([0, 1, 1], [0, 1, 1], [0, B, 1], [m["qkv3"], m["qkvf"], 1])],
            {},
            [T([1, 1, B, m["gate"]])],
            "inferred",
            "gate slice",
            ah,
        )
        R(
            "ttnn.to_memory_config",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, m["qkv3"]]), MC(L1)],
            {},
            [T([1, 1, B, m["qkv3"]], mem=L1)],
            "inferred",
            "",
            ah,
        )
        hs = SH("HEIGHT_SHARDED", [[0, 0, min(B, 8) - 1, max(1, B // 8) - 1]], [32, 256])
        R(
            "ttnn.experimental.nlp_create_qkv_heads_decode",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, m["qkv3"]], mem=L1)],
            dict(
                num_heads=L(m["NH"]),
                num_kv_heads=L(1),
                memory_config=MC(SH("HEIGHT_SHARDED", [[0, 0, 7, max(0, math.ceil(B / 8) - 1)]], [32, 256])),
            ),
            [T([1, B, 32, 256], mem=hs)],
            "unresolved" if B > 1 else "inferred",
            "q padded to 32 heads per user; shard grid of nlp_create_qkv_heads_decode output inferred (one user per core)",
            ah,
        )
        for nm, nh in (("q", m["NH"]), ("k", 1), ("v", 1)):
            R(
                "ttnn.sharded_to_interleaved",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [T([1, B, nh, 256], mem=hs), MC(L1)],
                {},
                [T([1, B, nh, 256], mem=L1)],
                "inferred",
                nm + " heads to interleaved L1",
                ah,
            )
        R(
            "ttnn.reshape",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, m["gate"]]), L([1, B, m["NH"], 256])],
            {},
            [T([1, B, m["NH"], 256])],
            "inferred",
            "gate reshape",
            ah,
        )
        for nm, nh in (("q", m["NH"]), ("k", 1)):
            R(
                "ttnn.rms_norm",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [T([1, B, nh, 256], mem=L1)],
                dict(epsilon=L(1e-6), memory_config=MC(L1)),
                [T([1, B, nh, 256], mem=L1)],
                "inferred",
                nm + "_norm (weightless) then multiply by (1+w)",
                ah,
            )
            R(
                "ttnn.multiply",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [T([1, B, nh, 256], mem=L1), T([1, 1, 1, 256])],
                {},
                [T([1, B, nh, 256])],
                "inferred",
                nm + "_norm weight",
                ah,
            )
            # partial rope decode
            R(
                "ttnn.Tensor.__getitem__",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [T([1, B, nh, 256]), SL([0, 1, 1], [0, B, 1], [0, nh, 1], [0, 64, 1])],
                {},
                [T([1, B, nh, 64])],
                "inferred",
                "partial rotary dim 64",
                ah,
            )
            R(
                "ttnn.Tensor.__getitem__",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [T([1, B, nh, 256]), SL([0, 1, 1], [0, B, 1], [0, nh, 1], [64, 256, 1])],
                {},
                [T([1, B, nh, 192])],
                "inferred",
                "pass-through dims",
                ah,
            )
            R(
                "ttnn.transpose",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [T([1, B, nh, 64]), L(1), L(2)],
                {},
                [T([1, nh, B, 64])],
                "inferred",
                "",
                "x2 " + ah,
            )
            R(
                "ttnn.experimental.rotary_embedding_hf",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [T([1, nh, B, 64]), T([1, 1, B, 64]), T([1, 1, B, 64])],
                dict(is_decode_mode=L(False), memory_config=MC(DRAM)),
                [T([1, nh, B, 64])],
                "inferred",
                "",
                ah,
            )
            R(
                "ttnn.to_memory_config",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [T([1, B, nh, 64]), MC(DRAM)],
                {},
                [T([1, B, nh, 64])],
                "inferred",
                "",
                ah,
            )
            R(
                "ttnn.concat",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [TL(T([1, B, nh, 64]), T([1, B, nh, 192])), L(-1)],
                {},
                [T([1, B, nh, 256])],
                "inferred",
                "",
                ah,
            )
        R(
            "ttnn.reshape",
            TT + "attention/rope_tp.py",
            reached,
            mods,
            ph,
            [T([1, B, 1, 64]), L([1, 1, B, 64])],
            {},
            [T([1, 1, B, 64])],
            "inferred",
            "cos/sin reshape",
            "x2 " + ah,
        )
        kvsh = SH("HEIGHT_SHARDED", [[0, 0, min(8, B) - 1, max(1, B // 8) - 1]], [32, 256])
        for kv in ("k", "v"):
            R(
                "ttnn.pad",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [T([1, B, 1, 256], mem=L1), L([1, B, 32, 256]), L([0, 0, 0, 0]), L(0.0)],
                dict(memory_config=MC(L1)),
                [T([1, B, 32, 256], mem=L1)],
                "inferred",
                kv + " pad heads to 32 for paged_update_cache",
                ah,
            )
            R(
                "ttnn.to_memory_config",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [T([1, B, 32, 256], mem=L1), MC(kvsh)],
                {},
                [T([1, B, 32, 256], mem=kvsh)],
                "inferred",
                "kv_update_shard_cfg HEIGHT (32,head_dim), cols=min(8,B)",
                ah,
            )
            R(
                "ttnn.experimental.paged_update_cache",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [T([EX("num_blocks"), 1, 64, 256], "BFLOAT8_B"), T([1, B, 32, 256], mem=kvsh)],
                dict(
                    update_idxs_tensor=T([B], "INT32", DRAM, "ROW_MAJOR"),
                    page_table=T([B, EX("max_blocks_per_user")], "INT32", DRAM, "ROW_MAJOR"),
                ),
                [],
                "unresolved",
                "paged KV cache; num_blocks/block_size from demo allocate_kv_caches (block_size assumed 64); cache dtype assumed bf8",
                ah,
            )
        R(
            "ttnn.transformer.paged_scaled_dot_product_attention_decode",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [
                T([1, B, m["NH"], 256], mem=L1),
                T([EX("num_blocks"), 1, 64, 256], "BFLOAT8_B"),
                T([EX("num_blocks"), 1, 64, 256], "BFLOAT8_B"),
            ],
            dict(
                page_table_tensor=T([B, EX("max_blocks_per_user")], "INT32", DRAM, "ROW_MAJOR"),
                cur_pos_tensor=T([B], "INT32", DRAM, "ROW_MAJOR"),
                scale=L(1 / 16),
                program_config=CFG(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=[11, 10],
                    exp_approx_mode=False,
                    q_chunk_size=0,
                    k_chunk_size=0,
                ),
                compute_kernel_config=HIFI2,
                memory_config=MC(L1),
            ),
            [T([1, B, m["NH"], 256], mem=L1)],
            "unresolved",
            "paged cache dims unresolved",
            ah,
        )
        R(
            "ttnn.sigmoid",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, m["NH"], 256])],
            dict(memory_config=MC(L1)),
            [T([1, B, m["NH"], 256], mem=L1)],
            "inferred",
            "output gate",
            ah,
        )
        R(
            "ttnn.multiply",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, m["NH"], 256], mem=L1), T([1, B, m["NH"], 256], mem=L1)],
            dict(memory_config=MC(L1)),
            [T([1, B, m["NH"], 256], mem=L1)],
            "inferred",
            "attn * sigmoid(gate)",
            ah,
        )
        chs = SH("HEIGHT_SHARDED", [[0, 0, min(8, B) - 1, max(1, B // 8) - 1]], [32, 256])
        R(
            "ttnn.to_memory_config",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, m["NH"], 256], mem=L1), MC(chs)],
            {},
            [T([1, B, m["NH"], 256], mem=chs)],
            "inferred",
            "_concat_heads_decode",
            ah,
        )
        R(
            "ttnn.experimental.nlp_concat_heads_decode",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, 32, 256], mem=chs)],
            dict(num_heads=L(m["NH"])),
            [T([1, 1, 32, m["ao"]], mem=EX("width-sharded"))],
            "inferred",
            "",
            ah,
        )
        R(
            "ttnn.sharded_to_interleaved",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, 32, m["ao"]]), MC(L1)],
            {},
            [T([1, 1, 32, m["ao"]], mem=L1)],
            "inferred",
            "",
            ah,
        )
        if B < 32:
            R(
                "ttnn.Tensor.__getitem__",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [T([1, 1, 32, m["ao"]], mem=L1), SL([0, 1, 1], [0, 1, 1], [0, B, 1], [0, m["ao"], 1])],
                {},
                [T([1, 1, B, m["ao"]])],
                "inferred",
                "trim padded users",
                ah,
            )
        wo = prog1d(m["ao"], H, 33, 11)
        R(
            "ttnn.to_memory_config",
            TT + "tp_common.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, m["ao"]]), MC(L1)],
            {},
            [T([1, 1, B, m["ao"]], mem=L1)],
            "inferred",
            "",
            ah,
        )
        R(
            "ttnn.linear",
            TT + "tp_common.py; " + TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, m["ao"]], mem=L1), T([m["ao"], H], "BFLOAT8_B")],
            dict(program_config=wo, memory_config=MC(DRAM), compute_kernel_config=HIFI2),
            [T([1, 1, B, H])],
            "inferred",
            "wo 1D decode (33 cores 11x3)",
            ah,
        )
        red_scatter(TT + "attention/tp.py; " + CC + "ccl.py", reached, mods, ph, B, m, notes="attention wo", count=ah)

        # ---------- GDN decode (composite) ----------
        gp = prog1d(H, m["qkvzab"], 44, 11)
        R(
            "ttnn.linear",
            TT + "tp_common.py; " + TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, B, H], mem=L1), T([H, m["qkvzab"]], "BFLOAT8_B")],
            dict(program_config=gp, memory_config=MC(L1), compute_kernel_config=HIFI2),
            [T([1, 1, B, m["qkvzab"]], mem=L1)],
            "inferred",
            "fused qkvz|a|b projection (gdn_qkvz 44 cores 11x4)",
            gh,
        )
        qkv, vd, Nv, kd = m["qkv"], m["vd"], m["Nv"], m["kd"]
        for nm, a0, a1 in (
            ("qkv", 0, qkv),
            ("z", qkv, m["qkvz"]),
            ("a", m["qkvz"], m["qkvz"] + Nv),
            ("b", m["qkvz"] + Nv, m["qkvzab"]),
        ):
            R(
                "ttnn.Tensor.__getitem__",
                TT + "gdn/tp.py",
                reached,
                mods,
                ph,
                [T([1, B, m["qkvzab"]], mem=L1), SL([0, 1, 1], [0, B, 1], [a0, a1, 1])],
                {},
                [T([1, B, a1 - a0], mem=L1)],
                "inferred",
                "_project_qkvzab decode slice " + nm,
                gh,
            )
        R(
            "ttnn.copy",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, qkv]), T([1, B, qkv])],
            {},
            [],
            "inferred",
            "conv window shift (x3) + new qkv write",
            "x4 " + gh,
        )
        R(
            "ttnn.multiply",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, qkv]), T([1, 1, qkv])],
            dict(memory_config=MC(L1)),
            [T([1, B, qkv], mem=L1)],
            "inferred",
            "conv tap0",
            gh,
        )
        R(
            "ttnn.mac",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, qkv]), T([1, 1, qkv]), T([1, B, qkv], mem=L1)],
            dict(memory_config=MC(L1)),
            [T([1, B, qkv], mem=L1)],
            "inferred",
            "conv taps 1..3",
            "x3 " + gh,
        )
        R(
            "ttnn.silu",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, qkv], mem=L1)],
            dict(memory_config=MC(L1)),
            [T([1, B, qkv], mem=L1)],
            "inferred",
            "",
            gh,
        )
        R(
            "ttnn.repeat_interleave",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([B, 4, 128], mem=L1), L(Nv // 4), L(1)],
            {},
            [T([B, Nv, 128], mem=L1)],
            "inferred",
            "q/k head expand Nk->Nv",
            "x2 " + gh,
        )
        R(
            "ttnn.sigmoid",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, Nv], mem=L1)],
            dict(memory_config=MC(L1)),
            [T([1, B, Nv], mem=L1)],
            "inferred",
            "beta",
            gh,
        )
        R(
            "ttnn.add",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, Nv], mem=L1), T([1, 1, Nv])],
            dict(activations=ACT("softplus(1.0,20.0)"), memory_config=MC(L1)),
            [T([1, B, Nv], mem=L1)],
            "inferred",
            "softplus(a + dt_bias)",
            gh,
        )
        R(
            "ttnn.multiply",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, Nv]), T([1, B, Nv], mem=L1)],
            dict(memory_config=MC(L1)),
            [T([1, B, Nv], mem=L1)],
            "inferred",
            "g = -exp(A_log) * softplus(...)",
            gh,
        )
        if not (B in (2, 4) and m is M27):
            # composite recurrent (demo/unit); vLLM path covered separately
            for t, shp in (
                ("q", [B, 1, Nv, 128]),
                ("k", [B, 1, Nv, 128]),
                ("v", [B, 1, Nv, 128]),
                ("beta", [B, 1, Nv]),
                ("g", [B, 1, Nv]),
            ):
                R(
                    "ttnn.typecast",
                    DRA + "ttnn_delta_rule_ops.py",
                    reached,
                    mods,
                    ph,
                    [T(shp, mem=L1), DT("FLOAT32")],
                    {},
                    [T(shp, "FLOAT32", L1)],
                    "inferred",
                    "recurrent_gated_delta_rule_decode_ttnn high_precision: " + t,
                    gh,
                )
            R(
                "ttnn.rms_norm",
                DRA + "ttnn_delta_rule_ops.py",
                reached,
                mods,
                ph,
                [T([B, 1, Nv, 128], "FLOAT32", L1)],
                dict(epsilon=L(1e-6 / 128)),
                [T([B, 1, Nv, 128], "FLOAT32", L1)],
                "inferred",
                "l2_norm_ttnn via rms_norm",
                "x2 " + gh,
            )
            R(
                "ttnn.multiply",
                DRA + "ttnn_delta_rule_ops.py",
                reached,
                mods,
                ph,
                [T([B, 1, Nv, 128], "FLOAT32", L1), L(128**-0.5)],
                dict(memory_config=MC(L1)),
                [T([B, 1, Nv, 128], "FLOAT32", L1)],
                "inferred",
                "l2-norm rescale / q scale",
                "x3 " + gh,
            )
            R(
                "ttnn.to_memory_config",
                DRA + "ttnn_delta_rule_ops.py",
                reached,
                mods,
                ph,
                [T([B, Nv, 128, 128], "FLOAT32"), MC(L1)],
                {},
                [T([B, Nv, 128, 128], "FLOAT32", L1)],
                "inferred",
                "recurrent state to L1",
                gh,
            )
            R(
                "ttnn.multiply",
                DRA + "ttnn_delta_rule_ops.py",
                reached,
                mods,
                ph,
                [T([B, Nv, 128, 128], "FLOAT32", L1), T([B, Nv, 1, 1], "FLOAT32", L1)],
                dict(input_tensor_b_activations=ACT("exp")),
                [T([B, Nv, 128, 128], "FLOAT32", L1)],
                "inferred",
                "h *= exp(g)",
                gh,
            )
            pc = CFG(
                "MatmulMultiCoreReuseProgramConfig",
                compute_with_storage_grid_size=[11, 10],
                in0_block_w=4,
                out_subblock_h=1,
                out_subblock_w=2,
                per_core_M=1,
                per_core_N=4,
            )
            R(
                "ttnn.matmul",
                DRA + "ttnn_delta_rule_ops.py",
                reached,
                mods,
                ph,
                [T([B, Nv, 1, 128], "FLOAT32", L1), T([B, Nv, 128, 128], "FLOAT32", L1)],
                dict(program_config=pc, compute_kernel_config=HIFI2),
                [T([B, Nv, 1, 128], "FLOAT32", L1)],
                "inferred",
                "k_row @ h and q_row @ h",
                "x2 " + gh,
            )
            R(
                "ttnn.subtract",
                DRA + "ttnn_delta_rule_ops.py",
                reached,
                mods,
                ph,
                [T([B, Nv, 1, 128], "FLOAT32", L1), T([B, Nv, 1, 128], "FLOAT32", L1)],
                {},
                [T([B, Nv, 1, 128], "FLOAT32", L1)],
                "inferred",
                "v - k@h",
                gh,
            )
            R(
                "ttnn.matmul",
                DRA + "ttnn_delta_rule_ops.py",
                reached,
                mods,
                ph,
                [T([B, Nv, 128, 1], "FLOAT32", L1), T([B, Nv, 1, 128], "FLOAT32", L1)],
                dict(compute_kernel_config=HIFI2_NOACC),
                [T([B, Nv, 128, 128], "FLOAT32", L1)],
                "inferred",
                "fused_decay_and_write outer product",
                gh,
            )
            R(
                "ttnn.multiply",
                DRA + "ttnn_delta_rule_ops.py",
                reached,
                mods,
                ph,
                [T([B, Nv, 128, 128], "FLOAT32", L1), T([B, Nv, 1, 1], "FLOAT32", L1)],
                {},
                [T([B, Nv, 128, 128], "FLOAT32", L1)],
                "inferred",
                "* beta",
                gh,
            )
            R(
                "ttnn.add",
                DRA + "ttnn_delta_rule_ops.py",
                reached,
                mods,
                ph,
                [T([B, Nv, 128, 128], "FLOAT32", L1), T([B, Nv, 128, 128], "FLOAT32", L1)],
                {},
                [T([B, Nv, 128, 128], "FLOAT32", L1)],
                "inferred",
                "state update",
                gh,
            )
            R(
                "ttnn.copy",
                TT + "gdn/tp.py",
                reached,
                mods,
                ph,
                [T([B, Nv, 128, 128], "FLOAT32", L1), T([B, Nv, 128, 128], "FLOAT32")],
                {},
                [],
                "inferred",
                "write back rec_state",
                gh,
            )
        R(
            "ttnn.rms_norm",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([B, Nv, 1, 128], mem=L1)],
            dict(epsilon=L(1e-6), weight=T([1, 1, 4, 32], layout="ROW_MAJOR"), memory_config=MC(L1)),
            [T([B, Nv, 1, 128], mem=L1)],
            "inferred",
            "gated RMSNorm over head dim (dtype after fp32 recurrence unresolved)",
            gh,
        )
        R(
            "ttnn.silu",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, vd], mem=L1)],
            {},
            [T([1, B, vd], mem=L1)],
            "inferred",
            "silu(z)",
            gh,
        )
        R(
            "ttnn.multiply",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, vd], mem=L1), T([1, B, vd], mem=L1)],
            {},
            [T([1, B, vd], mem=L1)],
            "inferred",
            "o * silu(z)",
            gh,
        )
        op = prog1d(vd, H, 33, 11)
        R(
            "ttnn.linear",
            TT + "tp_common.py; " + TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, B, vd], mem=L1), T([vd, H], "BFLOAT8_B")],
            dict(program_config=op, memory_config=MC(DRAM), compute_kernel_config=HIFI2),
            [T([1, B, H])],
            "inferred",
            "gdn_out 1D decode (33 cores)",
            gh,
        )
        red_scatter(TT + "gdn/tp.py; " + CC + "ccl.py", reached, mods, ph, B, m, notes="GDN out", count=gh)

        # ---------- MLP / MoE decode ----------
        if not is35:
            I = m["inter"]
            R(
                "ttnn.linear",
                TT + "mlp.py",
                reached,
                mods,
                ph,
                [T([1, 1, B, H], mem=L1), T([H, I], "BFLOAT4_B")],
                dict(
                    program_config=prog1d(H, I, 44, 11, act="silu"),
                    memory_config=MC(L1),
                    compute_kernel_config=LOFI_DEC,
                ),
                [T([1, 1, B, I], mem=L1)],
                "inferred",
                "w1 (gate) fused SILU, 44 cores 11x4",
                lh,
            )
            R(
                "ttnn.linear",
                TT + "mlp.py",
                reached,
                mods,
                ph,
                [T([1, 1, B, H], mem=L1), T([H, I], "BFLOAT4_B")],
                dict(program_config=prog1d(H, I, 44, 11), memory_config=MC(L1), compute_kernel_config=LOFI_DEC),
                [T([1, 1, B, I], mem=L1)],
                "inferred",
                "w3 (up)",
                lh,
            )
            R(
                "ttnn.multiply",
                TT + "mlp.py",
                reached,
                mods,
                ph,
                [T([1, 1, B, I], mem=L1), T([1, 1, B, I], mem=L1)],
                dict(memory_config=MC(L1)),
                [T([1, 1, B, I], mem=L1)],
                "inferred",
                "",
                lh,
            )
            R(
                "ttnn.linear",
                TT + "mlp.py",
                reached,
                mods,
                ph,
                [T([1, 1, B, I], mem=L1), T([I, H], "BFLOAT8_B")],
                dict(program_config=prog1d(I, H, 33, 11), memory_config=MC(L1), compute_kernel_config=LOFI_DEC),
                [T([1, 1, B, H], mem=L1)],
                "inferred",
                "w2 (down) 33 cores",
                lh,
            )
            red_scatter(TT + "mlp.py; " + CC + "ccl.py", reached, mods, ph, B, m, inmem=L1, notes="MLP down", count=lh)
        else:
            if B == 1 or reached is not E35:
                pass
        # ---------- final norm + lm_head ----------
        if reached is not None:
            R(
                "ttnn.rms_norm",
                "models/common/rmsnorm.py; " + TT + "model.py",
                reached,
                mods,
                ph,
                [T([1, 1, B, H], mem=EX("lm_head norm sharded grid"))],
                dict(
                    epsilon=L(1e-6),
                    weight=T([1, 1, H // 32, 32], layout="ROW_MAJOR"),
                    program_config=EX("LayerNormShardedMultiCoreProgramConfig(lm_head_core_grid)"),
                    memory_config=MC(DRAM),
                    compute_kernel_config=HIFI2,
                ),
                [T([1, 1, B, H])],
                "unresolved",
                "final norm uses lm_head norm config; grid unresolved; preceded by all_gather of the fractured residual",
                "x1 per step",
            )
            R(
                "ttnn.linear",
                TT + "model.py",
                reached,
                mods,
                ph,
                [T([1, 1, B, H]), T([H, m["vs"]], "BFLOAT8_B")],
                dict(compute_kernel_config=HIFI2, memory_config=MC(DRAM)),
                [T([1, 1, B, m["vs"]])],
                "inferred",
                "vocab-sharded lm_head (248320/4); progcfg auto",
                "x1 per step",
            )

    # demo greedy on-device argmax (B=1)
    ereach = E27 if m is M27 else E35
    R(
        "ttnn.to_layout",
        "models/demos/blackhole/qwen36/demo/text_demo.py",
        ereach,
        mods,
        "decode",
        [T([1, 1, 1, m["vs"]]), LY("ROW_MAJOR")],
        {},
        [T([1, 1, 1, m["vs"]], layout="ROW_MAJOR")],
        "inferred",
        "on-device greedy argmax over local vocab shard",
    )
    R(
        "ttnn.argmax",
        "models/demos/blackhole/qwen36/demo/text_demo.py",
        ereach,
        mods,
        "decode",
        [T([1, 1, 1, m["vs"]], layout="ROW_MAJOR")],
        dict(dim=L(-1), keepdim=L(False)),
        [T([1, 1, 1], "UINT32", layout="ROW_MAJOR")],
        "inferred",
        "",
    )
    R(
        "ttnn.pad",
        "models/demos/blackhole/qwen36/demo/text_demo.py",
        ereach,
        mods,
        "decode",
        [T([1, 1, 1, m["vs"]]), L([1, 1, 1, 1952 * 32]), L([0, 0, 0, 0]), L(-1e30)],
        {},
        [T([1, 1, 1, 62464])],
        "inferred",
        "pad to 1952*32 for 2-stage max",
    )
    R(
        "ttnn.reshape",
        "models/demos/blackhole/qwen36/demo/text_demo.py",
        ereach,
        mods,
        "decode",
        [T([1, 1, 1, 62464]), L([1, 1, 1952, 32])],
        {},
        [T([1, 1, 1952, 32])],
        "inferred",
        "",
    )
    R(
        "ttnn.max",
        "models/demos/blackhole/qwen36/demo/text_demo.py",
        ereach,
        mods,
        "decode",
        [T([1, 1, 1952, 32])],
        dict(dim=L(-1)),
        [T([1, 1, 1952, 1])],
        "inferred",
        "",
    )
    R(
        "ttnn.reshape",
        "models/demos/blackhole/qwen36/demo/text_demo.py",
        ereach,
        mods,
        "decode",
        [T([1, 1, 1952, 1]), L([1, 1, 1, 1952])],
        {},
        [T([1, 1, 1, 1952])],
        "inferred",
        "",
    )
    R(
        "ttnn.max",
        "models/demos/blackhole/qwen36/demo/text_demo.py",
        ereach,
        mods,
        "decode",
        [T([1, 1, 1, 1952])],
        dict(dim=L(-1)),
        [T([1, 1, 1, 1])],
        "inferred",
        "",
    )

    # ======================= PREFILL =======================
    full = [(S, r, "kda") for S, r in pf_full(m)]
    masked = [(S, r, "fir") for S, r in pf_buckets(m)]
    extra = []
    if is35:
        extra = []
    for S, reached, conv in full + masked:
        ph = "prefill"
        pm = L1 if S <= 2048 else DRAM
        # embedding / reshape
        R(
            "ttnn.embedding",
            CC + "embedding.py:70",
            reached,
            mods,
            ph,
            [T([1, S], "UINT32", DRAM, "ROW_MAJOR"), T([248320, df], "BFLOAT16", DRAM, "ROW_MAJOR")],
            dict(layout=LY("TILE"), memory_config=MC(DRAM)),
            [T([1, S, df])],
            "inferred",
            "prefill chunk embedding",
        )
        R(
            "ttnn.reshape",
            TT + "model.py:2486",
            reached,
            mods,
            ph,
            [T([1, S, df]), L([1, 1, S, df])],
            {},
            [T([1, 1, S, df])],
            "inferred",
            "",
        )
        # norms
        dist_norm_prefill(
            CC + "distributed_norm.py",
            reached,
            mods,
            ph,
            S,
            m,
            pm,
            "attention_norm distributed prefill (output stays fractured: fused AGMM gathers)",
        )
        R(
            "ttnn.add",
            TT + "layer.py",
            reached,
            mods,
            ph,
            [T([1, 1, S, df]), T([1, 1, S, df])],
            {},
            [T([1, 1, S, df])],
            "inferred",
            "residual add",
            "x2 per layer " + lh,
        )

        # attention prefill (paged chunked)
        agmm(
            TT + "tp_common.py; " + TT + "attention/tp.py",
            reached,
            mods,
            ph,
            S,
            df,
            m["qkvf"],
            "BFLOAT8_B",
            None,
            pm,
            "wqkv_fused",
            count=ah,
        )
        R(
            "ttnn.Tensor.__getitem__",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, S, m["qkvf"]], mem=pm), SL([0, 1, 1], [0, 1, 1], [0, S, 1], [0, m["qkv3"], 1])],
            {},
            [T([1, 1, S, m["qkv3"]], mem=pm)],
            "inferred",
            "qkv3",
            ah,
        )
        R(
            "ttnn.Tensor.__getitem__",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, S, m["qkvf"]], mem=pm), SL([0, 1, 1], [0, 1, 1], [0, S, 1], [m["qkv3"], m["qkvf"], 1])],
            {},
            [T([1, 1, S, m["gate"]])],
            "inferred",
            "gate",
            ah,
        )
        R(
            "ttnn.experimental.nlp_create_qkv_heads",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, S, m["gate"]], mem=pm), T([1, 1, S, 512], mem=pm)],
            dict(num_heads=L(m["NH"]), num_kv_heads=L(1), transpose_k_heads=L(False), memory_config=MC(pm)),
            [T([1, m["NH"], S, 256], mem=pm), T([1, 1, S, 256], mem=pm), T([1, 1, S, 256], mem=pm)],
            "inferred",
            "_make_heads: q_flat + kv",
            ah,
        )
        for nm, nh in (("q", m["NH"]), ("k", 1)):
            R(
                "ttnn.rms_norm",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [T([1, nh, S, 256], mem=pm)],
                dict(epsilon=L(1e-6), memory_config=MC(pm)),
                [T([1, nh, S, 256], mem=pm)],
                "inferred",
                nm + "_norm",
                ah,
            )
            R(
                "ttnn.multiply",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [T([1, nh, S, 256], mem=pm), T([1, 1, 1, 256])],
                {},
                [T([1, nh, S, 256])],
                "inferred",
                nm + "_norm weight",
                ah,
            )
            R(
                "ttnn.Tensor.__getitem__",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [T([1, nh, S, 256]), SL([0, 1, 1], [0, nh, 1], [0, S, 1], [0, 64, 1])],
                {},
                [T([1, nh, S, 64])],
                "inferred",
                "",
                ah,
            )
            R(
                "ttnn.Tensor.__getitem__",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [T([1, nh, S, 256]), SL([0, 1, 1], [0, nh, 1], [0, S, 1], [64, 256, 1])],
                {},
                [T([1, nh, S, 192])],
                "inferred",
                "",
                ah,
            )
            R(
                "ttnn.experimental.rotary_embedding_hf",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [T([1, nh, S, 64]), T([1, 1, S, 64]), T([1, 1, S, 64])],
                dict(is_decode_mode=L(False), memory_config=MC(L1)),
                [T([1, nh, S, 64], mem=L1)],
                "inferred",
                "",
                ah,
            )
            R(
                "ttnn.concat",
                TT + "attention/rope_tp.py",
                reached,
                mods,
                ph,
                [TL(T([1, nh, S, 64], mem=L1), T([1, nh, S, 192])), L(-1)],
                dict(memory_config=MC(L1)),
                [T([1, nh, S, 256], mem=L1)],
                "inferred",
                "",
                ah,
            )
        for kv in ("k", "v"):
            R(
                "ttnn.experimental.paged_fill_cache",
                TT + "attention/tp.py",
                reached,
                mods,
                ph,
                [
                    T([EX("num_blocks"), 1, 64, 256], "BFLOAT8_B"),
                    T([1, 1, S, 256], mem=L1),
                    T([1, S // 64], "INT32", DRAM, "ROW_MAJOR"),
                ],
                dict(batch_idx=L(0)),
                [],
                "unresolved",
                "chunk page table; block_size assumed 64",
                ah,
            )
        qc = min(128, S)
        R(
            "ttnn.transformer.chunked_scaled_dot_product_attention",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [
                T([1, m["NH"], S, 256], mem=L1),
                T([EX("num_blocks"), 1, 64, 256], "BFLOAT8_B"),
                T([EX("num_blocks"), 1, 64, 256], "BFLOAT8_B"),
            ],
            dict(
                page_table_tensor=T([1, EX("max_blocks_per_user")], "INT32", DRAM, "ROW_MAJOR"),
                chunk_start_idx_tensor=T([1], "INT32", DRAM, "ROW_MAJOR"),
                compute_kernel_config=HIFI2,
                program_config=CFG(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=[11, 10],
                    exp_approx_mode=False,
                    q_chunk_size=qc,
                    k_chunk_size=qc,
                ),
            ),
            [T([1, m["NH"], S, 256])],
            "unresolved",
            "paged cache dims unresolved",
            ah,
        )
        R(
            "ttnn.experimental.nlp_concat_heads",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, m["NH"], S, 256])],
            dict(memory_config=MC(pm)),
            [T([1, 1, S, m["ao"]], mem=pm)],
            "inferred",
            "",
            ah,
        )
        R(
            "ttnn.sigmoid",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, S, m["gate"]])],
            dict(memory_config=MC(pm)),
            [T([1, 1, S, m["gate"]], mem=pm)],
            "inferred",
            "",
            ah,
        )
        R(
            "ttnn.multiply",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, S, m["ao"]], mem=pm), T([1, 1, S, m["gate"]], mem=pm)],
            dict(memory_config=MC(DRAM)),
            [T([1, 1, S, m["ao"]])],
            "inferred",
            "",
            ah,
        )
        wcfg, wconf = prog2d(S, m["ao"], H, best_cols(H), divisor=is35)
        R(
            "ttnn.linear",
            TT + "attention/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, S, m["ao"]]), T([m["ao"], H], "BFLOAT8_B")],
            dict(program_config=wcfg, memory_config=MC(pm), compute_kernel_config=HIFI2),
            [T([1, 1, S, H], mem=pm)],
            wconf,
            "wo prefill create_prefill_mlp_matmul_program_config(max_cols=11)",
            ah,
        )
        red_scatter(
            TT + "tp_common.py; " + CC + "ccl.py",
            reached,
            mods,
            ph,
            S,
            m,
            inmem=pm,
            workers=8 if S > 32 else 2,
            notes="tp_reduce_scatter (wo)",
            count=ah,
        )

        # GDN prefill
        agmm(
            TT + "tp_common.py; " + TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            S,
            df,
            m["qkvzab"],
            "BFLOAT8_B",
            None,
            pm,
            "qkvz|a|b fused",
            count=gh,
        )
        R(
            "ttnn.reshape",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, S, m["qkvzab"]], mem=pm), L([1, S, m["qkvzab"]])],
            {},
            [T([1, S, m["qkvzab"]], mem=pm)],
            "inferred",
            "",
            gh,
        )
        for nm, a0, a1, mm in (("qkv", 0, qkv, pm), ("z", qkv, m["qkvz"], DRAM), ("ab", m["qkvz"], m["qkvzab"], pm)):
            R(
                "ttnn.Tensor.__getitem__",
                TT + "gdn/tp.py",
                reached,
                mods,
                ph,
                [T([1, S, m["qkvzab"]], mem=pm), SL([0, 1, 1], [0, S, 1], [a0, a1, 1])],
                {},
                [T([1, S, a1 - a0], mem=mm)],
                "inferred",
                nm,
                gh,
            )
        if conv == "kda":
            R(
                "ttnn.experimental.kda.qkv_causal_conv1d_silu",
                TT + "gdn/tp.py",
                reached,
                mods,
                ph,
                [T([1, S, qkv]), T([1, 3, qkv], layout="ROW_MAJOR")] + [T([1, 1, qkv])] * 4 + [L(kd), L(kd), L(vd)],
                dict(
                    program_config=CFG("QkvCausalConv1dSiluProgramConfig", channel_chunk_size=512),
                    actual_start=T([1], "UINT32", DRAM, "ROW_MAJOR"),
                    predecessor_carry=T([1, 3, qkv], layout="ROW_MAJOR"),
                    memory_config=MC(DRAM),
                ),
                [T([1, S, qkv])],
                "inferred",
                "KDA causal conv1d + silu for full 2048 chunks (chunk trace); history RM",
                gh,
            )
            R(
                "ttnn.to_layout",
                TT + "gdn/tp.py",
                reached,
                mods,
                ph,
                [T([1, 3, qkv]), LY("ROW_MAJOR")],
                {},
                [T([1, 3, qkv], layout="ROW_MAJOR")],
                "inferred",
                "conv history to RM",
                gh,
            )
            R(
                "ttnn.to_layout",
                TT + "gdn/tp.py",
                reached,
                mods,
                ph,
                [T([1, 3, qkv], layout="ROW_MAJOR"), LY("TILE")],
                {},
                [T([1, 3, qkv])],
                "inferred",
                "new conv state back to TILE",
                gh,
            )
        else:
            R(
                "ttnn.concat",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py",
                reached,
                mods,
                ph,
                [TL(T([1, 3, qkv]), T([1, S, qkv])), L(1)],
                {},
                [T([1, S + 3, qkv])],
                "inferred",
                "_causal_conv1d_fir (masked bucket path)",
                gh,
            )
            R(
                "ttnn.matmul",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py",
                reached,
                mods,
                ph,
                [T([1, 3, 3 + S]), T([1, S + 3, qkv])],
                dict(memory_config=MC(DRAM)),
                [T([1, 3, qkv])],
                "inferred",
                "conv_select new conv state",
                gh,
            )
            R(
                "ttnn.addcmul",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py",
                reached,
                mods,
                ph,
                [T([1, S, qkv]), T([1, S, qkv]), T([1, 1, qkv])],
                {},
                [T([1, S, qkv])],
                "inferred",
                "FIR tap MAC",
                "x3 " + gh,
            )
            R(
                "ttnn.multiply",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py",
                reached,
                mods,
                ph,
                [T([1, S, qkv]), T([1, 1, qkv])],
                {},
                [T([1, S, qkv])],
                "inferred",
                "FIR tap0",
                gh,
            )
            R(
                "ttnn.silu",
                "models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py",
                reached,
                mods,
                ph,
                [T([1, S, qkv])],
                dict(memory_config=MC(DRAM)),
                [T([1, S, qkv])],
                "inferred",
                "",
                gh,
            )
            for nm, shp, dt in (
                ("beta/g", [1, S, Nv], "FLOAT32"),
                ("q/k", [1, S, kd], "BFLOAT16"),
                ("v", [1, S, vd], "BFLOAT16"),
            ):
                R(
                    "ttnn.multiply",
                    TT + "gdn/fused_chunk.py",
                    reached,
                    mods,
                    ph,
                    [T(shp, dt), T([1, S, 1], dt)],
                    dict(memory_config=MC(DRAM)),
                    [T(shp, dt)],
                    "inferred",
                    "mask_delta_inputs " + nm,
                    gh,
                )
        R(
            "ttnn.sigmoid",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, S, Nv])],
            {},
            [T([1, S, Nv])],
            "inferred",
            "beta",
            gh,
        )
        R(
            "ttnn.add",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, S, Nv]), T([1, 1, Nv])],
            dict(activations=ACT("softplus(1.0,20.0)")),
            [T([1, S, Nv])],
            "inferred",
            "",
            gh,
        )
        R(
            "ttnn.multiply",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, 1, Nv]), T([1, S, Nv])],
            {},
            [T([1, S, Nv])],
            "inferred",
            "g",
            gh,
        )
        R(
            "ttnn.transformer.chunk_gated_delta_rule",
            TT + "gdn/fused_chunk.py",
            reached,
            mods,
            ph,
            [T([1, S, kd]), T([1, S, kd]), T([1, S, vd]), T([1, S, Nv], "FLOAT32"), T([1, S, Nv], "FLOAT32")],
            dict(
                scale=L(128**-0.5),
                initial_state=T([1, Nv, 128, 128], "FLOAT32"),
                output_final_state=L(True),
                chunk_size=L(32),
                output_head_major=L(True),
                program_config=L(None),
                eye=T([1, 1, 32, 32], "FLOAT32"),
                tril=T([1, 1, 32, 32], "FLOAT32"),
                ones=T([1, 1, 32, 32], "FLOAT32"),
                masks=T([1, 1, 32, 96], "FLOAT32"),
            ),
            [T([Nv, S, 128]), T([1, Nv, 128, 128], "FLOAT32")],
            "inferred",
            "fused chunked delta rule; dtypes of beta/g assumed fp32",
            gh,
        )
        R(
            "ttnn.copy",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, Nv, 128, 128], "FLOAT32"), T([1, Nv, 128, 128], "FLOAT32")],
            {},
            [],
            "inferred",
            "final state writeback",
            gh,
        )
        R(
            "ttnn.rms_norm",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([Nv, S, 128])],
            dict(epsilon=L(1e-6), weight=T([1, 1, 4, 32], layout="ROW_MAJOR"), memory_config=MC(L1)),
            [T([Nv, S, 128], mem=L1)],
            "inferred",
            "_prefill_out_tail",
            gh,
        )
        R(
            "ttnn.experimental.nlp_concat_heads",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, Nv, S, 128], mem=L1)],
            dict(memory_config=MC(L1)),
            [T([1, 1, S, vd], mem=L1)],
            "inferred",
            "",
            gh,
        )
        R(
            "ttnn.silu",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, S, vd])],
            {},
            [T([1, S, vd])],
            "inferred",
            "silu(z)",
            gh,
        )
        R(
            "ttnn.multiply",
            TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            [T([1, S, vd], mem=L1), T([1, S, vd])],
            dict(dtype=DT("BFLOAT16"), memory_config=MC(L1)),
            [T([1, S, vd], mem=L1)],
            "inferred",
            "",
            gh,
        )
        agmm(
            TT + "tp_common.py; " + TT + "gdn/tp.py",
            reached,
            mods,
            ph,
            S,
            vd,
            df * 4 // 4,
            "BFLOAT8_B",
            None,
            L1,
            "out_colpar (column-parallel out proj, K gathered = 4*vd)",
            count=gh,
        )

        # MLP prefill (dense 27B)
        if not is35:
            I = m["inter"]
            agmm(
                TT + "tp_common.py; " + TT + "mlp.py",
                reached,
                mods,
                ph,
                S,
                df,
                2 * I,
                "BFLOAT4_B",
                None,
                pm,
                "all_gather_swiglu_prefill (gate|up fused, swiglu); default cfg (tuned table key misses)",
                swiglu=True,
                count=lh,
            )
            c2, conf2 = prog2d(S, I, H, best_cols(H))
            R(
                "ttnn.linear",
                TT + "mlp.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, I], mem=pm), T([I, H], "BFLOAT8_B")],
                dict(program_config=c2, memory_config=MC(pm), compute_kernel_config=LOFI_DEC),
                [T([1, 1, S, H], mem=pm)],
                conf2,
                "w2 prefill",
                lh,
            )
            red_scatter(
                TT + "tp_common.py; " + CC + "ccl.py",
                reached,
                mods,
                ph,
                S,
                m,
                inmem=pm,
                workers=8,
                notes="MLP down tp_reduce_scatter",
                count=lh,
            )
        # final norm + logits
        if conv == "fir":
            R(
                "ttnn.matmul",
                TT + "model.py",
                reached,
                mods,
                ph,
                [T([1, 1, 1, S]), T([1, 1, S, df])],
                {},
                [T([1, 1, 1, df])],
                "inferred",
                "masked-bucket last-row selector",
                "x1 per prefill",
            )
            dist_norm_prefill(CC + "distributed_norm.py", reached, mods, ph, 1, m, DRAM, "final norm")
            all_gather(
                CC + "distributed_norm.py", reached, mods, ph, [1, 1, 1, df], 3, DRAM, notes="final norm output gather"
            )
            R(
                "ttnn.linear",
                TT + "model.py",
                reached,
                mods,
                ph,
                [T([1, 1, 1, H]), T([H, m["vs"]], "BFLOAT8_B")],
                dict(compute_kernel_config=HIFI2, memory_config=MC(DRAM)),
                [T([1, 1, 1, m["vs"]])],
                "inferred",
                "prefill lm_head (1 row)",
            )

    # ======================= MoE (35B) =======================
    if is35:
        for S, reached, ph, mesh in (
            (1, E35 + U_MOE, "decode", MESH4),
            (8, U_MOE, "decode", MESH4),
            (32, U_MOE, "prefill", MESH4),
            (256, U_MOE, "prefill", MESH4),
            (512, U_MOE + E35, "prefill", MESH4),
            (128, E35, "prefill", MESH4),
            (1024, E35, "prefill", MESH4),
            (2048, E35, "prefill", MESH4),
            (1, U_MOE1, "decode", MESH1),
            (32, U_MOE1, "prefill", MESH1),
        ):
            nE = 64 if mesh is MESH4 else 256
            hx = H
            R(
                "ttnn.linear",
                TT + "moe/router.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, hx]), T([hx, 256])],
                dict(compute_kernel_config=HIFI2),
                [T([1, 1, S, 256])],
                "inferred",
                "router (replicated input, all experts)",
                lh,
            )
            R(
                "ttnn.softmax",
                TT + "moe/router.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, 256])],
                dict(dim=L(-1)),
                [T([1, 1, S, 256])],
                "inferred",
                "",
                lh,
            )
            R(
                "ttnn.topk",
                TT + "moe/router.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, 256]), L(8)],
                {},
                [T([1, 1, S, 8]), T([1, 1, S, 8], "UINT16")],
                "inferred",
                "",
                lh,
            )
            R(
                "ttnn.sum",
                TT + "moe/router.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, 8])],
                dict(dim=L(-1), keepdim=L(True)),
                [T([1, 1, S, 1])],
                "inferred",
                "",
                lh,
            )
            R(
                "ttnn.divide",
                TT + "moe/router.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, 8]), T([1, 1, S, 1])],
                {},
                [T([1, 1, S, 8])],
                "inferred",
                "renormalize top-k",
                lh,
            )
            R(
                "ttnn.zeros_like",
                TT + "moe/router.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, 256])],
                {},
                [T([1, 1, S, 256])],
                "inferred",
                "",
                lh,
            )
            R(
                "ttnn.scatter",
                TT + "moe/router.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, 256]), L(-1), T([1, 1, S, 8], "UINT16"), T([1, 1, S, 8])],
                {},
                [T([1, 1, S, 256])],
                "inferred",
                "dense routing weights",
                lh,
            )
            if mesh is MESH4:
                R(
                    "ttnn.mesh_partition",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, 1, S, 256]), L(3)],
                    dict(cluster_axis=L(1)),
                    [T([1, 1, S, 64])],
                    "inferred",
                    "slice local experts' routing columns",
                    lh,
                    ccl=ring(3),
                )
            spm = "sparse_matmul program config from _build_sparse_matmul_config (unresolved)"
            if ph == "decode":
                R(
                    "ttnn.to_layout",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, 1, S, nE]), LY("ROW_MAJOR")],
                    {},
                    [T([1, 1, S, nE], layout="ROW_MAJOR")],
                    "inferred",
                    "sparsity mask (max over rows if B>1)",
                    lh,
                )
                R(
                    "ttnn.sparse_matmul",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, 1, S, hx], mem=L1), T([1, nE, hx, 1024], "BFLOAT4_B")],
                    dict(
                        sparsity=T([1, 1, 1, nE], layout="ROW_MAJOR"),
                        nnz=EX("num active experts"),
                        memory_config=MC(L1),
                        output_tile=L([32, 32]),
                        program_config=EX(spm),
                        dtype=DT("BFLOAT16"),
                    ),
                    [T([1, nE, S, 1024], mem=L1)],
                    "unresolved",
                    "gate_up experts; nnz runtime; expert-parallel 64/device",
                    lh,
                )
                R(
                    "ttnn.swiglu",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, nE, S, 1024])],
                    dict(dim=L(-1)),
                    [T([1, nE, S, 512])],
                    "inferred",
                    "",
                    lh,
                )
                R(
                    "ttnn.sparse_matmul",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, nE, S, 512]), T([1, nE, 512, hx], "BFLOAT8_B")],
                    dict(
                        sparsity=T([1, 1, 1, nE], layout="ROW_MAJOR"),
                        is_input_a_sparse=L(True),
                        program_config=EX(spm),
                        dtype=DT("BFLOAT16"),
                    ),
                    [T([1, nE, S, hx])],
                    "unresolved",
                    "down experts",
                    lh,
                )
                R(
                    "ttnn.permute",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, nE, S, hx]), L([0, 2, 1, 3])],
                    {},
                    [T([1, S, nE, hx])],
                    "inferred",
                    "",
                    lh,
                )
                R(
                    "ttnn.multiply",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, S, nE, hx]), T([1, S, nE, 1])],
                    {},
                    [T([1, S, nE, hx])],
                    "inferred",
                    "weight by routing",
                    lh,
                )
                R(
                    "ttnn.sum",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, S, nE, hx])],
                    dict(dim=L(1)),
                    [T([1, nE, hx])],
                    "unresolved",
                    "sum over experts (dim per source, shape ambiguous)",
                    lh,
                )
            else:
                C = min(S, 512)
                R(
                    "ttnn.reshape",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, 1, C, hx]), L([1, C // 32, 32, hx])],
                    {},
                    [T([1, C // 32, 32, hx])],
                    "inferred",
                    "prefill chunk <=512",
                    lh,
                )
                R(
                    "ttnn.sparse_matmul",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, C // 32, 32, hx]), T([1, nE, hx, 1024], "BFLOAT4_B")],
                    dict(
                        sparsity=T([1, 1, 1, nE], layout="ROW_MAJOR"),
                        nnz=L(nE),
                        memory_config=MC(DRAM),
                        output_tile=L([32, 32]),
                        program_config=EX(spm),
                        dtype=DT("BFLOAT16"),
                    ),
                    [T([C // 32, nE, 32, 1024])],
                    "unresolved",
                    "prefill: all-ones sparsity, nnz=num local experts",
                    lh,
                )
                R(
                    "ttnn.swiglu",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([C // 32, nE, 32, 1024])],
                    dict(dim=L(-1)),
                    [T([C // 32, nE, 32, 512])],
                    "inferred",
                    "",
                    lh,
                )
                R(
                    "ttnn.sparse_matmul",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([C // 32, nE, 32, 512]), T([1, nE, 512, hx], "BFLOAT8_B")],
                    dict(
                        sparsity=T([1, 1, 1, nE], layout="ROW_MAJOR"),
                        nnz=L(nE),
                        is_input_a_sparse=L(True),
                        program_config=EX(spm),
                        dtype=DT("BFLOAT16"),
                    ),
                    [T([C // 32, nE, 32, hx])],
                    "unresolved",
                    "",
                    lh,
                )
                R(
                    "ttnn.permute",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, nE, C, hx]), L([0, 3, 2, 1])],
                    {},
                    [T([1, hx, C, nE])],
                    "unresolved",
                    "",
                    lh,
                )
                R(
                    "ttnn.experimental.fast_reduce_nc",
                    TT + "moe/experts.py",
                    reached,
                    mods,
                    ph,
                    [T([1, nE, C, hx])],
                    dict(dims=L([1])),
                    [T([1, 1, C, hx])],
                    "unresolved",
                    "sum over experts",
                    lh,
                )
                if S > 512:
                    R(
                        "ttnn.split",
                        TT + "moe/experts.py",
                        reached,
                        mods,
                        ph,
                        [T([1, 1, S, hx]), L(512), L(2)],
                        {},
                        [T([1, 1, 512, hx])],
                        "inferred",
                        "",
                        lh,
                    )
                    R(
                        "ttnn.concat",
                        TT + "moe/experts.py",
                        reached,
                        mods,
                        ph,
                        [TL(*[T([1, 1, 512, hx])] * (S // 512)), L(2)],
                        {},
                        [T([1, 1, S, hx])],
                        "inferred",
                        "",
                        lh,
                    )
            if mesh is MESH4:
                red_scatter(
                    TT + "moe/experts.py; " + CC + "ccl.py",
                    reached,
                    mods,
                    ph,
                    S,
                    m,
                    notes="MoE routed experts",
                    count=lh,
                )
            # shared expert
            R(
                "ttnn.linear",
                TT + "moe/shared.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, hx]), T([hx, 1])],
                {},
                [T([1, 1, S, 1])],
                "inferred",
                "shared expert gate",
                lh,
            )
            R(
                "ttnn.sigmoid",
                TT + "moe/shared.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, 1])],
                {},
                [T([1, 1, S, 1])],
                "inferred",
                "",
                lh,
            )
            si = 512 // 4 if mesh is MESH4 else 512
            R(
                "ttnn.linear",
                TT + "mlp.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, hx]), T([hx, si], "BFLOAT4_B")],
                dict(compute_kernel_config=LOFI_DEC),
                [T([1, 1, S, si])],
                "inferred",
                "shared expert gate/up (x2); progcfg prefill if S>32 else 1D decode (unresolved fields)",
                lh,
            )
            R(
                "ttnn.linear",
                TT + "mlp.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, si]), T([si, hx], "BFLOAT8_B")],
                dict(compute_kernel_config=LOFI_DEC),
                [T([1, 1, S, hx])],
                "inferred",
                "shared expert down",
                lh,
            )
            R(
                "ttnn.multiply",
                TT + "moe/shared.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, hx]), T([1, 1, S, 1])],
                {},
                [T([1, 1, S, hx])],
                "inferred",
                "",
                lh,
            )
            R(
                "ttnn.add",
                TT + "moe/moe.py",
                reached,
                mods,
                ph,
                [T([1, 1, S, hx]), T([1, 1, S, hx])],
                {},
                [T([1, 1, S, hx])],
                "inferred",
                "routed + shared",
                lh,
            )
            if mesh is MESH4 and ph == "prefill":
                all_gather(
                    CC + "distributed_norm.py",
                    reached,
                    mods,
                    ph,
                    [1, 1, S, df],
                    3,
                    L1 if S <= 2048 else DRAM,
                    notes="ffn_norm post-norm gather (MoE needs replicated input)",
                    count=lh,
                )

# ======================= vLLM gdn_decode_step (27B) =======================
for B in (1, 2, 4, 8):
    m = M27
    R(
        "ttnn.experimental.gdn.gdn_decode_step",
        TT + "gdn/tp.py",
        [U_DB[0]],
        [m["name"]],
        "decode",
        [T([1, B, m["qkvzab"]], mem=L1), EX("GdnBlockState pages (conv window + fp32 rec state)")],
        dict(fast_mode=EX("model_config"), fp32_state=L(True), state_page_idx=T([B], "INT32", DRAM, "ROW_MAJOR")),
        [T([1, B, m["vd"]], mem=L1)],
        "unresolved",
        "vLLM block-state GDN decode (_forward_decode_blocks); state layout unresolved",
        "x 48 GDN layers x widths",
    )

# ======================= test_fused_recurrent_gdn (1x1) =======================
H32 = 32
for B, Tt, HV, rf in [
    (1, 1, 32, "test_composite_decode_matches_fla_naive"),
    (1, 1, 32, "test_fused_decode_matches_fla_naive"),
    (1, 1, 32, "test_fused_decode_no_initial_state"),
    (1, 4, 32, "test_fused_verify_matches_fla_naive[K3]"),
    (1, 5, 32, "test_fused_verify_matches_fla_naive[K4]"),
    (3, 4, 32, "test_fused_verify_batched_matches_fla_naive"),
    (2, 8, 32, "test_fused_verify_batched_matches_fla_naive"),
    (8, 4, 8, "test_fused_verify_batched_matches_fla_naive"),
    (1, 12, 12, "test_fused_verify_batched_matches_fla_naive"),
    (2, 12, 12, "test_fused_verify_batched_matches_fla_naive"),
]:
    reached = [U_FR + "::" + rf]
    mods = ["qwen3.6-27b"]
    if rf.startswith("test_composite"):
        R(
            "ttnn.matmul",
            DRA + "ttnn_delta_rule_ops.py",
            reached,
            mods,
            "decode",
            [T([B, HV, 1, 128], "FLOAT32"), T([B, HV, 128, 128], "FLOAT32", L1)],
            dict(compute_kernel_config=HIFI2),
            [T([B, HV, 1, 128], "FLOAT32")],
            "inferred",
            "composite recurrent decode (H=32 test dims)",
            mesh=MESH1,
        )
        continue
    R(
        "ttnn.typecast",
        DRA + "ttnn_delta_rule_ops.py",
        reached,
        mods,
        "decode",
        [T([B, Tt, HV, 128], "FLOAT32"), DT("FLOAT32")],
        {},
        [T([B, Tt, HV, 128], "FLOAT32")],
        "inferred",
        "high_precision typecast (inputs already fp32)",
        mesh=MESH1,
    )
    R(
        "ttnn.rms_norm",
        DRA + "ttnn_delta_rule_ops.py",
        reached,
        mods,
        "decode",
        [T([B, Tt, HV, 128], "FLOAT32")],
        dict(epsilon=L(1e-6 / 128)),
        [T([B, Tt, HV, 128], "FLOAT32")],
        "inferred",
        "l2_norm_ttnn",
        mesh=MESH1,
    )
    kw = dict(
        scale=L(128**-0.5),
        initial_state=T([Tt * B * HV if Tt > 1 else B * HV, 128, 128], "FLOAT32")
        if "no_initial" not in rf
        else L(None),
        output_per_token_state=L(Tt > 1),
    )
    R(
        "ttnn.transformer.fused_recurrent_gated_delta_rule",
        DRA + "ttnn_delta_rule_ops.py:626",
        reached,
        mods,
        "decode" if Tt == 1 else "spec_verify",
        [
            T([B, Tt, HV, 128], "FLOAT32"),
            T([B, Tt, HV, 128], "FLOAT32"),
            T([B, Tt, HV, 128], "FLOAT32"),
            T([B, Tt, HV], "FLOAT32"),
            T([B, Tt, HV], "FLOAT32"),
        ],
        kw,
        [T([B, Tt, HV, 128], "FLOAT32")],
        "inferred",
        "fp32 DRAM replicated inputs (H=DK=DV per test constants); state ring shape per docstring [T*BH,K,V]",
        mesh=MESH1,
    )

# spec verify on 27B model (TP4): fused_recurrent ring mode
for B, K in ((1, 3), (8, 3)):
    m = M27
    Tt = K + 1
    R(
        "ttnn.transformer.fused_recurrent_gated_delta_rule",
        DRA + "ttnn_delta_rule_ops.py:626; " + TT + "gdn/tp.py:2410",
        U_SPEC + U_MTP,
        [m["name"]],
        "spec_verify",
        [T([B, Tt, m["Nv"], 128], "FLOAT32")] * 3 + [T([B, Tt, m["Nv"]], "FLOAT32")] * 2,
        dict(
            scale=L(128**-0.5),
            initial_state=T([Tt * B * m["Nv"], 128, 128], "FLOAT32"),
            output_per_token_state=L(True),
            initial_state_block_idx=T([B * m["Nv"]], "UINT32", DRAM, "ROW_MAJOR"),
        ),
        [T([B, Tt, m["Nv"], 128], "FLOAT32")],
        "unresolved",
        "forward_verify_recurrent ring mode; K (draft len) assumed 3 (test_spec_batched B=8 K=3; single-user K default unverified)",
        "x 48 GDN layers x verify steps",
    )

# ======================= MTP / spec (27B) =======================
m = M27
for B in (1, 8):
    rr = U_MTP + U_SPEC
    R(
        "ttnn.concat",
        TT + "mtp.py",
        rr,
        [m["name"]],
        "spec_draft",
        [TL(T([1, 1, B, m["H"]]), T([1, 1, B, m["H"]])), L(-1)],
        {},
        [T([1, 1, B, 2 * m["H"]])],
        "unresolved",
        "_fuse: concat [emb, hidden] -> fc; whether operands are gathered or fractured unverified",
    )
    R(
        "ttnn.linear",
        TT + "mtp.py",
        rr,
        [m["name"]],
        "spec_draft",
        [T([1, 1, B, 2 * m["H"]]), T([2 * m["H"], m["dfrac"]], "BFLOAT8_B")],
        {},
        [T([1, 1, B, m["dfrac"]])],
        "unresolved",
        "MTP fc (column-sharded) ",
    )
    R(
        "ttnn.untilize",
        TT + "mtp.py",
        rr,
        [m["name"]],
        "spec_draft",
        [T([1, 1, B, m["vs"]])],
        {},
        [T([1, 1, B, m["vs"]], layout="ROW_MAJOR")],
        "inferred",
        "argmax_last",
    )
    R(
        "ttnn.argmax",
        TT + "mtp.py",
        rr,
        [m["name"]],
        "spec_draft",
        [T([1, 1, B, m["vs"]], layout="ROW_MAJOR")],
        dict(dim=L(-1)),
        [T([1, 1, B], "UINT32", layout="ROW_MAJOR")],
        "inferred",
        "local-shard argmax (_argmax_sharded)",
    )
    R(
        "ttnn.mesh_partition",
        TT + "mtp.py",
        rr,
        [m["name"]],
        "spec_draft",
        [T([1, 1, B, m["H"]]), L(3)],
        dict(cluster_axis=L(1)),
        [T([1, 1, B, m["dfrac"]])],
        "inferred",
        "",
        ccl=ring(3),
    )
    R(
        "ttnn.all_gather",
        TT + "spec_argmax_fused.py",
        rr,
        [m["name"]],
        "spec_verify",
        [T([1, 1, B, 32])],
        dict(dim=L(3)),
        [T([1, 1, B, 128])],
        "unresolved",
        "per-shard argmax candidates gathered before generic_op pick",
        ccl=ring(3),
    )
    R(
        "ttnn.topk",
        TT + "spec_sample.py",
        rr,
        [m["name"]],
        "spec_verify",
        [T([1, 1, B * 4, m["vs"]]), EX("k (sampling top_k)")],
        dict(largest=L(True), sorted=L(True)),
        [],
        "unresolved",
        "spec sampling topk on local vocab shard",
    )
    R(
        "ttnn.sampling",
        TT + "spec_sample.py",
        rr,
        [m["name"]],
        "spec_verify",
        [EX("gathered topk values"), EX("gathered topk indices")],
        dict(k=EX("k"), p=EX("p"), temp=EX("temp")),
        [],
        "unresolved",
        "",
    )
    R(
        "ttnn.manual_seed",
        TT + "spec_sample.py",
        rr,
        [m["name"]],
        "spec_verify",
        [EX("seeds")],
        {},
        [],
        "unresolved",
        "",
    )

# ======================= on-device sampling module (decode bucketing) =======================
for B in (1, 2, 4, 8):
    rr = [U_DB[1], U_DB[0]]
    all_gather(
        "models/common/sampling/tt_sampling.py",
        rr,
        ["qwen3.6-27b"],
        "decode",
        [1, 1, 32, 32],
        3,
        DRAM,
        notes="tt_sampling gathers per-device top-k candidates; shapes unresolved",
        conf="unresolved",
    )
    R(
        "ttnn.topk",
        "models/common/sampling/tt_sampling.py",
        rr,
        ["qwen3.6-27b"],
        "decode",
        [T([1, 1, 32, 62080]), EX("max_top_k")],
        dict(dim=L(-1), largest=L(True), sorted=L(True)),
        [],
        "unresolved",
        "user rows padded to 32",
    )
    R(
        "ttnn.sampling",
        "models/common/sampling/tt_sampling.py",
        rr,
        ["qwen3.6-27b"],
        "decode",
        [T([1, 1, 32, EX("4*max_top_k")]), T([1, 1, 32, EX("4*max_top_k")], "INT32", layout="ROW_MAJOR")],
        dict(k=T([32], "UINT32", layout="ROW_MAJOR"), p=T([32]), temp=T([32])),
        [],
        "unresolved",
        "",
    )

# ======================= Vision (27B) =======================
VS = EX("padded patch seq (mult of 2048; e.g. 14336)")
VSn = 14336
vm = ["qwen3.6-27b"]
for reached, S, nm in ((U_VB + [VD], VSn, "vision"),):
    ph = "vision"
    all_gather(
        TT + "vision/",
        reached,
        vm,
        ph,
        [1, 1, S, 288],
        3,
        DRAM,
        notes="DistributedLayerNorm gather (hidden 1152 / 4)",
        conf="unresolved",
    )
    R(
        "ttnn.layer_norm",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 1, S, 1152])],
        dict(weight=T([1152]), bias=T([1152]), epsilon=L(1e-6), compute_kernel_config=HIFI4),
        [T([1, 1, S, 1152])],
        "unresolved",
        "S = image-dependent padded seq",
        "x2 per block x 27 blocks",
    )
    R(
        "ttnn.linear",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 1, S, 1152]), T([1152, 1152], "BFLOAT8_B")],
        {},
        [T([1, 1, S, 1152])],
        "unresolved",
        "qkv (4 heads/dev x 3 x 96 padded); bias added via +",
        "per block",
    )
    R(
        "ttnn.add",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 1, S, 1152]), T([1, 1, 1, 1152])],
        {},
        [T([1, 1, S, 1152])],
        "unresolved",
        "bias / residual adds",
        "per block",
    )
    R(
        "ttnn.experimental.nlp_create_qkv_heads",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 1, S, 1152])],
        dict(num_heads=L(4), num_kv_heads=L(4), transpose_k_heads=L(False)),
        [T([1, 4, S, 96])] * 3,
        "unresolved",
        "",
        "per block",
    )
    R(
        "ttnn.experimental.rotary_embedding_llama",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 4, S, 96]), T([1, 1, S, 96]), T([1, 1, S, 96]), T([1, 1, 32, 32])],
        dict(is_decode_mode=L(False)),
        [T([1, 4, S, 96])],
        "unresolved",
        "",
        "x2 per block",
    )
    R(
        "ttnn.typecast",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 4, S, 96]), DT("BFLOAT8_B")],
        {},
        [T([1, 4, S, 96], "BFLOAT8_B")],
        "unresolved",
        "",
        "x3 per block",
    )
    R(
        "ttnn.transformer.scaled_dot_product_attention",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 4, S, 96], "BFLOAT8_B")] * 3,
        dict(is_causal=L(False), scale=L(72**-0.5), cu_window_seqlens=EX("window seqlens")),
        [T([1, 4, S, 96])],
        "unresolved",
        "",
        "per block",
    )
    R(
        "ttnn.experimental.nlp_concat_heads",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 4, S, 96])],
        {},
        [T([1, 1, S, 384])],
        "unresolved",
        "",
        "per block",
    )
    R(
        "ttnn.linear",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 1, S, 384]), T([384, 1152], "BFLOAT8_B")],
        {},
        [T([1, 1, S, 1152])],
        "unresolved",
        "wo",
        "per block",
    )
    R(
        "ttnn.linear",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, S // 1024, 1024, 1152]), T([1152, 1088], "BFLOAT8_B")],
        dict(activation=L("gelu")),
        [T([1, S // 1024, 1024, 1088])],
        "unresolved",
        "fc1 (4352/4) + bias, gelu",
        "per block",
    )
    R(
        "ttnn.linear",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, S // 1024, 1024, 1088]), T([1088, 1152], "BFLOAT8_B")],
        {},
        [T([1, S // 1024, 1024, 1152])],
        "unresolved",
        "fc2",
        "per block",
    )
    R(
        "ttnn.experimental.reduce_scatter_minimal_async",
        CC + "ccl.py",
        reached,
        vm,
        ph,
        [T([1, 1, S, 1152], "BFLOAT8_B")],
        dict(dim=L(3), num_links=EX("get_num_links(0)"), topology=L("Ring")),
        [T([1, 1, S, 288], "BFLOAT8_B")],
        "unresolved",
        "tt_all_reduce of attn/MLP partials (ccl_dtype bf8)",
        "x2 per block",
        ccl=ring(3),
    )
    R(
        "ttnn.reshape",
        TT + "vision/",
        reached,
        vm,
        ph,
        [T([1, 1, S, 1152]), L([1, S // 1024, 1024, -1])],
        {},
        [T([1, S // 1024, 1024, 1152])],
        "unresolved",
        "",
        "per block",
    )
# patch merger
for reached in (U_PM + [VD],):
    S = 14308 // 4 * 4
    R(
        "ttnn.layer_norm",
        TT + "vision/",
        reached,
        vm,
        "vision",
        [T([1, 1, S, 1152])],
        dict(epsilon=L(1e-6), compute_kernel_config=HIFI4),
        [T([1, 1, S, 1152])],
        "unresolved",
        "merger ln_q",
    )
    R(
        "ttnn.to_layout",
        TT + "vision/",
        reached,
        vm,
        "vision",
        [T([1, 1, S, 1152]), LY("ROW_MAJOR")],
        {},
        [T([1, 1, S, 1152], layout="ROW_MAJOR")],
        "unresolved",
        "",
    )
    R(
        "ttnn.reshape",
        TT + "vision/",
        reached,
        vm,
        "vision",
        [T([1, 1, S, 1152], layout="ROW_MAJOR"), L([1, 1, -1, 4608])],
        {},
        [T([1, 1, S // 4, 4608], layout="ROW_MAJOR")],
        "unresolved",
        "spatial merge 2x2",
    )
    R(
        "ttnn.to_layout",
        TT + "vision/",
        reached,
        vm,
        "vision",
        [T([1, 1, S // 4, 4608], layout="ROW_MAJOR"), LY("TILE")],
        {},
        [T([1, 1, S // 4, 4608])],
        "unresolved",
        "",
    )
    R(
        "ttnn.linear",
        TT + "vision/",
        reached,
        vm,
        "vision",
        [T([1, 1, S // 4, 4608]), T([4608, 1152], "BFLOAT8_B")],
        dict(activation=L("gelu")),
        [T([1, 1, S // 4, 1152])],
        "unresolved",
        "merger fc1 (4608/4 per dev) + bias",
    )
    R(
        "ttnn.linear",
        TT + "vision/",
        reached,
        vm,
        "vision",
        [T([1, 1, S // 4, 1152]), T([1152, 5120], "BFLOAT8_B")],
        {},
        [T([1, 1, S // 4, 5120])],
        "unresolved",
        "merger fc2 (row-parallel)",
    )
    R(
        "ttnn.experimental.reduce_scatter_minimal_async",
        CC + "ccl.py",
        reached,
        vm,
        "vision",
        [T([1, 1, S // 4, 5120])],
        dict(dim=L(3), topology=L("Ring")),
        [T([1, 1, S // 4, 1280])],
        "unresolved",
        "",
        ccl=ring(3),
    )
R(
    "ttnn.where",
    TT + "model.py:531",
    [VD],
    vm,
    "prefill",
    [T([1, 1, 2048, 1280]), T([1, 1, 2048, 1280]), T([1, 1, 2048, 1280])],
    {},
    [T([1, 1, 2048, 1280])],
    "unresolved",
    "_apply_vision_merge: splice vision embeddings into text chunk",
)


# ---------------- collapse ----------------
def key(r):
    return json.dumps(
        [r["op"], r["args"], r["kwargs"], r["mesh"], r["phase"], r["models"]], sort_keys=True, default=str
    )


coll = OrderedDict()
for r in recs:
    k = key(r)
    if k in coll:
        c = coll[k]
        for s in r["source"].split("; "):
            if s not in c["source"].split("; "):
                c["source"] += "; " + s
        for x in r["reached_from"]:
            if x not in c["reached_from"]:
                c["reached_from"].append(x)
    else:
        coll[k] = r
records = list(coll.values())

skipped = [
    {
        "op": "ttnn.generic_op",
        "source": TT + "spec_chain.py:317",
        "reason": "generic_op (custom kernel chain_inputs.cpp) - excluded by brief",
    },
    {
        "op": "ttnn.generic_op",
        "source": TT + "spec_accept.py:286",
        "reason": "generic_op (step_accept.cpp) - excluded by brief",
    },
    {
        "op": "ttnn.generic_op",
        "source": TT + "spec_argmax_fused.py:210",
        "reason": "generic_op (argmax_shard_local / argmax_shard_pick kernels) - excluded by brief",
    },
    {
        "op": "ttnn.from_torch/to_torch/as_tensor/allocate_tensor_on_device/trace ops",
        "source": "throughout",
        "reason": "excluded by brief",
    },
    {
        "op": "decode_allreduce (fused residual all_reduce)",
        "source": TT + "layer.py",
        "reason": "only active on (1,8) mesh; qwen36 tier-1 runs (1,4)",
    },
    {
        "op": "ttnn.experimental.gdn.gdn_spec_step / vLLM verify blocks",
        "source": TT + "gdn/tp.py",
        "reason": "vLLM spec-verify path; not reached by tier-1 tests (spec tests use non-vLLM state)",
    },
    {
        "op": "small_m_matmul / matmul_reduce_scatter_prefill",
        "source": TT + "tp_common.py",
        "reason": "prefill_small_m_max=0 and GDN has out_colpar -> unused",
    },
]
notes = (
    "Static analysis only. COVERED (device): 27B e2e text_demo traced_128/determinism_128/accuracy_512 (QWEN36_SPEC=0), vision_demo traced_single_image; "
    "35B e2e traced_128/traced_4k/determinism_128/accuracy_512; 27B unit test_attention_tp, test_gdn_tp (minus prefill), test_mlp_tp, test_model_tp (contract/long_prefill/warmup), "
    "test_decode_bucketing device tests (vllm_warmup, all_buckets_fit), test_fused_recurrent_gdn (1x1), test_mtp_tp, test_spec_lossless/determinism/batched, test_patch_merger, test_vision_block, test_wrapped_model[two_layers]; "
    "35B unit test_moe_tp, unit/test_moe (1x1 device fixture), test_gdn_tp (incl. prefill), test_attention_tp. "
    "HOST-ONLY (no records): test_spec_sampling_math, test_spec_batch_helpers, test_mtp_torch_ref, and the monkeypatched test_decode_bucketing tests (bucket_selection-style warmup/teardown/stage/prepare tests). "
    "ASSUMPTIONS: config.json not available locally - dims from tests/test_gdn_block_layout_host.py + HF config knowledge (27B hidden 5120, 24q/4kv heads, 48/16 linear k/v heads; 35B hidden 2048, 16/2 heads, 16/32 linear heads, 256 experts top-8, moe_int 512); "
    "models.tt_transformers resolves to models/ttt_compat. BH worker grid assumed 11x10. CCL topology Ring (P150_X4); num_links from tt_ccl.get_num_links unresolved (null in ccl) except AGMM (2) and norm stats gather (1). "
    "Prefill buckets 128..2048 (masked FIR conv path) are warmed at trace capture for both models; full 2048 chunks use KDA conv (27B long_prefill/vllm test, 35B traced_4k). "
    "Paged KV cache dims (num_blocks, block_size=64) unresolved. Vision padded seq unresolved (14336 used as placeholder). Spec draft K assumed 3. "
    "On-device sampling module (models/common/sampling) internals only coarsely recorded. MoE sparse_matmul program configs unresolved. "
    "Shapes are logical per-device; residual stream fractured [.., H/4]."
)
out = {"cluster": "qwen36", "records": records, "skipped": skipped, "notes": notes}
json.dump(out, open(OUT, "w"), indent=1, default=str)
from collections import Counter

print(len(recs), len(records))
print(Counter(r["confidence"] for r in records))
print(sorted(set(r["op"] for r in records)))
