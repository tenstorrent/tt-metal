# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json

OUT = "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/glm53_flash.json"
MK = "models/demos/glm53_flash/tests/test_mk_e2e.py::test_mk_e2e[mesh_device0-device_params0]"
TD = "models/demos/glm53_flash/demo/text_demo.py::test_text_demo[questions_8-4users-mesh_device0-device_params0]"
AP = "models/autoports/zai_org_glm_5_3_flash/tt/"
DM = "models/demos/glm53_flash/tt/"
DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}


def t(shape, dtype="BFLOAT16", layout="TILE", mem=None):
    return {"k": "t", "shape": shape, "dtype": dtype, "layout": layout, "mem": mem or DRAM}


def lit(v):
    return {"k": "lit", "v": v}


def dt(v):
    return {"k": "dtype", "v": v}


def lay(v):
    return {"k": "layout", "v": v}


def memk():
    return dict(DRAM, k="mem")


def ckc(fid="HiFi4", fp32=True, l1acc=False, approx=False):
    return {
        "k": "cfg",
        "kind": "compute_kernel_config(init_device_compute_kernel_config)",
        "fields": {"math_fidelity": fid, "fp32_dest_acc_en": fp32, "packer_l1_acc": l1acc, "math_approx_mode": approx},
    }


def expr(v):
    return {"k": "expr", "v": v}


R = []


def rec(op, src, test, phase, args, kwargs=None, outs=None, conf="inferred", notes="", count=None, ccl=None):
    r = {
        "op": op,
        "source": src,
        "reached_from": [test],
        "models": ["glm53-flash"],
        "phase": phase,
        "mesh": {"shape": [8, 4], "skus": ["bh_sc1"]},
        "multi_device": ccl is not None,
    }
    if ccl:
        r["ccl"] = ccl
    r.update({"args": args, "kwargs": kwargs or {}, "outs": outs or [], "confidence": conf, "notes": notes})
    if count:
        r["count_hint"] = count
    R.append(r)


def ccl(axis, dim, topo="Linear", links=None):
    return {"cluster_axis": axis, "topology": topo, "num_links": links, "dim": dim, "ring_size": 4 if axis == 1 else 8}


# ===================== test_mk_e2e: TP prefill (autoports prefill_tp.py) =====================
PT = AP + "prefill_tp.py"
PH = "prefill"
for C in (2048, 8192):
    Cl = C // 32
    tag = f"bucket C={C} (C_l={Cl} rows/chip, mode sp)"
    n = f"{tag}; GLM53_PREFILL_BUCKETS=2048,8192 from galaxy_defaults; compiled+captured at warmup, replayed per prefill chunk"
    # embedding
    rec(
        "ttnn.embedding",
        PT + ":embed",
        MK,
        PH,
        [t([1, Cl], "UINT32", "ROW_MAJOR"), t([1, 1, 154880, 4096], "BFLOAT16", "ROW_MAJOR")],
        {"layout": lay("TILE"), "dtype": dt("BFLOAT16")},
        [t([1, Cl, 4096])],
        notes=n + "; table replicated (vocab 154880, hidden 4096); exact table layout inferred",
        count="once per chunk",
    )
    rec(
        "ttnn.typecast",
        PT + ":embed",
        MK,
        PH,
        [t([1, 1, Cl, 4096]), dt("FLOAT32")],
        {},
        [t([1, 1, Cl, 4096], "FLOAT32")],
        notes=n,
        count="once per chunk",
    )
    rec(
        "ttnn.concat",
        PT + ":embed",
        MK,
        PH,
        [{"k": "tlist", "v": [t([1, 1, Cl, 4096], "FLOAT32")] * 4}],
        {"dim": lit(-1)},
        [t([1, 1, Cl, 16384], "FLOAT32")],
        notes=n + "; hc_mult=4 residual streams",
        count="once per chunk",
    )
    # mhc coeffs
    rec(
        "ttnn.matmul",
        PT + ":mhc_coeffs",
        MK,
        PH,
        [t([1, 1, Cl, 16384], "FLOAT32"), t([1, 1, 16384, 24], "FLOAT32")],
        {"compute_kernel_config": ckc(), "dtype": dt("FLOAT32")},
        [t([1, 1, Cl, 24], "FLOAT32")],
        notes=n + "; mHC fn projection (pre4+post4+comb16=24)",
        count="2 per layer (attn+ffn) x 45 layers",
    )
    for op, a, o in [
        ("ttnn.square", [t([1, 1, Cl, 16384], "FLOAT32")], [t([1, 1, Cl, 16384], "FLOAT32")]),
        ("ttnn.sum", [t([1, 1, Cl, 16384], "FLOAT32")], [t([1, 1, Cl, 1], "FLOAT32")]),
        ("ttnn.rsqrt", [t([1, 1, Cl, 1], "FLOAT32")], [t([1, 1, Cl, 1], "FLOAT32")]),
    ]:
        rec(
            op,
            PT + ":mhc_coeffs",
            MK,
            PH,
            a,
            {"dim": lit(-1), "keepdim": lit(True)} if op == "ttnn.sum" else {},
            o,
            notes=n + "; mean-square norm of the 4 streams",
            count="2 per layer x 45",
        )
    rec(
        "ttnn.multiply",
        PT + ":mhc_coeffs",
        MK,
        PH,
        [t([1, 1, Cl, 1], "FLOAT32"), lit(1 / 16384)],
        {},
        [t([1, 1, Cl, 1], "FLOAT32")],
        notes=n,
        count="2 per layer x 45",
    )
    rec(
        "ttnn.add",
        PT + ":mhc_coeffs",
        MK,
        PH,
        [t([1, 1, Cl, 1], "FLOAT32"), lit(1e-5)],
        {},
        [t([1, 1, Cl, 1], "FLOAT32")],
        notes=n + "; eps = hc norm eps (rms_norm_eps assumed)",
        count="2 per layer x 45",
    )
    rec(
        "ttnn.multiply",
        PT + ":mhc_coeffs",
        MK,
        PH,
        [t([1, 1, Cl, 24], "FLOAT32"), t([1, 1, Cl, 1], "FLOAT32")],
        {},
        [t([1, 1, Cl, 24], "FLOAT32")],
        notes=n,
        count="2 per layer x 45",
    )
    rec(
        "ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn",
        PT + ":mhc_coeffs",
        MK,
        PH,
        [t([1, 1, Cl, 24], "FLOAT32"), t([1, 1, 1, 24], "FLOAT32"), lit(4), lit(20), expr("hc_eps")],
        {},
        [],
        notes=n
        + "; outputs pre [..,4]/post [..,4]/comb [..,16]; consts = scale+bias tensor (shape inferred); mhc pre/post mix itself = generic_op (_mhc_mix)",
        count="2 per layer x 45",
    )
    # rms norm
    rec(
        "ttnn.rms_norm",
        PT + ":rms",
        MK,
        PH,
        [t([1, 1, Cl, 4096], "FLOAT32")],
        {"weight": t([1, 1, 1, 4096], "BFLOAT16", "ROW_MAJOR"), "epsilon": lit(1e-5), "compute_kernel_config": ckc()},
        [t([1, 1, Cl, 4096], "FLOAT32")],
        notes=n + "; input = mhc pre-mixed hidden (fp32); weight layout inferred",
        count="2 per layer x 45 + final",
    )
    rec(
        "ttnn.typecast",
        PT + ":rms",
        MK,
        PH,
        [t([1, 1, Cl, 4096], "FLOAT32"), dt("BFLOAT16")],
        {},
        [t([1, 1, Cl, 4096])],
        notes=n + "; attn/dense-ffn input; MoE router keeps fp32",
        count="per layer",
    )
    # gather sp
    rec(
        "ttnn.all_gather",
        PT + ":gather",
        MK,
        PH,
        [t([1, 1, Cl, 4096])],
        {"dim": lit(2), "cluster_axis": lit(1), "memory_config": memk()},
        [t([1, 1, 4 * Cl, 4096])],
        notes=n + "; sp gather step 1 (cols)",
        count="per layer (attn + ffn)",
        ccl=ccl(1, 2, None),
    )
    rec(
        "ttnn.all_gather",
        PT + ":gather",
        MK,
        PH,
        [t([1, 1, 4 * Cl, 4096])],
        {"dim": lit(2), "cluster_axis": lit(0), "memory_config": memk()},
        [t([1, 1, C, 4096])],
        notes=n + "; sp gather step 2 (rows); topology default (fabric 1d -> Linear assumed)",
        count="per layer (attn + ffn)",
        ccl=ccl(0, 2, None),
    )
    # reduce sp
    G = min(C, 2048)
    rec(
        "ttnn.typecast",
        PT + ":_reduce",
        MK,
        PH,
        [t([1, 1, G, 4096]), dt("FLOAT32")],
        {},
        [t([1, 1, G, 4096], "FLOAT32")],
        notes=n
        + "; reduce_fp32=2: partials cast to fp32 before reduce_scatter; reduce_rows=2048 groups"
        + (" (C=8192 -> 4 groups built by 32 slices+concat)" if C > 2048 else ""),
        count="per layer (attn+ffn)",
    )
    rec(
        "ttnn.reduce_scatter",
        PT + ":_reduce",
        MK,
        PH,
        [t([1, 1, G, 4096], "FLOAT32")],
        {"dim": lit(2), "cluster_axis": lit(0), "memory_config": memk(), "use_l1_small_for_semaphores": lit(True)},
        [t([1, 1, G // 8, 4096], "FLOAT32")],
        notes=n,
        count="per layer x groups",
        ccl=ccl(0, 2, None),
    )
    rec(
        "ttnn.reduce_scatter",
        PT + ":_reduce",
        MK,
        PH,
        [t([1, 1, G // 8, 4096], "FLOAT32")],
        {"dim": lit(2), "cluster_axis": lit(1), "memory_config": memk(), "use_l1_small_for_semaphores": lit(True)},
        [t([1, 1, G // 32, 4096], "FLOAT32")],
        notes=n,
        count="per layer x groups",
        ccl=ccl(1, 2, None),
    )
    if C > 2048:
        rec(
            "ttnn.slice",
            PT + ":_reduce_groups",
            MK,
            PH,
            [t([1, 1, C, 4096]), lit([0, 0, 0, 0]), lit([1, 1, 64, 4096])],
            {},
            [t([1, 1, 64, 4096])],
            notes=n + "; 32 row slices per 2048-row group (start offsets vary)",
            count="128 per reduce",
        )
        rec(
            "ttnn.concat",
            PT + ":_reduce_groups",
            MK,
            PH,
            [{"k": "tlist", "v": [t([1, 1, 64, 4096])] * 32}],
            {"dim": lit(2)},
            [t([1, 1, 2048, 4096])],
            notes=n,
            count="4 per reduce",
        )
        rec(
            "ttnn.concat",
            PT + ":_reduce_groups",
            MK,
            PH,
            [{"k": "tlist", "v": [t([1, 1, 64, 4096], "FLOAT32")] * 4}],
            {"dim": lit(2)},
            [t([1, 1, 256, 4096], "FLOAT32")],
            notes=n,
            count="1 per reduce",
        )
    # KDA (34 layers) TP32: 2 heads x 128
    KS = AP + "kda_prefill_tp.py"
    kc = "34 KDA layers per chunk"
    for nm, K, N, d in [
        ("ds_qkv", 4096, 768, "BFLOAT16"),
        ("ds_lowrank", 4096, 288, "BFLOAT16"),
        ("ds_gb", 128, 256, "BFLOAT16"),
        ("ds_fb", 128, 256, "FLOAT32"),
        ("ds_o", 256, 4096, "BFLOAT16"),
    ]:
        rec(
            "ttnn.linear",
            KS + ":pf_mm",
            MK,
            PH,
            [t([1, 1, C, K]), t([1, 1, K, N])],
            {
                "program_config": {
                    "k": "cfg",
                    "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                    "fields": {"note": "prefill_program(C,K,N) (inferred)"},
                },
                "memory_config": memk(),
                "compute_kernel_config": ckc("HiFi2", True),
                "dtype": dt(d),
            },
            [t([1, 1, C, N], d)],
            notes=n + f"; KDA {nm} (TP32 -> 2 heads/chip); N padded to tile; lowrank N = f_a128+g_a128+b2 (padded)",
            count=kc,
        )
    rec(
        "ttnn.experimental.kda.qkv_causal_conv1d_silu",
        KS + ":kda_prefill_tp",
        MK,
        PH,
        [t([1, C, 768], "BFLOAT16", "ROW_MAJOR"), t([1, 3, 768], "BFLOAT16", "ROW_MAJOR")]
        + [t([1, 1, 768])] * 4
        + [lit(256), lit(256), lit(256)],
        {
            "program_config": {
                "k": "cfg",
                "kind": "QkvCausalConv1dSiluProgramConfig",
                "fields": {"channel_chunk_size": 768},
            },
            "actual_start": t([1], "UINT32", "ROW_MAJOR"),
            "predecessor_carry": t([1, 3, 768], "BFLOAT16", "ROW_MAJOR"),
            "memory_config": memk(),
        },
        [t([1, C, 256])] * 3,
        notes=n + "; conv kernel 4 -> 3-row carry; taps per-chip; actual_start/predecessor_carry tensors",
        count=kc,
    )
    nch = C // 32
    rec(
        "ttnn.experimental.kda.prepare_chunk_recurrence",
        KS + ":kda_prefill_tp",
        MK,
        PH,
        [t([1, C, 256])] * 3 + [t([1, C, 256], "FLOAT32"), t([1, C, 2])],
        {"num_heads": lit(2), "memory_config": memk(), "compute_kernel_config": ckc(), "output_bf16_mask": lit(0)},
        [],
        notes=n + f"; CHUNK=32 -> {nch} chunks",
        count=kc,
    )
    rec(
        "ttnn.expm1",
        KS + ":kda_prefill_tp",
        MK,
        PH,
        [t([2, nch, 128, 1], "FLOAT32")],
        {},
        [t([2, nch, 128, 1], "FLOAT32")],
        notes=n + "; cumulative chunk decay (after reshape/sum/permute)",
        count=kc,
    )
    rec(
        "ttnn.experimental.kda.recurrent_chunk_scan",
        KS + ":kda_prefill_tp",
        MK,
        PH,
        [expr("prepare outputs"), t([2, 128, 128], "FLOAT32")],
        {"groups_per_head": lit(1)},
        [t([2, C, 128])],
        notes=n + "; state0 read from slot (fp32 [2,128,128])",
        count=kc,
    )
    rec(
        "ttnn.experimental.kda.sigmoid_gated_rms_norm",
        KS + ":kda_prefill_tp",
        MK,
        PH,
        [t([2, C, 128]), t([1, C, 256]), t([1, 1, 1, 128])],
        {"num_heads": lit(2), "epsilon": lit(1e-5), "output_dtype": dt("BFLOAT16")},
        [t([1, C, 256])],
        notes=n,
        count=kc,
    )
    # MLA / DSA (11 layers) TP32: 2 heads
    MS = AP + "prefill_tp.py"
    dc = "11 DSA layers per chunk"
    for nm, K, N in [("ds_qa_kva", 4096, 2048), ("ds_qb", 1536, 512), ("ds_o", 512, 4096)]:
        rec(
            "ttnn.linear",
            MS + ":pf_mm",
            MK,
            PH,
            [t([1, 1, C, K]), t([1, 1, K, N])],
            {
                "program_config": {
                    "k": "cfg",
                    "kind": "MatmulMultiCoreReuseMultiCastProgramConfig",
                    "fields": {"note": "prefill_program (inferred)"},
                },
                "memory_config": memk(),
                "compute_kernel_config": ckc("HiFi2", True),
                "dtype": dt("BFLOAT16"),
            },
            [t([1, 1, C, N])],
            notes=n + f"; MLA {nm} (q_lora 1536 + kv_lora 512 (+indexer)); TP32 2 heads x 256 per chip",
            count=dc,
        )
    rec(
        "ttnn.rms_norm",
        MS + ":mla",
        MK,
        PH,
        [t([1, 1, C, 1536])],
        {"weight": t([1, 1, 1, 1536], "BFLOAT16", "ROW_MAJOR"), "epsilon": lit(1e-5), "compute_kernel_config": ckc()},
        [t([1, 1, C, 1536])],
        notes=n + "; q_a norm",
        count=dc,
    )
    rec(
        "ttnn.rms_norm",
        MS + ":mla",
        MK,
        PH,
        [t([1, 1, C, 512])],
        {"weight": t([1, 1, 1, 512], "BFLOAT16", "ROW_MAJOR"), "epsilon": lit(1e-5), "compute_kernel_config": ckc()},
        [t([1, 1, C, 512])],
        notes=n + "; kv_a norm",
        count=dc,
    )
    rec(
        "ttnn.experimental.nlp_create_qkv_heads",
        MS + ":mla",
        MK,
        PH,
        [t([1, 1, C, 512])],
        {"num_heads": lit(2), "num_kv_heads": lit(0), "transpose_k_heads": lit(False), "memory_config": memk()},
        [t([1, 2, C, 256])],
        notes=n,
        count=dc,
    )
    rec(
        "ttnn.matmul",
        MS + ":mla",
        MK,
        PH,
        [t([1, 2, C, 256]), t([1, 2, 256, 512])],
        {"compute_kernel_config": ckc("HiFi4", True, True), "dtype": dt("BFLOAT16"), "memory_config": memk()},
        [t([1, 2, C, 512])],
        notes=n + "; absorb W_uk",
        count=dc,
    )
    rec(
        "ttnn.transformer.scaled_dot_product_attention",
        MS + ":mla",
        MK,
        PH,
        [t([1, 2, C, 512]), t([1, 1, C, 512]), t([1, 1, C, 512])],
        {
            "is_causal": lit(True),
            "scale": lit(256**-0.5),
            "program_config": {
                "k": "cfg",
                "kind": "SDPAProgramConfig",
                "fields": {"q_chunk_size": 64, "k_chunk_size": 64},
            },
            "memory_config": memk(),
        },
        [t([1, 2, C, 512])],
        notes=n
        + "; dense chunk (first chunk, positions <= 2051 DENSE_EXACT); absorbed MLA (latent as K and V); chunk sizes inferred",
        count=dc + " (dense chunks only)",
    )
    rec(
        "ttnn.matmul",
        MS + ":mla",
        MK,
        PH,
        [t([1, 2, C, 512]), t([1, 2, 512, 256])],
        {"compute_kernel_config": ckc("HiFi4", True, True), "dtype": dt("BFLOAT16"), "memory_config": memk()},
        [t([1, 2, C, 256])],
        notes=n + "; W_uv",
        count=dc,
    )
    rec(
        "ttnn.experimental.nlp_concat_heads",
        MS + ":mla",
        MK,
        PH,
        [t([1, 2, C, 256])],
        {"memory_config": memk()},
        [t([1, 1, C, 512])],
        notes=n,
        count=dc,
    )
    # Indexer keys
    rec(
        "ttnn.linear",
        AP + "prefill_tp.py:DsaIndexer.keys",
        MK,
        PH,
        [t([1, 1, C, 4096]), t([1, 1, 4096, 256], "FLOAT32")],
        {"compute_kernel_config": ckc(), "dtype": dt("FLOAT32")},
        [t([1, 1, C, 256], "FLOAT32")],
        notes=n + "; indexer k + gate projection (w_kg)",
        count=dc,
    )

    # sparse attention (only for sparse chunks; t window)
    for tw in (32768, 65536, 98304, 131072):
        tl = ((-(-tw // 128) + 31) // 32) * 128 if tw >= 4096 else 128
        nn = (
            n
            + f"; sparse chunk window t={tw} (sparse_ts ladder from galaxy_defaults; t+2048 also compiled); t_local={tl}"
        )
        rec(
            "ttnn.experimental.indexer_score_dsa",
            MS + ":select",
            MK,
            PH,
            [t([1, 32, Cl, 128]), t([1, 1, tw // 4, 128]), t([1, 1, Cl, 32])],
            {
                "key_compression_ratio": lit(4),
                "compute_kernel_config": ckc("HiFi4", False),
                "chunk_start_idx": expr("t - C"),
            },
            [t([1, 1, Cl, tw // 4])],
            notes=nn + "; indexer 32 heads x 128 on local rows",
            count=dc + " (sparse chunks)",
        )
        rec(
            "ttnn.experimental.topk_large_indices",
            MS + ":select",
            MK,
            PH,
            [t([1, 1, Cl, tw // 4], "BFLOAT16", "ROW_MAJOR")],
            {"k": lit(512)},
            [t([1, 1, Cl, 512], "UINT32", "ROW_MAJOR")],
            notes=nn + "; TOPK_POOLS=512 pools -> expanded to 2048 tokens (+256 dense) by generic expand_rows",
            count=dc + " (sparse chunks)",
        )
        rec(
            "ttnn.all_gather",
            MS + ":latents (_gather_local)",
            MK,
            PH,
            [t([1, 1, tl, 512])],
            {"dim": lit(2), "cluster_axis": lit(1), "memory_config": memk()},
            [t([1, 1, 4 * tl, 512])],
            notes=nn,
            count=dc + " (sparse chunks)",
            ccl=ccl(1, 2, None),
        )
        rec(
            "ttnn.all_gather",
            MS + ":latents (_gather_local)",
            MK,
            PH,
            [t([1, 1, 4 * tl, 512])],
            {"dim": lit(2), "cluster_axis": lit(0), "memory_config": memk()},
            [t([1, 1, 32 * tl, 512])],
            notes=nn,
            count=dc + " (sparse chunks)",
            ccl=ccl(0, 2, None),
        )
        rec(
            "ttnn.transformer.sparse_sdpa",
            MS + ":_sparse_sdpa",
            MK,
            PH,
            [
                t([1, 64, Cl, 512], "BFLOAT16", "ROW_MAJOR"),
                t([1, 1, tw, 512], "BFLOAT16", "ROW_MAJOR"),
                t([1, 1, Cl, 2304], "UINT32", "ROW_MAJOR"),
                lit(512),
            ],
            {
                "kv_format": lit("SparseKVFormat.BF16"),
                "scale": lit(256**-0.5),
                "k_chunk_size": lit(256),
                "compute_kernel_config": ckc(),
            },
            [t([1, 64, Cl, 512], "BFLOAT16", "ROW_MAJOR")],
            notes=nn + "; 2048 topk + 256 local-window ids",
            count=dc + " (sparse chunks)",
        )
    rec(
        "ttnn.experimental.all_to_all_async_generic",
        MS + ":_sparse_sdpa",
        MK,
        PH,
        [t([1, 2, C, 512])],
        {"in_dim": lit(1), "out_dim": lit(2), "cluster_axis": lit(0)},
        [t([1, 16, C // 8, 512])],
        notes=n + "; heads->rows reshard (a2a), then cluster_axis=1 -> [1,64,C_l,512]; reverse after sparse_sdpa",
        count=dc + " x 4 (sparse chunks)",
        ccl=ccl(0, 2, None),
    )
    rec(
        "ttnn.experimental.all_to_all_async_generic",
        MS + ":_sparse_sdpa",
        MK,
        PH,
        [t([1, 16, C // 8, 512])],
        {"in_dim": lit(1), "out_dim": lit(2), "cluster_axis": lit(1)},
        [t([1, 64, Cl, 512])],
        notes=n,
        count=dc + " (sparse chunks)",
        ccl=ccl(1, 2, None),
    )
    # FFN dense
    FS = AP + "prefill_tp.py:swiglu_prefill"
    rec(
        "ttnn.linear",
        FS,
        MK,
        PH,
        [t([1, 1, C, 4096]), t([1, 1, 4096, 768])],
        {"memory_config": memk(), "compute_kernel_config": ckc("HiFi2", True), "dtype": dt("BFLOAT16")},
        [t([1, 1, C, 768])],
        notes=n + "; dense MLP gate_up (12288/32=384 x2), layers 0-2",
        count="3 dense layers",
    )
    rec(
        "ttnn.clamped_silu_glu",
        FS,
        MK,
        PH,
        [t([1, 1, C, 384]), t([1, 1, C, 384]), lit(10.0)],
        {},
        [t([1, 1, C, 384])],
        notes=n + "; swiglu_limit 10",
        count="3 dense layers",
    )
    rec(
        "ttnn.linear",
        FS,
        MK,
        PH,
        [t([1, 1, C, 384]), t([1, 1, 384, 4096])],
        {"memory_config": memk(), "compute_kernel_config": ckc("HiFi2", True), "dtype": dt("BFLOAT16")},
        [t([1, 1, C, 4096])],
        notes=n,
        count="3 dense layers",
    )
    rec(
        "ttnn.linear",
        FS,
        MK,
        PH,
        [t([1, 1, C, 4096]), t([1, 1, 4096, 128])],
        {"memory_config": memk(), "compute_kernel_config": ckc("HiFi2", True), "dtype": dt("BFLOAT16")},
        [t([1, 1, C, 128])],
        notes=n + "; MoE shared expert gate_up (2048/32=64 x2)",
        count="42 MoE layers",
    )
    rec(
        "ttnn.clamped_silu_glu",
        FS,
        MK,
        PH,
        [t([1, 1, C, 64]), t([1, 1, C, 64]), lit(10.0)],
        {},
        [t([1, 1, C, 64])],
        notes=n + "; shared expert",
        count="42 MoE layers",
    )
    rec(
        "ttnn.linear",
        FS,
        MK,
        PH,
        [t([1, 1, C, 64]), t([1, 1, 64, 4096])],
        {"memory_config": memk(), "compute_kernel_config": ckc("HiFi2", True), "dtype": dt("BFLOAT16")},
        [t([1, 1, C, 4096])],
        notes=n + "; shared expert down",
        count="42 MoE layers",
    )
    # router
    RS = AP + "prefill_tp.py:FusedRouter"
    rec(
        "ttnn.linear",
        RS,
        MK,
        PH,
        [t([1, 1, Cl, 4096], "FLOAT32"), t([1, 1, 4096, 320], "FLOAT32")],
        {"compute_kernel_config": ckc(), "dtype": dt("FLOAT32"), "memory_config": memk()},
        [t([1, 1, Cl, 320], "FLOAT32")],
        notes=n + "; 288 experts padded to 320",
        count="42 MoE layers",
    )
    rec(
        "ttnn.sigmoid",
        RS,
        MK,
        PH,
        [t([1, 1, Cl, 320], "FLOAT32")],
        {},
        [t([1, 1, Cl, 320], "FLOAT32")],
        notes=n,
        count="42 MoE layers",
    )
    rec(
        "ttnn.add",
        RS,
        MK,
        PH,
        [t([1, 1, Cl, 320], "FLOAT32"), t([1, 1, 1, 320], "FLOAT32")],
        {},
        [t([1, 1, Cl, 320], "FLOAT32")],
        notes=n + "; correction bias",
        count="42 MoE layers",
    )
    rec(
        "ttnn.topk",
        RS,
        MK,
        PH,
        [t([1, 1, Cl, 320], "FLOAT32")],
        {"k": lit(8), "dim": lit(-1), "largest": lit(True), "sorted": lit(True)},
        [t([1, 1, Cl, 8], "FLOAT32"), t([1, 1, Cl, 8], "UINT16")],
        notes=n,
        count="42 MoE layers",
    )
    # last row / reduce
    rec(
        "ttnn.reduce_scatter",
        PT + ":last_row reduce",
        MK,
        PH,
        [t([1, 1, 1, 16384], "FLOAT32")],
        {"dim": lit(3), "cluster_axis": lit(0), "memory_config": memk()},
        [t([1, 1, 1, 2048], "FLOAT32")],
        conf="unresolved",
        notes=n + "; last-token row reduce then all_gather dim 3",
        count="once per prefill",
        ccl=ccl(0, 3, None),
    )

    # ---------- expanded KDA glue (prefill_tp.py kda_prefill_tp / _conv_history / _beta_logits; kda.py write_slot) ----------
    KP = AP + "prefill_tp.py"
    kn = (
        n
        + "; KDA TP32 glue: h=2 heads, d=128, width 256, 3W=768; rows = row_ids [1,1,C,1] fp32, end_f = valid_end_f [1,1,1,1] fp32; read_slot(state, 0) = buffers only (no ops)"
    )
    F = "FLOAT32"

    def K(op, src, a, kw, o, note="", conf="inferred"):
        rec(op, KP + ":" + src, MK, PH, a, kw, o, conf=conf, notes=kn + ("; " + note if note else ""), count=kc)

    for nm, a0 in (("f_a", 0), ("g_a", 128)):
        K(
            "ttnn.slice",
            "kda_prefill_tp",
            [t([1, 1, C, 288]), lit([0, 0, 0, a0]), lit([1, 1, C, a0 + 128])],
            {},
            [t([1, 1, C, 128])],
            nm + " from ds_lowrank output",
        )
    K(
        "ttnn.slice",
        "kda_prefill_tp",
        [t([1, 1, C, 288]), lit([0, 0, 0, 256]), lit([1, 1, C, 258])],
        {},
        [t([1, 1, C, 2])],
        "b (beta logits, 2 heads)",
    )
    K(
        "ttnn.add",
        "OptimizedKDA._decay (optimized_decoder.py:649)",
        [t([1, 1, C, 256], F), t([1, 1, 1, 256], F)],
        {},
        [t([1, 1, C, 256], F)],
        "+ dt_bias",
    )
    K(
        "ttnn.multiply",
        "OptimizedKDA._decay",
        [t([1, 1, C, 256], F), t([1, 1, 1, 256], F)],
        {},
        [t([1, 1, C, 256], F)],
        "* decay_rate (exp(A_log)); operand shape inferred",
    )
    K("ttnn.sigmoid", "OptimizedKDA._decay", [t([1, 1, C, 256], F)], {}, [t([1, 1, C, 256], F)])
    K(
        "ttnn.multiply",
        "OptimizedKDA._decay",
        [t([1, 1, C, 256], F), expr("lower_bound (scalar or [1,1,1,256])")],
        {},
        [t([1, 1, C, 256], F)],
        "* lower_bound",
    )
    K("ttnn.typecast", "kda_prefill_tp", [t([1, 1, C, 256], F), dt("BFLOAT16")], {}, [t([1, 1, C, 256])], "g -> bf16")
    K(
        "ttnn.slice",
        "kda_prefill_tp / _conv_history / _beta_logits",
        [t([1, 1, 2048 if C <= 2048 else C, 1], F), lit([0, 0, 0, 0]), lit([1, 1, C, 1])],
        {},
        [t([1, 1, C, 1], F)],
        "row positions (row_ids table >= C rows)",
    )
    # _conv_history
    K("ttnn.reshape", "_conv_history", [t([1, 1, C, 1], F), lit([1, 1, 1, C])], {}, [t([1, 1, 1, C], F)])
    K(
        "ttnn.slice",
        "_conv_history",
        [t([1, 1, C, 1], F), lit([0, 0, 0, 0]), lit([1, 1, 3, 1])],
        {},
        [t([1, 1, 3, 1], F)],
    )
    K("ttnn.reshape", "_conv_history", [t([1, 1, 3, 1], F), lit([1, 1, 1, 3])], {}, [t([1, 1, 1, 3], F)])
    for v in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0):
        K("ttnn.add", "_conv_history", [t([1, 1, 1, 1], F), lit(v)], {}, [t([1, 1, 1, 1], F)], "end_f + const")
    for _ in range(3):
        K(
            "ttnn.eq",
            "_conv_history",
            [t([1, 1, 1, C], F), t([1, 1, 1, 1], F)],
            {},
            [t([1, 1, 1, C], F)],
            "one-hot row select (x3)",
        )
        K(
            "ttnn.eq",
            "_conv_history",
            [t([1, 1, 1, 3], F), t([1, 1, 1, 1], F)],
            {},
            [t([1, 1, 1, 3], F)],
            "one-hot carry select (x3)",
        )
    K(
        "ttnn.concat",
        "_conv_history",
        [{"k": "tlist", "v": [t([1, 1, 1, C], F)] * 3}],
        {"dim": lit(2)},
        [t([1, 1, 3, C], F)],
    )
    K(
        "ttnn.concat",
        "_conv_history",
        [{"k": "tlist", "v": [t([1, 1, 1, 3], F)] * 3}],
        {"dim": lit(2)},
        [t([1, 1, 3, 3], F)],
    )
    K("ttnn.typecast", "_conv_history", [t([1, 1, 3, C], F), dt("BFLOAT16")], {}, [t([1, 1, 3, C])])
    K("ttnn.typecast", "_conv_history", [t([1, 1, 3, 3], F), dt("BFLOAT16")], {}, [t([1, 1, 3, 3])])
    K(
        "ttnn.matmul",
        "_conv_history",
        [t([1, 1, 3, C]), t([1, 1, C, 768])],
        {"memory_config": memk(), "dtype": dt("BFLOAT16")},
        [t([1, 1, 3, 768])],
        "one-hot x qkv",
    )
    K(
        "ttnn.reshape",
        "_conv_history",
        [t([1, 3, 768], "BFLOAT16", "ROW_MAJOR"), lit([1, 1, 3, 768])],
        {},
        [t([1, 1, 3, 768], "BFLOAT16", "ROW_MAJOR")],
        "predecessor carry",
    )
    K(
        "ttnn.to_layout",
        "_conv_history",
        [t([1, 1, 3, 768], "BFLOAT16", "ROW_MAJOR"), lay("TILE")],
        {},
        [t([1, 1, 3, 768])],
    )
    K(
        "ttnn.matmul",
        "_conv_history",
        [t([1, 1, 3, 3]), t([1, 1, 3, 768])],
        {"memory_config": memk(), "dtype": dt("BFLOAT16")},
        [t([1, 1, 3, 768])],
        "one-hot x carry",
    )
    K("ttnn.lt", "_conv_history", [t([1, 1, 1, 1], F), lit(3.0)], {}, [t([1, 1, 1, 1], F)])
    K("ttnn.add", "_conv_history", [t([1, 1, 3, 768]), t([1, 1, 3, 768])], {}, [t([1, 1, 3, 768])])
    K(
        "ttnn.where",
        "_conv_history",
        [t([1, 1, 1, 1], F), t([1, 1, 3, 768]), t([1, 1, 3, 768])],
        {},
        [t([1, 1, 3, 768])],
        "broadcast fp32 condition",
    )
    K(
        "ttnn.to_layout",
        "_conv_history",
        [t([1, 1, 3, 768]), lay("ROW_MAJOR")],
        {"memory_config": memk()},
        [t([1, 1, 3, 768], "BFLOAT16", "ROW_MAJOR")],
    )
    K(
        "ttnn.reshape",
        "_conv_history",
        [t([1, 1, 3, 768], "BFLOAT16", "ROW_MAJOR"), lit([1, 3, 768])],
        {},
        [t([1, 3, 768], "BFLOAT16", "ROW_MAJOR")],
    )
    # _beta_logits
    K(
        "ttnn.lt",
        "_beta_logits / kda_prefill_tp",
        [t([1, 1, C, 1], F), t([1, 1, 1, 1], F)],
        {},
        [t([1, 1, C, 1], F)],
        "row < valid end",
    )
    K("ttnn.typecast", "_beta_logits", [t([1, 1, C, 2]), dt("FLOAT32")], {}, [t([1, 1, C, 2], F)])
    K("ttnn.where", "_beta_logits", [t([1, 1, C, 1], F), t([1, 1, C, 2], F), lit(-1e4)], {}, [t([1, 1, C, 2], F)])
    K("ttnn.typecast", "_beta_logits", [t([1, 1, C, 2], F), dt("BFLOAT16")], {}, [t([1, 1, C, 2])])
    K("ttnn.reshape", "_beta_logits", [t([1, 1, C, 2]), lit([1, C, 2])], {}, [t([1, C, 2])])
    # qkv_rm + decay sums + reshapes
    K("ttnn.reshape", "kda_prefill_tp", [t([1, 1, C, 768]), lit([1, C, 768])], {}, [t([1, C, 768])])
    K(
        "ttnn.to_layout",
        "kda_prefill_tp",
        [t([1, C, 768]), lay("ROW_MAJOR")],
        {"memory_config": memk()},
        [t([1, C, 768], "BFLOAT16", "ROW_MAJOR")],
    )
    K(
        "ttnn.reshape",
        "kda_prefill_tp",
        [t([1, 1, C, 256]), lit([1, C, 256])],
        {},
        [t([1, C, 256])],
        "g / gate_out -> [1,C,width]",
    )
    K(
        "ttnn.multiply",
        "kda_prefill_tp",
        [t([1, 1, C, 256], F), t([1, 1, C, 1], F)],
        {},
        [t([1, 1, C, 256], F)],
        "g_valid",
    )
    K("ttnn.reshape", "kda_prefill_tp", [t([1, 1, C, 256], F), lit([nch, 32, 256])], {}, [t([nch, 32, 256], F)])
    K(
        "ttnn.sum",
        "kda_prefill_tp",
        [t([nch, 32, 256], F)],
        {"dim": lit(1), "keepdim": lit(True)},
        [t([nch, 1, 256], F)],
    )
    K("ttnn.reshape", "kda_prefill_tp", [t([nch, 1, 256], F), lit([nch, 2, 128])], {}, [t([nch, 2, 128], F)])
    K("ttnn.permute", "kda_prefill_tp", [t([nch, 2, 128], F), lit([1, 0, 2])], {}, [t([2, nch, 128], F)])
    K("ttnn.reshape", "kda_prefill_tp", [t([2, nch, 128], F), lit([2, nch, 128, 1])], {}, [t([2, nch, 128, 1], F)])
    K(
        "ttnn.reshape",
        "kda_prefill_tp",
        [t([1, 2, 128, 128], F), lit([2, 128, 128])],
        {},
        [t([2, 128, 128], F)],
        "state0",
    )
    K("ttnn.reshape", "kda_prefill_tp", [t([2, C, 128]), lit([2, C, 128])], {}, [t([2, C, 128])], "y")
    K(
        "ttnn.reshape",
        "kda_prefill_tp",
        [t([2, 128, 128], F), lit([1, 2, 128, 128])],
        {},
        [t([1, 2, 128, 128], F)],
        "final state",
    )
    K(
        "ttnn.reshape",
        "kda_prefill_tp",
        [t([1, C, 256]), lit([1, 1, C, 256])],
        {},
        [t([1, 1, C, 256])],
        "o -> o_proj input",
    )
    rec(
        "ttnn.copy",
        AP + "kda.py:333",
        MK,
        PH,
        [t([1, 3, 768], "BFLOAT16", "ROW_MAJOR"), t([1, 3, 768], "BFLOAT16", "ROW_MAJOR")],
        {},
        [],
        notes=kn + "; write_slot(state,0): conv carry in place",
        count=kc,
    )
    rec(
        "ttnn.copy",
        AP + "kda.py:334",
        MK,
        PH,
        [t([1, 2, 128, 128], F), t([1, 2, 128, 128], F)],
        {},
        [],
        notes=kn + "; write_slot: recurrent state in place",
        count=kc,
    )

    # ---------- DsaIndexer.keys expanded (prefill_tp.py _kg_rm / write_ring / _ring_src / _pooled) ----------
    def IX(op, src, a, kw, o, note="", mtp=False, cnt=None):
        rec(
            op,
            KP + ":DsaIndexer." + src,
            MK,
            PH,
            a,
            kw,
            o,
            notes=n
            + "; indexer keys on gathered rows (32 idx heads x 128; kpool 4; ape fp32 [1,1,1,128])"
            + ("; " + note if note else ""),
            count=cnt or dc + " (+ MTP layer in inv1)",
        )

    IX(
        "ttnn.slice",
        "_kg_rm",
        [t([1, 1, C, 256], F), lit([0, 0, 0, 0]), lit([1, 1, C, 128])],
        {},
        [t([1, 1, C, 128], F)],
        "k",
    )
    IX(
        "ttnn.slice",
        "_kg_rm",
        [t([1, 1, C, 256], F), lit([0, 0, 0, 128]), lit([1, 1, C, 256])],
        {},
        [t([1, 1, C, 128], F)],
        "g",
    )
    IX(
        "ttnn.layer_norm",
        "_kg_rm",
        [t([1, 1, C, 128], F)],
        {
            "weight": t([1, 1, 1, 128], F),
            "bias": t([1, 1, 1, 128], F),
            "epsilon": lit(1e-6),
            "compute_kernel_config": ckc(),
        },
        [t([1, 1, C, 128], F)],
    )
    IX(
        "ttnn.concat",
        "_kg_rm",
        [{"k": "tlist", "v": [t([1, 1, C, 128], F)] * 2}],
        {"dim": lit(-1)},
        [t([1, 1, C, 256], F)],
    )
    IX(
        "ttnn.to_layout",
        "_kg_rm",
        [t([1, 1, C, 256], F), lay("ROW_MAJOR")],
        {"memory_config": memk()},
        [t([1, 1, C, 256], F, "ROW_MAJOR")],
    )
    IX(
        "ttnn.reshape",
        "_ring_src",
        [t([1, 1, C, 256], F, "ROW_MAJOR"), lit([C, 256])],
        {},
        [t([C, 256], F, "ROW_MAJOR")],
    )
    IX("ttnn.to_layout", "_ring_src", [t([C, 256], F, "ROW_MAJOR"), lay("TILE")], {}, [t([C, 256], F)])
    IX("ttnn.typecast", "_ring_src", [t([C, 256], F), dt("BFLOAT16")], {}, [t([C, 256])])
    IX("ttnn.pad", "_ring_src", [t([C, 256]), lit([[0, 32], [0, 0]]), lit(0.0)], {}, [t([C + 32, 256])])
    IX(
        "ttnn.to_layout",
        "_ring_src",
        [t([C + 32, 256]), lay("ROW_MAJOR")],
        {"memory_config": memk()},
        [t([C + 32, 256], "BFLOAT16", "ROW_MAJOR")],
    )
    IX(
        "ttnn.embedding",
        "_ring_to",
        [t([1, 32], "UINT32", "ROW_MAJOR"), t([C + 32, 256], "BFLOAT16", "ROW_MAJOR")],
        {"layout": lay("TILE"), "dtype": dt("BFLOAT16")},
        [t([1, 32, 256])],
        "ring rows (last 32 + zero row)",
    )
    IX("ttnn.reshape", "_ring_to", [t([1, 32, 256]), lit([1, 1, 32, 256])], {}, [t([1, 1, 32, 256])])
    q = C // 4
    IX(
        "ttnn.reshape",
        "_pooled",
        [t([1, 1, C, 256], F, "ROW_MAJOR"), lit([1, 1, q, 1024])],
        {},
        [t([1, 1, q, 1024], F, "ROW_MAJOR")],
    )
    IX(
        "ttnn.to_layout",
        "_pooled",
        [t([1, 1, q, 1024], F, "ROW_MAJOR"), lay("TILE")],
        {"memory_config": memk()},
        [t([1, 1, q, 1024], F)],
    )
    for j in range(8):
        IX(
            "ttnn.slice",
            "_pooled",
            [t([1, 1, q, 1024], F), lit([0, 0, 0, 128 * j]), lit([1, 1, q, 128 * j + 128])],
            {},
            [t([1, 1, q, 128], F)],
            ("k" if j % 2 == 0 else "g") + f"_{j//2}",
        )
    P = t([1, 1, q, 128], F)
    IX("ttnn.add", "_pooled", [P, t([1, 1, 1, 128], F)], {}, [P], "g_j + ape_j (x4)")
    IX("ttnn.maximum", "_pooled", [P, P], {}, [P], "x3")
    IX("ttnn.subtract", "_pooled", [P, P], {}, [P], "g - max (x4)")
    IX("ttnn.exp", "_pooled", [P], {}, [P], "x4")
    IX("ttnn.add", "_pooled", [P, P], {}, [P], "den/num sums (x6)")
    IX("ttnn.multiply", "_pooled", [P, P], {}, [P], "e_j * k_j (x4)")
    IX("ttnn.divide", "_pooled", [P, P], {}, [P])
    IX("ttnn.typecast", "_pooled", [P, dt("BFLOAT16")], {}, [t([1, 1, q, 128])])

    # ---------- router glue + EP MoE glue expanded (fused_decoder.py FusedRouter.__call__, prefill_tp.py ffn / EpMoe._call_rows) ----------
    mc = "42 MoE layers"
    rec(
        "ttnn.slice",
        AP + "fused_decoder.py:1039",
        MK,
        PH,
        [t([1, 1, Cl, 320], F), lit([0, 0, 0, 0]), lit([1, 1, Cl, 288])],
        {},
        [t([1, 1, Cl, 288], F)],
        notes=n + "; router scores 320 -> 288 experts",
        count=mc,
    )
    rec(
        "ttnn.typecast",
        AP + "fused_decoder.py:1041",
        MK,
        PH,
        [t([1, 1, Cl, 288], F), dt("BFLOAT16")],
        {},
        [t([1, 1, Cl, 288])],
        notes=n,
        count=mc,
    )
    FF = KP + ":TPPrefill.ffn"
    rec(
        "ttnn.typecast",
        FF,
        MK,
        PH,
        [t([1, 1, Cl, 4096], F), dt("BFLOAT16")],
        {},
        [t([1, 1, Cl, 4096])],
        notes=n + "; x32 -> bf16 before gather",
        count=mc,
    )
    rec(
        "ttnn.gather",
        FF,
        MK,
        PH,
        [t([1, 1, Cl, 288])],
        {"dim": lit(-1), "index": t([1, 1, Cl, 8], "UINT16")},
        [t([1, 1, Cl, 8])],
        notes=n + "; unbiased scores at the 8 picks",
        count=mc,
    )
    rec("ttnn.typecast", FF, MK, PH, [t([1, 1, Cl, 8]), dt("FLOAT32")], {}, [t([1, 1, Cl, 8], F)], notes=n, count=mc)
    rec(
        "ttnn.typecast",
        FF,
        MK,
        PH,
        [t([1, 1, Cl, 8], "UINT16"), dt("FLOAT32")],
        {},
        [t([1, 1, Cl, 8], F)],
        notes=n + "; ids -> fp32 for packing",
        count=mc,
    )
    rec(
        "ttnn.concat",
        FF,
        MK,
        PH,
        [{"k": "tlist", "v": [t([1, 1, Cl, 8], F)] * 2}],
        {"dim": lit(-1)},
        [t([1, 1, Cl, 16], F)],
        notes=n,
        count=mc,
    )
    rec(
        "ttnn.all_gather",
        KP + ":TPPrefill.gather",
        MK,
        PH,
        [t([1, 1, Cl, 16], F)],
        {"dim": lit(2), "cluster_axis": lit(1), "memory_config": memk()},
        [t([1, 1, 4 * Cl, 16], F)],
        notes=n + "; routing pack gather",
        count=mc,
        ccl=ccl(1, 2, None),
    )
    rec(
        "ttnn.all_gather",
        KP + ":TPPrefill.gather",
        MK,
        PH,
        [t([1, 1, 4 * Cl, 16], F)],
        {"dim": lit(2), "cluster_axis": lit(0), "memory_config": memk()},
        [t([1, 1, C, 16], F)],
        notes=n + "; routing pack gather",
        count=mc,
        ccl=ccl(0, 2, None),
    )
    for a0 in (0, 8):
        rec(
            "ttnn.slice",
            FF,
            MK,
            PH,
            [t([1, 1, C, 16], F), lit([0, 0, 0, a0]), lit([1, 1, C, a0 + 8])],
            {},
            [t([1, 1, C, 8], F)],
            notes=n + "; ids / sel",
            count=mc,
        )
    rec(
        "ttnn.multiply",
        FF,
        MK,
        PH,
        [t([1, 1, C, 8], F), expr("pad keep mask [1,1,C,1] fp32")],
        {},
        [t([1, 1, C, 8], F)],
        conf="unresolved",
        notes=n + "; GLM53_PF_MOE_PADMASK=1: only when the chunk has pad rows (x2: ids and sel)",
        count=mc,
    )
    rec(
        "ttnn.add",
        FF,
        MK,
        PH,
        [t([1, 1, C, 8], F), expr("pad_ids [1,1,C,8] fp32")],
        {},
        [t([1, 1, C, 8], F)],
        conf="unresolved",
        notes=n + "; padmask",
        count=mc,
    )
    rec(
        "ttnn.typecast",
        FF,
        MK,
        PH,
        [t([1, 1, C, 8], F), dt("UINT16")],
        {},
        [t([1, 1, C, 8], "UINT16")],
        notes=n,
        count=mc,
    )
    EP = KP + ":EpMoe"
    G = min(C, 2048)
    if C > G:
        for spec, dtp in (([1, 1, C, 4096], "BFLOAT16"), ([1, 1, C, 8], "UINT16"), ([1, 1, C, 8], F)):
            rec(
                "ttnn.slice",
                EP + ".__call__",
                MK,
                PH,
                [t(spec, dtp), lit([0, 0, 0, 0]), lit([1, 1, G, spec[-1]])],
                {},
                [t([1, 1, G, spec[-1]], dtp)],
                notes=n + "; GLM53_PF_MOE_GROUP_ROWS=2048 row groups (starts 0,2048,4096,6144)",
                count=mc + " x 4 groups",
            )
        rec(
            "ttnn.concat",
            EP + ".__call__",
            MK,
            PH,
            [{"k": "tlist", "v": [t([1, 1, G, 4096])] * 4}],
            {"dim": lit(2), "memory_config": memk()},
            [t([1, 1, C, 4096])],
            notes=n,
            count=mc,
        )
    en = n + f"; EpMoe._call_rows on {G} rows, k=8 (plan/xffn/combine_rm are generic_op)"
    E = lambda op, a, kw, o, note="", conf="inferred": rec(
        op,
        EP + "._call_rows",
        MK,
        PH,
        a,
        kw,
        o,
        conf=conf,
        notes=en + ("; " + note if note else ""),
        count=mc + (" x 4 groups" if C > G else ""),
    )
    E("ttnn.typecast", [t([1, 1, G, 8], "UINT16"), dt("UINT32")], {}, [t([1, 1, G, 8], "UINT32")])
    E("ttnn.transpose", [t([1, 1, G, 8], "UINT32"), lit(-2), lit(-1)], {}, [t([1, 1, 8, G], "UINT32")])
    E("ttnn.reshape", [t([1, 1, 8, G], "UINT32"), lit([1, 8 * G])], {}, [t([1, 8 * G], "UINT32")])
    E(
        "ttnn.to_layout",
        [t([1, 8 * G], "UINT32"), lay("ROW_MAJOR")],
        {"memory_config": memk()},
        [t([1, 8 * G], "UINT32", "ROW_MAJOR")],
    )
    E("ttnn.sum", [t([1, 1, G, 8], F)], {"dim": lit(-1), "keepdim": lit(True)}, [t([1, 1, G, 1], F)])
    E("ttnn.add", [t([1, 1, G, 1], F), lit(1e-20)], {}, [t([1, 1, G, 1], F)])
    E("ttnn.reciprocal", [t([1, 1, G, 1], F)], {}, [t([1, 1, G, 1], F)])
    E("ttnn.multiply", [t([1, 1, G, 8], F), t([1, 1, G, 1], F)], {}, [t([1, 1, G, 8], F)])
    E("ttnn.multiply", [t([1, 1, G, 8], F), lit(2.5)], {}, [t([1, 1, G, 8], F)], "routed_scaling_factor")
    E("ttnn.typecast", [t([1, 1, G, 8], "UINT16"), dt("FLOAT32")], {}, [t([1, 1, G, 8], F)])
    E(
        "ttnn.gt",
        [t([1, 1, G, 8], F), expr("ep lo bound (scalar/tensor from ep_bounds)")],
        {},
        [t([1, 1, G, 8], F)],
        conf="unresolved",
    )
    E("ttnn.lt", [t([1, 1, G, 8], F), expr("ep hi bound")], {}, [t([1, 1, G, 8], F)], conf="unresolved")
    E("ttnn.multiply", [t([1, 1, G, 8], F), t([1, 1, G, 8], F)], {}, [t([1, 1, G, 8], F)], "local mask, and w * local")
    E("ttnn.reshape", [t([1, 1, G, 4096]), lit([G, 4096])], {}, [t([G, 4096])])
    E(
        "ttnn.to_layout",
        [t([G, 4096]), lay("ROW_MAJOR")],
        {"memory_config": memk()},
        [t([G, 4096], "BFLOAT16", "ROW_MAJOR")],
        "xffn_valid: no pad row",
    )

    # ---------- MTP fill (inv1 only: GLM53_MK_B=16 live 8 -> SPEC_KNOBS_B16, mtp_mode=trace, GLM53_SPEC_MTP_SPARSE=1) ----------
    MT = KP + ":TPPrefill._mtp_fill"
    MH = KP + ":TPPrefill._mtp_h"
    mn = n + "; MTP fill (inv1 only: spec decode on -> mtp_mode trace); r = C_l rows/chip"
    M_ = lambda op, src, a, kw, o, note="", conf="inferred": rec(
        op,
        src,
        MK,
        PH,
        a,
        kw,
        o,
        conf=conf,
        notes=mn + ("; " + note if note else ""),
        count="once per prefill chunk (inv1)",
    )
    for s_ in range(4):
        M_(
            "ttnn.slice",
            MH,
            [t([1, 1, Cl, 16384], F), lit([0, 0, 0, 4096 * s_]), lit([1, 1, Cl, 4096 * (s_ + 1)])],
            {},
            [t([1, 1, Cl, 4096], F)],
            "stream %d" % s_,
        )
    M_("ttnn.add", MH, [t([1, 1, Cl, 4096], F), t([1, 1, Cl, 4096], F)], {}, [t([1, 1, Cl, 4096], F)], "x3")
    M_("ttnn.multiply", MH, [t([1, 1, Cl, 4096], F), lit(0.25)], {}, [t([1, 1, Cl, 4096], F)])
    M_(
        "ttnn.rms_norm",
        MH,
        [t([1, 1, Cl, 4096], F)],
        {"weight": t([1, 1, 1, 4096]), "epsilon": lit(1e-5), "compute_kernel_config": ckc()},
        [t([1, 1, Cl, 4096], F)],
        "final norm weight TILE",
    )
    M_("ttnn.typecast", MH, [t([1, 1, Cl, 4096], F), dt("BFLOAT16")], {}, [t([1, 1, Cl, 4096])])
    M_(
        "ttnn.embedding",
        MT,
        [t([1, Cl], "UINT32", "ROW_MAJOR"), t([154880, 4096], "BFLOAT16", "ROW_MAJOR")],
        {"layout": lay("TILE"), "dtype": dt("BFLOAT16")},
        [t([1, Cl, 4096])],
        "MTP token ids; table layout inferred",
    )
    M_("ttnn.reshape", MT, [t([1, Cl, 4096]), lit([1, 1, Cl, 4096])], {}, [t([1, 1, Cl, 4096])])
    M_(
        "ttnn.rms_norm",
        MT,
        [t([1, 1, Cl, 4096])],
        {"weight": t([1, 1, 1, 4096], "BFLOAT16", "ROW_MAJOR"), "epsilon": lit(1e-5), "compute_kernel_config": ckc()},
        [t([1, 1, Cl, 4096])],
        "enorm / hnorm / in_norm (x3)",
    )
    M_("ttnn.concat", MT, [{"k": "tlist", "v": [t([1, 1, Cl, 4096])] * 2}], {"dim": lit(-1)}, [t([1, 1, Cl, 8192])])
    M_(
        "ttnn.linear",
        MT + " (pf_mm eh)",
        [t([1, 1, Cl, 8192]), t([1, 1, 8192, 4096])],
        {"memory_config": memk(), "compute_kernel_config": ckc("HiFi2", True), "dtype": dt("BFLOAT16")},
        [t([1, 1, Cl, 4096])],
        "eh_proj; weight sharding inferred (output full 4096)",
    )
    M_(
        "ttnn.linear",
        MT + " (pf_mm qa_kva)",
        [t([1, 1, Cl, 4096]), t([1, 1, 4096, 2048])],
        {"memory_config": memk(), "compute_kernel_config": ckc("HiFi2", True), "dtype": dt("BFLOAT16")},
        [t([1, 1, Cl, 2048])],
        "MTP q_a|kv_a",
    )
    M_("ttnn.slice", MT, [t([1, 1, Cl, 2048]), lit([0, 0, 0, 1536]), lit([1, 1, Cl, 2048])], {}, [t([1, 1, Cl, 512])])
    M_(
        "ttnn.rms_norm",
        MT,
        [t([1, 1, Cl, 512])],
        {"weight": t([1, 1, 1, 512], "BFLOAT16", "ROW_MAJOR"), "epsilon": lit(1e-5), "compute_kernel_config": ckc()},
        [t([1, 1, Cl, 512])],
        "kva norm",
    )
    M_(
        "ttnn.all_gather",
        KP + ":TPPrefill.gather",
        [t([1, 1, Cl, 512])],
        {"dim": lit(2), "cluster_axis": lit(1), "memory_config": memk()},
        [t([1, 1, 4 * Cl, 512])],
        "MTP latent gather (then tiles_to generic)",
    )
    rec(
        "ttnn.all_gather",
        KP + ":TPPrefill.gather",
        MK,
        PH,
        [t([1, 1, 4 * Cl, 512])],
        {"dim": lit(2), "cluster_axis": lit(0), "memory_config": memk()},
        [t([1, 1, C, 512])],
        notes=mn,
        count="once per prefill chunk (inv1)",
        ccl=ccl(0, 2, None),
    )
    R[-2]["multi_device"] = True
    R[-2]["ccl"] = ccl(1, 2, None)
    # MTP indexer keys = same ops as DsaIndexer.keys records above on xg [1,1,C,4096] (merged by dedupe); gather of xin = main gather records

# ===================== text_demo (models/demos/glm53_flash GLM53MeshModel) =====================
PF = "prefill"
DC = "decode"
tn = "text_demo questions_8-4users: max_seq_len 1024, 4 users/row x 8 rows; prefill T_pad=256 -> 32 rows per mesh row (sequence-parallel over DP axis 0), TP=4 over cols (axis 1); decode B=4 users per mesh row (padded to 32-row tile)"
rec(
    "ttnn.embedding",
    DM + "embedding.py:107",
    TD,
    PF,
    [t([1, 32], "UINT32", "ROW_MAJOR"), t([1, 1, 154880, 4096], "BFLOAT16", "ROW_MAJOR")],
    {"layout": lay("TILE"), "dtype": dt("BFLOAT16")},
    [t([1, 32, 4096])],
    notes=tn + "; same call in decode with [1,32] ids (B padded)",
    count="prefill + per decode step",
)
# KDA prefill ttkda
KK = DM + "ttkda/"
rec(
    "ttnn.linear",
    KK + "kda.py:403",
    TD,
    PF,
    [t([1, 1, 32, 4096]), t([1, 1, 4096, 6144])],
    {"compute_kernel_config": ckc("HiFi2", True)},
    [t([1, 1, 32, 6144])],
    notes=tn
    + "; KDA fused q/k/v projection, TP4 -> 16 heads x 128 x3; program config from config.py blocking (may be auto)",
    count="34 KDA layers",
)
rec(
    "ttnn.linear",
    KK + "kda.py:426",
    TD,
    PF,
    [t([1, 1, 32, 4096]), t([1, 1, 4096, 2048])],
    {"compute_kernel_config": ckc("HiFi4", True)},
    [t([1, 1, 32, 2048], "FLOAT32")],
    conf="unresolved",
    notes=tn + "; decay gate projection (low-rank f_a/f_b may be folded); softplus/multiply decay follows",
    count="34 KDA layers",
)
rec(
    "ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry",
    KK + "kda.py:537",
    TD,
    PF,
    [t([1, 32, 6144], "BFLOAT16", "ROW_MAJOR")],
    {},
    [t([1, 32, 2048])] * 3,
    notes=tn + "; carry across the SP rows",
    count="34 KDA layers",
)
for op, ln in [
    ("prepare_chunk_recurrence", 127),
    ("summarize_chunk_recurrence", 188),
    ("chain_affine_transforms", 341),
    ("affine_exclusive_scan", 386),
    ("recurrent_chunk_scan", 212),
]:
    rec(
        "ttnn.experimental.kda." + op,
        KK + f"recurrence.py:{ln}",
        TD,
        PF,
        [expr("16 heads x 1 chunk of 32 rows; states [16,128,128] fp32")],
        {},
        [],
        conf="unresolved",
        notes=tn + "; SP recurrence across the 8 mesh rows (prefix summaries gathered over DP axis)",
        count="34 KDA layers",
    )
rec(
    "ttnn.all_gather",
    KK + "recurrence.py:335",
    TD,
    PF,
    [expr("packed per-rank summaries [E|B] bf16")],
    {"cluster_axis": lit(0)},
    [],
    conf="unresolved",
    notes=tn
    + "; ttnn.all_gather unless SP axis has KDA_HIGH_BW_PREFIX_GATHER_LINKS links (then ttnn.experimental.high_bw_all_gather recurrence.py:323)",
    count="34 KDA layers",
    ccl=ccl(0, None, None),
)
rec(
    "ttnn.experimental.kda.sigmoid_gated_rms_norm",
    KK + "kda.py:456",
    TD,
    PF,
    [t([16, 32, 128]), t([1, 32, 2048])],
    {"num_heads": lit(16)},
    [t([1, 32, 2048])],
    notes=tn,
    count="34 KDA layers",
)
rec(
    "ttnn.linear",
    KK + "kda.py:474",
    TD,
    PF,
    [t([1, 1, 32, 2048]), t([1, 1, 2048, 4096])],
    {},
    [t([1, 1, 32, 4096])],
    notes=tn
    + "; KDA out proj partial (TP row-split), followed by reduce_scatter_minimal_async + all_gather_async over cols",
    count="34 KDA layers",
)
MSH = DM + "mesh.py"
rec(
    "ttnn.experimental.reduce_scatter_minimal_async",
    MSH + ":484",
    TD,
    PF,
    [t([1, 1, 32, 4096])],
    {
        "dim": lit(3),
        "cluster_axis": lit(1),
        "topology": lit("Linear"),
        "chunks_per_sync": lit(10),
        "num_workers_per_link": lit(2),
        "num_buffers_per_channel": lit(2),
    },
    [t([1, 1, 32, 1024])],
    notes=tn + "; GLMMesh TP reduce-scatter (KDA out); persistent buffers/semaphores",
    count="per KDA layer",
    ccl=ccl(1, 3, "Linear"),
)
rec(
    "ttnn.experimental.all_gather_async",
    MSH + ":467",
    TD,
    PF,
    [t([1, 1, 32, 1024])],
    {
        "dim": lit(3),
        "cluster_axis": lit(1),
        "topology": lit("Linear"),
        "chunks_per_sync": lit(10),
        "num_workers_per_link": lit(2),
        "num_buffers_per_channel": lit(2),
    },
    [t([1, 1, 32, 4096])],
    notes=tn + "; all_gather_cols",
    count="per KDA layer",
    ccl=ccl(1, 3, "Linear"),
)
rec(
    "ttnn.experimental.all_gather_async",
    MSH + ":467",
    TD,
    PF,
    [t([1, 1, 32, 512])],
    {"dim": lit(2), "cluster_axis": lit(0), "topology": lit("Linear")},
    [t([1, 1, 256, 512])],
    notes=tn + "; DSA all_gather_rows of latent c (also indexer k/g)",
    count="11 DSA layers x ~3",
    ccl=ccl(0, 2, "Linear"),
)
rec(
    "ttnn.all_reduce",
    MSH + ":585",
    TD,
    PF,
    [t([1, 1, 256, 4096])],
    {"cluster_axis": lit(1)},
    [t([1, 1, 256, 4096])],
    conf="inferred",
    notes=tn
    + "; prefill TP all-reduce (in_prefill -> generic ttnn.all_reduce; decode uses fabric RowExchange generic op instead); rows of DSA o_proj / MoE output",
    count="per DSA/FFN layer in prefill",
    ccl=ccl(1, None, None),
)
# DSA prefill
DS = DM + "dsa.py"
rec(
    "ttnn.linear",
    DS + ":_stem",
    TD,
    PF,
    [t([1, 1, 32, 4096]), t([1, 1, 4096, 2336])],
    {"dtype": dt("BFLOAT16"), "compute_kernel_config": ckc("HiFi2", True)},
    [t([1, 1, 32, 2336])],
    notes=tn + "; fused stem qa1536+kva512+indexer k/w (2336)",
    count="11 DSA layers (prefill + decode)",
)
rec(
    "ttnn.rms_norm",
    DS + ":1250",
    TD,
    PF,
    [t([1, 1, 32, 1536])],
    {"epsilon": lit(1e-5), "weight": t([1, 1, 1, 1536], "BFLOAT16", "ROW_MAJOR"), "compute_kernel_config": ckc()},
    [t([1, 1, 32, 1536])],
    notes=tn + "; same shapes in decode (dsa.py:2218)",
    count="11 DSA layers",
)
rec(
    "ttnn.rms_norm",
    DS + ":1259",
    TD,
    PF,
    [t([1, 1, 32, 512])],
    {"epsilon": lit(1e-5), "weight": t([1, 1, 1, 512], "BFLOAT16", "ROW_MAJOR"), "compute_kernel_config": ckc()},
    [t([1, 1, 32, 512])],
    notes=tn + "; same in decode (dsa.py:2223)",
    count="11 DSA layers",
)
rec(
    "ttnn.linear",
    DS + ":_q",
    TD,
    PF,
    [t([1, 1, 32, 1536]), t([1, 1, 1536, 4096])],
    {"dtype": dt("BFLOAT16")},
    [t([1, 1, 32, 4096])],
    notes=tn + "; q_b 16 heads x 256",
    count="11 DSA layers (prefill+decode)",
)
rec(
    "ttnn.experimental.paged_fill_cache",
    DS + ":781",
    TD,
    PF,
    [t([1, 1, 256, 512]), t([1, 1, 256, 512]), t([4, 32], "INT32", "ROW_MAJOR")],
    {"batch_idx": lit(0)},
    [],
    conf="inferred",
    notes=tn
    + "; latent cache fill per user (block size/page table inferred); indexer pool/ring caches same op (indexer.py:288/366)",
    count="11 DSA layers x users",
)
rec(
    "ttnn.linear",
    DS + ":1338",
    TD,
    PF,
    [t([1, 1, 256, 512]), t([1, 1, 512, 4096])],
    {"dtype": dt("BFLOAT16"), "compute_kernel_config": ckc("HiFi2", True)},
    [t([1, 1, 256, 4096])],
    notes=tn + "; dense prefill: K from latent (16x256); same for V (1339)",
    count="2 x 11 DSA layers",
)
rec(
    "ttnn.transformer.scaled_dot_product_attention",
    DS + ":1352",
    TD,
    PF,
    [t([1, 16, 32, 256]), t([1, 16, 256, 256]), t([1, 16, 256, 256])],
    {
        "is_causal": lit(True),
        "program_config": {"k": "cfg", "kind": "SDPAProgramConfig", "fields": {"note": "sdpa_prefill_cfg"}},
    },
    [t([1, 16, 32, 256])],
    conf="inferred",
    notes=tn
    + "; row-sharded q (32 rows this mesh row) vs all 256 keys with windowed_q_token_offset / cu_window_seqlens; dense only (T<=split 256)",
    count="11 DSA layers",
)
rec(
    "ttnn.layer_norm",
    DM + "indexer.py:474",
    TD,
    PF,
    [t([1, 1, 32, 128], "FLOAT32")],
    {"epsilon": lit(1e-6)},
    [t([1, 1, 32, 128], "FLOAT32")],
    notes=tn + "; indexer key norm (decode: indexer.py:712)",
    count="11 DSA layers",
)
# DSA decode
rec(
    "ttnn.experimental.paged_update_cache",
    DS + ":794",
    TD,
    DC,
    [t([1, 4, 1, 512]), t([1, 1, 4, 512])],
    {"update_idxs_tensor": t([4], "INT32", "ROW_MAJOR"), "page_table": t([4, 32], "INT32", "ROW_MAJOR")},
    [],
    conf="inferred",
    notes=tn + "; latent cache append per step (also indexer ring/pool caches indexer.py:377/390)",
    count="11 DSA layers x decode steps",
)
rec(
    "ttnn.transformer.paged_flash_multi_latent_attention_decode",
    DS + ":2281",
    TD,
    DC,
    [t([1, 4, 16, 512])],
    {
        "cur_pos_tensor": t([4], "INT32", "ROW_MAJOR"),
        "page_table_tensor": t([4, 32], "INT32", "ROW_MAJOR"),
        "program_config": {"k": "cfg", "kind": "SDPAProgramConfig", "fields": {"note": "_decode_sdpa_config(B)"}},
    },
    [t([1, 4, 16, 512])],
    conf="inferred",
    notes=tn
    + "; dense MLA decode (all positions < DENSE_EXACT 2051 -> no sparse rows); GLM53_DSA_FUSED=0 -> non-fused path; q_lat transposed [1,B,H,L]",
    count="11 DSA layers x decode steps",
)
rec(
    "ttnn.transpose",
    DS + ":2275",
    TD,
    DC,
    [t([1, 16, 4, 512]), lit(1), lit(2)],
    {},
    [t([1, 4, 16, 512])],
    notes=tn,
    count="2 x 11 DSA layers x decode steps",
)
rec(
    "ttnn.experimental.indexer_score_dsa",
    DM + "indexer.py:1098",
    TD,
    DC,
    [expr("q [1,H_idx,B,128], pool cache")],
    {},
    [],
    conf="unresolved",
    notes=tn
    + "; indexer maintenance/score in decode may be skipped while all positions are dense-exact; listed for coverage",
    count="11 DSA layers x steps (if reached)",
)
# MoE (router + shared)
MO = DM + "moe.py"
rec(
    "ttnn.linear",
    MO + ":_scores",
    TD,
    PF,
    [t([1, 1, 32, 4096], "FLOAT32"), t([1, 1, 4096, 288], "FLOAT32")],
    {"dtype": dt("FLOAT32")},
    [t([1, 1, 32, 288], "FLOAT32")],
    conf="inferred",
    notes=tn + "; router logits (fused sigmoid default)",
    count="42 MoE layers (prefill + decode)",
)
rec(
    "ttnn.sigmoid",
    MO + ":636",
    TD,
    PF,
    [t([1, 1, 32, 288], "FLOAT32")],
    {},
    [t([1, 1, 32, 288], "FLOAT32")],
    notes=tn,
    count="42 MoE layers",
)
rec(
    "ttnn.topk",
    MO + ":682",
    TD,
    PF,
    [t([1, 1, 32, 288], "FLOAT32")],
    {"k": lit(8), "dim": lit(-1), "largest": lit(True), "sorted": lit(True)},
    [t([1, 1, 32, 8], "FLOAT32"), t([1, 1, 32, 8], "UINT16")],
    notes=tn + "; fp32 stable topk",
    count="42 MoE layers",
)
rec(
    "ttnn.clamped_silu_glu",
    DM + "mlp.py:93",
    TD,
    PF,
    [t([1, 1, 32, 512]), t([1, 1, 32, 512]), lit(10.0)],
    {},
    [t([1, 1, 32, 512])],
    notes=tn + "; shared expert (2048/4 TP) and dense MLP layers 0-2 (12288/4=3072)",
    count="45 layers",
)
# head
HD = DM + "model_head.py"
rec(
    "ttnn.rms_norm",
    HD + ":163",
    TD,
    PF,
    [t([1, 1, 32, 4096], "FLOAT32")],
    {"epsilon": lit(1e-5), "weight": t([1, 1, 1, 4096], "BFLOAT16", "ROW_MAJOR"), "compute_kernel_config": ckc()},
    [t([1, 1, 32, 4096], "FLOAT32")],
    notes=tn,
    count="once per prefill + per decode step",
)
rec(
    "ttnn.matmul",
    HD + ":229",
    TD,
    PF,
    [t([1, 1, 32, 4096]), t([1, 1, 4096, 38720])],
    {"compute_kernel_config": ckc()},
    [t([1, 1, 32, 38720])],
    conf="inferred",
    notes=tn + "; lm_head vocab 154880/4 per col chip",
    count="once per prefill + per decode step",
)
rec(
    "ttnn.untilize",
    HD + ":189",
    TD,
    DC,
    [t([1, 1, 32, 38720])],
    {"use_multicore": lit(True)},
    [t([1, 1, 32, 38720], "BFLOAT16", "ROW_MAJOR")],
    notes=tn + "; greedy",
    count="per decode step",
)
rec(
    "ttnn.argmax",
    HD + ":190",
    TD,
    DC,
    [t([1, 1, 32, 38720], "BFLOAT16", "ROW_MAJOR")],
    {"dim": lit(-1), "keepdim": lit(True)},
    [t([1, 1, 32, 1], "UINT32", "ROW_MAJOR")],
    notes=tn + "; per-chip argmax then cross-chip select",
    count="per decode step",
)


# ---- dedupe identical encodings (merge sources / notes) ----
M = {}
for r in R:
    key = json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"], r["phase"]], sort_keys=True)
    if key in M:
        m = M[key]
        for s_ in r["source"].split("; "):
            if s_ not in m["source"].split("; "):
                m["source"] += "; " + s_
        for t_ in r["reached_from"]:
            if t_ not in m["reached_from"]:
                m["reached_from"].append(t_)
        if r["notes"] not in m["notes"] and len(m["notes"]) < 1500:
            m["notes"] += " || " + r["notes"]
        if r["confidence"] == "unresolved":
            m["confidence"] = "unresolved"
    else:
        M[key] = r
R = list(M.values())

# ===================== skipped =====================
S = []


def sk(op, src, reason):
    S.append({"op": op, "source": src, "reason": reason})


for f in [
    "mk_stack",
    "mk_layer",
    "mk_dense",
    "mk_sparse",
    "mk_mla",
    "mk_moe",
    "mk_experts",
    "mk_ffn",
    "mk_head",
    "mk_readers",
    "mhc_pre",
    "mhc_post",
    "kda_pre",
    "kda_rec",
    "router_tail",
    "fabric_ar",
    "fabric_stream",
    "ds_mm",
    "mm_stream",
    "tp8_layer",
    "tp8_sparse",
    "tp_dsa",
    "tp_mla",
    "tp_stack",
    "spec_mtp",
]:
    sk(
        "ttnn.generic_op",
        AP + f + ".py",
        "decode megakernel / MTP speculative step (test_mk_e2e StackBackend): custom generic_op program",
    )
for f in [
    "page_gather",
    "latents_rm_bounded",
    "rows_at/rows_to/tiles_to",
    "expand_rows",
    "_mhc_mix (mhc pre/post)",
    "StateIO",
    "EpMoe plan/_xffn/_combine_rm/_dispatch",
    "MkHead",
]:
    sk("ttnn.generic_op", AP + "prefill_tp.py:" + f, "TP prefill helper implemented as generic_op")
for f in [
    "MhcPreBlock",
    "post_mix",
    "kda_decode",
    "RowExchange (fabric TP all-reduce decode)",
    "expert_stream (routed experts prefill<=256 tok + decode)",
]:
    sk("ttnn.generic_op", DM + "../custom_ops/" + f, "text_demo custom op (generic_op)")
sk(
    "(none)",
    "models/demos/glm53_flash/tests/*_host.py; test_shard_plan_8x4.py",
    "host-only suites (bh_p150b_civ2): no mesh_device fixture, run with --noconftest, ttnn stubbed via MagicMock/ModuleType or source-text asserts; test_zz_no_ttnn_was_imported_by_the_suite enforces it -> zero device ops",
)
NOTES = (
    "Static analysis only. test_mk_e2e: decode = megakernel generic_op (skipped); real ttnn ops come from the TP prefill (autoports/zai_org_glm_5_3_flash/tt/prefill_tp.py, settings from galaxy_defaults GD.apply), buckets C=2048/8192 compiled at warmup; 2nd invocation (B=1, SEQ 1M) adds sparse windows t up to 1048576 (records listed for 32768..131072 only; larger t ladder 196608..1048576 has same op set with tw scaled). Manifest bug: job-level env for mk e2e merged invocation-1 vars (GLM53_MK_LIVE=8, SPEC_AB, EXPECT_SPEC_STEP) though yaml invocation 2 sets only B=1/ISL/SEQ. "
    "Per-invocation env (inline VAR=x applies only to its command): inv1 B=16 live=8 -> spec (SPEC_KNOBS_B16, MTP sparse) -> _mtp_fill ops recorded (phase prefill, notes 'MTP fill'); inv2 B=1 -> plain decode, no MTP. Glue ops are recorded one record per distinct call encoding (identical encodings merged, multiplicity in notes/count_hint). text_demo: only partially traced; mHC/KDA-decode/TP-allreduce(decode)/routed experts are custom generic ops; shapes for text_demo are per-device inferred from TP4 x SP8 layout; KDA recurrence + indexer decode records are unresolved. Config dims from models/demos/glm53_flash/tt/config.py GLM53FlashConfig defaults."
)
json.dump({"cluster": "glm53_flash", "records": R, "skipped": S, "notes": NOTES}, open(OUT, "w"), indent=1)
print(len(R), len(set(r["op"] for r in R)), len(S))
from collections import Counter

print(Counter(r["confidence"] for r in R))
