# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, math, copy

OUT = "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/gemma4.json"
G = "models/demos/gemma4/"
SKU = ["bh_quietbox_2"]
M4 = {"shape": [1, 4], "skus": SKU}
M41 = {"shape": [4, 1], "skus": SKU}
M1 = {"shape": [1, 1], "skus": SKU}
GRID = (11, 10)  # harvested P150 worker grid (dram_sharded/operations comments: 11 columns on the CI P150s)

DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
L1 = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}


def ws_l1(cols, rows, shape):
    return {
        "layout": "WIDTH_SHARDED",
        "buffer": "L1",
        "shard": {"grid": [[0, 0, cols - 1, rows - 1]], "shape": list(shape), "orientation": "ROW_MAJOR"},
    }


def ws_dram(k, n):
    pn = math.ceil(n / 256) * 256
    return {
        "layout": "WIDTH_SHARDED",
        "buffer": "DRAM",
        "shard": {"grid": [[0, 0, 7, 0]], "shape": [k, pn // 8], "orientation": "ROW_MAJOR"},
    }


HS_L1_Q = {
    "layout": "HEIGHT_SHARDED",
    "buffer": "L1",
    "shard": None,
}  # L1_HEIGHT_SHARDED_MEMORY_CONFIG (op-chosen grid)


def T(shape, dtype="BFLOAT16", layout="TILE", mem=DRAM):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": mem}


def lit(v):
    return {"k": "lit", "v": v}


def memk(m):
    d = dict(m)
    d["k"] = "mem"
    return d


def cfg(kind, **f):
    return {"k": "cfg", "kind": kind, "fields": f}


def dt(v):
    return {"k": "dtype", "v": v}


def lay(v):
    return {"k": "layout", "v": v}


def expr(v):
    return {"k": "expr", "v": v}


CK_PREFILL_LIN = cfg(
    "BlackholeComputeKernelConfig",
    math_fidelity="HiFi2",
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)
CK_NORM_PREFILL = cfg(
    "BlackholeComputeKernelConfig",
    math_fidelity="HiFi4",
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
CK_NORM_DECODE = cfg(
    "BlackholeComputeKernelConfig", math_fidelity="HiFi4", math_approx_mode=True, fp32_dest_acc_en=False
)
CK_HEADNORM_PREFILL = cfg(
    "BlackholeComputeKernelConfig",
    math_fidelity="HiFi4",
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
CK_HEADNORM_DECODE = cfg(
    "BlackholeComputeKernelConfig",
    math_fidelity="HiFi4",
    math_approx_mode=True,
    fp32_dest_acc_en=False,
    packer_l1_acc=False,
)
CK_SDPA = cfg(
    "BlackholeComputeKernelConfig",
    math_fidelity="HiFi4",
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)

MODELS = {
    "gemma-4-31b": dict(
        H=5376,
        s=dict(nq=8, nkv=4, hd=256),
        g=dict(nq=8, nkv=1, hd=512, rep=False),
        I=5376,
        moe=False,
        attn_dt="BFLOAT8_B",
        mlp_dt="BFLOAT8_B",
    ),
    "gemma-4-12b": dict(
        H=3840,
        s=dict(nq=4, nkv=2, hd=256),
        g=dict(nq=4, nkv=1, hd=512, rep=True),
        I=3840,
        moe=False,
        attn_dt="BFLOAT8_B",
        mlp_dt="BFLOAT8_B",
    ),
    "gemma-4-26b-a4b": dict(
        H=2816,
        s=dict(nq=4, nkv=2, hd=256),
        g=dict(nq=4, nkv=1, hd=512, rep=True),
        I=544,
        moe=True,
        attn_dt="BFLOAT16",
        mlp_dt="BFLOAT16",
        E=32,
        Ie=704,
        exp_dt="BFLOAT8_B",
    ),
}
for m in MODELS.values():
    for lt in ("s", "g"):
        d = m[lt]
        d["q"] = d["nq"] * d["hd"]
        d["qkv"] = d["q"] + 2 * d["nkv"] * d["hd"]
# decode DRAM-sharded program configs computed with dram_sharded.decode_progcfg logic (scratch dpc.py)
DPC = {  # (model, proj, dtype) -> (cols, rows, in0_block_w, per_core_N, act_shard_w)
    ("gemma-4-31b", "wqkv_s", "BFLOAT8_B"): (8, 1, 7, 16, 672),
    ("gemma-4-31b", "wqkv_g", "BFLOAT8_B"): (8, 1, 7, 20, 672),
    ("gemma-4-31b", "o_s", "BFLOAT8_B"): (8, 1, 16, 21, 256),
    ("gemma-4-31b", "o_g", "BFLOAT8_B"): (8, 1, 16, 21, 512),
    ("gemma-4-31b", "gu", "BFLOAT8_B"): (8, 7, 6, 6, 96),
    ("gemma-4-31b", "down", "BFLOAT8_B"): (8, 7, 12, 3, 96),
    ("gemma-4-31b", "wqkv_s", "BFLOAT16"): (8, 1, 7, 16, 672),
    ("gemma-4-31b", "wqkv_g", "BFLOAT16"): (8, 1, 7, 20, 672),
    ("gemma-4-31b", "o_s", "BFLOAT16"): (8, 1, 8, 21, 256),
    ("gemma-4-31b", "o_g", "BFLOAT16"): (8, 1, 8, 21, 512),
    ("gemma-4-31b", "gu", "BFLOAT16"): (8, 7, 3, 6, 96),
    ("gemma-4-31b", "down", "BFLOAT16"): (8, 7, 6, 3, 96),
    ("gemma-4-12b", "wqkv_s", "BFLOAT8_B"): (8, 1, 15, 8, 480),
    ("gemma-4-12b", "wqkv_g", "BFLOAT8_B"): (8, 3, 15, 4, 160),
    ("gemma-4-12b", "o_s", "BFLOAT8_B"): (8, 1, 16, 15, 128),
    ("gemma-4-12b", "o_g", "BFLOAT8_B"): (8, 1, 16, 15, 256),
    ("gemma-4-12b", "gu", "BFLOAT8_B"): (8, 5, 12, 6, 96),
    ("gemma-4-12b", "down", "BFLOAT8_B"): (8, 5, 15, 3, 96),
    ("gemma-4-12b", "wqkv_s", "BFLOAT16"): (8, 1, 15, 8, 480),
    ("gemma-4-12b", "wqkv_g", "BFLOAT16"): (8, 3, 15, 4, 160),
    ("gemma-4-12b", "o_s", "BFLOAT16"): (8, 1, 8, 15, 128),
    ("gemma-4-12b", "o_g", "BFLOAT16"): (8, 1, 8, 15, 256),
    ("gemma-4-12b", "gu", "BFLOAT16"): (8, 5, 6, 6, 96),
    ("gemma-4-12b", "down", "BFLOAT16"): (8, 5, 12, 3, 96),
}

R = []


def rec(
    op,
    source,
    reached,
    models,
    phase,
    mesh,
    args,
    kwargs=None,
    outs=None,
    conf="inferred",
    notes="",
    count=None,
    ccl=None,
):
    r = {
        "op": op,
        "source": source,
        "reached_from": reached,
        "models": models,
        "phase": phase,
        "mesh": mesh,
        "multi_device": ccl is not None,
        "args": args,
        "kwargs": kwargs or {},
        "outs": outs or [],
        "confidence": conf,
        "notes": notes,
    }
    if ccl is not None:
        r["ccl"] = ccl
    if count:
        r["count_hint"] = count
    R.append(r)


def CCL(dim, axis=1, topo="Linear", links=2, ring=4):
    return {"cluster_axis": axis, "topology": topo, "num_links": links, "dim": dim, "ring_size": ring}


# ---------------- test-id groups ----------------
DEMO = lambda m: [f"{G}demo/text_demo.py::test_demo[1x4-prefill_128]"]
E2E_MODEL = {
    "gemma-4-31b": [
        f"{G}demo/text_demo.py::test_demo[1x4-prefill_128]",
        f"{G}tests/unit/test_model.py::test_full_model[1x4]",
        f"{G}tests/test_prose_accuracy.py",
        f"{G}tests/test_token_accuracy.py (-k batch_1)",
        f"{G}tests/unit/test_packed_verify.py::test_packed_verify_matches_sequential[1x4]",
    ],
    "gemma-4-12b": [
        f"{G}demo/text_demo.py::test_demo[1x4-prefill_128]",
        f"{G}tests/unit/test_model.py::test_full_model[1x4]",
        f"{G}tests/test_prose_accuracy.py",
        f"{G}tests/unit/test_packed_verify.py::test_packed_verify_matches_sequential[1x4]",
        f"{G}tests/unit/test_mm_prefill_vision_device.py::test_vision_attention_survives_cached_prefix_and_chunking[1x4]",
    ],
    "gemma-4-26b-a4b": [f"{G}demo/text_demo.py::test_demo[1x4-prefill_128]"],
}


def e2e(ms):
    out = []
    for m in ms:
        for t in E2E_MODEL[m]:
            if t not in out:
                out.append(t)
    return out


DENSE = ["gemma-4-31b", "gemma-4-12b"]
ALL = ["gemma-4-31b", "gemma-4-12b", "gemma-4-26b-a4b"]
UNIT_ATTN = lambda S, lt: [
    f"{G}tests/unit/test_attention.py::test_attention_prefill[seq{S}-{'sliding' if lt=='s' else 'global'}-1x4]"
]
UNIT_LAYER = lambda S: [f"{G}tests/unit/test_layer.py::test_layer_forward[prefill_{S}-sliding-1x4]"]

# =====================================================================================================
# 1) MODEL-LEVEL PREFILL (build profile ON, GEMMA4_PREFILL_SEQ_PARALLEL on: residual rows S/tp per chip), S=128
# =====================================================================================================
S = 128
SL = 32
for name, m in MODELS.items():
    H = m["H"]
    ms = [name]
    rf = e2e(ms)
    ph = "prefill"
    dense = not m["moe"]
    base_note = "model-level prefill under the 4-chip BH build profile (mesh_orientation.DENSE_DECODE_FUSION_ON / DECODE_FUSION_ON); S=128 is the demo CI bucket (prose/token-accuracy/full-model/packed-verify prompt lengths come from tokenized prompts -> other S buckets, unresolved)."
    # embedding
    rec(
        "ttnn.embedding",
        "models/demos/gemma4/tt/model.py:1828",
        rf,
        ms,
        ph,
        M4,
        [T([1, S], "UINT32", "ROW_MAJOR"), T([1, 1, 262144, H // 4], "BFLOAT16", "ROW_MAJOR")],
        {"dtype": dt("BFLOAT16")},
        [T([1, S, H // 4], "BFLOAT16", "ROW_MAJOR")],
        notes="column-parallel embedding table (hidden/TP per chip); tokens reshaped to [1,S] (model.py:2760). "
        + base_note,
    )
    rec(
        "ttnn.multiply",
        "models/demos/gemma4/tt/model.py:1829",
        rf,
        ms,
        ph,
        M4,
        [T([1, S, H // 4], "BFLOAT16", "ROW_MAJOR"), lit(round(math.sqrt(H), 4))],
        {},
        [T([1, S, H // 4], "BFLOAT16", "ROW_MAJOR")],
        notes="embed_scale = sqrt(hidden_size)",
    )
    rec(
        "ttnn.unsqueeze_to_4D",
        "models/demos/gemma4/tt/model.py:1833",
        rf,
        ms,
        ph,
        M4,
        [T([1, S, H // 4], "BFLOAT16", "ROW_MAJOR")],
        {},
        [T([1, 1, S, H // 4], "BFLOAT16", "ROW_MAJOR")],
    )
    rec(
        "ttnn.all_gather",
        "models/demos/gemma4/tt/ccl.py:967 (ccl_allgather via model.py:1836 embed_tokens)",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, S, H // 4], "BFLOAT16", "ROW_MAJOR")],
        {"dim": lit(3), "cluster_axis": lit(1), "memory_config": memk(DRAM)},
        [T([1, 1, S, H], "BFLOAT16", "ROW_MAJOR")],
        ccl=CCL(3),
        notes="sync all_gather (GEMMA4_CCL_ASYNC off); topology Linear on 4-chip BH (default_ccl_topology), num_links=2 (BH) from the CCLManager / fabric.",
    )
    rec(
        "ttnn.to_layout",
        "models/demos/gemma4/tt/model.py:2765",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, S, H], "BFLOAT16", "ROW_MAJOR"), lay("TILE")],
        {},
        [T([1, 1, S, H])],
    )
    rec(
        "ttnn.mesh_partition",
        "models/demos/gemma4/tt/model.py:1448",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, S, H])],
        {"dim": lit(2), "cluster_axis": lit(1), "memory_config": memk(DRAM)},
        [T([1, 1, SL, H])],
        ccl=CCL(2, links=None),
        notes="GEMMA4_PREFILL_SEQ_PARALLEL (profile default on for both 4-chip BH builds; S % (32*tp)==0, L1_SMALL present via test_factory l1_small_size).",
    )
    nl = 4 if dense else 7
    rec(
        "ttnn.rms_norm",
        "models/demos/gemma4/tt/rms_norm.py:280",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, SL, H])],
        {
            "weight": T([1, 1, H // 32, 32], "BFLOAT16", "ROW_MAJOR"),
            "epsilon": lit(1e-6),
            "compute_kernel_config": CK_NORM_PREFILL,
        },
        [T([1, 1, SL, H])],
        count=f"{'4' if dense else '5'} per layer (input/post_attn/pre_ffw/post_ffw{'/post_ffw_1' if not dense else ''}) on the S/tp rows",
        notes="RMSNorm.forward prefill path (weight = tt_weight_tile [1,1,H/32,32] ROW_MAJOR reshaped... recorded as stored)",
    )
    if not dense:
        rec(
            "ttnn.rms_norm",
            "models/demos/gemma4/tt/rms_norm.py:280",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H])],
            {
                "weight": T([1, 1, H // 32, 32], "BFLOAT16", "ROW_MAJOR"),
                "epsilon": lit(1e-6),
                "compute_kernel_config": CK_NORM_PREFILL,
            },
            [T([1, 1, S, H])],
            count="pre_ffw/pre_ffw_2/post_ffw_2 norms on the gathered moe_rows (layer.py:477-505)",
            notes="MoE layer gathers the residual once (moe_rows) for MLP/router/experts",
        )
    rec(
        "ttnn.all_gather",
        "models/demos/gemma4/tt/ccl.py:967 (ccl_allgather dim=2 via layer.py:405,478,493; model.py:1650)",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, SL, H])],
        {"dim": lit(2), "cluster_axis": lit(1), "memory_config": memk(DRAM)},
        [T([1, 1, S, H])],
        ccl=CCL(2),
        count="2 per layer + 1 before final norm",
        notes="seq-parallel residual gathers",
    )
    rec(
        "ttnn.reduce_scatter",
        "models/demos/gemma4/tt/ccl.py:910 (ccl_reduce_scatter_rows via layer.py:461,496)",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, S, H])],
        {"dim": lit(3), "cluster_axis": lit(1), "memory_config": memk(DRAM), "use_l1_small_for_semaphores": lit(True)},
        [T([1, 1, S, H // 4])],
        ccl=CCL(3),
        count=f"{2 if dense else 3} per layer",
        notes="TP partial sums of o_proj / down / experts (deferred_tp_reduce)",
    )
    rec(
        "ttnn.experimental.all_to_all_async_generic",
        "models/demos/gemma4/tt/ccl.py:918",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, S, H // 4])],
        {
            "in_dim": lit(3),
            "out_dim": lit(2),
            "persistent_output_buffer": lit(None),
            "num_links": lit(2),
            "memory_config": memk(DRAM),
            "topology": lit("Linear"),
            "cluster_axis": lit(1),
        },
        [T([1, 1, SL, H])],
        ccl=CCL(2),
        count=f"{2 if dense else 3} per layer",
    )
    rec(
        "ttnn.add",
        "models/demos/gemma4/tt/layer.py:471; models/demos/gemma4/tt/layer.py:538",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, SL, H]), T([1, 1, SL, H])],
        {},
        [T([1, 1, SL, H])],
        count="2 per layer",
    )
    rec(
        "ttnn.multiply",
        "models/demos/gemma4/tt/layer.py:560",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, SL, H]), expr("layer_scalar (python float from checkpoint)")],
        {},
        [T([1, 1, SL, H])],
        conf="inferred",
        notes="only when layer_scalar != 1.0 (real checkpoints); per layer",
    )
    # attention prefill S=128 per layer type
    for lt in ("s", "g"):
        a = m[lt]
        nq, nkv, hd, qkv, q = a["nq"], a["nkv"], a["hd"], a["qkv"], a["q"]
        tag = "sliding" if lt == "s" else "global"
        wmem = ws_dram(H, qkv) if dense else DRAM
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/dram_sharded.py:819 (DramShardedLinear prefill via attention/operations.py:97)"
            if dense
            else "models/demos/gemma4/tt/decode_matmul.py:169 (DecodeLinear prefill via attention/operations.py:99)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H]), T([1, 1, H, qkv], m["attn_dt"], "TILE", wmem)],
            (
                {
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCastProgramConfig",
                        note="dram_sharded.prefill_progcfg / prefill_wide_progcfg (8x10 base grid, wide-grid policy) -- fields not resolved",
                    ),
                    "compute_kernel_config": CK_PREFILL_LIN,
                    "memory_config": memk(DRAM),
                }
                if dense
                else {"compute_kernel_config": CK_PREFILL_LIN}
            ),
            [T([1, 1, S, qkv])],
            notes=f"{tag} wqkv (per-chip q {nq}x{hd} + k/v {nkv}x{hd}{' (kv head replicated: kv<tp)' if a.get('rep') else ''}); weight dtype from precision_overrides.json",
        )
        rec(
            "ttnn.experimental.nlp_create_qkv_heads",
            "models/demos/gemma4/tt/attention/operations.py:144",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, qkv])],
            {
                "num_heads": lit(nq),
                "num_kv_heads": lit(nkv),
                "transpose_k_heads": lit(False),
                "memory_config": memk(DRAM),
            },
            [T([1, nq, S, hd]), T([1, nkv, S, hd]), T([1, nkv, S, hd])],
            notes=f"{tag} layer",
        )
        if dense:
            pass  # QkvNormRopePrefill (generic_op) replaces per-head norms + rope
        else:
            for nh, wname in ((nq, "q"), (nkv, "k"), (nkv, "v")):
                rec(
                    "ttnn.reshape",
                    "models/demos/gemma4/tt/attention/operations.py:188",
                    rf,
                    ms,
                    ph,
                    M4,
                    [T([1, nh, S, hd]), lit([1, 1, nh * S, hd])],
                    {},
                    [T([1, 1, nh * S, hd])],
                    notes=f"per-head {wname}-norm flatten ({tag})",
                )
                kw = {"epsilon": lit(1e-6), "memory_config": memk(DRAM), "compute_kernel_config": CK_HEADNORM_PREFILL}
                if wname != "v":
                    kw["weight"] = T([1, 1, hd // 32, 32], "BFLOAT16", "ROW_MAJOR")
                rec(
                    "ttnn.rms_norm",
                    "models/demos/gemma4/tt/attention/operations.py:194",
                    rf,
                    ms,
                    ph,
                    M4,
                    [T([1, 1, nh * S, hd])],
                    kw,
                    [T([1, 1, nh * S, hd])],
                    notes=f"{wname}-norm ({tag}); v has no scale",
                )
                rec(
                    "ttnn.reshape",
                    "models/demos/gemma4/tt/attention/operations.py:211",
                    rf,
                    ms,
                    ph,
                    M4,
                    [T([1, 1, nh * S, hd]), lit([1, nh, S, hd])],
                    {},
                    [T([1, nh, S, hd])],
                )
            for nh in (nq, nkv):
                rec(
                    "ttnn.experimental.rotary_embedding",
                    "models/demos/gemma4/tt/attention/operations.py:235",
                    rf,
                    ms,
                    ph,
                    M4,
                    [T([1, nh, S, hd]), T([1, 1, S, hd]), T([1, 1, S, hd]), lit(None)],
                    {"memory_config": memk(DRAM)},
                    [T([1, nh, S, hd])],
                    notes=f"HF rotate-half RoPE ({tag}); cos/sin sliced from the per-type 4-D cache to S rows (model._get_rope_mats)",
                )
        # paged fill (demo/full-model: paged KV, block 64)
        for kvn in ("k", "v"):
            rec(
                "ttnn.experimental.paged_fill_cache",
                "models/demos/gemma4/tt/attention/operations.py:963 (_paged_fill_cache via attention/prefill.py:1762/1804)",
                rf,
                ms,
                ph,
                M4,
                [T([64, nkv, 64, hd], "BFLOAT16"), T([1, nkv, S, hd]), T([1, 64], "INT32", "ROW_MAJOR")],
                {"batch_idx": lit(0), "block_size": lit(64)},
                [],
                notes=f"{tag} {kvn}-cache fill; demo page_block_size=64, page_max_num_blocks=ceil(4096/64)=64, cache bf16 (GEMMA4_KV_BFP8 off); exact fill branch (bounded-ring vs unbounded) and valid_seq_len_tensor kwarg unresolved",
            )
        # SDPA
        if lt == "s":
            pc = (
                cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=list(GRID),
                    q_chunk_size=128,
                    k_chunk_size=128,
                    exp_approx_mode=False,
                )
                if nq >= 8
                else None
            )
        else:
            pc = cfg(
                "SDPAProgramConfig",
                compute_with_storage_grid_size=list(GRID),
                q_chunk_size=128,
                k_chunk_size=128,
                exp_approx_mode=False,
            )
        kw = {
            "is_causal": lit(True),
            "scale": lit(1.0),
            "sliding_window_size": lit(1024 if lt == "s" else None),
            "compute_kernel_config": CK_SDPA,
        }
        if pc:
            kw["program_config"] = pc
        rec(
            "ttnn.transformer.scaled_dot_product_attention",
            "models/demos/gemma4/tt/attention/prefill.py:1072 (_sdpa_single_chunk)",
            rf,
            ms,
            ph,
            M4,
            [T([1, nq, S, hd]), T([1, nkv, S, hd]), T([1, nkv, S, hd])],
            kw,
            [T([1, nq, S, hd])],
            notes=f"{tag}; prefill_sdpa_program_config: "
            + (
                "nq<8 & hd<=256 -> narrow -> None (op defaults)"
                if pc is None
                else "BH wide grid clamped to device grid (11x10 assumed for harvested P150), q/k chunk 128"
            ),
        )
        rec(
            "ttnn.experimental.nlp_concat_heads",
            "models/demos/gemma4/tt/attention/operations.py:927",
            rf,
            ms,
            ph,
            M4,
            [T([1, nq, S, hd])],
            {"memory_config": memk(DRAM)},
            [T([1, 1, S, q])],
        )
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/dram_sharded.py:819 (o_proj via attention/operations.py:937)"
            if dense
            else "models/demos/gemma4/tt/decode_matmul.py:169 (o_proj DecodeLinear prefill)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, q]), T([1, 1, q, H], m["attn_dt"], "TILE", ws_dram(q, H) if dense else DRAM)],
            (
                {
                    "program_config": cfg("MatmulMultiCoreReuseMultiCastProgramConfig", note="prefill_progcfg auto"),
                    "compute_kernel_config": CK_PREFILL_LIN,
                    "memory_config": memk(DRAM),
                }
                if dense
                else {"compute_kernel_config": CK_PREFILL_LIN}
            ),
            [T([1, 1, S, H])],
            notes=f"{tag} o_proj (row-parallel partials, reduced by the seq-parallel reduce_scatter)",
        )
    # MLP prefill
    I = m["I"]
    gu = 2 * I
    if dense:
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/dram_sharded.py:819 (SharedMLP gate_up, shared_mlp.py:340)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H]), T([1, 1, H, gu], m["mlp_dt"], "TILE", ws_dram(H, gu))],
            {
                "program_config": cfg("MatmulMultiCoreReuseMultiCastProgramConfig", note="prefill_progcfg auto"),
                "compute_kernel_config": CK_PREFILL_LIN,
                "memory_config": memk(DRAM),
            },
            [T([1, 1, S, gu])],
            notes="fused [up|gate]; GegluPrefill custom op (generic_op) follows (GLU half multiple of 4 tiles)",
        )
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/dram_sharded.py:819 (SharedMLP down, shared_mlp.py:394)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, I]), T([1, 1, I, H], m["mlp_dt"], "TILE", ws_dram(I, H))],
            {
                "program_config": cfg("MatmulMultiCoreReuseMultiCastProgramConfig", note="prefill_progcfg auto"),
                "compute_kernel_config": CK_PREFILL_LIN,
                "memory_config": memk(DRAM),
            },
            [T([1, 1, S, H])],
        )
    else:
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/decode_matmul.py:169 (SharedMLP gate_up DecodeLinear prefill)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H]), T([1, 1, H, gu], "BFLOAT16")],
            {"compute_kernel_config": CK_PREFILL_LIN},
            [T([1, 1, S, gu])],
            notes="26B shared MLP intermediate 2112/4=528 padded to 544 per chip",
        )
        for sl in ((0, I), (I, gu)):
            rec(
                "ttnn.slice",
                "models/demos/gemma4/tt/shared_mlp.py:360",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, S, gu]), lit([0, 0, 0, sl[0]]), lit([1, 1, S, sl[1]])],
                {},
                [T([1, 1, S, I])],
            )
        rec(
            "ttnn.multiply",
            "models/demos/gemma4/tt/shared_mlp.py:369",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, I]), T([1, 1, S, I])],
            {"input_tensor_a_activations": lit([["GELU", 0.0]])},
            [T([1, 1, S, I])],
            notes="GEMMA4_MLP_GEGLU_PREFILL: gelu fused as input-a activation (17-tile half not 4-tile-unit -> no GegluPrefill)",
        )
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/decode_matmul.py:169 (SharedMLP down DecodeLinear prefill)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, I]), T([1, 1, I, H], "BFLOAT16")],
            {"compute_kernel_config": CK_PREFILL_LIN},
            [T([1, 1, S, H])],
        )
        # router prefill
        rec(
            "ttnn.rms_norm",
            "models/demos/gemma4/tt/rms_norm.py:287 (router.norm, router.py:198)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H])],
            {"epsilon": lit(1e-6), "compute_kernel_config": CK_NORM_PREFILL},
            [T([1, 1, S, H])],
            notes="router norm without scale",
        )
        rec(
            "ttnn.multiply",
            "models/demos/gemma4/tt/router.py:201",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H]), T([1, 1, 1, H], "BFLOAT16")],
            {},
            [T([1, 1, S, H])],
            notes="router scale vector (shape inferred)",
        )
        rec(
            "ttnn.multiply",
            "models/demos/gemma4/tt/router.py:203",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H]), lit(round(H**-0.5, 6))],
            {},
            [T([1, 1, S, H])],
            notes="scalar_root_size = hidden**-0.5",
        )
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/decode_matmul.py:169 (router proj)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H]), T([1, 1, H, 128], "BFLOAT16")],
            {},
            [T([1, 1, S, 128])],
        )
        rec(
            "ttnn.softmax",
            "models/demos/gemma4/tt/router.py:210",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, 128])],
            {"dim": lit(-1)},
            [T([1, 1, S, 128])],
        )
        rec(
            "ttnn.topk",
            "models/demos/gemma4/tt/router.py:214",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, 128])],
            {"k": lit(8), "dim": lit(-1)},
            [T([1, 1, S, 8]), T([1, 1, S, 8], "UINT16")],
        )
        rec(
            "ttnn.sum",
            "models/demos/gemma4/tt/router.py:219",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, 8])],
            {"dim": lit(-1), "keepdim": lit(True)},
            [T([1, 1, S, 1])],
        )
        rec(
            "ttnn.divide",
            "models/demos/gemma4/tt/router.py:232",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, 8]), T([1, 1, S, 1])],
            {},
            [T([1, 1, S, 8])],
        )
        rec(
            "ttnn.zeros_like",
            "models/demos/gemma4/tt/router.py:237",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, 128])],
            {},
            [T([1, 1, S, 128])],
        )
        rec(
            "ttnn.scatter",
            "models/demos/gemma4/tt/router.py:236",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, 128])],
            {"dim": lit(-1), "index": T([1, 1, S, 8], "UINT16"), "src": T([1, 1, S, 8])},
            [T([1, 1, S, 128])],
        )
        rec(
            "ttnn.multiply",
            "models/demos/gemma4/tt/router.py:248",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, 128]), T([1, 1, 1, 128], "BFLOAT16")],
            {},
            [T([1, 1, S, 128])],
            notes="per_expert_scale",
        )
        # experts prefill (sparse_matmul, dense gate_up)
        E, Ie = m["E"], m["Ie"]
        rec(
            "ttnn.matmul",
            "models/demos/gemma4/tt/experts/prefill.py:94",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, 128]), T([1, 1, 128, E], "BFLOAT16")],
            {"memory_config": memk(DRAM), "dtype": dt("BFLOAT16")},
            [T([1, 1, S, E])],
            notes="0/1 expert_select: this chip's 32 whole experts (ep=1, tp=4)",
        )
        spc_gu = cfg(
            "MatmulMultiCoreReuseMultiCast1DProgramConfig",
            compute_with_storage_grid_size=[11, 4],
            in0_block_w=11,
            per_core_M=4,
            per_core_N=1,
            out_subblock_w=1,
            out_block_h=4,
            out_subblock_h=1,
            note="_build_sparse_matmul_config with _prefill_sparse_matmul_knobs (grid=device 11x10 assumed)",
        )
        spc_dn = cfg(
            "MatmulMultiCoreReuseMultiCast1DProgramConfig",
            compute_with_storage_grid_size=[11, 8],
            in0_block_w=11,
            per_core_M=4,
            per_core_N=1,
            out_subblock_w=1,
            out_block_h=4,
            out_subblock_h=1,
            note="as above",
        )
        ck_exp = None
        rec(
            "ttnn.sparse_matmul",
            "models/demos/gemma4/tt/experts/prefill.py:191",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H]), T([1, E, H, 2 * Ie], m["exp_dt"])],
            {
                "sparsity": T([1, 1, 1, E], "BFLOAT16", "ROW_MAJOR"),
                "nnz": lit(E),
                "memory_config": memk(DRAM),
                "output_tile": lit([32, 32]),
                "program_config": spc_gu,
                "compute_kernel_config": cfg(
                    "BlackholeComputeKernelConfig",
                    math_fidelity="HiFi4",
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    packer_l1_acc=False,
                ),
                "dtype": dt("BFLOAT16"),
            },
            [],
            notes="GEMMA4_SPARSE_MM_PREFILL_DENSE_GATE_UP default 1: whole chunk vs every local expert with the all-ones prefill_sparsity; output reshaped to [1,32,S,1408]",
        )
        rec(
            "ttnn.reshape",
            "models/demos/gemma4/tt/experts/prefill.py:215",
            rf,
            ms,
            ph,
            M4,
            [expr("sparse_matmul output"), lit([1, E, S, 2 * Ie])],
            {},
            [T([1, E, S, 2 * Ie])],
            conf="unresolved",
        )
        for sl in ((0, Ie), (Ie, 2 * Ie)):
            rec(
                "ttnn.slice",
                "models/demos/gemma4/tt/experts/prefill.py:111",
                rf,
                ms,
                ph,
                M4,
                [T([1, E, S, 2 * Ie]), lit([0, 0, 0, sl[0]]), lit([1, E, S, sl[1]])],
                {},
                [T([1, E, S, Ie])],
            )
        rec(
            "ttnn.gelu",
            "models/demos/gemma4/tt/experts/operations.py:16",
            rf,
            ms,
            ph,
            M4,
            [T([1, E, S, Ie])],
            {"variant": lit("Accurate")},
            [T([1, E, S, Ie])],
        )
        rec(
            "ttnn.multiply",
            "models/demos/gemma4/tt/experts/operations.py:17",
            rf,
            ms,
            ph,
            M4,
            [T([1, E, S, Ie]), T([1, E, S, Ie])],
            {},
            [T([1, E, S, Ie])],
        )
        rec(
            "ttnn.permute",
            "models/demos/gemma4/tt/experts/prefill.py:219",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, E]), lit([0, 3, 2, 1])],
            {},
            [T([1, E, S, 1])],
        )
        rec(
            "ttnn.sparse_matmul",
            "models/demos/gemma4/tt/experts/prefill.py:234",
            rf,
            ms,
            ph,
            M4,
            [T([1, E, S, Ie]), T([1, E, Ie, H], m["exp_dt"])],
            {
                "sparsity": T([1, 1, 1, E], "BFLOAT16", "ROW_MAJOR"),
                "nnz": lit(E),
                "memory_config": memk(DRAM),
                "output_tile": lit([32, 32]),
                "program_config": spc_dn,
                "is_input_a_sparse": lit(True),
                "compute_kernel_config": cfg(
                    "BlackholeComputeKernelConfig",
                    math_fidelity="HiFi4",
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    packer_l1_acc=False,
                ),
                "dtype": dt("BFLOAT16"),
            },
            [],
        )
        rec(
            "ttnn.reshape",
            "models/demos/gemma4/tt/experts/prefill.py:247",
            rf,
            ms,
            ph,
            M4,
            [expr("sparse_matmul output"), lit([1, E, S, H])],
            {},
            [T([1, E, S, H])],
            conf="unresolved",
        )
        rec(
            "ttnn.multiply",
            "models/demos/gemma4/tt/experts/prefill.py:249",
            rf,
            ms,
            ph,
            M4,
            [T([1, E, S, H]), T([1, E, S, 1])],
            {},
            [T([1, E, S, H])],
        )
        rec(
            "ttnn.experimental.fast_reduce_nc",
            "models/demos/gemma4/tt/experts/prefill.py:252",
            rf,
            ms,
            ph,
            M4,
            [T([1, E, S, H])],
            {"dims": lit([1])},
            [T([1, 1, S, H])],
        )
        rec(
            "ttnn.unsqueeze_to_4D",
            "models/demos/gemma4/tt/experts/prefill.py:252",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H])],
            {},
            [T([1, 1, S, H])],
        )
        rec(
            "ttnn.reshape",
            "models/demos/gemma4/tt/experts/prefill.py:253",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, S, H]), lit([1, 1, S, H])],
            {},
            [T([1, 1, S, H])],
        )
    # final norm + lm_head
    rec(
        "ttnn.rms_norm",
        "models/demos/gemma4/tt/rms_norm.py:280 (final norm model.py:1652)",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, S, H])],
        {
            "weight": T([1, 1, H // 32, 32], "BFLOAT16", "ROW_MAJOR"),
            "epsilon": lit(1e-6),
            "compute_kernel_config": CK_NORM_PREFILL,
        },
        [T([1, 1, S, H])],
    )
    rec(
        "ttnn.slice",
        "models/demos/gemma4/tt/model.py:1728",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, S, H]), lit([0, 0, 96, 0]), lit([1, 1, 128, H])],
        {},
        [T([1, 1, 32, H])],
        notes="last-token tile; tile_start depends on prompt length (96 for a full 128 bucket) -> expr in general",
    )
# lm_head (shared by prefill-last-tile and decode: M=32 rows)
for name, m in MODELS.items():
    H = m["H"]
    ms = [name]
    kt = H // 32
    in0 = 32
    while in0 > 1 and kt % in0:
        in0 //= 2
    pc = cfg(
        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
        compute_with_storage_grid_size=list(GRID),
        in0_block_w=in0,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=19,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )
    rf = e2e(ms) + [
        f"{G}tests/unit/test_lm_head.py::test_lm_head[1x4]",
        f"{G}tests/unit/test_lm_head.py::test_lm_head_decode_batch32[1x4]",
    ]
    for rows, ph in ((32, "prefill"), (1, "decode")):
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/model.py:1788",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, rows, H]), T([1, 1, H, 65536], "BFLOAT16", "TILE", DRAM)],
            {"program_config": pc},
            [T([1, 1, rows, 65536])],
            notes="tied lm_head, vocab column-parallel (262144/4); _get_lm_head_program_config: n_tiles 2048 over 110 cores -> per_core_N 19, out_subblock_w 1 (grid 11x10 assumed)",
        )
        rec(
            "ttnn.softcap",
            "models/demos/gemma4/tt/model.py:1802",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, rows, 65536]), lit(30.0)],
            {},
            [T([1, 1, rows, 65536])],
            notes="GEMMA4_SOFTCAP_FUSED=1 in both 4-chip BH profiles (model-level tests); unit tests without a profile take multiply/tanh/multiply",
        )
    rec(
        "ttnn.all_gather",
        "models/demos/gemma4/tt/ccl.py:967 (ccl_allgather via model.py:1815)",
        rf,
        ms,
        "prefill",
        M4,
        [T([1, 1, 32, 65536])],
        {"dim": lit(3), "cluster_axis": lit(1), "memory_config": memk(DRAM)},
        [T([1, 1, 32, 262144])],
        ccl=CCL(3),
        notes="prefill logits gathered (host argmax of the first token); decode with on-device sampling keeps them sharded",
    )
    # composite softcap for unit-level lm_head paths (no profile)
    ul = [
        f"{G}tests/unit/test_model.py::test_single_layer_model[sliding_only-1x4]",
        f"{G}tests/unit/test_model.py::test_single_layer_model[full_group-1x4]",
    ]
    pc1 = cfg(
        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
        compute_with_storage_grid_size=list(GRID),
        in0_block_w=in0,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=1,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )
    rec(
        "ttnn.linear",
        "models/demos/gemma4/tt/model.py:1788",
        ul,
        ms,
        "prefill",
        M4,
        [T([1, 1, 32, H]), T([1, 1, H, 64], "BFLOAT16")],
        {"program_config": pc1},
        [T([1, 1, 32, 64])],
        notes="test_single_layer_model: vocab 256 -> 64 per chip; seq_len 32 (one row tile); Gemma4Model ctor applies the 4-chip build profile; S=32 is not a multiple of 32*tp so no seq-parallel",
    )
    rec(
        "ttnn.softcap",
        "models/demos/gemma4/tt/model.py:1802",
        ul,
        ms,
        "prefill",
        M4,
        [T([1, 1, 32, 64]), lit(30.0)],
        {},
        [T([1, 1, 32, 64])],
    )
    rec(
        "ttnn.all_gather",
        "models/demos/gemma4/tt/ccl.py:967",
        ul,
        ms,
        "prefill",
        M4,
        [T([1, 1, 32, 64])],
        {"dim": lit(3), "cluster_axis": lit(1), "memory_config": memk(DRAM)},
        [T([1, 1, 32, 256])],
        ccl=CCL(3),
    )

# =====================================================================================================
# 2) MODEL-LEVEL DECODE (profile ON, batch 1, paged, traced): demo 200 steps; full-model / prose / packed verify
# =====================================================================================================
for name, m in MODELS.items():
    H = m["H"]
    ms = [name]
    rf = e2e(ms)
    ph = "decode"
    dense = not m["moe"]
    rec(
        "ttnn.reshape",
        "models/demos/gemma4/tt/model.py:3407",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1], "UINT32", "ROW_MAJOR"), lit([1, 1])],
        {},
        [T([1, 1], "UINT32", "ROW_MAJOR")],
        conf="inferred",
        notes="demo token [[tok]] uint32",
    )
    rec(
        "ttnn.embedding",
        "models/demos/gemma4/tt/model.py:1828",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1], "UINT32", "ROW_MAJOR"), T([1, 1, 262144, H // 4], "BFLOAT16", "ROW_MAJOR")],
        {"dtype": dt("BFLOAT16")},
        [T([1, 1, H // 4], "BFLOAT16", "ROW_MAJOR")],
    )
    rec(
        "ttnn.multiply",
        "models/demos/gemma4/tt/model.py:1829",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, H // 4], "BFLOAT16", "ROW_MAJOR"), lit(round(math.sqrt(H), 4))],
        {},
        [T([1, 1, H // 4], "BFLOAT16", "ROW_MAJOR")],
    )
    rec(
        "ttnn.all_gather",
        "models/demos/gemma4/tt/ccl.py:967 (embed_tokens)",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, 1, H // 4], "BFLOAT16", "ROW_MAJOR")],
        {"dim": lit(3), "cluster_axis": lit(1), "memory_config": memk(DRAM)},
        [T([1, 1, 1, H], "BFLOAT16", "ROW_MAJOR")],
        ccl=CCL(3),
    )
    rec(
        "ttnn.to_layout",
        "models/demos/gemma4/tt/model.py:3411",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, 1, H], "BFLOAT16", "ROW_MAJOR"), lay("TILE")],
        {},
        [T([1, 1, 1, H])],
    )
    for hd in (256, 512):
        rec(
            "ttnn.embedding",
            "models/demos/gemma4/tt/model.py:1411",
            rf,
            ms,
            ph,
            M4,
            [T([1, 32], "UINT32", "ROW_MAJOR"), T([4096, hd], "BFLOAT16", "ROW_MAJOR")],
            {"layout": lay("TILE")},
            [T([1, 32, hd])],
            notes=f"decode RoPE gather once per layer type (cos & sin; hd {hd}); max_seq_len 4096 (demo); cache layout/dtype inferred",
            count="2 per layer type per step",
        )
        rec(
            "ttnn.unsqueeze_to_4D",
            "models/demos/gemma4/tt/model.py:1411",
            rf,
            ms,
            ph,
            M4,
            [T([1, 32, hd])],
            {},
            [T([1, 1, 32, hd])],
        )
    for lt in ("s", "g"):
        a = m[lt]
        nq, nkv, hd, qkv, q = a["nq"], a["nkv"], a["hd"], a["qkv"], a["q"]
        tag = "sliding" if lt == "s" else "global"
        if dense:
            c, r_, in0, pcn, aw = DPC[(name, "wqkv_" + lt, m["attn_dt"])]
            act = ws_l1(c, r_, (32, aw))
            rec(
                "ttnn.to_memory_config",
                "models/demos/gemma4/tt/rms_norm.py:174 (input_layernorm sharded-out)",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 1, H]), memk(act)],
                {},
                [T([1, 1, 1, H], mem=act)],
                notes=f"GEMMA4_NORM_SHARDED_OUT: norm writes the wqkv decode activation layout ({tag})",
            )
            rec(
                "ttnn.rms_norm",
                "models/demos/gemma4/tt/rms_norm.py:175",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 1, H], mem=act)],
                {
                    "weight": T([1, 1, H // 32, 32], "BFLOAT16", "ROW_MAJOR"),
                    "epsilon": lit(1e-6),
                    "program_config": cfg(
                        "LayerNormShardedMultiCoreProgramConfig",
                        compute_with_storage_grid_size=[c, r_],
                        block_h=1,
                        block_w=aw // 32,
                        note="sharded_layout_program_config",
                    ),
                    "memory_config": memk(act),
                    "compute_kernel_config": CK_NORM_DECODE,
                },
                [T([1, 1, 1, H], mem=act)],
            )
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/dram_sharded.py:652 (_decode_sharded_rows, wqkv)",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 1, H], mem=act), T([1, 1, H, qkv], m["attn_dt"], "TILE", ws_dram(H, qkv))],
                {
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                        in0_block_w=in0,
                        per_core_M=1,
                        per_core_N=pcn,
                        fused_activation=None,
                        note="decode_progcfg + with_dram_sharded_cores_per_bank",
                    ),
                    "compute_kernel_config": lit(None),
                    "memory_config": memk({"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}),
                    "dtype": lit(None),
                },
                [T([1, 1, 1, qkv], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None})],
            )
            rec(
                "ttnn.to_memory_config",
                "models/demos/gemma4/tt/dram_sharded.py:663",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 1, qkv], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}), memk(L1)],
                {},
                [T([1, 1, 1, qkv], mem=L1)],
                notes="GEMMA4_QKV_L1_OUT -> L1 interleaved for QkvHeadsNormRope",
            )
            # fused KV write (QkvHeadsNormRope emits V on disjoint cores)
            rec(
                "ttnn.experimental.paged_fused_update_cache",
                "models/demos/gemma4/tt/attention/decode.py:931",
                rf,
                ms,
                ph,
                M4,
                [
                    T([64, nkv, 64, hd]),
                    T([1, 1, 32, hd], mem=HS_L1_Q),
                    T([64, nkv, 64, hd]),
                    T([1, 1, 32, hd], mem=HS_L1_Q),
                ],
                {
                    "update_idxs_tensor": T([1], "INT32", "ROW_MAJOR"),
                    "page_table_tensor": T([1, 64], "INT32", "ROW_MAJOR"),
                },
                [],
                notes=f"{tag}: GEMMA4_KV_FUSED_UPDATE default on BH (1,4) with the heads_fused path; k/v heads [1,B=1,nkv={nkv} (padded 32),hd] height-sharded on disjoint grids; exact kwargs (num_kv_heads override etc.) unresolved",
            )
        else:
            rec(
                "ttnn.pad",
                "models/demos/gemma4/tt/dram_sharded.py:745 -- n/a; DecodeLinear pads? (see notes)",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 1, H])],
                {},
                [],
                conf="unresolved",
                notes="placeholder dropped below",
            ) if False else None
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/decode_matmul.py:169 (DecodeLinear wqkv, GEMMA4_ATTN_DECODE_1D)",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 1, H]), T([1, 1, H, qkv], "BFLOAT16")],
                {
                    "memory_config": memk(L1),
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                        note="decode_matmul 1D decode config (max_block_w 4 K tiles) -- fields unresolved",
                    ),
                    "compute_kernel_config": cfg(
                        "BlackholeComputeKernelConfig", math_fidelity="HiFi2", note="DecodeLinear default"
                    ),
                },
                [T([1, 1, 1, qkv], mem=L1)],
                notes=f"{tag} 26B MoE build (no DRAM shard on MoE)",
            )
            rec(
                "ttnn.experimental.nlp_create_qkv_heads_decode",
                "models/demos/gemma4/tt/attention/operations.py:120",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 1, qkv], mem=L1)],
                {"num_heads": lit(nq), "num_kv_heads": lit(nkv), "memory_config": memk(HS_L1_Q)},
                [T([1, 1, nq, hd], mem=HS_L1_Q), T([1, 1, nkv, hd], mem=HS_L1_Q), T([1, 1, nkv, hd], mem=HS_L1_Q)],
                notes="then QkvNormRope custom op (generic_op) for norms+RoPE",
            )
            for kvn in ("k", "v"):
                rec(
                    "ttnn.experimental.paged_update_cache",
                    "models/demos/gemma4/tt/attention/decode.py:938/947",
                    rf,
                    ms,
                    ph,
                    M4,
                    [T([64, nkv, 64, hd]), T([1, 1, nkv, hd], mem=HS_L1_Q)],
                    {
                        "update_idxs_tensor": T([1], "INT32", "ROW_MAJOR"),
                        "page_table": T([1, 64], "INT32", "ROW_MAJOR"),
                    },
                    [],
                    notes=f"{tag} {kvn}-cache; QkvNormRope keeps K/V on one grid -> two programs (kv_fused_update_reason); extra kwargs (num_kv_heads/block_size overrides) unresolved",
                )
        sdpa_grid = [8, 4] if hd >= 512 else list(GRID)
        rec(
            "ttnn.transformer.paged_scaled_dot_product_attention_decode",
            "models/demos/gemma4/tt/attention/decode.py:1075",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, nq, hd], mem=HS_L1_Q), T([64, nkv, 64, hd]), T([64, nkv, 64, hd])],
            {
                "cur_pos_tensor": T([1], "INT32", "ROW_MAJOR"),
                "page_table_tensor": T([1, 64], "INT32", "ROW_MAJOR"),
                "scale": lit(1.0),
                "sliding_window_size": lit(1024 if lt == "s" else None),
                "memory_config": memk(DRAM),
                "program_config": cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=sdpa_grid,
                    q_chunk_size=32,
                    k_chunk_size=64,
                    exp_approx_mode=False,
                ),
                "paged_cache_geometry": cfg("PagedCacheGeometryOverride", block_size=64, num_kv_heads=nkv),
            },
            [T([1, 1, nq, hd])],
            notes=f"{tag}; global (hd 512, B=1, bf16 cache) uses the (8,4) grid; q stays height-sharded from the fused head op",
        )
        if dense:
            c, r_, in0, pcn, aw = DPC[(name, "o_" + lt, m["attn_dt"])]
            act = ws_l1(c, r_, (32, aw))
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/dram_sharded.py:652 (_decode_sharded_rows, o_proj)",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 1, q], mem=act), T([1, 1, q, H], m["attn_dt"], "TILE", ws_dram(q, H))],
                {
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                        in0_block_w=in0,
                        per_core_M=1,
                        per_core_N=pcn,
                        fused_activation=None,
                    ),
                    "compute_kernel_config": lit(None),
                    "memory_config": memk({"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}),
                    "dtype": lit(None),
                },
                [T([1, 1, 1, H], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None})],
                notes=f"{tag}: ConcatHeadsDecode (generic_op, GEMMA4_CONCAT_HEADS_SHARDED) writes the o_proj activation layout",
            )
            rec(
                "ttnn.to_memory_config",
                "models/demos/gemma4/tt/dram_sharded.py:663",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 32, H], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}), memk(DRAM)],
                {},
                [T([1, 1, 32, H])],
            )
            rec(
                "ttnn.reshape",
                "models/demos/gemma4/tt/dram_sharded.py:666",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 32, H]), lit([1, 1, 1, H]), lit([1, 1, 32, H])],
                {},
                [T([1, 1, 1, H])],
                notes="metadata reshape back to the logical row",
            )
        else:
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/decode_matmul.py:169 (DecodeLinear o_proj)",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, 1, q]), T([1, 1, q, H], "BFLOAT16")],
                {
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCast1DProgramConfig", note="1D decode config, fields unresolved"
                    ),
                    "compute_kernel_config": cfg("BlackholeComputeKernelConfig", note="DecodeLinear default"),
                },
                [T([1, 1, 1, H])],
                notes=f"{tag}; ConcatHeadsDecode (generic_op) before it",
            )
    rec(
        "ttnn.experimental.all_reduce_async",
        "models/demos/gemma4/tt/ccl.py:717 (sync_all_reduce via ccl_allreduce: o_proj / down / experts)",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, 1, H])],
        {
            "cluster_axis": lit(1),
            "math_op": lit("Sum"),
            "memory_config": memk(DRAM),
            "topology": lit("Linear"),
            "barrier_semaphores": lit("<manager semaphores>"),
            "rs_global_semaphores": lit("<manager>"),
            "ag_global_semaphores": lit("<manager>"),
        },
        [T([1, 1, 1, H])],
        ccl=CCL(3, links=None),
        count=f"{2 if dense else 3} per layer x layers x 200 decode steps",
        notes="composite all-reduce (one-shot off, async off, gather-sum off by default)",
    )
    if dense:
        # post-attn norm (sharded path) + add + pre-ffw sharded-out + MLP geglu sharded + post-ffw
        I = m["I"]
        gu = 2 * I
        tiles = H // 32
        best = max(((gx * gy, gx, gy) for gy in range(1, 11) for gx in range(1, 12) if tiles % (gx * gy) == 0))
        nc, gx, gy = best
        wsn = ws_l1(gx, gy, (32, H // nc))
        rec(
            "ttnn.to_memory_config",
            "models/demos/gemma4/tt/rms_norm.py:158 (_forward_sharded)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H]), memk(wsn)],
            {},
            [T([1, 1, 1, H], mem=wsn)],
            count="2 per layer (post_attn, post_ffw)",
            notes=f"_build_sharded_cfg: largest grid dividing {tiles} tiles on 11x10 -> {gx}x{gy}",
        )
        rec(
            "ttnn.rms_norm",
            "models/demos/gemma4/tt/rms_norm.py:159",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H], mem=wsn)],
            {
                "weight": T([1, 1, H // 32, 32], "BFLOAT16", "ROW_MAJOR"),
                "epsilon": lit(1e-6),
                "program_config": cfg(
                    "LayerNormShardedMultiCoreProgramConfig",
                    compute_with_storage_grid_size=[gx, gy],
                    subblock_w=None,
                    block_h=1,
                    block_w=tiles // nc,
                    inplace=False,
                ),
                "memory_config": memk(wsn),
                "compute_kernel_config": CK_NORM_DECODE,
            },
            [T([1, 1, 1, H], mem=wsn)],
            count="2 per layer",
        )
        rec(
            "ttnn.sharded_to_interleaved",
            "models/demos/gemma4/tt/rms_norm.py:167",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H], mem=wsn), memk(DRAM)],
            {},
            [T([1, 1, 1, H])],
            count="2 per layer",
        )
        rec(
            "ttnn.add",
            "models/demos/gemma4/tt/layer.py:471; layer.py:538",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H]), T([1, 1, 1, H])],
            {},
            [T([1, 1, 1, H])],
            count="2 per layer",
        )
        rec(
            "ttnn.multiply",
            "models/demos/gemma4/tt/layer.py:560",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H]), expr("layer_scalar (float)")],
            {},
            [T([1, 1, 1, H])],
        )
        c, r_, in0, pcn, aw = DPC[(name, "gu", m["mlp_dt"])]
        act = ws_l1(c, r_, (32, aw))
        rec(
            "ttnn.to_memory_config",
            "models/demos/gemma4/tt/rms_norm.py:174 (pre_feedforward_layernorm sharded-out)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H]), memk(act)],
            {},
            [T([1, 1, 1, H], mem=act)],
        )
        rec(
            "ttnn.rms_norm",
            "models/demos/gemma4/tt/rms_norm.py:175",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H], mem=act)],
            {
                "weight": T([1, 1, H // 32, 32], "BFLOAT16", "ROW_MAJOR"),
                "epsilon": lit(1e-6),
                "program_config": cfg(
                    "LayerNormShardedMultiCoreProgramConfig",
                    compute_with_storage_grid_size=[c, r_],
                    block_h=1,
                    block_w=aw // 32,
                ),
                "memory_config": memk(act),
                "compute_kernel_config": CK_NORM_DECODE,
            },
            [T([1, 1, 1, H], mem=act)],
        )
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/dram_sharded.py:652 (gate_up keep_sharded, shared_mlp.py:332)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H], mem=act), T([1, 1, H, gu], m["mlp_dt"], "TILE", ws_dram(H, gu))],
            {
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                    in0_block_w=in0,
                    per_core_M=1,
                    per_core_N=pcn,
                    fused_activation=None,
                ),
                "compute_kernel_config": lit(None),
                "memory_config": memk({"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}),
                "dtype": lit(None),
            },
            [T([1, 1, 32, gu], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None})],
            notes="GEMMA4_MLP_GEGLU_SHARDED: GegluShardedDecode (generic_op) writes down's activation layout",
        )
        c, r_, in0, pcn, aw = DPC[(name, "down", m["mlp_dt"])]
        act = ws_l1(c, r_, (32, aw))
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/dram_sharded.py:652 (down)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 32, I], mem=act), T([1, 1, I, H], m["mlp_dt"], "TILE", ws_dram(I, H))],
            {
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                    in0_block_w=in0,
                    per_core_M=1,
                    per_core_N=pcn,
                    fused_activation=None,
                ),
                "compute_kernel_config": lit(None),
                "memory_config": memk({"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}),
                "dtype": lit(None),
            },
            [T([1, 1, 32, H], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None})],
        )
    else:
        E, Ie, I = m["E"], m["Ie"], m["I"]
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/decode_matmul.py:169 (DecodeLinear shared-MLP gate_up / down, router proj)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H]), T([1, 1, H, 2 * I], "BFLOAT16")],
            {
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                    note="GEMMA4_MLP_DECODE_1D, K streamed in 8-tile blocks; fields unresolved",
                ),
                "compute_kernel_config": cfg("BlackholeComputeKernelConfig", note="DecodeLinear default"),
            },
            [T([1, 1, 1, 2 * I])],
            notes="then GegluDecode (generic_op)",
        )
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/decode_matmul.py:169 (DecodeLinear down)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, I]), T([1, 1, I, H], "BFLOAT16")],
            {
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCast1DProgramConfig", note="whole K (17 tiles) in one block"
                ),
                "compute_kernel_config": cfg("BlackholeComputeKernelConfig", note="DecodeLinear default"),
            },
            [T([1, 1, 1, H])],
        )
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/decode_matmul.py:169 (router proj, router.py:141)",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H]), T([1, 1, H, 128], "BFLOAT16")],
            {
                "program_config": cfg("MatmulMultiCoreReuseMultiCast1DProgramConfig", note="GEMMA4_ROUTER_DECODE_1D"),
                "compute_kernel_config": cfg("BlackholeComputeKernelConfig", note="DecodeLinear default"),
            },
            [T([1, 1, 1, 128])],
            notes="input prenormed by FusedNormDecode (generic_op); RouterTopk (generic_op) follows",
        )
        spc_gu = cfg(
            "MatmulMultiCoreReuseMultiCast1DProgramConfig",
            compute_with_storage_grid_size=[11, 4],
            in0_block_w=22,
            per_core_M=1,
            per_core_N=1,
            out_subblock_w=1,
            note="_decode_sparse_matmul_knobs (device grid, K block 22)",
        )
        spc_dn = cfg(
            "MatmulMultiCoreReuseMultiCast1DProgramConfig",
            compute_with_storage_grid_size=[11, 8],
            in0_block_w=22,
            per_core_M=1,
            per_core_N=1,
            out_subblock_w=1,
        )
        rec(
            "ttnn.sparse_matmul",
            "models/demos/gemma4/tt/experts/decode.py:307",
            rf,
            ms,
            ph,
            M4,
            [T([1, 1, 1, H]), T([1, E, H, 2 * Ie], m["exp_dt"])],
            {
                "sparsity": expr("RouterTopk sparsity rows [1,1,1,32] (ROW_MAJOR)"),
                "nnz": lit(None),
                "memory_config": memk(L1),
                "output_tile": lit([32, 32]),
                "program_config": spc_gu,
                "compute_kernel_config": lit(None),
                "dtype": dt("BFLOAT16"),
            },
            [],
            notes="decode_forward_fused (GEMMA4_MOE_FUSED); output reshaped to [1,32,1,1408] then GegluDecode (generic_op)",
        )
        rec(
            "ttnn.reshape",
            "models/demos/gemma4/tt/experts/decode.py:318",
            rf,
            ms,
            ph,
            M4,
            [expr("sparse_matmul 6-D output"), lit([1, E, 1, 2 * Ie])],
            {},
            [T([1, E, 1, 2 * Ie], mem=L1)],
            conf="unresolved",
        )
        rec(
            "ttnn.sparse_matmul",
            "models/demos/gemma4/tt/experts/decode.py:321",
            rf,
            ms,
            ph,
            M4,
            [T([1, E, 1, Ie], mem=L1), T([1, E, Ie, H], m["exp_dt"])],
            {
                "sparsity": expr("RouterTopk sparsity"),
                "nnz": lit(None),
                "memory_config": memk(L1),
                "output_tile": lit([32, 32]),
                "program_config": spc_dn,
                "is_input_a_sparse": lit(True),
                "compute_kernel_config": lit(None),
                "dtype": dt("BFLOAT16"),
            },
            [],
        )
        rec(
            "ttnn.reshape",
            "models/demos/gemma4/tt/experts/decode.py:334",
            rf,
            ms,
            ph,
            M4,
            [expr("sparse_matmul output"), lit([1, E, 1, H])],
            {},
            [T([1, E, 1, H], mem=L1)],
            conf="unresolved",
            notes="then MoeCombine (generic_op)",
        )
    # decode lm_head + on-device greedy sampling
    rec(
        "ttnn.pad",
        "models/demos/gemma4/tt/model.py:3465",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, 1, 65536])],
        {"padding": lit([[0, 0], [0, 0], [0, 31], [0, 0]]), "value": lit(0.0)},
        [T([1, 1, 32, 65536])],
        notes="on_device_logits: sharded logits padded to 32 rows for SamplingGenerator",
    )
    rec(
        "ttnn.experimental.all_gather_async",
        "models/common/sampling/tt_sampling.py:1198",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, 32, 65536])],
        {
            "persistent_output_buffer": lit(None),
            "dim": lit(3),
            "cluster_axis": lit(1),
            "topology": lit("Linear"),
            "num_links": expr("sampling num_links"),
            "chunks_per_sync": expr("argmax_chunks_per_sync"),
            "num_workers_per_link": expr("argmax_num_workers_per_link"),
            "num_buffers_per_channel": lit(2),
        },
        [T([1, 1, 32, 262144])],
        ccl=CCL(3, links=None),
        conf="unresolved",
        notes="demo greedy (temperature 0 -> top_k=1) force-argmax path of models/common/sampling (shared code); untraced model.sampling.sample",
    )
    rec(
        "ttnn.untilize",
        "models/common/sampling/tt_sampling.py:1214 (_untilize_for_argmax)",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, 32, 262144])],
        {},
        [T([1, 1, 32, 262144], "BFLOAT16", "ROW_MAJOR")],
        conf="unresolved",
    )
    rec(
        "ttnn.argmax",
        "models/common/sampling/tt_sampling.py:1225",
        rf,
        ms,
        ph,
        M4,
        [T([1, 1, 32, 262144], "BFLOAT16", "ROW_MAJOR")],
        {
            "dim": lit(-1),
            "keepdim": lit(False),
            "output_tensor": expr("persistent tok tensor"),
            "sub_core_grids": expr("_force_argmax_sub_core_grids"),
        },
        [T([1, 1, 32], "UINT32", "ROW_MAJOR")],
        conf="unresolved",
    )
    rec(
        "ttnn.plus_one",
        "models/demos/gemma4/tt/model.py:3460",
        rf,
        ms,
        ph,
        M4,
        [T([1, 32], "UINT32", "ROW_MAJOR")],
        {"skip_negative_entries": lit(True)},
        [],
        notes="also on rot_mat_idxs [1] int32",
    )
    rec(
        "ttnn.plus_one",
        "models/demos/gemma4/tt/model.py:3462",
        rf,
        ms,
        ph,
        M4,
        [T([1], "INT32", "ROW_MAJOR")],
        {"skip_negative_entries": lit(True)},
        [],
    )

# =====================================================================================================
# 3) UNIT MODULE PREFILL (no build profile -> composite paths, bf16 weights): test_attention (12B,31B), test_layer (all)
# =====================================================================================================
for name, m in MODELS.items():
    H = m["H"]
    ms = [name]
    dense = not m["moe"]
    for S in (128, 1024, 4096):
        for lt in ("s", "g"):
            if lt == "g" and True:
                rf = UNIT_ATTN(S, lt) if name != "gemma-4-26b-a4b" else []
            else:
                rf = (UNIT_ATTN(S, lt) if name != "gemma-4-26b-a4b" else []) + UNIT_LAYER(S)
            if not rf:
                continue
            a = m[lt]
            nq, nkv, hd, qkv, q = a["nq"], a["nkv"], a["hd"], a["qkv"], a["q"]
            tag = "sliding" if lt == "s" else "global"
            ph = "prefill"
            note = f"unit module test (no model build -> decode_flag profile empty -> composite). S={S}; DramShardedLinear prefill slabs: S=4096 may split into slab chunks + concat (dram_sharded.prefill_row_chunks)"
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/dram_sharded.py:819 (wqkv)"
                if dense
                else "models/demos/gemma4/tt/attention/operations.py:101",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, S, H]), T([1, 1, H, qkv], "BFLOAT16", "TILE", ws_dram(H, qkv) if dense else DRAM)],
                (
                    {
                        "program_config": cfg(
                            "MatmulMultiCoreReuseMultiCastProgramConfig", note="prefill_progcfg auto"
                        ),
                        "compute_kernel_config": CK_PREFILL_LIN,
                        "memory_config": memk(DRAM),
                    }
                    if dense
                    else {"memory_config": lit(None), "compute_kernel_config": CK_PREFILL_LIN}
                ),
                [T([1, 1, S, qkv])],
                notes=f"{tag} wqkv; " + note,
            )
            rec(
                "ttnn.experimental.nlp_create_qkv_heads",
                "models/demos/gemma4/tt/attention/operations.py:144",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, S, qkv])],
                {
                    "num_heads": lit(nq),
                    "num_kv_heads": lit(nkv),
                    "transpose_k_heads": lit(False),
                    "memory_config": memk(DRAM),
                },
                [T([1, nq, S, hd]), T([1, nkv, S, hd]), T([1, nkv, S, hd])],
            )
            for nh, wname in ((nq, "q"), (nkv, "kv")):
                rec(
                    "ttnn.reshape",
                    "models/demos/gemma4/tt/attention/operations.py:188",
                    rf,
                    ms,
                    ph,
                    M4,
                    [T([1, nh, S, hd]), lit([1, 1, nh * S, hd])],
                    {},
                    [T([1, 1, nh * S, hd])],
                )
                kw = {
                    "epsilon": lit(1e-6),
                    "memory_config": memk(DRAM),
                    "compute_kernel_config": CK_HEADNORM_PREFILL,
                    "weight": T([1, 1, hd // 32, 32], "BFLOAT16", "ROW_MAJOR"),
                }
                rec(
                    "ttnn.rms_norm",
                    "models/demos/gemma4/tt/attention/operations.py:194",
                    rf,
                    ms,
                    ph,
                    M4,
                    [T([1, 1, nh * S, hd])],
                    kw,
                    [T([1, 1, nh * S, hd])],
                    notes=f"{wname} per-head norm (with scale)",
                )
                if wname == "kv":
                    kw2 = dict(kw)
                    kw2.pop("weight")
                    rec(
                        "ttnn.rms_norm",
                        "models/demos/gemma4/tt/attention/operations.py:202",
                        rf,
                        ms,
                        ph,
                        M4,
                        [T([1, 1, nh * S, hd])],
                        kw2,
                        [T([1, 1, nh * S, hd])],
                        notes="v norm without scale",
                    )
                rec(
                    "ttnn.reshape",
                    "models/demos/gemma4/tt/attention/operations.py:211",
                    rf,
                    ms,
                    ph,
                    M4,
                    [T([1, 1, nh * S, hd]), lit([1, nh, S, hd])],
                    {},
                    [T([1, nh, S, hd])],
                )
                rec(
                    "ttnn.experimental.rotary_embedding",
                    "models/demos/gemma4/tt/attention/operations.py:235",
                    rf,
                    ms,
                    ph,
                    M4,
                    [T([1, nh, S, hd]), T([1, 1, S, hd]), T([1, 1, S, hd]), lit(None)],
                    {"memory_config": memk(DRAM)},
                    [T([1, nh, S, hd])],
                )
            if lt == "s":
                pc = (
                    cfg(
                        "SDPAProgramConfig",
                        compute_with_storage_grid_size=list(GRID),
                        q_chunk_size=128,
                        k_chunk_size=128,
                        exp_approx_mode=False,
                    )
                    if nq >= 8
                    else None
                )
            else:
                pc = cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=list(GRID),
                    q_chunk_size=128,
                    k_chunk_size=128,
                    exp_approx_mode=False,
                )
            kw = {
                "is_causal": lit(True),
                "scale": lit(1.0),
                "sliding_window_size": lit(1024 if lt == "s" else None),
                "compute_kernel_config": CK_SDPA,
            }
            if pc:
                kw["program_config"] = pc
            rec(
                "ttnn.transformer.scaled_dot_product_attention",
                "models/demos/gemma4/tt/attention/prefill.py:1072",
                rf,
                ms,
                ph,
                M4,
                [T([1, nq, S, hd]), T([1, nkv, S, hd]), T([1, nkv, S, hd])],
                kw,
                [T([1, nq, S, hd])],
                notes=f"{tag}, no KV cache in test_attention_prefill/test_layer_forward",
            )
            rec(
                "ttnn.experimental.nlp_concat_heads",
                "models/demos/gemma4/tt/attention/operations.py:927",
                rf,
                ms,
                ph,
                M4,
                [T([1, nq, S, hd])],
                {"memory_config": memk(DRAM)},
                [T([1, 1, S, q])],
            )
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/dram_sharded.py:819 (o_proj)"
                if dense
                else "models/demos/gemma4/tt/attention/operations.py:943",
                rf,
                ms,
                ph,
                M4,
                [T([1, 1, S, q]), T([1, 1, q, H], "BFLOAT16", "TILE", ws_dram(q, H) if dense else DRAM)],
                (
                    {
                        "program_config": cfg(
                            "MatmulMultiCoreReuseMultiCastProgramConfig", note="prefill_progcfg auto"
                        ),
                        "compute_kernel_config": CK_PREFILL_LIN,
                        "memory_config": memk(DRAM),
                    }
                    if dense
                    else {"compute_kernel_config": CK_PREFILL_LIN}
                ),
                [T([1, 1, S, H])],
            )
        rf_all = (
            (UNIT_ATTN(S, "s") + UNIT_ATTN(S, "g") if name != "gemma-4-26b-a4b" else [])
            + UNIT_LAYER(S)
            + [f"{G}tests/unit/test_shared_mlp.py::test_shared_mlp[prefill_{S}-1x4]"]
            + ([f"{G}tests/unit/test_moe.py::test_moe[prefill_{S}-1x4]"] if not dense else [])
        )
        rec(
            "ttnn.experimental.all_reduce_async",
            "models/demos/gemma4/tt/ccl.py:717",
            rf_all,
            ms,
            "prefill",
            M4,
            [T([1, 1, S, H])],
            {"cluster_axis": lit(1), "math_op": lit("Sum"), "memory_config": memk(DRAM), "topology": lit("Linear")},
            [T([1, 1, S, H])],
            ccl=CCL(3, links=None),
            notes="o_proj / down (/ experts) TP all-reduce without seq-parallel (no build profile in module tests)",
        )
        rfl = UNIT_LAYER(S)
        for opn, src in (("ttnn.rms_norm", "models/demos/gemma4/tt/rms_norm.py:280"),):
            rec(
                opn,
                src,
                rfl,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, H])],
                {
                    "weight": T([1, 1, H // 32, 32], "BFLOAT16", "ROW_MAJOR"),
                    "epsilon": lit(1e-6),
                    "compute_kernel_config": CK_NORM_PREFILL,
                },
                [T([1, 1, S, H])],
                count="4 (dense) / 7 (MoE) per layer",
            )
        rec(
            "ttnn.add",
            "models/demos/gemma4/tt/layer.py:471; layer.py:538",
            rfl,
            ms,
            "prefill",
            M4,
            [T([1, 1, S, H]), T([1, 1, S, H])],
            {},
            [T([1, 1, S, H])],
        )
        # unit MLP prefill (test_shared_mlp / test_layer)
        I = m["I"]
        gu = 2 * I
        rfm = UNIT_LAYER(S) + [f"{G}tests/unit/test_shared_mlp.py::test_shared_mlp[prefill_{S}-1x4]"]
        if dense:
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/dram_sharded.py:819 (gate_up)",
                rfm,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, H]), T([1, 1, H, gu], "BFLOAT16", "TILE", ws_dram(H, gu))],
                {
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCastProgramConfig",
                        note="prefill_progcfg auto (bf16 slab 1280/1920 rows -> S=4096 chunked + concat)",
                    ),
                    "compute_kernel_config": CK_PREFILL_LIN,
                    "memory_config": memk(DRAM),
                },
                [T([1, 1, S, gu])],
                notes="GegluPrefill (generic_op) follows",
            )
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/dram_sharded.py:819 (down)",
                rfm,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, I]), T([1, 1, I, H], "BFLOAT16", "TILE", ws_dram(I, H))],
                {
                    "program_config": cfg("MatmulMultiCoreReuseMultiCastProgramConfig", note="prefill_progcfg auto"),
                    "compute_kernel_config": CK_PREFILL_LIN,
                    "memory_config": memk(DRAM),
                },
                [T([1, 1, S, H])],
            )
        else:
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/shared_mlp.py:340 (ttnn.linear on interleaved weight; no DecodeLinear w/o profile)",
                rfm,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, H]), T([1, 1, H, gu], "BFLOAT16")],
                {"compute_kernel_config": CK_PREFILL_LIN},
                [T([1, 1, S, gu])],
            )
            for sl in ((0, I), (I, gu)):
                rec(
                    "ttnn.slice",
                    "models/demos/gemma4/tt/shared_mlp.py:360",
                    rfm,
                    ms,
                    "prefill",
                    M4,
                    [T([1, 1, S, gu]), lit([0, 0, 0, sl[0]]), lit([1, 1, S, sl[1]])],
                    {},
                    [T([1, 1, S, I])],
                )
            rec(
                "ttnn.multiply",
                "models/demos/gemma4/tt/shared_mlp.py:369",
                rfm,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, I]), T([1, 1, S, I])],
                {"input_tensor_a_activations": lit([["GELU", 0.0]])},
                [T([1, 1, S, I])],
            )
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/shared_mlp.py:394",
                rfm,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, I]), T([1, 1, I, H], "BFLOAT16")],
                {"compute_kernel_config": CK_PREFILL_LIN},
                [T([1, 1, S, H])],
            )
            # router + experts prefill, unit (bf16 experts)
            E, Ie = m["E"], m["Ie"]
            rfe = UNIT_LAYER(S) + [
                f"{G}tests/unit/test_moe.py::test_moe[prefill_{S}-1x4]",
                f"{G}tests/unit/test_router.py::test_router[prefill_{S}-1x4]",
                f"{G}tests/unit/test_experts.py::test_experts[prefill_{S}-1x4]",
            ]
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/decode_matmul.py:169 (router proj)",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, H]), T([1, 1, H, 128], "BFLOAT16")],
                {},
                [T([1, 1, S, 128])],
            )
            rec(
                "ttnn.softmax",
                "models/demos/gemma4/tt/router.py:210",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, 128])],
                {"dim": lit(-1)},
                [T([1, 1, S, 128])],
            )
            rec(
                "ttnn.topk",
                "models/demos/gemma4/tt/router.py:214",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, 128])],
                {"k": lit(8), "dim": lit(-1)},
                [T([1, 1, S, 8]), T([1, 1, S, 8], "UINT16")],
            )
            rec(
                "ttnn.scatter",
                "models/demos/gemma4/tt/router.py:236",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, 128])],
                {"dim": lit(-1), "index": T([1, 1, S, 8], "UINT16"), "src": T([1, 1, S, 8])},
                [T([1, 1, S, 128])],
            )
            rec(
                "ttnn.matmul",
                "models/demos/gemma4/tt/experts/prefill.py:94",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, 1, S, 128]), T([1, 1, 128, E])],
                {"memory_config": memk(DRAM), "dtype": dt("BFLOAT16")},
                [T([1, 1, S, E])],
            )
            ch = min(S, 512)
            if S > 512:
                rec(
                    "ttnn.split",
                    "models/demos/gemma4/tt/experts/prefill.py:309",
                    rfe,
                    ms,
                    "prefill",
                    M4,
                    [T([1, 1, S, H]), lit(512)],
                    {"dim": lit(2)},
                    [T([1, 1, 512, H])],
                    notes="GEMMA4_MOE_PREFILL_CHUNK=512; also routing [1,1,S,32]; results concatenated (prefill.py:326)",
                )
                rec(
                    "ttnn.concat",
                    "models/demos/gemma4/tt/experts/prefill.py:326",
                    rfe,
                    ms,
                    "prefill",
                    M4,
                    [{"k": "tlist", "v": [T([1, 1, 512, H])] * (S // 512)}],
                    {"dim": lit(2)},
                    [T([1, 1, S, H])],
                )
            obh = 16 if ch // 32 >= 16 else ch // 32
            rec(
                "ttnn.sparse_matmul",
                "models/demos/gemma4/tt/experts/prefill.py:191",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, 1, ch, H]), T([1, E, H, 2 * Ie], "BFLOAT16")],
                {
                    "sparsity": T([1, 1, 1, E], "BFLOAT16", "ROW_MAJOR"),
                    "nnz": lit(E),
                    "memory_config": memk(DRAM),
                    "output_tile": lit([32, 32]),
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                        compute_with_storage_grid_size=[11, 4],
                        in0_block_w=11,
                        per_core_M=ch // 32,
                        per_core_N=1,
                        out_block_h=obh,
                        out_subblock_h=1,
                        out_subblock_w=1,
                    ),
                    "compute_kernel_config": cfg(
                        "BlackholeComputeKernelConfig",
                        math_fidelity="HiFi4",
                        math_approx_mode=False,
                        fp32_dest_acc_en=False,
                        packer_l1_acc=False,
                    ),
                    "dtype": dt("BFLOAT16"),
                },
                [],
                notes="experts bf16 in unit tests",
            )
            rec(
                "ttnn.sparse_matmul",
                "models/demos/gemma4/tt/experts/prefill.py:234",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, E, ch, Ie]), T([1, E, Ie, H], "BFLOAT16")],
                {
                    "sparsity": T([1, 1, 1, E], "BFLOAT16", "ROW_MAJOR"),
                    "nnz": lit(E),
                    "memory_config": memk(DRAM),
                    "output_tile": lit([32, 32]),
                    "is_input_a_sparse": lit(True),
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                        compute_with_storage_grid_size=[11, 8],
                        in0_block_w=11,
                        per_core_M=ch // 32,
                        per_core_N=1,
                        out_block_h=obh,
                        out_subblock_h=1,
                        out_subblock_w=1,
                    ),
                    "compute_kernel_config": cfg(
                        "BlackholeComputeKernelConfig",
                        math_fidelity="HiFi4",
                        math_approx_mode=False,
                        fp32_dest_acc_en=False,
                        packer_l1_acc=False,
                    ),
                    "dtype": dt("BFLOAT16"),
                },
                [],
            )
            rec(
                "ttnn.experimental.fast_reduce_nc",
                "models/demos/gemma4/tt/experts/prefill.py:252",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, E, ch, H])],
                {"dims": lit([1])},
                [T([1, 1, ch, H])],
            )
            rec(
                "ttnn.multiply",
                "models/demos/gemma4/tt/experts/prefill.py:249",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, E, ch, H]), T([1, E, ch, 1])],
                {},
                [T([1, E, ch, H])],
            )
            rec(
                "ttnn.gelu",
                "models/demos/gemma4/tt/experts/operations.py:16",
                rfe,
                ms,
                "prefill",
                M4,
                [T([1, E, ch, Ie])],
                {"variant": lit("Accurate")},
                [T([1, E, ch, Ie])],
            )

# =====================================================================================================
# 4) UNIT DECODE (no profile): test_layer_forward_decode (1x4, all), test_shared_mlp/test_router/test_experts/test_moe decode (26B / shared_mlp all)
# =====================================================================================================
for name, m in MODELS.items():
    H = m["H"]
    ms = [name]
    dense = not m["moe"]
    rf = [f"{G}tests/unit/test_layer.py::test_layer_forward_decode[norms_plain-sliding-1x4]"] + (
        [f"{G}tests/unit/test_layer.py::test_layer_forward_decode[norms_fused-sliding-1x4]"] if not dense else []
    )
    a = m["s"]
    nq, nkv, hd, qkv, q = a["nq"], a["nkv"], a["hd"], a["qkv"], a["q"]
    if dense:
        c, r_, in0, pcn, aw = DPC[(name, "wqkv_s", "BFLOAT16")]
        act = ws_l1(c, r_, (32, aw))
        rec(
            "ttnn.pad",
            "models/demos/gemma4/tt/dram_sharded.py:745",
            rf,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, H]), lit([[0, 0], [0, 0], [0, 31], [0, 0]])],
            {"value": lit(0.0)},
            [T([1, 1, 32, H])],
            notes="no GEMMA4_DRAM_SHARD_ROW_VIEW w/o profile: pad to one row tile before the DRAM-sharded decode matmul (and slice after)",
        )
        rec(
            "ttnn.to_memory_config",
            "models/demos/gemma4/tt/dram_sharded.py:759",
            rf,
            ms,
            "decode",
            M4,
            [T([1, 1, 32, H]), memk(act)],
            {},
            [T([1, 1, 32, H], mem=act)],
        )
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/dram_sharded.py:762",
            rf,
            ms,
            "decode",
            M4,
            [T([1, 1, 32, H], mem=act), T([1, 1, H, qkv], "BFLOAT16", "TILE", ws_dram(H, qkv))],
            {
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                    in0_block_w=in0,
                    per_core_M=1,
                    per_core_N=pcn,
                    fused_activation=None,
                ),
                "compute_kernel_config": lit(None),
                "memory_config": memk({"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}),
                "dtype": lit(None),
            },
            [T([1, 1, 32, qkv], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None})],
        )
        rec(
            "ttnn.slice",
            "models/demos/gemma4/tt/dram_sharded.py:779",
            rf,
            ms,
            "decode",
            M4,
            [T([1, 1, 32, qkv]), lit([0, 0, 0, 0]), lit([1, 1, 1, qkv])],
            {},
            [T([1, 1, 1, qkv])],
        )
    else:
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/attention/operations.py:101",
            rf,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, H]), T([1, 1, H, qkv], "BFLOAT16")],
            {"memory_config": lit(None), "compute_kernel_config": lit(None)},
            [T([1, 1, 1, qkv])],
        )
    rec(
        "ttnn.to_memory_config",
        "models/demos/gemma4/tt/attention/operations.py:119",
        rf,
        ms,
        "decode",
        M4,
        [T([1, 1, 1, qkv]), memk(L1)],
        {},
        [T([1, 1, 1, qkv], mem=L1)],
        notes="BH nlp_create_qkv_heads_decode DRAM-read workaround",
    )
    rec(
        "ttnn.experimental.nlp_create_qkv_heads_decode",
        "models/demos/gemma4/tt/attention/operations.py:120",
        rf,
        ms,
        "decode",
        M4,
        [T([1, 1, 1, qkv], mem=L1)],
        {"num_heads": lit(nq), "num_kv_heads": lit(nkv), "memory_config": memk(HS_L1_Q)},
        [T([1, 1, nq, hd], mem=HS_L1_Q), T([1, 1, nkv, hd], mem=HS_L1_Q), T([1, 1, nkv, hd], mem=HS_L1_Q)],
    )
    for nh in (nq, nkv):
        rec(
            "ttnn.to_memory_config",
            "models/demos/gemma4/tt/attention/decode.py:761/771",
            rf,
            ms,
            "decode",
            M4,
            [T([1, 1, nh, hd], mem=HS_L1_Q), memk(DRAM)],
            {},
            [T([1, 1, nh, hd])],
        )
        rec(
            "ttnn.reshape",
            "models/demos/gemma4/tt/attention/operations.py:188",
            rf,
            ms,
            "decode",
            M4,
            [T([1, 1, nh, hd]), lit([1, 1, nh, hd])],
            {},
            [T([1, 1, nh, hd])],
        )
        rec(
            "ttnn.rms_norm",
            "models/demos/gemma4/tt/attention/operations.py:194",
            rf,
            ms,
            "decode",
            M4,
            [T([1, 1, nh, hd])],
            {
                "weight": T([1, 1, hd // 32, 32], "BFLOAT16", "ROW_MAJOR"),
                "epsilon": lit(1e-6),
                "memory_config": lit(None),
                "compute_kernel_config": CK_HEADNORM_DECODE,
            },
            [T([1, 1, nh, hd])],
            notes="decode per-head norm (bf16 acc)",
        )
        rec(
            "ttnn.experimental.rotary_embedding",
            "models/demos/gemma4/tt/attention/operations.py:235",
            rf,
            ms,
            "decode",
            M4,
            [
                T([1, 1, nh, hd]),
                T([1, 1, expr("max_seq_len"), hd]) if False else T([1, 1, 128, hd]),
                T([1, 1, 128, hd]),
                lit(0),
            ],
            {"memory_config": lit(None)},
            [T([1, 1, 32, hd])],
            conf="unresolved",
            notes="test_layer_forward_decode rope path (rope_presliced? token_index) not fully resolved; decode rotary pads dim2 to 32 then reshape+slice",
        )
    rec(
        "ttnn.transformer.scaled_dot_product_attention_decode",
        "models/demos/gemma4/tt/attention/decode.py:1095",
        rf,
        ms,
        "decode",
        M4,
        [T([1, 1, nq, hd]), expr("k_cache [B, nkv, max_seq, hd]"), expr("v_cache")],
        {
            "cur_pos_tensor": T([1], "INT32", "ROW_MAJOR"),
            "scale": lit(1.0),
            "sliding_window_size": lit(1024),
            "memory_config": memk(DRAM),
            "program_config": cfg(
                "SDPAProgramConfig",
                compute_with_storage_grid_size=list(GRID),
                q_chunk_size=32,
                k_chunk_size=64,
                exp_approx_mode=False,
            ),
        },
        [T([1, 1, nq, hd])],
        conf="unresolved",
        notes="non-paged decode SDPA (no page_table in the layer decode unit test); cache shape unresolved",
    )
    rec(
        "ttnn.to_memory_config",
        "models/demos/gemma4/tt/attention/operations.py:912 (concat_heads decode reshard)",
        rf,
        ms,
        "decode",
        M4,
        [
            T([1, 1, nq, hd]),
            memk(
                {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, hd], "orientation": "ROW_MAJOR"},
                }
            ),
        ],
        {},
        [],
    )
    rec(
        "ttnn.experimental.nlp_concat_heads_decode",
        "models/demos/gemma4/tt/attention/operations.py:914",
        rf,
        ms,
        "decode",
        M4,
        [
            T(
                [1, 1, nq, hd],
                mem={
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"grid": [[0, 0, 0, 0]], "shape": [32, hd], "orientation": "ROW_MAJOR"},
                },
            )
        ],
        {"num_heads": lit(nq)},
        [T([1, 1, 32, q], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None})],
    )
    rec(
        "ttnn.sharded_to_interleaved",
        "models/demos/gemma4/tt/attention/operations.py:917",
        rf,
        ms,
        "decode",
        M4,
        [T([1, 1, 32, q], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}), memk(DRAM)],
        {},
        [T([1, 1, 32, q])],
    )
    rec(
        "ttnn.Tensor.__getitem__",
        "models/demos/gemma4/tt/attention/operations.py:923",
        rf,
        ms,
        "decode",
        M4,
        [T([1, 1, 32, q]), {"k": "slices", "v": [[None, None, None], [None, None, None], [None, 1, None]]}],
        {},
        [T([1, 1, 1, q])],
    )
    rec(
        "ttnn.experimental.all_reduce_async",
        "models/demos/gemma4/tt/ccl.py:717",
        rf + [f"{G}tests/unit/test_shared_mlp.py::test_shared_mlp[decode-1x4]"],
        ms,
        "decode",
        M4,
        [T([1, 1, 1, H])],
        {"cluster_axis": lit(1), "math_op": lit("Sum"), "memory_config": memk(DRAM), "topology": lit("Linear")},
        [T([1, 1, 1, H])],
        ccl=CCL(3, links=None),
    )
    # layer norms decode (sharded path)
    tiles = H // 32
    nc, gx, gy = max(((gx * gy, gx, gy) for gy in range(1, 11) for gx in range(1, 12) if tiles % (gx * gy) == 0))
    wsn = ws_l1(gx, gy, (32, H // nc))
    rec(
        "ttnn.rms_norm",
        "models/demos/gemma4/tt/rms_norm.py:159",
        rf,
        ms,
        "decode",
        M4,
        [T([1, 1, 1, H], mem=wsn)],
        {
            "weight": T([1, 1, H // 32, 32], "BFLOAT16", "ROW_MAJOR"),
            "epsilon": lit(1e-6),
            "program_config": cfg(
                "LayerNormShardedMultiCoreProgramConfig",
                compute_with_storage_grid_size=[gx, gy],
                block_h=1,
                block_w=tiles // nc,
                inplace=False,
            ),
            "memory_config": memk(wsn),
            "compute_kernel_config": CK_NORM_DECODE,
        },
        [T([1, 1, 1, H], mem=wsn)],
        count="4-7 per layer",
        notes="plain (non-fused) decode norm: to_memory_config -> sharded rms_norm -> sharded_to_interleaved",
    )
    if not dense:
        E, Ie = m["E"], m["Ie"]
        rfe = rf + [
            f"{G}tests/unit/test_router.py::test_router[decode-1x4]",
            f"{G}tests/unit/test_experts.py::test_experts[decode-1x4]",
        ]
        rec(
            "ttnn.linear",
            "models/demos/gemma4/tt/decode_matmul.py:169 (router proj, op default)",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, H]), T([1, 1, H, 128], "BFLOAT16")],
            {},
            [T([1, 1, 1, 128])],
        )
        rec(
            "ttnn.softmax",
            "models/demos/gemma4/tt/router.py:210",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, 128])],
            {"dim": lit(-1)},
            [T([1, 1, 1, 128])],
        )
        rec(
            "ttnn.topk",
            "models/demos/gemma4/tt/router.py:214",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, 128])],
            {"k": lit(8), "dim": lit(-1)},
            [T([1, 1, 1, 8]), T([1, 1, 1, 8], "UINT16")],
        )
        rec(
            "ttnn.sum",
            "models/demos/gemma4/tt/router.py:219",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, 8])],
            {"dim": lit(-1), "keepdim": lit(True)},
            [T([1, 1, 1, 1])],
        )
        rec(
            "ttnn.divide",
            "models/demos/gemma4/tt/router.py:232",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, 8]), T([1, 1, 1, 1])],
            {},
            [T([1, 1, 1, 8])],
        )
        rec(
            "ttnn.scatter",
            "models/demos/gemma4/tt/router.py:236",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, 128])],
            {"dim": lit(-1), "index": T([1, 1, 1, 8], "UINT16"), "src": T([1, 1, 1, 8])},
            [T([1, 1, 1, 128])],
        )
        rec(
            "ttnn.multiply",
            "models/demos/gemma4/tt/router.py:248",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, 128]), T([1, 1, 1, 128])],
            {},
            [T([1, 1, 1, 128])],
        )
        rec(
            "ttnn.matmul",
            "models/demos/gemma4/tt/experts/prefill.py:94 (via experts/decode.py)",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, 128]), T([1, 1, 128, E])],
            {"memory_config": memk(DRAM), "dtype": dt("BFLOAT16")},
            [T([1, 1, 1, E])],
        )
        rec(
            "ttnn.max",
            "models/demos/gemma4/tt/experts/decode.py:169",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, E])],
            {"dim": lit(2), "keepdim": lit(True)},
            [T([1, 1, 1, E])],
        )
        rec(
            "ttnn.to_layout",
            "models/demos/gemma4/tt/experts/decode.py:172",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, E]), lay("ROW_MAJOR")],
            {},
            [T([1, 1, 1, E], "BFLOAT16", "ROW_MAJOR")],
        )
        for kk, nn, src, grid, sparse_a in (
            (H, 2 * Ie, "models/demos/gemma4/tt/experts/decode.py:203", [11, 4], False),
            (Ie, H, "models/demos/gemma4/tt/experts/decode.py:219", [11, 8], True),
        ):
            kw = {
                "sparsity": T([1, 1, 1, E], "BFLOAT16", "ROW_MAJOR"),
                "nnz": lit(None),
                "memory_config": memk(DRAM),
                "output_tile": lit([32, 32]),
                "dtype": dt("BFLOAT16"),
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                    compute_with_storage_grid_size=grid,
                    in0_block_w=22,
                    per_core_M=1,
                    per_core_N=1,
                    out_subblock_w=1,
                ),
            }
            if sparse_a:
                kw["is_input_a_sparse"] = lit(True)
            rec(
                "ttnn.sparse_matmul",
                src,
                rfe,
                ms,
                "decode",
                M4,
                [T([1, 1, 1, kk]) if not sparse_a else T([1, E, 1, kk]), T([1, E, kk, nn], "BFLOAT16")],
                kw,
                [],
                notes="experts.decode_forward (seq_len==1, unfused)",
            )
        rec(
            "ttnn.permute",
            "models/demos/gemma4/tt/experts/decode.py:234",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, 1, 1, E]), lit([0, 3, 2, 1])],
            {},
            [T([1, E, 1, 1])],
        )
        rec(
            "ttnn.multiply",
            "models/demos/gemma4/tt/experts/decode.py:235",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, E, 1, H]), T([1, E, 1, 1])],
            {},
            [T([1, E, 1, H])],
        )
        rec(
            "ttnn.experimental.fast_reduce_nc",
            "models/demos/gemma4/tt/experts/decode.py:239",
            rfe,
            ms,
            "decode",
            M4,
            [T([1, E, 1, H])],
            {"dims": lit([1])},
            [T([1, 1, 1, H])],
        )
    # shared MLP decode unit (no profile): gate_up, slices, gelu, mul, down
    I = m["I"]
    gu = 2 * I
    rfm = rf + [f"{G}tests/unit/test_shared_mlp.py::test_shared_mlp[decode-1x4]"]
    rec(
        "ttnn.slice",
        "models/demos/gemma4/tt/shared_mlp.py:360",
        rfm,
        ms,
        "decode",
        M4,
        [T([1, 1, 1, gu]), lit([0, 0, 0, 0]), lit([1, 1, 1, I])],
        {},
        [T([1, 1, 1, I])],
        notes="also the gate half [I:2I]",
    )
    rec(
        "ttnn.gelu",
        "models/demos/gemma4/tt/shared_mlp.py:373",
        rfm,
        ms,
        "decode",
        M4,
        [T([1, 1, 1, I])],
        {"variant": lit("Accurate")},
        [T([1, 1, 1, I])],
    )
    rec(
        "ttnn.multiply",
        "models/demos/gemma4/tt/shared_mlp.py:374",
        rfm,
        ms,
        "decode",
        M4,
        [T([1, 1, 1, I]), T([1, 1, 1, I])],
        {},
        [T([1, 1, 1, I])],
    )
    if dense:
        for proj, kk, nn in (("gu", H, gu), ("down", I, H)):
            c, r_, in0, pcn, aw = DPC[(name, proj, "BFLOAT16")]
            act = ws_l1(c, r_, (32, aw))
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/dram_sharded.py:762",
                rfm,
                ms,
                "decode",
                M4,
                [T([1, 1, 32, kk], mem=act), T([1, 1, kk, nn], "BFLOAT16", "TILE", ws_dram(kk, nn))],
                {
                    "program_config": cfg(
                        "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
                        in0_block_w=in0,
                        per_core_M=1,
                        per_core_N=pcn,
                        fused_activation=None,
                    ),
                    "compute_kernel_config": lit(None),
                    "memory_config": memk({"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}),
                    "dtype": lit(None),
                },
                [T([1, 1, 32, nn], mem={"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None})],
                notes=f"{proj} decode (pad->to_memory_config->linear->to_memory_config->slice)",
            )
    else:
        for kk, nn in ((H, gu), (I, H)):
            rec(
                "ttnn.linear",
                "models/demos/gemma4/tt/shared_mlp.py:340/394",
                rfm,
                ms,
                "decode",
                M4,
                [T([1, 1, 1, kk]), T([1, 1, kk, nn], "BFLOAT16")],
                {},
                [T([1, 1, 1, nn])],
            )

# =====================================================================================================
# 5) MoE (4,1) column-mesh unit tests: dispatch / local-routed prefill (26B unit), coarse
# =====================================================================================================
ms = ["gemma-4-26b-a4b"]
rf_disp = [
    f"{G}tests/unit/test_experts.py::test_experts_dispatch[prefill_128-4x1]",
    f"{G}tests/unit/test_experts.py::test_experts_dispatch[prefill_1024-4x1]",
    f"{G}tests/unit/test_experts.py::test_experts_dispatch[prefill_4224-4x1]",
    f"{G}tests/unit/test_experts.py::test_experts_dispatch_fit[*-4x1]",
]
rf_loc = [
    f"{G}tests/unit/test_experts.py::test_experts_local_routed[*-4x1]",
    f"{G}tests/unit/test_experts.py::test_experts_local_routed_chunked[4x1]",
]
H = 2816
rec(
    "ttnn.mesh_partition",
    "models/demos/gemma4/tt/experts/dispatch_prefill.py:722",
    rf_disp,
    ms,
    "prefill",
    M41,
    [expr("hidden [1,1,S,2816] replicated")],
    {"dim": lit(2), "cluster_axis": lit(0)},
    [expr("[1,1,S/4,2816]")],
    ccl=CCL(2, axis=0, links=None),
    conf="unresolved",
    notes="(4,1) column mesh (CI picks the first 4-device shape); token-dispatch prefill: moe_dispatch_prefill / gather / combine custom ops (generic_op) + deepseek_prefill ops",
)
rec(
    "ttnn.topk",
    "models/demos/gemma4/tt/experts/dispatch_prefill.py:731",
    rf_disp,
    ms,
    "prefill",
    M41,
    [expr("routing [1,1,S/4,128]")],
    {"k": lit(8), "dim": lit(-1)},
    [],
    conf="unresolved",
)
rec(
    "ttnn.experimental.deepseek_prefill.masked_bincount",
    "models/demos/gemma4/tt/experts/dispatch_prefill.py:310",
    rf_disp,
    ms,
    "prefill",
    M41,
    [expr("indices")],
    {},
    [],
    conf="unresolved",
)
rec(
    "ttnn.experimental.deepseek_prefill.offset_cumsum",
    "models/demos/gemma4/tt/experts/dispatch_prefill.py:318",
    rf_disp,
    ms,
    "prefill",
    M41,
    [expr("expert_histograms")],
    {},
    [],
    conf="unresolved",
)
rec(
    "ttnn.experimental.deepseek_prefill.dispatch_fabric2d",
    "models/demos/gemma4/tt/experts/dispatch_prefill.py:768",
    rf_disp,
    ms,
    "prefill",
    M41,
    [expr("x, weights, indices, offsets")],
    {},
    [],
    conf="unresolved",
    ccl=CCL(2, axis=0, links=None),
    notes="only when the custom dispatch plan is not used; branch unresolved",
)
rec(
    "ttnn.matmul",
    "models/demos/gemma4/tt/experts/dispatch_prefill.py:699",
    rf_disp,
    ms,
    "prefill",
    M41,
    [expr("gathered expert rows"), expr("expert weights")],
    {},
    [],
    conf="unresolved",
)
rec(
    "ttnn.all_gather",
    "models/demos/gemma4/tt/experts/dispatch_prefill.py:821",
    rf_disp,
    ms,
    "prefill",
    M41,
    [expr("[1,1,S/4,2816]")],
    {"dim": lit(2), "cluster_axis": lit(0), "topology": lit("Linear")},
    [expr("[1,1,S,2816]")],
    ccl=CCL(2, axis=0, links=None),
    conf="unresolved",
)
rec(
    "ttnn.topk",
    "models/demos/gemma4/tt/experts/local_routed_prefill.py:255",
    rf_loc,
    ms,
    "prefill",
    M41,
    [expr("routing [1,1,S,128]")],
    {"k": lit(8), "dim": lit(-1)},
    [],
    conf="unresolved",
    notes="local routed prefill (whole experts per chip on (4,1)); gather/untilize custom ops are generic_op",
)
rec(
    "ttnn.experimental.deepseek_prefill.post_combine_reduce",
    "models/demos/gemma4/tt/experts/local_routed_prefill.py:277",
    rf_loc,
    ms,
    "prefill",
    M41,
    [expr("expert_out, row_index, weights")],
    {},
    [],
    conf="unresolved",
)

# =====================================================================================================
# 6) Vision / audio embedders (12B unit), mm prefill (12B e2e)
# =====================================================================================================
ms = ["gemma-4-12b"]
rfv = [
    f"{G}tests/unit/test_vision_encoder.py::test_unified_vision_embedder[full-4]",
    f"{G}tests/unit/test_vision_encoder.py::test_unified_vision_embedder[padded-4]",
]
P = 288
pd = 48 * 48 * 3
mm = 3840
rec(
    "ttnn.layer_norm",
    "models/demos/gemma4/tt/vision/embedders.py:268",
    rfv,
    ms,
    "vision",
    M4,
    [T([1, 1, P, pd])],
    {"weight": T([1, 1, 1, pd]), "bias": T([1, 1, 1, pd]), "epsilon": expr("ln_eps")},
    [T([1, 1, P, pd])],
    notes="Gemma4UnifiedVisionEmbedder (encoder-free); patches padded 280->288 (and 288); replicated on the (1,4) mesh (mesh_device param = device count 4 -> (1,4) assumed)",
)
rec(
    "ttnn.linear",
    "models/demos/gemma4/tt/vision/embedders.py:270",
    rfv,
    ms,
    "vision",
    M4,
    [T([1, 1, P, pd]), T([1, 1, pd, mm])],
    {"bias": T([1, 1, 1, mm])},
    [T([1, 1, P, mm])],
    notes="patch_dense 6912->mm_embed_dim 3840 (shape inferred from config)",
)
rec(
    "ttnn.layer_norm",
    "models/demos/gemma4/tt/vision/embedders.py:271/274",
    rfv,
    ms,
    "vision",
    M4,
    [T([1, 1, P, mm])],
    {"weight": T([1, 1, 1, mm]), "bias": T([1, 1, 1, mm]), "epsilon": expr("ln_eps")},
    [T([1, 1, P, mm])],
    count="2 (patch_ln2, pos_norm)",
)
rec(
    "ttnn.add",
    "models/demos/gemma4/tt/vision/embedders.py:272",
    rfv,
    ms,
    "vision",
    M4,
    [T([1, 1, P, mm]), T([1, 1, P, mm])],
    {},
    [T([1, 1, P, mm])],
)
rec(
    "ttnn.rms_norm",
    "models/demos/gemma4/tt/vision/embedders.py:275",
    rfv,
    ms,
    "vision",
    M4,
    [T([1, 1, P, mm])],
    {"epsilon": lit(1e-6)},
    [T([1, 1, P, mm])],
)
rec(
    "ttnn.linear",
    "models/demos/gemma4/tt/vision/embedders.py:276",
    rfv,
    ms,
    "vision",
    M4,
    [T([1, 1, P, mm]), T([1, 1, mm, 3840])],
    {},
    [T([1, 1, P, 3840])],
)
rfa = [
    f"{G}tests/unit/test_unified_audio_embedder.py::test_unified_audio_embedder[full-4]",
    f"{G}tests/unit/test_unified_audio_embedder.py::test_unified_audio_embedder[padded-4]",
    f"{G}tests/unit/test_unified_audio_embedder.py::test_unified_audio_embedder[short-4]",
]
for Tn in (768, 64):
    sel = rfa[:2] if Tn == 768 else rfa[2:]
    rec(
        "ttnn.rms_norm",
        "models/demos/gemma4/tt/vision/embedders.py:383",
        sel,
        ms,
        "audio",
        M4,
        [T([1, 1, Tn, 640])],
        {"epsilon": lit(1e-6)},
        [T([1, 1, Tn, 640])],
        notes="Gemma4UnifiedAudioEmbedder; frames 750->768 / 37->64",
    )
    rec(
        "ttnn.linear",
        "models/demos/gemma4/tt/vision/embedders.py:385",
        sel,
        ms,
        "audio",
        M4,
        [T([1, 1, Tn, 640]), T([1, 1, 640, 3840])],
        {},
        [T([1, 1, Tn, 3840])],
    )
rfm = [
    f"{G}tests/unit/test_mm_prefill_vision_device.py::test_vision_attention_survives_cached_prefix_and_chunking[1x4]"
]
rec(
    "ttnn.transformer.scaled_dot_product_attention",
    "models/demos/gemma4/tt/attention/prefill.py:1056",
    rfm,
    ms,
    "prefill",
    M4,
    [expr("q [1,4,S_chunk,hd]"), expr("k"), expr("v")],
    {
        "attn_mask": expr("build_mm_prefill_masks bidirectional image-span mask"),
        "is_causal": lit(False),
        "scale": lit(1.0),
        "program_config": expr("prefill_sdpa_program_config(...)"),
        "compute_kernel_config": CK_SDPA,
    },
    [],
    conf="unresolved",
    notes="12B e2e only (31B unit run skips it: config-only checkpoint). 2272-token prompt padded to 4096, chunked / cached-prefix continuation prefills; the vision-row recompute uses paged decode SDPA + permute/to_layout/slice/concat (prefill.py:896-980); chunked_scaled_dot_product_attention for global continuation chunks",
)
rec(
    "ttnn.transformer.chunked_scaled_dot_product_attention",
    "models/demos/gemma4/tt/attention/operations.py:621",
    rfm,
    ms,
    "prefill",
    M4,
    [expr("q chunk"), expr("k_cache"), expr("v_cache"), expr("page_table"), expr("chunk_start")],
    {},
    [],
    conf="unresolved",
)
rec(
    "ttnn.transformer.paged_scaled_dot_product_attention_decode",
    "models/demos/gemma4/tt/attention/prefill.py:950",
    rfm,
    ms,
    "prefill",
    M4,
    [expr("vision q tile rows as decode batch"), expr("k_cache"), expr("v_cache")],
    {},
    [],
    conf="unresolved",
    notes="_recompute_vision_rows_paged",
)
rec(
    "ttnn.permute",
    "models/demos/gemma4/tt/attention/prefill.py:887/966",
    rfm,
    ms,
    "prefill",
    M4,
    [expr("[1,nqh,32,hd] RM"), lit([0, 2, 1, 3])],
    {},
    [],
    conf="unresolved",
)
rec(
    "ttnn.repeat",
    "models/demos/gemma4/tt/attention/prefill.py:940",
    rfm,
    ms,
    "prefill",
    M4,
    [expr("page_table row [1,W]"), lit([32, 1])],
    {},
    [],
    conf="unresolved",
)

# =====================================================================================================
# 7) single-layer model (S=32, vocab 256) unit, all models; sampling / rms_norm misc
# =====================================================================================================
for name, m in MODELS.items():
    H = m["H"]
    ms = [name]
    ul = [
        f"{G}tests/unit/test_model.py::test_single_layer_model[sliding_only-1x4]",
        f"{G}tests/unit/test_model.py::test_single_layer_model[full_group-1x4]",
    ]
    rec(
        "ttnn.embedding",
        "models/demos/gemma4/tt/model.py:1828",
        ul,
        ms,
        "prefill",
        M4,
        [T([1, 32], "UINT32", "ROW_MAJOR"), T([1, 1, 256, H // 4], "BFLOAT16", "ROW_MAJOR")],
        {"dtype": dt("BFLOAT16")},
        [T([1, 32, H // 4], "BFLOAT16", "ROW_MAJOR")],
        notes="vocab 256 random-weight model; Gemma4Model ctor applies the build profile (dense/MoE fusion defaults)",
    )
    rec(
        "ttnn.reshape",
        "tests/unit/test_model.py:309 (test code)",
        ul,
        ms,
        "prefill",
        M4,
        [T([1, 1, 32, H], "BFLOAT16", "ROW_MAJOR"), lit([1, 1, 32, H])],
        {},
        [T([1, 1, 32, H], "BFLOAT16", "ROW_MAJOR")],
    )
    rec(
        "ttnn.to_layout",
        "tests/unit/test_model.py:310 (test code)",
        ul,
        ms,
        "prefill",
        M4,
        [T([1, 1, 32, H], "BFLOAT16", "ROW_MAJOR"), lay("TILE")],
        {},
        [T([1, 1, 32, H])],
    )

# rms_norm unit tests (31B) on (1,4) (replicated rows)
ms = ["gemma-4-31b"]
H = 5376
for S in (1, 128, 1024, 4096):
    sid = "decode" if S == 1 else f"prefill_{S}"
    rf = [
        f"{G}tests/unit/test_rms_norm.py::test_rms_norm_with_scale[{sid}-1x4]",
        f"{G}tests/unit/test_rms_norm.py::test_rms_norm_without_scale[{sid}-1x4]",
    ]
    if S > 32:
        rec(
            "ttnn.rms_norm",
            "models/demos/gemma4/tt/rms_norm.py:280/287",
            rf,
            ms,
            "prefill",
            M4,
            [T([1, 1, S, H])],
            {
                "weight": T([1, 1, H // 32, 32], "BFLOAT16", "ROW_MAJOR"),
                "epsilon": lit(1e-6),
                "compute_kernel_config": CK_NORM_PREFILL,
            },
            [T([1, 1, S, H])],
            notes="with/without weight variants",
        )

records = R
# collapse identical (op, args, kwargs, mesh)
merged = {}
for r in records:
    key = json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"]], sort_keys=True)
    if key in merged:
        o = merged[key]
        for s in r["source"].split("; "):
            if s not in o["source"]:
                o["source"] += "; " + s
        for x in r["reached_from"]:
            if x not in o["reached_from"]:
                o["reached_from"].append(x)
        for x in r["models"]:
            if x not in o["models"]:
                o["models"].append(x)
        if r["phase"] not in o["phase"].split("/"):
            o["phase"] += "/" + r["phase"]
    else:
        merged[key] = copy.deepcopy(r)
records = list(merged.values())

skipped = []
for op_name, path in [
    ("QkvNormRopePrefill", "custom_ops/qkv_norm_rope_prefill/op.py"),
    ("QkvHeadsNormRope", "custom_ops/qkv_heads_norm_rope/op.py"),
    ("QkvNormRope", "custom_ops/qkv_norm_rope/op.py"),
    ("ConcatHeadsDecode", "custom_ops/concat_heads_decode/op.py"),
    ("FusedNormDecode", "custom_ops/fused_norm_decode/op.py"),
    ("GegluPrefill", "custom_ops/geglu_prefill/op.py"),
    ("GegluDecode", "custom_ops/geglu_decode/op.py"),
    ("GegluShardedDecode", "custom_ops/geglu_sharded/op.py"),
    ("GegluRoutedExpert", "custom_ops/geglu_routed_expert/op.py"),
    ("RouterTopk", "custom_ops/router_topk/op.py"),
    ("MoeCombine", "custom_ops/moe_combine/op.py"),
    ("MoeCompute", "custom_ops/moe_compute/op.py"),
    ("MoeDispatchPrefill", "custom_ops/moe_dispatch_prefill/op.py"),
    ("MoeFramePrep", "custom_ops/moe_frame_prep/op.py"),
    ("ExpertGatherSmall", "custom_ops/expert_gather_small/op.py"),
    ("LocalRoutedGather", "custom_ops/local_routed_gather/op.py"),
    ("LocalRoutedUntilize", "custom_ops/local_routed_untilize/op.py"),
    ("PagedUpdateRows", "custom_ops/paged_update_rows/op.py"),
    ("SdpaDecodeLse", "custom_ops/sdpa_decode_lse/op.py"),
    ("SdpaDecodeSplitfree", "custom_ops/sdpa_decode_splitfree/op.py"),
    ("SdpaPrefillSplitK", "custom_ops/sdpa_prefill_splitk/op.py"),
]:
    skipped.append(
        {
            "op": "ttnn.generic_op",
            "source": G + path,
            "reason": f"gemma4 custom op {op_name} dispatched via ttnn.generic_op (custom kernels). Reached from model paths (4-chip BH build profile) and/or its custom_ops unit test (31B unit; sdpa_decode_lse 12B unit).",
        }
    )
skipped.append(
    {
        "op": "host-only tests",
        "source": G + "tests/unit/*_host.py (16 files)",
        "reason": "confirmed host-only: conftest stubs ttnn (_stub_runtime) / pure-python planners; no device fixture. test_page_tables_host from_torch without device, test_spec_decode_host mentions ttnn.repeat only in a comment",
    }
)

notes = open("/tmp/claude-1211405880/s/892938608155/scratchpad/gemma4/notes.txt").read()
json.dump({"cluster": "gemma4", "records": records, "skipped": skipped, "notes": notes}, open(OUT, "w"), indent=1)
print(len(records), "records;", len(set(r["op"] for r in records)), "ops")
print(sorted(set(r["op"] for r in records)))
from collections import Counter

print(Counter(r["confidence"] for r in records))
