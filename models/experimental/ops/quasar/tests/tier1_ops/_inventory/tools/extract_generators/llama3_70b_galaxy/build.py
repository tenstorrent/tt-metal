# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import sys
import json

sys.path.insert(0, "/tmp/claude-1211405880/s/892938608155/scratchpad/l70")
from common import *

TT = "models/demos/llama3_70b_galaxy/tt/"
TS = "models/demos/llama3_70b_galaxy/tests/"
SM = "models/common/sampling/tt_sampling.py"
CCLF = TT + "llama_ccl.py"
SCALE = 128**-0.5

# ------------------------------------------------------------------ compute configs
LOFI = WHCK("LoFi", False, False, True, True)
HIFI2 = WHCK("HiFi2", True, True, True, True)
HIFI2_FP16 = WHCK("HiFi2", False, False, True)
HIFI4 = WHCK("HiFi4", False, True, True)
SDPA_DEC_CK = WHCK("HiFi2", False, False, False)
LN_CK = WHCK("HiFi2", False, False, False)
LMH_CK = WHCK("HiFi2", False, False, True, True)


def variant(name):
    if name == "llama":
        return dict(
            name=name,
            model="llama3.3-70b-galaxy",
            skus=["wh_galaxy_perf"],
            bh=False,
            D=2048,
            FF=3584,
            FFRS=896,
            QKV=1280,
            WOK=1024,
            VOC=16384,
            eps=1e-5,
            ring=RING24,
            recv=PF_RECV,
            resid=W(rect((1, 0, 2, 7)), (32, 128)),
            ln_grid=(2, 8),
            ln_bw=4,
            ln_stats=W(rect((2, 0, 2, 0)), (32, 128)),
            attn_in_ring=W(pts(RING24), (32, 96)),
            qkv_out=W(pts(PF_RECV), (32, 64)),
            wo_in=W(pts(RING24), (32, 64)),
            wo_out=W(pts(PF_RECV), (32, 96)),
            ff_in=W(pts(RING24), (32, 96)),
            ff_out=W(pts(PF_RECV), (32, 160)),
            ff2_in=W(pts(RING24), (32, 160)),
            ff2_out=W(pts(PF_RECV), (32, 96)),
            w1_dt="BFLOAT4_B",
            w2_dt="BFLOAT8_B",
            w1_mem=W(DRAM12, (2048, 320), "DRAM"),
            w2_mem=W(DRAM12, (3584, 192), "DRAM"),
            wqkv_mem=W(DRAM12, (2048, 128), "DRAM"),
            wo_mem=W(DRAM12, (1024, 192), "DRAM"),
            pc_qkv=ring_cfg(32, 2048, 1536, untilize_out=True),
            pc_wo=ring_cfg(32, 1280, 2304),
            pc_ff13=ring_cfg(32, 2048, 3840),
            pc_ff2=ring_cfg(32, 3584, 2304),
            lm_in=W(pts(RING24), (32, 96)),
            lm_out=W(pts(PF_RECV), (32, 704)),
            lm_resh=W(pts(LM32), (32, 512)),
            pc_lm=ring_cfg(32, 2048, 16896, prefetch=False, lm_head=True),
            lm_buf_w=2048,
            links=4,
            gcb="WH global CB: 12 sender cores x 2 receivers (24-core ring), size 728*1088=792064 B",
        )
    if name == "qwen_wh":
        v = variant("llama")
        v.update(
            name=name,
            model="qwen3-32b-galaxy",
            D=1280,
            FF=3200,
            FFRS=800,
            QKV=1280,
            WOK=1024,
            VOC=19456,
            eps=1e-6,
            resid=W(rect((1, 0, 2, 4)), (32, 128)),
            ln_grid=(2, 5),
            ln_bw=4,
            ln_stats=W(rect((1, 0, 1, 0)), (32, 128)),
            attn_in_ring=W(pts(RING24), (32, 64)),
            wo_out=W(pts(PF_RECV), (32, 64)),
            ff_in=W(pts(RING24), (32, 64)),
            ff2_out=W(pts(PF_RECV), (32, 64)),
            w1_dt="BFLOAT16",
            w2_dt="BFLOAT16",
            w1_mem=W(DRAM12, (1280, 320), "DRAM"),
            w2_mem=W(DRAM12, (3200, 128), "DRAM"),
            wqkv_mem=W(DRAM12, (1280, 128), "DRAM"),
            wo_mem=W(DRAM12, (1024, 128), "DRAM"),
            pc_qkv=ring_cfg(32, 1280, 1536, untilize_out=True),
            pc_wo=ring_cfg(32, 1280, 1536),
            pc_ff13=ring_cfg(32, 1280, 3840),
            pc_ff2=ring_cfg(32, 3840, 1536),
            lm_in=W(pts(RING24), (32, 64)),
            lm_out=W(pts(PF_RECV), (32, 832)),
            lm_resh=W(pts(LM32), (32, 608)),
            pc_lm=ring_cfg(32, 1536, 19968, prefetch=False, lm_head=True),
            lm_buf_w=2432,
        )
        return v
    if name == "qwen_bh":
        v = variant("qwen_wh")
        v.update(
            name=name,
            skus=["bh_galaxy"],
            bh=True,
            ring=RING24_BH,
            recv=PF_RECV_BH,
            links=2,
            attn_in_ring=W(pts(RING24_BH), (32, 64)),
            qkv_out=W(pts(PF_RECV_BH), (32, 64)),
            wo_in=W(pts(RING24_BH), (32, 64)),
            wo_out=W(pts(PF_RECV_BH), (32, 64)),
            ff_in=W(pts(RING24_BH), (32, 64)),
            ff_out=W(pts(PF_RECV_BH), (32, 160)),
            ff2_in=W(pts(RING24_BH), (32, 160)),
            ff2_out=W(pts(PF_RECV_BH), (32, 64)),
            w1_mem=W(DRAM8, (1280, 480), "DRAM"),
            w2_mem=W(DRAM8, (3200, 192), "DRAM"),
            wqkv_mem=W(DRAM8, (1280, 192), "DRAM"),
            wo_mem=W(DRAM8, (1024, 192), "DRAM"),
            pc_qkv=ring_cfg(32, 1280, 1536, untilize_out=False, hop=(3, 8), receivers=3),
            pc_wo=ring_cfg(32, 1280, 1536, hop=(3, 8), receivers=3),
            pc_ff13=ring_cfg(32, 1280, 3840, hop=(3, 8), receivers=3),
            pc_ff2=ring_cfg(32, 3840, 1536, hop=(3, 8), receivers=3),
            gcb="BH global CB: 8 sender cores (col 0) x 3 receivers (24-core ring cols 1-3 rows 0-7), size 656*1088=713728 B",
        )
        return v


def M(v):
    return {"shape": [8, 4], "skus": v["skus"]}


def topo():
    return "Ring"


# =================================================================== DECODE
def decode(v, reached, mlp_reached, attn_reached, norm_reached, model_reached, conf_base="resolved", extra=""):
    m = M(v)
    mod = [v["model"]]
    D, QKV = v["D"], v["QKV"]
    dt_res = "BFLOAT8_B"
    c = conf_base
    bh = v["bh"]
    unfused = bh  # qwen BH prefetcher path => use_unfused_ccl
    L = v["links"]
    r_all = reached
    # ---------------- prefetcher
    weights = [
        T([1, 1, D, QKV], "BFLOAT8_B", v["wqkv_mem"]),
        T([1, 1, v["WOK"], D], "BFLOAT8_B", v["wo_mem"]),
        T([1, 1, D, v["FF"]], v["w1_dt"], v["w1_mem"]),
        T([1, 1, D, v["FF"]], v["w1_dt"], v["w1_mem"]),
        T([1, 1, v["FF"], D], v["w2_dt"], v["w2_mem"]),
    ]
    addr = lambda n: T([12 if not bh else 8, n], "UINT32", H(pts([(0, 0)]), (1, n)), "ROW_MAJOR")
    pf_notes = (
        "dram_prefetcher streams the per-layer ring-matmul weights into the global CB; "
        + v["gcb"]
        + "; last tlist entry = tensor-address table (uint32, height-sharded on the sender cores; grid/shape approximate)"
    )
    for n_t, wl, nl, rf in [(5, weights, 80 if v["name"] == "llama" else 64, model_reached)] + (
        [(3, [weights[2], weights[3], weights[4]], 1, mlp_reached), (2, weights[:2], 1, attn_reached)]
        if mlp_reached or attn_reached
        else []
    ):
        if not rf:
            continue
        rec(
            "ttnn.dram_prefetcher",
            TT + "llama_model.py:1004; " + TS + "unit_tests/test_*.py",
            rf,
            mod,
            "decode",
            m,
            [TL(*(wl + [addr(n_t * nl)]))],
            {
                "num_layers": LIT(nl),
                "global_cb": LIT("GlobalCircularBuffer"),
                **({"enable_performance_mode": LIT(False)} if n_t == 5 else {}),
            },
            [],
            "inferred",
            pf_notes,
            count="once per decode step",
        )
    # ---------------- norms (fused_rms_minimal)
    gam = T([1, 1, D // 32, 32], "BFLOAT16", DRAM, "ROW_MAJOR")
    ln = ln_cfg(v["ln_grid"], v["ln_bw"], 1, v["ln_bw"])
    stats = T([1, 1, 32, 128], "BFLOAT16", W(rect((1, 0, 1, 0)), (32, 128)))
    x_res = T([1, 1, 32, D], dt_res, v["resid"])
    cc1 = ccl(1, "Ring", 1, 3, 4)
    for outmem, resid, rf, note in [
        (v["attn_in_ring"], False, r_all, "attention_norm layer 0 (no residual) -> SHARDED_ATTN_INPUT_RING_MEMCFG"),
        (v["attn_in_ring"], True, model_reached, "attention_norm layers>0 (residual fused, in-place residual add)"),
        (v["ff_in"], True, r_all, "ff_norm: residual = h -> SHARDED_FF12_RING_MEMCFG"),
        (None, False, model_reached, "final model norm (output_mem_config None)"),
        (None, True, norm_reached, "test_llama_rms_norm: norm called with zero residual, output_mem_config None"),
    ]:
        if not rf or bh:
            continue
        kw = {
            "topology": LIT("Ring"),
            "residual_input_tensor": x_res if resid else LIT(None),
            "num_links": LIT(1),
            "epsilon": LIT(v["eps"]),
            "weight": gam,
            "stats": stats,
            "memory_config": MEM(outmem) if outmem else LIT(None),
            "use_noc1_only": LIT(False),
        }
        rec(
            "ttnn.fused_rms_minimal",
            CCLF + ":1911",
            rf,
            mod,
            "decode",
            m,
            [x_res, ln, LIT(1), LIT("mesh_device"), LIT("global_semaphore")],
            kw,
            [T([1, 1, 32, D], dt_res, outmem or v["resid"])],
            c,
            "distributed RMSNorm (pre+AG+post fused) "
            + note
            + "; residual dtype bf8 in unit tests (prepare_residual_tensor_decode) and bf16 when fed from on-device embedding (demo layer 0)"
            + extra,
            multi_device=True,
            ccl=cc1,
            count="2 per layer + 1 final",
        )
    # ---------------- attention
    qkv_in = T([1, 1, 32, D], dt_res, v["attn_in_ring"])
    qkv_o = T([1, 1, 32, QKV], "BFLOAT8_B" if unfused else "BFLOAT16", v["qkv_out"])
    rec(
        "ttnn.matmul",
        TT + "llama_attention.py:617",
        r_all,
        mod,
        "decode",
        m,
        [qkv_in, T([1, 1, D, QKV], "BFLOAT8_B", v["wqkv_mem"])],
        {
            "program_config": v["pc_qkv"],
            "memory_config": MEM(v["qkv_out"]),
            "compute_kernel_config": HIFI2,
            "global_cb": LIT("prefetcher GlobalCircularBuffer"),
            "dtype": DT(qkv_o["dtype"]),
            "sub_device_id": LIT("worker SubDeviceId(1)"),
        },
        [qkv_o],
        c,
        "prefetcher-fed QKV ring matmul (gather_in0, 24-core ring); N padded to 1536 in the ring config. "
        + v["gcb"]
        + extra,
    )
    hq = H(rect(*SCG), (32, 128))
    q = T([1, 8, 8, 128], "BFLOAT16", hq)
    k = T([1, 8, 1, 128], "BFLOAT16", hq)
    if not unfused:
        rec(
            "ttnn.experimental.llama_rs_create_heads",
            CCLF + ":1200",
            r_all,
            mod,
            "decode",
            m,
            [],
            {
                "input_tensor": qkv_o,
                "intermediate_packet_buffer": T(
                    [1, 1, 32, 2560], "BFLOAT16", W(rect((1, 0, 3, 0), (1, 1, 2, 1)), (32, 512)), "ROW_MAJOR"
                ),
                "dim": LIT(3),
                "cross_device_semaphore": LIT("global_semaphore"),
                "subdevice_id": LIT("worker"),
                "cluster_axis": LIT(1),
                "mesh_device": LIT("mesh_device"),
                "topology": LIT("Ring"),
                "num_links": LIT(L),
                "num_heads": LIT(8),
                "num_kv_heads": LIT(1),
                "memory_config": MEM(hq),
                "qkv_memory_config": MEM(hq),
                "use_noc1_only": LIT(False),
                "use_optimal_ccl_for_llama": LIT(True),
            },
            [q, k, k],
            c,
            "fused reduce-scatter over the 4 columns (K split) + create q/k/v heads; each column keeps 8 users" + extra,
            multi_device=True,
            ccl=ccl(1, "Ring", L, 3, 4),
        )
    else:
        rec(
            "ttnn.experimental.all_reduce_async",
            CCLF + ":911",
            r_all,
            mod,
            "decode",
            m,
            [qkv_o, T([8 // 8, 1, 32, 1280 // 10 * 4 * 40], "BFLOAT8_B", W(rect(*SCG_BH), (32, 512)))],
            {
                "cluster_axis": LIT(1),
                "mesh_device": LIT("mesh_device"),
                "multi_device_global_semaphore": LIT("global_semaphore"),
                "num_links": LIT(L),
                "memory_config": MEM(v["qkv_out"]),
                "dtype": DT("BFLOAT16"),
                "topology": LIT("Ring"),
                "subdevice_id": LIT("worker"),
                "use_noc1_only": LIT(False),
                "use_optimal_ccl_for_llama": LIT(True),
                "fp32_dest_acc": LIT(False),
            },
            [T([1, 1, 32, QKV], "BFLOAT16", v["qkv_out"])],
            "inferred",
            "BH unfused-CCL path: QKV partial all-reduce over columns (persistent axis-1 buffer; shape approximate)",
            multi_device=True,
            ccl=ccl(1, "Ring", L, 3, 4),
        )
        chin = W(subcores(10, False, [(5, 0, 6, 9)], (5, 0)), (32, 128))
        rec(
            "ttnn.to_memory_config",
            TT + "llama_attention.py:688",
            r_all,
            mod,
            "decode",
            m,
            [T([1, 1, 32, QKV], "BFLOAT16", v["qkv_out"]), MEM(chin)],
            {},
            [T([1, 1, 32, QKV], "BFLOAT16", chin)],
            "inferred",
            "BH unfused: reshard to 10 head-width shards off the receiver grid",
        )
        rec(
            "ttnn.experimental.nlp_create_qkv_heads_decode",
            TT + "llama_attention.py:705",
            r_all,
            mod,
            "decode",
            m,
            [T([1, 1, 32, QKV], "BFLOAT16", chin)],
            {
                "num_heads": LIT(8),
                "num_kv_heads": LIT(1),
                "memory_config": MEM(hq),
                "batch_offset": T([1, 1], "INT32", DRAM),
                "slice_size": LIT(8),
            },
            [q, k, k],
            "inferred",
            "BH unfused: batch_offset tensor [4,1] int32 sharded per column -> [1,1]",
        )
    if v["name"] != "llama":
        # qwen decode QK-norm
        if not unfused:
            iq = H(pts([(1, 0)]), (64, 128))
            for ts, nm in [(q, "q"), (k, "k")]:
                rec(
                    "ttnn.to_memory_config",
                    TT + "llama_attention.py:506",
                    r_all,
                    mod,
                    "decode",
                    m,
                    [ts, MEM(iq)],
                    {},
                    [T(ts["shape"], "BFLOAT16", iq, "ROW_MAJOR")],
                    "inferred",
                    "qwen _apply_decode_qk_norm_sharded: reshard %s heads to the single-core intermediate (reshape_intermediate_%s_mem_cfg; shard approx)"
                    % (nm, nm),
                )
            rec(
                "ttnn.view",
                TT + "llama_attention.py:513",
                r_all,
                mod,
                "decode",
                m,
                [T([1, 8, 8, 128], "BFLOAT16", iq, "ROW_MAJOR"), LIT([1, 1, 64, 128])],
                {},
                [],
                "inferred",
                "q/k heads viewed as 64 rows",
            )
            rec(
                "ttnn.to_layout",
                TT + "llama_attention.py:516",
                r_all,
                mod,
                "decode",
                m,
                [T([1, 1, 64, 128], "BFLOAT16", iq, "ROW_MAJOR"), LAY("TILE")],
                {},
                [],
                "inferred",
                "x2 (q,k)",
            )
            rec(
                "ttnn.rms_norm",
                "models/common/rmsnorm.py:220",
                r_all,
                mod,
                "decode",
                m,
                [T([1, 1, 64, 128], "BFLOAT16", W(subcores(4), (64, 32)))],
                {
                    "epsilon": LIT(1e-6),
                    "weight": T([1, 1, 4, 32], "BFLOAT16", DRAM, "ROW_MAJOR"),
                    "program_config": ln_cfg((4, 1), 1, 2, 1),
                    "memory_config": MEM(W(subcores(4), (64, 32))),
                    "compute_kernel_config": HIFI2,
                },
                [],
                "inferred",
                "qwen q_norm / k_norm sharded decode (reshape_output_*_mem_cfg width-sharded over head_dim; grid approximate)",
                count="x2 per layer",
            )
            rec(
                "ttnn.to_layout",
                TT + "llama_attention.py:536",
                r_all,
                mod,
                "decode",
                m,
                [T([1, 1, 64, 128], "BFLOAT16", iq), LAY("ROW_MAJOR")],
                {},
                [],
                "inferred",
                "back to RM, x2",
            )
        else:
            bm = B(rect((7, 0, 8, 7)), (32, 64))
            rec(
                "ttnn.to_memory_config",
                TT + "llama_attention.py:440",
                r_all,
                mod,
                "decode",
                m,
                [q, MEM(bm)],
                {},
                [],
                "inferred",
                "qwen BH unfused qk-norm: reshard heads to BLOCK_SHARDED 2 x n_heads grid at (7,0)/(9,0)",
            )
            rec(
                "ttnn.rms_norm",
                "models/common/rmsnorm.py:220",
                r_all,
                mod,
                "decode",
                m,
                [T([1, 8, 8, 128], "BFLOAT16", bm)],
                {
                    "epsilon": LIT(1e-6),
                    "weight": T([1, 1, 4, 32], "BFLOAT16", DRAM, "ROW_MAJOR"),
                    "program_config": ln_cfg((2, 8), 1, 1, 2),
                    "memory_config": MEM(bm),
                    "compute_kernel_config": HIFI2,
                },
                [],
                "inferred",
                "x2 (q 8 head-shards, k 1 head-shard -> grid 2x1)",
            )
    cosm = H(subcores(16), (8, 128))
    cos = T([1, 16, 8, 128], "BFLOAT16", cosm, "ROW_MAJOR")
    tm = T([1, 1, 512, 32], "BFLOAT16", H(subcores(16), (32, 32)))
    if not unfused:
        rec(
            "ttnn.experimental.rotary_embedding_llama_fused_qk",
            TT + "llama_attention.py:730",
            r_all,
            mod,
            "decode",
            m,
            [q, k, cos, cos, tm],
            {},
            [q, k],
            c,
            "rot mats from get_rm_rot_mats (RM, height-sharded [8,128] on 16 cores); trans mat repeated per core"
            + extra,
        )
    else:
        rec(
            "ttnn.slice",
            TT + "llama_attention.py:752",
            r_all,
            mod,
            "decode",
            m,
            [cos, LIT([0, 0, 0, 0]), LIT([1, 8, 8, 128])],
            {"memory_config": MEM(hq), "sub_core_grids": LIT(SCG_BH)},
            [],
            "inferred",
            "BH unfused rope: slice cos/sin for q and k (x4 incl. k_rot_end [1,8,1,128])",
        )
        rec(
            "ttnn.to_layout",
            TT + "llama_attention.py:780",
            r_all,
            mod,
            "decode",
            m,
            [T([1, 8, 8, 128], "BFLOAT16", hq, "ROW_MAJOR"), LAY("TILE")],
            {},
            [],
            "inferred",
            "x4",
        )
        rec(
            "ttnn.experimental.rotary_embedding_llama",
            TT + "llama_attention.py:785",
            r_all,
            mod,
            "decode",
            m,
            [q, T([1, 8, 8, 128], "BFLOAT16", hq), T([1, 8, 8, 128], "BFLOAT16", hq), tm],
            {"is_decode_mode": LIT(True)},
            [q],
            "inferred",
            "x2 (q,k)",
        )
        vm = H(rect((5, 0, 6, 3)), (32, 128))
        rec(
            "ttnn.to_memory_config",
            TT + "llama_attention.py:818",
            r_all,
            mod,
            "decode",
            m,
            [k, MEM(vm)],
            {},
            [],
            "inferred",
            "v heads reshard",
        )
    return m, mod, q, k, hq


def decode_rest(v, m, mod, q, k, hq, reached, attn_reached, model_reached, sdpa_variants, c="resolved", extra=""):
    D, L = v["D"], v["links"]
    bh = v["bh"]
    unfused = bh
    for cache_shape, paged, pt, cur, rf, note in sdpa_variants:
        kc = T(cache_shape, "BFLOAT8_B", DRAM)
        kw = {"update_idxs_tensor": cur}
        kw["page_table"] = pt if paged else LIT(None)
        rec(
            "ttnn.experimental.paged_fused_update_cache",
            TT + "llama_attention.py:824",
            rf,
            mod,
            "decode",
            m,
            [kc, k, kc, k],
            kw,
            [],
            c,
            "KV cache update; " + note + extra,
        )
        if paged:
            rec(
                "ttnn.transformer.paged_scaled_dot_product_attention_decode",
                TT + "llama_attention.py:833",
                rf,
                mod,
                "decode",
                m,
                [q, kc, kc],
                {
                    "cur_pos_tensor": cur,
                    "page_table_tensor": pt,
                    "scale": LIT(SCALE),
                    "program_config": sdpa_cfg((8, 6), 0, 0, False, subcores(48)),
                    "compute_kernel_config": SDPA_DEC_CK,
                    "memory_config": MEM(H(subcores(8), (32, 128))),
                },
                [T([1, 8, 8, 128], "BFLOAT16", H(subcores(8), (32, 128)))],
                c,
                note + extra,
            )
        else:
            rec(
                "ttnn.transformer.scaled_dot_product_attention_decode",
                TT + "llama_attention.py:844",
                rf,
                mod,
                "decode",
                m,
                [q, kc, kc],
                {
                    "cur_pos_tensor": cur,
                    "scale": LIT(SCALE),
                    "program_config": sdpa_cfg((8, 4), 256, 256, False, subcores(32)),
                    "compute_kernel_config": SDPA_DEC_CK,
                    "memory_config": MEM(H(subcores(8), (32, 128))),
                },
                [T([1, 8, 8, 128], "BFLOAT16", H(subcores(8), (32, 128)))],
                c,
                note + extra,
            )
    so = T([1, 8, 8, 128], "BFLOAT16", H(subcores(8), (32, 128)))
    cat = T([1, 1, 32, 1024], "BFLOAT16", v["wo_in"])
    if not unfused:
        rec(
            "ttnn.experimental.all_gather_concat",
            CCLF + ":1685",
            reached,
            mod,
            "decode",
            m,
            [
                so,
                T(
                    [1, 32, 32, 128],
                    "BFLOAT16",
                    H(
                        rect(
                            (1, 0, 3, 4),
                            (6, 6, 6, 7),
                            (6, 9, 6, 9),
                            (6, 0, 6, 2),
                            (6, 4, 6, 5),
                            (5, 5, 5, 7),
                            (5, 9, 5, 9),
                            (5, 0, 5, 2),
                            (5, 4, 5, 4),
                            (1, 5, 1, 5),
                        ),
                        (32, 128),
                    ),
                    "ROW_MAJOR",
                ),
                LIT(1),
            ],
            {
                "cluster_axis": LIT(1),
                "mesh_device": LIT("mesh_device"),
                "topology": LIT("Ring"),
                "multi_device_global_semaphore": LIT("global_semaphore"),
                "num_links": LIT(L),
                "num_heads": LIT(8),
                "memory_config": MEM(v["wo_in"]),
                "subdevice_id": LIT("worker"),
                "use_noc1_only": LIT(False),
            },
            [cat],
            c,
            "gather 4 columns' users (8 each) + concat heads -> [1,1,32,1024] on the WO ring input" + extra,
            multi_device=True,
            ccl=ccl(1, "Ring", L, 1, 4),
        )
    else:
        gm = H(subcores(32, True, SCG_BH), (32, 128))
        rec(
            "ttnn.experimental.all_gather_async",
            TT + "llama_attention.py:867",
            reached,
            mod,
            "decode",
            m,
            [so],
            {
                "dim": LIT(1),
                "cluster_axis": LIT(1),
                "mesh_device": LIT("mesh_device"),
                "topology": LIT("Ring"),
                "multi_device_global_semaphore": LIT(["sem", "sem"]),
                "persistent_output_tensor": LIT(None),
                "barrier_semaphore": LIT("sem"),
                "num_links": LIT(1),
                "memory_config": MEM(gm),
                "subdevice_id": LIT("worker"),
            },
            [T([1, 32, 8, 128], "BFLOAT16", gm)],
            "inferred",
            "BH unfused: gather users across columns",
            multi_device=True,
            ccl=ccl(1, "Ring", 1, 1, 4),
        )
        rec(
            "ttnn.experimental.nlp_concat_heads_decode",
            TT + "llama_attention.py:886",
            reached,
            mod,
            "decode",
            m,
            [T([1, 32, 8, 128], "BFLOAT16", gm)],
            {"num_heads": LIT(8), "sub_core_grids": LIT("gathered shard grid")},
            [T([1, 1, 32, 1024], "BFLOAT16", W(subcores(8, True, SCG_BH), (32, 128)))],
            "inferred",
            "",
        )
        rec(
            "ttnn.to_memory_config",
            TT + "llama_attention.py:906",
            reached,
            mod,
            "decode",
            m,
            [T([1, 1, 32, 1024], "BFLOAT16", W(subcores(8, True, SCG_BH), (32, 128))), MEM(v["wo_in"])],
            {},
            [cat],
            "inferred",
            "",
        )
    wo_o = T([1, 1, 32, D], "BFLOAT8_B", v["wo_out"])
    rec(
        "ttnn.matmul",
        TT + "llama_attention.py:923",
        reached,
        mod,
        "decode",
        m,
        [cat, T([1, 1, 1024, D], "BFLOAT8_B", v["wo_mem"])],
        {
            "program_config": v["pc_wo"],
            "memory_config": MEM(v["wo_out"]),
            "compute_kernel_config": HIFI2,
            "global_cb": LIT("prefetcher GlobalCircularBuffer"),
            "dtype": DT("BFLOAT8_B"),
            "sub_device_id": LIT("worker SubDeviceId(1)"),
        },
        [wo_o],
        c,
        "prefetcher-fed WO ring matmul; " + v["gcb"] + extra,
    )
    x_res = T([1, 1, 32, D], "BFLOAT8_B", v["resid"])
    buf0 = T([1, 1, 32, (1024 if v["name"] == "llama" else 1024) * 50], "BFLOAT8_B", W(rect(*SCG), (32, 1024)))
    rec(
        "ttnn.experimental.all_reduce_async",
        CCLF + ":911",
        reached,
        mod,
        "decode",
        m,
        [wo_o, buf0],
        {
            "cluster_axis": LIT(0),
            "mesh_device": LIT("mesh_device"),
            "multi_device_global_semaphore": LIT("global_semaphore"),
            "num_links": LIT(L),
            "memory_config": MEM(v["resid"]),
            "dtype": LIT(None),
            "topology": LIT("Ring"),
            "subdevice_id": LIT("worker"),
            "use_noc1_only": LIT(False),
            "use_optimal_ccl_for_llama": LIT(True),
            "fp32_dest_acc": LIT(False),
        },
        [x_res],
        c,
        "WO / FF2 output all-reduce over the 8 rows into DECODE_RESIDUAL_MEMCFG; persistent axis-0 buffer (width-sharded on sub_core_grids, 50 cores)"
        + extra,
        multi_device=True,
        ccl=ccl(0, "Ring", L, 3, 8),
        count="2 per layer (WO + FF2)",
    )
    return x_res


def mlp_decode(v, m, mod, reached, c="resolved", extra=""):
    D, FF, FFRS, L = v["D"], v["FF"], v["FFRS"], v["links"]
    bh = v["bh"]
    x = T([1, 1, 32, D], "BFLOAT8_B", v["ff_in"])
    w1 = T([1, 1, D, FF], v["w1_dt"], v["w1_mem"])
    rs_out = W(subcores(30), (32, 32))
    ck13 = LOFI if v["w1_dt"] == "BFLOAT4_B" else HIFI2
    ff_o = T([1, 1, 32, FF], "BFLOAT8_B", v["ff_out"])
    rsd = T([1, 1, 32, FFRS], "BFLOAT8_B", rs_out)
    if not bh:
        rec(
            "ttnn.experimental.llama_rs_matmul",
            CCLF + ":1107",
            reached,
            mod,
            "decode",
            m,
            [
                x,
                w1,
                T([1, 1, 32, 512 * 5], "BFLOAT8_B", W(rect((1, 1, 3, 2), (1, 3, 2, 3)), (32, 512))),
                LIT(3),
                LIT("global_semaphore"),
                LIT(1),
                LIT("mesh_device"),
                LIT(L),
                LIT("worker SubDeviceId"),
            ],
            {
                "second_weight_tensor": w1,
                "memory_config_rs": MEM(rs_out),
                "compute_kernel_config": ck13,
                "dtype": DT("BFLOAT8_B"),
                "program_config": v["pc_ff13"],
                "memory_config_mm": MEM(v["ff_out"]),
                "global_cb": LIT("prefetcher GlobalCircularBuffer"),
                "topology": LIT("Ring"),
                "use_noc1_only": LIT(False),
            },
            [ff_o, ff_o, rsd],
            c,
            "fused FF1+FF3 prefetcher ring matmul + reduce-scatter(FF1) over 4 columns; w1/w3 "
            + v["w1_dt"]
            + " (bfp4_mlp: Llama-70B accuracy AND performance both true since model name contains '70B'); "
            + v["gcb"]
            + extra,
            multi_device=True,
            ccl=ccl(1, "Ring", L, 3, 4),
        )
        rec(
            "ttnn.experimental.llama_reduce_scatter",
            CCLF + ":1342",
            reached,
            mod,
            "decode",
            m,
            [
                ff_o,
                T([1, 1, 32, 512 * 5], "BFLOAT8_B", W(rect((1, 1, 3, 2), (1, 3, 2, 3)), (32, 512))),
                LIT(3),
                LIT("global_semaphore"),
                LIT("worker SubDeviceId"),
            ],
            {
                "cluster_axis": LIT(1),
                "mesh_device": LIT("mesh_device"),
                "num_links": LIT(L),
                "memory_config": MEM(rs_out),
                "topology": LIT("Ring"),
                "use_noc1_only": LIT(False),
            },
            [rsd],
            c,
            "FF3 reduce-scatter (persistent interim buffer REDUCE_SCATTER_INTERIM_MEMCFG)" + extra,
            multi_device=True,
            ccl=ccl(1, "Ring", L, 3, 4),
        )
    else:
        for nm in ("w1", "w3"):
            rec(
                "ttnn.linear",
                TT + "llama_mlp.py:150",
                reached,
                mod,
                "decode",
                m,
                [x, w1],
                {
                    "program_config": v["pc_ff13"],
                    "memory_config": MEM(v["ff_out"]),
                    "compute_kernel_config": ck13,
                    "dtype": DT("BFLOAT8_B"),
                    "global_cb": LIT("prefetcher GlobalCircularBuffer"),
                    "sub_device_id": LIT("worker"),
                },
                [ff_o],
                "inferred",
                "BH prefetcher unfused-CCL path: separate %s ring matmul; %s" % (nm, v["gcb"]),
                count="x2 (w1,w3)",
            )
        rec(
            "ttnn.to_memory_config",
            TT + "llama_mlp.py:174",
            reached,
            mod,
            "decode",
            m,
            [ff_o, MEM(DRAM)],
            {},
            [T([1, 1, 32, FF], "BFLOAT8_B", DRAM)],
            "inferred",
            "x2",
        )
        rec(
            "ttnn.experimental.reduce_scatter_minimal_async",
            CCLF + ":1310",
            reached,
            mod,
            "decode",
            m,
            [T([1, 1, 32, FF], "BFLOAT8_B", DRAM)],
            {
                "dim": LIT(3),
                "multi_device_global_semaphore": LIT(["s", "s", "s"]),
                "barrier_semaphore": LIT("s"),
                "num_links": LIT(L),
                "memory_config": MEM(rs_out),
                "topology": LIT("Ring"),
                "subdevice_id": LIT("worker"),
                "cluster_axis": LIT(1),
            },
            [rsd],
            "inferred",
            "x2 (FF1, FF3)",
            multi_device=True,
            ccl=ccl(1, "Ring", L, 3, 4),
        )
    rec(
        "ttnn.multiply",
        TT + "llama_mlp.py:245",
        reached,
        mod,
        "decode",
        m,
        [rsd, rsd],
        {"input_tensor_a_activations": ACTS("silu"), "dtype": DT("BFLOAT8_B"), "memory_config": MEM(rs_out)},
        [rsd],
        c,
        "silu(w1)*w3 on the reduce-scattered width" + extra,
    )
    ff2 = T([1, 1, 32, FF], "BFLOAT8_B", v["ff2_in"])
    rec(
        "ttnn.experimental.all_gather_async",
        CCLF + ":1488",
        reached,
        mod,
        "decode",
        m,
        [rsd, LIT(3)],
        {
            "cluster_axis": LIT(1),
            "mesh_device": LIT("mesh_device"),
            "topology": LIT("Ring"),
            "multi_device_global_semaphore": LIT(["sem", "sem"]),
            "persistent_output_tensor": ff2,
            "barrier_semaphore": LIT(None),
            "num_links": LIT(L),
            "memory_config": MEM(v["ff2_in"]),
            "subdevice_id": LIT("worker"),
            "use_optimal_ccl_for_llama": LIT(True),
        },
        [ff2],
        c,
        "gather FF2 input over 4 columns into persistent BINARY_MUL buffer" + extra,
        multi_device=True,
        ccl=ccl(1, "Ring", L, 3, 4),
    )
    w2o = T([1, 1, 32, D], "BFLOAT8_B", v["ff2_out"])
    rec(
        "ttnn.linear",
        TT + "llama_mlp.py:277",
        reached,
        mod,
        "decode",
        m,
        [ff2, T([1, 1, FF, D], v["w2_dt"], v["w2_mem"])],
        {
            "compute_kernel_config": HIFI2,
            "dtype": DT("BFLOAT8_B"),
            "program_config": v["pc_ff2"],
            "memory_config": MEM(v["ff2_out"]),
            "core_grid": LIT(None),
            "global_cb": LIT("prefetcher GlobalCircularBuffer"),
            "sub_device_id": LIT("worker SubDeviceId(1)"),
        },
        [w2o],
        c,
        "prefetcher-fed FF2 ring matmul; " + v["gcb"] + extra,
    )
    return w2o


# =================================================================== LM head / sampling / embedding (decode)
def lm_head_decode(v, m, mod, reached, c="resolved"):
    D, V = v["D"], v["VOC"]
    x = T([1, 1, 32, D], "BFLOAT8_B", v["resid"])
    xi = T([1, 1, 32, D], "BFLOAT8_B", v["lm_in"])
    npad = v["pc_lm"]["fields"]["per_core_N"] * 24 * 32
    rec(
        "ttnn.to_memory_config",
        TT + "lm_head.py:150",
        reached,
        mod,
        "decode",
        m,
        [x, MEM(v["lm_in"])],
        {},
        [xi],
        c,
        "final-norm output -> SHARDED_LM_HEAD_INPUT_32_RING_MEMCFG",
    )
    o = T([1, 1, 32, V], "BFLOAT8_B", v["lm_out"])
    rec(
        "ttnn.linear",
        TT + "lm_head.py:160",
        reached,
        mod,
        "decode",
        m,
        [xi, T([1, 1, D, V], "BFLOAT8_B", W(DRAM12, (D, npad // 12), "DRAM"))],
        {
            "compute_kernel_config": LMH_CK,
            "program_config": v["pc_lm"],
            "memory_config": MEM(v["lm_out"]),
            "dtype": DT("BFLOAT8_B"),
            "sub_device_id": LIT("worker SubDeviceId(1)"),
        },
        [o],
        "inferred",
        "LM head ring matmul (gather_in0, NOT prefetcher-fed: no global_cb); weight DRAM width-sharded via "
        "create_dram_sharded_mem_config_lm_head (padded N %d; DRAM shard width approximate); per-device vocab %d"
        % (npad, V),
    )
    r = T([1, 1, 32, V], "BFLOAT8_B", v["lm_resh"])
    rec(
        "ttnn.to_memory_config",
        TT + "lm_head.py:172",
        reached,
        mod,
        "decode",
        m,
        [o, MEM(v["lm_resh"])],
        {},
        [r],
        c,
        "LM_HEAD_OUT_RING_RESHARD_MEMCFG (32 cores)",
    )
    rec(
        "ttnn.experimental.all_reduce_async",
        CCLF + ":911",
        reached,
        mod,
        "decode",
        m,
        [r, T([1, 1, 32, v["lm_buf_w"] * 50], "BFLOAT8_B", W(rect(*SCG), (32, v["lm_buf_w"])))],
        {
            "cluster_axis": LIT(1),
            "mesh_device": LIT("mesh_device"),
            "multi_device_global_semaphore": LIT("global_semaphore"),
            "num_links": LIT(v["links"]),
            "memory_config": MEM(v["lm_resh"]),
            "topology": LIT("Ring"),
            "subdevice_id": LIT("worker"),
            "use_noc1_only": LIT(False),
            "use_optimal_ccl_for_llama": LIT(True),
            "fp32_dest_acc": LIT(True),
        },
        [r],
        c,
        "LM head K-reduction over 4 columns; persistent lm_head buffer moved DRAM->width-sharded on sub_core_grids at setup",
        multi_device=True,
        ccl=ccl(1, "Ring", v["links"], 3, 4),
    )
    rec(
        "ttnn.sharded_to_interleaved",
        TT + "lm_head.py:190",
        reached,
        mod,
        "decode",
        m,
        [r, MEM(DRAM)],
        {},
        [T([1, 1, 32, V], "BFLOAT8_B", DRAM)],
        c,
        "",
    )
    rec(
        "ttnn.to_memory_config",
        TT + "llama_model.py:setup_lm_head",
        reached,
        mod,
        "setup",
        m,
        [T([1, 1, 32, v["lm_buf_w"] * 50], "BFLOAT8_B", DRAM), MEM(W(rect(*SCG), (32, v["lm_buf_w"])))],
        {},
        [],
        "inferred",
        "persistent lm_head all-reduce buffer to L1 width-sharded (once)",
    )
    return T([1, 1, 32, V], "BFLOAT8_B", DRAM)


def sampling_full(v, m, mod, reached, c="inferred"):
    V = v["VOC"]
    K = 32
    G = K * 8
    lg = T([1, 1, 32, V], "BFLOAT8_B", DRAM)
    lb = T([1, 1, 32, V], "BFLOAT16", DRAM)
    src = SM
    rec(
        "ttnn.typecast",
        src + ":typecast",
        reached,
        mod,
        "decode",
        m,
        [lg, DT("BFLOAT16")],
        {"sub_core_grids": LIT(SCG)},
        [lb],
        c,
        "TTSampling (models/common/sampling, shared with tt-transformers clusters): logits bf8->bf16",
    )
    rec(
        "ttnn.add",
        src + ":vocab_mask",
        reached,
        mod,
        "decode",
        m,
        [lb, T([1, 1, 32, V], "BFLOAT16", DRAM)],
        {},
        [lb],
        c,
        "add invalid-vocab (padding) mask",
    )
    vals = T([1, 1, 32, K], "BFLOAT16", DRAM)
    idx = T([1, 1, 32, K], "UINT16", DRAM)
    rec(
        "ttnn.topk",
        src + ":topk",
        reached,
        mod,
        "decode",
        m,
        [lb],
        {"k": LIT(K), "dim": LIT(-1), "sub_core_grids": LIT([[1, 0, 3, 9]]), "sorted": LIT(True), "stable": LIT(False)},
        [vals, idx],
        c,
        "per-device local top-32 (k=32 max_top_k)",
    )
    gv = T([1, 1, 32, G], "BFLOAT16", DRAM)
    gi = T([1, 1, 32, G], "UINT16", DRAM)
    for t, g, nm in [(vals, gv, "values"), (idx, gi, "indices")]:
        rec(
            "ttnn.experimental.all_gather_async",
            src + ":all_gather",
            reached,
            mod,
            "decode",
            m,
            [t],
            {
                "dim": LIT(3),
                "cluster_axis": LIT(0),
                "mesh_device": LIT("mesh_device"),
                "topology": LIT("Ring"),
                "multi_device_global_semaphore": LIT(["sem", "sem"]),
                "persistent_output_tensor": g,
                "num_links": LIT(1),
                "memory_config": MEM(DRAM),
                "subdevice_id": LIT("worker"),
            },
            [g],
            c,
            "gather top-k %s across the 8 rows (vocab split) into persistent SAMPLING buffer" % nm,
            multi_device=True,
            ccl=ccl(0, "Ring", 1, 3, 8),
        )
    sm = W(subcores(8, False), (32, 32))
    rec(
        "ttnn.to_memory_config",
        src + ":reshard",
        reached,
        mod,
        "decode",
        m,
        [gv, MEM(sm)],
        {"dtype": DT("BFLOAT16")},
        [T([1, 1, 32, G], "BFLOAT16", sm)],
        c,
        "DECODE_SAMPLING_INPUT_MEMCFG",
    )
    rec(
        "ttnn.to_memory_config",
        src + ":reshard",
        reached,
        mod,
        "decode",
        m,
        [T([1, 1, 32, G], "BFLOAT16", sm), MEM(DRAM)],
        {},
        [gv],
        c,
        "",
    )
    gi32 = T([1, 1, 32, G], "INT32", DRAM)
    rec("ttnn.typecast", src + ":idx", reached, mod, "decode", m, [gi, DT("INT32")], {}, [gi32], c, "")
    rec(
        "ttnn.to_memory_config",
        src + ":idx",
        reached,
        mod,
        "decode",
        m,
        [gi32, MEM(sm)],
        {},
        [T([1, 1, 32, G], "INT32", sm)],
        c,
        "",
    )
    rec(
        "ttnn.add",
        src + ":idx_offset",
        reached,
        mod,
        "decode",
        m,
        [T([1, 1, 32, G], "INT32", sm), T([1, 1, 32, G], "INT32", sm)],
        {"dtype": DT("UINT32"), "memory_config": MEM(sm)},
        [T([1, 1, 32, G], "UINT32", sm)],
        c,
        "add per-row vocab offsets (row_id * vocab_per_device) to gathered local indices",
    )
    rec(
        "ttnn.to_memory_config",
        src + ":idx",
        reached,
        mod,
        "decode",
        m,
        [T([1, 1, 32, G], "UINT32", sm), MEM(DRAM)],
        {},
        [T([1, 1, 32, G], "UINT32", DRAM)],
        c,
        "",
    )
    rec(
        "ttnn.untilize",
        src + ":idx",
        reached,
        mod,
        "decode",
        m,
        [T([1, 1, 32, G], "UINT32", DRAM)],
        {"use_multicore": LIT(True), "sub_core_grids": LIT(SCG)},
        [T([1, 1, 32, G], "UINT32", DRAM, "ROW_MAJOR")],
        c,
        "",
    )
    # tie-break (greedy determinism) chain
    one = T([1, 1, 32, 1], "BFLOAT16", DRAM)
    tb = "greedy tie-break chain (lowest global index among equal max values); scalars as python floats"
    rec(
        "ttnn.max",
        src + ":tiebreak",
        reached,
        mod,
        "decode",
        m,
        [gv],
        {"dim": LIT(3), "keepdim": LIT(True)},
        [one],
        c,
        tb,
    )
    rec("ttnn.eq", src + ":tiebreak", reached, mod, "decode", m, [gv, one], {}, [gv], c, tb)
    rec("ttnn.lt", src + ":tiebreak", reached, mod, "decode", m, [gv, one], {}, [gv], c, tb)
    rec("ttnn.abs", src + ":tiebreak", reached, mod, "decode", m, [gv], {}, [gv], c, tb)
    rec("ttnn.multiply", src + ":tiebreak", reached, mod, "decode", m, [gv, LIT(2.0**-6)], {}, [gv], c, tb)
    rec("ttnn.add", src + ":tiebreak", reached, mod, "decode", m, [gv, LIT(1e-30)], {}, [gv], c, tb)
    rec(
        "ttnn.typecast",
        src + ":tiebreak",
        reached,
        mod,
        "decode",
        m,
        [T([1, 1, 32, G], "UINT32", DRAM), DT("INT32")],
        {},
        [gi32],
        c,
        tb,
    )
    rec("ttnn.multiply", src + ":tiebreak", reached, mod, "decode", m, [gv, LIT(float(2**24))], {}, [gv], c, tb)
    rec("ttnn.typecast", src + ":tiebreak", reached, mod, "decode", m, [gv, DT("INT32")], {}, [gi32], c, tb)
    rec("ttnn.add", src + ":tiebreak", reached, mod, "decode", m, [gi32, gi32], {}, [gi32], c, tb)
    rec(
        "ttnn.min",
        src + ":tiebreak",
        reached,
        mod,
        "decode",
        m,
        [gi32],
        {"dim": LIT(3), "keepdim": LIT(True)},
        [T([1, 1, 32, 1], "INT32", DRAM)],
        c,
        tb,
    )
    rec(
        "ttnn.eq",
        src + ":tiebreak",
        reached,
        mod,
        "decode",
        m,
        [gi32, T([1, 1, 32, 1], "INT32", DRAM)],
        {},
        [gi32],
        c,
        tb,
    )
    rec("ttnn.typecast", src + ":tiebreak", reached, mod, "decode", m, [gi32, DT("BFLOAT16")], {}, [gv], c, tb)
    rec("ttnn.multiply", src + ":tiebreak", reached, mod, "decode", m, [gv, gv], {}, [gv], c, tb, count="x2")
    rec(
        "ttnn.multiply",
        src + ":tiebreak",
        reached,
        mod,
        "decode",
        m,
        [gv, one],
        {},
        [gv],
        c,
        tb + " (greedy column mask)",
    )
    rec("ttnn.add", src + ":tiebreak", reached, mod, "decode", m, [gv, gv], {}, [gv], c, tb + " (boost winners)")
    u32 = T([32], "UINT32", DRAM, "ROW_MAJOR")
    rec(
        "ttnn.manual_seed",
        src + ":seed",
        reached,
        mod,
        "decode",
        m,
        [],
        {"seeds": u32, "user_ids": u32, "sub_core_grids": LIT(subcores(32))},
        [],
        c,
        "",
    )
    rec(
        "ttnn.sampling",
        src + ":sampling",
        reached,
        mod,
        "decode",
        m,
        [gv, T([1, 1, 32, G], "UINT32", DRAM, "ROW_MAJOR")],
        {
            "k": u32,
            "p": T([32], "BFLOAT16", DRAM, "ROW_MAJOR"),
            "temp": T([32], "BFLOAT16", DRAM, "ROW_MAJOR"),
            "sub_core_grids": LIT(SCG),
        },
        [T([1, 1, 1, 32], "UINT32", DRAM, "ROW_MAJOR")],
        c,
        "top-k/top-p sampling kernel (greedy k=1)",
    )


def sampling_force_argmax(v, m, mod, reached):
    V = v["VOC"]
    lg = T([1, 1, 32, V], "BFLOAT8_B", DRAM)
    lb = T([1, 1, 32, V], "BFLOAT16", DRAM)
    rec(
        "ttnn.typecast",
        SM + ":typecast",
        reached,
        mod,
        "decode",
        m,
        [lg, DT("BFLOAT16")],
        {"sub_core_grids": LIT(SCG_BH)},
        [lb],
        "inferred",
        "BH force-argmax path",
    )
    rec(
        "ttnn.add",
        SM + ":vocab_mask",
        reached,
        mod,
        "decode",
        m,
        [lb, T([1, 1, 32, V], "BFLOAT16", DRAM)],
        {},
        [lb],
        "inferred",
        "",
    )
    full = T([1, 1, 32, V * 8], "BFLOAT16", DRAM)
    rec(
        "ttnn.experimental.all_gather_async",
        SM + ":force_argmax",
        reached,
        mod,
        "decode",
        m,
        [lb],
        {
            "dim": LIT(3),
            "cluster_axis": LIT(0),
            "mesh_device": LIT("mesh_device"),
            "topology": LIT("Ring"),
            "multi_device_global_semaphore": LIT(["sem", "sem"]),
            "num_links": LIT(2),
            "memory_config": MEM(DRAM),
            "chunks_per_sync": LIT(10),
            "num_workers_per_link": LIT(1),
            "num_buffers_per_channel": LIT(2),
        },
        [full],
        "inferred",
        "SAMPLING_AG_CONFIG allow_force_argmax=is_blackhole: greedy -> gather full vocab across rows",
        multi_device=True,
        ccl=ccl(0, "Ring", 2, 3, 8),
    )
    rec(
        "ttnn.untilize",
        SM + ":force_argmax",
        reached,
        mod,
        "decode",
        m,
        [full],
        {"sub_core_grids": LIT(SCG_BH)},
        [T([1, 1, 32, V * 8], "BFLOAT16", DRAM, "ROW_MAJOR")],
        "inferred",
        "",
    )
    rec(
        "ttnn.argmax",
        SM + ":force_argmax",
        reached,
        mod,
        "decode",
        m,
        [T([1, 1, 32, V * 8], "BFLOAT16", DRAM, "ROW_MAJOR")],
        {"dim": LIT(-1), "keepdim": LIT(False), "sub_core_grids": LIT(SCG_BH)},
        [T([1, 1, 32], "UINT32", DRAM, "ROW_MAJOR")],
        "inferred",
        "",
    )


def decode_io(v, m, mod, demo_reached, model_reached, attn_reached):
    D = v["D"]
    scg = SCG_BH if v["bh"] else SCG
    tok = T([1, 1, 1, 32], "UINT32", DRAM, "ROW_MAJOR")
    emb_w = T([v["VOC"] * 8, D], "BFLOAT16", DRAM, "ROW_MAJOR")
    rec(
        "ttnn.reshape",
        TT + "generator.py:ttnn_decode_forward",
        demo_reached + model_reached,
        mod,
        "decode",
        m,
        [tok, LIT([1, 1, 1, 32])],
        {},
        [tok],
        "inferred",
        "",
    )
    rec(
        "ttnn.embedding",
        TT + "llama_embedding.py:40",
        demo_reached + model_reached,
        mod,
        "decode",
        m,
        [tok, emb_w],
        {"dtype": DT("BFLOAT16"), "layout": LAY("TILE"), "memory_config": MEM(v["resid"])},
        [T([1, 1, 32, D], "BFLOAT16", v["resid"])],
        "inferred",
        "token embedding straight into DECODE_RESIDUAL_MEMCFG; weight column-split (dim/4)",
    )
    rec(
        "ttnn.reshape",
        TT + "llama_model.py:embd",
        demo_reached + model_reached,
        mod,
        "decode",
        m,
        [T([1, 1, 32, D], "BFLOAT16", v["resid"]), LIT([1, 1, 32, D])],
        {},
        [],
        "inferred",
        "",
    )
    rid = T([16, 8], "UINT32", DRAM, "ROW_MAJOR")
    cm = H(subcores(16, True, scg), (8, 128))
    rec(
        "ttnn.embedding",
        TT + "llama_rope.py:get_rm_rot_mats",
        demo_reached + model_reached + attn_reached,
        mod,
        "decode",
        m,
        [rid, T([1, 1, 4096 if v["name"] == "llama" else 4096, 128], "BFLOAT16", DRAM, "ROW_MAJOR")],
        {"layout": LAY("ROW_MAJOR"), "memory_config": MEM(cm)},
        [T([16, 8, 128], "BFLOAT16", cm, "ROW_MAJOR")],
        "inferred",
        "cos and sin lookup (x2); cos/sin table rows = max_seq_len of the run (256..4096; approximate)",
        count="x2 per step",
    )
    rec(
        "ttnn.unsqueeze_to_4D",
        TT + "llama_rope.py:get_rm_rot_mats",
        demo_reached + model_reached + attn_reached,
        mod,
        "decode",
        m,
        [T([16, 8, 128], "BFLOAT16", cm, "ROW_MAJOR")],
        {},
        [T([1, 16, 8, 128], "BFLOAT16", cm, "ROW_MAJOR")],
        "inferred",
        "x2",
    )
    cur = T([32], "INT32", DRAM, "ROW_MAJOR")
    rec(
        "ttnn.plus_one",
        TT + "generator.py:ttnn_decode_forward",
        demo_reached,
        mod,
        "decode",
        m,
        [cur],
        {"sub_core_grids": LIT(rect((1, 0, 1, 0)))},
        [],
        "inferred",
        "advance cur_pos (non-sharded current_pos)",
    )
    rec(
        "ttnn.plus_one",
        TT + "generator.py:ttnn_decode_forward",
        demo_reached + model_reached,
        mod,
        "decode",
        m,
        [rid],
        {"sub_core_grids": LIT(rect((1, 0, 1, 0)))},
        [],
        "inferred",
        "advance rope index tensor",
    )
    if attn_reached:
        curs = T([32], "INT32", H(rect(*scg), (1, 32)), "ROW_MAJOR")
        rec(
            "ttnn.plus_one",
            TS + "unit_tests/test_llama_attention.py",
            attn_reached,
            mod,
            "decode",
            m,
            [curs],
            {"sub_core_grids": LIT(scg), "skip_negative_entries": LIT(True)},
            [],
            "resolved",
            "unit test advances sharded cur_pos",
        )


# =================================================================== PREFILL
def ccl_prefill_rs(v, x_shape, dim_w, axis, ring, use_pf, reached, mod, m, key, S, c):
    out = list(x_shape)
    out[-1] = dim_w // ring
    xi = T(x_shape, "BFLOAT8_B", DRAM)
    o = T(out, "BFLOAT8_B", DRAM)
    if use_pf:
        rec(
            "ttnn.experimental.reduce_scatter_minimal_async",
            CCLF + ":line_reduce_scatter",
            reached,
            mod,
            "prefill",
            m,
            [xi],
            {
                "persistent_output_buffers": LIT(None),
                "dim": LIT(3),
                "multi_device_global_semaphore": LIT(["s", "s", "s"]),
                "barrier_semaphore": LIT("s"),
                "num_links": LIT(4),
                "memory_config": MEM(DRAM),
                "topology": LIT("Ring"),
                "subdevice_id": LIT("worker"),
                "cluster_axis": LIT(axis),
                "num_workers_per_link": LIT(4 if S > 128 else 1),
            },
            [o],
            c,
            "prefill RS (%s) with use_prefetcher=True (demo path, persistent buffers per seq_len)" % key,
            multi_device=True,
            ccl=ccl(axis, "Ring", 4, 3, ring),
        )
    else:
        rec(
            "ttnn.reduce_scatter",
            CCLF + ":line_reduce_scatter",
            reached,
            mod,
            "prefill",
            m,
            [xi, LIT(3)],
            {
                "cluster_axis": LIT(axis),
                "subdevice_id": LIT("worker"),
                "memory_config": MEM(DRAM),
                "num_links": LIT(4),
                "topology": LIT("Ring"),
                "num_workers_per_link": LIT(1),
            },
            [o],
            c,
            "prefill RS (%s) with use_prefetcher=False (unit tests)" % key,
            multi_device=True,
            ccl=ccl(axis, "Ring", 4, 3, ring),
        )
    return out


def ccl_prefill_ag(x_shape, dim, axis, ring, reached, mod, m, key, c, dtype="BFLOAT8_B"):
    out = list(x_shape)
    out[dim] *= ring
    rec(
        "ttnn.experimental.all_gather_async",
        CCLF + ":ring_all_gather",
        reached,
        mod,
        "prefill",
        m,
        [T(x_shape, dtype, DRAM)],
        {
            "dim": LIT(dim),
            "cluster_axis": LIT(axis),
            "mesh_device": LIT("mesh_device"),
            "topology": LIT("Ring"),
            "multi_device_global_semaphore": LIT(["sem", "sem"]),
            "persistent_output_tensor": T(out, dtype, DRAM),
            "num_links": LIT(4),
            "memory_config": MEM(DRAM),
            "subdevice_id": LIT("worker"),
        },
        [T(out, dtype, DRAM)],
        c,
        "prefill ring all-gather (%s; persistent output buffer)" % key,
        multi_device=True,
        ccl=ccl(axis, "Ring", 4, dim, ring),
    )
    return out


def allreduce_gather_reduce(x_shape, axis, ring, reached, mod, m, key, c):
    g = ccl_prefill_ag(x_shape, 0, axis, ring, reached, mod, m, key, c)
    rec(
        "ttnn.experimental.fast_reduce_nc",
        CCLF + ":line_all_reduce",
        reached,
        mod,
        "prefill",
        m,
        [T(g, "BFLOAT8_B", DRAM)],
        {"dims": LIT([0]), "output": LIT(None), "compute_kernel_config": LIT(None), "memory_config": MEM(DRAM)},
        [T(x_shape, "BFLOAT8_B", DRAM)],
        c,
        "all-reduce = gather on dim 0 + reduce (%s)" % key,
    )


def prefill_layer(v, S, use_pf, reached, mod, m, c="resolved", demo=False):
    D, FF, QKVw = v["D"], v["FF"], v["QKV"]
    llama = v["name"] == "llama"
    x = [1, 1, S, D]
    xt = T(x, "BFLOAT8_B", DRAM)
    tag = " [S=%d, use_prefetcher=%s]" % (S, use_pf)
    # --- distributed norm (x2: attn + ff) ---
    st = [1, 1, S, 32]
    rec(
        "ttnn.rms_norm_pre_all_gather",
        TT + "distributed_norm.py:tt_distributed_rmsnorm",
        reached,
        mod,
        "prefill",
        m,
        [xt],
        {"compute_kernel_config": LN_CK, "dtype": DT("BFLOAT16"), "use_2d_core_grid": LIT(False)},
        [T(st, "BFLOAT16", DRAM)],
        c,
        "distributed RMSNorm stats (x2 per layer)" + tag,
    )
    g = ccl_prefill_ag(st, 3, 1, 4, reached, mod, m, "LAYERNORM stats", c, "BFLOAT16")
    rec(
        "ttnn.rms_norm_post_all_gather",
        TT + "distributed_norm.py:tt_distributed_rmsnorm",
        reached,
        mod,
        "prefill",
        m,
        [xt, T(g, "BFLOAT16", DRAM)],
        {
            "epsilon": LIT(v["eps"]),
            "weight": T([1, 1, D // 32, 32], "BFLOAT16", DRAM, "ROW_MAJOR"),
            "compute_kernel_config": LN_CK,
            "dtype": DT("BFLOAT8_B"),
        },
        [xt],
        c,
        "x2 per layer" + tag,
    )
    # --- QKV ---
    xs = x if S <= 2048 else [1, S // 2048, 2048, D]
    if S > 2048:
        rec(
            "ttnn.reshape",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [xt, LIT(xs)],
            {},
            [T(xs, "BFLOAT8_B", DRAM)],
            c,
            "",
        )
    if llama:
        pcq = (
            (
                mm1d_cfg(S, D, QKVw, (4, 10), 8)
                if S == 128
                else mm2d_cfg((7, 10), 8, 1, 2, min(S // 32 // 8, 8), 6, S <= 2048)
            )
            if use_pf
            else None
        )
        pcw = (
            mm1d_cfg(S, 1024, D, (7, 10), 8)
            if S == 128
            else mm2d_cfg((7, 10), 8, 1, 2, 4 if S >= 1024 else S // 256, 10, S <= 1024)
        )
        pc13 = mm1d_cfg(S, D, FF, (7, 4), 4) if S == 128 else mm2d_cfg((7, 10), 8, 1, 4, S // 256, 16, True)
        pc2 = mm1d_cfg(S, FF, D, (7, 10), 2) if S == 128 else mm2d_cfg((7, 10), 8, 1, 2, S // 256, 10, True)
    else:
        pcq = (
            (mm1d_cfg(S, 1280, 1280, (4, 10), 8) if S == 128 else EXPR("XQKV_PREFILL_PROGCFG(%d)" % S))
            if use_pf
            else None
        )
        pcw = mm1d_cfg(S, 1024, 1280, (7, 10), 8) if S == 128 else EXPR("WO_PREFILL_PROGCFG(%d)" % S)
        pc13 = mm1d_cfg(S, D, FF, (7, 4), 4) if S == 128 else EXPR("PREFILL_MLP_W1_W3_PRG_CONFIG(%d)" % S)
        pc2 = mm1d_cfg(128, 3200, 1280, (7, 10), 2) if S == 128 else EXPR("PREFILL_MLP_W2_PRG_CONFIG(%d)" % S)
    kw = {"dtype": DT("BFLOAT8_B"), "memory_config": MEM(DRAM), "compute_kernel_config": HIFI2}
    if pcq is not None:
        kw["program_config"] = pcq
    qo = xs[:-1] + [QKVw]
    rec(
        "ttnn.linear",
        TT + "llama_attention.py:forward_prefill",
        reached,
        mod,
        "prefill",
        m,
        [T(xs, "BFLOAT8_B", DRAM), T([1, 1, D, QKVw], "BFLOAT8_B", DRAM)],
        kw,
        [T(qo, "BFLOAT8_B", DRAM)],
        c if (llama or S == 128) else "inferred",
        "prefill QKV (interleaved wqkv); program_config only passed when use_prefetcher" + tag,
    )
    if S > 2048:
        rec(
            "ttnn.reshape",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(qo, "BFLOAT8_B", DRAM), LIT([1, 1, S, QKVw])],
            {},
            [],
            c,
            "",
        )
    qkv = [1, 1, S, QKVw]
    if not llama and use_pf:
        pass
    rsq = ccl_prefill_rs(v, qkv, QKVw, 1, 4, use_pf, reached, mod, m, "QKV", S, c)
    ccl_prefill_ag(rsq, 3, 1, 4, reached, mod, m, "QKV", c)
    q8 = T([1, 8, S, 128], "BFLOAT8_B", DRAM)
    k8 = T([1, 1, S, 128], "BFLOAT8_B", DRAM)
    rec(
        "ttnn.experimental.nlp_create_qkv_heads",
        TT + "llama_attention.py:forward_prefill",
        reached,
        mod,
        "prefill",
        m,
        [T(qkv, "BFLOAT8_B", DRAM)],
        {"num_heads": LIT(8), "num_kv_heads": LIT(1), "transpose_k_heads": LIT(False), "memory_config": MEM(DRAM)},
        [q8, k8, k8],
        c,
        tag,
    )
    if not llama:
        for t in (q8, k8):
            rec(
                "ttnn.rms_norm",
                "models/common/rmsnorm.py:forward",
                reached,
                mod,
                "prefill",
                m,
                [t],
                {
                    "epsilon": LIT(1e-6),
                    "weight": T([1, 1, 4, 32], "BFLOAT16", DRAM, "ROW_MAJOR"),
                    "compute_kernel_config": HIFI2,
                },
                [t],
                "inferred",
                "Qwen3 per-head q_norm / k_norm (prefill)" + tag,
            )
    q16 = T([1, 8, S, 128], "BFLOAT16", DRAM)
    k16 = T([1, 1, S, 128], "BFLOAT16", DRAM)
    cs = T([1, 1, S, 128], "BFLOAT16", DRAM)
    tmat = T([1, 1, 32, 32], "BFLOAT16", DRAM)
    for a, b in ((q8, q16), (k8, k16)):
        rec(
            "ttnn.typecast",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [a, DT("BFLOAT16")],
            {},
            [b],
            c,
            tag,
        )
        rec(
            "ttnn.experimental.rotary_embedding_llama",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [b, cs, cs, tmat],
            {"is_decode_mode": LIT(False)},
            [b],
            "inferred",
            "prefill RoPE; cos/sin assumed sliced to seq_len [1,1,S,128]" + tag,
        )
    rec(
        "ttnn.typecast",
        TT + "llama_attention.py:forward_prefill",
        reached,
        mod,
        "prefill",
        m,
        [k16, DT("BFLOAT8_B")],
        {},
        [k8],
        c,
        "k and v" + tag,
    )
    nblk = 4096 if not demo else 2048
    kc = T([nblk, 1, 64, 128], "BFLOAT8_B", DRAM)
    pt = T([1, nblk // 32 if not demo else 64], "INT32", DRAM, "ROW_MAJOR")
    rec(
        "ttnn.experimental.paged_fill_cache",
        TT + "llama_attention.py:forward_prefill",
        reached,
        mod,
        "prefill",
        m,
        [kc, k8, pt],
        {"batch_idx": LIT(0)},
        [],
        "inferred",
        "x2 (k, v); page_table width depends on blocks/user (approximate)" + tag,
    )
    rec(
        "ttnn.typecast",
        TT + "llama_attention.py:forward_prefill",
        reached,
        mod,
        "prefill",
        m,
        [q16, DT("BFLOAT8_B")],
        {},
        [q8],
        c,
        tag,
    )
    if S <= 1024:
        qc = 64 if S < 2048 else 256
        rec(
            "ttnn.transformer.scaled_dot_product_attention",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [q8, k8, k8],
            {
                "is_causal": LIT(True),
                "scale": LIT(SCALE),
                "compute_kernel_config": HIFI4,
                "program_config": sdpa_cfg((7, 10), qc, qc, False),
            },
            [q8],
            "inferred",
            "SDPA_PROGCFG grid assumed (7,10)" + tag,
        )
        so = [1, 8, S, 128]
    else:
        so = [1, 8, S // 4, 128]
        rec(
            "ttnn.transformer.ring_distributed_scaled_dot_product_attention",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [q8, k8, k8],
            {
                "ring_size": LIT(4),
                "scale": LIT(SCALE),
                "compute_kernel_config": HIFI4,
                "program_config": sdpa_cfg((7, 10), 256, 512 if (llama or not v["bh"]) else 256, False),
            },
            [T(so, "BFLOAT8_B", DRAM)],
            "inferred",
            "ring-distributed causal SDPA across the 4 columns (each device computes 2 balanced q-chunks); SDPA grid assumed (7,10)"
            + tag,
            multi_device=True,
            ccl=ccl(1, "Ring", None, 2, 4),
        )
    co = so[:1] + [1] + so[2:3] + [1024]
    rec(
        "ttnn.experimental.nlp_concat_heads",
        TT + "llama_attention.py:forward_prefill",
        reached,
        mod,
        "prefill",
        m,
        [T(so, "BFLOAT8_B", DRAM)],
        {"memory_config": MEM(DRAM)},
        [T(co, "BFLOAT8_B", DRAM)],
        c,
        tag,
    )
    if S > 1024:
        half = [1, 1, S // 8, 1024]
        rec(
            "ttnn.split",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(co, "BFLOAT8_B", DRAM), LIT(S // 8), LIT(2)],
            {},
            [T(half, "BFLOAT8_B", DRAM)] * 2,
            "inferred",
            "split ring-SDPA output into its 2 q-chunks" + tag,
        )
        g1 = ccl_prefill_ag(half, 2, 1, 4, reached, mod, m, "SDPA", "inferred")
        rec(
            "ttnn.experimental.all_gather_async_reversed",
            CCLF + ":all_gather_async_reversed",
            reached,
            mod,
            "prefill",
            m,
            [T(half, "BFLOAT8_B", DRAM)],
            {
                "dim": LIT(2),
                "cluster_axis": LIT(1),
                "topology": LIT("Ring"),
                "num_links": LIT(4),
                "memory_config": MEM(DRAM),
            },
            [T(g1, "BFLOAT8_B", DRAM)],
            "inferred",
            "SDPA_REVERSE gather of the mirrored chunk" + tag,
            multi_device=True,
            ccl=ccl(1, "Ring", 4, 2, 4),
        )
        rec(
            "ttnn.concat",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [TL(T(g1, "BFLOAT8_B", DRAM), T(g1, "BFLOAT8_B", DRAM)), LIT(2)],
            {},
            [T([1, 1, S, 1024], "BFLOAT8_B", DRAM)],
            "inferred",
            tag,
        )
    wx = [1, 1, S, 1024] if S <= 1024 else [1, S // 1024, 1024, 1024]
    if S > 1024:
        rec(
            "ttnn.reshape",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T([1, 1, S, 1024], "BFLOAT8_B", DRAM), LIT(wx)],
            {},
            [],
            c,
            "",
        )
    wo_w = T([1, 1, 1024, D], "BFLOAT8_B", DRAM)
    if S < 4096:
        rec(
            "ttnn.linear",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(wx, "BFLOAT8_B", DRAM), wo_w],
            {
                "compute_kernel_config": HIFI2_FP16,
                "dtype": DT("BFLOAT8_B"),
                "memory_config": MEM(DRAM),
                "program_config": pcw,
            },
            [T(wx[:-1] + [D], "BFLOAT8_B", DRAM)],
            c if (llama or S == 128) else "inferred",
            "WO prefill" + tag,
        )
    else:
        rec(
            "ttnn.experimental.minimal_matmul",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(wx, "BFLOAT8_B", DRAM), wo_w],
            {
                "config": minimal_cfg(8, 8, 8, 4, 2, (7, 8)),
                "compute_kernel_config": HIFI2_FP16,
                "dtype": DT("BFLOAT8_B"),
                "memory_config": MEM(DRAM),
            },
            [T(wx[:-1] + [D], "BFLOAT8_B", DRAM)],
            c,
            "WO prefill S>=4096" + tag,
        )
    if S > 1024:
        rec(
            "ttnn.reshape",
            TT + "llama_attention.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(wx[:-1] + [D], "BFLOAT8_B", DRAM), LIT(x)],
            {},
            [],
            c,
            "",
        )
    allreduce_gather_reduce(x, 0, 8, reached, mod, m, "WO_AG", c)
    rec(
        "ttnn.add",
        TT + "llama_decoder.py:forward",
        reached,
        mod,
        "prefill",
        m,
        [xt, xt],
        {"memory_config": MEM(DRAM)},
        [xt],
        c,
        "residual adds (x2 per layer)" + tag,
    )
    # --- MLP ---
    mx = x if (S < 1024 or S >= 4096) else [1, S // 1024, 1024, D]
    if mx != x:
        rec(
            "ttnn.reshape",
            TT + "llama_mlp.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [xt, LIT(mx)],
            {},
            [],
            c,
            "",
        )
    w1 = T(
        [1, 1, D, FF],
        v["w1_dt"] if llama else "BFLOAT8_B",
        DRAM if (S == 128 or S >= 4096 or not llama) else v["w1_mem"],
    )
    ck = LOFI if llama else HIFI2_FP16
    fo = mx[:-1] + [FF]
    if S < 4096:
        rec(
            "ttnn.linear",
            TT + "llama_mlp.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(mx, "BFLOAT8_B", DRAM), w1],
            {"compute_kernel_config": ck, "dtype": DT("BFLOAT8_B"), "program_config": pc13, "memory_config": MEM(DRAM)},
            [T(fo, "BFLOAT8_B", DRAM)],
            c if (llama or S == 128) else "inferred",
            "FF1/FF3 prefill (x2); S=128 uses interleaved w1/w3, S in [1024,4096) the DRAM-sharded decode weights"
            + tag,
        )
    else:
        rec(
            "ttnn.experimental.minimal_matmul",
            TT + "llama_mlp.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(mx, "BFLOAT8_B", DRAM), w1],
            {
                "config": minimal_cfg(8, 8, 8, 4, 2, (7, 9)),
                "compute_kernel_config": ck,
                "dtype": DT("BFLOAT8_B"),
                "memory_config": MEM(DRAM),
            },
            [T(fo, "BFLOAT8_B", DRAM)],
            c if llama else "inferred",
            "FF1/FF3 prefill S>=4096 (x2)" + tag,
        )
    rso = ccl_prefill_rs(v, fo, FF, 1, 4, use_pf, reached, mod, m, "FF1/FF3", S, c)
    rec(
        "ttnn.multiply",
        TT + "llama_mlp.py:forward_prefill",
        reached,
        mod,
        "prefill",
        m,
        [T(rso, "BFLOAT8_B", DRAM), T(rso, "BFLOAT8_B", DRAM)],
        {"input_tensor_a_activations": ACTS("silu"), "dtype": DT("BFLOAT8_B"), "memory_config": MEM(DRAM)},
        [T(rso, "BFLOAT8_B", DRAM)],
        c,
        tag,
    )
    w2 = T([1, 1, FF, D], "BFLOAT8_B", DRAM)
    if S < 4096:
        ag = ccl_prefill_ag(rso, 3, 1, 4, reached, mod, m, "FF3", c)
        rec(
            "ttnn.linear",
            TT + "llama_mlp.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(ag, "BFLOAT8_B", DRAM), w2],
            {
                "compute_kernel_config": HIFI2_FP16,
                "dtype": DT("BFLOAT8_B"),
                "program_config": pc2,
                "memory_config": MEM(DRAM),
            },
            [T(mx, "BFLOAT8_B", DRAM)],
            c if (llama or S == 128) else "inferred",
            "FF2 prefill (w2_interleaved)" + tag,
        )
    else:
        rec(
            "ttnn.experimental.all_gather_minimal_matmul_async",
            TT + "llama_mlp.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(rso, "BFLOAT8_B", DRAM), w2],
            {
                "config": minimal_cfg(8, 7 if llama else 8, 8, 1, 4, (6, 8)),
                "compute_kernel_config": HIFI2_FP16,
                "dim": LIT(3),
                "cluster_axis": LIT(1),
                "topology": LIT("Ring"),
                "num_links": LIT(3),
                "num_workers_per_link": LIT(2),
                "force_transpose": LIT(True),
                "num_buffers_per_channel": LIT(8),
                "memory_config_mm": MEM(DRAM),
            },
            [T(x, "BFLOAT8_B", DRAM)],
            c if llama else "inferred",
            "fused all-gather(FF3 RS output over columns) + FF2 matmul" + tag,
            multi_device=True,
            ccl=ccl(1, "Ring", 3, 3, 4),
        )
    if mx != x:
        rec(
            "ttnn.reshape",
            TT + "llama_mlp.py:forward_prefill",
            reached,
            mod,
            "prefill",
            m,
            [T(mx, "BFLOAT8_B", DRAM), LIT(x)],
            {},
            [],
            c,
            "",
        )
    if (not llama) and use_pf:
        allreduce_gather_reduce(x, 0, 8, reached, mod, m, "FF2 (qwen prefetcher path)", "inferred")
    else:
        r2 = ccl_prefill_rs(v, x, D, 0, 8, use_pf, reached, mod, m, "FF2", S, c)
        ccl_prefill_ag(r2, 3, 0, 8, reached, mod, m, "FF2", c)


def prefill_io(v, S, reached, mod, m, use_pf):
    D, V = v["D"], v["VOC"]
    tok = T([1, 1, 1, S], "UINT32", DRAM, "ROW_MAJOR")
    rec(
        "ttnn.reshape",
        TT + "generator.py:prepare_prefill_inputs",
        reached,
        mod,
        "prefill",
        m,
        [tok, LIT([1, 1, 1, S])],
        {},
        [],
        "inferred",
        "",
    )
    rec(
        "ttnn.embedding",
        TT + "llama_embedding.py:40",
        reached,
        mod,
        "prefill",
        m,
        [tok, T([V * 8, D], "BFLOAT16", DRAM, "ROW_MAJOR")],
        {"dtype": DT("BFLOAT8_B"), "layout": LAY("TILE"), "memory_config": MEM(DRAM)},
        [T([1, S, D], "BFLOAT8_B", DRAM)],
        "inferred",
        "S=%d" % S,
    )
    rec(
        "ttnn.unsqueeze_to_4D",
        TT + "llama_model.py:prepare_inputs_prefill",
        reached,
        mod,
        "prefill",
        m,
        [T([1, S, D], "BFLOAT8_B", DRAM)],
        {},
        [T([1, 1, S, D], "BFLOAT8_B", DRAM)],
        "inferred",
        "",
    )
    # last-token logits (device sampling)
    xt = T([1, 1, S, D], "BFLOAT8_B", DRAM)
    w = T([1, 1, 32, D], "BFLOAT8_B", DRAM)
    rec(
        "ttnn.slice",
        TT + "llama_model.py:_select_last_token_row",
        reached,
        mod,
        "prefill",
        m,
        [xt, T([4], "INT32", DRAM, "ROW_MAJOR"), T([4], "INT32", DRAM, "ROW_MAJOR")],
        {},
        [w],
        "inferred",
        "tensor-arg slice of the 32-row tile window containing the last prompt token (after final distributed norm)",
    )
    rec(
        "ttnn.multiply",
        TT + "llama_model.py:_select_last_token_row",
        reached,
        mod,
        "prefill",
        m,
        [w, T([1, 1, 32, 1], "BFLOAT8_B", DRAM)],
        {},
        [w],
        "inferred",
        "one-hot row mask",
    )
    rec(
        "ttnn.sum",
        TT + "llama_model.py:_select_last_token_row",
        reached,
        mod,
        "prefill",
        m,
        [w],
        {"dim": LIT(2), "keepdim": LIT(True)},
        [T([1, 1, 1, D], "BFLOAT8_B", DRAM)],
        "inferred",
        "",
    )
    pc = (
        mm1d_cfg(32, D, 16384 * 0 + V, (7, 7), 2)
        if v["name"] == "llama"
        else EXPR("LM_HEAD_PREFILL_PROGCFG (in0 [1,1,32,1280], in1 [1,1,1280,18992])")
    )
    if v["name"] == "llama":
        pc = CFG(
            "MatmulMultiCoreReuseMultiCast1DProgramConfig",
            compute_with_storage_grid_size=[7, 7],
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=1,
            per_core_M=1,
            per_core_N=11,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=True,
        )
    lo = [1, 1, 1, V]
    rec(
        "ttnn.linear",
        TT + "lm_head.py:forward_prefill",
        reached,
        mod,
        "prefill",
        m,
        [T([1, 1, 1, D], "BFLOAT8_B", DRAM), T([1, 1, D, V], "BFLOAT8_B", DRAM)],
        {
            "compute_kernel_config": HIFI2_FP16,
            "program_config": pc,
            "memory_config": MEM(DRAM),
            "dtype": DT("BFLOAT8_B"),
        },
        [T(lo, "BFLOAT8_B", DRAM)],
        "inferred",
        "prefill LM head on the selected last-token row",
    )
    g = ccl_prefill_ag(lo, 0, 1, 4, reached, mod, m, "LM_HEAD", "inferred")
    rec(
        "ttnn.experimental.fast_reduce_nc",
        CCLF + ":line_all_reduce",
        reached,
        mod,
        "prefill",
        m,
        [T(g, "BFLOAT8_B", DRAM)],
        {"dims": LIT([0]), "output": LIT(None), "compute_kernel_config": LIT(None), "memory_config": MEM(DRAM)},
        [T(lo, "BFLOAT8_B", DRAM)],
        "inferred",
        "LM_HEAD all-reduce",
    )
    rec(
        "ttnn.reshape",
        TT + "generator.py:process_output_prefill_logits",
        reached,
        mod,
        "prefill",
        m,
        [T(lo, "BFLOAT8_B", DRAM), LIT([1, 1, 1, V])],
        {},
        [],
        "inferred",
        "reshape logits for device sampling ([1,1,32,V] padded row view)",
    )


# =================================================================== DRIVER
DEMO_L = [
    "models/demos/llama3_70b_galaxy/demo/text_demo.py::ci-token-matching",
    "models/demos/llama3_70b_galaxy/demo/text_demo.py::ci-eval-1",
]
DEMO_Q = ["models/demos/llama3_70b_galaxy/demo/text_qwen_demo.py::ci-token-matching"]
U = TS + "unit_tests/"


def run_decode(v, unit, model_r, demo_r):
    mod = [v["model"]]
    m = M(v)
    norm_r, mlp_r, attn_r = unit.get("norm", []), unit.get("mlp", []), unit.get("attn", [])
    all_r = mlp_r + attn_r + model_r + demo_r
    attn_all = attn_r + model_r + demo_r
    mlp_all = mlp_r + model_r + demo_r
    c = "resolved" if v["name"] == "llama" else "inferred"
    ex = "" if v["name"] == "llama" else " (Qwen3-32B dims; derived from qwen_model_config.py)"
    m_, mod_, q, k, hq = decode(v, attn_all, mlp_r, attn_r, norm_r, model_r + demo_r, c, ex)
    cur_sh = T([32], "INT32", H(rect(*(SCG_BH if v["bh"] else SCG)), (1, 32)), "ROW_MAJOR")
    cur_dr = T([32], "INT32", DRAM, "ROW_MAJOR")
    pt_sh = T([32, 128], "UINT16", H(rect(*(SCG_BH if v["bh"] else SCG)), (8, 512)), "ROW_MAJOR")
    pt_dr = T([32, 64], "INT32", DRAM, "ROW_MAJOR")
    sd = []
    if attn_r and not v["bh"]:
        sd.append(
            (
                [4096, 1, 64, 128],
                True,
                pt_sh,
                cur_sh,
                attn_r,
                "unit test paged (block 64, 4096 blocks), sharded cur_pos/page_table",
            )
        )
    if attn_r and v["bh"]:
        sd.append(([32, 1, 256, 128], False, None, cur_sh, attn_r, "BH unit test default (non-paged) attention"))
    if model_r:
        sd.append(
            (
                [32, 1, 256, 128],
                False,
                None,
                T([32], "INT32", H(rect(*SCG), (1, 8)), "ROW_MAJOR"),
                model_r,
                "test_llama_model quick: non-paged KV cache [32 users x 1 kv-head x 256] (per-device user slice approximate)",
            )
        )
    if demo_r:
        sd.append(
            (
                [2048, 1, 64, 128],
                True,
                pt_dr,
                cur_dr,
                demo_r,
                "demo paged KV (block 64, 2048 blocks); token-matching run is untraced with DRAM cur_pos/page_table (ci-eval-1 traced may shard them)",
            )
        )
    decode_rest(v, m_, mod_, q, k, hq, attn_all, attn_r, model_r + demo_r, sd, c, ex)
    mlp_decode(v, m_, mod_, mlp_all, c, ex)
    if model_r + demo_r:
        if not v["bh"]:
            rec(
                "ttnn.add",
                TT + "llama_decoder.py:forward",
                model_r + demo_r,
                mod,
                "decode",
                m,
                [T([1, 1, 32, v["D"]], "BFLOAT8_B", v["ff2_out"]), T([1, 1, 32, v["D"]], "BFLOAT8_B", v["resid"])],
                {"memory_config": MEM(v["resid"])},
                [T([1, 1, 32, v["D"]], "BFLOAT8_B", v["resid"])],
                c,
                "last-layer residual add" + ex,
            )
        lm_head_decode(v, m, mod, model_r + demo_r, c)
        if v["bh"]:
            sampling_force_argmax(v, m, mod, demo_r)
        else:
            sampling_full(v, m, mod, model_r + demo_r)
        decode_io(v, m, mod, demo_r, model_r, attn_r)
    elif attn_r:
        decode_io(v, m, mod, [], [], attn_r)


# ---- Llama 70B WH
L = variant("llama")
run_decode(
    L,
    {"norm": [U + "test_llama_rms_norm.py"], "mlp": [U + "test_llama_mlp.py"], "attn": [U + "test_llama_attention.py"]},
    [TS + "test_llama_model.py::-k quick"],
    DEMO_L,
)
mL = M(L)
for S, r in [
    (
        128,
        [
            U + "test_llama_mlp_prefill.py",
            U + "test_llama_attention_prefill.py",
            U + "test_llama_decoder_prefill.py",
            U + "test_llama_model_prefill.py",
        ],
    ),
    (4096, [U + "test_llama_mlp_prefill.py", U + "test_llama_decoder_prefill.py"]),
]:
    prefill_layer(L, S, False, r, [L["model"]], mL)
for S, r in [(128, DEMO_L), (1024, DEMO_L), (2048, [DEMO_L[1]])]:
    prefill_layer(L, S, True, r, [L["model"]], mL, demo=True)
    prefill_io(L, S, r, [L["model"]], mL, True)

# ---- Qwen3-32B WH
Q = variant("qwen_wh")
QU = U
run_decode(
    Q,
    {"mlp": [QU + "test_qwen_mlp.py[wh]"], "attn": [QU + "test_qwen_attention.py[wh]"]},
    [QU + "test_qwen_decoder.py[wh]"],
    DEMO_Q,
)
mQ = M(Q)
for S, pf, r in [
    (128, True, [QU + "test_qwen_mlp_prefill.py[wh]"]),
    (1024, True, [QU + "test_qwen_mlp_prefill.py[wh]"]),
    (4096, True, [QU + "test_qwen_mlp_prefill.py[wh]"]),
    (128, False, [QU + "test_qwen_attention_prefill.py[wh]", QU + "test_qwen_decoder_prefill.py[wh]"]),
]:
    prefill_layer(Q, S, pf, r, [Q["model"]], mQ, c="inferred")
for S in (128, 1024):
    prefill_layer(Q, S, True, DEMO_Q, [Q["model"]], mQ, c="inferred", demo=True)
    prefill_io(Q, S, DEMO_Q, [Q["model"]], mQ, True)

# ---- Qwen3-32B BH (prefetcher + unfused CCL e2e path only)
QB = variant("qwen_bh")
run_decode(QB, {}, [QU + "test_qwen_decoder.py[bh]"], [d + "[bh_galaxy]" for d in DEMO_Q])
mQB = M(QB)
for S, pf, r in [
    (
        128,
        False,
        [
            QU + "test_qwen_mlp_prefill.py[bh]",
            QU + "test_qwen_attention_prefill.py[bh]",
            QU + "test_qwen_decoder_prefill.py[bh]",
        ],
    ),
    (1024, False, [QU + "test_qwen_mlp_prefill.py[bh]"]),
    (4096, False, [QU + "test_qwen_mlp_prefill.py[bh]"]),
]:
    prefill_layer(QB, S, pf, r, [QB["model"]], mQB, c="inferred")
for S in (128, 1024):
    prefill_layer(QB, S, True, [d + "[bh_galaxy]" for d in DEMO_Q], [QB["model"]], mQB, c="inferred", demo=True)
    prefill_io(QB, S, [d + "[bh_galaxy]" for d in DEMO_Q], [QB["model"]], mQB, True)

SKIPPED += [
    {
        "op": "Qwen BH decode distributed RMSNorm (unfused-CCL variant)",
        "source": CCLF + "; " + TT + "distributed_norm.py",
        "reason": "BH use_unfused_ccl norm path (pre/all_gather/post on sharded decode residual) not resolved statically; WH fused_rms_minimal recorded",
    },
    {
        "op": "ttnn.generic_op",
        "source": "models/demos/llama3_70b_galaxy/tt/*",
        "reason": "no generic_op call sites found on the tier-1 paths",
    },
    {
        "op": "ttnn.create_global_circular_buffer / ttnn.create_global_semaphore / reset_global_semaphore_value / create_sub_device_manager",
        "source": TT + "prefetcher_common.py; " + CCLF,
        "reason": "setup resources (brief: not recorded); global CB geometry noted on prefetcher-fed matmuls",
    },
    {
        "op": "ttnn.from_torch / to_torch / as_tensor / copy_host_to_device_tensor / begin/end/execute_trace",
        "source": TT + "generator.py",
        "reason": "host transfer / trace plumbing (brief excludes)",
    },
    {
        "op": "(none) ttt_compat tests: test_attention_utils, test_distributed_norm_utils, test_model_config_utils; test_qwen_model_config",
        "source": TS + "unit_tests/",
        "reason": "host-only config/util tests, no device ops (ttt_compat_* also owned by ttt_compat_common)",
    },
    {
        "op": "batched prefill (32 x 128 users in one prefill)",
        "source": TT + "generator.py:_prefill_warmup_sweep",
        "reason": "greedy device sampling sets requires_slot_stable_prefill -> warmup runs 32 single-user prefills instead",
    },
    {
        "op": "TTSampling penalty / log-prob / top-p>0 variants",
        "source": SM,
        "reason": "only compiled in SamplingGenerator warmup over all configs; CI runs greedy (k=1); not extracted",
    },
    {
        "op": "chunked prefill (prefix caching phase-2, start_pos=128): chunked_scaled_dot_product_attention, rot-mat concat/tensor slices, ATTN_REPLICATE mask multiply",
        "source": TT + "llama_attention.py:forward_prefill (chunked branch)",
        "reason": "warmup-only path; shapes not resolved statically (SDPA_PROGCFG_FLEXIBLE_CHUNK q/k 128)",
    },
    {
        "op": "Qwen BH no-prefetcher decode (test_qwen_mlp[bh], test_qwen_attention[bh])",
        "source": TT + "llama_mlp.py; llama_attention.py",
        "reason": "non-ring DRAM-sharded/interleaved decode program configs on BH not resolved statically; e2e BH prefetcher path recorded instead",
    },
]

out = merge(RECS)
NOTES = (
    "Mesh (8,4) for all entries (rows=8 split heads/vocab/FF-hidden, cols=4 split dim). wh_galaxy_perf assumed 6U -> CCL topology Ring, 4 links "
    "(fabric_config=True -> FABRIC_1D_RING); bh_galaxy Qwen: FABRIC_2D_TORUS_XY, 2 links assumed. "
    "COVERED Llama-3.3-70B (resolved/inferred): unit test_llama_rms_norm, test_llama_mlp (decode, prefetcher n_tensors=3), test_llama_mlp_prefill (S 128/4096, no prefetcher), "
    "test_llama_attention (paged decode, n_tensors=2), test_llama_attention_prefill (128), test_llama_decoder_prefill (128/4096), test_llama_model_prefill (128, 1 layer), "
    "test_llama_model -k quick (1 layer decode, non-paged); e2e text_demo ci-token-matching / ci-eval-1 (80 layers, paged, batch-32 decode, warmup prefill sweep 128/1024(/2048), device greedy sampling). "
    "COVERED Qwen3-32B (all inferred, derived from qwen_model_config.py dims: dim/4=1280, FF/8=3200 (ring N 3840), vocab/8=19456, QKV 1280 (ring 1536)): "
    "WH test_qwen_mlp/attention/decoder + prefill tests + text_qwen_demo (prefetcher, fused CCL, sharded qk-norm); BH: e2e prefetcher + unfused-CCL decode (QWEN_BH_PREFETCHER=1), force-argmax sampling, no-prefetcher prefill unit tests. "
    "Prefetcher-fed matmuls (QKV/WO/FF1+FF3/FF2 ring 1D gather_in0) carry global_cb kwarg; geometry in notes. Ring program configs computed with matmul_1d_ring_config logic; prefill 1D/2D configs from model_config tables. "
    "UNCERTAINTIES: num_cores_to_corerangeset_in_subcoregrids ordering (shard grids listed core-by-core); demo decode residual dtype (bf16 embedding in demo vs bf8 in tests -> fused_rms records note both); "
    "prefill cos/sin shape (assumed sliced to S); SDPA prefill grid (7,10) assumed; CCL persistent-buffer/semaphore kwargs abbreviated as literals; Qwen BH ring/DRAM shard widths and sub-core grids inferred; "
    "Qwen prefill program configs for S>=1024 left as expr; demo prompt lengths (128/1024) inferred from warmup sweep. Sampling module models/common/sampling is shared with tt-transformers clusters."
)
res = {"cluster": "llama3_70b_galaxy", "records": out, "skipped": SKIPPED, "notes": NOTES}
P = "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/llama3_70b_galaxy.json"
json.dump(res, open(P, "w"), indent=1)
from collections import Counter

print(len(RECS), len(out), Counter(r["confidence"] for r in out))
print(sorted(Counter(r["op"] for r in out).items()))
