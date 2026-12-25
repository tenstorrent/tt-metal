# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from lib import *

P = "models/demos/minimax_m3/"
U = P + "tests/unit/"
OPS = P + "tt/attention/operations.py"
PRE = P + "tt/attention/prefill.py"
MSA_F = P + "tt/attention/msa.py"
DSP = P + "tt/attention/dense_sp.py"
KVF = P + "tt/attention/kv_cache.py"
CFGF = P + "config.py"
G = (8, 4)
SK = ("bh_galaxy",)
TRANS = T([1, 1, 32, 32])
SCALE = 128**-0.5
NDS = {
    "layout": "ND_SHARDED",
    "buffer": "DRAM",
    "shard": {"grid": [[0, 0, 7, 0]], "shape": [1, 1, 32, 128], "orientation": "ROW_MAJOR"},
}
NDNOTE = "; cache = ND_SHARDED DRAM, shard [1,1,32,128] over 8 DRAM-bank cores ROUND_ROBIN_1D (allocate_kv_caches / init_kvpe_cache)"
SEM_AG = L("ccl_manager.ag_ping_pong")
SEM_RS = L("ccl_manager.rs_ping_pong")
BAR = L("ccl_manager.barrier")


def g(op, src, reached, args, kwargs=None, outs=None, **kw):
    rec(op, src, reached, args, kwargs, outs, mesh=G, skus=SK, **kw)


def ccl(axis, dim):
    return {"cluster_axis": axis, "topology": "Linear", "num_links": 2, "dim": dim, "ring_size": 8 if axis == 0 else 4}


def ag(reached, inp, out, dim, axis, src=CFGF + ":144", notes=""):
    g(
        "ttnn.experimental.all_gather_async",
        src,
        reached,
        [inp],
        {
            "dim": L(dim),
            "cluster_axis": L(axis),
            "topology": L("Linear"),
            "num_links": L(2),
            "memory_config": M(),
            "multi_device_global_semaphore": SEM_AG,
            "barrier_semaphore": BAR,
        },
        [out],
        ccl=ccl(axis, dim),
        notes=notes,
    )


def rs(reached, inp, out, dim, axis, src=CFGF + ":164", notes=""):
    g(
        "ttnn.experimental.reduce_scatter_minimal_async",
        src,
        reached,
        [inp],
        {
            "dim": L(dim),
            "cluster_axis": L(axis),
            "topology": L("Linear"),
            "num_links": L(2),
            "memory_config": M(),
            "multi_device_global_semaphore": SEM_RS,
            "barrier_semaphore": BAR,
        },
        [out],
        ccl=ccl(axis, dim),
        notes=notes,
    )


def hbag(reached, inp, buf_rows, axis=0, ibi=None, gds=None, src=MSA_F + ":54", notes=""):
    out = T([1, 1, buf_rows, 128], inp["dtype"])
    g(
        "ttnn.experimental.high_bw_all_gather",
        src,
        reached,
        [inp],
        {
            "dim": L(2),
            "output_tensor": out,
            "cluster_axis": L(axis),
            "num_links": L(2),
            "input_batch_index": L(ibi),
            "gathered_dim_size": L(gds),
        },
        [out],
        ccl=ccl(axis, 2),
        notes="persistent output buffer = CCLManager.get_high_bw_gather_buffer (ttnn.zeros DRAM)" + notes,
    )


def zeros_buf(reached, rows, dtype="BFLOAT16", src=P + "tt/ccl.py:173"):
    g(
        "ttnn.zeros",
        src,
        reached,
        [L([1, 1, rows, 128])],
        {"dtype": D(dtype), "layout": LAY("TILE"), "memory_config": M()},
        [T([1, 1, rows, 128], dtype)],
        phase="setup",
        conf="inferred",
        notes="persistent high_bw gather buffer, allocated once per (key, shape, dtype)",
    )


# ---------------- attention building blocks (TP=4 per device: 16 q heads, 1 kv head) ----------------
def qkv(reached, s):
    g(
        "ttnn.linear",
        OPS + ":26",
        reached,
        [T([1, 1, s, 6144]), T([1, 1, 6144, 2304], "BFLOAT8_B")],
        {"dtype": D("BFLOAT16"), "compute_kernel_config": L(None)},
        [T([1, 1, s, 2304])],
        notes="QKV proj, TP=4 column-parallel: per device q 16x128 + k 128 + v 128 = 2304; bf8 weights; precise off -> cck None",
    )
    g(
        "ttnn.experimental.nlp_create_qkv_heads",
        OPS + ":46",
        reached,
        [T([1, 1, s, 2304])],
        {"num_heads": L(16), "num_kv_heads": L(1), "transpose_k_heads": L(False), "memory_config": M()},
        [T([1, 16, s, 128]), T([1, 1, s, 128]), T([1, 1, s, 128])],
    )


def qknorm(reached, h, s, src=OPS + ":126"):
    g(
        "ttnn.rms_norm",
        src,
        reached,
        [T([1, h, s, 128])],
        {"weight": RM([1, 1, 4, 32]), "epsilon": L(1e-6), "compute_kernel_config": L(None)},
        [T([1, h, s, 128])],
        notes="per-head QK/index norm (gemma gain folded, [1,1,4,32] RM)",
    )


def rope(reached, h, s, indexed=None, src_note=""):
    """indexed: None -> rotary_embedding_llama with [1,1,s,64] cos/sin; else (table_rows, kv_actual)."""
    x = T([1, h, s, 128])
    half = T([1, h, s, 64])
    g(
        "ttnn.slice",
        OPS + ":107",
        reached,
        [x, L([0, 0, 0, 0]), L([1, h, s, 64])],
        {},
        [half],
        notes="partial rotary: rotated half" + src_note,
    )
    g(
        "ttnn.slice",
        OPS + ":108",
        reached,
        [x, L([0, 0, 0, 64]), L([1, h, s, 128])],
        {},
        [half],
        notes="partial rotary: pass-through half" + src_note,
    )
    if indexed is None:
        g(
            "ttnn.experimental.rotary_embedding_llama",
            OPS + ":98",
            reached,
            [half, T([1, 1, s, 64]), T([1, 1, s, 64]), TRANS],
            {"is_decode_mode": L(False)},
            [half],
            notes="cos/sin per-row SP-resharded [1,1,s_local,64] by the test" + src_note,
        )
    else:
        rows, kva = indexed
        g(
            "ttnn.experimental.deepseek_prefill.rotary_embedding_indexed",
            OPS + ":90",
            reached,
            [half, T([1, 1, rows, 64]), T([1, 1, rows, 64]), TRANS],
            {"kv_actual_global": L(kva), "cluster_axis": L(0)},
            [half],
            notes="indexed on-device RoPE: whole-cache block-cyclic SP-sharded cos/sin [1,1,cap/sp,64]" + src_note,
        )
    g(
        "ttnn.concat",
        OPS + ":110",
        reached,
        [TL(half, half)],
        {"dim": L(-1)},
        [x],
        notes="partial rotary re-join" + src_note,
    )


def upd(
    reached,
    src_t,
    cache_rows,
    cap_local,
    cache_dtype,
    slot,
    layer,
    nl,
    kva,
    tp_axis=None,
    src=KVF + ":182",
    typecast_src=KVF + ":181",
    note="",
):
    cache = T([cache_rows, 1, cap_local, 128], cache_dtype, mem=NDS)
    s = src_t
    if src_t["dtype"] != cache_dtype:
        s = T(src_t["shape"], cache_dtype)
        g(
            "ttnn.typecast",
            typecast_src,
            reached,
            [src_t, D(cache_dtype)],
            {},
            [s],
            notes="KV write: cast chunk to cache dtype",
        )
    kw = {
        "slot_idx": L(slot),
        "layer_idx": L(layer),
        "num_layers": L(nl),
        "kv_actual_global": L(kva),
        "cluster_axis": L(0),
    }
    if src.startswith(KVF):
        kw["tp_axis"] = L(tp_axis)
    g(
        "ttnn.experimental.deepseek_prefill.update_padded_kv_cache",
        src,
        reached,
        [cache, s],
        kw,
        [],
        notes="in-place SP block-cyclic chunk write (multi-device-aware via cluster_axis coord, no CCL)"
        + NDNOTE
        + note,
    )


def ring_joint(
    reached,
    s,
    kv_rows,
    kv_dtype,
    pbuf_rows,
    pbuf_dtype,
    logical_n,
    kv_mem=DRAM,
    q_k=(128, 512),
    cache_kw=None,
    src=DSP + ":150",
    note="",
):
    kw = {
        "persistent_output_buffer_k": T([1, 1, pbuf_rows, 128], pbuf_dtype),
        "persistent_output_buffer_v": T([1, 1, pbuf_rows, 128], pbuf_dtype),
        "joint_strategy": L("rear"),
        "logical_n": L(logical_n),
        "program_config": CFG(
            "SDPAProgramConfig",
            compute_with_storage_grid_size=[11, 10],
            q_chunk_size=q_k[0],
            k_chunk_size=q_k[1],
            exp_approx_mode=False,
        ),
        "compute_kernel_config": SDPA_KCFG,
        "dim": L(2),
        "multi_device_global_semaphore": L("ccl_manager.ring_attention_ccl_semaphore_handles"),
        "num_links": L(2),
        "cluster_axis": L(0),
        "topology": L("Linear"),
        "ccl_core_grid_offset": L([11, 0]),
        "use_column_major_ccl": L(True),
        "is_causal": L(True),
        "scale": L(SCALE),
        "is_balanced": L(False),
    }
    if cache_kw:
        kw.update(cache_kw)
    g(
        "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        src,
        reached,
        [
            T([1, 16, s, 128]),
            T(kv_rows, kv_dtype, mem=kv_mem),
            T(kv_rows, kv_dtype, mem=kv_mem),
            L(None),
            L(None),
            L(None),
        ],
        kw,
        [T([1, 16, s, 128])],
        ccl=ccl(0, 2),
        conf="inferred",
        notes="SP=8 ring-joint GQA SDPA; grid (grid.x-1, grid.y) assumes 12x10 BH worker grid -> (11,10), ccl_core_grid_offset (11,0); persistent K/V ring-gather buffers (heads on TP cols)"
        + note,
    )


def indexer(
    reached,
    s,
    kfull,
    chunk_start,
    bc=None,
    kv_len=None,
    tp_sharded=False,
    valid=None,
    src_pre=MSA_F,
    ik_dtype="BFLOAT16",
    kv_dtype="BFLOAT16",
    note="",
):
    kw = {
        "chunk_start_idx": L(chunk_start),
        "scale": L(SCALE),
        "num_groups": L(1),
        "block_size": L(128),
        "program_config": CFG("IndexerScoreProgramConfig", q_chunk_size=64, k_chunk_size=1024, head_group_size=0),
        "seq_shard_axes": L([0]),
        "block_cyclic_sp_axis": L(0 if bc else None),
        "block_cyclic_chunk_local": L(bc),
        "kv_len": L(kv_len),
    }
    if tp_sharded:
        kw["block_cyclic_cache_tp_sharded"] = L(True)
    nb = kfull // 128
    g(
        "ttnn.experimental.indexer_score_msa",
        src_pre + ":176",
        reached,
        [T([1, 1, s, 128]), T([1, 1, kfull, 128], ik_dtype)],
        kw,
        [T([1, 1, s, nb])],
        conf="inferred",
        notes="block scores [1,groups,S_local,T/128] (dtype assumed bf16)" + note,
    )
    tk = {"k": L(16)}
    if kv_len is not None:
        tk["valid_length"] = L(kv_len // 128)
    g(
        "ttnn.experimental.topk_large_indices",
        src_pre + ":198",
        reached,
        [T([1, 1, s, nb])],
        tk,
        [RM([1, 1, s, 16], "UINT32")],
        conf="inferred",
        notes="top-16 block ids (output dtype/layout assumed uint32 RM)" + note,
    )
    g(
        "ttnn.to_layout",
        src_pre + ":205",
        reached,
        [T([1, 16, s, 128]), LAY("ROW_MAJOR")],
        {},
        [RM([1, 16, s, 128])],
        notes="q to RM for sparse_sdpa_msa" + note,
    )
    g(
        "ttnn.transformer.sparse_sdpa_msa",
        src_pre + ":204",
        reached,
        [
            RM([1, 16, s, 128]),
            T([1, 1, kfull, 128], kv_dtype),
            T([1, 1, kfull, 128], kv_dtype),
            RM([1, 1, s, 16], "UINT32"),
        ],
        {
            "scale": L(SCALE),
            "block_size": L(128),
            "chunk_start_idx": L(chunk_start),
            "cluster_axis": L(0),
            "block_cyclic_sp_axis": L(0 if bc else None),
            "block_cyclic_chunk_local": L(bc),
            "enable_kv_block_cache": L(True),
        },
        [RM([1, 16, s, 128])],
        conf="inferred",
        notes="block-sparse MSA SDPA, per-device causality from mesh coord (no CCL inside)" + note,
    )
    g(
        "ttnn.to_layout",
        src_pre + ":220",
        reached,
        [RM([1, 16, s, 128]), LAY("TILE")],
        {},
        [T([1, 16, s, 128])],
        notes=note.strip("; "),
    )


def index_branch(reached, s, indexed=None):
    for ln in (103, 116):
        g(
            "ttnn.linear",
            MSA_F + f":{ln}",
            reached,
            [T([1, 1, s, 6144]), T([1, 1, 6144, 128], "BFLOAT8_B")],
            {"compute_kernel_config": L(None)},
            [T([1, 1, s, 128])],
            conf="inferred",
            notes="index_q_proj (TP col-parallel: 4 idx heads -> 1/dev) and index_k_proj (single shared head, replicated); weight dtype assumed bf8; x2",
        )
    g(
        "ttnn.to_layout",
        MSA_F + ":69",
        reached,
        [T([1, 1, s, 128]), LAY("ROW_MAJOR")],
        {},
        [RM([1, 1, s, 128])],
        notes="_split_index_heads (x2: iq, ik)",
    )
    g("ttnn.reshape", MSA_F + ":70", reached, [RM([1, 1, s, 128]), L([1, s, 1, 128])], {}, [RM([1, s, 1, 128])])
    g("ttnn.permute", MSA_F + ":71", reached, [RM([1, s, 1, 128]), L([0, 2, 1, 3])], {}, [RM([1, 1, s, 128])])
    g("ttnn.to_layout", MSA_F + ":72", reached, [RM([1, 1, s, 128]), LAY("TILE")], {}, [T([1, 1, s, 128])])
    qknorm(reached, 1, s)
    rope(reached, 1, s, indexed)


def o_proj(reached, s):
    g(
        "ttnn.experimental.nlp_concat_heads",
        OPS + ":141",
        reached,
        [T([1, 16, s, 128])],
        {"memory_config": M()},
        [T([1, 1, s, 2048])],
    )
    g(
        "ttnn.typecast",
        OPS + ":160",
        reached,
        [T([1, 1, s, 2048]), D("BFLOAT8_B")],
        {},
        [T([1, 1, s, 2048], "BFLOAT8_B")],
    )
    g(
        "ttnn.matmul",
        OPS + ":161",
        reached,
        [T([1, 1, s, 2048], "BFLOAT8_B"), T([2048, 6144], "BFLOAT8_B")],
        {"dtype": D("BFLOAT16")},
        [T([1, 1, s, 6144])],
        notes="o_proj row-parallel (2-D weight [2048,6144] bf8); fused MM+RS not taken (CCLManager topology Linear, requires Ring)",
    )
    rs(
        reached,
        T([1, 1, s, 6144]),
        T([1, 1, s, 1536]),
        3,
        1,
        src=OPS + ":317; " + CFGF + ":164",
        notes="attention closing TP reduce-scatter (sharded residual default) via MeshConfig.reduce_scatter",
    )


def attn_sp(
    reached,
    s,
    cached,
    sparse,
    cap_local=None,
    indexed=None,
    slot=0,
    layer=0,
    nl=1,
    users=1,
    cache_dtype="BFLOAT8_B",
    ik_dedup=False,
    packed_rows=None,
):
    """One chunk through _attention_core under SP=8 (sequence_parallel=True). cap_local None -> no kv cache."""
    qkv_s = packed_rows or s
    if packed_rows is None:
        qkv(reached, s)
    qknorm(reached, 16, s)
    qknorm(reached, 1, s)
    rope(reached, 16, s, indexed)
    rope(reached, 1, s, indexed)
    cr = users * nl
    if sparse:
        index_branch(reached, s, indexed)
    if cap_local is not None:
        for _ in ("k", "v"):
            upd(
                reached,
                T([1, 1, s, 128]),
                cr,
                cap_local,
                cache_dtype,
                slot,
                layer,
                nl,
                cached,
                note="; K/V write (write_kv_chunk)",
            )
        if sparse:
            if ik_dedup:
                upd(
                    reached,
                    T([1, 1, s, 128]),
                    cr,
                    cap_local // 4,
                    cache_dtype,
                    slot,
                    layer,
                    nl,
                    cached,
                    tp_axis=1,
                    note="; index_k write, TP-dedup (tp_axis=1): rows cap/sp/tp",
                )
            else:
                upd(
                    reached,
                    T([1, 1, s, 128]),
                    cr,
                    cap_local,
                    cache_dtype,
                    slot,
                    layer,
                    nl,
                    cached,
                    note="; index_k write (TP-replicated)",
                )
    cg = s * 8
    if sparse:
        if cached > 0 or cg < 2048:
            msa_cache_read(reached, s, cached, cap_local, cr, slot * nl + layer, cache_dtype, ik_dedup)
        else:
            msa_nocache(reached, s, cached, s)
    else:
        if cached > 0:
            ring_joint(
                reached,
                s,
                [cr, 1, cap_local, 128],
                cache_dtype,
                cap_local * 8,
                "BFLOAT8_B",
                cached + cg,
                kv_mem=NDS,
                cache_kw={
                    "kv_cache_num_layers": L(nl),
                    "kv_cache_layer_idx": L(layer),
                    "kv_cache_batch_idx": L(slot),
                    "kv_actual_isl": L(cached),
                },
                src=DSP + ":88",
                note="; cache-read form: reads the packed bf8 ND-sharded cache (write_chunk=False, model seam already wrote)",
            )
        else:
            ring_joint(reached, s, [1, 1, s, 128], "BFLOAT16", cg, "BFLOAT16", cg, note="; nocache form (first chunk)")


def msa_nocache(reached, s, cached, k_local):
    for key in ("k", "v", "index_k"):
        hbag(
            reached, T([1, 1, k_local, 128]), k_local * 8, notes=f"; msa_sp_attention_nocache {key} gather (exact size)"
        )
    zeros_buf(reached, k_local * 8)
    indexer(reached, s, k_local * 8, cached)


def msa_extent(cached, cl, tp=1):
    cg = cl * 8
    stripe = cl // tp
    end = cached + cg
    kv_len = (end + 127) // 128 * 128
    fs, rem = divmod(end, cg)
    return kv_len, fs * stripe + min(rem, stripe)


def msa_cache_read(reached, s, cached, cap_local, cr, row, dtype, ik_dedup):
    kv_len, n_rows = msa_extent(cached, s)
    for key in ("k", "v"):
        hbag(
            reached,
            T([cr, 1, cap_local, 128], dtype, mem=NDS),
            cap_local * 8,
            ibi=row,
            gds=n_rows * 8,
            notes=f"; msa cache-read {key} gather from packed cache row" + NDNOTE,
        )
    zeros_buf(reached, cap_local * 8, dtype)
    if not ik_dedup:
        hbag(
            reached,
            T([cr, 1, cap_local, 128], dtype, mem=NDS),
            cap_local * 8,
            ibi=row,
            gds=n_rows * 8,
            notes="; msa cache-read index_k gather",
        )
        ik_rows = cap_local * 8
    else:
        rows = cap_local // 4
        _, nr = msa_extent(cached, s, tp=4)
        hbag(
            reached,
            T([cr, 1, rows, 128], dtype, mem=NDS),
            rows * 4,
            axis=1,
            ibi=row,
            gds=nr * 4,
            src=MSA_F + ":405",
            notes="; TP-dedup index_k: TP-inner gather (FABRIC_1D route)",
        )
        hbag(
            reached,
            T([1, 1, rows * 4, 128], dtype),
            rows * 32,
            axis=0,
            gds=((4 - 1) * rows + nr) * 8,
            notes="; TP-dedup index_k: SP-outer gather of the TP row",
        )
        zeros_buf(reached, rows * 4, dtype)
        zeros_buf(reached, rows * 32, dtype)
        ik_rows = rows * 32
    indexer(
        reached,
        s,
        ik_rows if not ik_dedup else rows * 32,
        cached,
        bc=s,
        kv_len=kv_len,
        tp_sharded=ik_dedup,
        ik_dtype=dtype,
        kv_dtype=dtype,
        note="; block-cyclic cache read over persistent worst-case buffer",
    )


# ====================== tests ======================
# test_attention_vs_ref[s128-8x4] (TP=4, non-SP)
r = [U + "test_attention_vs_ref.py::test_attention_prefill_vs_ref[s128-8x4]"]
g(
    "ttnn.Tensor.__getitem__",
    U + "test_attention_vs_ref.py:174",
    r,
    [T([1, 1, 128, 64]), SL([0, 1, 1], [0, 1, 1], [0, 128, 1], [0, 64, 1])],
    {},
    [T([1, 1, 128, 64])],
    notes="cos/sin_matrix_prefill[:, :, :128, :] (max_position 128); x2",
)
qkv(r, 128)
qknorm(r, 16, 128)
qknorm(r, 1, 128)
rope(r, 16, 128)
rope(r, 1, 128)
g(
    "ttnn.transformer.scaled_dot_product_attention",
    PRE + ":363",
    r,
    [T([1, 16, 128, 128]), T([1, 1, 128, 128]), T([1, 1, 128, 128])],
    {
        "is_causal": L(True),
        "program_config": CFG(
            "SDPAProgramConfig",
            compute_with_storage_grid_size=[8, 8],
            exp_approx_mode=False,
            q_chunk_size=32,
            k_chunk_size=32,
        ),
        "compute_kernel_config": SDPA_KCFG,
    },
    [T([1, 16, 128, 128])],
    notes="non-SP (sequence_parallel False) TP=4 local GQA SDPA",
)
o_proj(r, 128)

# test_attention_chunked[{dense,sparse}-chunk640-8x4]
for kind in ("dense", "sparse"):
    r = [U + f"test_attention_chunked_vs_ref.py::test_attention_chunked[{kind}-chunk640-8x4]"]
    sp_ = kind == "sparse"
    for s, cached in ((1280, 0), (640, 0), (640, 5120)):
        attn_sp(r, s, cached, sp_, cap_local=1280)
        o_proj(r, s)
for kind in ("dense", "sparse"):
    for cl in (256, 128):
        r = [U + f"test_attention_chunked_vs_ref.py::test_attention_chunked_vs_cpu_ref[{kind}-chunk{cl}-8x4]"]
        for cached in (0, cl * 8):
            attn_sp(r, cl, cached, kind == "sparse", cap_local=cl * 2)
            o_proj(r, cl)

# test_kv_cache_write_vs_ref[{ik}-{kind}-s5120-8x4]
for ik in (False, True):
    for kind in ("dense", "sparse"):
        r = [
            U
            + f"test_kv_cache_write_vs_ref.py::test_kv_cache_write_vs_ref[{'ik_tp_dedup' if ik else 'ik_tp_replicated'}-{kind}-s5120-8x4]"
        ]
        attn_sp(r, 640, 0, kind == "sparse", cap_local=640, ik_dedup=ik)
        o_proj(r, 640)

# test_attention_packed_vs_alone[{dense,sparse}-8x4]: C=1024 (128/chip), F=4, USERS=4, CAP=12288 (1536/chip), indexed RoPE
C = 1024
CASES = {
    "mixed_depths": (
        {1: [(0, 2 * C)], 2: [(0, 8 * C)], 3: [(0, 4 * C)]},
        [(0, 0, C), (1, 2 * C, 3 * C), (2, 8 * C, 9 * C), (3, 4 * C, 5 * C)],
    ),
    "same_slot_run": ({1: [(0, C)]}, [(0, 0, C), (0, C, 2 * C), (0, 2 * C, 3 * C), (1, C, 2 * C)]),
    "partial_last": (
        {0: [(0, 3 * C)], 2: [(0, 2 * C)]},
        [(1, 0, C), (2, 2 * C, 3 * C), (0, 3 * C, 4 * C), (0, 4 * C, 4 * C + 300)],
    ),
    "interleaved_partials": ({0: [(0, C)]}, [(0, C, C + 700), (1, 0, C), (1, C, C + 333), (2, 0, 300)]),
    "empty_tail": ({0: [(0, 2 * C)], 3: [(0, 2 * C)]}, [(0, 2 * C, 3 * C), (1, 0, 600), (3, 0, 0), (3, 0, 0)]),
    "mid_slab": (
        {0: [(0, 2 * C + 96)], 1: [(0, C + 512)]},
        [(0, 2 * C + 96, 3 * C + 96), (0, 3 * C + 96, 4 * C + 96), (1, C + 512, 2 * C + 512), (2, 0, C)],
    ),
}
for kind in ("dense", "sparse"):
    r = [U + f"test_attention_packed_vs_alone.py::test_attention_packed_vs_alone[{kind}-8x4]"]
    spf = kind == "sparse"

    def one(slot, a):
        attn_sp(r, 128, a, spf, cap_local=1536, indexed=(1536, a), slot=slot, users=4)
        o_proj(r, 128)

    for name, (prefixes, chunks) in CASES.items():
        for slot, (a, b) in [(sl, f) for sl, fs in prefixes.items() for f in fs]:
            for a0 in range(a, b, C):
                one(slot, a0)
                one(slot, a0)
        real = [(sl, a) for sl, a, b in chunks if b > a]
        # packed forward: QKV on 512 rows, per-chunk slice, core, zeros_like/concat, o_proj on 512
        qkv(r, 512)
        g(
            "ttnn.slice",
            PRE + ":124",
            r,
            [T([1, 1, 512, 2304]), L([0, 0, 0, 0]), L([1, 1, 128, 2304])],
            {},
            [T([1, 1, 128, 2304])],
            notes="packed forward chunk_rows(xqkv_fused, k) (starts k*128)",
        )
        if spf:
            g(
                "ttnn.slice",
                PRE + ":124",
                r,
                [T([1, 1, 512, 6144]), L([0, 0, 0, 0]), L([1, 1, 128, 6144])],
                {},
                [T([1, 1, 128, 6144])],
                notes="packed forward chunk_rows(hidden_states, k) for the MSA index branch",
            )
        for sl, a in real:
            attn_sp(r, 128, a, spf, cap_local=1536, indexed=(1536, a), slot=sl, users=4, packed_rows=512)
        empt = len(chunks) - len(real)
        if empt:
            g(
                "ttnn.zeros_like",
                PRE + ":135",
                r,
                [T([1, 16, 128, 128])],
                {},
                [T([1, 16, 128, 128])],
                notes="empty packed chunks get zero rows",
            )
        g(
            "ttnn.concat",
            PRE + ":136",
            r,
            [TL(*([T([1, 16, 128, 128])] * 4))],
            {"dim": L(2)},
            [T([1, 16, 512, 128])],
            notes="re-join 4 packed chunks",
        )
        o_proj(r, 512)
        for _ in range(2):
            for nm in ("k", "v", "index_k"):
                g(
                    "ttnn.slice",
                    U + "test_attention_packed_vs_alone.py:193",
                    r,
                    [T([4, 1, 1536, 128], "BFLOAT8_B", mem=NDS), L([0, 0, 0, 0]), L([4, 1, 1536, 128])],
                    {"memory_config": M()},
                    [T([4, 1, 1536, 128], "BFLOAT8_B")],
                    notes="read_cache: full-cache copy ND-sharded -> DRAM interleaved (k, v, index_k)",
                )

# test_kv_cache_gqa_sp[2x256-8x4]: init_kvpe_cache per-chip [1,1,64,128] bf8; direct writes of [1,1,32,128] bf8
r = [U + "test_kv_cache_gqa_sp_vs_ref.py::test_kv_cache_gqa_sp[2x256-8x4]"]
for kva in (0, 256):
    for _ in range(2):
        upd(
            r,
            T([1, 1, 32, 128], "BFLOAT8_B"),
            1,
            64,
            "BFLOAT8_B",
            0,
            0,
            1,
            kva,
            src=U + "test_kv_cache_gqa_sp_vs_ref.py:70",
        )

# test_msa_sp_cache_read_high_bw_pcc[ik-dtype-params-8x4]
for ik in (False, True):
    for dt, did in (("BFLOAT16", "bf16cache"), ("BFLOAT8_B", "bf8cache")):
        for (cl, npri, capc, slot), pid in (
            ((640, 1, 2, 0), "prior1_cap2_slot0"),
            ((640, 1, 4, 3), "prior1_cap4_slot3"),
            ((640, 3, 6, 1), "prior3_cap6_slot1"),
        ):
            r = [
                U
                + f"test_msa_sp_cache_read_vs_ref.py::test_msa_sp_cache_read_high_bw_pcc[{'ik_tp_dedup' if ik else 'ik_tp_replicated'}-{did}-{pid}-8x4]"
            ]
            nl = slot + 1
            chunk = cl * 8
            cap_local = capc * cl
            cached = npri * chunk
            nch = npri + 1
            for layer in range(nl):
                for c in range(nch):
                    for _ in ("k", "v"):
                        upd(r, T([1, 1, cl, 128]), nl, cap_local, dt, 0, layer, nl, c * chunk)
                    upd(
                        r,
                        T([1, 1, cl, 128]),
                        nl,
                        cap_local // 4 if ik else cap_local,
                        dt,
                        0,
                        layer,
                        nl,
                        c * chunk,
                        tp_axis=1 if ik else None,
                    )
            # reference path
            n_rows = nch * cl
            if dt == "BFLOAT16":
                kin = [T([1, 1, n_rows, 128])] * 3
            else:
                caches = 2 if ik else 3
                for _ in range(caches):
                    g(
                        "ttnn.to_memory_config",
                        U + "test_msa_sp_cache_read_vs_ref.py:227",
                        r,
                        [T([nl, 1, cap_local, 128], dt, mem=NDS), M()],
                        {},
                        [T([nl, 1, cap_local, 128], dt)],
                    )
                    g(
                        "ttnn.slice",
                        U + "test_msa_sp_cache_read_vs_ref.py:228",
                        r,
                        [T([nl, 1, cap_local, 128], dt), L([slot, 0, 0, 0]), L([slot + 1, 1, n_rows, 128])],
                        {},
                        [T([1, 1, n_rows, 128], dt)],
                    )
                if ik:
                    g(
                        "ttnn.typecast",
                        U + "test_msa_sp_cache_read_vs_ref.py:233",
                        r,
                        [T([1, 1, n_rows, 128]), D("BFLOAT8_B")],
                        {},
                        [T([1, 1, n_rows, 128], "BFLOAT8_B")],
                    )
                kin = [T([1, 1, n_rows, 128], dt)] * 3
            for t in kin:
                g(
                    "ttnn.to_memory_config",
                    U + "test_msa_sp_cache_read_vs_ref.py:55",
                    r,
                    [t, M()],
                    {},
                    [t],
                    notes="reference gather: to DRAM (no-op copy if already DRAM)",
                )
                ag(
                    r,
                    t,
                    T([1, 1, n_rows * 8, 128], t["dtype"]),
                    2,
                    0,
                    notes="reference block-cyclic SP gather (MeshConfig.allgather)",
                )
                if t["dtype"] != "BFLOAT16":
                    g(
                        "ttnn.typecast",
                        U + "test_msa_sp_cache_read_vs_ref.py:58",
                        r,
                        [T([1, 1, n_rows * 8, 128], t["dtype"]), D("BFLOAT16")],
                        {},
                        [T([1, 1, n_rows * 8, 128])],
                    )
            indexer(r, cl, n_rows * 8, cached, bc=cl, src_pre=MSA_F, note="; reference path (no kv_len)")
            msa_cache_read(r, cl, cached, cap_local, nl, slot, dt, ik)

# test_msa_sp_cache_read_mid_slab[ik-case-8x4]: cache bf16, num_layers 1, capacity 3*chunk_global
for ik in (False, True):
    for (cl, npri, off), pid in (
        ((640, 1, 0), "slab_aligned"),
        ((640, 1, 32), "mid_block_straddle"),
        ((640, 1, 128), "block_aligned_straddle"),
        ((640, 1, 640), "rotated"),
        ((640, 1, 736), "rotated_straddle"),
        ((128, 0, 0), "cold_1024"),
    ):
        r = [
            U
            + f"test_msa_sp_cache_read_mid_slab_vs_ref.py::test_msa_sp_cache_read_mid_slab[{'ik_tp_dedup' if ik else 'ik_tp_replicated'}-{pid}-8x4]"
        ]
        cg = cl * 8
        cached = npri * cg + off
        cap_local = 3 * cl
        writes = [c * cg for c in range(-(-cached // cg))] + [cached]
        for kva in writes:
            for _ in ("k", "v"):
                upd(r, T([1, 1, cl, 128]), 1, cap_local, "BFLOAT16", 0, 0, 1, kva)
            upd(
                r,
                T([1, 1, cl, 128]),
                1,
                cap_local // 4 if ik else cap_local,
                "BFLOAT16",
                0,
                0,
                1,
                kva,
                tp_axis=1 if ik else None,
            )
        msa_cache_read(r, cl, cached, cap_local, 1, 0, "BFLOAT16", ik)

# test_msa_sp_chunked[chunk640_prior1-8x4]: nocache with q 640/dev over gathered 10240 context (keys 1280/dev)
r = [U + "test_msa_sp_chunked_vs_ref.py::test_msa_sp_chunked[chunk640_prior1-8x4]"]
msa_nocache(r, 640, 5120, 1280)
# test_msa_sp_sharded[chunk640-8x4]
r = [U + "test_msa_sp_sharded_vs_ref.py::test_msa_sp_sharded[chunk640-8x4]"]
ag(r, T([1, 1, 640, 128]), T([1, 1, 5120, 128]), 2, 0, notes="index_k SP gather via MeshConfig.allgather (test)")
g(
    "ttnn.experimental.indexer_score_msa",
    U + "test_msa_sp_sharded_vs_ref.py:77",
    r,
    [T([1, 1, 640, 128]), T([1, 1, 5120, 128])],
    {
        "num_groups": L(1),
        "chunk_start_idx": L(0),
        "scale": L(SCALE),
        "block_size": L(128),
        "program_config": CFG("IndexerScoreProgramConfig", q_chunk_size=64, k_chunk_size=1024, head_group_size=0),
        "seq_shard_axes": L([0]),
    },
    [T([1, 1, 640, 40])],
    conf="inferred",
    notes="raw indexer with mesh-coord per-device chunk_start",
)
msa_nocache(r, 640, 0, 640)

# test_ring_joint_sp_vs_ref[s512/s5120-8x4]
for S in (512, 5120):
    r = [U + f"test_ring_joint_sp_vs_ref.py::test_ring_joint_sp_vs_ref[s{S}-8x4]"]
    ring_joint(
        r,
        S // 8,
        [1, 1, S // 8, 128],
        "BFLOAT16",
        S,
        "BFLOAT16",
        S,
        q_k=(128, 128),
        src=U + "test_ring_joint_sp_vs_ref.py:99",
        note="; test-built q/k/v/pbufs",
    )


# ring-joint cache-read tests (init_kvpe_cache NUM_USERS=2 NUM_LAYERS=2 LAYER_IDX=1 -> cache rows 4; chunk inputs bf8)
def rj_cache(r, cl, nch, prewrite, kv_actual, logical_n, users=(0, 1), meta=False, src_test=None):
    cg = cl * 8
    cap_local = nch * cl
    for u in users:
        for c in range(prewrite):
            for _ in ("k", "v"):
                upd(
                    r,
                    T([1, 1, cl, 128], "BFLOAT8_B"),
                    4,
                    cap_local,
                    "BFLOAT8_B",
                    u,
                    1,
                    2,
                    c * cg,
                    src=U + "test_ring_joint_cache_read_sp_vs_ref.py:110",
                    note="; prewrite",
                )
    for u in users:
        if meta:
            sk = {"slot_idx": RM([1, 1, 1, 1], "UINT32"), "kv_actual_global": RM([1, 1, 1, 1], "UINT32")}
        for _ in ("k", "v"):
            if meta:
                g(
                    "ttnn.experimental.deepseek_prefill.update_padded_kv_cache",
                    DSP + ":78",
                    r,
                    [T([4, 1, cap_local, 128], "BFLOAT8_B", mem=NDS), T([1, 1, cl, 128], "BFLOAT8_B")],
                    {
                        "slot_idx": RM([1, 1, 1, 1], "UINT32"),
                        "kv_actual_global": RM([1, 1, 1, 1], "UINT32"),
                        "layer_idx": L(1),
                        "num_layers": L(2),
                        "cluster_axis": L(0),
                    },
                    [],
                    notes="trace-safe form: slot / kv_actual as 1-element uint32 RM DRAM device scalars" + NDNOTE,
                )
            else:
                upd(r, T([1, 1, cl, 128], "BFLOAT8_B"), 4, cap_local, "BFLOAT8_B", u, 1, 2, kv_actual, src=DSP + ":78")
        ck = {"kv_cache_num_layers": L(2), "kv_cache_layer_idx": L(1)}
        if meta:
            ck.update({"slot_id": RM([1, 1, 1, 1], "UINT32"), "kv_actual_isl_tensor": RM([1, 1, 1, 1], "UINT32")})
        else:
            ck.update({"kv_cache_batch_idx": L(u), "kv_actual_isl": L(kv_actual)})
        ring_joint(
            r,
            cl,
            [4, 1, cap_local, 128],
            "BFLOAT8_B",
            cap_local * 8,
            "BFLOAT8_B",
            logical_n,
            kv_mem=NDS,
            cache_kw=ck,
            src=DSP + ":88",
            note="; dense_sp_attention cache-read (write_chunk=True)",
        )


for (nch, cl), pid in (((2, 32), "2x256"), ((2, 640), "2x5120")):
    for form in ("host", "tensor"):
        r = [U + f"test_ring_joint_cache_read_sp_vs_ref.py::test_ring_joint_cache_read_sp[{form}-{pid}-8x4]"]
        rj_cache(r, cl, nch, nch - 1, (nch - 1) * cl * 8, nch * cl * 8, meta=(form == "tensor"))
for (cl, off), pid in (
    ((32, 32), "2x256_rotated"),
    ((640, 32), "5120_mid_block_straddle"),
    ((640, 640), "5120_rotated"),
    ((640, 736), "5120_rotated_straddle"),
):
    r = [U + f"test_ring_joint_cache_read_sp_vs_ref.py::test_ring_joint_cache_read_sp_mid_slab[{pid}-8x4]"]
    kva = cl * 8 + off
    rj_cache(r, cl, 3, 2, kva, kva + cl * 8)
r = [U + "test_ring_joint_cache_read_sp_vs_ref.py::test_ring_joint_cache_read_metadata_retarget[2x256-8x4]"]
rj_cache(r, 32, 2, 1, 256, 512)
rj_cache(r, 32, 2, 0, 0, 256, meta=True)
rj_cache(r, 32, 2, 0, 256, 512, meta=True)

# test_dense_mlp_vs_ref[s128-8x4]
DM = P + "tt/dense_mlp.py"


def dense_mlp_tp4(r, s, inter_local, gate_src=DM, notes=""):
    for ln in (104, 105):
        g(
            "ttnn.linear",
            gate_src + f":{ln}",
            r,
            [T([1, 1, s, 6144]), T([1, 1, 6144, inter_local])],
            {"dtype": D("BFLOAT16"), "compute_kernel_config": L(None)},
            [T([1, 1, s, inter_local])],
            notes="dense MLP gate/up (TP col-parallel, bf16 weights); x2" + notes,
        )
    g(
        "ttnn.multiply",
        P + "tt/moe/activation.py:76",
        r,
        [T([1, 1, s, inter_local]), T([1, 1, s, inter_local])],
        {"input_tensor_a_activations": UP_SPANS, "input_tensor_b_activations": GATE_SPANS},
        [T([1, 1, s, inter_local])],
        notes="fused clamped swigluoai" + notes,
    )
    g(
        "ttnn.linear",
        gate_src + ":109",
        r,
        [T([1, 1, s, inter_local]), T([1, 1, inter_local, 6144])],
        {"dtype": D("BFLOAT16"), "compute_kernel_config": L(None)},
        [T([1, 1, s, 6144])],
        notes="dense MLP down (row-parallel partial)" + notes,
    )
    rs(
        r,
        T([1, 1, s, 6144]),
        T([1, 1, s, 1536]),
        3,
        1,
        src=DM + ":142",
        notes="dense MLP closing TP reduce-scatter (sharded residual)",
    )


r = [U + "test_dense_mlp_vs_ref.py::test_dense_mlp_vs_ref[s128-8x4]"]
dense_mlp_tp4(r, 128, 3072)

# test_rms_norm_distributed_interleaved[m640/m128-8x4]
NRM = P + "tt/rms_norm.py"
for m in (640, 128):
    r = [U + f"test_norm_vs_ref.py::test_rms_norm_distributed_interleaved[m{m}-8x4]"]
    g(
        "ttnn.rms_norm_pre_all_gather",
        NRM + ":171",
        r,
        [T([1, 1, m, 1536])],
        {"program_config": L(None), "dtype": D("BFLOAT16"), "compute_kernel_config": L(None)},
        [T([1, 1, m, 32])],
        notes="distributed norm stats (interleaved path)",
    )
    ag(
        r,
        T([1, 1, m, 32]),
        T([1, 1, m, 128]),
        3,
        1,
        src=CFGF + ":144",
        notes="RMSNorm._gather_stats via MeshConfig.allgather",
    )
    g(
        "ttnn.rms_norm_post_all_gather",
        NRM + ":179",
        r,
        [T([1, 1, m, 1536]), T([1, 1, m, 128])],
        {
            "program_config": L(None),
            "epsilon": L(1e-6),
            "weight": RM([1, 1, 48, 32]),
            "dtype": D("BFLOAT16"),
            "compute_kernel_config": L(None),
        },
        [T([1, 1, m, 1536])],
    )
    g(
        "ttnn.rms_norm",
        NRM + ":149",
        r,
        [T([1, 1, m, 6144])],
        {"weight": RM([1, 1, 192, 32]), "epsilon": L(1e-6), "compute_kernel_config": L(None)},
        [T([1, 1, m, 6144])],
        notes="single-pass norm on replicated full width (comparison)",
    )


# ---- decoder-level (dense layer) under SP + sharded residual + gather_first ----
def norm_gf(r, s):
    ag(
        r,
        T([1, 1, s, 1536]),
        T([1, 1, s, 6144]),
        3,
        1,
        src=P + "tt/layer.py:160",
        notes="layer pre-norm TP all-gather (gather_first)",
    )
    g(
        "ttnn.rms_norm",
        NRM + ":149",
        r,
        [T([1, 1, s, 6144])],
        {"weight": RM([1, 1, 192, 32]), "epsilon": L(1e-6), "compute_kernel_config": L(None)},
        [T([1, 1, s, 6144])],
    )


def add_res(r, s):
    g(
        "ttnn.add",
        P + "tt/layer.py:27",
        r,
        [T([1, 1, s, 1536]), T([1, 1, s, 1536])],
        {"output_tensor": T([1, 1, s, 1536])},
        [T([1, 1, s, 1536])],
        notes="add_residual in place",
    )


def dense_layer(r, s, inter_local, kv=None, indexed=None):
    norm_gf(r, s)
    if kv is None:
        attn_sp(r, s, 0, False, indexed=indexed)
    else:
        attn_sp(r, s, 0, False, indexed=indexed, **kv)
    o_proj(r, s)
    add_res(r, s)
    norm_gf(r, s)
    dense_mlp_tp4(r, s, inter_local)
    add_res(r, s)


# test_model_sp_dense_vs_ref[s1024-8x4]: 2 dense layers, inter 512 (128/dev), vocab 2048 -> lm_head [6144,512]
r = [U + "test_model_sp_vs_ref.py::test_model_sp_dense_vs_ref[s1024-8x4]"]
for _ in range(2):
    dense_layer(r, 128, 128)
ag(
    r,
    T([1, 1, 128, 1536]),
    T([1, 1, 128, 6144]),
    3,
    1,
    src=P + "tt/model.py:417",
    notes="tail TP gather before final norm",
)
g(
    "ttnn.rms_norm",
    NRM + ":149",
    r,
    [T([1, 1, 128, 6144])],
    {"weight": RM([1, 1, 192, 32]), "epsilon": L(1e-6), "compute_kernel_config": L(None)},
    [T([1, 1, 128, 6144])],
    notes="final norm",
)
g(
    "ttnn.matmul",
    P + "tt/model.py:423",
    r,
    [T([1, 1, 128, 6144]), T([6144, 512], "BFLOAT8_B")],
    {"dtype": D("BFLOAT8_B")},
    [T([1, 1, 128, 512], "BFLOAT8_B")],
    notes="lm_head column-parallel on vocab (2048 -> 512/dev); weight 2-D [hidden, vocab/tp] bf8",
)

# test_prefill_forward_writes_image_rows_to_kv[{vocab_sharded_2d,by_position_1d}-8x4]: TtPrefillRuntime, 1 dense layer, inter 512,
# vocab 1024, chunk 1024 (128/dev), 3 users, indexed RoPE, skip_lm_head
import gen_media as GM

for vid, s2d in (("vocab_sharded_2d", True), ("by_position_1d", False)):
    r = [U + f"test_media_splice_vs_ref.py::test_prefill_forward_writes_image_rows_to_kv[{vid}-8x4]"]
    hs = GM.plan_height([(0, 100, 400), (0, 700, 760)], [(0, 1024)], 8, 128, not s2d)
    if s2d:
        GM.pad_rec(r, G, SK, vocab=1024, hidden=6144)
    for slot in range(3):
        GM.emb_forward(r, G, SK, 1024, s2d, True, {hs} if slot else set(), vocab=1024, hidden=6144)
        dense_layer(r, 128, 128, kv=dict(cap_local=128, slot=slot, users=3), indexed=(128, 0))
