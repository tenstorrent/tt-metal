# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CLIP, Qwen3VlTextEncoder, Gemma(LTX), vision towers."""
from lib import *  # noqa
import lib
from te import optimal_groups, rotate_half

CLIPF = "encoders/clip/model_clip.py"
Q3 = "encoders/qwen3vl/model_qwen3vl.py"
VIS = "encoders/vision.py"
Q25V = "encoders/qwen25vl/vision_qwen25vl.py"
Q3V = "encoders/qwen3vl/vision_qwen3vl.py"
GM = "encoders/gemma/model_gemma.py"
GFE = "encoders/gemma/feature_extractor.py"
GEC = "encoders/gemma/embeddings_connector.py"
NORM = "layers/normalization.py"
CLIP_CK = ckc("HiFi4", False, True, True, kind="init_device_compute_kernel_config")


# ============================================================ CLIP
def clip_direct_ag(ctx, shape, tp, s, cnt, memcfg=False):
    out = list(shape)
    out[3] *= tp
    kw = {
        "dim": lit(3),
        "persistent_output_buffer": lit("ping-pong persistent"),
        "memory_config": M(DRAM) if memcfg else None,
    }
    rec(
        ctx,
        "ttnn.experimental.all_gather_async",
        s,
        [T(shape)],
        kw,
        [T(out)],
        count_hint=cnt,
        notes="direct all_gather_async call: no cluster_axis/topology/num_links passed (op defaults); gathers the "
        "TP-fractured hidden dim",
        multi_device=True,
        ccl={
            "cluster_axis": None,
            "topology": "default (not passed)",
            "num_links": "default (not passed)",
            "dim": 3,
            "ring_size": tp,
        },
    )
    return out


def clip_embeddings(ctx, D, B, S, cnt="once"):
    embedding(ctx, src(CLIPF, "ttnn.embedding", 1), [B, S], [49408, D], U32, TILE, count=cnt)
    tarange(ctx, 0, S, U32, TILE, cnt, caller=src(CLIPF, "tensor.arange("))
    unsq(ctx, src(CLIPF, "position_ids = ttnn.unsqueeze(position_ids, 0)"), [S], 0, U32, cnt)
    embedding(ctx, src(CLIPF, "ttnn.embedding", 2), [1, S], [77, D], U32, TILE, count=cnt)
    binop(ctx, "ttnn.add", src(CLIPF, "ttnn.embedding", 2), [B, S, D], [1, S, D], count=cnt)


def clip_mask(ctx, B, S, cnt="once"):
    s = src(CLIPF, "def create_4d_causal_attention_mask")
    tfull(ctx, [1, 1, S, S], float("-inf"), BF16, TILE, cnt, caller=s)
    lib.ttri(ctx, "triu", [1, 1, S, S], BF16, 1, cnt, caller=s)
    op(ctx, "ttnn.expand", s, [T([1, 1, S, S]), lit([B, 1, S, S])], {}, [T([B, 1, S, S])], cnt)


def clip_layer(ctx, D, FF, H, act, B, S, tp, tpa, cnt):
    ln = src(CLIPF, "hidden_states = ttnn.layer_norm(", 1)
    op(
        ctx,
        "ttnn.layer_norm",
        ln,
        [T([B, S, D])],
        {"weight": T([D]), "bias": T([D])},
        [T([B, S, D])],
        cnt,
        notes="no epsilon/compute_kernel_config passed (defaults)",
    )
    Dl = D // tp
    Hl = H // tp
    hd = D // H
    for nm in ("q", "k", "v"):
        if tp > 1:
            colp(ctx, [B, S, D], D, D, tpa, True, BF16, CLIP_CK, count=cnt, notes=f"CLIPAttention.{nm}_proj")
        else:
            lin(ctx, [B, S, D], D, D, True, BF16, CLIP_CK, count=cnt, notes=f"CLIPAttention.{nm}_proj (Linear)")
    binop(ctx, "ttnn.multiply", src(CLIPF, "q = q * self.scale"), [B, S, Dl], hd**-0.5, count=cnt)
    for i in range(3):
        reshape(
            ctx,
            src(CLIPF, "q = ttnn.reshape(q, (batch_size, seq_length, num_local_heads, self.head_dim))"),
            [B, S, Dl],
            [B, S, Hl, hd],
            count=cnt,
        )
        op(
            ctx,
            "ttnn.transpose",
            src(CLIPF, "q = ttnn.transpose(q, 1, 2)"),
            [T([B, S, Hl, hd]), lit(1), lit(2)],
            {},
            [T([B, Hl, S, hd])],
            cnt,
        )
    sm = src(CLIPF, "scores = ttnn.matmul(")
    op(ctx, "ttnn.transpose", sm, [T([B, Hl, S, hd]), lit(-2), lit(-1)], {}, [T([B, Hl, hd, S])], cnt)
    op(
        ctx,
        "ttnn.matmul",
        sm,
        [T([B, Hl, S, hd]), T([B, Hl, hd, S])],
        {"compute_kernel_config": CLIP_CK},
        [T([B, Hl, S, S])],
        cnt,
    )
    binop(
        ctx, "ttnn.add", src(CLIPF, "scores = scores + causal_attention_mask"), [B, Hl, S, S], [B, 1, S, S], count=cnt
    )
    op(
        ctx,
        "ttnn.softmax",
        src(CLIPF, "attn_weights = ttnn.softmax("),
        [T([B, Hl, S, S])],
        {"dim": lit(-1), "compute_kernel_config": CLIP_CK, "numeric_stable": lit(True)},
        [T([B, Hl, S, S])],
        cnt,
    )
    op(
        ctx,
        "ttnn.matmul",
        src(CLIPF, "attn_output = ttnn.matmul(attn_weights, v"),
        [T([B, Hl, S, S]), T([B, Hl, S, hd])],
        {"compute_kernel_config": CLIP_CK},
        [T([B, Hl, S, hd])],
        cnt,
    )
    op(
        ctx,
        "ttnn.transpose",
        src(CLIPF, "attn_output = ttnn.transpose(attn_output, 1, 2)"),
        [T([B, Hl, S, hd]), lit(1), lit(2)],
        {},
        [T([B, S, Hl, hd])],
        cnt,
    )
    reshape(
        ctx,
        src(CLIPF, "attn_output = ttnn.reshape(attn_output, (1, batch_size, seq_length"),
        [B, S, Hl, hd],
        [1, B, S, Dl],
        count=cnt,
    )
    a = [1, B, S, Dl]
    if tp > 1:
        a = clip_direct_ag(ctx, a, tp, src(CLIPF, "attn_output = ttnn.experimental.all_gather_async("), cnt)
        colp(ctx, a, D, D, tpa, True, BF16, CLIP_CK, count=cnt, notes="CLIPAttention.o_proj")
        clip_direct_ag(ctx, [1, B, S, Dl], tp, src(CLIPF, "dense_out = ttnn.experimental.all_gather_async("), cnt)
    else:
        lin(ctx, a, D, D, True, BF16, CLIP_CK, count=cnt, notes="CLIPAttention.o_proj (Linear)")
    reshape(
        ctx,
        src(CLIPF, "dense_out = ttnn.reshape(dense_out, tuple(dense_out_shape), dense_out.shape)"),
        [1, B, S, D],
        [1, B, S, D],
        count=cnt,
    )
    reshape(
        ctx,
        src(CLIPF, "return ttnn.reshape(dense_out, tuple(dense_out.shape)[1:])"),
        [1, B, S, D],
        [B, S, D],
        count=cnt,
    )
    binop(ctx, "ttnn.add", src(CLIPF, "hidden_states = residual + attn_output"), [B, S, D], [B, S, D], count=cnt)
    op(
        ctx,
        "ttnn.layer_norm",
        src(CLIPF, "hidden_states = ttnn.layer_norm(", 2),
        [T([B, S, D])],
        {"weight": T([D]), "bias": T([D])},
        [T([B, S, D])],
        cnt,
        notes="no epsilon/compute_kernel_config passed (defaults)",
    )
    if tp > 1:
        colp(ctx, [B, S, D], D, FF, tpa, True, BF16, CLIP_CK, act=act, count=cnt, notes="ParallelFeedForward.ff1")
        o = rowp(ctx, [B, S, FF // tp], FF, D, tpa, True, BF16, CLIP_CK, count=cnt, notes="ParallelFeedForward.ff2")
    else:
        lin(ctx, [B, S, D], D, FF, True, BF16, CLIP_CK, act=act, count=cnt, notes="FeedForward.ff1 (Linear)")
        o = lin(ctx, [B, S, FF], FF, D, True, BF16, CLIP_CK, count=cnt, notes="FeedForward.ff2 (Linear)")
    o4 = unsq(ctx, src(CLIPF, "mlp_output_fractured = ttnn.unsqueeze(mlp_output_fractured, 0)"), o, 0, count=cnt)
    if tp > 1:
        o4 = clip_direct_ag(
            ctx, o4, tp, src(CLIPF, "mlp_output = ttnn.experimental.all_gather_async("), cnt, memcfg=True
        )
    sq(ctx, src(CLIPF, "mlp_output = ttnn.squeeze(mlp_output, 0)"), o4, 0, count=cnt)
    binop(ctx, "ttnn.add", src(CLIPF, "hidden_states = residual + mlp_output"), [B, S, D], [B, S, D], count=cnt)


def clip_full(ctx, D, FF, H, L, act, B, S, tp, tpa, final=True, proj=None, emb=True, layers=True):
    if emb:
        clip_embeddings(ctx, D, B, S)
    if layers:
        clip_mask(ctx, B, S)
        clip_layer(ctx, D, FF, H, act, B, S, tp, tpa, f"per layer x {L}")
    if final:
        op(
            ctx,
            "ttnn.layer_norm",
            src(CLIPF, "normalized_final_state = ttnn.layer_norm("),
            [T([B, S, D])],
            {"weight": T([D]), "bias": T([D]), "epsilon": lit(1e-5), "compute_kernel_config": CLIP_CK},
            [T([B, S, D])],
            "once",
        )
    if proj:
        s = src(CLIPF, "text_projection_transposed = ttnn.transpose(self.text_projection.data, -2, -1)")
        op(ctx, "ttnn.transpose", s, [T([proj, D]), lit(-2), lit(-1)], {}, [T([D, proj])], "once")
        op(
            ctx,
            "ttnn.matmul",
            src(CLIPF, "out = ttnn.matmul(out, text_projection_transposed"),
            [T([B, D]), T([D, proj])],
            {"compute_kernel_config": CLIP_CK},
            [T([B, proj])],
            "once",
            notes="pooled EOS rows gathered on host then re-uploaded [B, D]",
        )


# ============================================================ Qwen3VlTextEncoder (model_qwen3vl.py)
Q3_RMS_CK = HIFI4_WH


def q3_text(ctx, c, S, masked, tpa, fsdp, taps, rows_note="", embed=True):
    """Qwen3VlTextEncoder.forward; ids [1,S] uint32 RM; pos_embeds host [1,1,S,hd]."""
    tp = ctx.axis_size(tpa)
    E, FF, H, KV, hd, L, V = c["E"], c["FF"], c["H"], c["KV"], c["hd"], c["L"], c["V"]
    oc, os_, _ = optimal_groups(KV, H // KV, tp)
    ph = oc * os_
    Hl, KVl = ph // tp, oc // tp
    nqkv = (ph + 2 * oc) * hd
    cnt = f"per layer x {L}"
    P = S
    bias = None
    if masked:
        P = -(-S // 32) * 32 if S < 128 else -(-S // 128) * 128
        sb = lambda p: src(Q3, p)  # noqa
        if P != S:
            op(
                ctx,
                "ttnn.pad",
                sb("input_ids = ttnn.pad(input_ids"),
                [T([1, S], U32, RM), lit([[0, P - S]])],
                {"value": lit(0)},
                [T([1, P], U32, RM)],
                "once",
            )
        sp_ = src(Q3, "def prepare_attention_bias")
        reshape(ctx, sp_, [1, P], [1, 1, 1, P], count="once")
        op(ctx, "ttnn.expand", sp_, [T([1, 1, 1, P]), lit([-1, -1, P, -1])], {}, [T([1, 1, P, P])], "once")
        lib.ttri(ctx, "tril", [1, 1, P, P], BF16, 0, "once", caller=sp_)
        binop(ctx, "ttnn.subtract", sp_, [1, 1, P, P], 1.0, count="once")
        binop(ctx, "ttnn.multiply", sp_, [1, 1, P, P], float("inf"), count="once")
        typecast(ctx, sp_, [1, 1, P, P], BF16, BF4, "once")
        bias = [1, 1, P, P]
    if embed:
        x = embedding(
            ctx,
            src("layers/embeddings.py", "return ttnn.embedding(x, self.weight.data, layout=ttnn.TILE_LAYOUT"),
            [1, P],
            [V, E // tp],
            U32,
            RM,
            count="once",
        )
    if embed and tp > 1:
        ag(
            ctx,
            x,
            -1,
            tpa,
            persistent=False,
            caller=src(Q3, "input_embeds = self._ccl_manager.all_gather("),
            count="once",
        )
        clone(ctx, src(Q3, "input_embeds = ttnn.clone(input_embeds)"), [1, P, E], count="once")
    x = [1, P, E]
    rms_s = src(Q3, "return super().forward(x, compute_kernel_config=self._compute_kernel_config")
    rms(ctx, rms_s, x, c["eps"], ck=Q3_RMS_CK, count=cnt)
    colp(ctx, x, E, nqkv, tpa, False, BF16, None, fsdp_axis=fsdp, count=cnt, notes="Qwen3VlAttention.qkv_proj")
    x4 = unsq(ctx, src(Q3, "ttnn.unsqueeze(x, 1),"), [1, P, nqkv // tp], 1, count=cnt)
    q, k = [1, Hl, P, hd], [1, KVl, P, hd]
    op(
        ctx,
        "ttnn.experimental.nlp_create_qkv_heads",
        src(Q3, "q, k, v = ttnn.experimental.nlp_create_qkv_heads("),
        [T(x4)],
        {
            "num_heads": lit(Hl),
            "num_kv_heads": lit(KVl),
            "transpose_k_heads": lit(False),
            "memory_config": M(DRAM),
            "runtime_rows": lit(False),
        },
        [T(q), T(k), T(k)],
        cnt,
    )
    rms(ctx, rms_s, q, c["eps"], ck=Q3_RMS_CK, count=cnt)
    rms(ctx, rms_s, k, c["eps"], ck=Q3_RMS_CK, count=cnt)
    sr = src(Q3, "return x * cos + rotate_half(x) * sin")
    for t in (q, k):
        binop(ctx, "ttnn.multiply", sr, t, [1, 1, P, hd], count=cnt)
        rotate_half(
            ctx,
            src(Q3, "x1 = x[..., : x.shape[-1] // 2]"),
            src(Q3, "return ttnn.concat([ttnn.neg(x2), x1], dim=-1)"),
            t,
            cnt,
        )
        binop(ctx, "ttnn.multiply", sr, t, [1, 1, P, hd], count=cnt)
        binop(ctx, "ttnn.add", sr, t, t, count=cnt)
    sdpa(
        ctx,
        src(Q3, "x = ttnn.transformer.scaled_dot_product_attention("),
        q,
        k,
        k,
        mask=bias,
        causal=bias is None,
        qc=min(P, 128),
        kc=min(P, 512),
        ck=HIFI4_WH,
        count=cnt,
        mask_dtype=BF4,
    )
    op(
        ctx,
        "ttnn.transformer.concatenate_heads",
        src(Q3, "x = ttnn.transformer.concatenate_heads(x"),
        [T(q)],
        {"runtime_rows": lit(False)},
        [T([1, P, Hl * hd])],
        cnt,
    )
    sag = src(Q3, "x, dim=-1, mesh_axis=self._tp_axis, use_hyperparams=True, hyperparam_rows=self._row_capacity")
    a = ag(ctx, [1, P, Hl * hd], -1, tpa, persistent=False, caller=sag, count=cnt)
    o = colp(ctx, a, ph * hd, E, tpa, False, BF16, None, fsdp_axis=fsdp, count=cnt, notes="Qwen3VlAttention.o_proj")
    ag(ctx, o, -1, tpa, persistent=False, caller=sag, count=cnt)
    binop(ctx, "ttnn.add", src(Q3, "x = x + residual"), x, x, count=cnt)
    rms(ctx, rms_s, x, c["eps"], ck=Q3_RMS_CK, count=cnt)
    g = colp(ctx, x, E, FF, tpa, False, BF16, None, fsdp_axis=fsdp, count=cnt, notes="Qwen3VlMLP.gate_proj")
    sm = src(Q3, "x = self.act_fn(self.gate_proj.forward(x, matmul_config=up_config)) * self.up_proj.forward(")
    unary(ctx, "ttnn.silu", sm, g, count=cnt)
    colp(ctx, x, E, FF, tpa, False, BF16, None, fsdp_axis=fsdp, count=cnt, notes="Qwen3VlMLP.up_proj")
    binop(ctx, "ttnn.multiply", sm, g, g, count=cnt)
    o = rowp(ctx, g, FF, E, tpa, False, BF16, None, fsdp_axis=fsdp, count=cnt, notes="Qwen3VlMLP.down_proj")
    ag(ctx, o, -1, tpa, persistent=False, caller=sag, count=cnt)
    binop(ctx, "ttnn.add", src(Q3, "return x + residual"), x, x, count=cnt)
    if not taps and embed:
        rms(ctx, rms_s, x, c["eps"], ck=Q3_RMS_CK, count="once (final norm)")
    if P != S:
        getitem(
            ctx,
            src(Q3, "captured = [x[:, :seq_len, :] for x in captured]"),
            x,
            [None, (0, S), None],
            count=f"x {taps or 1}",
        )
    return x


def q3_rotate_half_test(ctx, heads, rows, hd=128):
    """tests/unit/test_qwen3vl_dynamic_length.py::test_rotate_half_matmul."""
    x = [1, heads, rows, hd]
    rotate_half(
        ctx,
        src(Q3, "x1 = x[..., : x.shape[-1] // 2]"),
        src(Q3, "return ttnn.concat([ttnn.neg(x2), x1], dim=-1)"),
        x,
        "once",
    )
    gx, gy = ctx.mm_grid
    op(
        ctx,
        "ttnn.experimental.minimal_matmul",
        src(Q3, "def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:"),
        [],
        {
            "input_tensor": T(x),
            "weight_tensor": T([hd, hd]),
            "config": cfg(
                "MinimalMatmulConfig",
                M_block_size=8,
                K_block_size=hd // 32,
                N_block_size=2,
                subblock_h=2,
                subblock_w=2,
                compute_with_storage_grid_size=[gx, gy],
            ),
            "compute_kernel_config": ckc("HiFi4", False, None, None, kind="init_device_compute_kernel_config"),
        },
        [T(x)],
        "once",
        notes="_MatmulRotateHalf: rotate_half as x @ R (signed permutation)",
    )


# ============================================================ vision towers (encoders/vision.py)
def vis_attention(ctx, N, hidden, heads, tpa, lin_ck, cos_hd, cu_blocks, cnt, seq_scale=None):
    tp = ctx.axis_size(tpa) if tpa is not None else 1
    hd = hidden // heads
    phd = -(-hd // 32) * 32
    inner = heads * phd
    Hl = heads // tp
    li = Hl * phd
    if tp > 1:
        colp(ctx, [N, hidden], hidden, 3 * inner, tpa, True, BF16, lin_ck, count=cnt, notes="VisionAttention.qkv")
    else:
        lin(ctx, [N, hidden], hidden, 3 * inner, True, BF16, lin_ck, count=cnt, notes="VisionAttention.qkv (Linear)")
    reshape(
        ctx,
        src(VIS, "qkv = ttnn.reshape(qkv, (1, 1, seq_len, 3 * self.local_inner))"),
        [N, 3 * li],
        [1, 1, N, 3 * li],
        count=cnt,
    )
    q = [1, Hl, N, phd]
    op(
        ctx,
        "ttnn.experimental.nlp_create_qkv_heads",
        src(VIS, "q, k, v = ttnn.experimental.nlp_create_qkv_heads("),
        [T([1, 1, N, 3 * li])],
        {"num_heads": lit(Hl), "num_kv_heads": lit(Hl), "transpose_k_heads": lit(False), "memory_config": M(DRAM)},
        [T(q), T(q), T(q)],
        cnt,
    )
    for nm in ("cos", "sin"):
        reshape(
            ctx,
            src(VIS, f"{nm} = ttnn.reshape({nm}, (1, 1, {nm}.shape[-2], {nm}.shape[-1]))"),
            [N, cos_hd],
            [1, 1, N, cos_hd],
            count=cnt,
        )
    for i in range(2):
        op(
            ctx,
            "ttnn.experimental.rotary_embedding_llama",
            src(VIS, "q = ttnn.experimental.rotary_embedding_llama("),
            [T(q), T([1, 1, N, cos_hd]), T([1, 1, N, cos_hd]), T([1, 1, 32, 32])],
            {"is_decode_mode": lit(False), "compute_kernel_config": HIFI4_WH},
            [T(q)],
            cnt,
        )
    tiles = -(-N // 32) * 32
    extra = None
    if cu_blocks > 1:
        extra = {"cu_window_seqlens": T([cu_blocks + 1], U32, RM)}
    sdpa(
        ctx,
        src(VIS, "attn = ttnn.transformer.scaled_dot_product_attention(", 2 if cu_blocks > 1 else 1),
        q,
        q,
        q,
        causal=False,
        scale=hd**-0.5,
        qc=min(tiles, 64),
        kc=min(tiles, 960),
        ck=HIFI4_WH,
        count=cnt,
        extra=extra,
        notes=f"{'windowed (cu_window_seqlens, %d blocks)' % cu_blocks if cu_blocks > 1 else 'single block'}; "
        f"head_dim {hd} zero-padded to {phd}",
    )
    op(
        ctx,
        "ttnn.experimental.nlp_concat_heads",
        src(VIS, "attn = ttnn.experimental.nlp_concat_heads(attn"),
        [T(q)],
        {"memory_config": M(DRAM)},
        [T([1, 1, N, li])],
        cnt,
    )
    reshape(ctx, src(VIS, "attn = ttnn.reshape(attn, (seq_len, self.local_inner))"), [1, 1, N, li], [N, li], count=cnt)
    row_seq(ctx, [N, li], inner, hidden, tpa, lin_ck, cnt, "VisionAttention.proj")


def row_seq(ctx, xs, Ktot, N, tpa, lin_ck, cnt, nm):
    """vision.py row_parallel_seq_forward."""
    tp = ctx.axis_size(tpa) if tpa is not None else 1
    if tp == 1:
        return lin(ctx, xs, Ktot, N, True, BF16, lin_ck, count=cnt, notes=f"{nm} (Linear)")
    rows = xs[0]
    reshape(ctx, src(VIS, "return ttnn.reshape(x, (1, x.shape[0], x.shape[1])), True"), xs, [1] + xs, count=cnt)
    npad = (-rows) % (tp * 32)
    x3 = [1, rows + npad, xs[1]]
    if npad:
        op(
            ctx,
            "ttnn.pad",
            src(VIS, "x = ttnn.pad(x, [(0, 0), (0, npad), (0, 0)], value=0.0)"),
            [T([1] + xs), lit([[0, 0], [0, npad], [0, 0]])],
            {"value": lit(0.0)},
            [T(x3)],
            cnt,
        )
    o = rowp(ctx, x3, Ktot, N, tpa, True, BF16, lin_ck, count=cnt, notes=nm, rs_dim=-2)
    o = ag(ctx, o, 1, tpa, persistent=False, caller=src(VIS, "out = p.ccl_manager.all_gather(out, dim=1"), count=cnt)
    if npad:
        getitem(ctx, src(VIS, "out = out[:, :rows, :]"), o, [None, (0, rows), None], count=cnt)
    reshape(
        ctx,
        src(VIS, "return ttnn.reshape(x, (x.shape[-2], x.shape[-1])) if added else x"),
        [1, rows, N],
        [rows, N],
        count=cnt,
    )


def row_fwd(ctx, xs, Ktot, N, tpa, lin_ck, cnt, nm):
    """vision.py row_parallel_forward (mergers)."""
    tp = ctx.axis_size(tpa) if tpa is not None else 1
    if tp == 1:
        return lin(ctx, xs, Ktot, N, True, BF16, lin_ck, count=cnt, notes=f"{nm} (Linear)")
    reshape(ctx, src(VIS, "return ttnn.reshape(x, (1, x.shape[0], x.shape[1])), True"), xs, [1] + xs, count=cnt)
    o = rowp(ctx, [1] + xs, Ktot, N, tpa, True, BF16, lin_ck, count=cnt, notes=nm)
    o = ag(ctx, o, -1, tpa, persistent=False, caller=src(VIS, "out = p.ccl_manager.all_gather(", 1), count=cnt)
    reshape(ctx, src(VIS, "return ttnn.reshape(x, (x.shape[-2], x.shape[-1])) if added else x"), o, o[1:], count=cnt)


def q25_tower(ctx, N, tpa, ntok_out):
    """Qwen2.5-VL vision tower (vision_qwen25vl.py), N padded patches."""
    tp = ctx.axis_size(tpa) if tpa is not None else 1
    hid, heads, depth, inter, out_h = 1280, 16, 32, 3420, 3584
    pinter = -(-inter // (32 * tp)) * (32 * tp)
    ck = LIN_F32
    lin(ctx, [N, 1176], 1176, hid, False, BF16, None, count="once", notes="VisionPatchEmbed.proj (Linear, default ckc)")
    typecast(
        ctx,
        src(Q25V, "hidden_states = ttnn.typecast(self.patch_embed.forward(patches), ttnn.float32)"),
        [N, hid],
        BF16,
        F32,
        "once",
    )
    cnt = f"per block x {depth}"
    sb = lambda p: src(Q25V, p)  # noqa
    rms(
        ctx,
        src(NORM, "return ttnn.experimental.dit_rms_norm_unary_fused("),
        [N, hid],
        1e-6,
        d=F32,
        count=f"2 per block x {depth}",
    )
    typecast(
        ctx,
        sb("x = ttnn.typecast(self.norm1.forward(hidden_states), ttnn.bfloat16)"),
        [N, hid],
        F32,
        BF16,
        f"2 per block x {depth}",
    )
    # 28 windowed layers + 4 full-attention layers; padding forms its own block in both
    vis_attention(ctx, N, hid, heads, tpa, ck, 96, 3, f"per block x {depth}")
    typecast(
        ctx,
        sb("hidden_states = hidden_states + ttnn.typecast(x, ttnn.float32)"),
        [N, hid],
        BF16,
        F32,
        f"2 per block x {depth}",
    )
    binop(
        ctx,
        "ttnn.add",
        sb("hidden_states = hidden_states + ttnn.typecast(x, ttnn.float32)"),
        [N, hid],
        [N, hid],
        F32,
        F32,
        count=f"2 per block x {depth}",
    )
    if tp > 1:
        colp(
            ctx,
            [N, hid],
            hid,
            pinter,
            tpa,
            True,
            BF16,
            ck,
            count=f"2 per block x {depth}",
            notes="Qwen25VlVisionMLP.gate_proj / up_proj",
        )
    else:
        lin(ctx, [N, hid], hid, pinter, True, BF16, ck, count=f"2 per block x {depth}", notes="gate/up (Linear)")
    sm = sb("x = ttnn.silu(self.gate_proj.forward(x)) * self.up_proj.forward(x)")
    unary(ctx, "ttnn.silu", sm, [N, pinter // tp], count=cnt)
    binop(ctx, "ttnn.multiply", sm, [N, pinter // tp], [N, pinter // tp], count=cnt)
    row_seq(ctx, [N, pinter // tp], pinter, hid, tpa, ck, cnt, "Qwen25VlVisionMLP.down_proj")
    # merger
    ms = 4 * hid
    T_ = N // 4
    rms(
        ctx,
        src(NORM, "return ttnn.experimental.dit_rms_norm_unary_fused("),
        [N, hid],
        1e-6,
        d=F32,
        count="once (merger)",
    )
    typecast(ctx, sb("x = ttnn.typecast(self.norm.forward(x), ttnn.bfloat16)"), [N, hid], F32, BF16, "once")
    to_layout(ctx, sb("x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)"), [N, hid], BF16, TILE, RM, "once")
    reshape(ctx, sb("x = ttnn.reshape(x, (-1, self.merged_size))"), [N, hid], [T_, ms], BF16, RM, "once")
    to_layout(ctx, sb("x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)"), [T_, ms], BF16, RM, TILE, "once")
    if tp > 1:
        colp(ctx, [T_, ms], ms, ms, tpa, True, BF16, ck, count="once", notes="merger.linear_fc1")
    else:
        lin(ctx, [T_, ms], ms, ms, True, BF16, ck, count="once", notes="merger.linear_fc1 (Linear)")
    unary(
        ctx,
        "ttnn.gelu",
        sb("return row_parallel_forward(self.linear_fc2, ttnn.gelu(self.linear_fc1.forward(x)), self._p)"),
        [T_, ms // tp],
        count="once",
    )
    row_fwd(ctx, [T_, ms // tp], ms, out_h, tpa, ck, "once", "merger.linear_fc2")
    embedding(
        ctx,
        sb("merged = ttnn.embedding(reverse_index, merged, layout=ttnn.TILE_LAYOUT)"),
        [1, ntok_out],
        [T_, out_h],
        U32,
        RM,
        BF16,
        TILE,
        "once",
    )
    reshape(
        ctx,
        sb("return ttnn.reshape(merged, (merged.shape[-2], merged.shape[-1]))"),
        [1, ntok_out, out_h],
        [ntok_out, out_h],
        count="once",
    )


def q3_vis_block(ctx, N, hidden, heads, inter, tpa, lin_ck, blocks, cnt):
    """Qwen3VlVisionBlock.forward (LayerNorm pre-norm, gelu_tanh MLP)."""
    tp = ctx.axis_size(tpa) if tpa is not None else 1
    ln = src(NORM, "return ttnn.layer_norm(")
    hd = hidden // heads
    phd = -(-hd // 32) * 32
    op(
        ctx,
        "ttnn.layer_norm",
        ln,
        [T([N, hidden])],
        {"weight": T([1, hidden]), "bias": T([1, hidden]), "epsilon": lit(1e-6), "compute_kernel_config": LN_CKC},
        [T([N, hidden])],
        cnt.replace("per", "2 per"),
    )
    vis_attention(ctx, N, hidden, heads, tpa, lin_ck, phd, blocks, cnt)
    binop(
        ctx,
        "ttnn.add",
        src(Q3V, "hidden_states = hidden_states + self.attn.forward("),
        [N, hidden],
        [N, hidden],
        count=cnt,
    )
    if tp > 1:
        colp(
            ctx,
            [N, hidden],
            hidden,
            inter,
            tpa,
            True,
            BF16,
            lin_ck,
            act="gelu_tanh",
            count=cnt,
            notes="Qwen3VlVisionMLP.linear_fc1",
        )
    else:
        lin(
            ctx,
            [N, hidden],
            hidden,
            inter,
            True,
            BF16,
            lin_ck,
            act="gelu_tanh",
            count=cnt,
            notes="Qwen3VlVisionMLP.linear_fc1 (Linear)",
        )
    row_seq(ctx, [N, inter // tp], inter, hidden, tpa, lin_ck, cnt, "Qwen3VlVisionMLP.linear_fc2")
    binop(
        ctx,
        "ttnn.add",
        src(Q3V, "return hidden_states + self.mlp.forward(self.norm2.forward(hidden_states))"),
        [N, hidden],
        [N, hidden],
        count=cnt,
    )


def q3_vis_merger(ctx, N, hidden, out_h, tpa, lin_ck, postshuffle, cnt):
    tp = ctx.axis_size(tpa) if tpa is not None else 1
    ms = 4 * hidden
    T_ = N // 4
    ln = src(NORM, "return ttnn.layer_norm(")
    srt = lambda p: src(Q3V, p)  # noqa

    def resh(shape_in, shape_out):
        to_layout(ctx, srt("rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)"), shape_in, BF16, TILE, RM, cnt)
        reshape(ctx, srt("view = ttnn.reshape(rm, shape)"), shape_in, shape_out, BF16, RM, cnt)
        to_layout(ctx, srt("out = ttnn.to_layout(view, ttnn.TILE_LAYOUT)"), shape_out, BF16, RM, TILE, cnt)

    if postshuffle:
        resh([N, hidden], [T_, ms])
        op(
            ctx,
            "ttnn.layer_norm",
            ln,
            [T([T_, ms])],
            {"weight": T([1, ms]), "bias": T([1, ms]), "epsilon": lit(1e-6), "compute_kernel_config": LN_CKC},
            [T([T_, ms])],
            cnt,
        )
    else:
        op(
            ctx,
            "ttnn.layer_norm",
            ln,
            [T([N, hidden])],
            {"weight": T([1, hidden]), "bias": T([1, hidden]), "epsilon": lit(1e-6), "compute_kernel_config": LN_CKC},
            [T([N, hidden])],
            cnt,
        )
        resh([N, hidden], [T_, ms])
    if tp > 1:
        colp(ctx, [T_, ms], ms, ms, tpa, True, BF16, lin_ck, count=cnt, notes="merger.linear_fc1")
    else:
        lin(ctx, [T_, ms], ms, ms, True, BF16, lin_ck, count=cnt, notes="merger.linear_fc1 (Linear)")
    unary(
        ctx,
        "ttnn.gelu",
        srt("return row_parallel_forward(self.linear_fc2, ttnn.gelu(self.linear_fc1.forward(x)), self._p)"),
        [T_, ms // tp],
        count=cnt,
    )
    row_fwd(ctx, [T_, ms // tp], ms, out_h, tpa, lin_ck, cnt, "merger.linear_fc2")
    if tp > 1:
        clone(ctx, srt("return ttnn.clone(x)"), [T_, out_h], count=cnt)


# ============================================================ Gemma-3 (LTX)
def gemma_pair(ctx, S=1024):
    tpa = 1
    tp = ctx.axis_size(tpa)
    E, FF, H, KV, hd, L, V = 3840, 15360, 16, 8, 256, 48, 262208
    Hl, KVl = H // tp, KV // tp
    ck = LIN_DEF
    cnt = f"per layer x {L}"
    embedding(
        ctx,
        src("layers/embeddings.py", "return ttnn.embedding(x, self.weight.data, layout=ttnn.TILE_LAYOUT"),
        [1, S],
        [V, E],
        U32,
        RM,
        count="once per prompt",
    )
    binop(
        ctx,
        "ttnn.multiply",
        src(GM, "hidden_states = ttnn.multiply(hidden_states, math.sqrt(self.config.hidden_size))"),
        [1, S, E],
        math.sqrt(E),
        count="once per prompt",
    )
    x = [1, S, E]
    rs_ = src(NORM, "return ttnn.experimental.dit_rms_norm_unary_fused(")
    rms(ctx, rs_, x, 1e-6, count=f"4 per layer x {L}", notes="GemmaRMSNorm (input/post-attn/pre-ff/post-ff)")
    colp(ctx, x, E, (H + 2 * KV) * hd, tpa, False, BF16, ck, count=cnt, notes="GemmaAttention.wqkv")
    nq = (H + 2 * KV) * hd // tp
    reshape(
        ctx,
        src(GM, "qkv = ttnn.reshape(qkv, (qkv.shape[0], 1, qkv.shape[1], qkv.shape[2]))"),
        [1, S, nq],
        [1, 1, S, nq],
        count=cnt,
    )
    q, k = [1, Hl, S, hd], [1, KVl, S, hd]
    op(
        ctx,
        "ttnn.experimental.nlp_create_qkv_heads",
        src(GM, "q, k, v = ttnn.experimental.nlp_create_qkv_heads("),
        [T([1, 1, S, nq])],
        {"num_heads": lit(Hl), "num_kv_heads": lit(KVl), "transpose_k_heads": lit(False)},
        [T(q), T(k), T(k)],
        cnt,
    )
    rms(ctx, rs_, q, 1e-6, count=cnt, notes="q_norm (per head)")
    rms(ctx, rs_, k, 1e-6, count=cnt, notes="k_norm (per head)")
    for t in (q, k):
        op(
            ctx,
            "ttnn.experimental.rotary_embedding_hf",
            src(GM, "q = ttnn.experimental.rotary_embedding_hf(q, cos, sin"),
            [T(t), T([1, 1, S, hd]), T([1, 1, S, hd])],
            {"is_decode_mode": lit(False)},
            [T(t)],
            cnt,
        )
    if KVl < Hl:
        for _ in range(2):
            op(
                ctx,
                "ttnn.repeat_interleave",
                src(GM, "k = ttnn.repeat_interleave(k, repeats, dim=1)"),
                [T(k), lit(Hl // KVl)],
                {"dim": lit(1)},
                [T(q)],
                cnt,
            )
    for _ in range(3):
        op(
            ctx,
            "ttnn.to_memory_config",
            src(GM, "q = ttnn.to_memory_config(q, ttnn.DRAM_MEMORY_CONFIG)"),
            [T(q), M(DRAM)],
            {},
            [T(q)],
            cnt,
        )
    sdpa(
        ctx,
        src(GM, "attn_output = ttnn.transformer.scaled_dot_product_attention("),
        q,
        q,
        q,
        mask=[1, 1, S, S],
        causal=False,
        scale=1 / 16.0,
        qc=128,
        kc=128,
        ck=None,
        count=cnt,
        notes="mask = host-built causal+padding [B,1,S,S] (build_attn_mask)",
    )
    op(
        ctx,
        "ttnn.transformer.concatenate_heads",
        src(GM, "attn_output = ttnn.transformer.concatenate_heads(attn_output)"),
        [T(q)],
        {},
        [T([1, S, Hl * hd])],
        cnt,
    )
    a = unsq(ctx, src(GM, "attn_output = ttnn.unsqueeze(attn_output, 0)"), [1, S, Hl * hd], 0, count=cnt)
    a = ag(ctx, a, 3, tpa, caller=src(GM, "attn_output = self.ccl_manager.all_gather("), count=cnt)
    o = colp(ctx, a, H * hd, E, tpa, False, BF16, ck, count=cnt, notes="GemmaAttention.o_proj")
    o = ag(ctx, o, 3, tpa, caller=src(GM, "output = self.ccl_manager.all_gather("), count=cnt)
    sq(ctx, src(GM, "output = ttnn.squeeze(output, 0)"), o, 0, count=cnt)
    binop(ctx, "ttnn.add", src(GM, "return output + residual"), x, x, count=f"2 per layer x {L}")
    g = colp(
        ctx, x, E, FF, tpa, False, BF16, ck, act="gelu_tanh", count=cnt, notes="GemmaFF.gate_proj (fused gelu_tanh)"
    )
    colp(ctx, x, E, FF, tpa, False, BF16, ck, count=cnt, notes="GemmaFF.up_proj")
    binop(ctx, "ttnn.multiply", src(GM, "def forward(self, x):"), g, g, count=cnt)
    o = rowp(ctx, g, FF, E, tpa, False, BF16, ck, count=cnt, notes="GemmaFF.down_proj")
    o4 = unsq(ctx, src(GM, "x = ttnn.unsqueeze(x, 0)"), o, 0, count=cnt)
    o4 = ag(ctx, o4, 3, tpa, caller=src(GM, "x = self.ccl_manager.all_gather("), count=cnt)
    sq(ctx, src(GM, "x = ttnn.squeeze(x, 0)"), o4, 0, count=cnt)
    rms(ctx, rs_, x, 1e-6, count="once (final norm)")
    # feature extractor (49 hidden states: embeddings + 48 layers)
    rms(
        ctx,
        src(GFE, "ttnn.experimental.dit_rms_norm_unary_fused("),
        x,
        1e-6,
        weight=False,
        ck=ckc("HiFi4", False, True, False, kind="init_device_compute_kernel_config"),
        count="x 49",
    )
    big = [1, S, 49 * E]
    concat(ctx, src(GFE, "tt_normed = ttnn.concat(normed, dim=-1)"), [x] * 49, -1, BF16, "once")
    binop(ctx, "ttnn.multiply", src(GFE, "out = ttnn.multiply(tt_normed, tt_mask)"), big, [1, S, 1], count="once")
    for od in (4096, 2048):
        binop(
            ctx,
            "ttnn.multiply",
            src(GFE, "rescaled = ttnn.multiply(tt_normed, math.sqrt(out_dim / self.embedding_dim))"),
            big,
            math.sqrt(od / E),
            count="once",
        )
        o = colp(
            ctx,
            big,
            49 * E,
            od,
            tpa,
            True,
            BF16,
            None,
            count="once",
            notes=f"feature aggregate projection ({'video' if od == 4096 else 'audio'})",
        )
        o4 = unsq(ctx, src(GFE, "out = ttnn.unsqueeze(out, 0)"), o, 0, count="once")
        o4 = ag(ctx, o4, 3, tpa, caller=src(GFE, "out = self.ccl_manager.all_gather(out, dim=3"), count="once")
        sq(ctx, src(GFE, "out = ttnn.squeeze(out, 0)"), o4, 0, count="once")
        gemma_connector(ctx, S, od, 32, tpa)


def gemma_connector(ctx, S, D, heads, tpa):
    tp = ctx.axis_size(tpa)
    hd = D // heads
    Hl = heads // tp
    nb = 8
    cnt = f"per connector block x {nb}"
    ck = LIN_F32
    s = lambda p, o=1: src(GEC, p, o)  # noqa
    # register packing
    to_layout(
        ctx,
        s("features_tbl = ttnn.reshape(ttnn.to_layout(features, ttnn.ROW_MAJOR_LAYOUT), (seq_len, dim))"),
        [1, S, D],
        BF16,
        TILE,
        RM,
        "once",
    )
    reshape(
        ctx,
        s("features_tbl = ttnn.reshape(ttnn.to_layout(features, ttnn.ROW_MAJOR_LAYOUT), (seq_len, dim))"),
        [1, S, D],
        [S, D],
        BF16,
        RM,
        "once",
    )
    embedding(
        ctx,
        s("packed = ttnn.embedding(src_idx, features_tbl, layout=ttnn.TILE_LAYOUT)"),
        [1, S],
        [S, D],
        U32,
        RM,
        BF16,
        RM,
        "once",
    )
    reps = S // 128
    op(
        ctx,
        "ttnn.repeat",
        s("tiled = ttnn.repeat(self.learnable_registers.data, [reps, 1])"),
        [T([128, D], F32), lit([reps, 1])],
        {},
        [T([S, D], F32)],
        "once (cached)",
    )
    reshape(ctx, s("tiled = ttnn.reshape(tiled, (1, seq_len, dim))"), [S, D], [1, S, D], F32, count="once (cached)")
    typecast(ctx, s("cached = ttnn.typecast(tiled, ttnn.bfloat16)"), [1, S, D], F32, BF16, "once (cached)")
    op(
        ctx,
        "ttnn.where",
        s("tt_x = ttnn.where(keep_mask, packed, self._tiled_registers(seq_len, dim))"),
        [T([1, S, 1]), T([1, S, D]), T([1, S, D])],
        {},
        [T([1, S, D])],
        "once",
    )
    x = [1, S, D]
    rck = ckc("HiFi4", False, True, False, kind="init_device_compute_kernel_config")
    rms(
        ctx,
        s("x = ttnn.experimental.dit_rms_norm_unary_fused("),
        x,
        1e-6,
        weight=False,
        ck=rck,
        count=f"2 per connector block x {nb}",
    )
    for nm in ("to_q", "to_k", "to_v"):
        colp(ctx, x, D, D, tpa, True, F32, ck, count=cnt, notes=f"connector attn.{nm}")
    for nm in ("q", "k"):
        ag(
            ctx,
            [1, S, D // tp],
            2,
            tpa,
            persistent=False,
            caller=s(f"{nm} = self.ccl_manager.all_gather({nm}, dim=2"),
            count=cnt,
        )
        rms(
            ctx,
            s("x = ttnn.experimental.dit_rms_norm_unary_fused(") + " (q_norm/k_norm RMSNorm)",
            x,
            1e-6,
            count=cnt,
            notes=f"{nm}_norm over full width",
        )
        op(
            ctx,
            "ttnn.mesh_partition",
            s(f"{nm} = ttnn.mesh_partition({nm}, dim=2, cluster_axis=tp_axis)"),
            [T(x)],
            {"dim": lit(2), "cluster_axis": lit(tpa)},
            [T([1, S, D // tp])],
            cnt,
        )
    Dl = D // tp
    concat(ctx, s("qkv = ttnn.concat([q, k, v], dim=-1)"), [[1, S, Dl]] * 3, -1, BF16, cnt)
    reshape(
        ctx,
        s("qkv = ttnn.reshape(qkv, (B, 1, S, 3 * n_local_heads * self.head_dim))"),
        [1, S, 3 * Dl],
        [1, 1, S, 3 * Dl],
        count=cnt,
    )
    q = [1, Hl, S, hd]
    op(
        ctx,
        "ttnn.experimental.nlp_create_qkv_heads",
        s("q, k, v = ttnn.experimental.nlp_create_qkv_heads("),
        [T([1, 1, S, 3 * Dl])],
        {"num_heads": lit(Hl), "num_kv_heads": lit(Hl), "transpose_k_heads": lit(False)},
        [T(q), T(q), T(q)],
        cnt,
    )
    for _ in range(2):
        op(
            ctx,
            "ttnn.experimental.rotary_embedding_llama",
            s("q = ttnn.experimental.rotary_embedding_llama("),
            [T(q), T(q), T(q), T([1, 1, 32, 32])],
            {},
            [T(q)],
            cnt,
        )
    sdpa(
        ctx,
        s("attn_out = ttnn.transformer.scaled_dot_product_attention("),
        q,
        q,
        q,
        causal=False,
        qc=256,
        kc=256,
        ck=None,
        count=cnt,
    )
    colp(ctx, x, D, heads, tpa, True, F32, ck, count=cnt, notes="connector to_gate_logits")
    sg = s("gate = ttnn.multiply(ttnn.sigmoid(gate_logits), 2.0)")
    unary(ctx, "ttnn.sigmoid", sg, [1, S, Hl], count=cnt)
    binop(ctx, "ttnn.multiply", sg, [1, S, Hl], 2.0, count=cnt)
    sp_ = s("gate = ttnn.unsqueeze(ttnn.permute(gate, (0, 2, 1)), -1)")
    op(ctx, "ttnn.permute", sp_, [T([1, S, Hl]), lit([0, 2, 1])], {}, [T([1, Hl, S])], cnt)
    unsq(ctx, sp_, [1, Hl, S], -1, count=cnt)
    binop(ctx, "ttnn.multiply", s("attn_out = ttnn.multiply(attn_out, gate)"), q, [1, Hl, S, 1], count=cnt)
    op(
        ctx,
        "ttnn.transformer.concatenate_heads",
        s("attn_out = ttnn.transformer.concatenate_heads(attn_out)"),
        [T(q)],
        {},
        [T([1, S, Dl])],
        cnt,
    )
    a = unsq(ctx, s("attn_out = ttnn.unsqueeze(attn_out, 0)"), [1, S, Dl], 0, count=cnt)
    a = ag(ctx, a, 3, tpa, caller=s("attn_out = self.ccl_manager.all_gather("), count=cnt)
    sq(ctx, s("attn_out = ttnn.squeeze(attn_out, 0)"), a, 0, count=cnt)
    lin(ctx, x, D, D, True, F32, ck, count=cnt, notes="connector attn.to_out (replicated Linear)")
    binop(ctx, "ttnn.add", s("attn_out = ttnn.squeeze(attn_out, 0)"), x, x, count=f"2 per connector block x {nb}")
    colp(ctx, x, D, 4 * D, tpa, True, F32, ck, act="gelu_tanh", count=cnt, notes="connector ff1 (fused gelu_tanh)")
    o = rowp(ctx, [1, S, 4 * D // tp], 4 * D, D, tpa, True, F32, ck, count=cnt, notes="connector ff2")
    o4 = unsq(ctx, s("x = ttnn.unsqueeze(x, 0)"), o, 0, count=cnt)
    o4 = ag(ctx, o4, 3, tpa, caller=s("x = self.ccl_manager.all_gather(", 1), count=cnt)
    sq(ctx, s("x = ttnn.squeeze(x, 0)"), o4, 0, count=cnt)
    rms(
        ctx,
        s("return ttnn.experimental.dit_rms_norm_unary_fused("),
        x,
        1e-6,
        weight=False,
        ck=rck,
        count="once (final)",
    )
