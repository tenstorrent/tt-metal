# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""encoders/transformer.py TransformerEncoder (Mistral3, Qwen2.5-VL text, SmolLM3, test_transformer, Qwen3-VL v2)."""
from lib import *  # noqa

TF = "encoders/transformer.py"
ROPE = "blocks/rope.py"
MASK_VALUE = -(2.0**127)


def padded_len(n):
    return -(-n // 32) * 32 if n < 128 else -(-n // 128) * 128


def optimal_groups(gc, gs, dev):
    best = (math.inf, 1, gc, gs)
    for s in range(1, gs + 1):
        ngs = -(-gs // s)
        ngc = -(-gc * s // dev) * dev
        size = ngs * ngc + 2 * ngc
        if size < best[0]:
            best = (size, s, ngc, ngs)
    return best[2], best[3], best[1]


def rope_forward(ctx, cfg_, B, S, n_axes, count):
    """blocks/rope.py RotaryEmbedding.forward; positions [B,S] F32 per axis."""
    hd = cfg_["hd"]
    h = hd // 2
    op(
        ctx,
        "ttnn.arange",
        src(ROPE, "index = ttnn.arange(0, size // 2"),
        [lit(0), lit(h)],
        {"dtype": dt(F32), "layout": lay(TILE)},
        [T([h], F32)],
        count,
    )
    binop(
        ctx,
        "ttnn.multiply",
        src(ROPE, "k = ttnn.pow(self.config.theta, index * (-2 / size))"),
        [h],
        -2 / hd,
        F32,
        count=count,
    )
    op(
        ctx,
        "ttnn.pow",
        src(ROPE, "k = ttnn.pow(self.config.theta, index * (-2 / size))"),
        [lit(cfg_["theta"]), T([h], F32)],
        {},
        [T([h], F32)],
        count,
    )
    if n_axes > 1:
        sec = cfg_["mrope"]
        if cfg_.get("mrope_interleaved"):
            s0 = src(ROPE, "slot = ttnn.remainder(index, 3.0)")
            binop(ctx, "ttnn.remainder", s0, [h], 3.0, F32, count=count)
            s1 = src(ROPE, "ttnn.logical_and(ttnn.eq(slot, float(axis)), ttnn.lt(index, 3.0 * section[axis]))")
            for a in (1, 2):
                binop(ctx, "ttnn.eq", s1, [h], float(a), F32, count=count)
                binop(ctx, "ttnn.lt", s1, [h], 3.0 * sec[a], F32, count=count)
                binop(ctx, "ttnn.logical_and", s1, [h], [h], F32, F32, count=count)
            s2 = src(ROPE, "owned = [ttnn.rsub(spatial[0] + spatial[1], 1.0), *spatial]")
            binop(ctx, "ttnn.add", s2, [h], [h], F32, F32, count=count)
            binop(ctx, "ttnn.rsub", s2, [h], 1.0, F32, count=count)
        else:
            s1 = src(ROPE, "ttnn.logical_and(ttnn.ge(index, float(start)), ttnn.lt(index, float(end)))")
            b = 0
            for x in sec:
                binop(ctx, "ttnn.ge", s1, [h], float(b), F32, count=count)
                binop(ctx, "ttnn.lt", s1, [h], float(b + x), F32, count=count)
                binop(ctx, "ttnn.logical_and", s1, [h], [h], F32, F32, count=count)
                b += x
        for _ in range(n_axes):
            binop(
                ctx, "ttnn.multiply", src(ROPE, "return [k * mask for mask in owned]"), [h], [h], F32, F32, count=count
            )
    so = src(ROPE, "axis_freqs = ttnn.unsqueeze(axis_positions, 2) * ttnn.unsqueeze(axis_k, 0)")
    for i in range(n_axes):
        unsq(ctx, so, [B, S], 2, F32, count)
        unsq(ctx, so, [h], 0, F32, count)
        binop(ctx, "ttnn.multiply", so, [B, S, 1], [1, h], F32, F32, count=count)
        if i:
            binop(
                ctx,
                "ttnn.add",
                src(ROPE, "freqs = axis_freqs if freqs is None else freqs + axis_freqs"),
                [B, S, h],
                [B, S, h],
                F32,
                F32,
                count=count,
            )
    concat(ctx, src(ROPE, "emb = ttnn.concat([freqs, freqs], dim=-1)"), [[B, S, h], [B, S, h]], -1, F32, count)
    unary(ctx, "ttnn.cos", src(ROPE, "cos = ttnn.cos(emb)"), [B, S, hd], F32, count)
    unary(ctx, "ttnn.sin", src(ROPE, "sin = ttnn.sin(emb)"), [B, S, hd], F32, count)
    s = src(ROPE, "return ttnn.typecast(cos, dtype), ttnn.typecast(sin, dtype)")
    typecast(ctx, s, [B, S, hd], F32, BF16, count)
    return [B, S, hd]


def make_positions(ctx, start, n, sp, count):
    tarange(
        ctx, start, start + n, F32, TILE, count, caller=src(TF, "pos = tensor.arange(start, start + sequence_length")
    )
    unsq(ctx, src(TF, "pos = ttnn.unsqueeze(pos, 0)"), [n], 0, F32, count)
    if sp > 1:
        op(
            ctx,
            "ttnn.mesh_partition",
            src(TF, "pos = ttnn.mesh_partition(pos, dim=1, cluster_axis=sp_axis)"),
            [T([1, n], F32)],
            {"dim": lit(1), "cluster_axis": lit(ctx.sp[1])},
            [T([1, n // sp], F32)],
            count,
        )
        return [1, n // sp]
    return [1, n]


def attn_bias(ctx, B, q, kv, sp, count, query_pos=0):
    """_prepare_attn_bias(mask [B, kv]) -> [B,1,q,kv]."""
    s = lambda p, o=1: src(TF, p, o)  # noqa
    to_layout(ctx, s("mask = ttnn.to_layout(mask, ttnn.ROW_MAJOR_LAYOUT)"), [B, kv], BF16, TILE, RM, count)
    reshape(ctx, s("mask = ttnn.reshape(mask, [batch_size, 1, 1, kv_length])"), [B, kv], [B, 1, 1, kv], BF16, RM, count)
    to_layout(ctx, s("mask = ttnn.to_layout(mask, ttnn.TILE_LAYOUT)"), [B, 1, 1, kv], BF16, RM, TILE, count)
    op(
        ctx,
        "ttnn.expand",
        s("mask = ttnn.expand(mask, [batch_size, 1, query_length, kv_length])"),
        [T([B, 1, 1, kv]), lit([B, 1, q, kv])],
        {},
        [T([B, 1, q, kv])],
        count,
    )
    make_positions(ctx, 0, kv, 1, count)
    make_positions(ctx, query_pos, q * sp, sp, count)
    reshape(ctx, s("col = ttnn.reshape(col, [1, 1, 1, kv_length])"), [1, kv], [1, 1, 1, kv], F32, count=count)
    reshape(ctx, s("row = ttnn.reshape(row, [1, 1, query_length, 1])"), [1, q], [1, 1, q, 1], F32, count=count)
    sc = s("causal = ttnn.typecast(ttnn.le(col, row), ttnn.bfloat16)")
    binop(ctx, "ttnn.le", sc, [1, 1, 1, kv], [1, 1, q, 1], F32, F32, count=count)
    typecast(ctx, sc, [1, 1, q, kv], F32, BF16, count)
    binop(
        ctx, "ttnn.logical_and", s("mask = ttnn.logical_and(causal, mask)"), [1, 1, q, kv], [B, 1, q, kv], count=count
    )
    op(
        ctx,
        "ttnn.where",
        s("return ttnn.where(mask, 0.0, MASK_VALUE)"),
        [T([B, 1, q, kv]), lit(0.0), lit(MASK_VALUE)],
        {},
        [T([B, 1, q, kv])],
        count,
    )
    return [B, 1, q, kv]


def rotate_half(ctx, s_gi, s_cat, x, count):
    h = x[-1] // 2
    getitem(ctx, s_gi, x, [None] * (len(x) - 1) + [(0, h)], count=count)
    getitem(ctx, s_gi, x, [None] * (len(x) - 1) + [(h, x[-1])], count=count)
    xh = list(x[:-1]) + [h]
    unary(ctx, "ttnn.neg", s_cat, xh, count=count)
    concat(ctx, s_cat, [xh, xh], -1, BF16, count)


def apply_rope(ctx, x, cos_shape, count):
    s = src(TF, "return x * ttnn.unsqueeze(cos, 1) + _rotate_half(x) * ttnn.unsqueeze(sin, 1)")
    c4 = unsq(ctx, s, cos_shape, 1, BF16, count)
    binop(ctx, "ttnn.multiply", s, x, c4, count=count)
    rotate_half(
        ctx,
        src(TF, "x1 = x[..., : x.shape[-1] // 2]"),
        src(TF, "return ttnn.concat([ttnn.neg(x2), x1], dim=-1)"),
        x,
        count,
    )
    unsq(ctx, s, cos_shape, 1, BF16, count)
    binop(ctx, "ttnn.multiply", s, x, c4, count=count)
    binop(ctx, "ttnn.add", s, x, x, count=count)


class Model:
    def __init__(self, ctx, cfg_, tp_axis=None, sp_axis=None, fsdp_axis=None):
        self.ctx, self.c = ctx, cfg_
        self.tp_axis, self.sp_axis, self.fsdp_axis = tp_axis, sp_axis, fsdp_axis
        self.tp = ctx.axis_size(tp_axis) if tp_axis is not None else 1
        self.sp = ctx.axis_size(sp_axis) if sp_axis is not None else 1
        H, KV = cfg_["H"], cfg_["KV"]
        oc, os_, sf = optimal_groups(KV, H // KV, self.tp)
        self.ph = oc * os_
        self.og = oc
        self.Hl = self.ph // self.tp
        self.KVl = oc // self.tp
        self.nqkv = (self.ph + 2 * oc) * cfg_["hd"]

    # ---------------------------------------------------------------- prefill layer
    def layer(self, x, bias, cos, cnt, rope=True, cache=None, nope_cnt=None):
        ctx, c = self.ctx, self.c
        tpa = self.tp_axis
        B, P, E = x
        hd = c["hd"]
        rms(
            ctx,
            src(TF, "return self.inner.forward(x, compute_kernel_config=self._compute_kernel_config)"),
            x,
            c["eps"],
            ck=HIFI4_WH,
            count=cnt,
        )
        # attention
        colp(
            ctx,
            x,
            E,
            self.nqkv,
            tpa,
            bias=c["qkv_bias"],
            wd=c.get("qkv_dtype", BF8),
            fsdp_axis=self.fsdp_axis,
            count=cnt,
            notes="Attention.qkv_proj",
        )
        n = self.nqkv // self.tp
        s = src(TF, "q, k, v = ttnn.experimental.nlp_create_qkv_heads(")
        x4 = unsq(ctx, src(TF, "ttnn.unsqueeze(x, 1),"), [B, P, n], 1, BF16, cnt)
        q, k = [B, self.Hl, P, hd], [B, self.KVl, P, hd]
        op(
            ctx,
            "ttnn.experimental.nlp_create_qkv_heads",
            s,
            [T(x4)],
            {
                "num_heads": lit(self.Hl),
                "num_kv_heads": lit(self.KVl),
                "transpose_k_heads": lit(False),
                "memory_config": M(DRAM),
            },
            [T(q), T(k), T(k)],
            cnt,
        )
        if c.get("qk_norm"):
            sn = src(TF, "q = self.q_norm.forward(q, compute_kernel_config=self._hifi_compute_kernel_config)")
            rms(ctx, sn, q, c["eps"], ck=HIFI4_WH, count=cnt)
            rms(
                ctx,
                src(TF, "k = self.k_norm.forward(k, compute_kernel_config=self._hifi_compute_kernel_config)"),
                k,
                c["eps"],
                ck=HIFI4_WH,
                count=cnt,
            )
        if rope:
            rc = nope_cnt or cnt
            apply_rope(ctx, q, cos, rc)
            apply_rope(ctx, k, cos, rc)
        kv = P
        if self.sp > 1:
            sa = src(TF, "k = self._ccl_manager.all_gather_persistent_buffer(k, dim=2")
            ag(ctx, k, 2, self.sp_axis, caller=sa, count=cnt)
            ag(ctx, k, 2, self.sp_axis, caller=sa, count=cnt)
            kv = P * self.sp
        kk = [B, self.KVl, kv, hd]
        if cache is not None:
            size = cache
            sz = src(TF, "self._k_cache[cache_id] = ttnn.zeros(")
            op(
                ctx,
                "ttnn.zeros",
                sz,
                [lit([B, self.KVl, size, hd])],
                {"dtype": dt(BF16), "layout": lay(TILE), "memory_config": M(DRAM)},
                [T([B, self.KVl, size, hd])],
                "2 per layer (k and v cache)",
                notes="device-side zero fill of the KV cache",
            )
            for b in range(B):
                getitem(
                    ctx,
                    src(TF, "ttnn.fill_cache(k_cache, k[batch_idx : batch_idx + 1], batch_idx)"),
                    kk,
                    [(b, b + 1), None, None, None],
                    count=cnt,
                )
                op(
                    ctx,
                    "ttnn.fill_cache",
                    src(TF, "ttnn.fill_cache(k_cache, k[batch_idx : batch_idx + 1], batch_idx)"),
                    [T([B, self.KVl, size, hd]), T([1, self.KVl, kv, hd]), lit(b)],
                    {},
                    [],
                    "2 per layer per batch row",
                )
        sdpa(
            ctx,
            src(TF, "x = ttnn.transformer.scaled_dot_product_attention("),
            q,
            kk,
            kk,
            mask=bias,
            causal=bias is None,
            qc=min(p32(P), 128),
            kc=min(p32(kv), 128),
            ck=HIFI4_WH,
            count=cnt,
        )
        op(
            ctx,
            "ttnn.transformer.concatenate_heads",
            src(TF, "x = ttnn.transformer.concatenate_heads(x)"),
            [T(q)],
            {},
            [T([B, P, self.Hl * hd])],
            cnt,
        )
        sa = src(TF, "x = self._ccl_manager.all_gather_persistent_buffer(x, dim=-1, mesh_axis=self._tp_axis", 3)
        a = ag(ctx, [B, P, self.Hl * hd], -1, tpa, caller=sa, count=cnt)
        o = colp(
            ctx,
            a,
            self.ph * hd,
            E,
            tpa,
            bias=c.get("out_bias", False),
            wd=BF8,
            fsdp_axis=self.fsdp_axis,
            count=cnt,
            notes="Attention.o_proj",
        )
        ag(ctx, o, -1, tpa, caller=sa, count=cnt)
        binop(ctx, "ttnn.add", src(TF, "x = x + residual"), x, x, count=cnt)
        # ff
        rms(
            ctx,
            src(TF, "return self.inner.forward(x, compute_kernel_config=self._compute_kernel_config)"),
            x,
            c["eps"],
            ck=HIFI4_WH,
            count=cnt,
        )
        g = colp(
            ctx, x, E, c["FF"], tpa, bias=False, wd=BF8, fsdp_axis=self.fsdp_axis, count=cnt, notes="FeedForward.gate"
        )
        sf = src(TF, "x = self._act_fn(self.gate.forward(x)) * self.linear_in.forward(x)")
        unary(ctx, "ttnn.silu", sf, g, count=cnt)
        colp(
            ctx,
            x,
            E,
            c["FF"],
            tpa,
            bias=False,
            wd=BF8,
            fsdp_axis=self.fsdp_axis,
            count=cnt,
            notes="FeedForward.linear_in",
        )
        binop(ctx, "ttnn.multiply", sf, g, g, count=cnt)
        o = rowp(
            ctx,
            g,
            c["FF"],
            E,
            tpa,
            bias=False,
            wd=BF8,
            fsdp_axis=self.fsdp_axis,
            count=cnt,
            notes="FeedForward.linear_out",
        )
        ag(
            ctx,
            o,
            -1,
            tpa,
            caller=src(TF, "x = self._ccl_manager.all_gather_persistent_buffer(x, dim=-1, mesh_axis=self._tp_axis", 5),
            count=cnt,
        )
        binop(ctx, "ttnn.add", src(TF, "x = x + residual", 2), x, x, count=cnt)

    # ---------------------------------------------------------------- forward (prefill)
    def forward(
        self,
        B,
        S,
        masked=False,
        positions=False,
        pos_embeds_given=False,
        cache=None,
        vision=None,
        deepstack=0,
        out_hidden=0,
        skip_final_linear=True,
        tok_layout=TILE,
    ):
        """B,S: local token shape. masked: mask passed. positions: explicit positions (n axes or 0)."""
        ctx, c = self.ctx, self.c
        L = c["L"]
        cnt = f"per layer x {L}"
        if cache is not None:
            op(
                ctx,
                "ttnn.fill",
                src(TF, "ttnn.fill(self._position, 0, output_tensor=self._position)"),
                [T([B], I32, RM), lit(0)],
                {"output_tensor": lit("in-place")},
                [T([B], I32, RM)],
                "once per generate",
            )
        if not masked and (S % 32 or self.sp > 1):
            op(
                ctx,
                "ttnn.ones",
                src(TF, "mask = ttnn.ones("),
                [lit([B, S * self.sp])],
                {"dtype": dt(BF16), "layout": lay(TILE)},
                [T([B, S * self.sp])],
                "once per forward",
            )
            masked = True
        # pos embeds
        if positions:
            n_ax = positions
            if n_ax > 1:
                for i in range(n_ax):
                    getitem(
                        ctx,
                        src(TF, "axes = [positions] if section is None else [positions[i]"),
                        [n_ax, B, S * self.sp],
                        [(i, i + 1), None, None],
                        F32,
                        "once",
                    )
            if self.sp > 1:
                for _ in range(n_ax):
                    op(
                        ctx,
                        "ttnn.mesh_partition",
                        src(TF, "axes = [ttnn.mesh_partition(p, dim=1"),
                        [T([B, S * self.sp], F32)],
                        {"dim": lit(1), "cluster_axis": lit(self.sp_axis)},
                        [T([B, S], F32)],
                        "once",
                    )
            cos = rope_forward(ctx, c, B, S, n_ax, "once per forward")
        elif pos_embeds_given:
            cos = [1, S, c["hd"]]
        else:
            make_positions(ctx, 0, S * self.sp, self.sp, "once (cached per length)")
            cos = rope_forward(ctx, c, 1, S, 1, "once (cached per length)")
        P = S if not masked else padded_len(S)
        bias = None
        if P != S:
            op(
                ctx,
                "ttnn.pad",
                src(TF, "tokens = ttnn.pad(tokens, [(0, padded_seq_len - seq_len)], value=0)"),
                [T([B, S], U32, tok_layout), lit([[0, P - S]])],
                {"value": lit(0)},
                [T([B, P], U32, tok_layout)],
                "once",
            )
            for _ in range(2):
                op(
                    ctx,
                    "ttnn.pad",
                    src(TF, "pos_embeds = tuple(ttnn.pad(x, [(0, padded_seq_len - seq_len), (0, 0)]"),
                    [T(cos), lit([[0, P - S], [0, 0]])],
                    {"value": lit(0)},
                    [T(cos[:-2] + [P, cos[-1]])],
                    "once",
                )
            cos = cos[:-2] + [P, cos[-1]]
        if masked:
            bias = attn_bias(ctx, B, S, S * self.sp, self.sp, "once per forward")
            if P != S:
                op(
                    ctx,
                    "ttnn.pad",
                    src(TF, "attn_bias = ttnn.pad(attn_bias, [(0, bias_padding), (0, bias_padding)]"),
                    [T(bias), lit([[0, P - S], [0, P - S]])],
                    {"value": lit(MASK_VALUE)},
                    [T([B, 1, P, P])],
                    "once",
                )
                bias = [B, 1, P, P]
        E = c["E"]
        x = embedding(
            ctx,
            src("layers/embeddings.py", "return ttnn.embedding(x, self.weight.data, layout=ttnn.TILE_LAYOUT"),
            [B, P],
            [c["V"], E // self.tp],
            U32,
            tok_layout,
            count="once per forward",
        )
        if self.tp > 1:
            ag(
                ctx,
                x,
                -1,
                self.tp_axis,
                caller=src(TF, "x = self._ccl_manager.all_gather_persistent_buffer(x, dim=-1"),
                count="once per forward",
            )
            clone(ctx, src(TF, "x = ttnn.clone(x)"), [B, P, E], count="once per forward")
        x = [B, P, E]
        if vision:
            Tn, full = vision
            sv = lambda p: src(TF, p)  # noqa
            typecast(ctx, sv("mask = ttnn.typecast(mask, ttnn.int32)"), [1, full], BF16, I32, "once")
            if P * self.sp != full:
                op(
                    ctx,
                    "ttnn.pad",
                    sv("mask = ttnn.pad(mask, [(0, padded_seq_len * self._sp_factor - full_len)]"),
                    [T([1, full], I32), lit([[0, P * self.sp - full]])],
                    {"value": lit(0)},
                    [T([1, P], I32)],
                    "once",
                )
            op(
                ctx,
                "ttnn.cumsum",
                sv("index = ttnn.cumsum(mask, dim=1) - 1"),
                [T([1, P], I32)],
                {"dim": lit(1)},
                [T([1, P], I32)],
                "once",
            )
            binop(ctx, "ttnn.subtract", sv("index = ttnn.cumsum(mask, dim=1) - 1"), [1, P], 1, I32, count="once")
            unary(ctx, "ttnn.relu", sv("index = ttnn.relu(index)"), [1, P], I32, "once")
            typecast(ctx, sv("index = ttnn.typecast(index, ttnn.uint32)"), [1, P], I32, U32, "once")
            to_layout(ctx, sv("index = ttnn.to_layout(index, ttnn.ROW_MAJOR_LAYOUT)"), [1, P], U32, TILE, RM, "once")
            typecast(
                ctx, sv("mask = ttnn.typecast(mask, self.token_embedding.weight.dtype)"), [1, P], I32, BF16, "once"
            )
            unsq(ctx, sv("mask = ttnn.unsqueeze(mask, 2)"), [1, P], 2, BF16, "once")
            se = sv("x = ttnn.where(vision_row_mask, ttnn.embedding(vision_index, vision_embeds")
            embedding(ctx, se, [1, P], [Tn, E], U32, RM, BF16, TILE, "once")
            op(ctx, "ttnn.where", se, [T([1, P, 1]), T([1, P, E]), T([1, P, E])], {}, [T([1, P, E])], "once")
        nope = c.get("nope", 0)
        for li_kind in ("rope", "nope"):
            n_l = L - nope if li_kind == "rope" else nope
            if n_l == 0:
                continue
            self.layer(
                x,
                bias,
                cos,
                cnt,
                rope=(li_kind == "rope"),
                cache=cache,
                nope_cnt=f"per rope layer x {n_l}" if nope else None,
            )
        if deepstack:
            sd = src(TF, "x = x + ttnn.embedding(vision_index, deepstack_embeds[i]")
            embedding(ctx, sd, [1, P], [vision[0], E], U32, RM, BF16, TILE, f"x {deepstack} (deepstack layers)")
            binop(ctx, "ttnn.multiply", sd, [1, P, E], [1, P, 1], count=f"x {deepstack}")
            binop(ctx, "ttnn.add", sd, [B, P, E], [1, P, E], count=f"x {deepstack}")
        if cache is not None:
            self.advance(B, "once after prefill")
        if P != S:
            getitem(
                ctx,
                src(TF, "x = x[:, :seq_len, :]"),
                [B, P, E],
                [None, (0, S), None],
                count=f"x {1 + out_hidden} (output + kept hidden states)",
            )
        if c.get("final_norm", True):
            rms(
                ctx,
                src(TF, "return self.inner.forward(x, compute_kernel_config=self._compute_kernel_config)"),
                [B, S, E],
                c["eps"],
                ck=HIFI4_WH,
                count="once (final norm)",
            )
        if not skip_final_linear:
            colp(
                ctx,
                [B, S, E],
                E,
                c["V"],
                self.tp_axis,
                bias=False,
                wd=BF8,
                count="once",
                notes="final_linear (LM head)",
            )
        return [B, S, E]

    def advance(self, B, count):
        s = src(TF, "ttnn.copy(self._position + distance, self._position)")
        binop(ctx := self.ctx, "ttnn.add", s, [B], 1, I32, count=count, la=RM)
        op(ctx, "ttnn.copy", s, [T([B], I32, RM), T([B], I32, RM)], {}, [], count)

    # ---------------------------------------------------------------- generate
    def generate(
        self,
        B,
        input_len,
        max_len,
        masked,
        positions=0,
        vision=None,
        deepstack=0,
        traced=False,
        prefill_len=None,
        steps=None,
    ):
        ctx, c = self.ctx, self.c
        size = padded_len(max_len - 1)
        size = -(-size // 64) * 64
        pl = prefill_len or input_len
        E, hd, V = c["E"], c["hd"], c["V"]
        steps = steps if steps is not None else (max_len - input_len - 1)
        dc = f"per decode step x {steps}"
        # pos embeds for decode (RM copy of the TILE table)
        make_positions(ctx, 0, size, 1, "once (cached)")
        rope_forward(ctx, c, 1, size, 1, "once (cached)")
        for _ in range(2):
            to_layout(ctx, src(TF, "cos = ttnn.to_layout(cos, layout)"), [1, size, hd], BF16, TILE, RM, "once (cached)")
        dbias = None
        if masked:
            dbias = attn_bias(ctx, B, size, size, 1, "once per generate")
        if not positions:
            for _ in range(2):
                getitem(
                    ctx,
                    src(TF, "pos_embeds = (cos[:, :prefill_length], sin[:, :prefill_length])"),
                    [1, size, hd],
                    [None, (0, pl), None],
                    count="once",
                )
            if masked:
                getitem(
                    ctx,
                    src(TF, "mask=mask[:, :prefill_length] if mask is not None else None"),
                    [B, size],
                    [None, (0, pl)],
                    count="once",
                )
        x = self.forward(
            B,
            pl,
            masked=masked,
            positions=positions,
            pos_embeds_given=not positions,
            cache=size,
            vision=vision,
            deepstack=deepstack,
            tok_layout=TILE,
        )
        self.advance(B, "once after prefill")
        self.last_token_logits(x)
        if steps > 0:
            self.decode_step(B, size, dbias, dc)
        return size

    def last_token_logits(self, x):
        ctx, c = self.ctx, self.c
        B, S, E = x
        Sp = p32(S)
        st = lambda p: src(TENS, p)  # noqa
        reshape(ctx, st("x = ttnn.reshape(x, x.padded_shape, x.padded_shape)"), [B, S, E], [B, Sp, E], count="once")
        op(
            ctx,
            "ttnn.slice",
            st("x = ttnn.slice(x, starts, starts, slice_dim=1"),
            [T([B, Sp, E]), T([3], U32, RM), T([3], U32, RM)],
            {"slice_dim": lit(1), "num_devices": lit(Sp // 32)},
            [T([B, 32, E])],
            "once",
        )
        op(
            ctx,
            "ttnn.arange",
            st("rows = ttnn.arange(index % tile_height, batch_size * tile_height"),
            [lit("index % 32"), lit(B * 32), lit(32)],
            {"dtype": dt(U32)},
            [T([B], U32, RM)],
            "once",
        )
        reshape(ctx, st("rows = ttnn.reshape(rows, (batch_size, 1))"), [B], [B, 1], U32, RM, "once")
        reshape(
            ctx,
            st("table = ttnn.to_layout(ttnn.reshape(x, (batch_size * tile_height, embed_size))"),
            [B, 32, E],
            [B * 32, E],
            count="once",
        )
        to_layout(
            ctx,
            st("table = ttnn.to_layout(ttnn.reshape(x, (batch_size * tile_height, embed_size))"),
            [B * 32, E],
            BF16,
            TILE,
            RM,
            "once",
        )
        embedding(
            ctx,
            st("return ttnn.embedding(rows, table, layout=ttnn.TILE_LAYOUT)"),
            [B, 1],
            [B * 32, E],
            U32,
            RM,
            BF16,
            RM,
            "once",
        )
        o = colp(ctx, [B, 1, E], E, c["V"], self.tp_axis, bias=False, wd=BF8, count="once", notes="final_linear")
        o = ag(
            ctx,
            o,
            -1,
            self.tp_axis,
            caller=src(TF, "x = self._ccl_manager.all_gather_persistent_buffer(x, dim=-1", 4),
            count="once",
        )
        to_layout(ctx, src(TF, "x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)"), o, BF16, TILE, RM, "once")
        getitem(ctx, src(TF, "return x[:, 0]"), o, [None, (0, 1), None], layout=RM, count="once")

    def decode_norm(self, xs, cnt):
        ctx, c = self.ctx, self.c
        E = c["E"]
        tiles = E // 32
        gx, gy = ctx.grid
        cands = []
        for r in range(1, gy + 1):
            for cc in range(1, gx + 1):
                if tiles % (r * cc) == 0:
                    cands.append((abs(r * cc - 32), -r * cc, r, cc))
        _, _, r, cc = min(cands)
        bw = tiles // (r * cc)
        rows = p32(xs[0])
        shard = {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": {"shape": [rows, bw * 32], "grid": f"{cc}x{r}"}}
        s = src(TF, "x = ttnn.interleaved_to_sharded(x, memory_config)")
        op(ctx, "ttnn.interleaved_to_sharded", s, [T(xs), M(shard)], {}, [T(xs, m=shard)], cnt)
        pc = cfg(
            "LayerNormShardedMultiCoreProgramConfig",
            compute_with_storage_grid_size=[cc, r],
            subblock_w=max(w for w in (4, 3, 2, 1) if bw % w == 0),
            block_h=rows // 32,
            block_w=bw,
            inplace=False,
        )
        op(
            ctx,
            "ttnn.experimental.dit_rms_norm_unary_fused",
            src(TF, "x = self.inner.forward(x, compute_kernel_config=self._compute_kernel_config, program_config"),
            [T(xs, m=shard)],
            {"weight": T([1, E]), "epsilon": lit(c["eps"]), "program_config": pc, "compute_kernel_config": HIFI4_WH},
            [T(xs, m=shard)],
            cnt,
        )
        op(
            ctx,
            "ttnn.sharded_to_interleaved",
            src(TF, "return ttnn.sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG)"),
            [T(xs, m=shard), M(DRAM)],
            {},
            [T(xs)],
            cnt,
        )

    def decode_step(self, B, size, dbias, dc):
        ctx, c = self.ctx, self.c
        E, hd, V, L = c["E"], c["hd"], c["V"], c["L"]
        tpa = self.tp_axis
        lc = dc + f" x {L} layers"
        s = lambda p, o=1: src(TF, p, o)  # noqa
        binop(
            ctx,
            "ttnn.add",
            s("rope_index = cache.position if rope_offset is None else cache.position + rope_offset"),
            [B],
            [B],
            I32,
            I32,
            count=dc,
            la=RM,
            lb=RM,
        )
        typecast(
            ctx, s("rope_index = ttnn.reshape(ttnn.typecast(rope_index, ttnn.uint32), [-1, 1])"), [B], I32, U32, dc, RM
        )
        reshape(
            ctx,
            s("rope_index = ttnn.reshape(ttnn.typecast(rope_index, ttnn.uint32), [-1, 1])"),
            [B],
            [B, 1],
            U32,
            RM,
            dc,
        )
        hs = {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [32, hd], "cores": B}}
        for nm in ("cos", "sin"):
            embedding(
                ctx,
                s(f"{nm} = ttnn.embedding(rope_index, {nm}, layout=ttnn.TILE_LAYOUT)"),
                [B, 1],
                [size, hd],
                U32,
                RM,
                BF16,
                RM,
                dc,
            )
            reshape(ctx, s("x = ttnn.reshape(x, [1, batch, 1, head_size])"), [B, 1, hd], [1, B, 1, hd], count=dc)
            op(
                ctx,
                "ttnn.interleaved_to_sharded",
                s("return ttnn.interleaved_to_sharded(x, memory_config)"),
                [T([1, B, 1, hd]), M(hs)],
                {},
                [T([1, B, 1, hd], m=hs)],
                dc,
            )
        embedding(
            ctx,
            src("layers/embeddings.py", "return ttnn.embedding(x, self.weight.data, layout=ttnn.TILE_LAYOUT"),
            [B],
            [V, E // self.tp],
            U32,
            TILE,
            count=dc,
        )
        if self.tp > 1:
            ag(
                ctx,
                [B, E // self.tp],
                -1,
                tpa,
                caller=s("x = self._ccl_manager.all_gather_persistent_buffer(x, dim=-1", 2),
                count=dc,
            )
            clone(ctx, s("x = ttnn.clone(x)", 2), [B, E], count=dc)
        x = [B, E]
        for li in range(1):
            self.decode_norm(x, lc)
            if dbias:
                getitem(
                    ctx,
                    s("attn_bias=decode_attn_bias[:, :, prev_pos : prev_pos + 1, :]"),
                    dbias,
                    [None, None, (0, 1), None],
                    count=dc,
                )
                op(
                    ctx,
                    "ttnn.repeat",
                    s("attn_bias = ttnn.repeat(attn_bias, [1, 1, self._num_local_heads, 1])"),
                    [T([B, 1, 1, size]), lit([1, 1, self.Hl, 1])],
                    {},
                    [T([B, 1, self.Hl, size])],
                    lc,
                )
            colp(
                ctx,
                x,
                E,
                self.nqkv,
                tpa,
                bias=c["qkv_bias"],
                wd=c.get("qkv_dtype", BF8),
                count=lc,
                notes="Attention.qkv_proj (decode)",
            )
            n = self.nqkv // self.tp
            reshape(ctx, s("x.reshape([1, 1, batch_size, -1]),"), [B, n], [1, 1, B, n], count=lc)

            # nlp_create_qkv_heads_decode's default output: HEIGHT shards [round_up(heads, 32), head_dim], one per
            # batch row (nlp_create_qkv_heads_decode_device_operation.cpp compute_output_specs)
            def qhm(t):
                return {
                    "layout": "HEIGHT_SHARDED",
                    "buffer": "L1",
                    "shard": {"shape": [p32(t[2]), t[3]], "cores": t[1]},
                }

            q, k = [1, B, p32(self.Hl), hd], [1, B, self.KVl, hd]
            op(
                ctx,
                "ttnn.experimental.nlp_create_qkv_heads_decode",
                s("q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode("),
                [T([1, 1, B, n])],
                {"num_heads": lit(self.Hl), "num_kv_heads": lit(self.KVl)},
                [T(q, m=qhm(q)), T(k, m=qhm(k)), T(k, m=qhm(k))],
                lc,
            )
            if c.get("qk_norm"):
                for t in (q, k):
                    op(
                        ctx,
                        "ttnn.to_memory_config",
                        s("x = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)", 2),
                        [T(t, m=qhm(t)), M(DRAM)],
                        {},
                        [T(t)],
                        lc,
                    )
                    rms(
                        ctx,
                        s("x = norm.forward(x, compute_kernel_config=compute_kernel_config)"),
                        t,
                        c["eps"],
                        ck=HIFI4_WH,
                        count=lc,
                    )
                    op(
                        ctx,
                        "ttnn.to_memory_config",
                        s("return ttnn.to_memory_config(x, memory_config)"),
                        [T(t), M(qhm(t))],
                        {},
                        [T(t, m=qhm(t))],
                        lc,
                    )
            for t in (q, k):
                op(
                    ctx,
                    "ttnn.experimental.rotary_embedding_hf",
                    s("q = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=True)"),
                    [T(t, m=qhm(t)), T([1, B, 1, hd], m=hs), T([1, B, 1, hd], m=hs)],
                    {"is_decode_mode": lit(True)},
                    [T(t, m=qhm(t))],
                    lc,
                )
            kc = [B, self.KVl, size, hd]
            for _ in range(2):
                op(
                    ctx,
                    "ttnn.experimental.paged_update_cache",
                    s("ttnn.experimental.paged_update_cache(k_cache, k, update_idxs_tensor=self._position)"),
                    [T(kc), T(k, m=qhm(k))],
                    {"update_idxs_tensor": T([B], I32, RM)},
                    [],
                    lc,
                )
            kch = 128
            while size % kch:
                kch //= 2
            op(
                ctx,
                "ttnn.transformer.scaled_dot_product_attention_decode",
                s("x = ttnn.transformer.scaled_dot_product_attention_decode("),
                [T(q, m=qhm(q)), T(kc), T(kc)],
                {
                    "cur_pos_tensor": T([B], I32, RM),
                    "attn_mask": T([B, 1, self.Hl, size]) if dbias else None,
                    "is_causal": lit(dbias is None),
                    "program_config": cfg(
                        "SDPAProgramConfig",
                        compute_with_storage_grid_size=ctx.grid,
                        q_chunk_size=32,
                        k_chunk_size=kch,
                        exp_approx_mode=False,
                    ),
                    "compute_kernel_config": HIFI4_WH,
                },
                [T([1, B, self.Hl, hd])],
                lc,
            )
            hs2 = {"layout": "HEIGHT_SHARDED", "buffer": "L1", "shard": {"shape": [p32(self.Hl), hd], "cores": B}}
            op(
                ctx,
                "ttnn.to_memory_config",
                s("x = ttnn.to_memory_config(x, memory_config)"),
                [T([1, B, self.Hl, hd]), M(hs2)],
                {},
                [T([1, B, self.Hl, hd], m=hs2)],
                lc,
            )
            op(
                ctx,
                "ttnn.experimental.nlp_concat_heads_decode",
                s("x = ttnn.experimental.nlp_concat_heads_decode(x"),
                [T([1, B, self.Hl, hd], m=hs2)],
                {"num_heads": lit(self.Hl)},
                [T([1, 1, B, self.Hl * hd], m=hs2)],
                lc,
            )
            op(
                ctx,
                "ttnn.to_memory_config",
                s("x = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)"),
                [T([1, 1, B, self.Hl * hd], m=hs2), M(DRAM)],
                {},
                [T([1, 1, B, self.Hl * hd])],
                lc,
            )
            sa = s("x = self._ccl_manager.all_gather_persistent_buffer(x, dim=-1, mesh_axis=self._tp_axis", 6)
            a = ag(ctx, [1, 1, B, self.Hl * hd], -1, tpa, caller=sa, count=lc)
            o = colp(
                ctx, a, self.ph * hd, E, tpa, bias=c.get("out_bias", False), wd=BF8, count=lc, notes="o_proj (decode)"
            )
            sq(ctx, s("x = ttnn.squeeze(ttnn.squeeze(x, 0), 0)[:batch_size]"), o, 0, count=lc)
            sq(ctx, s("x = ttnn.squeeze(ttnn.squeeze(x, 0), 0)[:batch_size]"), o[1:], 0, count=lc)
            getitem(ctx, s("x = ttnn.squeeze(ttnn.squeeze(x, 0), 0)[:batch_size]"), o[2:], [(0, B), None], count=lc)
            ag(ctx, o[2:], -1, tpa, caller=sa, count=lc)
            binop(ctx, "ttnn.add", s("x = x + residual"), x, x, count=lc)
            self.decode_norm(x, lc)
            g = colp(ctx, x, E, c["FF"], tpa, bias=False, wd=BF8, count=lc, notes="FeedForward.gate (decode)")
            sf = s("x = self._act_fn(self.gate.forward(x)) * self.linear_in.forward(x)")
            unary(ctx, "ttnn.silu", sf, g, count=lc)
            colp(ctx, x, E, c["FF"], tpa, bias=False, wd=BF8, count=lc, notes="FeedForward.linear_in (decode)")
            binop(ctx, "ttnn.multiply", sf, g, g, count=lc)
            o = rowp(ctx, g, c["FF"], E, tpa, bias=False, wd=BF8, count=lc, notes="FeedForward.linear_out (decode)")
            ag(
                ctx,
                o,
                -1,
                tpa,
                caller=s("x = self._ccl_manager.all_gather_persistent_buffer(x, dim=-1, mesh_axis=self._tp_axis", 5),
                count=lc,
            )
            binop(ctx, "ttnn.add", s("x = x + residual", 2), x, x, count=lc)
        self.decode_norm(x, dc)
        o = colp(ctx, x, E, V, tpa, bias=False, wd=BF8, count=dc, notes="final_linear (decode)")
        o = ag(
            ctx,
            o,
            -1,
            tpa,
            caller=s("x = self._ccl_manager.all_gather_persistent_buffer(x, dim=-1, mesh_axis=self._tp_axis", 7),
            count=dc,
        )
        to_layout(ctx, s("return ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)"), o, BF16, TILE, RM, dc)
        self.advance(B, dc)
