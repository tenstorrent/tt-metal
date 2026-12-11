# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from common import *

AW = "models/tt_dit/models/transformers/wan2_2/attention_wan.py"
TW = "models/tt_dit/models/transformers/wan2_2/transformer_wan.py"
EMB = "models/tt_dit/layers/embeddings.py"
MM_APPROX = ckc("HiFi2", True, True, True)
SDPA_CKC = ckc("HiFi2", False, False, False)
WAN_CHUNK = {
    (False, 2, 4): (256, 256),
    (False, 8, 4): (256, 256),
    (True, 2, 2): (128, 512),
    (True, 8, 4): (288, 512),
    (True, 32, 4): (224, 512),
}


def wan_tokens(width, height, frames=81):
    F = (frames - 1) // 4 + 1
    return F * (height // 16) * (width // 16)


def wan_attention(ctx, S, D, heads, Nlog, fsdp, self_attn=True, P=512, ch=None, q_dtype=BF16):
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn, spn = ctx.axis_size(tp_axis), ctx.axis_size(sp_axis)
    H, Dl, hd = heads // tpn, D // tpn, D // heads
    linear_nonfused = ctx.topology == "Linear" and tpn > 1
    x = [1, 1, S, Dl]
    if linear_nonfused:
        all_gather(ctx, x, 3, tp_axis, hyper=False, src=AW + ":358 -> manager.py:926", count_hint=ch)
        x = [1, 1, S, D]
    if self_attn:
        colpar(
            ctx,
            x,
            D,
            3 * D,
            tp_axis,
            chunks=3,
            parallel=not linear_nonfused,
            ckc_=MM_APPROX,
            fsdp_axis=fsdp,
            count_hint=ch,
            notes="attn1.to_qkv (chunks=3)",
        )
    else:
        colpar(
            ctx,
            x,
            D,
            D,
            tp_axis,
            parallel=not linear_nonfused,
            ckc_=MM_APPROX,
            fsdp_axis=fsdp,
            count_hint=ch,
            notes="attn2.to_q",
        )
        colpar(
            ctx,
            [1, 1, P, D],
            D,
            2 * D,
            tp_axis,
            chunks=2,
            ckc_=MM_APPROX,
            fsdp_axis=fsdp,
            count_hint=ch,
            notes="attn2.to_kv on replicated prompt (chunks=2)",
        )
    for L in [S] if self_attn else [S, P]:
        dist_rmsnorm(
            ctx,
            [1, 1, L, Dl],
            tp_axis,
            eps=1e-6,
            heads=H,
            rope_seq=L if self_attn else None,
            head_dim=hd,
            out_shape=[1, H, L, hd],
            src="models/tt_dit/layers/normalization.py:296 (norm_q/norm_k)",
            count_hint=ch,
        )
        rec(
            ctx,
            "ttnn.experimental.nlp_create_qkv_heads",
            AW + ":404",
            [T([1, 1, L, Dl])],
            {"num_heads": lit(H), "num_kv_heads": lit(0), "transpose_k_heads": lit(False)},
            [T([1, H, L, hd])],
            count_hint=ch,
        )
    if self_attn and spn > 1:
        qc, kc = WAN_CHUNK.get((ctx.arch == "bh", spn, tpn), (256, 256))
        rec(
            ctx,
            "ttnn.transformer.ring_joint_scaled_dot_product_attention",
            AW + ":449",
            [T([1, H, S, hd])] * 3 + [T([1, H, 0, hd])] * 3,
            {
                "joint_strategy": lit("rear"),
                "logical_n": lit(Nlog),
                "program_config": cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=[ctx.grid[0] - 1, ctx.grid[1]],
                    q_chunk_size=qc,
                    k_chunk_size=kc,
                    exp_approx_mode=False,
                    min_blocked_pack_tiles=2,
                ),
                "compute_kernel_config": SDPA_CKC,
                "dim": lit(2),
                "num_links": lit(ctx.links),
                "cluster_axis": lit(sp_axis),
                "topology": lit(ctx.topology),
                "ccl_core_grid_offset": lit([ctx.grid[0] - 1, 0]),
                "use_column_major_ccl": lit(True),
            },
            [T([1, H, S, hd]), T([1, H, 0, hd]), T([1, H, S, 32], F32)],
            multi_device=True,
            ccl=ccl_block(ctx, sp_axis, 2),
            count_hint=ch,
            notes="use_exp_ring_sdpa False assumed (exp ring only on configs that set it; see test_exp_ring_joint_attention)",
        )
    else:
        rec(
            ctx,
            "ttnn.transformer.scaled_dot_product_attention",
            AW + (":484" if self_attn else ":493"),
            [T([1, H, S, hd]), T([1, H, S if self_attn else P, hd]), T([1, H, S if self_attn else P, hd])],
            {
                "is_causal": lit(False),
                "program_config": cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=ctx.grid,
                    q_chunk_size=256,
                    k_chunk_size=256,
                    exp_approx_mode=False,
                    min_blocked_pack_tiles=2,
                ),
                "compute_kernel_config": SDPA_CKC,
            },
            [T([1, H, S, hd])],
            count_hint=ch,
            notes="cross-attn (attn_mask None in t2v pipeline)" if not self_attn else "",
        )
    rec(ctx, "ttnn.transformer.concatenate_heads", AW + ":504", [T([1, H, S, hd])], {}, [T([1, S, Dl])], count_hint=ch)
    unsq(ctx, [1, S, Dl], 0, AW + ":505", count_hint=ch)
    y = [1, 1, S, Dl]
    if linear_nonfused:
        all_gather(ctx, y, 3, tp_axis, hyper=False, src=AW + ":508 -> manager.py:926", count_hint=ch)
        y = [1, 1, S, D]
    if self_attn:
        if not linear_nonfused and tpn > 1:
            colpar(
                ctx,
                y,
                D,
                D,
                tp_axis,
                parallel=True,
                ckc_=MM_APPROX,
                fsdp_axis=fsdp,
                addcmul=(T([1, 1, S, Dl]), T([1, 1, 1, Dl])),
                count_hint=ch,
                notes="attention_wan._to_out_fused_addcmul (AG+mm+addcmul, workers=grid.x//links)",
            )
        else:
            rec(
                ctx,
                "ttnn.experimental.dit_minimal_matmul_addcmul_fused",
                AW + ":288",
                [T(y), T([D, Dl]), lit(1.0), T([1, 1, S, Dl]), T([1, 1, 1, Dl])],
                {
                    "bias_tensor": T([1, Dl]),
                    "config": mm_cfg(ctx, S, D, Dl, grid=ctx.grid),
                    "compute_kernel_config": MM_APPROX,
                },
                [T([1, 1, S, Dl])],
                count_hint=ch,
                notes="attn1 to_out fused gated residual",
            )
    else:
        colpar(ctx, y, D, D, tp_axis, parallel=not linear_nonfused, ckc_=MM_APPROX, count_hint=ch, notes="attn2.to_out")


def wan_block(ctx, S, D, heads, ffn, Nlog, fsdp, ch):
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    Dl = D // tpn
    rec(
        ctx,
        "ttnn.add",
        TW + ":188",
        [T([1, 1, 6, Dl], F32), T([1, 1, 6, Dl], F32)],
        {},
        [T([1, 1, 6, Dl], F32)],
        count_hint=ch,
        notes="scale_shift_table + temb",
    )
    rec(
        ctx,
        "ttnn.chunk",
        TW + ":189",
        [T([1, 1, 6, Dl], F32), lit(6)],
        {"dim": lit(2)},
        [T([1, 1, 1, Dl], F32)] * 6,
        count_hint=ch,
    )
    rec(
        ctx,
        "ttnn.typecast",
        TW + ":194",
        [T([1, 1, 1, Dl], F32)],
        {"dtype": dt(BF16)},
        [T([1, 1, 1, Dl])],
        count_hint=ch,
    )
    rec(
        ctx,
        "ttnn.add",
        TW + ":198",
        [lit(1.0), T([1, 1, 1, Dl], F32)],
        {},
        [T([1, 1, 1, Dl], F32)],
        count_hint=ch,
        notes="1.0 + scale (radd)",
    )
    dist_layernorm(
        ctx,
        [1, 1, S, Dl],
        tp_axis,
        src="models/tt_dit/layers/normalization.py:463 (norm1/norm3)",
        count_hint=ch,
        notes="dynamic weight/bias fp32 [1,1,1,D/tp]",
    )
    wan_attention(ctx, S, D, heads, Nlog, fsdp, True, ch=ch)
    dist_layernorm(
        ctx,
        [1, 1, S, Dl],
        tp_axis,
        dyn=False,
        affine=True,
        eps=1e-6,
        src="models/tt_dit/layers/normalization.py:463 (norm2, elementwise affine)",
        count_hint=ch,
    )
    wan_attention(ctx, S, D, heads, Nlog, fsdp, False, ch=ch)
    rec(ctx, "ttnn.add", TW + ":222", [T([1, 1, S, Dl]), T([1, 1, S, Dl])], {}, [T([1, 1, S, Dl])], count_hint=ch)
    if ctx.topology == "Linear":
        x = [1, 1, S, Dl]
        if tpn > 1:
            all_gather(ctx, x, 3, tp_axis, hyper=False, src=TW + ":231 -> manager.py:926", count_hint=ch)
            x = [1, 1, S, D]
        colpar(
            ctx,
            x,
            D,
            ffn,
            tp_axis,
            act="gelu_tanh",
            ckc_=LIN_CKC,
            fsdp_axis=fsdp,
            count_hint=ch,
            notes="ffn.ff1 (ParallelFeedForward gelu-tanh fused)",
        )
        rowpar(ctx, [1, 1, S, ffn // tpn], ffn, D, tp_axis, fsdp_axis=fsdp, count_hint=ch)
        rec(
            ctx,
            "ttnn.addcmul",
            TW + ":238",
            [T([1, 1, S, Dl]), T([1, 1, S, Dl]), T([1, 1, 1, Dl])],
            {},
            [T([1, 1, S, Dl])],
            count_hint=ch,
        )
    else:
        colpar(
            ctx,
            [1, 1, S, Dl],
            D,
            ffn,
            tp_axis,
            act="gelu_tanh",
            parallel=True,
            fsdp_axis=fsdp,
            count_hint=ch,
            notes="ffn.ff1 Ring fused AG+mm",
        )
        rowpar_fused_addcmul(
            ctx,
            [1, 1, S, ffn // tpn],
            ffn,
            D,
            tp_axis,
            T([1, 1, S, Dl]),
            T([1, 1, 1, Dl]),
            fsdp_axis=fsdp,
            count_hint=ch,
        )


def wan_transformer(ctx, width, height, model_type="t2v", fsdp=False, steps=40):
    D, heads, ffn = 5120, 40, 13824
    sp_axis, tp_axis = ctx.sp[1], ctx.tp[1]
    spn, tpn = ctx.axis_size(sp_axis), ctx.axis_size(tp_axis)
    N = wan_tokens(width, height)
    div = 32 * spn
    Np = -(-N // div) * div
    S, Dl = Np // spn, D // tpn
    fs = sp_axis if fsdp else None
    inC = (16 if model_type == "t2v" else 36) * 4
    # timestep conditioning (Timesteps + TimestepEmbedding fp32 + RowParallel time_proj)
    f = [1, 1, 1, 128]
    rec(
        ctx,
        "ttnn.multiply",
        EMB + ":62",
        [T([1, 1], F32), T(f, F32)],
        {},
        [T(f, F32)],
        notes="Timesteps scale*t*factor",
    )
    for op, l in (("ttnn.cos", 63), ("ttnn.sin", 64)):
        rec(ctx, op, f"{EMB}:{l}", [T(f, F32)], {}, [T(f, F32)])
    rec(ctx, "ttnn.concat", EMB + ":66", [TL(T(f, F32), T(f, F32))], {"dim": lit(-1)}, [T([1, 1, 1, 256], F32)])
    linear_(ctx, [1, 1, 1, 256], 256, D, xdtype=F32, wdtype=F32, notes="time_embedder.linear_1 (fp32)")
    rec(ctx, "ttnn.silu", EMB + ":105", [T([1, 1, 1, D], F32)], {}, [T([1, 1, 1, D], F32)])
    colpar(ctx, [1, 1, 1, D], D, D, tp_axis, wdtype=F32, xdtype=F32, notes="time_embedder.linear_2 (ColParallel, fp32)")
    rec(ctx, "ttnn.silu", EMB + ":593", [T([1, 1, 1, Dl], F32)], {}, [T([1, 1, 1, Dl], F32)])
    rowpar(ctx, [1, 1, 1, Dl], D, 6 * D, tp_axis, wdtype=F32, xdtype=F32, notes="time_proj RowParallel (fp32)")
    sq(ctx, [1, 1, 1, 6 * Dl], -2, TW + ":459", dtype=F32)
    # text conditioning (PixArtAlpha gelu_tanh), once per prompt
    linear_(
        ctx,
        [1, 1, 512, 4096],
        4096,
        D,
        act="gelu_tanh",
        phase="text_cond",
        notes="text_embedder.linear_1 (fused gelu_tanh)",
    )
    linear_(ctx, [1, 1, 512, D], D, D, phase="text_cond", notes="text_embedder.linear_2")
    # patch embed
    rec(
        ctx,
        "ttnn.experimental.minimal_matmul",
        EMB + ":536",
        [T([1, 1, S, inC])],
        {
            "weight_tensor": T([inC, Dl]),
            "bias_tensor": T([1, Dl]),
            "compute_kernel_config": ckc("HiFi2", False, True, False),
        },
        [T([1, 1, S, Dl])],
        notes="WanPatchEmbed (in_channels*1*2*2, TP-fractured out); auto config",
    )
    wan_block(ctx, S, D, heads, ffn, N, fs, f"per block x 40 blocks x {steps} steps x 2 (cond/uncond)")
    rec(
        ctx,
        "ttnn.add",
        TW + ":638",
        [T([1, 1, 2, Dl], F32), T([1, 1, 1, Dl], F32)],
        {},
        [T([1, 1, 2, Dl], F32)],
        notes="scale_shift_table + temb",
    )
    rec(ctx, "ttnn.chunk", TW + ":640", [T([1, 1, 2, Dl], F32), lit(2), lit(-2)], {}, [T([1, 1, 1, Dl], F32)] * 2)
    rec(ctx, "ttnn.add", TW + ":643", [T([1, 1, 1, Dl], F32), lit(1)], {}, [T([1, 1, 1, Dl], F32)])
    dist_layernorm(ctx, [1, 1, S, Dl], tp_axis, dtype=F32, src="models/tt_dit/layers/normalization.py:463 (norm_out)")
    x = [1, 1, S, Dl]
    if tpn > 1:
        all_gather(ctx, x, 3, tp_axis, hyper=False, dtype=F32, src=TW + ":647 -> manager.py:926")
    linear_(
        ctx,
        [1, 1, S, D],
        D,
        64,
        xdtype=F32,
        dtype=F32,
        ckc_=ckc("HiFi4", False, True, False),
        notes="proj_out (replicated Linear, fp32 out)",
    )
    all_gather(ctx, [1, 1, S, 64], 2, sp_axis, hyper=False, dtype=F32, src=TW + ":656 -> manager.py:926")
    rec(
        ctx,
        "ttnn.lerp",
        TW + ":702",
        [T([1, 1, Np, 64], F32), T([1, 1, Np, 64], F32), T([1, 1], F32)],
        {},
        [T([1, 1, Np, 64], F32)],
        notes="CFG combine (combined_step); guidance_scale as 1-element device tensor",
    )
    return S, N, Np
