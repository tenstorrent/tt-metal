# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from common import *
from flux1 import time_text_embed

AO = "models/tt_dit/blocks/attention_opt.py"
BO = "models/tt_dit/blocks/transformer_block_opt.py"
TF2 = "models/tt_dit/models/transformers/transformer_flux2.py"
MM_CKC_APPROX = ckc("HiFi2", True, True, True)
SDPA_CKC = ckc("HiFi2", False, False, False)
FF_CKC = ckc("HiFi2", False, True, True)


def ring_chunk(arch, sp, tp, n):
    m = {
        (False, 2, 4): {-1: (256, 256)},
        (False, 8, 4): {-1: (256, 256)},
        (True, 2, 2): {-1: (128, 512)},
        (True, 4, 8): {-1: (256, 512), 4096: (128, 256), 4608: (128, 256), 16384: (256, 512)},
        (True, 8, 4): {-1: (256, 512), 16384: (320, 384), 65536: (256, 512)},
    }.get((arch == "bh", sp, tp), {-1: (256, 256)})
    return m.get(n, m[-1])


def opt_attention(
    ctx,
    L1,
    L2,
    D,
    heads,
    hd,
    logical_n,
    logical_l=0,
    pre_only=False,
    bias=True,
    per_head=False,
    fsdp=None,
    addcmul=True,
    ch=None,
    eps=1e-6,
):
    """attention_opt.Attention.forward with sequence_1 [1,L1,D/tp] (TP fractured) and optional sequence_2 [1,L2,D/tp]."""
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn, spn = ctx.axis_size(tp_axis), ctx.axis_size(sp_axis)
    H, Dl = heads // tpn, D // tpn
    ring = ctx.topology == "Ring"
    for L in [L1] + ([L2] if L2 else []):
        colpar(
            ctx,
            [1, L, Dl],
            D,
            3 * D,
            tp_axis,
            bias=bias,
            chunks=3,
            parallel=True,
            ckc_=MM_CKC_APPROX,
            fsdp_axis=fsdp,
            count_hint=ch,
            notes="to_qkv / add_qkv_proj (chunks=3)",
        )
        unsq(ctx, [1, L, Dl], 0, AO + ":555", count_hint=ch)
        dist_rmsnorm(
            ctx,
            [1, 1, L, Dl],
            tp_axis,
            eps=eps,
            heads=H,
            rope_seq=L,
            head_dim=hd,
            per_head=per_head,
            out_shape=[1, H, L, hd],
            src="models/tt_dit/layers/normalization.py:296 (norm_q/norm_k fused rope)",
            count_hint=ch,
        )
        rec(
            ctx,
            "ttnn.experimental.nlp_create_qkv_heads",
            AO + ":544",
            [T([1, 1, L, Dl])],
            {"num_heads": lit(H), "num_kv_heads": lit(0), "transpose_k_heads": lit(False)},
            [T([1, H, L, hd])],
            count_hint=ch,
            notes="_split_heads(v)",
        )
    Lj = L2 or 0
    if spn > 1:
        n = logical_n
        qc, kc = ring_chunk(ctx.arch, spn, tpn, n)
        gy = {4096: 5, 4608: 5}.get(n, 1)
        rec(
            ctx,
            "ttnn.transformer.ring_joint_scaled_dot_product_attention",
            AO + ":631",
            [T([1, H, L1, hd])] * 3 + [T([1, H, Lj, hd])] * 3,
            {
                "joint_strategy": lit("rear"),
                "logical_n": lit(logical_n),
                "logical_l": lit(logical_l),
                "program_config": cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=[ctx.grid[0], ctx.grid[1] - gy],
                    q_chunk_size=qc,
                    k_chunk_size=kc,
                    exp_approx_mode=False,
                ),
                "compute_kernel_config": SDPA_CKC,
                "dim": lit(2),
                "num_links": lit(ctx.links),
                "cluster_axis": lit(sp_axis),
                "topology": lit(ctx.topology),
                "ccl_core_grid_offset": lit([0, ctx.grid[1] - gy]),
            },
            [T([1, H, L1, hd]), T([1, H, Lj, hd]), T([1, H, L1, 32], F32)],
            multi_device=True,
            ccl=ccl_block(ctx, sp_axis, 2),
            count_hint=ch,
            notes="get_ring_sdpa_program_config: chunk sizes from ring_sdpa_chunk_size_map keyed by logical length",
        )
    else:
        rec(
            ctx,
            "ttnn.transformer.joint_scaled_dot_product_attention",
            AO + ":667",
            [T([1, H, L1, hd])] * 3 + [T([1, H, Lj, hd])] * 3,
            {
                "joint_strategy": lit("rear"),
                "program_config": cfg(
                    "SDPAProgramConfig",
                    compute_with_storage_grid_size=[ctx.grid[0], ctx.grid[1] - 1],
                    q_chunk_size=128,
                    k_chunk_size=512,
                    exp_approx_mode=False,
                    min_blocked_pack_tiles=2,
                ),
                "compute_kernel_config": SDPA_CKC,
            },
            [T([1, H, L1, hd]), T([1, H, Lj, hd])],
            count_hint=ch,
        )
    rec(
        ctx, "ttnn.transformer.concatenate_heads", AO + ":679", [T([1, H, L1, hd])], {}, [T([1, L1, Dl])], count_hint=ch
    )
    if L2:
        rec(
            ctx,
            "ttnn.transformer.concatenate_heads",
            AO + ":690",
            [T([1, H, L2, hd])],
            {},
            [T([1, L2, Dl])],
            count_hint=ch,
        )
    if not pre_only:
        for L in [L1] + ([L2] if L2 else []):
            colpar(
                ctx,
                [1, L, Dl],
                D,
                D,
                tp_axis,
                bias=bias,
                parallel=True,
                fsdp_axis=fsdp,
                addcmul=(T([1, L, Dl]), T([1, 1, Dl])) if addcmul else None,
                count_hint=ch,
                notes="to_out / to_add_out with fused gated residual (addcmul)",
            )


def opt_block(ctx, S, P, D, heads, hd, logical_n, logical_l, ff_act, ff_mult, bias, fsdp, ch, per_head=False):
    """transformer_block_opt.TransformerBlock.forward with precomputed temb_mod_params (Flux2)."""
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    Dl = D // tpn
    ring = ctx.topology == "Ring"
    for L in (S, P):
        unsq(ctx, [1, L, Dl], 0, BO + ":296", count_hint=ch)
        dist_layernorm(
            ctx, [1, 1, L, Dl], tp_axis, src="models/tt_dit/layers/normalization.py:463 (norm1/norm2)", count_hint=ch
        )
        sq(ctx, [1, 1, L, Dl], 0, BO + ":296", count_hint=ch)
    opt_attention(ctx, S, P, D, heads, hd, logical_n, logical_l, bias=bias, fsdp=fsdp, ch=ch, per_head=per_head)
    inner = D * ff_mult
    for L in (S, P):
        if ring:
            colpar(
                ctx,
                [1, L, Dl],
                D,
                inner * (2 if ff_act == "swiglu" else 1),
                tp_axis,
                bias=bias,
                parallel=True,
                swiglu=ff_act == "swiglu",
                act=None if ff_act == "swiglu" else ff_act,
                ckc_=FF_CKC,
                fsdp_axis=fsdp,
                count_hint=ch,
                notes="ff1 (Ring fused AG+mm)",
            )
            rowpar_fused_addcmul(
                ctx,
                [1, L, inner // tpn],
                inner,
                D,
                tp_axis,
                T([1, L, Dl]),
                T([1, 1, Dl]),
                bias=bias,
                ckc_=FF_CKC,
                fsdp_axis=fsdp,
                count_hint=ch,
            )
        else:
            all_gather(ctx, [1, L, Dl], 2, tp_axis, src=BO + ":373 -> manager.py:926", count_hint=ch)
            unsq(ctx, [1, L, D], 0, BO + ":379", count_hint=ch)
            colpar(
                ctx,
                [1, 1, L, D],
                D,
                inner * (2 if ff_act == "swiglu" else 1),
                tp_axis,
                bias=bias,
                swiglu=ff_act == "swiglu",
                act=None if ff_act == "swiglu" else ff_act,
                ckc_=FF_CKC,
                fsdp_axis=fsdp,
                count_hint=ch,
                notes="ParallelFeedForward.ff1 (fused swiglu)",
            )
            rowpar(
                ctx, [1, 1, L, inner // tpn], inner, D, tp_axis, bias=bias, ckc_=FF_CKC, fsdp_axis=fsdp, count_hint=ch
            )
            sq(ctx, [1, 1, L, Dl], 0, BO + ":379", count_hint=ch)
            rec(
                ctx,
                "ttnn.addcmul",
                BO + ":382",
                [T([1, L, Dl]), T([1, L, Dl]), T([1, 1, Dl])],
                {},
                [T([1, L, Dl])],
                count_hint=ch,
            )


def flux2_transformer(ctx, S_total=4096, P_total=512, fsdp=False, shard_prompt=False, last_only=False):
    D, heads, hd = 6144, 48, 128
    sp_axis, tp_axis = ctx.sp[1], ctx.tp[1]
    spn, tpn = ctx.axis_size(sp_axis), ctx.axis_size(tp_axis)
    S, Dl = S_total // spn, D // tpn
    P = P_total // spn if shard_prompt else P_total
    fs = sp_axis if fsdp else None
    time_text_embed(ctx, D, 0, True)
    rec(ctx, "ttnn.silu", TF2 + ":352", [T([1, 1, 1, D])], {"output_tensor": lit("in-place")}, [T([1, 1, 1, D])])
    rec(ctx, "ttnn.reshape", TF2 + ":353", [T([1, 1, 1, D]), lit([1, 1, D])], {}, [T([1, 1, D])])
    colpar(ctx, [1, 1, D], D, 17 * D, tp_axis, chunks=17, dtype=BF16, notes="time_mod: one matmul, 17 chunks")
    colpar(ctx, [1, S, 128], 128, D, tp_axis, bias=False, notes="x_embedder")
    colpar(
        ctx,
        [1, P_total, 15360],
        15360,
        D,
        tp_axis,
        bias=False,
        phase="prompt_embed",
        notes="context_embedder (applied once by caller / pipeline)",
    )
    if shard_prompt:
        note("Flux2 4x8 ring uses shard_prompt=True: prompt rows per device = 512/sp.")
    opt_block(ctx, S, P, D, heads, hd, S_total, P_total, "swiglu", 3, False, fs, "per double block x 8 x steps")
    rec(ctx, "ttnn.concat", TF2 + ":381", [TL(T([1, S, Dl]), T([1, P, Dl]))], {"dim": lit(1)}, [T([1, S + P, Dl])])
    L = S + P
    ch = "per single block x 48 x steps"
    unsq(ctx, [1, L, Dl], 0, TF2 + ":154", count_hint=ch)
    dist_layernorm(
        ctx, [1, 1, L, Dl], tp_axis, src="models/tt_dit/layers/normalization.py:463 (single norm)", count_hint=ch
    )
    sq(ctx, [1, 1, L, Dl], 0, TF2 + ":154", count_hint=ch)
    opt_attention(
        ctx, L, 0, D, heads, hd, S_total + P_total, 0, pre_only=True, bias=False, per_head=True, fsdp=fs, ch=ch
    )
    for Lx, tag in ((L, ""), (S, " (last single block: prompt output skipped)")):
        if Lx == S:
            for shp in ([1, L, Dl], [1, L, Dl], [1, L, Dl]):
                getitem(ctx, shp, [[0, None, 1], [0, S, 1], [0, None, 1]], TF2 + ":181", count_hint="last single block")
        colpar(
            ctx,
            [1, Lx, Dl],
            D,
            2 * 3 * D,
            tp_axis,
            bias=False,
            swiglu=True,
            parallel=True,
            fsdp_axis=fs,
            count_hint=ch,
            notes="proj_mlp (fused swiglu)" + tag,
        )
        if ctx.topology == "Ring":
            rowpar_fused_addcmul(
                ctx,
                [1, Lx, Dl],
                4 * D,
                D,
                tp_axis,
                T([1, Lx, Dl]),
                T([1, 1, Dl]),
                bias=False,
                fsdp_axis=fs,
                count_hint=ch,
                notes="input is [x_c_attn, x_c_mlp] list (concat-free K); weight K=(D+3D)/tp",
            )
        else:
            rec(
                ctx,
                "ttnn.experimental.minimal_matmul",
                LIN_SRC + ":691",
                [],
                {
                    "input_tensor": TL(T([1, Lx, Dl]), T([1, Lx, 3 * Dl])),
                    "weight_tensor": T([4 * Dl, D]),
                    "config": mm_cfg(ctx, Lx, 4 * Dl, D),
                    "compute_kernel_config": LIN_CKC,
                },
                [T([1, Lx, D])],
                count_hint=ch,
                notes="RowParallelLinear list input [attn, mlp] (concat-free K)" + tag,
            )
            reduce_scatter(ctx, [1, Lx, D], -1, tp_axis, count_hint=ch)
            rec(
                ctx,
                "ttnn.addcmul",
                TF2 + ":198",
                [T([1, Lx, Dl]), T([1, Lx, Dl]), T([1, 1, Dl])],
                {},
                [T([1, Lx, Dl])],
                count_hint=ch,
            )
        if fs is not None and ctx.axis_size(fs) > 1:
            pass
    unsq(ctx, [1, S, Dl], 0, TF2 + ":400")
    dist_layernorm(ctx, [1, 1, S, Dl], tp_axis, src="models/tt_dit/layers/normalization.py:463 (norm_out)")
    sq(ctx, [1, 1, S, Dl], 0, TF2 + ":400")
    rowpar(ctx, [1, S, Dl], D, 128, tp_axis, bias=False, gather_output=True)
