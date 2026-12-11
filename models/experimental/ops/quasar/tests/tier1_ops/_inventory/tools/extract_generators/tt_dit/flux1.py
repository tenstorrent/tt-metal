# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from common import *
from classic_dit import classic_block, classic_attention, chunk_time

TF = "models/tt_dit/models/transformers/transformer_flux1.py"
EMB = "models/tt_dit/layers/embeddings.py"


def time_text_embed(ctx, D, pooled, guidance, src=EMB):
    f = [1, 1, 1, 128]
    rec(
        ctx,
        "ttnn.multiply",
        EMB + ":226",
        [T([1, 1], F32), T(f, F32)],
        {},
        [T(f, F32)],
        notes="timestep*time_proj_factor (fp32)",
    )
    for op, l in (("ttnn.cos", 227), ("ttnn.sin", 228)):
        rec(ctx, op, f"{EMB}:{l}", [T(f, F32)], {}, [T(f, F32)])
    rec(ctx, "ttnn.concat", EMB + ":229", [TL(T(f, F32), T(f, F32))], {"dim": lit(-1)}, [T([1, 1, 1, 256], F32)])
    linear_(ctx, [1, 1, 1, 256], 256, D, xdtype=F32, notes="TimestepEmbedding.linear_1 (fp32 act)")
    rec(ctx, "ttnn.silu", "models/tt_dit/layers/embeddings.py:105", [T([1, 1, 1, D])], {}, [T([1, 1, 1, D])])
    linear_(ctx, [1, 1, 1, D], D, D, notes="TimestepEmbedding.linear_2")
    if pooled:
        linear_(
            ctx,
            [1, pooled],
            pooled,
            D,
            act=None,
            notes="PixArtAlphaTextProjection.linear_1 (silu via _apply_activation_fn)",
        )
        rec(ctx, "ttnn.silu", "models/tt_dit/layers/linear.py:887", [T([1, D])], {}, [T([1, D])])
        linear_(ctx, [1, D], D, D, notes="PixArtAlphaTextProjection.linear_2")
        rec(
            ctx,
            "ttnn.add_",
            EMB + ":240",
            [T([1, 1, 1, D]), T([1, D])],
            {},
            [T([1, 1, 1, D])],
            notes="output += text_emb (in-place __iadd__)",
        )
    if guidance:
        rec(
            ctx,
            "ttnn.add_",
            EMB + ":247",
            [T([1, 1, 1, D]), T([1, 1, 1, D])],
            {},
            [T([1, 1, 1, D])],
            notes="output += guidance_emb",
        )


def flux1_single_block(ctx, S, P, D, heads, hd, logical_n, qc, kc, ch):
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    Dl = D // tpn
    colpar(ctx, [1, 1, D], D, 3 * D, tp_axis, count_hint=ch, notes="single block time_embed (rows=1)")
    chunk_time(ctx, 3, Dl, "models/tt_dit/blocks/transformer_block.py:336 (_chunk_time3d)", ch)
    for L in (S, P):
        dist_layernorm(
            ctx,
            [1, 1, L, Dl],
            tp_axis,
            count_hint=ch,
            src="models/tt_dit/layers/normalization.py:463 (single block norm)",
        )
        all_gather(ctx, [1, L, Dl], 2, tp_axis, src=TF + ":162 -> manager.py:926", count_hint=ch)
        colpar(ctx, [1, 1, L, D], D, 4 * D, tp_axis, count_hint=ch, notes="proj_mlp")
        rec(
            ctx,
            "ttnn.gelu",
            TF + ":175",
            [T([1, L, 4 * Dl])],
            {"output_tensor": lit("in-place"), "variant": lit("GeluVariant.Tanh")},
            [T([1, L, 4 * Dl])],
            count_hint=ch,
        )
        rec(
            ctx,
            "ttnn.concat",
            TF + ":188",
            [TL(T([1, L, Dl]), T([1, L, 4 * Dl]))],
            {"dim": lit(-1)},
            [T([1, L, 5 * Dl])],
            count_hint=ch,
        )
        rowpar(ctx, [1, 1, L, 5 * Dl], 5 * D, D, tp_axis, count_hint=ch)
        rec(ctx, "ttnn.multiply", TF + ":194", [T([1, 1, Dl]), T([1, L, Dl])], {}, [T([1, L, Dl])], count_hint=ch)
        rec(
            ctx,
            "ttnn.add_",
            TF + ":197",
            [T([1, L, Dl]), T([1, L, Dl])],
            {},
            [T([1, L, Dl])],
            count_hint=ch,
            notes="spatial += ...",
        )
    classic_attention(ctx, S, P, D, heads, hd, logical_n, qc, kc, pre_only=True, ch=ch)


def flux1_transformer(ctx, variant, S_total=4096, P=512):
    D, heads, hd = 3072, 24, 128
    sp_axis, tp_axis = ctx.sp[1], ctx.tp[1]
    spn, tpn = ctx.axis_size(sp_axis), ctx.axis_size(tp_axis)
    S, Dl = S_total // spn, D // tpn
    qc, kc = {
        (True, 2, 2): (128, 512),
        (True, 8, 4): (64, 512),
        (False, 2, 4): (128, 512),
        (False, 8, 4): (128, 256),
    }.get((ctx.arch == "bh", spn, tpn), (128, 512))
    time_text_embed(ctx, D, 768, variant == "dev")
    rec(ctx, "ttnn.silu", TF + ":424", [T([1, 1, 1, D])], {"output_tensor": lit("in-place")}, [T([1, 1, 1, D])])
    rec(ctx, "ttnn.reshape", TF + ":425", [T([1, 1, 1, D]), lit([1, 1, D])], {}, [T([1, 1, D])], notes="Tensor.reshape")
    colpar(ctx, [1, S, 64], 64, D, tp_axis, notes="x_embedder")
    colpar(ctx, [1, P, 4096], 4096, D, tp_axis, notes="context_embedder")
    classic_block(ctx, S, P, D, heads, hd, S_total, qc, kc, ch="per double block x 19 x steps")
    rec(ctx, "ttnn.typecast", TF + ":441", [T([1, P, Dl]), dt(BF16)], {}, [T([1, P, Dl])])
    flux1_single_block(ctx, S, P, D, heads, hd, S_total, qc, kc, "per single block x 38 x steps")
    dist_layernorm(ctx, [1, 1, S, Dl], tp_axis, dyn=False, src="models/tt_dit/layers/normalization.py:463 (norm_out)")
    linear_(ctx, [1, 1, D], D, 2 * D, notes="time_embed_out (replicated Linear, rows=1)")
    chunk_time(ctx, 2, D, "models/tt_dit/blocks/transformer_block.py:336 (_chunk_time3d)")
    all_gather(ctx, [1, S, Dl], 2, tp_axis, src=TF + ":465 -> manager.py:926")
    rec(ctx, "ttnn.add", TF + ":467", [T([1, 1, D]), lit(1)], {}, [T([1, 1, D])], notes="1 + scale")
    rec(ctx, "ttnn.multiply", TF + ":467", [T([1, S, D]), T([1, 1, D])], {}, [T([1, S, D])])
    rec(ctx, "ttnn.add", TF + ":467", [T([1, S, D]), T([1, 1, D])], {}, [T([1, S, D])])
    linear_(ctx, [1, S, D], D, 64, notes="proj_out (replicated Linear)")


def flux1_pipeline_extras(ctx, S):
    rec(
        ctx,
        "ttnn.full",
        "models/tt_dit/pipelines/flux1/pipeline_flux1.py:316",
        [],
        {"shape": lit([1, 1]), "fill_value": lit(0.5), "layout": lay(TILE), "dtype": dt(F32)},
        [T([1, 1], F32)],
        notes="timestep per step (fill_value=t, a python float timestep; 0.5 representative)",
    )
    rec(
        ctx,
        "ttnn.multiply",
        "models/tt_dit/solvers/euler.py:64",
        [T([1, S, 64]), lit("sigma_next-sigma_curr")],
        {},
        [T([1, S, 64])],
        notes="EulerSolver.step",
    )
    rec(
        ctx,
        "ttnn.add",
        "models/tt_dit/solvers/euler.py:64",
        [T([1, S, 64]), T([1, S, 64])],
        {},
        [T([1, S, 64])],
        notes="EulerSolver.step",
    )
