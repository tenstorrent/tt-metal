# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from common import *
from sweep import sweep

T5 = "models/tt_dit/encoders/t5/model_t5.py"


def t5_encoder(ctx, L=512, D=4096, ff=10240, heads=64, umt5=False):
    """T5Encoder.forward (T5-XXL / UMT5-XXL dims). Shared ColParallel/RowParallel linears resolved; T5-local ops
    from an AST sweep of model_t5.py with these resolved companions."""
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    H, hd = heads // tpn, D // heads
    ph = ctx.phase
    rec(
        ctx,
        "ttnn.embedding",
        "models/tt_dit/layers/embeddings.py:646",
        [T([1, L], U32, RM), T([250112 if umt5 else 32128, D], BF16, RM)],
        {"layout": lay(TILE), "runtime_rows": lit(False)},
        [T([1, L, D])],
        notes="token_embeddings (Embedding layer)",
    )
    ch = "per layer x 24"
    # T5RMSNorm (fp32 manual)
    rec(ctx, "ttnn.typecast", T5 + ":207", [T([1, L, D]), dt(F32)], {}, [T([1, L, D], F32)], count_hint=ch)
    rec(ctx, "ttnn.pow", T5 + ":208", [T([1, L, D], F32), lit(2)], {}, [T([1, L, D], F32)], count_hint=ch)
    rec(
        ctx,
        "ttnn.mean",
        T5 + ":208",
        [T([1, L, D], F32)],
        {"dim": lit(-1), "keepdim": lit(True), "compute_kernel_config": NORM_CKC},
        [T([1, L, 1], F32)],
        count_hint=ch,
    )
    rec(ctx, "ttnn.add", T5 + ":209", [T([1, L, 1], F32), lit(1e-6)], {}, [T([1, L, 1], F32)], count_hint=ch)
    rec(ctx, "ttnn.rsqrt", T5 + ":209", [T([1, L, 1], F32)], {}, [T([1, L, 1], F32)], count_hint=ch)
    rec(
        ctx,
        "ttnn.multiply",
        T5 + ":209",
        [T([1, L, D], F32), T([1, L, 1], F32)],
        {},
        [T([1, L, D], F32)],
        count_hint=ch,
    )
    rec(ctx, "ttnn.typecast", T5 + ":210", [T([1, L, D], F32), dt(BF16)], {}, [T([1, L, D])], count_hint=ch)
    rec(ctx, "ttnn.multiply", T5 + ":211", [T([1, D]), T([1, L, D])], {}, [T([1, L, D])], count_hint=ch)
    for _ in range(3):
        colpar(ctx, [1, L, D], D, D, tp_axis, bias=False, count_hint=ch, notes="q/k/v_proj")
    rec(
        ctx,
        "ttnn.concat",
        T5 + ":426",
        [TL(*[T([1, L, D // tpn])] * 3)],
        {"dim": lit(-1)},
        [T([1, L, 3 * D // tpn])],
        count_hint=ch,
    )
    rec(
        ctx,
        "ttnn.transformer.split_query_key_value_and_split_heads",
        T5 + ":431",
        [T([1, L, 3 * D // tpn])],
        {"num_heads": lit(H), "transpose_key": lit(True)},
        [T([1, H, L, hd]), T([1, H, hd, L]), T([1, H, L, hd])],
        count_hint=ch,
    )
    rec(ctx, "ttnn.matmul", T5 + ":435", [T([1, H, L, hd]), T([1, H, hd, L])], {}, [T([1, H, L, L])], count_hint=ch)
    rec(
        ctx,
        "ttnn.add",
        T5 + ":437",
        [T([1, H, L, L]), T([1, H, L, L])],
        {},
        [T([1, H, L, L])],
        count_hint=ch,
        notes="+ position_bias",
    )
    rec(ctx, "ttnn.typecast", T5 + ":438", [T([1, H, L, L]), dt(F32)], {}, [T([1, H, L, L], F32)], count_hint=ch)
    rec(
        ctx,
        "ttnn.softmax",
        T5 + ":439",
        [T([1, H, L, L], F32)],
        {"dim": lit(-1), "compute_kernel_config": NORM_CKC},
        [T([1, H, L, L], F32)],
        count_hint=ch,
    )
    rec(ctx, "ttnn.typecast", T5 + ":440", [T([1, H, L, L], F32), dt(BF16)], {}, [T([1, H, L, L])], count_hint=ch)
    rec(ctx, "ttnn.matmul", T5 + ":441", [T([1, H, L, L]), T([1, H, L, hd])], {}, [T([1, H, L, hd])], count_hint=ch)
    rec(
        ctx,
        "ttnn.transformer.concatenate_heads",
        T5 + ":442",
        [T([1, H, L, hd])],
        {},
        [T([1, L, H * hd])],
        count_hint=ch,
    )
    unsq(ctx, [1, L, D // tpn], 0, T5 + ":444", count_hint=ch)
    all_gather(ctx, [1, 1, L, D // tpn], 3, tp_axis, src=T5 + ":447 -> manager.py:926", count_hint=ch)
    colpar(ctx, [1, 1, L, D], D, D, tp_axis, bias=False, count_hint=ch, notes="o_proj")
    all_gather(ctx, [1, 1, L, D // tpn], 3, tp_axis, src=T5 + ":456 -> manager.py:926", count_hint=ch)
    rec(ctx, "ttnn.reshape", T5 + ":467", [T([1, 1, L, D]), lit([1, L, D])], {}, [T([1, L, D])], count_hint=ch)
    rec(ctx, "ttnn.add", T5 + ":469", [T([1, L, D]), T([1, L, D])], {}, [T([1, L, D])], count_hint=ch)
    # FF
    colpar(ctx, [1, L, D], D, ff, tp_axis, bias=False, act="gelu_tanh", count_hint=ch, notes="wi0 (fused gelu_tanh)")
    colpar(ctx, [1, L, D], D, ff, tp_axis, bias=False, count_hint=ch, notes="wi1")
    rec(
        ctx,
        "ttnn.multiply",
        T5 + ":292",
        [T([1, L, ff // tpn]), T([1, L, ff // tpn])],
        {},
        [T([1, L, ff // tpn])],
        count_hint=ch,
    )
    rowpar(ctx, [1, L, ff // tpn], ff, D, tp_axis, bias=False, count_hint=ch)
    unsq(ctx, [1, L, D // tpn], 0, T5 + ":294", count_hint=ch)
    all_gather(ctx, [1, 1, L, D // tpn], 3, tp_axis, src=T5 + ":297 -> manager.py:926", count_hint=ch)
    # sweep the rest (relative position bias, mask, etc.)
    sweep(ctx, T5, lines=(1, 200), notes="T5 stack/relative-position-bias ops")
    sweep(ctx, T5, lines=(470, 578), notes="T5 relative position bias module")
