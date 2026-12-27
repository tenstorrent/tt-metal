# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Classic tt_dit DiT blocks: blocks/transformer_block.py + blocks/attention.py (Flux.1)."""
from common import *

TB = "models/tt_dit/blocks/transformer_block.py"
AT = "models/tt_dit/blocks/attention.py"
NRM = "models/tt_dit/layers/normalization.py:463"


def classic_attention(
    ctx, S, P, D, heads, hd, logical_n, q_chunk, k_chunk, pre_only=False, joint=True, ch=None, links_attn=None
):
    """Attention.forward with spatial [1,S,D] and prompt [1,P,D] (both gathered, full D)."""
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn = ctx.axis_size(tp_axis)
    H = heads // tpn
    qkvN = 3 * H * hd
    colpar(ctx, [1, S, D], D, 3 * heads * hd, tp_axis, count_hint=ch)
    rec(
        ctx,
        "ttnn.transformer.split_query_key_value_and_split_heads",
        AT + ":265",
        [T([1, S, qkvN])],
        {"num_heads": lit(H), "transpose_key": lit(False), "memory_config": M(DRAM)},
        [T([1, H, S, hd])] * 3,
        count_hint=ch,
    )
    rms_unary(ctx, [1, H, S, hd], 1e-6, src="models/tt_dit/layers/normalization.py:67 (norm_q/norm_k)", count_hint=ch)
    # _apply_rope
    for L in [S] + ([P] if joint else []):
        rec(
            ctx,
            "ttnn.reshape",
            AT + ":371",
            [T([L, hd]), lit([1, 1, L, hd])],
            {},
            [T([1, 1, L, hd])],
            count_hint=ch,
            notes="Tensor.reshape of rope cos/sin",
        )
        rec(
            ctx,
            "ttnn.multiply",
            AT + ":375",
            [T([1, H, L, hd]), T([1, 1, L, hd])],
            {},
            [T([1, H, L, hd])],
            count_hint=ch,
            notes="x*cos, rot*sin",
        )
        rec(ctx, "ttnn.alt_complex_rotate90", AT + ":375", [T([1, H, L, hd])], {}, [T([1, H, L, hd])], count_hint=ch)
        rec(ctx, "ttnn.add", AT + ":375", [T([1, H, L, hd]), T([1, H, L, hd])], {}, [T([1, H, L, hd])], count_hint=ch)
    if joint:
        rec(
            ctx,
            "ttnn.transformer.split_query_key_value_and_split_heads",
            AT + ":278",
            [T([1, P, qkvN])],
            {"num_heads": lit(H), "transpose_key": lit(False), "memory_config": M(DRAM)},
            [T([1, H, P, hd])] * 3,
            count_hint=ch,
        )
        colpar(ctx, [1, P, D], D, 3 * heads * hd, tp_axis, count_hint=ch)
        rms_unary(
            ctx, [1, H, P, hd], 1e-6, src="models/tt_dit/layers/normalization.py:67 (norm_added_q/k)", count_hint=ch
        )
    sdpa_cfg = cfg(
        "SDPAProgramConfig",
        compute_with_storage_grid_size=[ctx.grid[0], ctx.grid[1] - 1],
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
        min_blocked_pack_tiles=2,
    )
    sdpa_ckc = ckc("HiFi2", False, False, False)
    Pj = P if joint else 0
    rec(
        ctx,
        "ttnn.transformer.ring_joint_scaled_dot_product_attention",
        AT + ":295",
        [T([1, H, S, hd])] * 3 + [T([1, H, Pj, hd])] * 3,
        {
            "joint_strategy": lit("rear"),
            "logical_n": lit(logical_n),
            "program_config": sdpa_cfg,
            "compute_kernel_config": sdpa_ckc,
            "dim": lit(2),
            "num_links": lit(ctx.links),
            "cluster_axis": lit(sp_axis),
            "topology": lit(ctx.topology),
            "ccl_core_grid_offset": lit([0, ctx.grid[1] - 1]),
            "persistent_output_buffer_k": lit("ping-pong"),
            "persistent_output_buffer_v": lit("ping-pong"),
        },
        [T([1, H, S, hd]), T([1, H, Pj, hd]), T([1, H, S, 32], F32)],
        multi_device=True,
        ccl=ccl_block(ctx, sp_axis, 2),
        count_hint=ch,
        notes="use_ring_attention = whole tiles per device & ccl_manager present (always true here); ring_size=sp factor",
    )
    if not joint:
        rec(
            ctx,
            "ttnn.zeros",
            AT + ":292",
            [],
            {"shape": lit([1, H, 0, hd]), "layout": lay(TILE), "dtype": dt(BF16)},
            [T([1, H, 0, hd])],
            count_hint=ch,
        )
    rec(
        ctx,
        "ttnn.transformer.concatenate_heads",
        AT + ":336",
        [T([1, H, S, hd])],
        {},
        [T([1, S, H * hd])],
        count_hint=ch,
    )
    if joint:
        rec(
            ctx,
            "ttnn.transformer.concatenate_heads",
            AT + ":338",
            [T([1, H, P, hd])],
            {},
            [T([1, P, H * hd])],
            count_hint=ch,
        )
    if not pre_only:
        for L in [S] + ([P] if joint else []):
            all_gather(ctx, [1, L, H * hd], 2, tp_axis, src=AT + ":341 -> manager.py:926", count_hint=ch)
            colpar(ctx, [1, L, heads * hd], heads * hd, D, tp_axis, count_hint=ch)


def classic_block(ctx, S, P, D, heads, hd, logical_n, q_chunk, k_chunk, ff_act="gelu_tanh", ch=None):
    """TransformerBlock.forward (context_pre_only=False), inputs spatial [1,S,D/tp], prompt [1,P,D/tp]."""
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    Dl = D // tpn
    # time
    colpar(
        ctx,
        [1, 1, D],
        D,
        6 * D,
        tp_axis,
        count_hint=ch,
        notes="norm1_linear / norm1_context_linear (time_embed rows=1)",
    )
    for i in range(6):
        getitem(
            ctx,
            [1, 1, 6 * Dl],
            [[0, None, 1], [0, None, 1], [i * Dl, (i + 1) * Dl, 1]],
            TB + ":336 (_chunk_time3d)",
            count_hint=ch,
        )
    rec(ctx, "ttnn.add", TB + ":237", [T([1, 1, Dl]), lit(1)], {}, [T([1, 1, Dl])], count_hint=ch, notes="1 + scale")
    for L in (S, P):
        unsq(ctx, [1, L, Dl], 0, TB + ":236", count_hint=ch)
        dist_layernorm(ctx, [1, 1, L, Dl], tp_axis, count_hint=ch, src=NRM + " (norm1/norm2/context)")
        sq(ctx, [1, 1, L, Dl], 0, TB + ":234", count_hint=ch)
        all_gather(ctx, [1, L, Dl], 2, tp_axis, src=TB + ":270 -> manager.py:926", count_hint=ch)
    classic_attention(ctx, S, P, D, heads, hd, logical_n, q_chunk, k_chunk, ch=ch)
    for L in (S, P):
        rec(
            ctx,
            "ttnn.multiply",
            TB + ":285",
            [T([1, L, Dl]), T([1, 1, Dl])],
            {},
            [T([1, L, Dl])],
            count_hint=ch,
            notes="attn*gate, ff*gate",
        )
        rec(
            ctx,
            "ttnn.add",
            TB + ":288",
            [T([1, L, Dl]), T([1, L, Dl])],
            {},
            [T([1, L, Dl])],
            count_hint=ch,
            notes="residual adds",
        )
        # ff
        unsq(ctx, [1, L, D], 0, TB + ":303", count_hint=ch)
        colpar(
            ctx,
            [1, 1, L, D],
            D,
            4 * D,
            tp_axis,
            act=ff_act and ("gelu_tanh" if ff_act == "gelu_tanh" else ff_act),
            count_hint=ch,
            notes="ParallelFeedForward.ff1 (fused GELU_TANH)",
        )
        rowpar(ctx, [1, 1, L, 4 * D // tpn], 4 * D, D, tp_axis, count_hint=ch)
        sq(ctx, [1, 1, L, Dl], 0, TB + ":303", count_hint=ch)


def chunk_time(ctx, n, Dl, src, ch=None):
    for i in range(n):
        getitem(ctx, [1, 1, n * Dl], [[0, None, 1], [0, None, 1], [i * Dl, (i + 1) * Dl, 1]], src, count_hint=ch)
