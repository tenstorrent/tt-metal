# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tt_dit_rest: traced static extraction for LTX-2.3, MiniMax-H3, Ideogram 4 and tt_dit common unit tests.

Plain python; does not import ttnn. Mirrors tools/extract_generators/tt_dit conventions (common.py).
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

TD = "models/tt_dit/"
TM = TD + "tests/models/"
TU = TD + "tests/unit/"
LIN = TD + "layers/linear.py"
NRM = TD + "layers/normalization.py"
EMB = TD + "layers/embeddings.py"
MGR = TD + "parallel/manager.py"
LA = TD + "models/transformers/ltx/attention_ltx.py"
LT = TD + "models/transformers/ltx/transformer_ltx.py"
HA = TD + "models/transformers/minimax_h3/attention_minimax_h3.py"
HB = TD + "models/transformers/minimax_h3/transformer_block_minimax_h3.py"
HT = TD + "models/transformers/minimax_h3/transformer_minimax_h3.py"
HR = TD + "models/transformers/minimax_h3/token_refiner_minimax_h3.py"
IT = TD + "models/transformers/transformer_ideogram4.py"
IP = TD + "pipelines/ideogram4/pipeline_ideogram4.py"

MM_APPROX = ckc("HiFi2", True, True, True)  # attention mm_compute_kernel_config
FF_CKC = ckc("HiFi2", False, True, True)  # ffn / Linear default
HIFI4_L1 = ckc("HiFi4", False, True, True)
HIFI4_NOL1 = ckc("HiFi4", False, True, False)
SDPA_CKC = ckc("HiFi2", False, False, False)
ROPE_CKC = ckc("HiFi4", False, True, True)


def tpl(x):
    return list(x)


# ------------------------------------------------------------------ generic extra emitters
def mesh_part(ctx, shape, dim, axis, src, dtype=BF16, layout=TILE, ch=None, phase=None, notes=""):
    n = ctx.axis_size(axis)
    if n == 1:
        return
    d = dim if dim >= 0 else dim + len(shape)
    out = list(shape)
    out[d] //= n
    rec(
        ctx,
        "ttnn.mesh_partition",
        src,
        [T(shape, dtype, layout), lit(dim)],
        {"cluster_axis": lit(axis)},
        [T(out, dtype, layout)],
        multi_device=True,
        ccl=ccl_block(ctx, axis, d),
        count_hint=ch,
        phase=phase,
        notes=notes or "local slice of a replicated tensor along the mesh axis (no fabric traffic)",
    )


def ag_pb(ctx, shape, dim, axis, src, dtype=BF16, hyper=False, ch=None, phase=None, notes="", persistent=True):
    """CCLManager.all_gather_persistent_buffer / all_gather."""
    return all_gather(
        ctx,
        shape,
        dim,
        axis,
        persistent=persistent,
        hyper=hyper,
        src=src + " -> manager.py:926",
        dtype=dtype,
        count_hint=ch,
        notes=notes,
        phase=phase,
    )


def op(ctx, name, src, args, kwargs=None, outs=(), ch=None, conf="inferred", notes="", phase=None):
    return rec(ctx, name, src, args, kwargs or {}, outs, confidence=conf, notes=notes, count_hint=ch, phase=phase)


def ring_sdpa(
    ctx,
    H,
    S,
    hd,
    logical_n,
    qc,
    kc,
    axis,
    src,
    grid,
    offset,
    kvS=None,
    is_cross=False,
    col_major=True,
    ch=None,
    notes="",
    dtype=BF16,
    dynamic=False,
    joint=0,
    op_name="ttnn.transformer.ring_joint_scaled_dot_product_attention",
    extra=None,
):
    kvS = kvS or S
    kw = {
        "joint_strategy": lit("rear"),
        "logical_n": logical_n,
        "is_cross": lit(True) if is_cross else None,
        "program_config": cfg(
            "SDPAProgramConfig",
            compute_with_storage_grid_size=list(grid),
            q_chunk_size=qc,
            k_chunk_size=kc,
            exp_approx_mode=False,
            min_blocked_pack_tiles=2,
        ),
        "compute_kernel_config": SDPA_CKC,
        "dim": lit(2),
        "num_links": lit(ctx.links),
        "cluster_axis": lit(axis),
        "topology": lit(ctx.topology),
        "ccl_core_grid_offset": lit(list(offset)),
        "use_column_major_ccl": lit(True) if col_major else None,
        "dynamic_local_n": lit(True) if dynamic else None,
        "persistent_output_buffer_k": lit("ping-pong persistent"),
        "persistent_output_buffer_v": lit("ping-pong persistent"),
    }
    if extra:
        kw.update(extra)
    args = [T([1, H, S, hd], dtype), T([1, H, kvS, hd], dtype), T([1, H, kvS, hd], dtype)] + [
        T([1, H, joint, hd], dtype)
    ] * 3
    return rec(
        ctx,
        op_name,
        src,
        args,
        kw,
        [T([1, H, S, hd]), T([1, H, joint, hd]), T([1, H, S, 32], F32)],
        multi_device=True,
        ccl=ccl_block(ctx, axis, 2),
        count_hint=ch,
        notes=notes,
    )


def sdpa(ctx, q, k, mask, qc, kc, grid, src, ch=None, notes="", extra=None):
    kw = {
        "attn_mask": mask,
        "is_causal": lit(False),
        "program_config": cfg(
            "SDPAProgramConfig",
            compute_with_storage_grid_size=list(grid),
            q_chunk_size=qc,
            k_chunk_size=kc,
            exp_approx_mode=False,
            min_blocked_pack_tiles=2,
        ),
        "compute_kernel_config": SDPA_CKC,
    }
    if extra:
        kw.update(extra)
    return rec(
        ctx,
        "ttnn.transformer.scaled_dot_product_attention",
        src,
        [T(q), T(k), T(k)],
        kw,
        [T(q)],
        count_hint=ch,
        notes=notes,
    )


def agmm(
    ctx,
    x,
    K,
    Nd,
    axis,
    src=LIN + ":481",
    chunks=1,
    chunk_sizes=None,
    act=None,
    swiglu=False,
    addcmul=None,
    force_transpose=True,
    ck=None,
    notes="",
    ch=None,
    cfg_=None,
    workers=None,
    wdtype=BF16,
    bias=True,
    dtype=None,
    scalar=1.0,
):
    nout = Nd // 2 if swiglu else Nd
    if chunk_sizes:
        outs = [T(list(x[:-1]) + [c]) for c in chunk_sizes]
    else:
        outs = [T(list(x[:-1]) + [nout // chunks]) for _ in range(chunks)]
    kw = {
        "input_tensor": T(x),
        "weight_tensor": T([K, Nd], wdtype),
        "bias_tensor": T([1, Nd], wdtype) if bias else None,
        "config": cfg_
        or cfg(
            "MinimalMatmulConfig",
            blocking=f"get_agmm_config(M={x[-2]},K={K},N={Nd})",
            compute_with_storage_grid_size="agmm grid",
        ),
        "fused_activation": acts(act) if act else None,
        "compute_kernel_config": ck or LIN_CKC,
        "persistent_output_buffer": lit("ping-pong persistent"),
        "num_links": lit(ctx.links),
        "topology": lit(ctx.topology),
        "cluster_axis": lit(axis),
        "force_transpose": lit(force_transpose),
        "num_workers_per_link": lit(workers) if workers else lit("from get_agmm_config"),
        "num_buffers_per_channel": lit(24 if ctx.arch == "bh" else 48),
        "chunks": lit(chunks),
        "chunk_sizes": lit(list(chunk_sizes)) if chunk_sizes else None,
        "fuse_swiglu": lit(True) if swiglu else None,
        "dtype": dt(dtype) if dtype else None,
        "scalar": lit(scalar) if addcmul else None,
        "addcmul_input_tensor1": addcmul[0] if addcmul else None,
        "addcmul_input_tensor2": addcmul[1] if addcmul else None,
    }
    return rec(
        ctx,
        "ttnn.experimental.all_gather_minimal_matmul_async",
        src,
        [],
        kw,
        outs,
        multi_device=True,
        ccl=ccl_block(ctx, axis, 3),
        count_hint=ch,
        notes=notes,
    )


FABRIC = {(4096, 1024): (16, 8, 4, 2, 2), (4096, 32): (16, 8, 1, 2, 1), (4096, 512): (16, 8, 2, 2, 2)}


def fabric_hit(ctx, K, Nd):
    if ctx.arch != "bh" or ctx.grid != [12, 10]:
        return None
    return FABRIC.get((K, Nd))


def strided_agmm(ctx, x, K, Nd, axis, fab, src, act=None, addcmul=None, ck=None, ch=None, notes="", bias=True):
    mb, kb, nb, sh, sw = fab
    kw = {
        "persistent_output_buffer": lit("ping-pong persistent"),
        "dim": lit(3),
        "strided_all_gather_core_grid_offset": lit([0, 8]),
        "num_links": lit(ctx.links),
        "memory_config_ag": M(DRAM),
        "topology": lit(ctx.topology),
        "cluster_axis": lit(axis),
        "bias": T([1, Nd]) if bias else None,
        "fused_activation": acts(act) if act else None,
        "config": cfg(
            "MinimalMatmulConfig",
            M_block_size=mb,
            K_block_size=kb,
            N_block_size=nb,
            subblock_h=sh,
            subblock_w=sw,
            compute_with_storage_grid_size=[12, 8],
        ),
        "memory_config_mm": M(DRAM),
        "compute_kernel_config": ck or LIN_CKC,
        "num_workers_per_link": lit(3),
        "num_buffers_per_channel": lit(8),
        "read_local_slice_from_input": lit(True),
        "chunks": lit(1),
    }
    if addcmul:
        kw.update(
            {"fused_ternary_input_a": addcmul[0], "fused_ternary_input_b": addcmul[1], "fused_ternary_scalar": lit(1.0)}
        )
    x4 = [1] * (4 - len(x)) + list(x)
    return rec(
        ctx,
        "ttnn.experimental.strided_all_gather_minimal_matmul_async",
        src,
        [T(x4), T([K, Nd])],
        kw,
        [T(x4[:-1] + [K]), T(x4[:-1] + [Nd])],
        multi_device=True,
        ccl=ccl_block(ctx, axis, 3),
        count_hint=ch,
        notes=("fabric-bound shape hit in utils/matmul.py fabric_agmm_configs (M wildcard). " + notes).strip(),
    )


def col_ring(
    ctx,
    x,
    K,
    N_total,
    axis,
    chunks=None,
    chunk_sizes=None,
    act=None,
    swiglu=False,
    ck=None,
    ch=None,
    notes="",
    src=LIN + ":481",
    force_transpose=True,
    bias=True,
    wdtype=BF16,
):
    """ColParallelLinear.forward with parallel_config on Ring + TP>1 + K-sharded input."""
    tpn = ctx.axis_size(axis)
    Nd = N_total // tpn
    if (chunks in (None, 1)) and wdtype == BF16:
        fab = fabric_hit(ctx, K, Nd)
        if fab:
            return strided_agmm(ctx, x, K, Nd, axis, fab, LIN + ":326", act=act, ck=ck, ch=ch, notes=notes, bias=bias)
    cs = [c // tpn for c in chunk_sizes] if chunk_sizes else None
    return agmm(
        ctx,
        x,
        K,
        Nd,
        axis,
        src=src,
        chunks=chunks or 1,
        chunk_sizes=cs,
        act=act,
        swiglu=swiglu,
        ck=ck,
        ch=ch,
        notes=notes,
        force_transpose=force_transpose,
        bias=bias,
        wdtype=wdtype,
    )


def timesteps(ctx, ts_shape, nch, src, dtype=F32, factor_dtype=None, scale_mult=True, ch=None, phase=None):
    """layers/embeddings.py Timesteps.forward: (scale*t)*factor, cos, sin, concat."""
    half = nch // 2
    fd = factor_dtype or dtype
    outshape = list(ts_shape[:-1]) + [half]
    if len(ts_shape) == 2:
        outshape = [1, 1, ts_shape[0], half]
    if scale_mult:
        op(
            ctx,
            "ttnn.multiply",
            src + ":62",
            [T(ts_shape, dtype), lit(1)],
            {},
            [T(ts_shape, dtype)],
            ch=ch,
            phase=phase,
            notes="`self.scale * timestep` (scale=1) -> Tensor.__rmul__",
        )
    op(
        ctx,
        "ttnn.multiply",
        src + ":62",
        [T(ts_shape, dtype), T([1, 1, 1, half], fd)],
        {},
        [T(outshape, dtype)],
        ch=ch,
        phase=phase,
        notes="timestep * time_proj_factor",
    )
    op(ctx, "ttnn.cos", src + ":63", [T(outshape, dtype)], {}, [T(outshape, dtype)], ch=ch, phase=phase)
    op(ctx, "ttnn.sin", src + ":64", [T(outshape, dtype)], {}, [T(outshape, dtype)], ch=ch, phase=phase)
    o = outshape[:-1] + [nch]
    op(
        ctx,
        "ttnn.concat",
        src + ":66",
        [TL(T(outshape, dtype), T(outshape, dtype))],
        {"dim": lit(-1)},
        [T(o, dtype)],
        ch=ch,
        phase=phase,
    )
    return o


# =================================================================== LTX-2.3
LTX_D, LTX_AD, LTX_H, LTX_HD, LTX_AHD = 4096, 2048, 32, 128, 64


def ltx_attn(
    ctx, kind, S, Nlog, gated, grows, P=None, Sa=32, mask=False, skip_qk=False, ch=None, nlog_v=None, addcmul=True
):
    """attention_ltx.py LTXAttention.forward. kind in self_v, text_v, self_a, text_a, a2v, v2a.
    S = per-device query rows. grows = rows of the addcmul gate (1, or S for per-token i2v modulation)."""
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn, spn = ctx.axis_size(tp_axis), ctx.axis_size(sp_axis)
    audio_dim = kind in ("self_a", "text_a", "a2v", "v2a")
    dim = LTX_AD if audio_dim else LTX_D
    hd = dim // LTX_H
    Hl = LTX_H // tpn
    Dl = dim // tpn
    qin = LTX_D if kind == "a2v" else dim
    outd = LTX_D if kind == "a2v" else dim
    ring = ctx.topology == "Ring" and tpn > 1
    linear_nf = ctx.topology == "Linear" and tpn > 1
    fuse_gate = gated and ring
    gate_pad = 32
    x = [1, 1, S, qin // tpn]
    tag = f"[{kind}]"
    if linear_nf:
        ag_pb(ctx, x, 3, tp_axis, LA + ":627", ch=ch)
        x = [1, 1, S, qin]
    is_self = kind.startswith("self")
    # --- projections
    if is_self:
        if ring:
            if fuse_gate:
                agmm(
                    ctx,
                    x,
                    qin,
                    3 * Dl + gate_pad,
                    tp_axis,
                    chunks=4,
                    chunk_sizes=[Dl, Dl, Dl, gate_pad],
                    ck=MM_APPROX,
                    ch=ch,
                    notes=f"{tag} to_qkv with fused per-head gate chunk (chunk_sizes [D,D,D,gate]/tp)",
                )
            else:
                agmm(ctx, x, qin, 3 * Dl, tp_axis, chunks=3, ck=MM_APPROX, ch=ch, notes=f"{tag} to_qkv (chunks=3)")
        else:
            colpar(ctx, x, qin, 3 * dim, tp_axis, chunks=3, ckc_=MM_APPROX, count_hint=ch, notes=f"{tag} to_qkv")
        kvL = S
    else:
        if ring:
            if fuse_gate:
                agmm(
                    ctx,
                    x,
                    qin,
                    Dl + gate_pad,
                    tp_axis,
                    chunks=2,
                    chunk_sizes=[Dl, gate_pad],
                    ck=MM_APPROX,
                    ch=ch,
                    notes=f"{tag} to_q with fused gate chunk",
                )
            else:
                col_ring(ctx, x, qin, dim, tp_axis, ck=MM_APPROX, ch=ch, notes=f"{tag} to_q", src=LA + ":672")
        else:
            colpar(ctx, x, qin, dim, tp_axis, ckc_=MM_APPROX, count_hint=ch, notes=f"{tag} to_q")
        # K/V source
        if kind in ("text_v", "text_a"):
            ctxd = LTX_D if kind == "text_v" else LTX_AD
            kvL = P
            colpar(
                ctx,
                [1, 1, P, ctxd],
                ctxd,
                2 * dim,
                tp_axis,
                chunks=2,
                ckc_=MM_APPROX,
                count_hint=ch,
                notes=f"{tag} to_kv on replicated prompt (chunks=2)",
            )
        elif kind == "a2v":
            kvL = Sa * spn
            kvx = [1, 1, kvL, LTX_AD // tpn]
            if ring:
                agmm(
                    ctx,
                    kvx,
                    LTX_AD,
                    2 * Dl,
                    tp_axis,
                    chunks=2,
                    ck=MM_APPROX,
                    ch=ch,
                    notes=f"{tag} to_kv on TP-sharded SP-gathered audio context",
                )
            else:
                ag_pb(ctx, kvx, 3, tp_axis, LA + ":659", ch=ch)
                colpar(ctx, [1, 1, kvL, LTX_AD], LTX_AD, 2 * dim, tp_axis, chunks=2, ckc_=MM_APPROX, count_hint=ch)
        else:  # v2a
            kvL = nlog_v  # local video rows
            kvx = [1, 1, kvL, LTX_D // tpn]
            if ring:
                agmm(
                    ctx,
                    kvx,
                    LTX_D,
                    2 * Dl,
                    tp_axis,
                    chunks=2,
                    ck=MM_APPROX,
                    ch=ch,
                    notes=f"{tag} to_kv on TP-sharded video context",
                )
            else:
                ag_pb(ctx, kvx, 3, tp_axis, LA + ":659", ch=ch)
                colpar(ctx, [1, 1, kvL, LTX_D], LTX_D, 2 * dim, tp_axis, chunks=2, ckc_=MM_APPROX, count_hint=ch)
    # --- gate
    if fuse_gate:
        op(
            ctx,
            "ttnn.slice",
            LA + ":576",
            [T([1, 1, S, gate_pad]), lit([0, 0, 0, 0]), lit([1, 1, S, Hl])],
            {},
            [T([1, 1, S, Hl])],
            ch=ch,
            notes=f"{tag} unpad gate logits",
        )
        op(ctx, "ttnn.sigmoid", LA + ":584", [T([1, 1, S, Hl])], {}, [T([1, 1, S, Hl])], ch=ch)
        op(ctx, "ttnn.multiply", LA + ":584", [T([1, 1, S, Hl]), lit(2.0)], {}, [T([1, 1, S, Hl])], ch=ch)
        op(ctx, "ttnn.permute", LA + ":585", [T([1, 1, S, Hl]), lit([1, 3, 2, 0])], {}, [T([1, Hl, S, 1])], ch=ch)
    elif gated:
        # Linear topology: separate to_gate_logits projection on the gathered activation
        colpar(ctx, x, qin, LTX_H, tp_axis, count_hint=ch, notes=f"{tag} to_gate_logits (unfused gate)")
        op(ctx, "ttnn.sigmoid", LA + ":584", [T([1, 1, S, Hl])], {}, [T([1, 1, S, Hl])], ch=ch)
        op(ctx, "ttnn.multiply", LA + ":584", [T([1, 1, S, Hl]), lit(2.0)], {}, [T([1, 1, S, Hl])], ch=ch)
        op(ctx, "ttnn.permute", LA + ":585", [T([1, 1, S, Hl]), lit([1, 3, 2, 0])], {}, [T([1, Hl, S, 1])], ch=ch)
    # --- qk norm (DistributedRMSNorm, affine) fused with head split
    dist_rmsnorm(
        ctx,
        [1, 1, S, Dl],
        tp_axis,
        heads=Hl,
        out_shape=[1, Hl, S, hd],
        src=NRM + ":296 (norm_q)",
        count_hint=ch,
        notes=f"{tag} norm_q",
    )
    dist_rmsnorm(
        ctx,
        [1, 1, kvL, Dl],
        tp_axis,
        heads=Hl,
        out_shape=[1, Hl, kvL, hd],
        src=NRM + ":296 (norm_k)",
        count_hint=ch,
        notes=f"{tag} norm_k",
    )
    rec(
        ctx,
        "ttnn.experimental.nlp_create_qkv_heads",
        LA + ":688",
        [T([1, 1, kvL, Dl])],
        {"num_heads": lit(Hl), "num_kv_heads": lit(0), "transpose_k_heads": lit(False)},
        [T([1, Hl, kvL, hd])],
        count_hint=ch,
    )
    # --- cross K/V SP gather (attention unit test: unreplicated text context)
    if (
        kind in ("text_v", "text_a")
        and spn > 1
        and ctx.topology == "Linear"
        and ctx.reached_from
        and "attention_ltx" in ctx.reached_from[0]
    ):
        ag_pb(ctx, [1, Hl, kvL, hd], 2, sp_axis, LA + ":713", ch=ch)
        ag_pb(ctx, [1, Hl, kvL, hd], 2, sp_axis, LA + ":714", ch=ch)
        kvL = kvL * spn
    # --- rope
    if kind in ("self_v", "self_a", "a2v", "v2a"):
        rec(
            ctx,
            "ttnn.experimental.rotary_embedding_llama",
            LA + ":719",
            [T([1, Hl, S, hd]), T([1, Hl, S, hd]), T([1, Hl, S, hd]), T([1, 1, 32, 32])],
            {"compute_kernel_config": ROPE_CKC},
            [T([1, Hl, S, hd])],
            count_hint=ch,
            notes=f"{tag} q rope",
        )
        if kvL != S:
            rec(
                ctx,
                "ttnn.experimental.rotary_embedding_llama",
                LA + ":722",
                [T([1, Hl, kvL, hd]), T([1, Hl, kvL, hd]), T([1, Hl, kvL, hd]), T([1, 1, 32, 32])],
                {"compute_kernel_config": ROPE_CKC},
                [T([1, Hl, kvL, hd])],
                count_hint=ch,
                notes=f"{tag} k rope",
            )
    # --- sdpa
    grid = ctx.grid
    wgrid = [grid[0] - 1, grid[1]]
    ring_chunk = {("bh", 8, 4): (128, 512), ("bh", 2, 2): (128, 512)}.get((ctx.arch, spn, tpn), (256, 256))
    if skip_qk:
        pass
    elif kind in ("self_v", "self_a"):
        if spn > 1 and not mask:
            ring_sdpa(
                ctx,
                Hl,
                S,
                hd,
                lit(Nlog),
                ring_chunk[0],
                ring_chunk[1],
                sp_axis,
                LA + ":744",
                wgrid,
                [wgrid[0], 0],
                ch=ch,
                notes=f"{tag} logical_n=N_real ({Nlog}); _ring_pc_by_n keyed on padded N "
                "never hits since callers pass N_real -> mesh default chunk",
            )
        elif spn > 1:
            ag_pb(ctx, [1, Hl, S, hd], 2, sp_axis, LA + ":778", ch=ch)
            ag_pb(ctx, [1, Hl, S, hd], 2, sp_axis, LA + ":779", ch=ch)
            sdpa(
                ctx,
                [1, Hl, S, hd],
                [1, Hl, S * spn, hd],
                T([1, 1, S, S * spn]),
                256,
                256,
                grid,
                LA + ":780",
                ch=ch,
                notes=f"{tag} masked audio self-attn (column -inf mask for SP padding)",
            )
        else:
            sdpa(ctx, [1, Hl, S, hd], [1, Hl, S, hd], None, 256, 256, grid, LA + ":790", ch=ch)
    elif kind == "v2a" and spn > 1:
        cq = {("bh", 8, 4): 32, ("bh", 4, 2): 64}.get((ctx.arch, spn, tpn), ring_chunk[0])
        ring_sdpa(
            ctx,
            Hl,
            S,
            hd,
            lit(Nlog),
            cq,
            ring_chunk[1],
            sp_axis,
            LA + ":803",
            wgrid,
            [wgrid[0], 0],
            kvS=kvL,
            is_cross=True,
            ch=ch,
            notes=f"{tag} V2A cross ring SDPA (K/V SP-sharded video, fused gather)",
        )
    else:
        bykey = {(1216, 32): (128, 128), (4864, 32): (192, 128), (1216, 256): (128, 128), (4864, 256): (192, 256)}
        qc, kc = bykey.get((S, kvL), (256, 256)) if ctx.arch == "bh" else (256, 256)
        sdpa(
            ctx,
            [1, Hl, S, hd],
            [1, Hl, kvL, hd],
            None,
            qc,
            kc,
            grid,
            LA + ":833",
            ch=ch,
            notes=f"{tag} cross SDPA (_sdpa_pc_by_shape keyed (q={S}, kv={kvL}))",
        )
    if gated:
        op(
            ctx,
            "ttnn.multiply",
            LA + ":845",
            [T([1, Hl, S, hd]), T([1, Hl, S, 1])],
            {},
            [T([1, Hl, S, hd])],
            ch=ch,
            notes=f"{tag} per-head gate",
        )
    rec(ctx, "ttnn.transformer.concatenate_heads", LA + ":847", [T([1, Hl, S, hd])], {}, [T([1, S, Dl])], count_hint=ch)
    unsq(ctx, [1, S, Dl], 0, LA + ":848", count_hint=ch)
    y = [1, 1, S, Dl]
    outl = outd // tpn
    if linear_nf:
        ag_pb(ctx, y, 3, tp_axis, LA + ":856", ch=ch)
        y = [1, 1, S, dim]
    res, gate = T([1, 1, S, outl]), T([1, 1, grows, outl])
    if addcmul:
        if ring:
            fab = fabric_hit(ctx, dim, outl)
            if fab:
                strided_agmm(
                    ctx,
                    y,
                    dim,
                    outl,
                    tp_axis,
                    fab,
                    LA + ":476",
                    addcmul=(res, gate),
                    ck=MM_APPROX,
                    ch=ch,
                    notes=f"{tag} to_out fused AG+mm+addcmul (fused_ternary residual/gate)",
                )
            else:
                agmm(
                    ctx,
                    y,
                    dim,
                    outl,
                    tp_axis,
                    src=LA + ":515",
                    addcmul=(res, gate),
                    ck=MM_APPROX,
                    ch=ch,
                    cfg_=cfg(
                        "MinimalMatmulConfig",
                        blocking=f"get_matmul_config(M={S},K={dim},N={outl})",
                        compute_with_storage_grid_size=[grid[0], grid[1] - 1],
                    ),
                    workers=grid[0] // ctx.links,
                    notes=f"{tag} to_out AG+mm+addcmul (non-fabric shape)",
                )
        else:
            rec(
                ctx,
                "ttnn.experimental.dit_minimal_matmul_addcmul_fused",
                LA + ":540",
                [T(y), T([y[-1], outl]), lit(1.0), res, gate],
                {
                    "bias_tensor": T([1, outl]),
                    "config": mm_cfg(ctx, S, y[-1], outl, grid=grid),
                    "compute_kernel_config": MM_APPROX,
                },
                [T([1, 1, S, outl])],
                count_hint=ch,
                notes=f"{tag} to_out fused addcmul",
            )
    else:
        if ring:
            col_ring(ctx, y, dim, outd, tp_axis, ck=MM_APPROX, ch=ch, notes=f"{tag} to_out")
        else:
            colpar(ctx, y, y[-1], outd, tp_axis, ckc_=MM_APPROX, count_hint=ch, notes=f"{tag} to_out")


def ltx_ffn(ctx, S, D, grows, ch, src_tag):
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    Dl = D // tpn
    dist_rmsnorm(ctx, [1, 1, S, Dl], tp_axis, weight=None, src=NRM + ":296 (norm3/audio_norm3)", count_hint=ch)
    op(
        ctx,
        "ttnn.addcmul",
        LT + ":318",
        [T([1, 1, grows, Dl]), T([1, 1, S, Dl]), T([1, 1, grows, Dl])],
        {},
        [T([1, 1, S, Dl])],
        ch=ch,
        notes=f"{src_tag} ffn AdaLN shift + x*scale_p1",
    )
    if ctx.topology == "Ring" and tpn > 1:
        col_ring(
            ctx,
            [1, 1, S, Dl],
            D,
            4 * D,
            tp_axis,
            act="gelu_tanh",
            ck=FF_CKC,
            ch=ch,
            notes=f"{src_tag} ff1 (gelu_tanh fused)",
        )
        rowpar_fused_addcmul(
            ctx,
            [1, 1, S, D],
            4 * D,
            D,
            tp_axis,
            T([1, 1, S, Dl]),
            T([1, 1, grows, Dl]),
            ckc_=FF_CKC,
            count_hint=ch,
            notes=f"{src_tag} ff2 fused MM+RS+addcmul",
        )
    else:
        x = [1, 1, S, Dl]
        if tpn > 1:
            ag_pb(ctx, x, 3, tp_axis, LT + ":330", ch=ch)
            x = [1, 1, S, D]
        colpar(ctx, x, D, 4 * D, tp_axis, act="gelu_tanh", ckc_=FF_CKC, count_hint=ch, notes=f"{src_tag} ff1")
        rowpar(ctx, [1, 1, S, 4 * D // tpn], 4 * D, D, tp_axis, ckc_=FF_CKC, count_hint=ch)
        op(
            ctx,
            "ttnn.addcmul",
            LT + ":334",
            [T([1, 1, S, Dl]), T([1, 1, S, Dl]), T([1, 1, grows, Dl])],
            {},
            [T([1, 1, S, Dl])],
            ch=ch,
        )


def ltx_block(
    ctx, Sv, Nv, P, gated, has_audio, Sa=32, Na=256, grows=1, Pa=None, ch=None, skip_cross=False, video_pad_mask=True
):
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn, spn = ctx.axis_size(tp_axis), ctx.axis_size(sp_axis)
    Dl, ADl = LTX_D // tpn, LTX_AD // tpn
    Pa = Pa or P
    op(
        ctx,
        "ttnn.add",
        LT + ":371",
        [T([9, 1, 1, Dl]), T([9, 1, grows, Dl])],
        {},
        [T([9, 1, grows, Dl])],
        ch=ch,
        notes="scale_shift_table + video temb",
    )
    op(
        ctx,
        "ttnn.slice",
        LT + ":52",
        [T([9, 1, grows, Dl]), lit([0, 0, 0, 0]), lit([1, 1, grows, Dl])],
        {},
        [T([1, 1, grows, Dl])],
        ch=ch,
        notes="_tile_preserving_chunk0 (x9 per block; start offset i along dim 0)",
    )
    dist_rmsnorm(ctx, [1, 1, Sv, Dl], tp_axis, weight=None, src=NRM + ":296 (norm1/norm2)", count_hint=ch)
    op(
        ctx,
        "ttnn.addcmul",
        LT + ":379",
        [T([1, 1, grows, Dl]), T([1, 1, Sv, Dl]), T([1, 1, grows, Dl])],
        {},
        [T([1, 1, Sv, Dl])],
        ch=ch,
    )
    ltx_attn(ctx, "self_v", Sv, Nv, gated, grows, ch=ch)
    # cross attn (text)
    op(
        ctx,
        "ttnn.add",
        LT + ":393",
        [T([2, 1, 1, LTX_D]), T([2, 1, 1, LTX_D])],
        {},
        [T([2, 1, 1, LTX_D])],
        ch=ch,
        notes="prompt_scale_shift_table + prompt temb (replicated)",
    )
    op(
        ctx,
        "ttnn.slice",
        LT + ":52",
        [T([2, 1, 1, LTX_D]), lit([0, 0, 0, 0]), lit([1, 1, 1, LTX_D])],
        {},
        [T([1, 1, 1, LTX_D])],
        ch=ch,
    )
    op(
        ctx,
        "ttnn.addcmul",
        LT + ":395",
        [T([1, 1, 1, LTX_D]), T([1, 1, P, LTX_D]), T([1, 1, 1, LTX_D])],
        {},
        [T([1, 1, P, LTX_D])],
        ch=ch,
        notes="prompt KV modulation",
    )
    ltx_attn(ctx, "text_v", Sv, Nv, gated, grows, P=P, ch=ch)
    if not has_audio:
        ltx_ffn(ctx, Sv, LTX_D, grows, ch, "[video]")
        return
    op(ctx, "ttnn.add", LT + ":425", [T([9, 1, 1, ADl]), T([9, 1, 1, ADl])], {}, [T([9, 1, 1, ADl])], ch=ch)
    op(
        ctx,
        "ttnn.chunk",
        LT + ":426",
        [T([9, 1, 1, ADl]), lit(9)],
        {"dim": lit(0)},
        [T([1, 1, 1, ADl])] * 9,
        ch=ch,
        notes="audio adaln chunk (host-fallback chunk -> RM slices)",
    )
    dist_rmsnorm(ctx, [1, 1, Sa, ADl], tp_axis, weight=None, src=NRM + ":296 (audio_norm1/2/3)", count_hint=ch)
    op(
        ctx,
        "ttnn.addcmul",
        LT + ":434",
        [T([1, 1, 1, ADl]), T([1, 1, Sa, ADl]), T([1, 1, 1, ADl])],
        {},
        [T([1, 1, Sa, ADl])],
        ch=ch,
    )
    ltx_attn(ctx, "self_a", Sa, Na, gated, 1, mask=True, ch=ch)
    op(ctx, "ttnn.add", LT + ":449", [T([2, 1, 1, LTX_AD]), T([2, 1, 1, LTX_AD])], {}, [T([2, 1, 1, LTX_AD])], ch=ch)
    op(
        ctx,
        "ttnn.chunk",
        LT + ":450",
        [T([2, 1, 1, LTX_AD]), lit(2)],
        {"dim": lit(0)},
        [T([1, 1, 1, LTX_AD])] * 2,
        ch=ch,
    )
    op(
        ctx,
        "ttnn.addcmul",
        LT + ":451",
        [T([1, 1, 1, LTX_AD]), T([1, 1, Pa, LTX_AD]), T([1, 1, 1, LTX_AD])],
        {},
        [T([1, 1, Pa, LTX_AD])],
        ch=ch,
    )
    ltx_attn(ctx, "text_a", Sa, Na, gated, 1, P=Pa, ch=ch)
    if not skip_cross:
        op(ctx, "ttnn.add", LT + ":471", [T([5, 1, 1, Dl]), T([5, 1, 1, Dl])], {}, [T([5, 1, 1, Dl])], ch=ch)
        op(ctx, "ttnn.chunk", LT + ":472", [T([5, 1, 1, Dl]), lit(5)], {"dim": lit(0)}, [T([1, 1, 1, Dl])] * 5, ch=ch)
        op(ctx, "ttnn.add", LT + ":474", [T([5, 1, 1, ADl]), T([5, 1, 1, ADl])], {}, [T([5, 1, 1, ADl])], ch=ch)
        op(ctx, "ttnn.chunk", LT + ":475", [T([5, 1, 1, ADl]), lit(5)], {"dim": lit(0)}, [T([1, 1, 1, ADl])] * 5, ch=ch)
        op(
            ctx,
            "ttnn.addcmul",
            LT + ":480",
            [T([1, 1, 1, Dl]), T([1, 1, Sv, Dl]), T([1, 1, 1, Dl])],
            {},
            [T([1, 1, Sv, Dl])],
            ch=ch,
            notes="a2v video query / v2a video kv modulation",
        )
        op(
            ctx,
            "ttnn.addcmul",
            LT + ":481",
            [T([1, 1, 1, ADl]), T([1, 1, Sa, ADl]), T([1, 1, 1, ADl])],
            {},
            [T([1, 1, Sa, ADl])],
            ch=ch,
        )
        if spn > 1:
            ag_pb(ctx, [1, 1, Sa, ADl], 2, sp_axis, LT + ":487", ch=ch, notes="a2v audio K/V SP gather")
        op(
            ctx,
            "ttnn.multiply",
            LT + ":493",
            [T([1, 1, Sa * spn, ADl]), T([1, 1, Sa * spn, 1])],
            {},
            [T([1, 1, Sa * spn, ADl])],
            ch=ch,
            notes="audio padding mask (full)",
        )
        ltx_attn(ctx, "a2v", Sv, Nv, gated, 1, Sa=Sa, ch=ch)
        if video_pad_mask:
            op(
                ctx,
                "ttnn.multiply",
                LT + ":513",
                [T([1, 1, Sv, Dl]), T([1, 1, Sv, 1])],
                {},
                [T([1, 1, Sv, Dl])],
                ch=ch,
                notes="video padding mask on v2a K/V",
            )
        ltx_attn(ctx, "v2a", Sa, Nv, gated, 1, nlog_v=Sv, ch=ch)
    ltx_ffn(ctx, Sv, LTX_D, grows, ch, "[video]")
    ltx_ffn(ctx, Sa, LTX_AD, 1, ch, "[audio]")


def ltx_adaln(ctx, D, coeff, rows=1, dtype=BF16, ch=None, notes="", fid=None):
    """LTXAdaLayerNormSingle: Timesteps(256,cos first) -> linear_1 -> silu -> linear_2 -> silu -> linear(coeff*D)."""
    o = timesteps(ctx, [1, 1, rows, 1], 256, EMB, dtype=dtype, ch=ch)
    ck = ckc(fid or ("HiFi4" if dtype == F32 else "HiFi2"), False, True, True)
    linear_(
        ctx, o, 256, D, xdtype=dtype, wdtype=dtype, ckc_=ck, notes=f"adaln.emb.linear_1 {notes}".strip(), count_hint=ch
    )
    op(ctx, "ttnn.silu", EMB + ":105", [T(o[:-1] + [D], dtype)], {}, [T(o[:-1] + [D], dtype)], ch=ch)
    linear_(
        ctx,
        o[:-1] + [D],
        D,
        D,
        xdtype=dtype,
        wdtype=dtype,
        ckc_=ck,
        notes=f"adaln.emb.linear_2 {notes}".strip(),
        count_hint=ch,
    )
    op(ctx, "ttnn.silu", EMB + ":702", [T(o[:-1] + [D], dtype)], {}, [T(o[:-1] + [D], dtype)], ch=ch)
    linear_(
        ctx,
        o[:-1] + [D],
        D,
        coeff * D,
        xdtype=dtype,
        wdtype=dtype,
        ckc_=ck,
        notes=f"adaln.linear (coeff={coeff}) {notes}".strip(),
        count_hint=ch,
    )


def ltx_model(
    ctx,
    Sv,
    Nv,
    P,
    gated,
    has_audio,
    Sa=32,
    Na=256,
    compact_i2v=False,
    gather_output=True,
    nlayers=48,
    ch_step="",
    Pa=None,
    video_pad_mask=True,
):
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn, spn = ctx.axis_size(tp_axis), ctx.axis_size(sp_axis)
    Dl, ADl = LTX_D // tpn, LTX_AD // tpn
    D, AD = LTX_D, LTX_AD
    # video adaln
    if compact_i2v:
        ltx_adaln(ctx, D, 9, rows=2, notes="[video ts_pair]")
        reshape(ctx, [1, 1, 2, 9 * D], [1, 2, 9, D], LT + ":904")
        mesh_part(ctx, [1, 2, 9, D], 3, tp_axis, LT + ":906")
        op(ctx, "ttnn.permute", LT + ":909", [T([1, 2, 9, Dl]), lit([2, 0, 1, 3])], {}, [T([9, 1, 2, Dl])])
        op(ctx, "ttnn.chunk", LT + ":910", [T([9, 1, 2, Dl]), lit(2)], {"dim": lit(2)}, [T([9, 1, 1, Dl])] * 2)
        op(ctx, "ttnn.subtract", LT + ":912", [T([9, 1, 1, Dl]), T([9, 1, 1, Dl])], {}, [T([9, 1, 1, Dl])])
        op(ctx, "ttnn.repeat", LT + ":913", [T([9, 1, 1, Dl]), lit([1, 1, Sv, 1])], {}, [T([9, 1, Sv, Dl])])
        op(
            ctx,
            "ttnn.multiply",
            LT + ":914",
            [T([9, 1, Sv, Dl]), T([1, 1, Sv, 1])],
            {},
            [T([9, 1, Sv, Dl])],
            notes="pin mask broadcast",
        )
        op(ctx, "ttnn.add", LT + ":915", [T([9, 1, 1, Dl]), T([9, 1, Sv, Dl])], {}, [T([9, 1, Sv, Dl])])
        op(ctx, "ttnn.chunk", LT + ":920", [T([1, 1, 2, D]), lit(2)], {"dim": lit(2)}, [T([1, 1, 1, D])] * 2)
        op(ctx, "ttnn.subtract", LT + ":922", [T([1, 1, 1, D]), T([1, 1, 1, D])], {}, [T([1, 1, 1, D])])
        op(ctx, "ttnn.repeat", LT + ":923", [T([1, 1, 1, D]), lit([1, 1, Sv, 1])], {}, [T([1, 1, Sv, D])])
        op(ctx, "ttnn.multiply", LT + ":924", [T([1, 1, Sv, D]), T([1, 1, Sv, 1])], {}, [T([1, 1, Sv, D])])
        op(ctx, "ttnn.add", LT + ":925", [T([1, 1, 1, D]), T([1, 1, Sv, D])], {}, [T([1, 1, Sv, D])])
        grows = Sv
    else:
        ltx_adaln(ctx, D, 9, notes="[video]")
        reshape(ctx, [1, 1, 1, 9 * D], [1, 1, 9, D], LT + ":933")
        mesh_part(ctx, [1, 1, 9, D], 3, tp_axis, LT + ":935")
        op(ctx, "ttnn.permute", LT + ":941", [T([1, 1, 9, Dl]), lit([2, 1, 0, 3])], {}, [T([9, 1, 1, Dl])])
        grows = 1
    ltx_adaln(ctx, D, 2, notes="[video prompt]")
    reshape(ctx, [1, 1, 1, 2 * D], [1, 1, 2, D], LT + ":947")
    op(ctx, "ttnn.permute", LT + ":948", [T([1, 1, 2, D]), lit([2, 1, 0, 3])], {}, [T([2, 1, 1, D])])
    if has_audio:
        ltx_adaln(ctx, AD, 9, notes="[audio]")
        reshape(ctx, [1, 1, 1, 9 * AD], [1, 1, 9, AD], LT + ":955")
        mesh_part(ctx, [1, 1, 9, AD], 3, tp_axis, LT + ":957")
        op(ctx, "ttnn.permute", LT + ":960", [T([1, 1, 9, ADl]), lit([2, 1, 0, 3])], {}, [T([9, 1, 1, ADl])])
        ltx_adaln(ctx, AD, 2, notes="[audio prompt]")
        reshape(ctx, [1, 1, 1, 2 * AD], [1, 1, 2, AD], LT + ":963")
        op(ctx, "ttnn.permute", LT + ":964", [T([1, 1, 2, AD]), lit([2, 1, 0, 3])], {}, [T([2, 1, 1, AD])])
        for dd, c, l in ((D, 4, 967), (D, 1, 969), (AD, 4, 972), (AD, 1, 974)):
            ltx_adaln(ctx, dd, c, notes="[av_ca]")
            reshape(ctx, [1, 1, 1, c * dd], [1, 1, c, dd], LT + f":{l}")
            op(ctx, "ttnn.permute", LT + f":{l}", [T([1, 1, c, dd]), lit([2, 1, 0, 3])], {}, [T([c, 1, 1, dd])])
        for dd in (D, AD):
            op(
                ctx,
                "ttnn.concat",
                LT + ":970",
                [TL(T([4, 1, 1, dd]), T([1, 1, 1, dd]))],
                {"dim": lit(0)},
                [T([5, 1, 1, dd])],
            )
            mesh_part(ctx, [5, 1, 1, dd], 3, tp_axis, LT + ":977")
    # patchify
    colpar(ctx, [1, 1, Sv, 128], 128, D, tp_axis, notes="patchify_proj (replicated K=128 input; TP-fractured out)")
    if has_audio:
        colpar(ctx, [1, 1, Sa, 128], 128, AD, tp_axis, notes="audio_patchify_proj")
    ltx_block(
        ctx,
        Sv,
        Nv,
        P,
        gated,
        has_audio,
        Sa=Sa,
        Na=Na,
        grows=grows,
        Pa=Pa,
        ch=f"per block x {nlayers} blocks {ch_step}".strip(),
        video_pad_mask=video_pad_mask,
    )
    # final
    if compact_i2v:
        mesh_part(ctx, [1, 1, Sv, D], 3, tp_axis, LT + ":1043")
        op(ctx, "ttnn.chunk", LT + ":1046", [T([1, 1, 2, Dl]), lit(2)], {"dim": lit(2)}, [T([1, 1, 1, Dl])] * 2)
        op(
            ctx,
            "ttnn.add",
            LT + ":1047",
            [T([1, 1, 1, Dl]), T([1, 1, Sv, Dl])],
            {},
            [T([1, 1, Sv, Dl])],
            notes="x2 (shift/scale)",
        )
        dist_layernorm(ctx, [1, 1, Sv, Dl], tp_axis, dyn=False, dtype=F32, src=NRM + ":463 (norm_out)")
        op(
            ctx,
            "ttnn.typecast",
            LT + ":1058",
            [T([1, 1, Sv, Dl])],
            {"dtype": dt(F32)},
            [T([1, 1, Sv, Dl], F32)],
            notes="x2 shift/scale",
        )
        op(
            ctx,
            "ttnn.addcmul",
            LT + ":1060",
            [T([1, 1, Sv, Dl], F32), T([1, 1, Sv, Dl], F32), T([1, 1, Sv, Dl], F32)],
            {},
            [T([1, 1, Sv, Dl], F32)],
        )
    else:
        reshape(ctx, [1, 1, 1, D], [1, 1, 1, D], LT + ":1050")
        mesh_part(ctx, [1, 1, 1, D], 3, tp_axis, LT + ":1052")
        op(ctx, "ttnn.add", LT + ":1055", [T([1, 1, 2, Dl]), T([1, 1, 1, Dl])], {}, [T([1, 1, 2, Dl])])
        op(ctx, "ttnn.chunk", LT + ":1056", [T([1, 1, 2, Dl]), lit(2)], {"dim": lit(2)}, [T([1, 1, 1, Dl])] * 2)
        dist_layernorm(ctx, [1, 1, Sv, Dl], tp_axis, dyn=True, dtype=F32, src=NRM + ":463 (norm_out)")
    if tpn > 1:
        ag_pb(ctx, [1, 1, Sv, Dl], 3, tp_axis, LT + ":1066", dtype=F32)
    linear_(ctx, [1, 1, Sv, D], D, 128, xdtype=F32, dtype=F32, ckc_=HIFI4_L1, notes="proj_out (replicated, fp32 out)")
    if has_audio:
        reshape(ctx, [1, 1, 1, AD], [1, 1, 1, AD], LT + ":1076")
        mesh_part(ctx, [1, 1, 1, AD], 3, tp_axis, LT + ":1078")
        op(ctx, "ttnn.add", LT + ":1081", [T([1, 1, 2, ADl]), T([1, 1, 1, ADl])], {}, [T([1, 1, 2, ADl])])
        op(ctx, "ttnn.chunk", LT + ":1082", [T([1, 1, 2, ADl]), lit(2)], {"dim": lit(2)}, [T([1, 1, 1, ADl])] * 2)
        dist_layernorm(ctx, [1, 1, Sa, ADl], tp_axis, dyn=True, dtype=F32, src=NRM + ":463 (audio_norm_out)")
        if tpn > 1:
            ag_pb(ctx, [1, 1, Sa, ADl], 3, tp_axis, LT + ":1087", dtype=F32)
        linear_(ctx, [1, 1, Sa, AD], AD, 128, xdtype=F32, dtype=F32, ckc_=HIFI4_L1, notes="audio_proj_out (fp32 out)")
    if gather_output and spn > 1:
        ag_pb(ctx, [1, 1, Sv, 128], 2, sp_axis, LT + ":1099", dtype=F32)
        if has_audio:
            ag_pb(ctx, [1, 1, Sa, 128], 2, sp_axis, LT + ":1103", dtype=F32)


def ltx_euler(ctx, S, Sa, i2v=False, src=TD + "pipelines/ltx/pipeline_ltx_distilled.py"):
    for rows in (S, Sa):
        op(ctx, "ttnn.typecast", src + ":548", [T([1, 1, rows, 128], F32)], {"dtype": dt(BF16)}, [T([1, 1, rows, 128])])
        op(
            ctx,
            "ttnn.multiply_",
            src + ":549",
            [T([1, 1, rows, 128]), T([1, 1, rows, 128])],
            {},
            [T([1, 1, rows, 128])],
            notes="velocity * SP pad mask (in place)",
        )
        op(ctx, "ttnn.multiply_", src + ":559", [T([1, 1, rows, 128]), lit("dt")], {}, [T([1, 1, rows, 128])])
        op(ctx, "ttnn.add_", src + ":560", [T([1, 1, rows, 128]), T([1, 1, rows, 128])], {}, [T([1, 1, rows, 128])])
        op(
            ctx,
            "ttnn.multiply_",
            src + ":561",
            [T([1, 1, rows, 128]), T([1, 1, rows, 128])],
            {},
            [T([1, 1, rows, 128])],
        )
    if i2v:
        x = T([1, 1, S, 128])
        op(ctx, "ttnn.multiply", src + ":554", [x, lit("sigma")], {}, [x])
        op(ctx, "ttnn.subtract", src + ":554", [x, x], {}, [x], notes="x0 = lat - v*sigma; also (lat - x0)")
        op(
            ctx,
            "ttnn.full_like",
            src + ":67",
            [T([1, 1, S, 1])],
            {"fill_value": lit(1.0), "dtype": dt(BF16)},
            [T([1, 1, S, 1])],
        )
        op(ctx, "ttnn.subtract", src + ":66", [T([1, 1, S, 1]), T([1, 1, S, 1])], {}, [T([1, 1, S, 1])])
        op(ctx, "ttnn.multiply", src + ":70", [x, T([1, 1, S, 1])], {}, [x], notes="x0*mask, clean*(1-mask)")
        op(ctx, "ttnn.add", src + ":70", [x, x], {}, [x])
        op(ctx, "ttnn.multiply", src + ":556", [x, lit("dt/sigma")], {}, [x])
        op(ctx, "ttnn.add_", src + ":557", [x, x], {}, [x])


def ltx_tokens(F, H, W, sp):
    n = F * H * W
    d = 32 * sp
    return n, -(-n // d) * d


def ltx_audio_rows(frames, fps, sp):
    # AudioLatentShape: ~25 audio latents / s (frames/fps*25); padded to 32*sp
    pass

    n = round(frames / fps * 25)
    d = 32 * sp
    return n, -(-n // d) * d


def do_ltx():
    P = TM + "ltx/"
    ring_id = "4x8sp1tp0nl2_ring_is_fsdp0"
    base = dict(sp=(8, 1), tp=(4, 0), links=2, topology="Ring")
    # ---------------- transformer component tests
    for stage, (F, H, W) in (("stage_1", (19, 17, 30)), ("stage_2", (19, 34, 60))):
        Nr, Np = ltx_tokens(F, H, W, 8)
        Sv = Np // 8
        rf = [
            f"{P}test_transformer_ltx.py::test_ltx_transformer_block[ckpt_fast-pcc-video-{stage}-{ring_id}]",
            f"{P}test_transformer_ltx.py::test_ltx_transformer_inner_step[ckpt_fast-pcc-video-{stage}-{ring_id}]",
            f"{P}test_transformer_ltx.py::test_ltx_transformer_model[ckpt_fast-pcc-video-{stage}-{ring_id}]",
        ]
        c = Ctx(["ltx-2.3"], [4, 8], ["bh_sc1"], "bh", rf, phase="unit", **base)
        ltx_block(c, Sv, Nr, 32, gated=False, has_audio=False, ch="per block")
        ltx_model(c.with_(reached_from=rf[1:]), Sv, Nr, 32, gated=False, has_audio=False, nlayers="num_layers")
    Nr, Np = ltx_tokens(19, 17, 30, 8)
    rf = [f"{P}test_transformer_ltx.py::test_ltx_transformer_model[ckpt_fast-pcc-av-stage_1-{ring_id}]"]
    c = Ctx(["ltx-2.3"], [4, 8], ["bh_sc1"], "bh", rf, phase="unit", **base)
    ltx_model(c, Np // 8, Nr, 32, gated=True, has_audio=True, nlayers="num_layers")
    note(
        "LTX transformer tests (-k '...ckpt_fast and (video or (av and stage_1 and test_ltx_transformer_model))'): "
        "video block/inner_step/model at stage_1 (19x17x30=9690 -> 9728, 1216/dev) and stage_2 (38760 -> 38912, "
        "4864/dev); AV model at stage_1 (audio 151 -> 256, 32/dev), PROMPT_LEN 32. apply_gated_attention = has_audio. "
        "test_ltx_transformer_block_bf8 has no ckpt_fast id -> deselected; crossstage/trace_perf use ring_bh_* ids -> deselected."
    )
    # ---------------- pipelines
    # one-stage Pro T2V 1920x1088 145f@24 (gated checkpoint, Gemma prompt 1024)
    Fv = (145 - 1) // 8 + 1
    Nr, Np = ltx_tokens(Fv, 1088 // 32, 1920 // 32, 8)
    rf = [f"{P}test_pipeline_ltx_one_stage.py::test_ltx_pipeline_one_stage[{ring_id}]"]
    c = Ctx(["ltx-2.3-pro-t2v"], [4, 8], ["bh_sc1"], "bh", rf, phase="denoise", **base)
    ltx_model(c, Np // 8, Nr, 1024, gated=True, has_audio=True, ch_step="x 30 steps x <=4 guidance passes")
    # distilled T2V perf (NUM_FRAMES=153 FPS=25), stage1 544x960, stage2 1088x1920
    Fv = (153 - 1) // 8 + 1
    na, nap = ltx_audio_rows(153, 25, 8)
    for st, (h, w) in (("stage_1", (544, 960)), ("stage_2", (1088, 1920))):
        Nr, Np = ltx_tokens(Fv, h // 32, w // 32, 8)
        rf = [f"{P}test_pipeline_ltx_distilled.py::test_ltx_pipeline_distilled (NUM_FRAMES=153 FPS=25, {st})"]
        c = Ctx(["ltx-2.3-fast-t2v"], [4, 8], ["bh_sc1_high_power"], "bh", rf, phase="denoise", **base)
        ltx_model(
            c,
            Np // 8,
            Nr,
            1024,
            gated=True,
            has_audio=True,
            Sa=nap // 8,
            Na=nap,
            gather_output=False,
            ch_step="x distilled steps",
        )
        ltx_euler(c, Np // 8, nap // 8)
    # distilled I2V (145f@24, compact per-token i2v modulation)
    Fv = (145 - 1) // 8 + 1
    for st, (h, w) in (("stage_1", (544, 960)), ("stage_2", (1088, 1920))):
        Nr, Np = ltx_tokens(Fv, h // 32, w // 32, 8)
        rf = [f"{P}test_pipeline_ltx_distilled.py::test_ltx_pipeline_distilled_i2v ({st})"]
        c = Ctx(["ltx-2.3-fast-i2v"], [4, 8], ["bh_sc1"], "bh", rf, phase="denoise", **base)
        ltx_model(
            c,
            Np // 8,
            Nr,
            1024,
            gated=True,
            has_audio=True,
            compact_i2v=True,
            gather_output=False,
            ch_step="x distilled steps",
        )
        ltx_euler(c, Np // 8, 32, i2v=True)
    # two-stage I2V smoke 25f 512x768
    Fv = (25 - 1) // 8 + 1
    for st, (h, w) in (("stage_1", (256, 384)), ("stage_2", (512, 768))):
        Nr, Np = ltx_tokens(Fv, h // 32, w // 32, 8)
        rf = [f"{P}test_pipeline_ltx_two_stages.py::test_ltx_pipeline_two_stages_i2v_smoke[i2v_{ring_id}] ({st})"]
        c = Ctx(["ltx-2.3-pro-i2v"], [4, 8], ["bh_sc1"], "bh", rf, phase="denoise", **base)
        ltx_model(
            c,
            Np // 8,
            Nr,
            1024,
            gated=True,
            has_audio=True,
            ch_step="x steps x guidance passes",
            video_pad_mask=Np != Nr,
        )
    note(
        "LTX pipelines: only the transformer (denoise) part is traced; Gemma encoder, VAE, upsampler, audio VAE/vocoder "
        "are other clusters. One-stage/two-stage CFG/STG/modality guidance combine on host (no device ops); STG pass "
        "(skip_self_attn block 28) and modality pass (skip_cross_attn) are op-subsets of the conditional pass. "
        "Distilled pipeline keeps the velocity SP-sharded (gather_output=False) and runs the Euler step on device. "
        "Prompt length 1024 (GEMMA_SEQUENCE_LENGTH). LTX-2.3 checkpoints are gated -> fused gate chunk in to_qkv/to_q."
    )
    # ---------------- attention unit test (Linear 4x8)
    rf = [f"{P}test_attention_ltx.py::test_ltx_attention[4x8sp1tp0nl2_line_is_fsdp0]"]
    c = Ctx(["ltx-2.3"], [4, 8], ["bh_sc1"], "bh", rf, phase="unit", sp=(8, 1), tp=(4, 0), links=2, topology="Linear")
    ltx_attn(c, "self_v", 32, 256, False, 1, addcmul=False)
    ltx_attn(c, "text_v", 32, 256, False, 1, P=32, addcmul=False)
    # ---------------- rope unit test
    for mesh, spa, tpa, tid in (
        ((1, 1), 0, 1, "1x1sp0tp1"),
        ((1, 2), 0, 1, "1x2sp0tp1"),
        ((2, 1), 0, 1, "2x1sp0tp1"),
        ((2, 2), 0, 1, "2x2sp0tp1"),
        ((2, 4), 0, 1, "2x4sp0tp1"),
        ((2, 4), 1, 0, "2x4sp1tp0"),
    ):
        for (F, H, W), sid in (((5, 16, 28), "small"), ((5, 30, 52), "480p"), ((5, 34, 64), "2k")):
            n = F * H * W
            sp, tp = mesh[spa], mesh[tpa]
            S, Hh = n // sp, 32 // tp
            c = Ctx(
                ["ltx-2.3"],
                list(mesh),
                ["bh_sc1"],
                "bh",
                [f"{P}test_rope_ltx.py::test_ltx_rope_interleaved[{sid}-{tid}]"],
                phase="unit",
            )
            x = T([1, Hh, S, 128])
            rec(
                c,
                "ttnn.experimental.rotary_embedding_llama",
                P + "test_rope_ltx.py:115",
                [x, x, x, T([1, 1, 32, 32])],
                {},
                [x],
                confidence="resolved",
                notes="no compute_kernel_config (op default)",
            )
    # ---------------- embeddings unit test (1x1, fp32 LTXAdaLayerNormSingle coeff 6, B=2)
    c = Ctx(["ltx-2.3"], [1, 1], ["bh_sc1"], "bh", [f"{P}test_embeddings_ltx.py::test_ltx_adaln_single"], phase="unit")
    ltx_adaln(c, 4096, 6, rows=2, dtype=F32, notes="[unit fp32]")
    # ---------------- LoRA on-device fuse (Linear 4x8, rank 384)
    c = Ctx(
        ["ltx-2.3"],
        [4, 8],
        ["bh_sc1"],
        "bh",
        [f"{P}test_ltx_lora_ondevice.py::test_ltx_lora_ondevice[bh_4x8sp1tp0]"],
        phase="lora_fuse",
        sp=(8, 1),
        tp=(4, 0),
        links=2,
        topology="Linear",
    )
    r = 384
    shapes = [
        (4096, 3072, 3),
        (4096, 1024, 1),
        (4096, 2048, 2),
        (2048, 1536, 3),
        (2048, 512, 1),
        (2048, 1024, 2),
        (4096, 512, 1),
        (4096, 4096, 1),
        (2048, 2048, 1),
    ]
    for K, N, m in shapes:
        rr = r * m
        rec(
            c,
            "ttnn.matmul",
            TD + "layers/lora.py:370",
            [T([K, rr]), T([rr, N])],
            {"compute_kernel_config": LIN_CKC},
            [T([K, N])],
            notes=f"LoRA delta = A[in,{m}r] @ B[{m}r,out/tp] (fused-projection adapters stacked block-diag)",
            count_hint="per LoRA linear per bind",
        )
        rec(
            c,
            "ttnn.add",
            TD + "layers/lora.py:375",
            [T([K, N]), T([K, N])],
            {"output_tensor": T([K, N])},
            [T([K, N])],
            notes="in-place weight += delta (bind)",
        )
        rec(
            c,
            "ttnn.subtract",
            TD + "layers/lora.py:377",
            [T([K, N]), T([K, N])],
            {"output_tensor": T([K, N])},
            [T([K, N])],
            notes="in-place weight -= delta (unbind)",
        )
    note(
        "LTX LoRA on-device test: per-device weight shapes under 4x8 Linear TP4 (no fused gate on Linear -> separate "
        "to_gate_logits, not LoRA-wrapped). Rank-384 distilled LoRA; fused qkv/kv adapters assumed stacked (3r/2r). "
        "Forward generation only with RUN_LORA_GEN (not set) -> only fuse/unfuse ops recorded."
    )


# =================================================================== MiniMax-H3
H3 = dict(D=5376, H=56, hd=128, inner=7168, ffn=14336, temb=2688)


def h3_attn(ctx, S, logical, ch=None, vsa=False, dynamic=False, addcmul=True, refiner=False, src_tag=""):
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn, spn = ctx.axis_size(tp_axis), ctx.axis_size(sp_axis)
    D, hd = H3["D"], H3["hd"]
    Hl = H3["H"] // tpn
    Il = H3["inner"] // tpn
    Dl = D // tpn
    x = [1, 1, S, Dl]
    tag = f"[h3 {src_tag}]".replace(" ]", "]")
    agmm(
        ctx,
        x,
        D,
        3 * Il,
        tp_axis,
        chunks=3,
        ck=MM_APPROX,
        force_transpose=False,
        ch=ch,
        cfg_=cfg("MinimalMatmulConfig", blocking=f"agmm_kwargs(qkv pins / swept table, M={S},K={D},N={3 * Il})"),
        notes=f"{tag} to_qkv",
        src=HA + ":640",
    )
    for nm in ("norm_q", "norm_k"):
        kw = dict(heads=Hl, per_head=True, out_shape=[1, Hl, S, hd], src=NRM + f":296 ({nm})", count_hint=ch, eps=1e-5)
        if not refiner:
            kw.update(rope_seq=S, head_dim=hd)
        dist_rmsnorm(
            ctx, [1, 1, S, Il], tp_axis, notes=f"{tag} {nm} per-head" + (" + fused RoPE" if not refiner else ""), **kw
        )
    rec(
        ctx,
        "ttnn.experimental.nlp_create_qkv_heads",
        HA + ":651",
        [T([1, 1, S, Il])],
        {
            "num_heads": lit(Hl),
            "num_kv_heads": lit(0),
            "transpose_k_heads": lit(False),
            "runtime_rows": lit(True) if dynamic else None,
        },
        [T([1, Hl, S, hd])],
        count_hint=ch,
    )
    grid = ctx.grid
    wgrid = [grid[0] - 1, grid[1]]
    if refiner:
        qc = max(32, min(256, S // 32 * 32))
        kc = max(32, min(512, S // 32 * 32))
        sdpa(
            ctx,
            [1, Hl, S, hd],
            [1, Hl, S, hd],
            None,
            qc,
            kc,
            grid,
            HA + ":752",
            ch=ch,
            notes=f"{tag} non-SP token refiner SDPA (cu_window_seqlens=None in test)",
        )
    elif vsa:
        skip(
            "ttnn.generic_op",
            TD + "layers/block_topk_routing.py:607",
            "VSA BlockTopKRouting pre-pass is a custom generic_op program (block mask / counts / coarse out)",
        )
        kc = 256
        ring_sdpa(
            ctx,
            Hl,
            S,
            hd,
            lit(S * spn),
            64,
            kc,
            sp_axis,
            HA + ":563",
            wgrid,
            [wgrid[0], 0],
            ch=ch,
            op_name="ttnn.transformer.sparse_ring_sdpa",
            joint=None if False else 0,
            extra={
                "joint_strategy": None,
                "block_mask": lit("routing block_mask (generic_op output)"),
                "block_counts": lit("routing block_counts"),
            },
            notes=f"{tag} VSA block-sparse ring SDPA (q_chunk=VSA_TILE_TOKENS=64)",
        )
        agmm(
            ctx,
            x,
            D,
            Il,
            tp_axis,
            ck=MM_APPROX,
            force_transpose=False,
            ch=ch,
            notes=f"{tag} to_gate_compress",
            src=HA + ":768",
        )
        op(
            ctx,
            "ttnn.addcmul",
            HA + ":776",
            [T([1, 1, S, Il]), T([1, 1, S, Il]), T([1, 1, S, Il])],
            {},
            [T([1, 1, S, Il])],
            ch=ch,
            notes=f"{tag} spatial + gate*coarse",
        )
    else:
        meas = {4736: (320, 384), 9184: (256, 512), 13664: (256, 512)}
        qc, kc = meas.get(S, (max(32, min(256, S // 32 * 32)), max(32, min(512, S // 32 * 32))))
        ring_sdpa(
            ctx,
            Hl,
            S,
            hd,
            logical,
            qc,
            kc,
            sp_axis,
            HA + ":725",
            wgrid,
            [wgrid[0], 0],
            ch=ch,
            dynamic=dynamic,
            notes=f"{tag} ring joint SDPA (sp8: exp-ring op only at sp=32)",
        )
    rec(
        ctx,
        "ttnn.transformer.concatenate_heads",
        HA + ":765",
        [T([1, Hl, S, hd])],
        {"runtime_rows": lit(True) if dynamic else None},
        [T([1, S, Il])],
        count_hint=ch,
    )
    unsq(ctx, [1, S, Il], 0, HA + ":766", count_hint=ch)
    ac = (T([1, 1, S, Dl]), T([1, 1, S, Dl])) if addcmul else None
    agmm(
        ctx,
        [1, 1, S, Il],
        H3["inner"],
        Dl,
        tp_axis,
        addcmul=ac,
        ck=MM_APPROX,
        force_transpose=False,
        ch=ch,
        cfg_=cfg("MinimalMatmulConfig", blocking=f"agmm_kwargs(out pins / swept table, M={S},K={H3['inner']},N={Dl})"),
        notes=f"{tag} to_out" + (" + fused gated residual addcmul" if addcmul else ""),
        src=HA + ":788",
    )


def h3_block(ctx, S, logical, ch=None, dynamic=False, ff1_wdtype=BF16, prepared=False, src_tag="block"):
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    D, Dl = H3["D"], H3["D"] // tpn
    rows = 3  # num_slots(1) * MODALITY_NUM(3)
    W6 = 6 * Dl
    if not prepared:
        op(ctx, "ttnn.silu", HB + ":264", [T([1, 1, 1, H3["temb"]], F32)], {}, [T([1, 1, 1, H3["temb"]], F32)], ch=ch)
        op(
            ctx,
            "ttnn.typecast",
            HB + ":266",
            [T([1, 1, 1, H3["temb"]], F32)],
            {"dtype": dt(BF16)},
            [T([1, 1, 1, H3["temb"]])],
            ch=ch,
        )
        colpar(
            ctx,
            [1, 1, 1, H3["temb"]],
            H3["temb"],
            6 * D * 3,
            tp_axis,
            ckc_=MM_APPROX,
            count_hint=ch,
            notes="adaln_proj (6 params x 3 modalities, TP-fractured)",
        )
        op(
            ctx,
            "ttnn.to_layout",
            HB + ":268",
            [T([1, 1, 1, 3 * W6]), lay(RM)],
            {},
            [T([1, 1, 1, 3 * W6], BF16, RM)],
            ch=ch,
        )
    else:
        op(
            ctx,
            "ttnn.embedding",
            HB + ":291",
            [T([1, 1], U32, RM), T([1, 3 * W6], BF16, RM)],
            {"layout": lay(RM)},
            [T([1, 1, 3 * W6], BF16, RM)],
            ch=ch,
            notes="prepared-modulation row lookup",
        )
    reshape(ctx, [1, 1, 1, 3 * W6], [1, 1, rows, W6], HB + ":306", layout=RM, count_hint=ch)
    op(ctx, "ttnn.to_layout", HB + ":307", [T([1, 1, rows, W6], BF16, RM), lay(TILE)], {}, [T([1, 1, rows, W6])], ch=ch)
    op(
        ctx,
        "ttnn.slice",
        HB + ":311",
        [T([1, 1, rows, W6]), lit([0, 0, 0, 0]), lit([1, 1, rows, Dl])],
        {},
        [T([1, 1, rows, Dl])],
        ch=ch,
        notes="x6 modulation tables",
    )
    op(
        ctx,
        "ttnn.add",
        HB + ":316",
        [T([1, 1, rows, Dl]), lit(1.0)],
        {},
        [T([1, 1, rows, Dl])],
        ch=ch,
        notes="scale+1 (x2)",
    )
    op(
        ctx,
        "ttnn.multiply",
        HB + ":319",
        [T([1, 1, rows, Dl]), T([1, Dl])],
        {},
        [T([1, 1, rows, Dl])],
        ch=ch,
        notes="fold static norm weight into scale (x2)",
    )
    op(ctx, "ttnn.to_layout", HB + ":321", [T([1, 1, rows, Dl]), lay(RM)], {}, [T([1, 1, rows, Dl], BF16, RM)], ch=ch)
    reshape(ctx, [1, 1, rows, Dl], [rows, Dl], HB + ":322", layout=RM, count_hint=ch)
    op(ctx, "ttnn.to_layout", HB + ":323", [T([rows, Dl], BF16, RM), lay(TILE)], {}, [T([rows, Dl])], ch=ch)
    reshape(ctx, [1, 1, 1, S], [1, S], HB + ":365", dtype=U32, layout=RM, count_hint=ch)
    op(
        ctx,
        "ttnn.embedding",
        HB + ":353",
        [T([1, S], U32, RM), T([rows, rows])],
        {"layout": lay(TILE), "runtime_rows": lit(True) if dynamic else None},
        [T([1, S, rows])],
        ch=ch,
        notes="one-hot selector from identity table",
    )
    unsq(ctx, [1, S, rows], 0, HB + ":352", count_hint=ch)
    if dynamic:
        rec(
            ctx,
            "ttnn.experimental.minimal_matmul",
            HB + ":330",
            [],
            {
                "input_tensor": T([1, 1, S, rows]),
                "weight_tensor": T([rows, Dl]),
                "config": cfg("MinimalMatmulConfig", blocking="fixed _gather_config"),
                "compute_kernel_config": MM_APPROX,
            },
            [T([1, 1, S, Dl])],
            count_hint=ch,
            notes="row gather x6 (dynamic length)",
        )
    else:
        rec(
            ctx,
            "ttnn.matmul",
            HB + ":336",
            [T([1, 1, S, rows]), T([rows, Dl])],
            {"compute_kernel_config": MM_APPROX},
            [T([1, 1, S, Dl])],
            count_hint=ch,
            notes="one-hot row gather x6 (per-token modulation)",
        )
    for nm in ("norm1", "norm2"):
        dist_rmsnorm(
            ctx,
            [1, 1, S, Dl],
            tp_axis,
            eps=1e-5,
            weight=T([1, 1, S, Dl]),
            dyn_bias=True,
            src=NRM + f":296 ({nm})",
            count_hint=ch,
            notes="per-token dynamic weight (static folded) + bias",
        )
    h3_attn(ctx, S, logical, ch=ch, dynamic=dynamic, src_tag=src_tag)
    # FFN: fused MM+RS path when has_mmrs_config (tile-aligned M on BH 12x10)
    agmm(
        ctx,
        [1, 1, S, Dl],
        D,
        2 * H3["ffn"] // tpn,
        tp_axis,
        swiglu=True,
        ck=MM_APPROX,
        force_transpose=False,
        ch=ch,
        wdtype=ff1_wdtype,
        cfg_=cfg(
            "MinimalMatmulConfig", blocking=f"agmm_kwargs(ff1 pins / swept table, M={S},K={D},N={2 * H3['ffn'] // tpn})"
        ),
        notes="ff1 swiglu fused" + (" (bf8 weights)" if ff1_wdtype != BF16 else ""),
        src=LIN + ":481",
    )
    rowpar_fused_addcmul(
        ctx,
        [1, 1, S, H3["ffn"] // tpn],
        H3["ffn"],
        D,
        tp_axis,
        T([1, 1, S, Dl]),
        T([1, 1, S, Dl]),
        ckc_=MM_APPROX,
        count_hint=ch,
        notes="ff2 fused MM+RS+gated residual (has_mmrs_config hit)",
    )


def h3_refiner(ctx, L, ch):
    tp_axis = ctx.tp[1]
    tpn = ctx.axis_size(tp_axis)
    D, Dl = H3["D"], H3["D"] // tpn
    for nm in ("norm1", "norm2"):
        dist_rmsnorm(ctx, [1, 1, L, Dl], tp_axis, eps=1e-5, src=NRM + f":296 (refiner {nm})", count_hint=ch)
    h3_attn(ctx, L, None, ch=ch, refiner=True, addcmul=False, src_tag="refiner")
    op(
        ctx,
        "ttnn.add",
        HR + ":115",
        [T([1, 1, L, Dl]), T([1, 1, L, Dl])],
        {},
        [T([1, 1, L, Dl])],
        ch=ch,
        notes="x2 residual adds",
    )
    agmm(
        ctx,
        [1, 1, L, Dl],
        D,
        2 * H3["ffn"] // tpn,
        tp_axis,
        swiglu=True,
        ck=MM_APPROX,
        ch=ch,
        cfg_=cfg("MinimalMatmulConfig", blocking=f"agmm_block_size(M={L})"),
        notes="refiner ff1 swiglu",
        force_transpose=True,
    )
    rowpar(ctx, [1, 1, L, H3["ffn"] // tpn], H3["ffn"], D, tp_axis, ckc_=MM_APPROX, count_hint=ch, notes="refiner ff2")
    dist_rmsnorm(ctx, [1, 1, L, Dl], tp_axis, eps=1e-5, src=NRM + ":296 (refiner final_norm)", count_hint="once")


def h3_model(ctx, Ltext, Laud, Lvid, ch_blocks, dynamic=False):
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn, spn = ctx.axis_size(tp_axis), ctx.axis_size(sp_axis)
    D, Dl = H3["D"], H3["D"] // tpn
    tot = Ltext + Laud + Lvid
    Ntot = -(-tot // (32 * spn)) * (32 * spn)
    S = Ntot // spn
    colpar(ctx, [1, 1, Ltext, 5120], 5120, D, tp_axis, notes="context_embedder")
    h3_refiner(ctx, Ltext, "per refiner layer x 2")
    colpar(ctx, [1, 1, Lvid, 96], 96, D, tp_axis, notes="proj_in (video patches)")
    colpar(ctx, [1, 1, Laud, 32], 32, D, tp_axis, notes="audio_proj_in")
    for L in (Ltext, Laud, Lvid):
        op(ctx, "ttnn.to_layout", HT + ":538", [T([1, 1, L, Dl]), lay(RM)], {}, [T([1, 1, L, Dl], BF16, RM)])
        op(
            ctx,
            "ttnn.experimental.slice_write",
            HT + ":445",
            [T([1, 1, L, Dl], BF16, RM), T([1, 1, Ntot, Dl], BF16, RM)],
            {"begins": lit("row offset"), "ends": lit("row offset + L")},
            [T([1, 1, Ntot, Dl], BF16, RM)],
            notes="write segment rows into the shared source table",
        )
    op(
        ctx,
        "ttnn.zeros",
        HT + ":456",
        [lit([1, 1, Ntot, Dl])],
        {"dtype": dt(BF16), "layout": lay(RM)},
        [T([1, 1, Ntot, Dl], BF16, RM)],
        notes="source table (allocated once per size)",
    )
    reshape(ctx, [1, 1, 1, Ntot], [1, Ntot], HT + ":534", dtype=U32, layout=RM)
    op(
        ctx,
        "ttnn.embedding",
        HT + ":554",
        [T([1, Ntot], U32, RM), T([Ntot, Dl], BF16, RM)],
        {"layout": lay(TILE), "runtime_rows": lit(True) if dynamic else None},
        [T([1, Ntot, Dl])],
        notes="assemble packed sequence",
    )
    unsq(ctx, [1, Ntot, Dl], 0, HT + ":557")
    mesh_part(ctx, [1, 1, Ntot, Dl], 2, sp_axis, HT + ":559")
    o = timesteps(ctx, [1, 1, 1, 1], 256, EMB, dtype=F32)
    linear_(ctx, o, 256, H3["D"], xdtype=F32, wdtype=F32, ckc_=HIFI4_L1, notes="time_embedder.linear_1 (fp32)")
    op(ctx, "ttnn.silu", HT + ":56", [T([1, 1, 1, D], F32)], {}, [T([1, 1, 1, D], F32)])
    linear_(
        ctx, [1, 1, 1, D], D, H3["temb"], xdtype=F32, wdtype=F32, ckc_=HIFI4_L1, notes="time_embedder.linear_2 (fp32)"
    )
    h3_block(ctx, S, T([1, 1, 1, 1], U32, RM), ch=ch_blocks, dynamic=dynamic, src_tag="model")
    # norm_out
    op(ctx, "ttnn.silu", HT + ":144", [T([1, 1, 1, H3["temb"]], F32)], {}, [T([1, 1, 1, H3["temb"]], F32)])
    op(
        ctx,
        "ttnn.typecast",
        HT + ":146",
        [T([1, 1, 1, H3["temb"]], F32)],
        {"dtype": dt(BF16)},
        [T([1, 1, 1, H3["temb"]])],
    )
    colpar(ctx, [1, 1, 1, H3["temb"]], H3["temb"], 2 * D, tp_axis, notes="norm_out.linear (shift/scale)")
    op(
        ctx,
        "ttnn.slice",
        HT + ":152",
        [T([1, 1, 1, 2 * Dl]), lit([0, 0, 0, 0]), lit([1, 1, 1, Dl])],
        {},
        [T([1, 1, 1, Dl])],
        notes="x2",
    )
    op(ctx, "ttnn.to_layout", HT + ":153", [T([1, 1, 1, Dl]), lay(RM)], {}, [T([1, 1, 1, Dl], BF16, RM)])
    reshape(ctx, [1, 1, 1, Dl], [1, Dl], HT + ":154", layout=RM)
    op(ctx, "ttnn.to_layout", HT + ":155", [T([1, Dl], BF16, RM), lay(TILE)], {}, [T([1, Dl])])
    op(
        ctx,
        "ttnn.embedding",
        HT + ":159",
        [T([1, S], U32, RM), T([1, Dl])],
        {"layout": lay(TILE)},
        [T([1, S, Dl])],
        notes="per-token timestep select x2",
    )
    unsq(ctx, [1, S, Dl], 0, HT + ":158")
    dist_rmsnorm(ctx, [1, 1, S, Dl], tp_axis, eps=1e-6, weight=None, src=NRM + ":296 (norm_out.norm)")
    op(ctx, "ttnn.add", HT + ":164", [T([1, 1, S, Dl]), lit(1.0)], {}, [T([1, 1, S, Dl])])
    op(ctx, "ttnn.multiply", HT + ":164", [T([1, 1, S, Dl]), T([1, 1, S, Dl])], {}, [T([1, 1, S, Dl])])
    op(ctx, "ttnn.add", HT + ":164", [T([1, 1, S, Dl]), T([1, 1, S, Dl])], {}, [T([1, 1, S, Dl])])
    ag_pb(ctx, [1, 1, S, Dl], 3, tp_axis, HT + ":608", persistent=False)
    for nm, n_out in (("proj_out", 96), ("audio_proj_out", 32)):
        linear_(
            ctx,
            [1, 1, S, D],
            D,
            n_out,
            matmul_config=cfg("MinimalMatmulConfig", blocking="_head_configs pin"),
            notes=nm,
        )
        ag_pb(ctx, [1, 1, S, n_out], 2, sp_axis, HT + ":616", persistent=False)
        reshape(ctx, [1, 1, Ntot, n_out], [Ntot, n_out], HT + ":627")
        L = Lvid if n_out == 96 else Laud
        op(
            ctx,
            "ttnn.embedding",
            HT + ":629",
            [T([1, L], U32, RM), T([Ntot, n_out])],
            {"layout": lay(TILE)},
            [T([1, L, n_out])],
            notes=f"select {nm} rows",
        )
        unsq(ctx, [1, L, n_out], 0, HT + ":632")
    return S


def do_h3():
    P = TM + "minimax_h3/"
    rid = "4x8sp1tp0nl2_ring_is_fsdp0"
    base = dict(sp=(8, 1), tp=(4, 0), links=2, topology="Ring")
    mk = lambda rf: Ctx(["minimax-h3"], [4, 8], ["bh_sc1"], "bh", rf, phase="unit", **base)
    for pid, (Lt, La, Lv) in (
        ("small_s2048", (512, 256, 1280)),
        ("small_s2048_int32_indices", (512, 256, 1280)),
        ("unaligned_s2112", (512, 256, 1344)),
    ):
        c = mk([f"{P}test_transformer_minimax_h3.py::test_minimax_h3_transformer[{pid}-{rid}]"])
        h3_model(c, Lt, La, Lv, "per block x NUM_LAYERS(2)")
        if "int32" in pid:
            op(
                c,
                "ttnn.typecast",
                HT + ":535",
                [T([1, 2048], I32, RM)],
                {"dtype": dt(U32)},
                [T([1, 2048], U32, RM)],
                notes="int32 index tensors cast to uint32 (adaln/assembly/out indices)",
            )
    c = mk([f"{P}test_transformer_minimax_h3.py::test_minimax_h3_transformer[small_s2048_prompt_cap-{rid}]"])
    h3_model(c, 500, 256, 1280, "per block x NUM_LAYERS(2)")
    c = mk([f"{P}test_transformer_minimax_h3.py::test_minimax_h3_transformer_dynamic_length_rejects_trace[{rid}]"])
    h3_model(c, 512, 256, 1280, "per block x NUM_LAYERS(2)", dynamic=True)
    c = mk([f"{P}test_transformer_minimax_h3.py::test_minimax_h3_attention[small_s1024-{rid}]"])
    h3_attn(c, 128, T([1, 1, 1, 1], U32, RM), addcmul=False, src_tag="attention")
    c = mk([f"{P}test_transformer_minimax_h3.py::test_minimax_h3_transformer_block[small_s2048-{rid}]"])
    h3_block(c, 256, T([1, 1, 1, 1], U32, RM))
    c = mk([f"{P}test_transformer_minimax_h3.py::test_minimax_h3_transformer_block_prepared_modulation[{rid}]"])
    h3_block(c, 256, T([1, 1, 1, 1], U32, RM), prepared=True)
    c = mk([f"{P}test_transformer_minimax_h3.py::test_minimax_h3_transformer_block_dynamic_length[{rid}]"])
    h3_block(c, 256, T([1, 1, 1, 1], U32, RM), dynamic=True)
    c = mk(
        [
            f"{P}test_transformer_minimax_h3.py::test_minimax_h3_transformer_block_ff1_bf8[static/dynamic x persistent/op_allocated-{rid}]"
        ]
    )
    h3_block(c, 256, T([1, 1, 1, 1], U32, RM), ff1_wdtype=BF8)
    c = mk([f"{P}test_transformer_minimax_h3.py::test_minimax_h3_token_refiner[l512-{rid}]"])
    h3_refiner(c, 512, "per refiner layer x 2")
    # VSA perf (vsa_vs_dense perf_only): 15s 1344x768 rung -> 15040 rows/dev; dense + sparse arms
    c = mk(
        [
            f"{P}test_vsa_attention_minimax_h3.py::test_vsa_attention[blackhole-vsa_vs_dense-perf_only-15s-1344x768-{rid}]"
        ]
    )
    h3_attn(c, 15040, T([1, 1, 1, 1], U32, RM), addcmul=False, src_tag="vsa dense")
    h3_attn(c, 15040, None, addcmul=False, vsa=True, src_tag="vsa sparse")
    c = mk(
        [
            f"{P}test_vsa_attention_minimax_h3.py::test_vsa_attention[blackhole-vsa_vs_dense-perf_only-ref2va-l-15s-{rid}]"
        ]
    )
    rec(
        c,
        "ttnn.transformer.sparse_ring_sdpa",
        HA + ":563",
        [expr("q [1,14,rung/8,128] (rung from LOGGED_LAYOUTS ref2va-l-15s)")],
        {"program_config": expr("q_chunk 64, k_chunk vsa_k_chunk_size(rows)")},
        [],
        confidence="unresolved",
        multi_device=True,
        ccl=ccl_block(c, 1, 2),
        notes="ref2va-l-15s rung length is read from LOGGED_LAYOUTS (data file); same op set as the 15s-1344x768 case",
    )
    note(
        "MiniMax-H3: GALAXY_RING 4x8 (TP4 axis0, SP8 axis1, Ring, 2 links, 8k fabric payload). small_s2048 = 512 text + "
        "256 audio + 1280 video -> 256 rows/dev; unaligned_s2112 -> 2304 padded, 288/dev; prompt_cap uses 500 text rows. "
        "Host-only H3 files (no ttnn device calls): test_packing, test_policy, test_scheduler, test_length_classes, "
        "test_adaln_tilerow, test_h3_adapter_loader. test_mock_oom (wh_llmbox) runs on a mock cluster -> no records. "
        "sp8 never takes the exp-ring SDPA (requires sp=32). Linear bias assumed present (bias=True default)."
    )


# =================================================================== Ideogram 4
I4 = dict(D=4608, Hp=20, hd=256, inner=5120, ffn=12288, ad=512, inc=128, llm=4096 * 13, layers=34)


def i4_block(ctx, S, ch):
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn = ctx.axis_size(tp_axis)
    D, Dl, Il, Hl, hd = I4["D"], I4["D"] // tpn, I4["inner"] // tpn, I4["Hp"] // tpn, I4["hd"]
    colpar(ctx, [1, 1, I4["ad"]], I4["ad"], 4 * D, tp_axis, ckc_=HIFI4_L1, count_hint=ch, notes="adaln_modulation")
    op(ctx, "ttnn.chunk", IT + ":499", [T([1, 1, D]), lit(4), lit(-1)], {}, [T([1, 1, Dl])] * 4, ch=ch)
    op(
        ctx,
        "ttnn.tanh",
        IT + ":500",
        [T([1, 1, Dl])],
        {"fast_and_approximate_mode": lit(False)},
        [T([1, 1, Dl])],
        ch=ch,
        notes="x2 gates",
    )
    op(ctx, "ttnn.add", IT + ":506", [T([1, 1, Dl]), lit(1.0)], {}, [T([1, 1, Dl])], ch=ch, notes="x2 (1+scale)")
    x3 = [1, S, Dl]

    def bnorm(dyn, tag):
        unsq(ctx, x3, 0, IT + ":450", count_hint=ch)
        if dyn:
            op(
                ctx,
                "ttnn.multiply",
                NRM + ":280",
                [T([1, Dl]), T([1, 1, Dl])],
                {},
                [T([1, 1, Dl])],
                ch=ch,
                notes="static weight * dynamic (1+scale)",
            )
        dist_rmsnorm(
            ctx,
            [1, 1, S, Dl],
            tp_axis,
            eps=1e-5,
            weight=T([1, 1, Dl]) if dyn else True,
            src=NRM + f":296 ({tag})",
            count_hint=ch,
        )
        sq(ctx, [1, 1, S, Dl], 0, IT + ":452", count_hint=ch)

    bnorm(True, "attention_norm1")
    ag_pb(ctx, x3, 2, tp_axis, IT + ":445", hyper=True, ch=ch)
    colpar(ctx, [1, S, D], D, 3 * I4["inner"], tp_axis, chunks=3, bias=False, ckc_=FF_CKC, count_hint=ch, notes="qkv")
    for _ in range(3):
        unsq(ctx, [1, S, Il], 0, IT + ":549", count_hint=ch)
    for nm in ("norm_q", "norm_k"):
        dist_rmsnorm(
            ctx,
            [1, 1, S, Il],
            tp_axis,
            eps=1e-6,
            heads=Hl,
            per_head=True,
            rope_seq=S,
            head_dim=hd,
            out_shape=[1, Hl, S, hd],
            src=NRM + f":296 ({nm})",
            count_hint=ch,
        )
    rec(
        ctx,
        "ttnn.experimental.nlp_create_qkv_heads",
        IT + ":570",
        [T([1, 1, S, Il])],
        {"num_heads": lit(Hl), "num_kv_heads": lit(0), "transpose_k_heads": lit(False)},
        [T([1, Hl, S, hd])],
        count_hint=ch,
    )
    g = ctx.grid
    ring_sdpa(
        ctx,
        Hl,
        S,
        hd,
        T([1, 1, 1, 1], U32, RM),
        128,
        256,
        sp_axis,
        IT + ":578",
        [g[0], g[1] - 1],
        [0, g[1] - 1],
        col_major=False,
        ch=ch,
        notes="logical_n passed as device uint32 tensor (_cond_logical_n)",
    )
    rec(ctx, "ttnn.transformer.concatenate_heads", IT + ":623", [T([1, Hl, S, hd])], {}, [T([1, S, Il])], count_hint=ch)
    ag_pb(ctx, [1, S, Il], 2, tp_axis, IT + ":445", hyper=True, ch=ch)
    colpar(ctx, [1, S, I4["inner"]], I4["inner"], D, tp_axis, bias=False, ckc_=FF_CKC, count_hint=ch, notes="o")
    bnorm(False, "attention_norm2")
    op(ctx, "ttnn.addcmul", IT + ":517", [T(x3), T([1, 1, Dl]), T(x3)], {"value": lit(1.0)}, [T(x3)], ch=ch, notes="x2")
    bnorm(True, "ffn_norm1")
    ag_pb(ctx, x3, 2, tp_axis, IT + ":445", hyper=True, ch=ch)
    colpar(
        ctx,
        [1, S, D],
        D,
        2 * I4["ffn"],
        tp_axis,
        swiglu=True,
        bias=False,
        ckc_=FF_CKC,
        count_hint=ch,
        notes="ff1 swiglu",
    )
    ag_pb(ctx, [1, S, I4["ffn"] // tpn], 2, tp_axis, IT + ":445", hyper=True, ch=ch)
    colpar(ctx, [1, S, I4["ffn"]], I4["ffn"], D, tp_axis, bias=False, ckc_=FF_CKC, count_hint=ch, notes="ff2")
    bnorm(False, "ffn_norm2")


def i4_model(ctx, num_img, ch_model):
    tp_axis, sp_axis = ctx.tp[1], ctx.sp[1]
    tpn, spn = ctx.axis_size(tp_axis), ctx.axis_size(sp_axis)
    L = -(-(num_img + 2048) // (32 * spn)) * (32 * spn)
    S = L // spn
    D, Dl = I4["D"], I4["D"] // tpn
    xs, ms = [1, S, I4["inc"]], [1, S, 1]
    op(ctx, "ttnn.multiply", IT + ":815", [T(xs), T(ms)], {}, [T(xs)], notes="x * output_image_mask")
    linear_(ctx, xs, I4["inc"], D, ckc_=HIFI4_L1, notes="input_proj")
    op(ctx, "ttnn.multiply", IT + ":815", [T([1, S, D]), T(ms)], {}, [T([1, S, D])], notes="* mask (x2 incl. llm)")
    op(ctx, "ttnn.multiply", IT + ":817", [T([1, S, I4["llm"]]), T(ms)], {}, [T([1, S, I4["llm"]])])
    rms_unary(ctx, [1, S, I4["llm"]], 1e-6, src=NRM + ":67 (llm_cond_norm)")
    linear_(ctx, [1, S, I4["llm"]], I4["llm"], D, ckc_=HIFI4_L1, notes="llm_cond_proj")
    op(ctx, "ttnn.add", IT + ":820", [T([1, S, D]), T([1, S, D])], {}, [T([1, S, D])], notes="x2")
    op(
        ctx,
        "ttnn.embedding",
        EMB + ":646",
        [T([1, S], U32, RM), T([2, D], BF16, RM)],
        {"layout": lay(TILE)},
        [T([1, S, D])],
        notes="embed_image_indicator",
    )
    linear_(ctx, [1, 1, D], D, D, notes="t_embedding.mlp_in")
    op(ctx, "ttnn.silu", IT + ":645", [T([1, 1, D])], {}, [T([1, 1, D])])
    linear_(ctx, [1, 1, D], D, D, notes="t_embedding.mlp_out")
    linear_(ctx, [1, 1, D], D, I4["ad"], notes="adaln_proj")
    op(ctx, "ttnn.silu", IT + ":823", [T([1, 1, I4["ad"]])], {}, [T([1, 1, I4["ad"]])], notes="x2 (also final layer)")
    mesh_part(ctx, [1, S, D], -1, tp_axis, IT + ":829")
    i4_block(ctx, S, f"per block x {I4['layers']} {ch_model}")
    ag_pb(ctx, [1, S, Dl], 2, tp_axis, IT + ":844", hyper=True)
    linear_(ctx, [1, 1, I4["ad"]], I4["ad"], D, ckc_=HIFI4_L1, notes="final_layer.adaln_modulation")
    op(ctx, "ttnn.add", IT + ":667", [T([1, 1, D]), lit(1.0)], {}, [T([1, 1, D])])
    op(
        ctx,
        "ttnn.layer_norm",
        NRM + ":165",
        [T([1, S, D])],
        {"epsilon": lit(1e-6), "compute_kernel_config": HIFI4_NOL1},
        [T([1, S, D])],
        notes="final LayerNorm (no affine)",
    )
    op(ctx, "ttnn.multiply", IT + ":668", [T([1, S, D]), T([1, 1, D])], {}, [T([1, S, D])])
    linear_(ctx, [1, S, D], D, I4["inc"], ckc_=HIFI4_L1, notes="final_layer.linear")
    return L, S


def do_ideogram4():
    perf = TM + "ideogram4/test_perf_ideogram4.py::test_perf_ideogram4[bh_galaxy_sp8tp4]"
    serv = TM + "ideogram4/test_serving_ideogram4.py::test_serving_ideogram4"
    for (h, w), rf in (
        ((512, 512), [perf]),
        ((2048, 2048), [serv]),
        ((2048, 1152), [serv]),
        ((1152, 2048), [serv]),
        ((1360, 2048), [serv]),
    ):
        num_img = (h // 16) * (w // 16)
        c = Ctx(
            ["ideogram-4"],
            [4, 8],
            ["bh_sc1"],
            "bh",
            [f"{r} ({h}x{w})" for r in rf],
            phase="denoise",
            sp=(8, 1),
            tp=(4, 0),
            links=2,
            topology="Ring",
        )
        L, S = i4_model(c, num_img, "x 2 (cond/uncond) x steps")
        op(
            c,
            "ttnn.pad",
            IP + ":800",
            [T([1, num_img, 128]), lit([[0, 0], [0, L - num_img], [0, 0]])],
            {"value": lit(0.0)},
            [T([1, L, 128])],
        )
        mesh_part(c, [1, L, 128], 1, 1, IP + ":801")
        ag_pb(c, [1, S, 128], 1, 1, IP + ":778", ch="x2 per step")
        op(
            c,
            "ttnn.slice",
            IP + ":780",
            [T([1, L, 128]), lit([0, 0, 0]), lit([1, num_img, 128])],
            {},
            [T([1, num_img, 128])],
        )
        op(
            c,
            "ttnn.lerp",
            IP + ":97",
            [T([1, num_img, 128]), T([1, num_img, 128]), T([1, 1, 1])],
            {},
            [T([1, num_img, 128])],
            notes="cfg_blend (guidance weight as device tensor)",
        )
        op(c, "ttnn.multiply", IP + ":806", [T([1, num_img, 128]), T([1, 1, 1])], {}, [T([1, num_img, 128])])
        op(c, "ttnn.add", IP + ":806", [T([1, num_img, 128]), T([1, num_img, 128])], {}, [T([1, num_img, 128])])
        op(
            c,
            "ttnn.copy",
            IP + ":806",
            [T([1, num_img, 128]), T([1, num_img, 128])],
            {},
            [T([1, num_img, 128])],
            notes="Euler update written back into z",
        )
    note(
        "Ideogram 4 (bh_galaxy_sp8tp4 preset, Ring, 2 links): ColParallelLinear is called without parallel_config, so "
        "every projection is explicit all_gather_persistent_buffer (3D, hyperparams) + local matmul; never fused AGMM. "
        "18 heads padded to 20 (5/dev, head_dim 256, padded inner 5120). L = pad(num_img + 2048 max text, 32*sp): "
        "512^2 -> 3072 (384/dev), 2048^2 -> 18432 (2304), 2048x1152 -> 11264 (1408), 1360x2048 -> 13056 (1632). "
        "Text encoder (Qwen3-VL) and VAE are other clusters. Serving test sweeps all presets; per-size ops identical."
    )


if __name__ == "__main__":
    from units import do_units

    do_ltx()
    do_h3()
    do_ideogram4()
    do_units()
    out = sys.argv[1]
    n = dump(out, cluster="tt_dit_rest")
    print(n, "records")
