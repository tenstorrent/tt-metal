# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Record-building helpers for the tt_dit static extraction."""
import json

RECORDS = {}  # key -> record
SKIPPED = []
NOTES = []

BF16, BF8, F32, U32, I32 = "BFLOAT16", "BFLOAT8_B", "FLOAT32", "UINT32", "INT32"
TILE, RM = "TILE", "ROW_MAJOR"


def mem(layout="INTERLEAVED", buffer="DRAM", shard=None):
    return {"layout": layout, "buffer": buffer, "shard": shard}


DRAM = mem()
L1 = mem(buffer="L1")


def T(shape, dtype=BF16, layout=TILE, m=None):
    return {"k": "t", "shape": [int(s) for s in shape], "dtype": dtype, "layout": layout, "mem": m or DRAM}


def TL(*ts):
    return {"k": "tlist", "v": list(ts)}


def M(m=None):
    d = dict(m or DRAM)
    d["k"] = "mem"
    return d


def lit(v):
    return {"k": "lit", "v": v}


def dt(v):
    return {"k": "dtype", "v": v}


def lay(v):
    return {"k": "layout", "v": v}


def cfg(kind, **fields):
    return {"k": "cfg", "kind": kind, "fields": fields}


def acts(*v):
    return {"k": "acts", "v": list(v)}


def sl(*v):
    return {"k": "slices", "v": [list(x) for x in v]}


def expr(v):
    return {"k": "expr", "v": v}


def ckc(fid="HiFi2", approx=False, fp32=True, l1acc=True, kind="WormholeComputeKernelConfig"):
    return cfg(kind, math_fidelity=fid, math_approx_mode=approx, fp32_dest_acc_en=fp32, packer_l1_acc=l1acc)


# Default tt_dit Linear compute config (init_device_compute_kernel_config(arch, HiFi2, approx False, fp32 acc, l1 acc))
LIN_CKC = ckc()
NORM_CKC = ckc("HiFi4", False, True, False)


class Ctx:
    """One (model, test-config) context: mesh, parallel config, sources."""

    def __init__(
        self,
        models,
        mesh,
        skus,
        arch,
        reached_from,
        phase="denoise",
        sp=(1, 0),
        tp=(1, 1),
        links=1,
        topology="Linear",
        rs_topology=None,
    ):
        self.models = list(models)
        self.mesh = list(mesh)
        self.skus = list(skus)
        self.arch = arch  # "wh" | "bh"
        self.reached_from = list(reached_from)
        self.phase = phase
        self.sp, self.tp = sp, tp
        self.links, self.topology = links, topology
        self.rs_topology = rs_topology or topology
        self.ndev = mesh[0] * mesh[1]

    @property
    def grid(self):
        if self.arch == "bh":
            return [12, 10]
        return [8, 8] if self.ndev <= 8 else [8, 9]

    @property
    def mm_grid(self):  # utils.matmul.get_matmul_core_grid: BH galaxy clamp 11x10
        if self.arch == "bh" and self.ndev >= 32:
            return [11, 10]
        return self.grid

    def axis_size(self, axis):
        return self.mesh[axis] if axis is not None else 1

    def with_(self, **kw):
        c = Ctx.__new__(Ctx)
        c.__dict__.update(self.__dict__)
        c.__dict__.update(kw)
        if "mesh" in kw:
            c.ndev = c.mesh[0] * c.mesh[1]
        return c


def _key(op, args, kwargs, ctx):
    return json.dumps([op, args, kwargs, ctx.mesh, ctx.arch], sort_keys=True)


def rec(
    ctx,
    op,
    source,
    args=(),
    kwargs=None,
    outs=(),
    confidence="inferred",
    notes="",
    count_hint=None,
    multi_device=False,
    ccl=None,
    phase=None,
):
    kwargs = {k: v for k, v in (kwargs or {}).items() if v is not None}
    args = list(args)
    k = _key(op, args, kwargs, ctx)
    ph = phase or ctx.phase
    if k in RECORDS:
        r = RECORDS[k]
        for s in source.split("; "):
            if s not in r["source"].split("; "):
                r["source"] += "; " + s
        for x in ctx.reached_from:
            if x not in r["reached_from"]:
                r["reached_from"].append(x)
        for x in ctx.models:
            if x not in r["models"]:
                r["models"].append(x)
        for x in ctx.skus:
            if x not in r["mesh"]["skus"]:
                r["mesh"]["skus"].append(x)
        if ph not in r["phase"].split("/"):
            r["phase"] += "/" + ph
        if notes and notes not in r["notes"]:
            r["notes"] = (r["notes"] + " | " + notes).strip(" |")
        order = {"resolved": 0, "inferred": 1, "unresolved": 2}
        if order[confidence] < order[r["confidence"]]:
            r["confidence"] = confidence
        return r
    r = {
        "op": op,
        "source": source,
        "reached_from": list(ctx.reached_from),
        "models": list(ctx.models),
        "phase": ph,
        "mesh": {"shape": list(ctx.mesh), "skus": list(ctx.skus)},
        "multi_device": bool(multi_device),
    }
    if multi_device:
        r["ccl"] = ccl or {}
    r.update({"args": args, "kwargs": kwargs, "outs": list(outs), "confidence": confidence, "notes": notes})
    if count_hint:
        r["count_hint"] = count_hint
    RECORDS[k] = r
    return r


def skip(op, source, reason):
    SKIPPED.append({"op": op, "source": source, "reason": reason})


def note(s):
    NOTES.append(s)


def ccl_block(ctx, axis, dim, topology=None, links=None):
    return {
        "cluster_axis": axis,
        "topology": topology or ctx.topology,
        "num_links": links or ctx.links,
        "dim": dim,
        "ring_size": ctx.axis_size(axis),
    }


# ---------------------------------------------------------------- shared layer emitters

LIN_SRC = "models/tt_dit/layers/linear.py"


def mm_cfg(ctx, M, K, N, grid=None, how="get_matmul_config"):
    return cfg(
        "MinimalMatmulConfig",
        compute_with_storage_grid_size=grid or ctx.mm_grid,
        blocking=f"{how}(M={M},K={K},N={N}) shape-keyed table / default 8x8x8 sb2x2",
    )


def linear_(
    ctx,
    x_shape,
    K,
    N,
    bias=True,
    act=None,
    swiglu=False,
    dtype=None,
    src=None,
    ckc_=None,
    xdtype=BF16,
    wdtype=BF16,
    out_dtype=None,
    matmul_config=None,
    count_hint=None,
    notes="",
    phase=None,
    default_block=None,
):
    """layers/linear.py::_linear: ttnn.linear (1D mcast) when total rows<=128 & no fused act, else minimal_matmul."""
    rows = 1
    for d in x_shape[:-1]:
        rows *= d
    padded_rows = 1
    for d in x_shape[:-2]:
        padded_rows *= d
    padded_rows *= -(-x_shape[-2] // 32) * 32
    outN = N // 2 if swiglu else N
    out = [T(list(x_shape[:-1]) + [outN], out_dtype or dtype or xdtype)]
    ck = ckc_ or LIN_CKC
    src = src or LIN_SRC + ":862"
    if padded_rows <= 128 and act is None and not swiglu and matmul_config is None and default_block is None:
        Mt = padded_rows
        return rec(
            ctx,
            "ttnn.linear",
            src,
            [T(x_shape, xdtype), T([K, N], wdtype)],
            {
                "bias": T([1, N], wdtype) if bias else None,
                "program_config": cfg(
                    "MatmulMultiCoreReuseMultiCast1DProgramConfig",
                    compute_with_storage_grid_size=ctx.mm_grid,
                    per_core_M=max(1, Mt // 32),
                    per_core_N=f"ceil({N // 32}/{ctx.mm_grid[0] * ctx.mm_grid[1]}) unless swept",
                    out_subblock_h=1,
                    fuse_batch=True,
                    mcast_in0=True,
                ),
                "compute_kernel_config": ck,
                "dtype": dt(dtype) if dtype else None,
            },
            out,
            notes=("total rows<=128 -> 1D mcast ttnn.linear. " + notes).strip(),
            count_hint=count_hint,
            phase=phase,
        )
    return rec(
        ctx,
        "ttnn.experimental.minimal_matmul",
        LIN_SRC + ":871" if src == LIN_SRC + ":862" else src,
        [],
        {
            "input_tensor": T(x_shape, xdtype),
            "weight_tensor": T([K, N], wdtype),
            "bias_tensor": T([1, N], wdtype) if bias else None,
            "config": matmul_config or mm_cfg(ctx, x_shape[-2], K, N),
            "fused_activation": acts(act) if act else None,
            "compute_kernel_config": ck,
            "dtype": dt(dtype) if dtype else None,
            "fuse_swiglu": lit(True) if swiglu else None,
        },
        out,
        notes=notes,
        count_hint=count_hint,
        phase=phase,
    )


def all_gather(
    ctx,
    shape,
    dim,
    axis,
    persistent=True,
    hyper=True,
    src=None,
    dtype=BF16,
    count_hint=None,
    notes="",
    phase=None,
    workers=None,
    layout=TILE,
    vae=False,
):
    """parallel/manager.py::CCLManager.all_gather (rank<4 reshaped to 4D) -> all_gather_async."""
    if ctx.axis_size(axis) == 1:
        return None
    shape = list(shape)
    rank = len(shape)
    if dim < 0:
        dim += rank
    if rank < 4:
        shape = [1] * (4 - rank) + shape
        dim += 4 - rank
    out = list(shape)
    out[dim] *= ctx.axis_size(axis)
    kw = {
        "dim": lit(dim),
        "num_links": lit(ctx.links),
        "topology": lit(ctx.topology),
        "cluster_axis": lit(axis),
        "persistent_output_buffer": lit("ping-pong persistent") if persistent else None,
    }
    if vae:
        kw.update(
            {
                "topology": lit("Linear"),
                "num_workers_per_link": lit(4),
                "chunks_per_sync": lit(80),
                "num_buffers_per_channel": lit(4),
            }
        )
    elif hyper:
        big = shape[2] > 512
        kw.update(
            {
                "chunks_per_sync": lit(16 if big else 10),
                "num_workers_per_link": lit(3 if big else 2),
                "num_buffers_per_channel": lit(2),
            }
        )
    if workers:
        kw["num_workers_per_link"] = lit(workers)
    return rec(
        ctx,
        "ttnn.experimental.all_gather_async",
        src or ("models/tt_dit/parallel/config.py:206" if vae else "models/tt_dit/parallel/manager.py:926"),
        [T(shape, dtype, layout)],
        kw,
        [T(out, dtype)],
        multi_device=True,
        ccl=ccl_block(ctx, axis, dim, topology="Linear" if vae else None),
        count_hint=count_hint,
        notes=notes,
        phase=phase,
        confidence="inferred",
    )


def reduce_scatter(ctx, shape, dim, axis, persistent=True, src=None, dtype=BF16, count_hint=None, notes="", phase=None):
    if ctx.axis_size(axis) == 1:
        return None
    shape = list(shape)
    rank = len(shape)
    if dim < 0:
        dim += rank
    if rank < 4:
        shape = [1] * (4 - rank) + shape
        dim += 4 - rank
    out = list(shape)
    out[dim] //= ctx.axis_size(axis)
    kw = {
        "dim": lit(dim),
        "num_links": lit(ctx.links),
        "memory_config": M(DRAM),
        "topology": lit(ctx.rs_topology),
        "cluster_axis": lit(axis),
        "chunks_per_sync": lit(2),
        "num_workers_per_link": lit(2),
        "num_buffers_per_channel": lit(2),
        "persistent_output_buffers": lit("ping-pong persistent") if persistent else None,
    }
    return rec(
        ctx,
        "ttnn.experimental.reduce_scatter_minimal_async",
        src or "models/tt_dit/parallel/manager.py:973",
        [T(shape, dtype)],
        kw,
        [T(out, dtype)],
        multi_device=True,
        ccl=ccl_block(ctx, axis, dim, topology=ctx.rs_topology),
        count_hint=count_hint,
        notes=notes,
        phase=phase,
    )


def colpar(
    ctx,
    x_shape,
    K,
    N_total,
    axis,
    bias=True,
    act=None,
    swiglu=False,
    chunks=None,
    parallel=False,
    gathered=True,
    src=None,
    ckc_=None,
    dtype=None,
    addcmul=None,
    count_hint=None,
    notes="",
    phase=None,
    wdtype=BF16,
    xdtype=BF16,
    fsdp_axis=None,
):
    """ColParallelLinear.forward. N per device = N_total / tp. Non-ring or no parallel_config -> (gather) + _linear /
    minimal_matmul_split / dit_minimal_matmul_addcmul_fused. Ring + parallel_config + K-sharded input ->
    all_gather_minimal_matmul_async."""
    tpn = ctx.axis_size(axis)
    Nd = N_total // tpn
    src = src or LIN_SRC
    if fsdp_axis is not None and ctx.axis_size(fsdp_axis) > 1:
        all_gather(
            ctx,
            [1, 1, K // ctx.axis_size(fsdp_axis), Nd],
            2,
            fsdp_axis,
            hyper=False,
            dtype=wdtype,
            src="models/tt_dit/parallel/manager.py:926 (via linear.py:411 FSDP weight gather)",
            notes="FSDP weight all-gather (ColParallelLinear)",
            phase=phase,
            count_hint=count_hint,
        )
    kin = x_shape[-1]
    needs_gather = kin != K
    if parallel and tpn > 1 and ctx.topology == "Ring" and needs_gather:
        x4 = list(x_shape)
        out = [T(list(x_shape[:-1]) + [Nd // (chunks or 1)], dtype or xdtype) for _ in range(chunks or 1)]
        return rec(
            ctx,
            "ttnn.experimental.all_gather_minimal_matmul_async",
            LIN_SRC + ":481",
            [],
            {
                "input_tensor": T(x4, xdtype),
                "weight_tensor": T([K, Nd], wdtype),
                "bias_tensor": T([1, Nd], wdtype) if bias else None,
                "config": cfg(
                    "MinimalMatmulConfig",
                    blocking=f"get_agmm_config(M={x_shape[-2]},K={K},N={Nd})",
                    compute_with_storage_grid_size="agmm_worker_grid",
                ),
                "fused_activation": acts(act) if act else None,
                "compute_kernel_config": ckc_ or LIN_CKC,
                "num_links": lit(ctx.links),
                "topology": lit(ctx.topology),
                "cluster_axis": lit(axis),
                "force_transpose": lit(True),
                "num_buffers_per_channel": lit(24 if ctx.arch == "bh" else 48),
                "chunks": lit(chunks or 1),
                "dtype": dt(dtype) if dtype else None,
                "fuse_swiglu": lit(True) if swiglu else None,
                "scalar": lit(1.0) if addcmul else None,
                "addcmul_input_tensor1": addcmul[0] if addcmul else None,
                "addcmul_input_tensor2": addcmul[1] if addcmul else None,
            },
            out,
            multi_device=True,
            ccl=ccl_block(ctx, axis, 3),
            count_hint=count_hint,
            notes=(
                "Ring+TP>1+K-sharded input -> fused AG+matmul (fabric strided variant only for swept "
                "get_fabric_agmm_config shapes). " + notes
            ).strip(),
            phase=phase,
        )
    x = list(x_shape)
    if needs_gather:
        all_gather(
            ctx,
            x,
            -1,
            axis,
            src="models/tt_dit/layers/linear.py:528 -> manager.py:926",
            phase=phase,
            count_hint=count_hint,
        )
        x = x[:-1] + [K]
    if chunks:
        out = [T(x[:-1] + [Nd // chunks], dtype or xdtype) for _ in range(chunks)]
        return rec(
            ctx,
            "ttnn.experimental.minimal_matmul_split",
            LIN_SRC + ":532",
            [T(x, xdtype), T([K, Nd], wdtype)],
            {
                "chunks": lit(chunks),
                "dim": lit(-1),
                "bias_tensor": T([1, Nd], wdtype) if bias else None,
                "fused_activation": acts(act) if act else None,
                "compute_kernel_config": ckc_ or LIN_CKC,
                "config": mm_cfg(ctx, x[-2], K, Nd),
                "dtype": dt(dtype) if dtype else None,
                "fuse_swiglu": lit(True) if swiglu else None,
            },
            out,
            count_hint=count_hint,
            notes=notes,
            phase=phase,
        )
    if addcmul:
        return rec(
            ctx,
            "ttnn.experimental.dit_minimal_matmul_addcmul_fused",
            LIN_SRC + ":554",
            [T(x, xdtype), T([K, Nd], wdtype), lit(1.0), addcmul[0], addcmul[1]],
            {
                "bias_tensor": T([1, Nd], wdtype) if bias else None,
                "config": mm_cfg(ctx, x[-2], K, Nd),
                "compute_kernel_config": ckc_ or LIN_CKC,
                "dtype": dt(dtype) if dtype else None,
            },
            [T(x[:-1] + [Nd])],
            count_hint=count_hint,
            notes=notes,
            phase=phase,
        )
    return linear_(
        ctx,
        x,
        K,
        Nd,
        bias=bias,
        act=act,
        swiglu=swiglu,
        dtype=dtype,
        ckc_=ckc_,
        xdtype=xdtype,
        wdtype=wdtype,
        count_hint=count_hint,
        notes=notes,
        phase=phase,
    )


def rowpar(
    ctx,
    x_shape,
    K_total,
    N,
    axis,
    bias=True,
    src=None,
    ckc_=None,
    dtype=None,
    count_hint=None,
    notes="",
    phase=None,
    rs_dim=-1,
    gather_output=False,
    wdtype=BF16,
    xdtype=BF16,
    fsdp_axis=None,
):
    """RowParallelLinear.forward: local matmul on K/tp then reduce_scatter on hidden."""
    tpn = ctx.axis_size(axis)
    Kd = K_total // tpn
    if fsdp_axis is not None and ctx.axis_size(fsdp_axis) > 1:
        all_gather(
            ctx,
            [1, 1, Kd, N // ctx.axis_size(fsdp_axis)],
            3,
            fsdp_axis,
            hyper=False,
            dtype=wdtype,
            src="models/tt_dit/parallel/manager.py:926 (via linear.py:691 FSDP weight gather)",
            notes="FSDP weight all-gather (RowParallelLinear)",
            phase=phase,
            count_hint=count_hint,
        )
    linear_(
        ctx,
        x_shape,
        Kd,
        N,
        bias=bias,
        dtype=dtype,
        ckc_=ckc_,
        xdtype=xdtype,
        wdtype=wdtype,
        count_hint=count_hint,
        notes=notes,
        phase=phase,
    )
    if tpn > 1:
        dim = -2 if gather_output else rs_dim
        reduce_scatter(ctx, list(x_shape[:-1]) + [N], dim, axis, phase=phase, count_hint=count_hint)
        if gather_output:
            s = list(x_shape[:-1]) + [N]
            s[-2] //= tpn
            all_gather(ctx, s, -2, axis, phase=phase, count_hint=count_hint)


def rowpar_fused_addcmul(
    ctx,
    x_shape,
    K_total,
    N,
    axis,
    a,
    b,
    bias=True,
    ckc_=None,
    count_hint=None,
    notes="",
    phase=None,
    fsdp_axis=None,
    wdtype=BF16,
):
    tpn = ctx.axis_size(axis)
    Kd = K_total // tpn
    if fsdp_axis is not None and ctx.axis_size(fsdp_axis) > 1:
        all_gather(
            ctx,
            [1, 1, Kd, N // ctx.axis_size(fsdp_axis)],
            3,
            fsdp_axis,
            hyper=False,
            dtype=wdtype,
            src="models/tt_dit/parallel/manager.py:926 (via linear.py:737 FSDP weight gather)",
            notes="FSDP weight all-gather",
            phase=phase,
            count_hint=count_hint,
        )
    x4 = [1] * (4 - len(x_shape)) + list(x_shape)
    out = list(x4[:-1]) + [N // tpn]
    return rec(
        ctx,
        "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async",
        LIN_SRC + ":802",
        [],
        {
            "input_tensor": T(x4),
            "weight_tensor": T([Kd, N], wdtype),
            "dim": lit(3),
            "mmrs_params": cfg(
                "FusedMMRSConfig", blocking=f"get_fused_mmrs_config(M={x4[-2]},K={Kd},N={N})", mm_window_blocks=2
            ),
            "bias": T([1, N]) if bias else None,
            "memory_config_mm": M(L1),
            "rs_intermediate_mem_config": M(DRAM),
            "rs_output_mem_config": M(DRAM),
            "topology": lit(ctx.topology),
            "cluster_axis": lit(axis),
            "compute_kernel_config": ckc_ or LIN_CKC,
            "using_persistent_buffers": lit(True),
            "fused_ternary_scalar": lit(1.0),
            "addcmul_input_tensor1": a,
            "addcmul_input_tensor2": b,
        },
        [T(x4[:-1] + [N]), T(out)],
        multi_device=True,
        ccl=ccl_block(ctx, axis, 3),
        count_hint=count_hint,
        notes=notes,
        phase=phase,
    )


def dist_layernorm(
    ctx, shape, axis, dyn=True, eps=1e-6, affine=False, src=None, count_hint=None, phase=None, notes="", dtype=None
):
    return rec(
        ctx,
        "ttnn.experimental.dit_fused_distributed_layernorm",
        src or "models/tt_dit/layers/normalization.py:463",
        [T(shape), lit(axis)],
        {
            "topology": lit(ctx.topology),
            "epsilon": lit(eps),
            "weight": T([1, 1, shape[-1]]) if dyn else (T([1, shape[-1]]) if affine else None),
            "bias": T([1, 1, shape[-1]]) if dyn else (T([1, shape[-1]]) if affine else None),
            "compute_kernel_config": NORM_CKC,
            "num_preferred_links": lit(ctx.links),
            "reciprocals": T([1, 1, 1, shape[-1]], F32, RM),
            "dtype": dt(dtype) if dtype else None,
            "persistent_output_buffer": lit("stats buffer (create_stats_buffer)"),
        },
        [T(shape)],
        multi_device=ctx.axis_size(axis) > 1,
        ccl=ccl_block(ctx, axis, 3) if ctx.axis_size(axis) > 1 else None,
        count_hint=count_hint,
        phase=phase,
        notes=notes,
    )


def dist_rmsnorm(
    ctx,
    shape,
    axis,
    eps=1e-6,
    weight=True,
    heads=1,
    rope_seq=None,
    head_dim=None,
    per_head=False,
    src=None,
    count_hint=None,
    phase=None,
    notes="",
    dyn_bias=False,
    dtype=None,
    out_shape=None,
):
    kw = {
        "topology": lit(ctx.topology),
        "epsilon": lit(eps),
        "num_heads_per_device": lit(heads),
        "per_head_norm": lit(per_head),
        "weight": T([1, shape[-1]]) if weight is True else weight,
        "bias": T([1, 1, shape[-1]]) if dyn_bias else None,
        "compute_kernel_config": NORM_CKC,
        "num_preferred_links": lit(ctx.links),
        "persistent_output_buffer": lit("stats buffer (create_stats_buffer)"),
        "dtype": dt(dtype) if dtype else None,
    }
    if rope_seq:
        kw.update(
            {
                "transformation_mat": T([32, 32]),
                "rope_cos": T([1, 1, rope_seq, head_dim]),
                "rope_sin": T([1, 1, rope_seq, head_dim]),
            }
        )
    if out_shape is None:
        out_shape = [1, heads, shape[-2], shape[-1] // heads] if heads > 1 else shape
    md = ctx.axis_size(axis) > 1
    return rec(
        ctx,
        "ttnn.experimental.dit_fused_distributed_rmsnorm",
        src or "models/tt_dit/layers/normalization.py:296",
        [T(shape), lit(axis)],
        kw,
        [T(out_shape)],
        multi_device=md,
        ccl=ccl_block(ctx, axis, 3) if md else None,
        count_hint=count_hint,
        phase=phase,
        notes=notes,
    )


def rms_unary(ctx, shape, eps, weight=True, bias=False, src=None, count_hint=None, phase=None, act=None, notes=""):
    return rec(
        ctx,
        "ttnn.experimental.dit_rms_norm_unary_fused",
        src or "models/tt_dit/layers/normalization.py:67",
        [T(shape)],
        {
            "weight": T([1, shape[-1]]) if weight else None,
            "bias": T([1, shape[-1]]) if bias else None,
            "epsilon": lit(eps),
            "activation": lit(act) if act else None,
        },
        [T(shape)],
        count_hint=count_hint,
        phase=phase,
        notes=notes,
    )


def eltwise(ctx, op, a, b=None, src="", count_hint=None, phase=None, notes="", kwargs=None, out=None, conf="inferred"):
    args = [a] if b is None else [a, b]
    o = (
        out
        if out is not None
        else ([T(a["shape"], a["dtype"], a["layout"])] if isinstance(a, dict) and a.get("k") == "t" else [])
    )
    return rec(ctx, op, src, args, kwargs or {}, o, count_hint=count_hint, phase=phase, notes=notes, confidence=conf)


def reshape(ctx, shape, new, src, dtype=BF16, layout=TILE, phase=None, count_hint=None, op="ttnn.reshape"):
    return rec(
        ctx,
        op,
        src,
        [T(shape, dtype, layout), lit(list(new))],
        {},
        [T(new, dtype, layout)],
        phase=phase,
        count_hint=count_hint,
    )


def unsq(ctx, shape, dim, src, phase=None, count_hint=None, dtype=BF16):
    new = list(shape)
    new.insert(dim, 1)
    return rec(
        ctx, "ttnn.unsqueeze", src, [T(shape, dtype), lit(dim)], {}, [T(new, dtype)], phase=phase, count_hint=count_hint
    )


def sq(ctx, shape, dim, src, phase=None, count_hint=None, dtype=BF16):
    new = list(shape)
    new.pop(dim)
    return rec(
        ctx, "ttnn.squeeze", src, [T(shape, dtype), lit(dim)], {}, [T(new, dtype)], phase=phase, count_hint=count_hint
    )


def getitem(ctx, shape, slices, src, phase=None, count_hint=None, dtype=BF16):
    outs = [(s[1] - s[0]) // (s[2] or 1) if s[1] is not None else shape[i] for i, s in enumerate(slices)]
    return rec(
        ctx,
        "ttnn.Tensor.__getitem__",
        src,
        [T(shape, dtype), sl(*slices)],
        {},
        [T(outs, dtype)],
        phase=phase,
        count_hint=count_hint,
    )


def dump(path, cluster="tt_dit"):
    recs = list(RECORDS.values())
    out = {"cluster": cluster, "records": recs, "skipped": SKIPPED, "notes": " ".join(NOTES)}
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return len(recs)
