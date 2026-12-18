# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for tt_dit encoder tracing (static). Builds on the first-pass common.py record store."""
import ast
import math
import os
import sys

REPO = "/localdev/bbradel/tt-metal"
sys.path.insert(0, REPO + "/models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/extract_generators/tt_dit")
import common as C  # noqa: E402
from common import (
    BF16,
    BF8,
    F32,
    U32,
    I32,
    TILE,
    RM,
    DRAM,
    L1,
    T,
    TL,
    M,
    lit,
    dt,
    lay,
    cfg,
    acts,
    sl,
    expr,  # noqa
    ckc,
    rec,
    note,
    skip,
    Ctx,
)

BF4 = "BFLOAT4_B"


def rec(
    ctx,
    op_,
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
    """common.rec + accumulate distinct count hints on merge."""
    r = C.rec(ctx, op_, source, args, kwargs, outs, confidence, notes, count_hint, multi_device, ccl, phase)
    if count_hint:
        ch = r.get("count_hint")
        if ch and count_hint not in ch.split(" | "):
            r["count_hint"] = ch + " | " + count_hint
    return r


TD = "models/tt_dit/"
_FILES = {}


def src(path, pat, occ=1):
    """'path:line' of the occ-th line containing pat (plain substring)."""
    p = path if path.startswith("models/") else TD + path
    if p not in _FILES:
        with open(os.path.join(REPO, p)) as f:
            _FILES[p] = f.read().split("\n")
    n = 0
    for i, line in enumerate(_FILES[p]):
        if pat in line:
            n += 1
            if n == occ:
                return f"{p}:{i + 1}"
    raise KeyError(f"{pat!r} not in {p}")


MGR = "parallel/manager.py"
LIN = "layers/linear.py"
LINEAR_SRC = None
MM_SRC = None


def _init_src():
    global LINEAR_SRC, MM_SRC
    LINEAR_SRC = src(LIN, "return ttnn.linear(")
    MM_SRC = src(LIN, "return ttnn.experimental.minimal_matmul(")


_init_src()

# ---- 1D matmul table (utils/matmul.py grid_1d_configs) ---------------------------------------------------------
_T1D = None


def _table_1d():
    global _T1D
    if _T1D is None:
        tree = ast.parse(open(REPO + "/models/tt_dit/utils/matmul.py").read())
        for node in tree.body:
            tgt = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
            if isinstance(tgt, ast.Name) and tgt.id == "grid_1d_configs":
                _T1D = ast.literal_eval(node.value)
        _T1D = _T1D or {}
    return _T1D


def _ldiv(n, limit):
    for d in range(min(n, limit), 0, -1):
        if n % d == 0:
            return d
    return 1


def cfg1d(M, K, N, grid):
    gx, gy = grid
    t = _table_1d().get((M, K, N, gx, gy))
    Kt, Nt = -(-K // 32), -(-N // 32)
    if t:
        ibw, pcn, sbw = t
        how = "swept grid_1d_configs entry"
    else:
        pcn = max(1, math.ceil(Nt / (gx * gy)))
        ibw = _ldiv(Kt, max(1, 16 // pcn))
        sbw = _ldiv(pcn, 4)
        how = "default blocking (no swept entry)"
    return cfg(
        "MatmulMultiCoreReuseMultiCast1DProgramConfig",
        compute_with_storage_grid_size=[gx, gy],
        in0_block_w=ibw,
        out_subblock_h=1,
        out_subblock_w=sbw,
        per_core_M=max(1, M // 32),
        per_core_N=pcn,
        fuse_batch=True,
        mcast_in0=True,
        _source=f"get_1d_matmul_config: {how}",
    )


def mmcfg(ctx, M, K, N):
    return cfg(
        "MinimalMatmulConfig",
        compute_with_storage_grid_size=ctx.mm_grid,
        blocking=f"get_matmul_config(M={M},K={K},N={N}) shape-keyed table / default",
    )


def p32(n):
    return -(-n // 32) * 32


# ---- compute kernel configs --------------------------------------------------------------------------------------
LIN_DEF = ckc("HiFi2", False, True, True, kind="init_device_compute_kernel_config")  # bf16/bf8 weights
LIN_F32 = ckc("HiFi4", False, True, True, kind="init_device_compute_kernel_config")  # f32 weights / HiFi4 linears
HIFI4_WH = ckc("HiFi4", False, True, False)  # WormholeComputeKernelConfig(HiFi4, fp32)
LN_CKC = ckc("HiFi4", False, True, False, kind="init_device_compute_kernel_config")


def default_lin_ckc(wd):
    return LIN_F32 if wd == F32 else LIN_DEF


# ---- CCL via CCLManager -----------------------------------------------------------------------------------------
def _4d(shape, dim):
    shape = list(shape)
    r = len(shape)
    if dim < 0:
        dim += r
    if r < 4:
        shape = [1] * (4 - r) + shape
        dim += 4 - r
    return shape, dim, r


def ag(
    ctx,
    shape,
    dim,
    axis,
    persistent=True,
    hyper=True,
    caller="",
    dtype=BF16,
    count=None,
    notes="",
    rows=None,
    layout=TILE,
):
    """CCLManager.all_gather (manager.py): rank<4 reshape -> all_gather_async -> reshape back."""
    if axis is None or ctx.axis_size(axis) == 1:
        return list(shape)
    s4, d, r = _4d(shape, dim)
    if r < 4:
        rec(
            ctx,
            "ttnn.reshape",
            src(MGR, "tensor = ttnn.reshape(tensor, shape)", 1),
            [T(shape, dtype, layout), lit(s4)],
            {},
            [T(s4, dtype, layout)],
            count_hint=count,
        )
    out = list(s4)
    out[d] *= ctx.axis_size(axis)
    kw = {"dim": lit(d), "num_links": lit(ctx.links), "topology": lit(ctx.topology), "cluster_axis": lit(axis)}
    if persistent:
        kw["persistent_output_buffer"] = lit("ping-pong persistent")
    else:
        kw["barrier_semaphore"] = lit("barrier semaphore")
    if hyper:
        big = (rows if rows is not None else s4[2]) > 512
        kw.update(
            {
                "chunks_per_sync": lit(16 if big else 10),
                "num_workers_per_link": lit(3 if big else 2),
                "num_buffers_per_channel": lit(2),
            }
        )
    s = src(MGR, "tensor = ttnn.experimental.all_gather_async(") + (f" (via {caller})" if caller else "")
    rec(
        ctx,
        "ttnn.experimental.all_gather_async",
        s,
        [T(s4, dtype, layout)],
        kw,
        [T(out, dtype, layout)],
        multi_device=True,
        ccl={
            "cluster_axis": axis,
            "topology": ctx.topology,
            "num_links": ctx.links,
            "dim": d,
            "ring_size": ctx.axis_size(axis),
        },
        count_hint=count,
        notes=notes,
    )
    if r < 4:
        back = out[4 - r :]
        rec(
            ctx,
            "ttnn.reshape",
            src(MGR, "tensor = ttnn.reshape(tensor, shape)", 2),
            [T(out, dtype, layout), lit(back)],
            {},
            [T(back, dtype, layout)],
            count_hint=count,
        )
        return back
    return out


def rs(ctx, shape, dim, axis, persistent=True, caller="", dtype=BF16, count=None, notes=""):
    if axis is None or ctx.axis_size(axis) == 1:
        return list(shape)
    s4, d, r = _4d(shape, dim)
    if r < 4:
        rec(
            ctx,
            "ttnn.reshape",
            src(MGR, "tensor = ttnn.reshape(tensor, shape)", 3),
            [T(shape, dtype), lit(s4)],
            {},
            [T(s4, dtype)],
            count_hint=count,
        )
    out = list(s4)
    out[d] //= ctx.axis_size(axis)
    kw = {
        "dim": lit(d),
        "num_links": lit(ctx.links),
        "memory_config": M(DRAM),
        "topology": lit(ctx.rs_topology),
        "cluster_axis": lit(axis),
        "chunks_per_sync": lit(2),
        "num_workers_per_link": lit(2),
        "num_buffers_per_channel": lit(2),
    }
    if persistent:
        kw["persistent_output_buffers"] = lit("ping-pong persistent")
    else:
        kw["barrier_semaphore"] = lit("barrier semaphore")
    s = src(MGR, "tensor = ttnn.experimental.reduce_scatter_minimal_async(") + (f" (via {caller})" if caller else "")
    rec(
        ctx,
        "ttnn.experimental.reduce_scatter_minimal_async",
        s,
        [T(s4, dtype)],
        kw,
        [T(out, dtype)],
        multi_device=True,
        ccl={
            "cluster_axis": axis,
            "topology": ctx.rs_topology,
            "num_links": ctx.links,
            "dim": d,
            "ring_size": ctx.axis_size(axis),
        },
        count_hint=count,
        notes=notes,
    )
    if r < 4:
        back = out[4 - r :]
        rec(
            ctx,
            "ttnn.reshape",
            src(MGR, "tensor = ttnn.reshape(tensor, shape)", 4),
            [T(out, dtype), lit(back)],
            {},
            [T(back, dtype)],
            count_hint=count,
        )
        return back
    return out


# ---- eltwise helpers ---------------------------------------------------------------------------------------------
def op(ctx, name, s, args, kwargs=None, outs=None, count=None, notes="", conf="inferred"):
    return rec(ctx, name, s, args, kwargs or {}, outs or [], count_hint=count, notes=notes, confidence=conf)


def bshape(a, b):
    a, b = list(a), list(b)
    n = max(len(a), len(b))
    a = [1] * (n - len(a)) + a
    b = [1] * (n - len(b)) + b
    return [max(x, y) for x, y in zip(a, b)]


def binop(ctx, name, s, a, b, da=BF16, db=BF16, count=None, out_dtype=None, notes="", la=TILE, lb=TILE, kwargs=None):
    """b may be a python scalar."""
    if isinstance(b, (list, tuple)):
        out = bshape(a, b)
        args = [T(a, da, la), T(b, db, lb)]
    else:
        out = list(a)
        args = [T(a, da, la), lit(b)]
    return op(ctx, name, s, args, kwargs, [T(out, out_dtype or da, la)], count, notes)


def unary(ctx, name, s, a, d=BF16, count=None, kwargs=None, out_dtype=None, layout=TILE, extra_args=()):
    return op(ctx, name, s, [T(a, d, layout), *extra_args], kwargs, [T(a, out_dtype or d, layout)], count)


def reshape(ctx, s, a, new, d=BF16, layout=TILE, count=None):
    return op(ctx, "ttnn.reshape", s, [T(a, d, layout), lit(list(new))], {}, [T(new, d, layout)], count)


def unsq(ctx, s, a, dim, d=BF16, count=None, layout=TILE):
    new = list(a)
    new.insert(dim if dim >= 0 else len(a) + 1 + dim, 1)
    op(ctx, "ttnn.unsqueeze", s, [T(a, d, layout), lit(dim)], {}, [T(new, d, layout)], count)
    return new


def sq(ctx, s, a, dim, d=BF16, count=None):
    new = list(a)
    new.pop(dim)
    op(ctx, "ttnn.squeeze", s, [T(a, d), lit(dim)], {}, [T(new, d)], count)
    return new


def getitem(ctx, s, a, slices, d=BF16, count=None, layout=TILE):
    out = []
    for i, x in enumerate(slices):
        if x is None:
            out.append(a[i])
        else:
            st, en = x[0], x[1]
            out.append((en if en is not None else a[i]) - (st or 0))
    sls = [[x[0], x[1], None] if x is not None else [None, None, None] for x in slices]
    op(ctx, "ttnn.Tensor.__getitem__", s, [T(a, d, layout), sl(*sls)], {}, [T(out, d, layout)], count)
    return out


def typecast(ctx, s, a, d_in, d_out, count=None, layout=TILE):
    op(ctx, "ttnn.typecast", s, [T(a, d_in, layout), dt(d_out)], {}, [T(a, d_out, layout)], count)


def to_layout(ctx, s, a, d, l_in, l_out, count=None):
    op(ctx, "ttnn.to_layout", s, [T(a, d, l_in), lay(l_out)], {}, [T(a, d, l_out)], count)


def concat(ctx, s, shapes, dim, d=BF16, count=None):
    out = list(shapes[0])
    out[dim] = sum(x[dim] for x in shapes)
    op(ctx, "ttnn.concat", s, [TL(*[T(x, d) for x in shapes])], {"dim": lit(dim)}, [T(out, d)], count)
    return out


def clone(ctx, s, a, d=BF16, count=None):
    unary(ctx, "ttnn.clone", s, a, d, count)


def embedding(
    ctx, s, idx, table, idx_dtype=U32, idx_layout=RM, w_dtype=BF16, w_layout=RM, count=None, kwargs=None, notes=""
):
    out = list(idx) + [table[-1]]
    kw = {"layout": lay(TILE)}
    kw.update(kwargs or {})
    op(
        ctx,
        "ttnn.embedding",
        s,
        [T(idx, idx_dtype, idx_layout), T(table, w_dtype, w_layout)],
        kw,
        [T(out, w_dtype if w_dtype != F32 else F32)],
        count,
        notes,
    )
    return out


# tt_dit utils/tensor.py helpers
TENS = "utils/tensor.py"


def tfull(ctx, shape, value, d=BF16, layout=TILE, count=None, caller=""):
    s = src(TENS, "ttnn.fill(result, fill_value, output_tensor=result)") + (
        f" (tensor.full via {caller})" if caller else ""
    )
    op(
        ctx,
        "ttnn.fill",
        s,
        [T(shape, d, layout), lit(value)],
        {"output_tensor": lit("in-place")},
        [T(shape, d, layout)],
        count,
        notes="tt_dit tensor.full = allocate_tensor_on_device + ttnn.fill",
    )


def tarange(ctx, start, end, d, layout=TILE, count=None, caller=""):
    n = end - start
    tfull(ctx, [n], 1, d, layout, count, caller=caller or "tensor.arange")
    s = src(TENS, "result = ttnn.cumsum(x, 0)")
    op(ctx, "ttnn.cumsum", s, [T([n], d, layout), lit(0)], {}, [T([n], d, layout)], count)
    off = start - 1
    if off < 0:
        binop(
            ctx,
            "ttnn.subtract",
            src(TENS, "return ttnn.subtract(result, -offset)"),
            [n],
            -off,
            d,
            count=count,
            la=layout,
        )
    elif off > 0:
        binop(ctx, "ttnn.add", src(TENS, "return result + offset"), [n], off, d, count=count, la=layout)
    return [n]


def ttri(ctx, which, x, d=BF16, diag=0, count=None, caller=""):
    """tensor.tril / tensor.triu: cached bf4 mask (full + ttnn.tril/triu) then ttnn.multiply."""
    m = x[-2:]
    tfull(ctx, m, 1.0, BF4, TILE, "once (cached mask)", caller=caller)
    s = src(TENS, f"mask = ttnn.{which}(mask, diagonal=diagonal)")
    op(ctx, f"ttnn.{which}", s, [T(m, BF4)], {"diagonal": lit(diag)}, [T(m, BF4)], "once (cached mask)")
    op(
        ctx,
        "ttnn.multiply",
        src(TENS, "return ttnn.mul(x, mask, memory_config=memory_config, output_tensor=output_tensor)"),
        [T(x, d), T(m, BF4)],
        {},
        [T(x, d)],
        count,
    )


# ---- Linear / ColParallelLinear / RowParallelLinear --------------------------------------------------------------
def lin(ctx, xs, K, N, bias=True, wd=BF16, ck=None, act=None, xd=BF16, count=None, notes="", caller="", w_shape=None):
    """layers/linear.py::_linear + Linear/ColParallel activation handling. Returns out shape."""
    ck = ck or default_lin_ckc(wd)
    rows_p = 1
    for v in xs[:-2]:
        rows_p *= v
    rows_p *= p32(xs[-2])
    fused = {"gelu": ["GELU", False], "gelu_fast": ["GELU", True], "gelu_tanh": "GELU_TANH"}.get(act)
    out = list(xs[:-1]) + [N]
    tag = f" (via {caller})" if caller else ""
    W = T(w_shape or [K, N], wd)
    if rows_p <= 128 and fused is None:
        op(
            ctx,
            "ttnn.linear",
            LINEAR_SRC + tag,
            [T(xs, xd), W],
            {
                "bias": T([1, N], wd) if bias else None,
                "program_config": cfg1d(rows_p, K, N, ctx.mm_grid),
                "compute_kernel_config": ck,
            },
            [T(out, xd)],
            count,
            ("padded rows<=128 -> 1D mcast ttnn.linear. " + notes).strip(),
        )
    else:
        kw = {
            "input_tensor": T(xs, xd),
            "weight_tensor": W,
            "bias_tensor": T([1, N], wd) if bias else None,
            "config": mmcfg(ctx, p32(xs[-2]), K, N),
            "compute_kernel_config": ck,
        }
        if fused is not None:
            kw["fused_activation"] = lit(fused)
        op(ctx, "ttnn.experimental.minimal_matmul", MM_SRC + tag, [], kw, [T(out, xd)], count, notes)
    s_act = src(LIN, "def _apply_activation_fn")
    if act == "quick_gelu":
        q = src(LIN, "return t * ttnn.sigmoid(1.702 * t)")
        binop(ctx, "ttnn.multiply", q, out, 1.702, count=count)
        unary(ctx, "ttnn.sigmoid", q, out, count=count)
        binop(ctx, "ttnn.multiply", q, out, out, count=count)
    elif act == "decomposed_gelu":
        binop(
            ctx, "ttnn.multiply", src(LIN, "tmp = ttnn.multiply(x, 1.0 / sqrt_2)"), out, 1 / math.sqrt(2), count=count
        )
        unary(
            ctx,
            "ttnn.erf",
            src(LIN, "ttnn.erf(tmp, output_tensor=tmp)"),
            out,
            count=count,
            kwargs={"output_tensor": lit("in-place")},
        )
        binop(
            ctx,
            "ttnn.add",
            src(LIN, "ttnn.add(tmp, 1.0, output_tensor=tmp)"),
            out,
            1.0,
            count=count,
            kwargs={"output_tensor": lit("in-place")},
        )
        binop(
            ctx,
            "ttnn.multiply",
            src(LIN, "ttnn.multiply(x, tmp, output_tensor=tmp)"),
            out,
            out,
            count=count,
            kwargs={"output_tensor": lit("in-place")},
        )
        binop(
            ctx,
            "ttnn.multiply",
            src(LIN, "ttnn.multiply(tmp, 0.5, output_tensor=tmp)"),
            out,
            0.5,
            count=count,
            kwargs={"output_tensor": lit("in-place")},
        )
    elif act == "silu":
        unary(ctx, "ttnn.silu", s_act, out, count=count)
    return out


def colp(
    ctx,
    xs,
    K,
    Ntot,
    axis,
    bias=True,
    wd=BF16,
    ck=None,
    act=None,
    fsdp_axis=None,
    count=None,
    notes="",
    xd=BF16,
    caller="ColParallelLinear.forward",
):
    tpn = ctx.axis_size(axis)
    Nd = Ntot // tpn
    if fsdp_axis is not None and ctx.axis_size(fsdp_axis) > 1:
        f = ctx.axis_size(fsdp_axis)
        s = src(LIN, "unsqueezed_weight = ttnn.unsqueeze_to_4D(self.weight.data)", 1)
        op(ctx, "ttnn.unsqueeze_to_4D", s, [T([K // f, Nd], wd)], {}, [T([1, 1, K // f, Nd], wd)], count)
        ag(
            ctx,
            [1, 1, K // f, Nd],
            2,
            fsdp_axis,
            persistent=True,
            hyper=False,
            caller="linear.py ColParallel FSDP weight gather",
            dtype=wd,
            count=count,
            notes="FSDP weight all-gather",
        )
        reshape(
            ctx,
            src(LIN, "weight = ttnn.reshape(weight, (weight.shape[-2], weight.shape[-1]))", 1),
            [1, 1, K, Nd],
            [K, Nd],
            wd,
            count=count,
        )
    return lin(ctx, xs, K, Nd, bias, wd, ck, act, xd, count, notes, caller)


def rowp(
    ctx,
    xs,
    Ktot,
    N,
    axis,
    bias=True,
    wd=BF16,
    ck=None,
    fsdp_axis=None,
    count=None,
    notes="",
    rs_dim=-1,
    persistent=True,
    xd=BF16,
):
    tpn = ctx.axis_size(axis)
    Kd = Ktot // tpn
    if fsdp_axis is not None and ctx.axis_size(fsdp_axis) > 1:
        f = ctx.axis_size(fsdp_axis)
        s = src(LIN, "unsqueezed_weight = ttnn.unsqueeze_to_4D(self.weight.data)", 2)
        op(ctx, "ttnn.unsqueeze_to_4D", s, [T([Kd, N // f], wd)], {}, [T([1, 1, Kd, N // f], wd)], count)
        ag(
            ctx,
            [1, 1, Kd, N // f],
            3,
            fsdp_axis,
            persistent=True,
            hyper=False,
            caller="linear.py RowParallel FSDP weight gather",
            dtype=wd,
            count=count,
            notes="FSDP weight all-gather",
        )
        reshape(
            ctx,
            src(LIN, "weight = ttnn.reshape(weight, (weight.shape[-2], weight.shape[-1]))", 2),
            [1, 1, Kd, N],
            [Kd, N],
            wd,
            count=count,
        )
    # RowParallel bias is [1, N] per device (total [1, N*ndev] replicated slices)
    out = lin(ctx, list(xs[:-1]) + [Kd], Kd, N, bias, wd, ck, None, xd, count, notes, "RowParallelLinear.forward")
    if tpn > 1:
        out = rs(
            ctx,
            out,
            rs_dim,
            axis,
            persistent=persistent,
            caller=src(LIN, "output = self.ccl_manager.reduce_scatter("),
            dtype=xd,
            count=count,
        )
    return out


def rms(ctx, s, shape, eps, weight=True, ck=None, d=BF16, count=None, program_config=None, notes="", wshape=None):
    op(
        ctx,
        "ttnn.experimental.dit_rms_norm_unary_fused",
        s,
        [T(shape, d)],
        {
            "weight": T(wshape or [1, shape[-1]]) if weight else None,
            "bias": None,
            "epsilon": lit(eps),
            "program_config": program_config,
            "compute_kernel_config": ck,
        },
        [T(shape, d)],
        count,
        notes,
    )


def sdpa(
    ctx,
    s,
    q,
    k,
    v,
    mask=None,
    causal=False,
    scale=None,
    qc=128,
    kc=128,
    ck=HIFI4_WH,
    count=None,
    grid=None,
    extra=None,
    mask_dtype=BF16,
    notes="",
):
    kw = {
        "attn_mask": T(mask, mask_dtype) if mask else None,
        "is_causal": lit(causal),
        "scale": lit(scale) if scale is not None else None,
        "program_config": cfg(
            "SDPAProgramConfig",
            compute_with_storage_grid_size=grid or ctx.grid,
            q_chunk_size=qc,
            k_chunk_size=kc,
            exp_approx_mode=False,
        ),
        "compute_kernel_config": ck,
    }
    kw.update(extra or {})
    op(ctx, "ttnn.transformer.scaled_dot_product_attention", s, [T(q), T(k), T(v)], kw, [T(q)], count, notes)
