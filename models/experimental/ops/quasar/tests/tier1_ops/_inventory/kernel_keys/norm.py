# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kernel keys + shrinkers for the normalization family (static model of the C++ selection).

No ttnn / torch import: records are plain dicts (see ../SCHEMA.md).

kernel_key(record) -> tuple   first element = predicted program factory (as selected on QUASAR)
shrink(record)     -> dict    smallest equivalent record (<= 2 cores where possible, always <= 8x4)

See norm.md next to this file for the selection table and C++ citations.
"""

from __future__ import annotations

import copy
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ccl as _ccl  # noqa: E402  (shared topology / ring-class / min-mesh conventions, see ccl.md)

# ---------------------------------------------------------------------------------------------
# Quasar model constants (estimates; only used for "fits in L1" variant decisions)
# ---------------------------------------------------------------------------------------------
QUASAR_GRID = (8, 4)  # tt-sim default compute grid
QUASAR_L1_PER_CORE = 4 * 1024 * 1024  # HAL L1 size (a 3 MiB part exists, see notes)
QUASAR_L1_BASE = 256 * 1024  # allocator base estimate (firmware / kernel-config region)
# ttnn::operations::core::usable_program_l1_capacity = free CB span * 95%
QUASAR_USABLE_PROGRAM_L1 = int((QUASAR_L1_PER_CORE - QUASAR_L1_BASE) * 0.95)

TILE = 32
TILE_BYTES = {
    "BFLOAT16": 2048,
    "FLOAT32": 4096,
    "BFLOAT8_B": 1088,
    "BFLOAT4_B": 576,
    "MXFP8_E4M3": 1088,  # 1024 B mantissa/sign + 32 shared exponents per 32x32 tile (approx)
    "UINT32": 4096,
    "INT32": 4096,
}
BFP = ("BFLOAT8_B", "BFLOAT4_B")
MX = "MXFP8_E4M3"

LN_OPS = {
    # op: (norm, stage, positional names)
    "ttnn.rms_norm": ("RMS", "NONE", ["input_tensor"]),
    "ttnn.layer_norm": ("LN", "NONE", ["input_tensor"]),
    "ttnn.rms_norm_pre_all_gather": ("RMS", "PRE", ["input_tensor"]),
    "ttnn.layer_norm_pre_all_gather": ("LN", "PRE", ["input_tensor"]),
    "ttnn.rms_norm_post_all_gather": ("RMS", "POST", ["input_tensor", "stats"]),
    "ttnn.layer_norm_post_all_gather": ("LN", "POST", ["input_tensor", "stats"]),
    "ttnn.experimental.dit_rms_norm_unary_fused": (
        "RMS",
        "NONE",
        ["input_tensor", "epsilon", "weight", "bias", "residual_input_tensor"],
    ),
}
GN_OPS = {"ttnn.group_norm": ["input_tensor"]}
SOFTMAX_OPS = {
    "ttnn.softmax": ["input_tensor", "dim"],
    "ttnn.softmax_in_place": ["input_tensor", "dim"],
    "ttnn.scale_mask_softmax": ["input_tensor", "scale", "mask"],
    "ttnn.scale_mask_softmax_in_place": ["input_tensor", "scale", "mask"],
    "ttnn.scale_causal_mask_hw_dims_softmax_in_place": ["input_tensor", "scale", "mask"],
}
DIT_FUSED_OPS = {
    "ttnn.experimental.dit_fused_distributed_rmsnorm": "RMS",
    "ttnn.experimental.dit_fused_distributed_layernorm": "LN",
}
DIT_PRE_POST_OPS = {
    "ttnn.experimental.dit_layernorm_pre_allgather": ("PRE", ["input_tensor", "recip_tensor"]),
    "ttnn.experimental.dit_layernorm_pre_all_gather": ("PRE", ["input_tensor", "recip_tensor"]),
    "ttnn.experimental.dit_layernorm_post_allgather": ("POST", ["input_tensor", "stats"]),
    "ttnn.experimental.dit_layernorm_post_all_gather": ("POST", ["input_tensor", "stats"]),
}
DIT_GN_OPS = {
    "ttnn.experimental.dit_fused_distributed_groupnorm": [
        "input_tensor",
        "num_groups",
        "epsilon",
        "cluster_axis",
        "mesh_device",
        "multi_device_global_semaphore",
    ],
}
# allocation-only helper (dit_fused_distributed_groupnorm.cpp:66-90: gn_make_sizing + create_device_tensor)
DIT_GN_STATS_OPS = {
    "ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer": [
        "input_tensor",
        "num_groups",
        "cluster_axis",
        "mesh_device",
    ],
}
FUSED_RMS_OPS = {
    "ttnn.fused_rms_minimal": ["input_tensor", "program_config", "cluster_axis", "mesh_device", "global_semaphore"],
}
HOST_ONLY_OPS = [
    "ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer",
    "ttnn.create_group_norm_weight_bias_rm",
    "ttnn.operations.normalization.create_group_norm_weight_bias_rm",
    "ttnn.dram_group_norm_virtual_columns",
    "ttnn.operations.normalization.dram_group_norm_virtual_columns",
    "ttnn.create_group_norm_input_mask",
    "ttnn.create_group_norm_input_negative_mask",
    "ttnn.determine_expected_group_norm_dram_grid_size",
    "ttnn.operations.normalization.determine_expected_group_norm_dram_grid_size",
    "ttnn.create_layer_norm_reciprocals",
]

OPS = sorted(
    list(LN_OPS)
    + list(GN_OPS)
    + list(SOFTMAX_OPS)
    + list(DIT_FUSED_OPS)
    + list(DIT_PRE_POST_OPS)
    + list(FUSED_RMS_OPS)
    + list(DIT_GN_OPS)
    + HOST_ONLY_OPS
)


class _Unresolved(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# record helpers
# ---------------------------------------------------------------------------------------------
def _has_expr(x):
    if isinstance(x, dict):
        if x.get("k") == "expr":
            return True
        return any(_has_expr(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return any(_has_expr(v) for v in x)
    return False


def _names(rec):
    op = rec["op"]
    for table in (GN_OPS, SOFTMAX_OPS):
        if op in table:
            return table[op]
    if op in LN_OPS:
        return LN_OPS[op][2]
    if op in DIT_PRE_POST_OPS:
        return DIT_PRE_POST_OPS[op][1]
    if op in DIT_FUSED_OPS:
        return ["input_tensor", "cluster_axis", "mesh_device", "multi_device_global_semaphore"]
    if op in FUSED_RMS_OPS:
        return FUSED_RMS_OPS[op]
    if op in DIT_GN_OPS:
        return DIT_GN_OPS[op]
    if op in DIT_GN_STATS_OPS:
        return DIT_GN_STATS_OPS[op]
    return []


def _get(rec, name):
    names = _names(rec)
    args = rec.get("args") or []
    if name in names and names.index(name) < len(args):
        return args[names.index(name)]
    return (rec.get("kwargs") or {}).get(name)


def _set(rec, name, val):
    names = _names(rec)
    args = rec.get("args") or []
    if name in names and names.index(name) < len(args):
        args[names.index(name)] = val
    else:
        rec.setdefault("kwargs", {})[name] = val


def _lit(v, default=None):
    if v is None:
        return default
    if isinstance(v, dict):
        if v.get("k") in ("lit", "dtype", "layout"):
            return v.get("v", default)
        if v.get("k") == "expr":
            raise _Unresolved(v.get("v"))
        return v
    return v


def _is_t(v):
    return isinstance(v, dict) and v.get("k") == "t"


def _cfg(v):
    if isinstance(v, dict) and v.get("k") == "cfg":
        return v.get("kind"), v.get("fields") or {}
    return None, {}


def _pad(n, m=TILE):
    return ((n + m - 1) // m) * m


def _tsize(dtype):
    return TILE_BYTES.get(dtype or "BFLOAT16", 2048)


def _mem(t):
    return (t or {}).get("mem") or {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}


def _sharded(t):
    return _mem(t).get("layout", "INTERLEAVED") != "INTERLEAVED"


def _grid_list(grid):
    """Accept [[x0,y0,x1,y1],...] or the "WxH" shorthand some extractions use (grid from (0,0))."""
    if isinstance(grid, str):
        try:
            w, h = (int(v) for v in grid.lower().split("x"))
        except ValueError:
            raise _Unresolved(f"grid {grid!r}")
        return [[0, 0, w - 1, h - 1]]
    return grid


def _grid_cores(grid):
    cores = set()
    for x0, y0, x1, y1 in _grid_list(grid):
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                cores.add((x, y))
    return cores


def _bbox(grid):
    grid = _grid_list(grid)
    xs0 = min(r[0] for r in grid)
    ys0 = min(r[1] for r in grid)
    xs1 = max(r[2] for r in grid)
    ys1 = max(r[3] for r in grid)
    return xs0, ys0, xs1, ys1


def _affine_kind(t):
    if t is None:
        return None
    return "RM" if t.get("layout") == "ROW_MAJOR" else "TILE"


def _rows_padded(shape):
    """Physical row count of a TILE tensor (product of leading dims * padded H)."""
    if len(shape) == 1:
        return TILE
    return math.prod(shape[:-2]) * _pad(shape[-2])


def _note(rec, msg):
    rec["notes"] = (rec.get("notes") or "") + " | " + msg


def _cfg_fp32(ckc, default):
    kind, fields = _cfg(ckc)
    if kind is None:
        return default
    return bool(_lit(fields.get("fp32_dest_acc_en"), False))


def _cfg_field(ckc, name, default):
    kind, fields = _cfg(ckc)
    if kind is None or name not in fields:
        return default
    return _lit(fields.get(name), default)


def _debfp_tensors(x, changed, to="BFLOAT16"):
    """Replace every bfp dtype in tensors / dtype args by `to` (Quasar has no block float)."""
    if isinstance(x, dict):
        if x.get("k") == "t" and x.get("dtype") in BFP:
            x["dtype"] = to
            changed.append(True)
        if x.get("k") == "dtype" and x.get("v") in BFP:
            x["v"] = to
            changed.append(True)
        for v in x.values():
            _debfp_tensors(v, changed, to)
    elif isinstance(x, list):
        for v in x:
            _debfp_tensors(v, changed, to)


def _mx_accepting_slots(rec):
    """(tensor/dtype values) that may carry MXFP8 on Quasar; every other bfp value becomes BFLOAT16.

    Only LayerNormDeviceOperation accepts MX, and only for the input and the output dtype
    (layernorm_device_operation.cpp:97-110: "the kernels see MX only at the input and ... at the pack").
    Residual / gamma / beta / stats / masks are not MX-capable. group_norm (groupnorm_device_operation.cpp:185),
    softmax (softmax_device_operation.cpp:180-186), the interleaved distributed norms and the DiT ops accept
    only BF16 / BF8_B / FP32, so they get BFLOAT16.
    """
    op = rec["op"]
    if op not in LN_OPS:
        return []
    try:
        key = _ln_key(rec)
    except Exception:
        return []
    if not (key[0] in ("LayerNormShardedProgramFactory", "LayerNormMultiCoreProgramFactory")):
        return []
    out = []
    a = _get(rec, "input_tensor")
    if _is_t(a) and a.get("layout") == "TILE":
        out.append(a)
        if LN_OPS[op][1] != "PRE":
            d = _get(rec, "dtype")
            if isinstance(d, dict):
                out.append(d)
            out += [o for o in (rec.get("outs") or []) if _is_t(o)]
    return out


def _convert_dtypes(rec, mode):
    """mode 'mx': MX-capable slots -> MXFP8_E4M3, rest -> BFLOAT16; mode 'bf16': all bfp -> BFLOAT16."""
    changed = []
    if mode == "mx":
        slots = _mx_accepting_slots(rec)
        if not any((s.get("dtype") if s.get("k") == "t" else s.get("v")) in BFP for s in slots):
            return []
        for s in slots:
            _debfp_tensors(s, changed, MX)
    for part in ("args", "kwargs", "outs"):
        _debfp_tensors(rec.get(part), changed, "BFLOAT16")
    return changed


def _shrink_w(w, limit=256):
    """Smaller width keeping the non-tile-aligned remainder (col mask / MASK_PADDED paths)."""
    if w <= limit:
        return w
    r = w % TILE
    return limit - TILE + (r if r else TILE)


def _resize_affine(t, old_w, new_w):
    """gamma / beta: TILE [...,W] or ROW_MAJOR [...,Kt,32]."""
    if t is None:
        return
    s = list(t["shape"])
    if t.get("layout") == "ROW_MAJOR" and s[-1] == TILE:
        s[-2] = _pad(new_w) // TILE
    else:
        s[-1] = new_w + (s[-1] - old_w if s[-1] >= old_w else 0)
    t["shape"] = s


def _shape_rows(shape, rows):
    """Keep rank; leading dims -> 1; H -> rows."""
    if len(shape) == 1:
        return list(shape)
    return [1] * (len(shape) - 2) + [rows, shape[-1]]


# =============================================================================================
# LayerNorm / RMSNorm family  (LayerNormDeviceOperation + interleaved distributed device ops)
# =============================================================================================
def _ln_parse(rec):
    norm, stage, _ = LN_OPS[rec["op"]]
    op = rec["op"]
    a = _get(rec, "input_tensor")
    if not _is_t(a):
        raise _Unresolved("input")
    w = _get(rec, "weight")
    b = _get(rec, "bias")
    res = _get(rec, "residual_input_tensor")
    w = w if _is_t(w) else None
    b = b if _is_t(b) else None
    res = res if _is_t(res) else None
    pc = _get(rec, "program_config")
    pc_kind, pc_f = _cfg(pc)
    ckc = _get(rec, "compute_kernel_config")
    activation = _get(rec, "activation")
    activation = _lit(activation) if activation is not None else None
    if isinstance(activation, dict):
        activation = str(activation.get("v", activation))
    fp32_in = a.get("dtype") == "FLOAT32"
    rm_affine = _affine_kind(w) == "RM" or _affine_kind(b) == "RM"

    sharded_pc = pc_kind == "LayerNormShardedMultiCoreProgramConfig"
    in_sharded = _sharded(a)
    if pc_kind is None and in_sharded:
        # create_layernorm_program_config (layernorm_common.cpp:11) derives a sharded config from the shard
        sharded_pc = stage == "NONE"
    subblock_w = int(_lit(pc_f.get("subblock_w"), 1)) if sharded_pc else 1

    # default compute kernel config (layernorm.cpp:15 / rmsnorm.cpp:61-74 / *_all_gather.cpp)
    if op == "ttnn.experimental.dit_rms_norm_unary_fused":
        fp32_default = fp32_in
    elif stage != "NONE":
        fp32_default = False
    elif norm == "RMS":
        fp32_default = not (rm_affine or (sharded_pc and subblock_w > 4))
    else:
        fp32_default = True
    fp32 = _cfg_fp32(ckc, fp32_default)
    legacy = bool(_lit(pc_f.get("legacy_reduction"), False))
    welford = bool(_lit(pc_f.get("use_welford"), False))
    return dict(
        norm=norm,
        stage=stage,
        a=a,
        w=w,
        b=b,
        res=res,
        pc_kind=pc_kind,
        pc_f=pc_f,
        sharded_pc=sharded_pc,
        in_sharded=in_sharded,
        fp32=fp32,
        f32red=fp32 and not legacy,
        legacy=legacy,
        welford=welford,
        fp32_in=fp32_in,
        rm_affine=rm_affine,
        activation=activation,
        subblock_w=subblock_w,
    )


def _ln_large_tensor(p, rec):
    """LayerNormMultiCoreProgramFactory::select_plan (layernorm_op_multi_core.cpp:191-357), TILE_REDUCTION."""
    a = p["a"]
    rms = p["norm"] == "RMS"
    input_rm = a.get("layout") == "ROW_MAJOR"
    if p["rm_affine"] and not input_rm:
        return False  # large_tensor_kernel_allowed == false
    block = 4 if p["fp32"] else 8
    wt = _pad(a["shape"][-1]) // TILE
    wbt = _pad(wt, block)
    in_ts = _tsize(a.get("dtype"))
    out_dt = _lit(_get(rec, "dtype"), None) or a.get("dtype")
    out_ts = _tsize(out_dt)
    inter = 4096 if p["fp32"] else 2048
    res = p["res"] is not None
    input_tiles = 2 * block if (res and not input_rm) else wbt
    output_tiles = wbt if input_rm else 2 * block
    total = input_tiles * in_ts + output_tiles * out_ts
    total += (2 * block * _tsize(p["res"].get("dtype"))) if res else 0
    total += wbt * inter if ((not rms) or res) else 0  # centred
    total += wbt * inter  # squared
    total += wbt * _tsize(p["w"].get("dtype")) if p["w"] else 0
    total += wbt * _tsize(p["b"].get("dtype")) if p["b"] else 0
    total += wbt * inter if (res and not rms) else 0
    total += 2 * block * inter if (p["w"] or p["b"]) else 0
    total += 8 * inter + (0 if rms else 2 * inter) + 2 * 2048 + 2 * 2048 + 2 * inter
    total += 2 * block * (in_ts + out_ts) if input_rm else 0
    return not (total < QUASAR_USABLE_PROGRAM_L1)


def _ln_sharded_props(M, K, bh, ncores, gs, row_wise, cw, rect):
    """GridParams::compute + WorkerDistribution::compute (sharded_layernorm_factory_helpers.cpp:180-240)."""
    mcast_1d = M == bh * TILE
    num_blocks = ncores if mcast_1d else (gs[0] if row_wise else gs[1])
    two_stage = (
        rect
        and mcast_1d
        and (
            (row_wise and gs[0] > 1 and gs[0] <= cw[0] and gs[1] > 1) or (not row_wise and gs[0] > 1 and gs[1] == cw[1])
        )
    )
    rpw = -(-bh // num_blocks)
    if two_stage:
        rpw = -(-bh // (gs[0] if row_wise else gs[1]))
    a2a = -(-bh // rpw)
    if two_stage:
        a2a *= gs[1] if row_wise else gs[0]
    return dict(use_mcast=num_blocks > 1, two_stage=two_stage, has_non_a2a=(num_blocks - a2a) > 0)


def _ln_sharded_geom(p, rec):
    a = p["a"]
    shape = a["shape"]
    M = _rows_padded(shape)
    K = _pad(shape[-1])
    f = p["pc_f"]
    if p["in_sharded"]:
        sh = _mem(a)["shard"]
        grid = sh["grid"]
        x0, y0, x1, y1 = _bbox(grid)
        gs = (x1 - x0 + 1, y1 - y0 + 1)
        ncores = len(_grid_cores(grid))
        rect = ncores == gs[0] * gs[1]
        row_wise = sh.get("orientation", "ROW_MAJOR") == "ROW_MAJOR"
        bh = int(_lit(f.get("block_h"), sh["shape"][0] // TILE)) if f else sh["shape"][0] // TILE
        cw = _lit(f.get("compute_with_storage_grid_size"), list(gs)) if f else list(gs)
        cw = (cw["x"], cw["y"]) if isinstance(cw, dict) else tuple(cw)
    else:
        bh = int(_lit(f.get("block_h"), 1))
        bw = int(_lit(f.get("block_w"), 1))
        gs = (max(1, K // (bw * TILE)), max(1, M // (bh * TILE)))
        ncores, rect, row_wise, cw = gs[0] * gs[1], True, True, gs
    props = _ln_sharded_props(M, K, bh, ncores, gs, row_wise, cw, rect)
    out_mem = _get(rec, "memory_config")
    out_mem = out_mem if isinstance(out_mem, dict) and out_mem.get("k") == "mem" else None
    if out_mem is None:
        interleaved_out = not p["in_sharded"]
        same = True
    else:
        interleaved_out = out_mem.get("layout", "INTERLEAVED") == "INTERLEAVED"
        same = out_mem.get("shard") is None or out_mem.get("shard") == _mem(a).get("shard")
    skip_wb = interleaved_out or same
    return dict(
        props, row_wise=row_wise, interleaved_out=interleaved_out, writes_back=p["stage"] == "POST" and not skip_wb
    )


def _ln_key(rec):
    """Only properties that change factory / kernel source / define / gating CT arg (see norm.md)."""
    p = _ln_parse(rec)
    a = p["a"]
    g_kind, b_kind = _affine_kind(p["w"]), _affine_kind(p["b"])
    has_res = p["res"] is not None
    if p["stage"] != "NONE" and not p["in_sharded"]:
        use_2d = bool(_lit(_get(rec, "use_2d_core_grid"), False))
        if p["stage"] == "PRE":
            if use_2d:
                fac = "LayerNormPreAllGather2DProgramFactory"
            elif p["pc_kind"] == "LayerNormDefaultProgramConfig" and p["welford"]:
                fac = "LayerNormPreAllGatherWelfordProgramFactory"
            else:
                fac = "LayerNormPreAllGatherProgramFactory"
            return (fac, p["norm"], has_res, p["fp32"])
        fac = (
            "LayerNormPostAllGatherWelfordProgramFactory"
            if (p["pc_kind"] == "LayerNormDefaultProgramConfig" and p["welford"])
            else "LayerNormPostAllGatherProgramFactory"
        )
        return (fac, p["norm"], g_kind, b_kind, p["fp32"], p["f32red"])
    if p["in_sharded"] or p["sharded_pc"]:
        g = _ln_sharded_geom(p, rec)
        do_col_mask = a["shape"][-1] % TILE != 0 and not p["welford"] and p["stage"] != "POST"
        return (
            "LayerNormShardedProgramFactory",
            p["norm"],  # RMSNORM
            p["stage"],  # pre/post/plain kernel sources
            has_res,  # FUSE_PRE_ADD
            g_kind,  # FUSE_GAMMA; RM -> writer_unary_sharded_ln_rm_gb.cpp
            b_kind,  # FUSE_BETA
            bool(p["w"] and p["w"].get("dtype") == "FLOAT32"),  # gamma_is_float32 CT
            not p["in_sharded"],  # in0_interleaved CT
            g["interleaved_out"],  # out_interleaved CT / OUT_SELF_LOOP
            g["row_wise"],  # row_major CT
            g["use_mcast"],  # receiver kernel instance exists
            g["two_stage"],  # TWO_STAGE_REDUCE
            g["has_non_a2a"],  # second kernel instance without IS_ALLGATHER_WORKER
            do_col_mask,  # DO_COL_MASK
            g["writes_back"],  # SKIP_WRITE_BACK absent
            p["welford"],  # USE_WELFORD / layernorm_sharded_welford.cpp
            p["fp32"],  # float32_dtype CT + DST_ACCUM_MODE
            p["activation"],  # ACTIVATION defines
        )
    return (
        "LayerNormMultiCoreProgramFactory",
        p["norm"],
        has_res,
        g_kind,
        b_kind,
        a.get("layout") == "ROW_MAJOR",  # TILIZE_IN / UNTILIZE_OUT
        _ln_large_tensor(p, rec),  # *_large_tensor.cpp
        p["welford"],
        p["fp32"],  # fp32_dest_acc_en CT (FLOAT32_DTYPE constexpr)
        p["f32red"],  # float32_reduction CT (FLOAT32_REDUCTION constexpr)
        p["activation"],
    )


def _ln_quasar_blockers(rec, key):
    out = []
    fac = key[0]
    if fac.startswith("LayerNormPreAllGather") or fac.startswith("LayerNormPostAllGather"):
        out.append(
            "QUASAR: interleaved distributed norm factories TT_FATAL in gen1_compute_config "
            "(layernorm_distributed_metal2_helpers.hpp:71)"
        )
    p = _ln_parse(rec)
    if p["welford"]:
        out.append("QUASAR: use_welford=True TT_FATALs (layernorm_device_operation.cpp:398)")
    if rec["op"] == "ttnn.rms_norm" and p["a"].get("layout") == "ROW_MAJOR":
        out.append("rms_norm rejects ROW_MAJOR input (rmsnorm.cpp)")
    return out


def _ln_resize_side(rec, p, a, old_w, new_w):
    if p["res"] is not None:
        r = _get(rec, "residual_input_tensor")
        r["shape"] = list(a["shape"])
        r["mem"] = copy.deepcopy(a["mem"])
    _resize_affine(_get(rec, "weight") if p["w"] else None, old_w, new_w)
    _resize_affine(_get(rec, "bias") if p["b"] else None, old_w, new_w)
    st = _get(rec, "stats")
    if _is_t(st):
        st["shape"] = list(a["shape"][:-1]) + [st["shape"][-1]]
        if _sharded(st):
            st["mem"]["shard"] = {
                "grid": [[0, 0, 0, 0]],
                "shape": [TILE, _pad(st["shape"][-1])],
                "orientation": "ROW_MAJOR",
            }
    for o in rec.get("outs") or []:
        if _is_t(o):
            o["shape"] = list(a["shape"][:-1]) + ([o["shape"][-1]] if p["stage"] == "PRE" else [new_w])


def _min_large_w(rec, key, old_w):
    """Smallest width (same remainder mod TILE) that still selects the *_large_tensor kernels: the large-tensor
    plan is a monotone L1-footprint threshold on W (_ln_large_tensor), so binary-search the tile count."""
    rem = old_w % TILE

    def width(wt):
        return wt * TILE - ((TILE - rem) if rem else 0)

    def keeps(wt):
        cand = copy.deepcopy(rec)
        p = _ln_parse(cand)
        a = _get(cand, "input_tensor")
        a["shape"][-1] = width(wt)
        _ln_resize_side(cand, p, a, old_w, width(wt))
        try:
            return _ln_key(cand) == key
        except (_Unresolved, KeyError, TypeError, ValueError, ZeroDivisionError):
            return False

    lo, hi = 1, _pad(old_w) // TILE  # hi keeps the key by construction
    while lo < hi:
        mid = (lo + hi) // 2
        if keeps(mid):
            hi = mid
        else:
            lo = mid + 1
    return width(hi)


def _ln_shrink(rec):
    p = _ln_parse(rec)
    key = _ln_key(rec)
    fac = key[0]
    if fac == "LayerNormShardedProgramFactory":
        return _ln_shrink_sharded(rec, p, key)
    a = _get(rec, "input_tensor")
    old_w = a["shape"][-1]
    large = key[6] if fac == "LayerNormMultiCoreProgramFactory" else False
    use_2d = bool(_lit(_get(rec, "use_2d_core_grid"), False))
    rows = _rows_padded(a["shape"])
    if use_2d:
        new_w, new_h = (64 if old_w >= 64 else old_w), TILE
    else:
        new_w = _min_large_w(rec, key, old_w) if large else _shrink_w(old_w)
        # large-tensor rows are tens of thousands of elements wide: one tile-row (1 core) keeps it < ~1M elements
        new_h = (TILE if large else 64) if rows > TILE else a["shape"][-2]
    a["shape"] = _shape_rows(a["shape"], new_h)
    a["shape"][-1] = new_w
    _ln_resize_side(rec, p, a, old_w, new_w)
    return rec


def _ln_shrink_sharded(rec, p, key):
    """Search rectangular grids (fewest cores first) x block_h for the same key; width split 1-D."""
    a0 = _get(rec, "input_tensor")
    old_w = a0["shape"][-1]
    rem = old_w % TILE
    bw = max(1, p["subblock_w"])
    orient = _mem(a0)["shard"].get("orientation", "ROW_MAJOR") if p["in_sharded"] else "ROW_MAJOR"
    for gx, gy in _SMALL_GRIDS:
        for bh in (1, 2, 3, 4, 6, 8):
            cand = copy.deepcopy(rec)
            a = _get(cand, "input_tensor")
            n = gx * gy
            if p["in_sharded"]:
                kt, mt = n * bw, bh  # 1-D width split (mcast_1d), M == block_h
            else:
                kt, mt = gx * bw, gy * bh  # interleaved input: block grid (K/bw) x (M/bh)
            new_w = kt * TILE - ((TILE - rem) if rem else 0)
            old_h = a["shape"][-2] if len(a["shape"]) > 1 else TILE
            new_h = old_h if (mt == 1 and old_h <= TILE) else mt * TILE
            a["shape"] = _shape_rows(a["shape"], new_h)
            a["shape"][-1] = new_w
            if p["in_sharded"]:
                a["mem"] = dict(copy.deepcopy(_mem(a)), layout="WIDTH_SHARDED")
                a["mem"]["shard"] = {
                    "grid": [[0, 0, gx - 1, gy - 1]],
                    "shape": [mt * TILE, bw * TILE],
                    "orientation": orient,
                }
            pc = _get(cand, "program_config")
            if isinstance(pc, dict) and pc.get("k") == "cfg":
                f = pc.setdefault("fields", {})
                f.update(compute_with_storage_grid_size=[gx, gy], block_h=bh, block_w=bw, subblock_w=bw)
            om = _get(cand, "memory_config")
            if isinstance(om, dict) and om.get("k") == "mem" and om.get("layout", "INTERLEAVED") != "INTERLEAVED":
                om["layout"] = a["mem"]["layout"]
                if not key[14]:  # no write-back: output shard == input shard
                    om["shard"] = copy.deepcopy(a["mem"]["shard"])
                else:  # resharded output (post-all-gather write-back)
                    og = [[0, 0, 0, 0]] if n > 1 else [[1, 0, 1, 0]]
                    om["shard"] = {"grid": og, "shape": [mt * TILE, kt * TILE], "orientation": "ROW_MAJOR"}
            _ln_resize_side(cand, p, a, old_w, new_w)
            for o in cand.get("outs") or []:
                if _is_t(o) and _sharded(o):
                    o["mem"] = (
                        copy.deepcopy({k: v for k, v in om.items() if k != "k"})
                        if isinstance(om, dict)
                        else copy.deepcopy(a["mem"])
                    )
            try:
                if _ln_key(cand) == key:
                    return cand
            except (_Unresolved, KeyError, TypeError, ValueError, ZeroDivisionError):
                continue
    _note(rec, "shrink: no <=8x4 sharded layout keeps the key; unchanged")
    return rec


# =============================================================================================
# GroupNorm
# =============================================================================================
def _num_virtual_cols(gx, g, c):
    nvc = min(gx, g)
    while nvc > 0 and ((c // nvc) % TILE != 0 or g % nvc != 0):
        nvc -= 1
    return nvc


def _find_dram_grid(max_x, max_y, c, g, nhw, nb):
    ht = nb * (-(-(-(-nhw // nb)) // TILE))
    fallback = None
    for gx in range(max_x, 0, -1):
        nvc = _num_virtual_cols(gx, g, c)
        if nvc == 0:
            continue
        rpy = gx // nvc
        if rpy == 0:
            continue
        for gy in range(min(ht // rpy, max_y), 0, -1):
            nvr = rpy * gy
            if ht % nvr:
                continue
            if nvr >= nb and nvr % nb:
                continue
            if gx % nvc == 0:
                return (gx, gy)
            if fallback is None:
                fallback = (gx, gy)
            break
    return fallback


def _max_tile_span(w, gsize):
    pos, best = 0, 0
    while pos < w:
        end = pos + gsize
        best = max(best, (end - 1) // TILE - pos // TILE + 1)
        pos = end
    return best


def _core_grid_val(v):
    if v is None:
        return None
    kind, f = _cfg(v)
    if kind is not None:
        return (int(f["x"]), int(f["y"]))
    v = _lit(v)
    if v is None:
        return None
    if isinstance(v, str):  # unevaluated helper call recorded as a string literal (tt_dit dram_group_norm_core_grid)
        raise _Unresolved("core_grid")
    if isinstance(v, dict):
        return (int(v["x"]), int(v["y"]))
    return (int(v[0]), int(v[1]))


def _core_grid_encode(old, xy):
    if isinstance(old, dict) and old.get("k") == "cfg":
        return {"k": "cfg", "kind": old.get("kind", "CoreGrid"), "fields": {"x": xy[0], "y": xy[1]}}
    if isinstance(old, dict) and old.get("k") == "lit" and isinstance(old.get("v"), dict):
        return {"k": "lit", "v": {"x": xy[0], "y": xy[1]}}
    if isinstance(old, dict) and old.get("k") == "lit":
        return {"k": "lit", "v": [xy[0], xy[1]]}
    return {"k": "cfg", "kind": "CoreGrid", "fields": {"x": xy[0], "y": xy[1]}}


def _gn_parse(rec):
    a = _get(rec, "input_tensor")
    if not _is_t(a):
        raise _Unresolved("input")
    s = a["shape"]
    if len(s) != 4:
        raise _Unresolved("group_norm needs rank 4")
    G = int(_lit(_get(rec, "num_groups")))
    welford = bool(_lit(_get(rec, "use_welford"), False))
    if welford and s[2] % TILE:
        welford = False  # groupnorm.cpp:336-348
    in_layout = a.get("layout", "TILE")
    out_layout = _lit(_get(rec, "output_layout"), None) or in_layout
    w = _get(rec, "weight")
    b = _get(rec, "bias")
    mask = _get(rec, "input_mask")
    neg = _get(rec, "negative_mask")
    fp32 = _cfg_fp32(_get(rec, "compute_kernel_config"), welford or a.get("dtype") == "FLOAT32")
    return dict(
        a=a,
        N=s[0],
        s1=s[1],
        HW=s[2],
        C=s[3],
        G=G,
        welford=welford,
        tilize_in=in_layout == "ROW_MAJOR",
        untilize_out=out_layout == "ROW_MAJOR",
        gamma=_affine_kind(w) if _is_t(w) else None,
        beta=_affine_kind(b) if _is_t(b) else None,
        mask=_is_t(mask),
        neg=_is_t(neg),
        pad=(s[2] % TILE != 0) and not welford,
        fp32=fp32,
        fp32_in=a.get("dtype") == "FLOAT32",
        core_grid=_core_grid_val(_get(rec, "core_grid")),
    )


def _gn_sharded_geom(N, HWp, C, G, pM, pN, layout, orient, gx, gy):
    """Returns (batch_split, group_split) or None when the sharded factory would TT_FATAL."""
    H = HWp * N
    W = C
    if pM % TILE or H % pM or W % pN or W % G:
        return None
    if pN % (W // G):
        return None
    ncr = H // pM
    cpb = 1 if N > ncr else ncr // N
    ncc = W // pN
    cpg = 1 if G > ncc else ncc // G
    if N >= ncr and N % ncr:
        return None
    if N < ncr and ncr % N:
        return None
    if G >= ncc and G % ncc:
        return None
    if G < ncc and ncc % G:
        return None
    gpc = G // ncc if G > ncc else 1
    bpc = N // ncr if N > ncr else 1
    if pN != W:
        if orient == "COL_MAJOR":
            if pN * gy != W or pM * gx != H:
                return None
        else:
            if pN * gx != W or pM * gy != H:
                return None
        if orient == "ROW_MAJOR" and bpc == 1 and gy % N:
            return None
        if orient == "COL_MAJOR" and gpc == 1 and gx % N:
            return None
    elif bpc == 1 and (gx * gy) % N:
        return None
    if orient == "ROW_MAJOR" and gpc == 1 and gx % G:
        return None
    if orient == "COL_MAJOR" and gpc == 1 and gy % G:
        return None
    if pM % bpc:
        return None
    if layout == "HEIGHT_SHARDED" and pN != W:
        return None
    if layout == "BLOCK_SHARDED" and pN == W and gx * gy > 1:
        pass
    return cpb > 1, cpg > 1


def _gn_key(rec):
    p = _gn_parse(rec)
    a = p["a"]
    common = (
        p["tilize_in"],  # TILIZE_IN
        p["untilize_out"],  # UNTILIZE_OUT
        p["gamma"] is not None,  # FUSE_GAMMA
        p["beta"] is not None,  # FUSE_BETA
        p["mask"],  # MASK_SYNTHESIZE when absent
        p["pad"],  # PAD_CORRECTION define / has_row_mask CT
        p["welford"],  # welford kernel sources
        p["fp32"],  # DST_ACCUM_MODE
        p["fp32"] or p["fp32_in"],  # enable_fp32_reconfig CT (groupnorm_needs_fp32_reconfig)
    )
    if _sharded(a):
        sh = _mem(a)["shard"]
        x0, y0, x1, y1 = _bbox(sh["grid"])
        gx, gy = x1 - x0 + 1, y1 - y0 + 1
        pM, pN = sh["shape"]
        geom = _gn_sharded_geom(
            p["N"],
            p["s1"] * _pad(p["HW"]),
            _pad(p["C"]) if not p["tilize_in"] else p["C"],
            p["G"],
            pM,
            pN,
            _mem(a)["layout"],
            sh.get("orientation", "ROW_MAJOR"),
            gx,
            gy,
        )
        use_mcast = "INVALID" if geom is None else (geom[0] or geom[1])
        return (
            "GroupNormShardedProgramFactory",
            pN % TILE != 0,  # READER_REPACK
            p["neg"],  # FUSE_NEGATIVE_MASK
            use_mcast,  # receiver kernels exist; else COMPUTE_OWNS_EX_PARTIAL (non-welford)
        ) + common
    grid = p["core_grid"]
    if grid is None:
        nhw = p["N"] * p["s1"] * _pad(p["HW"])
        grid = _find_dram_grid(QUASAR_GRID[0], QUASAR_GRID[1], _pad(p["C"]), p["G"], nhw, p["N"])
        if grid is None:
            return ("GroupNorm_NO_VALID_DRAM_GRID",) + common
    nvc = _num_virtual_cols(grid[0], p["G"], _pad(p["C"]))
    nvr = (grid[0] // nvc) * grid[1] if nvc else 0
    fac = "GroupNormNoMcastProgramFactory" if p["N"] >= nvr else "GroupNormMcastProgramFactory"
    return (fac,) + common


def _gn_group_candidates(G, gsize):
    out = []
    g = 1
    while g <= G:
        if (g * gsize) % TILE == 0 and G % g == 0:
            out.append(g)
        g += 1
    return out or [G]


_SMALL_GRIDS = sorted(
    [(x, y) for x in range(1, QUASAR_GRID[0] + 1) for y in range(1, QUASAR_GRID[1] + 1)],
    key=lambda g: (g[0] * g[1], g[1], g[0]),
)


def _gn_shrink(rec):
    p = _gn_parse(rec)
    key = _gn_key(rec)
    a = _get(rec, "input_tensor")
    gsize = p["C"] // p["G"]
    rm_sharded = p["tilize_in"] and _sharded(a)
    groups = [g for g in _gn_group_candidates(p["G"], gsize)] if not rm_sharded else [p["G"]]
    r = p["HW"] % TILE
    hws = [TILE * j + r for j in range(0, 4) if TILE * j + r > 0] if r else [TILE * j for j in range(1, 5)]
    if p["HW"] not in hws:
        hws.append(p["HW"])
    batches = sorted({1, 2, 4, p["N"]} - {n for n in (2, 4) if n > p["N"]})
    # shard layout / orientation only steer host-side mcast-group building, not kernels -> may change
    layouts = [_mem(a)["layout"]] + [l for l in ("HEIGHT_SHARDED", "BLOCK_SHARDED") if l != _mem(a)["layout"]]
    layouts = layouts if _sharded(a) else [None]
    best = None
    for grid in _SMALL_GRIDS:
        ncores = grid[0] * grid[1]
        if best is not None and ncores > best[0]:
            break
        for G in groups:
            C = G * gsize
            for N in batches:
                for HW, layout in [(h, l) for h in hws for l in layouts]:
                    cand = _gn_build(rec, p, grid, G, C, N, HW, layout)
                    if cand is None:
                        continue
                    try:
                        if _gn_key(cand) != key:
                            continue
                    except (_Unresolved, KeyError, ZeroDivisionError, TypeError):
                        continue
                    vol = N * HW * C
                    if best is None or (ncores, vol) < (best[0], best[1]):
                        best = (ncores, vol, cand)
    if best is None:
        _note(rec, "shrink: cannot fit 8x4 with identical group_norm kernel key; unchanged")
        return rec
    return best[2]


def _gn_build(rec, p, grid, G, C, N, HW, new_layout=None):
    gx, gy = grid
    new = copy.deepcopy(rec)
    a = _get(new, "input_tensor")
    a["shape"] = [N, 1, HW, C]
    _set(new, "num_groups", {"k": "lit", "v": G})
    HWp = _pad(HW)
    if _sharded(a):
        mem = a["mem"]
        layout = mem["layout"] = new_layout or mem["layout"]
        orient = mem["shard"].get("orientation", "ROW_MAJOR")
        H = N * HWp
        if layout == "HEIGHT_SHARDED":
            n = gx * gy
            if H % n:
                return None
            pM, pN = H // n, C
        else:
            cols, rows = (gx, gy) if orient == "ROW_MAJOR" else (gy, gx)
            if C % cols or H % rows:
                return None
            pM, pN = H // rows, C // cols
            if cols == 1:
                return None
        if _gn_sharded_geom(N, HWp, C, G, pM, pN, layout, orient, gx, gy) is None:
            return None
        mem["shard"] = {"grid": [[0, 0, gx - 1, gy - 1]], "shape": [pM, pN], "orientation": orient}
        ncac = 1 if layout == "HEIGHT_SHARDED" else (gx if orient == "ROW_MAJOR" else gy)
        if _get(new, "core_grid") is not None:
            _set(new, "core_grid", _core_grid_encode(_get(new, "core_grid"), (gx, gy)))
    else:
        nvc = _num_virtual_cols(gx, G, C)
        if nvc == 0 or gx // nvc == 0:
            return None
        nvr = (gx // nvc) * gy
        ht = N * HWp // TILE
        if not (ht >= nvr and ht % nvr == 0 and (nvr < N or nvr % N == 0)):
            return None
        _set(new, "core_grid", _core_grid_encode(_get(new, "core_grid"), (gx, gy)))
        ncac = nvc
        if (_get(new, "num_out_blocks") is not None) and _lit(_get(new, "num_out_blocks")) not in (None, -1):
            _set(new, "num_out_blocks", {"k": "lit", "v": 1})
    # mask / negative mask: [1, G(*2), 32, span*32]
    for name in ("input_mask", "negative_mask"):
        m = _get(new, name)
        if _is_t(m):
            sets = 2 if (m["shape"][1] == 2 * p["G"]) else 1
            m["shape"] = [1, G * sets, TILE, _max_tile_span(C // max(1, ncac) if ncac else C, gsize_of(C, G)) * TILE]
    for name in ("weight", "bias"):
        t = _get(new, name)
        if _is_t(t):
            if t.get("layout") == "ROW_MAJOR" and t["shape"][-1] == TILE:
                chunk = C // max(1, ncac)
                t["shape"] = [1, 1, max(1, ncac) * _pad(chunk) // TILE, TILE]
            else:
                t["shape"] = list(t["shape"][:-1]) + [C]
    for o in new.get("outs") or []:
        if _is_t(o):
            o["shape"] = [N, 1, HW, C]
            if _sharded(o):
                o["mem"] = copy.deepcopy(a["mem"])
    om = _get(new, "memory_config")
    if isinstance(om, dict) and om.get("k") == "mem" and om.get("shard") is not None and _sharded(a):
        om["shard"] = copy.deepcopy(a["mem"]["shard"])
        om["layout"] = a["mem"]["layout"]
    return new


def gsize_of(C, G):
    return C // G


# =============================================================================================
# Softmax
# =============================================================================================
def _sm_parse(rec):
    op = rec["op"]
    a = _get(rec, "input_tensor")
    if not _is_t(a):
        raise _Unresolved("input")
    rank = len(a["shape"])
    dim = int(_lit(_get(rec, "dim"), -1))
    dim = dim + rank if dim < 0 else dim
    mask = _get(rec, "mask")
    mask = mask if _is_t(mask) else None
    pc_kind, pc_f = _cfg(_get(rec, "program_config"))
    sharded = pc_kind == "SoftmaxShardedMultiCoreProgramConfig" and op != "ttnn.softmax"
    ns_default = op in ("ttnn.softmax", "ttnn.scale_mask_softmax", "ttnn.softmax_in_place")
    ns = bool(_lit(_get(rec, "numeric_stable"), ns_default))
    fp32_in = a.get("dtype") == "FLOAT32"
    ckc = _get(rec, "compute_kernel_config")
    fp32 = _cfg_fp32(ckc, fp32_in if sharded else True)
    exp_approx = bool(_cfg_field(ckc, "math_approx_mode", not fp32_in))
    causal = bool(_lit(_get(rec, "is_causal_mask"), False)) or op == "ttnn.scale_causal_mask_hw_dims_softmax_in_place"
    return dict(
        op=op,
        a=a,
        rank=rank,
        dim=dim,
        mask=mask,
        pc_kind=pc_kind,
        pc_f=pc_f,
        sharded=sharded,
        ns=ns,
        fp32=fp32,
        fp32_in=fp32_in,
        exp_approx=exp_approx,
        causal=causal,
        explicit_ckc=_cfg(ckc)[0] is not None,
    )


def _sm_attention_large(p):
    a = p["a"]
    W = a["shape"][-1]
    wt = _pad(W) // TILE
    blk = 4 if p["fp32"] else 8
    b = max(d for d in range(1, blk + 1) if wt % d == 0) if wt % blk else blk
    if -(-wt // b) > -(-wt // blk):
        b = blk
    nb = -(-wt // b)
    padded = W % TILE != 0
    bulk = p["fp32"] and (p["fp32_in"] or p["explicit_ckc"])
    im = 4096 if bulk else 2048
    in_ts = _tsize(a.get("dtype"))
    mask = p["mask"] is not None
    in0 = nb * b if (p["ns"] and not mask and not padded) else 2 * b
    total = in0 * in_ts + nb * b * im + 2 * b * in_ts + 5 * im
    if p["ns"] and (mask or padded):
        total += nb * b * im
    if mask:
        total += b * (nb + 1) * im + 2048 + nb * b * _tsize(p["mask"].get("dtype"))
    return QUASAR_L1_PER_CORE * 0.9 < total


def _sm_general_small(p, size):
    a = p["a"]
    xt = -(-size // TILE)
    ts = _tsize(a.get("dtype"))
    inter = 4096 if p["fp32"] else 2048
    ms = 2048 if a.get("dtype") == "BFLOAT8_B" else ts
    cb = 2 * xt * ts + 2 * ms + 2 * xt * inter + 3 * inter
    return QUASAR_L1_BASE + cb <= 512 * 1024


def _sm_key(rec):
    p = _sm_parse(rec)
    a = p["a"]
    mask = p["mask"]
    mask_padded = a["shape"][-1] % TILE != 0
    common = (p["ns"], p["fp32"], p["exp_approx"])  # NUMERIC_STABLE, ENABLE_FP32_DEST_ACC, EXP_APPROX
    if p["sharded"]:
        hw = p["op"] == "ttnn.scale_causal_mask_hw_dims_softmax_in_place"
        mask_rm = (mask is not None) and mask.get("layout") == "ROW_MAJOR"
        return (
            "SoftmaxShardedProgramFactoryAttentionOptimized",
            "rm_mask" if mask_rm else ("causal_mask_hw_dims" if hw else "sm"),  # reader source
            mask is not None,  # FUSED_SCALE_MASK
            p["causal"] and mask is not None,  # CAUSAL_MASK
            p["causal"] and (mask is not None) and _sharded(mask) and not hw,  # SHARDED_CAUSAL_MASK
            mask_padded,  # MASK_PADDED_DATA
        ) + common
    attention = p["op"] != "ttnn.softmax" or (p["dim"] == p["rank"] - 1 and p["rank"] <= 4)
    if attention:
        large = _sm_attention_large(p)
        return (
            "SoftmaxProgramFactoryAttentionOptimized",
            large,
            mask is not None,  # FUSED_SCALE_MASK
            p["causal"] and mask is not None,  # CAUSAL_MASK
            mask_padded and not large,  # MASK_PADDED_DATA
        ) + common
    if p["dim"] == p["rank"] - 1:
        fac = (
            "SoftmaxProgramFactoryGeneralWSmall"
            if _sm_general_small(p, a["shape"][-1])
            else "SoftmaxProgramFactoryGeneralWLarge"
        )
    elif p["dim"] == p["rank"] - 2:
        fac = (
            "SoftmaxProgramFactoryGeneralHSmall"
            if _sm_general_small(p, a["shape"][-2])
            else "SoftmaxProgramFactoryGeneralHLarge"
        )
    else:
        fac = "SoftmaxProgramFactoryGeneralCLarge"
    return (fac, p["fp32"])  # FP32_DEST_ACC_EN


def _sm_shrink(rec):
    p = _sm_parse(rec)
    key = _sm_key(rec)
    a = _get(rec, "input_tensor")
    shape = list(a["shape"])
    W = shape[-1]
    fac = key[0]
    if fac == "SoftmaxShardedProgramFactoryAttentionOptimized":
        sh = _mem(a)["shard"]
        n = 2 if len(_grid_cores(sh["grid"])) > 1 else 1
        orient = sh.get("orientation", "ROW_MAJOR")
        r = W % TILE
        new_w = 64 if (W >= 64 or key[1]) else W
        if r and not key[1]:
            new_w = TILE + r if W > TILE else W
        if key[1]:
            new_w = 64
            n = 2
        H = n * TILE
        a["shape"] = [1] * (len(shape) - 2) + [H, new_w]
        bw = _pad(new_w) // TILE
        grid = [[0, 0, n - 1, 0]] if orient == "ROW_MAJOR" else [[0, 0, 0, n - 1]]
        a["mem"]["shard"] = {"grid": grid, "shape": [TILE, bw * TILE], "orientation": orient}
        pc = _get(rec, "program_config")
        f = pc.setdefault("fields", {})
        sbw = int(_lit(f.get("subblock_w"), 1))
        f["subblock_w"] = max(d for d in range(1, bw + 1) if bw % d == 0 and d <= max(1, sbw))
        f["block_h"] = 1
        f["block_w"] = bw
        cw = (n, 1) if orient == "ROW_MAJOR" else (1, n)
        f["compute_with_storage_grid_size"] = [cw[0], cw[1]]
        m = p["mask"]
        if m is not None:
            mobj = _get(rec, "mask")
            if _sharded(m):
                mobj["shape"] = list(a["shape"])
                mobj["mem"] = copy.deepcopy(a["mem"])
            elif m.get("layout") == "ROW_MAJOR" and m["shape"][-1] == TILE:
                mobj["shape"] = [1] * (len(m["shape"]) - 2) + [_pad(new_w) // TILE, TILE]
            else:
                mh = H if p["causal"] else (m["shape"][-2] if m["shape"][-2] in (1, TILE) else TILE)
                mobj["shape"] = [1] * (len(m["shape"]) - 2) + [mh, new_w]
    elif fac == "SoftmaxProgramFactoryAttentionOptimized":
        large = key[1]
        new_w = W if large else _shrink_w(W)
        rows = _rows_padded(shape)
        H = 64 if rows > TILE else shape[-2]
        a["shape"] = _shape_rows(shape, H) if len(shape) > 1 else shape
        a["shape"][-1] = new_w
        m = p["mask"]
        if m is not None:
            mobj = _get(rec, "mask")
            if m.get("layout") == "ROW_MAJOR" and m["shape"][-1] == TILE and m["shape"][-1] != W:
                mobj["shape"] = [1] * (len(m["shape"]) - 2) + [_pad(new_w) // TILE, TILE]
            else:
                mh = H if p["causal"] else (m["shape"][-2] if m["shape"][-2] in (1, TILE) else TILE)
                if not p["causal"] and m["shape"][-2] not in (1, TILE):
                    mh = H
                mobj["shape"] = [1] * (len(m["shape"]) - 2) + [mh, new_w]
    else:
        d = p["dim"]
        new = []
        for i, s in enumerate(shape):
            if i == d:
                big = fac.endswith("Large") and not fac.endswith("CLarge")
                new.append(s if big else min(s, 64 if i >= len(shape) - 2 else 4))
            elif i == len(shape) - 1:
                new.append(min(s, 64))
            elif i == len(shape) - 2:
                new.append(min(s, TILE))
            else:
                new.append(1)
        a["shape"] = new
    for o in rec.get("outs") or []:
        if _is_t(o):
            o["shape"] = list(a["shape"])
            if _sharded(o) and _sharded(a):
                o["mem"] = copy.deepcopy(a["mem"])


# =============================================================================================
# DiT ops
# =============================================================================================
DIT_WIDE_TILE_COLS = 64  # approx. onset of streaming_low_l1 / block_major_post (factory :152-260, :862-877)


def _dit_fused_key(rec):
    a = _get(rec, "input_tensor")
    if not _is_t(a):
        raise _Unresolved("input")
    kw = rec.get("kwargs") or {}
    ring = 1
    if rec.get("multi_device") and _lit(_get(rec, "cluster_axis"), None) is not None:
        ring = int((rec.get("ccl") or {}).get("ring_size", 2))
    per_head = bool(_lit(kw.get("per_head_norm"), False))
    heads = int(_lit(kw.get("num_heads_per_device"), 1))
    w, b = kw.get("weight"), kw.get("bias")
    w, b = (w if _is_t(w) else None), (b if _is_t(b) else None)
    batch = a["shape"][1] if len(a["shape"]) == 4 else 1

    def affine_mode(t):  # per_token_* / per_batch_* CT args (program_factory.cpp:577-592)
        if t is None:
            return None
        if t.get("layout") == "TILE" and len(t["shape"]) >= 2 and t["shape"][-2] > 1 and t["shape"][-2] != TILE:
            return "per_token"
        rows = _rows_padded(t["shape"]) // TILE if t.get("layout") == "TILE" else 1
        return "per_batch" if (batch > 1 and rows == batch) else "bcast"

    rope = _is_t(kw.get("transformation_mat"))
    cos = kw.get("rope_cos")
    per_head_rope = rope and _is_t(cos) and len(cos["shape"]) > 1 and cos["shape"][1] == heads
    ntc = _pad(a["shape"][-1]) // TILE
    return (
        "DitFusedDistributedRmsnormMeshWorkloadFactory",
        DIT_FUSED_OPS[rec["op"]],  # compute source + norm_type CT
        ring == 1 or per_head,  # is_tp_1 CT; writer source; forwarder kernels
        per_head,  # per_head_norm CT
        rope,  # fuse_rope CT
        per_head_rope,  # per_head_rope CT
        affine_mode(w),  # has_weight / per_token_weight / per_batch_weight CTs
        affine_mode(b),  # has_bias / per_token_bias / per_batch_bias CTs
        _is_t(kw.get("affine_tile_row_map")),  # AFFINE_TILE_ROW_MAP
        _lit(kw.get("row_capacity"), None) is not None,  # streaming_input decision input
        _is_t(kw.get("reciprocals")),  # use_recip_lut CT
        ntc >= DIT_WIDE_TILE_COLS,  # streaming_low_l1 / block_major_post CTs (approximate)
    )


def _dit_mesh_shrink(rec):
    """DiT fused norms (rms / layer / group) on a TP axis > 2, or a 2-D mesh -> mesh [1, 2], ring 2, cluster_axis 1. The ring size
    and Ring/Linear topology are numeric CT / runtime args (rmsnorm program_factory.cpp:636-653, 1324-1337); only
    ring == 1 vs > 1 picks a code path (is_tp_1 / GN_DISTRIBUTED_AG), and both are kept. Per-device shapes are
    unchanged. The cluster axis is rewritten by name: normalize_mesh_orientation does not flip a positional one."""
    if not rec.get("multi_device"):
        return
    ax = _lit(_get(rec, "cluster_axis"), None)
    c = rec.get("ccl") or {}
    m = (rec.get("mesh") or {}).get("shape") or [1, 1]
    ring = c.get("ring_size")
    if ring is None and ax in (0, 1):
        ring = m[ax]
    if ax is None or not ring or (int(ring) <= 2 and m[0] * m[1] <= 2):
        return  # already [1, 2] (a ring of 2 on a 2-D mesh still drops the unused axis)
    old = list(m)
    rec.setdefault("mesh", {})["shape"] = [1, 2]
    _set(rec, "cluster_axis", {"k": "lit", "v": 1})
    if rec.get("ccl") is not None:
        rec["ccl"].update(ring_size=2, cluster_axis=1, wraps=False)
    _note(rec, "shrink: mesh %s -> [1, 2], ring %s -> 2 (ring size is a numeric CT arg)" % (old, ring))


def _dit_fused_shrink(rec):
    _dit_mesh_shrink(rec)
    a = _get(rec, "input_tensor")
    kw = rec.get("kwargs") or {}
    key = _dit_fused_key(rec)
    old_rows = a["shape"][-2]
    old_w = a["shape"][-1]
    heads = int(_lit(kw.get("num_heads_per_device"), 1))
    if _rows_padded(a["shape"]) > TILE:
        a["shape"] = list(a["shape"][:-2]) + [64, a["shape"][-1]]
        a["shape"][0] = 1
    new_rows = a["shape"][-2]
    # width: only when it neither selects streaming/block-major nor is tied to RoPE head_dim
    if not key[11] and not key[4]:
        new_w = max(TILE * heads, 64)
        if new_w < old_w and new_w % heads == 0:
            a["shape"][-1] = new_w
            for name in ("weight", "bias"):
                t = kw.get(name)
                if _is_t(t):
                    _resize_affine(t, old_w, new_w)
            if _is_t(kw.get("reciprocals")):
                kw["reciprocals"]["shape"] = list(kw["reciprocals"]["shape"][:-1]) + [new_w]
    for name in ("rope_cos", "rope_sin"):
        t = kw.get(name)
        if _is_t(t) and t["shape"][-2] == old_rows:
            t["shape"] = list(t["shape"][:-2]) + [new_rows, t["shape"][-1]]
    rc = _lit(kw.get("row_capacity"), None)
    if rc is not None:
        kw["row_capacity"] = {"k": "lit", "v": TILE if rc < old_rows else 64}
    for o in rec.get("outs") or []:
        if _is_t(o):
            o["shape"] = list(a["shape"])


def _dit_pp_key(rec):
    stage = DIT_PRE_POST_OPS[rec["op"]][0]
    a = _get(rec, "input_tensor")
    if not _is_t(a):
        raise _Unresolved("input")
    fp32 = _cfg_fp32(_get(rec, "compute_kernel_config"), True)
    if stage == "PRE":
        return ("PreAllGatherWelfordProgramFactory", fp32)  # no #if paths in its kernels
    return (
        "PostAllGatherWelfordProgramFactory",
        _is_t(_get(rec, "weight")),  # FUSE_GAMMA
        _is_t(_get(rec, "bias")),  # FUSE_BETA
        fp32,
    )


def _dit_pp_shrink(rec):
    a = _get(rec, "input_tensor")
    old_w = a["shape"][-1]
    if _rows_padded(a["shape"]) > TILE:
        a["shape"] = _shape_rows(a["shape"], 64)
    new_w = old_w if old_w <= 256 or old_w % TILE else 256  # gamma page size stays a power of 2
    a["shape"][-1] = new_w
    for name in ("weight", "bias"):
        t = _get(rec, name)
        if _is_t(t):
            _resize_affine(t, old_w, new_w)
    r = _get(rec, "recip_tensor")
    if _is_t(r) and r["shape"][-1] == old_w:
        r["shape"] = list(r["shape"][:-1]) + [new_w]
        if _sharded(r) and r["mem"]["shard"]["shape"][-1] == old_w:
            r["mem"]["shard"]["shape"] = [r["mem"]["shard"]["shape"][0], new_w]
    st = _get(rec, "stats")
    if _is_t(st):
        st["shape"] = list(a["shape"][:-1]) + [st["shape"][-1]]
    for o in rec.get("outs") or []:
        if _is_t(o):
            o["shape"] = list(a["shape"][:-1]) + (
                [o["shape"][-1]] if DIT_PRE_POST_OPS[rec["op"]][0] == "PRE" else [new_w]
            )


# =============================================================================================
# ttnn.fused_rms_minimal  (experimental/ccl/rms_allgather: rms pre + stats all-gather + post, one op)
# =============================================================================================
def _frms_geom(a, cw):
    """compute_core_layout (rms_allgather_program_factory.cpp:58-78)."""
    grid = _mem(a)["shard"]["grid"]
    x0, y0, x1, y1 = _bbox(grid)
    gs = (x1 - x0 + 1, y1 - y0 + 1)
    nb = len(_grid_cores(grid))
    two = gs[0] > 1 and gs[0] <= cw[0] and gs[1] > 1
    a2a = gs[1] if two else 1
    return nb, two, nb - a2a > 0


def _frms_key(rec):
    a = _get(rec, "input_tensor")
    if not _is_t(a) or not _sharded(a):
        raise _Unresolved("input")
    _, f = _cfg(_get(rec, "program_config"))
    cw = _lit(f.get("compute_with_storage_grid_size"), None)
    cw = tuple(cw) if cw else (8, 8)
    nb, two, non_a2a = _frms_geom(a, cw)
    res = _get(rec, "residual_input_tensor")
    w = _get(rec, "weight")
    om = _get(rec, "memory_config")
    out_shard = om.get("shard") if isinstance(om, dict) and om.get("k") == "mem" else None
    skip_wb = out_shard is None or out_shard == _mem(a).get("shard")  # :149 (default = input memcfg :352)
    fp32 = _cfg_fp32(_get(rec, "compute_kernel_config"), False)  # device_operation.cpp:328
    topo = _ccl._topo(rec, default="Linear")  # nanobind default Linear; get_usable_topology (device_operation.cpp:332)
    n = _ccl._ring_size(rec)
    return (
        "RMSAllGatherProgramFactory",
        topo,  # Ring vs Linear fabric routing
        _ccl._rclass(topo, n),  # min-mesh class (ccl.md)
        _ccl._axis(rec),
        _ccl._links(rec) == 1,  # `if constexpr (num_links == 1)` (rms_writer.cpp)
        _is_t(res),  # FUSE_PRE_ADD (factory :459)
        _is_t(w),  # FUSE_GAMMA / fuse_gamma CT (:451, rms_writer.cpp)
        skip_wb,  # SKIP_WRITE_BACK (:745)
        nb > 1,  # `if constexpr (num_blocks > 1)` (rms_sender_reader.cpp)
        two,  # use_two_stage_reduce CT
        non_a2a,  # second kernel instance with is_all_to_all_worker=0
        fp32,  # DST_ACCUM_MODE / fp32 CBs; stats dtype must match (device_operation.cpp:33-44)
    )


def _frms_shrink(rec):
    key = _frms_key(rec)
    a = _get(rec, "input_tensor")
    pc = _get(rec, "program_config")
    f = pc.setdefault("fields", {})
    bw = max(1, int(_lit(f.get("subblock_w"), 1)))
    old_w = a["shape"][-1]
    # mesh: smallest ring of the same class (ccl.md "Mesh shrinking")
    n_old = _ccl._ring_size(rec)
    n_new = _ccl._n_series(key[2], n_old)[0]
    ax = _ccl._axis(rec)
    shape = [1, n_new] if ax == 1 else ([n_new, 1] if ax == 0 else [1, n_new])
    _ccl._set_mesh(rec, shape, n_new, _ccl._wires(rec, ax, n_old) and n_new > 2)
    rec["multi_device"] = True
    nl = rec["ccl"].get("num_links")
    if nl is not None and nl > 2:
        rec["ccl"]["num_links"] = 2
    for gx, gy in _SMALL_GRIDS:
        cand = copy.deepcopy(rec)
        ca = _get(cand, "input_tensor")
        n = gx * gy
        new_w = n * bw * TILE
        ca["shape"] = [1, 1, ca["shape"][-2], new_w]
        ca["mem"] = dict(copy.deepcopy(ca["mem"]), layout="WIDTH_SHARDED")
        ca["mem"]["shard"] = {"grid": [[0, 0, gx - 1, gy - 1]], "shape": [TILE, bw * TILE], "orientation": "ROW_MAJOR"}
        cf = _get(cand, "program_config")["fields"]
        cf.update(compute_with_storage_grid_size=[gx, gy], block_h=1, block_w=bw, subblock_w=bw)
        r = _get(cand, "residual_input_tensor")
        if _is_t(r):
            r["shape"] = list(ca["shape"])
            r["mem"] = copy.deepcopy(ca["mem"])
        w = _get(cand, "weight")
        if _is_t(w):
            _resize_affine(w, old_w, new_w)
        st = _get(cand, "stats")
        if _is_t(st):
            st["shape"] = [1, 1, TILE, n_new * TILE]
            st["mem"]["shard"] = {
                "grid": [[gx, 0, gx, 0]] if gx < QUASAR_GRID[0] else [[0, gy, 0, gy]],
                "shape": [TILE, n_new * TILE],
                "orientation": "ROW_MAJOR",
            }
        om = _get(cand, "memory_config")
        out_mem = copy.deepcopy(ca["mem"])
        if isinstance(om, dict) and om.get("k") == "mem":
            if key[7]:
                om.update({k: v for k, v in ca["mem"].items()})
            else:  # resharded output: one different core, full width
                out_mem["shard"] = {
                    "grid": [[0, QUASAR_GRID[1] - 1, 0, QUASAR_GRID[1] - 1]],
                    "shape": [TILE, new_w],
                    "orientation": "ROW_MAJOR",
                }
                om.update(out_mem)
        for o in cand.get("outs") or []:
            if _is_t(o):
                o["shape"] = list(ca["shape"])
                o["mem"] = copy.deepcopy(out_mem)
        try:
            if _frms_key(cand) == key:
                _note(cand, "global_semaphore must be created on a core range covering the shrunk shard grid")
                return cand
        except (_Unresolved, KeyError, TypeError, ValueError):
            continue
    _note(rec, "shrink: no <=8x4 layout keeps the fused_rms_minimal key; unchanged")
    return rec


# =============================================================================================
# ttnn.experimental.dit_fused_distributed_groupnorm  (experimental/ccl/dit_fused_distributed_groupnorm)
# single factory; stock welford GN kernels (+ GN_DISTRIBUTED_AG and a fabric forwarder when ring>1)
# =============================================================================================
def _dgn_ring(rec):
    if not rec.get("multi_device"):
        return 1
    c = rec.get("ccl") or {}
    if c.get("ring_size") is not None:
        return int(c["ring_size"])
    ax = _lit(_get(rec, "cluster_axis"), None)
    m = (rec.get("mesh") or {}).get("shape") or [1, 1]
    return int(m[ax]) if ax in (0, 1) else 1


def _dgn_vrows(ht, g, c, distributed):
    """num_virtual_rows search on the Quasar grid (program_factory.cpp:101-122)."""
    gx, gy = QUASAR_GRID
    nvc = _num_virtual_cols(gx, g, c)
    if nvc == 0:
        raise ValueError("num_virtual_cols == 0")
    budget = gx * gy - (1 if distributed else 0)
    vr = 1
    for cr in range(1, gx // nvc + 1):
        for nr in range(1, gy + 1):
            v = cr * nr
            if v <= ht and ht % v == 0 and nvc * v <= budget and v > vr:
                vr = v
    return vr


def _dgn_cpg_flags(c, g):
    cpg = c // g
    mod = cpg % TILE or TILE
    return (cpg < TILE, (mod & (mod - 1)) == 0)  # GROUP_SIZE_SMALLER_THAN_TILE_W, GROUP_SIZE_IS_POWER_OF_2


def _dgn_key(rec):
    a = _get(rec, "input_tensor")
    if not _is_t(a):
        raise _Unresolved("input")
    g = int(_lit(_get(rec, "num_groups")))
    sh = a["shape"]
    c = sh[-1]
    ht = (sh[0] * sh[1] * sh[2]) // TILE
    dist = _dgn_ring(rec) > 1
    w, b, m = _get(rec, "weight"), _get(rec, "bias"), _get(rec, "input_mask")
    w, b = (w if _is_t(w) else None), (b if _is_t(b) else None)
    act = _lit(_get(rec, "activation"), None)
    fmts = [a.get("dtype"), (m or {}).get("dtype", "BFLOAT16") if _is_t(m) else "BFLOAT16"]
    fmts += [t["dtype"] for t in (w, b) if t is not None]
    small, pow2 = _dgn_cpg_flags(c, g)
    return (
        "DitFusedDistributedGroupnormProgramFactory",
        dist,  # GN_DISTRIBUTED_AG reader define + dit_fused_norm_forwarder kernel (factory :509, :595)
        w is not None,  # FUSE_GAMMA define / do_gamma CT (:501, compute_named_ct)
        b is not None,  # FUSE_BETA define / do_beta CT
        _dgn_vrows(ht, g, c, dist) > 1,  # has_receivers: mcast receiver reader kernel (:537)
        small,  # GROUP_SIZE_SMALLER_THAN_TILE_W CT; row_stats c_1 CB
        pow2,  # GROUP_SIZE_IS_POWER_OF_2 CT
        any(f != "BFLOAT16" for f in fmts),  # enable_fp32_reconfig CT (groupnorm_needs_fp32_reconfig)
        str(act) if act is not None else None,  # ACTIVATION compute defines (:663)
    )


def _dgn_pick(c, g):
    """Smallest (C, G) with the same group-size CT flags (C % 32 == 0, C % G == 0). G is not a key field."""
    want = _dgn_cpg_flags(c, g)
    best = (c, g)
    for ng in range(1, g + 1):
        for nc in range(TILE, best[0] + 1, TILE):
            if nc % ng == 0 and _dgn_cpg_flags(nc, ng) == want and (nc, ng) < best:
                best = (nc, ng)
                break
    return best


def _dgn_resize(rec, rows, nc, ng):
    a = _get(rec, "input_tensor")
    old_c = a["shape"][-1]
    a["shape"] = [1, 1, rows, nc]
    _set(rec, "num_groups", {"k": "lit", "v": ng})
    for name in ("weight", "bias"):
        t = _get(rec, name)
        if _is_t(t):
            _resize_affine(t, old_c, nc)
    m = _get(rec, "input_mask")
    if _is_t(m):
        m["shape"] = [1, ng, TILE, _max_tile_span(nc, nc // ng) * TILE]  # create_group_norm_input_mask
    for o in rec.get("outs") or []:
        if _is_t(o):
            o["shape"] = list(a["shape"])


def _dgn_shrink(rec):
    key = _dgn_key(rec)
    _dit_mesh_shrink(rec)
    a = _get(rec, "input_tensor")
    g = int(_lit(_get(rec, "num_groups")))
    nc, ng = _dgn_pick(a["shape"][-1], g)
    for rows in (TILE, 2 * TILE, 4 * TILE):
        cand = copy.deepcopy(rec)
        _dgn_resize(cand, rows, nc, ng)
        if _dgn_key(cand) == key:
            return cand
    _note(rec, "shrink: no small shape keeps the dit groupnorm key; unchanged")
    return rec


def _dgn_stats_shrink(rec):
    """Keep the stats buffer paired with the shrunk groupnorm input (same C; H does not matter)."""
    a = _get(rec, "input_tensor")
    g = _lit(_get(rec, "num_groups"), None)
    if not _is_t(a) or g is None or _has_expr(a):
        return rec
    nc, ng = _dgn_pick(a["shape"][-1], int(g))
    _dgn_resize(rec, TILE, nc, ng)
    if rec.get("multi_device"):
        # The buffer exists only for a cluster axis of > 1 device (cpp:78-82 returns None at width 1): keep 2 ranks.
        axis = int(_lit(_get(rec, "cluster_axis"), 1))
        mesh = [1, 1]
        mesh[axis] = 2
        rec.setdefault("mesh", {})["shape"] = mesh
        if isinstance(rec.get("ccl"), dict):
            rec["ccl"]["ring_size"] = 2
        # make_stats_tensor_spec (cpp:120-128): one fp32 ROW_MAJOR page per rank of num_masters 64 B-aligned
        # sub-sticks; num_masters = compute_num_virtual_cols(grid_x, G, C) on the 8x4 tt-sim grid.
        # (groupnorm_grid_utils.cpp:146-152).
        nvc = next((v for v in range(min(QUASAR_GRID[0], ng), 0, -1) if ng % v == 0 and (nc // v) % TILE == 0), 0)
        if nvc:
            stick_bytes = -(-(ng // nvc) * 4 // 64) * 64
            rec["outs"] = [
                {
                    "k": "t",
                    "shape": [1, 1, 2, nvc * stick_bytes // 4],
                    "dtype": "FLOAT32",
                    "layout": "ROW_MAJOR",
                    "mem": {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
                }
            ]
        _note(rec, f"mesh -> {mesh} (2 ranks on cluster_axis {axis})")
    return rec


# =============================================================================================
# public API
# =============================================================================================
def _dispatch_key(rec):
    op = rec["op"]
    if op in LN_OPS:
        return _ln_key(rec)
    if op in GN_OPS:
        return _gn_key(rec)
    if op in SOFTMAX_OPS:
        return _sm_key(rec)
    if op in DIT_FUSED_OPS:
        return _dit_fused_key(rec)
    if op in DIT_PRE_POST_OPS:
        return _dit_pp_key(rec)
    if op in FUSED_RMS_OPS:
        return _frms_key(rec)
    if op in DIT_GN_OPS:
        return _dgn_key(rec)
    if op in HOST_ONLY_OPS:
        return ("HOST_ONLY", op)
    return ("UNKNOWN_OP", op)


def kernel_key(record) -> tuple:
    if _has_expr(record.get("args")) or _has_expr(record.get("kwargs")):
        return ("UNRESOLVED", record.get("op"))
    try:
        return _dispatch_key(record)
    except (_Unresolved, KeyError, TypeError, ValueError, IndexError):
        return ("UNRESOLVED", record.get("op"))


def quasar_notes(record) -> list:
    """Known Quasar blockers for this record (informational)."""
    op = record.get("op")
    key = kernel_key(record)
    if key[0] == "UNRESOLVED":
        return []
    out = []
    if op in LN_OPS:
        out += _ln_quasar_blockers(record, key)
    if op in GN_OPS:
        p = _gn_parse(record)
        if p["welford"]:
            out.append("QUASAR: group_norm use_welford TT_FATALs (groupnorm_device_operation.cpp:191)")
        if not _sharded(p["a"]) and (p["tilize_in"] or p["untilize_out"]):
            out.append("QUASAR: interleaved ROW_MAJOR group_norm TT_FATALs off Wormhole (groupnorm.cpp:388)")
    if op in DIT_FUSED_OPS and not key[2]:
        out.append("multi-device: fused all-gather of stats (ring>1) needs fabric; not single-device")
    if op in DIT_GN_OPS:
        out.append(
            "QUASAR RISK: reuses stock welford_groupnorm.cpp (ttnn.group_norm welford TT_FATALs on Quasar, "
            "groupnorm_device_operation.cpp:191); this op has no Quasar guard. fp32_dest_acc_en=true is required (factory :188)"
        )
        if key[1]:
            out.append(
                "multi-device: stats all-gather over fabric (ring>1); needs persistent_output_buffer from create_stats_buffer"
            )
    return out


def shrink(record) -> dict:
    rec = copy.deepcopy(record)
    if _has_expr(rec.get("args")) or _has_expr(rec.get("kwargs")):
        return rec
    key = kernel_key(rec)
    if key[0] in ("UNRESOLVED", "UNKNOWN_OP"):
        return rec
    if key[0] == "HOST_ONLY":
        if rec["op"] in DIT_GN_STATS_OPS:
            _note(rec, "allocation only (no kernel); input C shrunk to match dit_fused_distributed_groupnorm shrink")
            return _dgn_stats_shrink(rec)
        _note(rec, "shrink: host-only helper, no device program; unchanged")
        return rec
    had_bfp = any(_has_bfp(x) for x in (record.get("args"), record.get("kwargs"), record.get("outs")))
    modes = ("mx", "bf16") if had_bfp else (None,)
    # pass 1: dtype rule that keeps the key; pass 2: dtype rule anyway, flag key_changed_by_dtype
    for strict in (True, False):
        for mode in modes:
            cand = copy.deepcopy(record)
            if mode is not None and not _convert_dtypes(cand, mode):
                continue
            target = key if strict else kernel_key(cand)
            if target[0] in ("UNRESOLVED", "UNKNOWN_OP"):
                continue
            try:
                cand = _shrink_impl(cand)
            except (_Unresolved, KeyError, TypeError, ValueError, IndexError) as e:  # pragma: no cover
                _note(rec, f"shrink: failed ({type(e).__name__}: {e}); unchanged")
                return rec
            if kernel_key(cand) != target or not _fits_8x4(cand):
                continue
            if mode == "mx":
                _note(
                    cand, "shrink: bfp input/output -> MXFP8_E4M3, other bfp (residual/affine/mask/stats) -> BFLOAT16"
                )
            elif mode == "bf16":
                why = "op does not accept MX on Quasar" if not _mx_accepting_slots(record) else "MXFP8 changed the key"
                _note(cand, f"shrink: bfp -> BFLOAT16 ({why})")
            if not strict:
                cand["key_changed_by_dtype"] = True
                _note(cand, f"shrink: dtype rule changed the kernel key {key} -> {target}")
            for n in quasar_notes(cand):
                _note(cand, n)
            return cand
            # (bf16 fallback for the strict pass handled by loop order)
        if not had_bfp:
            break
    _note(rec, "shrink: cannot fit 8x4 with an identical kernel key; unchanged")
    return rec


def _shrink_impl(cand):
    op = cand["op"]
    if op in LN_OPS:
        return _ln_shrink(cand)
    if op in GN_OPS:
        return _gn_shrink(cand)
    if op in SOFTMAX_OPS:
        _sm_shrink(cand)
    elif op in DIT_FUSED_OPS:
        _dit_fused_shrink(cand)
    elif op in DIT_PRE_POST_OPS:
        _dit_pp_shrink(cand)
    elif op in FUSED_RMS_OPS:
        return _frms_shrink(cand)
    elif op in DIT_GN_OPS:
        return _dgn_shrink(cand)
    return cand


def _has_bfp(x):
    changed = []
    _debfp_tensors(copy.deepcopy(x), changed)
    return bool(changed)


def _fits_8x4(rec):
    ok = True

    def walk(x):
        nonlocal ok
        if isinstance(x, dict):
            sh = x.get("shard") if x.get("k") in ("mem", None) or "layout" in x else None
            if isinstance(sh, dict) and sh.get("grid"):
                _, _, x1, y1 = _bbox(sh["grid"])
                if x1 >= QUASAR_GRID[0] or y1 >= QUASAR_GRID[1]:
                    # reciprocal LUTs are sharded over the whole device grid by the model; ignore
                    pass
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    a = None
    try:
        a = _get(rec, "input_tensor")
    except Exception:
        pass
    if _is_t(a) and _sharded(a) and _mem(a).get("shard"):
        _, _, x1, y1 = _bbox(_mem(a)["shard"]["grid"])
        ok = x1 < QUASAR_GRID[0] and y1 < QUASAR_GRID[1]
    walk(rec.get("kwargs"))
    return ok


# =============================================================================================
# self-check
# =============================================================================================
def _t(shape, dtype="BFLOAT16", layout="TILE", mem=None):
    return {"k": "t", "shape": shape, "dtype": dtype, "layout": layout, "mem": mem or _DRAM}


_DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}


def _shard(layout, grid, shape, orient="ROW_MAJOR"):
    return {"layout": layout, "buffer": "L1", "shard": {"grid": grid, "shape": shape, "orientation": orient}}


def _lnpc(cw, sbw, bh, bw, inplace=False, legacy=False, welford=False):
    return {
        "k": "cfg",
        "kind": "LayerNormShardedMultiCoreProgramConfig",
        "fields": {
            "compute_with_storage_grid_size": list(cw),
            "subblock_w": sbw,
            "block_h": bh,
            "block_w": bw,
            "inplace": inplace,
            "legacy_reduction": legacy,
            "use_welford": welford,
        },
    }


def _ckc(fp32, approx=True):
    return {
        "k": "cfg",
        "kind": "WormholeComputeKernelConfig",
        "fields": {
            "math_fidelity": "HiFi4",
            "math_approx_mode": approx,
            "fp32_dest_acc_en": fp32,
            "packer_l1_acc": True,
        },
    }


def _rec(op, args, kwargs=None, notes=""):
    return {"op": op, "args": args, "kwargs": kwargs or {}, "outs": [], "notes": notes}


def _examples():
    ex = {}
    # ---------------- rms_norm / layer_norm ----------------
    llama_ws = _shard("WIDTH_SHARDED", [[0, 0, 7, 1]], [32, 128])
    ex["llama_decode_rms_ws_2stage"] = _rec(
        "ttnn.rms_norm",
        [_t([1, 1, 32, 2048], mem=llama_ws)],
        {
            "epsilon": {"k": "lit", "v": 1e-5},
            "weight": _t([1, 1, 64, 32], layout="ROW_MAJOR"),
            "program_config": _lnpc((8, 2), 4, 1, 4),
            "memory_config": {"k": "mem", **llama_ws},
            "compute_kernel_config": _ckc(False),
        },
    )
    qwen_ws = _shard("WIDTH_SHARDED", [[0, 0, 7, 0]], [32, 512])
    ex["qwen_decode_rms_ws_row"] = _rec(
        "ttnn.rms_norm",
        [_t([1, 1, 32, 4096], dtype="BFLOAT8_B", mem=qwen_ws)],
        {
            "epsilon": {"k": "lit", "v": 1e-6},
            "weight": _t([1, 1, 128, 32], layout="ROW_MAJOR"),
            "program_config": _lnpc((8, 1), 4, 1, 16),
            "memory_config": {"k": "mem", **qwen_ws},
        },
    )
    qwen_ws2 = _shard("WIDTH_SHARDED", [[0, 0, 7, 0]], [32, 640])
    ex["qwen_decode_rms_ws_row_dup"] = _rec(
        "ttnn.rms_norm",
        [_t([1, 1, 32, 5120], mem=qwen_ws2)],
        {
            "epsilon": {"k": "lit", "v": 1e-6},
            "weight": _t([1, 1, 160, 32], layout="ROW_MAJOR"),
            "program_config": _lnpc((8, 1), 4, 1, 20),
            "memory_config": {"k": "mem", **qwen_ws2},
        },
    )
    ex["llama_prefill_rms_dram"] = _rec(
        "ttnn.rms_norm",
        [_t([1, 1, 4096, 2048])],
        {
            "epsilon": {"k": "lit", "v": 1e-5},
            "weight": _t([1, 1, 64, 32], layout="ROW_MAJOR"),
            "compute_kernel_config": _ckc(True),
        },
    )
    ex["llama_prefill_rms_dram_dup"] = _rec(
        "ttnn.rms_norm",
        [_t([1, 1, 128, 3072])],
        {
            "epsilon": {"k": "lit", "v": 1e-5},
            "weight": _t([1, 1, 96, 32], layout="ROW_MAJOR"),
            "compute_kernel_config": _ckc(True),
        },
    )
    ex["vit_ln_dram"] = _rec(
        "ttnn.layer_norm",
        [_t([1, 1, 12288, 1024])],
        {"weight": _t([1, 32, 1024]), "bias": _t([1, 32, 1024]), "epsilon": {"k": "lit", "v": 1e-6}},
    )
    ex["vit_ln_dram_dup"] = _rec(
        "ttnn.layer_norm",
        [_t([1, 1, 2752, 4096])],
        {"weight": _t([1, 32, 4096]), "bias": _t([1, 32, 4096]), "epsilon": {"k": "lit", "v": 1e-6}},
    )
    ex["dit_ln_noaffine_resid"] = _rec(
        "ttnn.layer_norm",
        [_t([1, 1, 4096, 3072])],
        {"residual_input_tensor": _t([1, 1, 4096, 3072]), "epsilon": {"k": "lit", "v": 1e-6}},
    )
    ex["dit_ln_wide_large"] = _rec(
        "ttnn.layer_norm",
        [_t([1, 1, 1024, 65536], dtype="FLOAT32")],
        {"weight": _t([1, 32, 65536]), "bias": _t([1, 32, 65536])},
    )
    bs = _shard("BLOCK_SHARDED", [[0, 0, 7, 3]], [128, 96])
    ex["sd_ln_block_sharded_2d"] = _rec(
        "ttnn.layer_norm",
        [_t([1, 1, 512, 768], mem=bs)],
        {
            "weight": _t([1, 1, 24, 32], layout="ROW_MAJOR"),
            "bias": _t([1, 1, 24, 32], layout="ROW_MAJOR"),
            "program_config": _lnpc((8, 4), 3, 4, 3),
            "memory_config": {"k": "mem", **bs},
        },
    )
    ex["ln_interleaved_with_sharded_pc"] = _rec(
        "ttnn.layer_norm",
        [_t([1, 1, 256, 1024])],
        {"weight": _t([1, 32, 1024]), "program_config": _lnpc((8, 4), 4, 2, 4)},
    )
    ex["rms_nonrect_ws"] = _rec(
        "ttnn.rms_norm",
        [_t([1, 1, 32, 1440], mem=_shard("WIDTH_SHARDED", [[0, 0, 7, 0], [0, 1, 2, 1]], [32, 160]))],
        {"weight": _t([1, 1, 45, 32], layout="ROW_MAJOR"), "program_config": _lnpc((8, 2), 5, 1, 5)},
    )
    ex["rms_col_mask_ws"] = _rec(
        "ttnn.rms_norm",
        [_t([1, 1, 8, 2000], mem=_shard("WIDTH_SHARDED", [[0, 0, 7, 0]], [32, 256]))],
        {"weight": _t([1, 1, 63, 32], layout="ROW_MAJOR"), "program_config": _lnpc((8, 1), 8, 1, 8)},
    )
    # ---------------- distributed pre / post ----------------
    dws = _shard("WIDTH_SHARDED", [[0, 0, 7, 1]], [32, 64])
    ex["llama_tg_rms_pre_sharded"] = _rec(
        "ttnn.rms_norm_pre_all_gather",
        [_t([1, 1, 32, 1024], mem=dws)],
        {"program_config": _lnpc((8, 2), 2, 1, 2), "residual_input_tensor": _t([1, 1, 32, 1024], mem=dws)},
    )
    stats = _t([1, 1, 32, 128], mem=_shard("WIDTH_SHARDED", [[0, 0, 0, 0]], [32, 128]))
    ex["llama_tg_rms_post_sharded"] = _rec(
        "ttnn.rms_norm_post_all_gather",
        [_t([1, 1, 32, 1024], mem=dws), stats],
        {
            "epsilon": {"k": "lit", "v": 1e-5},
            "weight": _t([1, 1, 32, 32], layout="ROW_MAJOR"),
            "program_config": _lnpc((8, 2), 2, 1, 2),
            "memory_config": {"k": "mem", **_shard("WIDTH_SHARDED", [[0, 0, 3, 0]], [32, 256])},
        },
    )
    ex["prefill_rms_pre_interleaved"] = _rec(
        "ttnn.rms_norm_pre_all_gather",
        [_t([1, 1, 2048, 2048])],
        {"dtype": {"k": "dtype", "v": "BFLOAT16"}, "compute_kernel_config": _ckc(True)},
    )
    ex["prefill_rms_post_interleaved"] = _rec(
        "ttnn.rms_norm_post_all_gather",
        [_t([1, 1, 2048, 2048]), _t([1, 1, 2048, 128])],
        {
            "epsilon": {"k": "lit", "v": 1e-5},
            "weight": _t([1, 1, 64, 32], layout="ROW_MAJOR"),
            "compute_kernel_config": _ckc(True),
        },
    )
    ex["prefill_ln_post_interleaved"] = _rec(
        "ttnn.layer_norm_post_all_gather",
        [_t([1, 1, 1024, 1536]), _t([1, 1, 1024, 256])],
        {"weight": _t([1, 1, 48, 32], layout="ROW_MAJOR"), "bias": _t([1, 1, 48, 32], layout="ROW_MAJOR")},
    )
    ex["dit_ln_pre_welford"] = _rec(
        "ttnn.layer_norm_pre_all_gather",
        [_t([1, 1, 4096, 1536])],
        {
            "program_config": {"k": "cfg", "kind": "LayerNormDefaultProgramConfig", "fields": {"use_welford": True}},
            "recip_tensor": _t([32, 1536], dtype="FLOAT32", layout="ROW_MAJOR"),
        },
    )
    # ---------------- group norm ----------------
    gn_hs = _shard("HEIGHT_SHARDED", [[0, 0, 7, 3]], [2048, 512])
    ex["vae_gn_hs_rm"] = _rec(
        "ttnn.group_norm",
        [_t([1, 1, 65536, 512], layout="ROW_MAJOR", mem=gn_hs)],
        {
            "num_groups": {"k": "lit", "v": 32},
            "epsilon": {"k": "lit", "v": 1e-6},
            "input_mask": _t([1, 32, 32, 32], dtype="BFLOAT8_B"),
            "weight": _t([1, 1, 16, 32], layout="ROW_MAJOR"),
            "bias": _t([1, 1, 16, 32], layout="ROW_MAJOR"),
            "memory_config": {"k": "mem", **gn_hs},
            "core_grid": {"k": "cfg", "kind": "CoreGrid", "fields": {"x": 8, "y": 4}},
            "inplace": {"k": "lit", "v": False},
        },
    )
    gn_bs = _shard("BLOCK_SHARDED", [[0, 0, 7, 3]], [1024, 64])
    ex["sd_gn_block_rm"] = _rec(
        "ttnn.group_norm",
        [_t([2, 1, 2048, 512], layout="ROW_MAJOR", mem=gn_bs)],
        {
            "num_groups": {"k": "lit", "v": 32},
            "epsilon": {"k": "lit", "v": 1e-5},
            "input_mask": _t([1, 32, 32, 32], dtype="BFLOAT8_B"),
            "weight": _t([1, 1, 16, 32], layout="ROW_MAJOR"),
            "bias": _t([1, 1, 16, 32], layout="ROW_MAJOR"),
            "memory_config": {"k": "mem", **gn_bs},
            "core_grid": {"k": "cfg", "kind": "CoreGrid", "fields": {"x": 8, "y": 4}},
        },
    )
    ex["vae_gn_dram_tile"] = _rec(
        "ttnn.group_norm",
        [_t([1, 1, 16384, 512])],
        {
            "num_groups": {"k": "lit", "v": 32},
            "epsilon": {"k": "lit", "v": 1e-6},
            "input_mask": _t([1, 32, 32, 64]),
            "weight": _t([1, 1, 16, 32], layout="ROW_MAJOR"),
            "bias": _t([1, 1, 16, 32], layout="ROW_MAJOR"),
            "core_grid": {"k": "cfg", "kind": "CoreGrid", "fields": {"x": 8, "y": 4}},
            "num_out_blocks": {"k": "lit", "v": 4},
        },
    )
    ex["vae_gn_dram_tile_dup"] = _rec(
        "ttnn.group_norm",
        [_t([1, 1, 4096, 256])],
        {
            "num_groups": {"k": "lit", "v": 32},
            "epsilon": {"k": "lit", "v": 1e-6},
            "input_mask": _t([1, 32, 32, 32]),
            "weight": _t([1, 1, 8, 32], layout="ROW_MAJOR"),
            "bias": _t([1, 1, 8, 32], layout="ROW_MAJOR"),
            "core_grid": {"k": "cfg", "kind": "CoreGrid", "fields": {"x": 8, "y": 4}},
        },
    )
    ex["gn_dram_nomcast_batch"] = _rec(
        "ttnn.group_norm",
        [_t([8, 1, 1024, 128])],
        {"num_groups": {"k": "lit", "v": 4}, "core_grid": {"k": "cfg", "kind": "CoreGrid", "fields": {"x": 2, "y": 4}}},
    )
    ex["gn_auto_grid"] = _rec(
        "ttnn.group_norm",
        [_t([1, 1, 4096, 320])],
        {"num_groups": {"k": "lit", "v": 32}, "weight": _t([1, 1, 32, 320]), "bias": _t([1, 1, 32, 320])},
    )
    ex["host_dram_gn_virtual_columns"] = {
        "op": "ttnn.operations.normalization.dram_group_norm_virtual_columns",
        "args": [{"k": "lit", "v": [8, 4]}, {"k": "lit", "v": 512}, {"k": "lit", "v": 32}],
        "kwargs": {},
        "outs": [],
    }
    # ---------------- softmax ----------------
    ex["sm_attn_scores_dram"] = _rec("ttnn.softmax", [_t([1, 32, 2048, 2048])], {"dim": {"k": "lit", "v": -1}})
    ex["sm_attn_scores_dram_dup"] = _rec("ttnn.softmax", [_t([1, 16, 1024, 1024])], {"dim": {"k": "lit", "v": -1}})
    ex["sm_router_fp32"] = _rec(
        "ttnn.softmax",
        [_t([1, 1, 128, 60], dtype="FLOAT32")],
        {"dim": {"k": "lit", "v": -1}, "compute_kernel_config": _ckc(True, approx=False)},
    )
    ex["sm_dim_h"] = _rec("ttnn.softmax", [_t([1, 8, 512, 64])], {"dim": {"k": "lit", "v": 2}})
    ex["sm_dim_c"] = _rec("ttnn.softmax", [_t([2, 8, 64, 64])], {"dim": {"k": "lit", "v": 1}})
    ex["sm_scale_mask_causal"] = _rec(
        "ttnn.scale_mask_softmax_in_place",
        [_t([1, 12, 128, 128]), {"k": "lit", "v": 0.125}, _t([1, 1, 128, 128])],
        {"is_causal_mask": {"k": "lit", "v": True}},
    )
    sm_hs = _shard("HEIGHT_SHARDED", [[0, 0, 7, 3]], [384, 384])
    ex["sm_sharded_mask_bert"] = _rec(
        "ttnn.scale_mask_softmax_in_place",
        [
            _t([8, 16, 384, 384], dtype="BFLOAT8_B", mem=sm_hs),
            {"k": "lit", "v": 0.125},
            _t([8, 1, 12, 32], layout="ROW_MAJOR"),
        ],
        {
            "program_config": {
                "k": "cfg",
                "kind": "SoftmaxShardedMultiCoreProgramConfig",
                "fields": {"compute_with_storage_grid_size": [8, 4], "subblock_w": 6, "block_h": 12, "block_w": 12},
            }
        },
    )
    ex["sm_sharded_nomask"] = _rec(
        "ttnn.softmax_in_place",
        [_t([1, 1, 256, 1024], mem=_shard("HEIGHT_SHARDED", [[0, 0, 7, 0]], [32, 1024]))],
        {
            "program_config": {
                "k": "cfg",
                "kind": "SoftmaxShardedMultiCoreProgramConfig",
                "fields": {"compute_with_storage_grid_size": [8, 1], "subblock_w": 8, "block_h": 1, "block_w": 32},
            }
        },
    )
    # ---------------- DiT ----------------
    ex["dit_rms_unary_silu"] = _rec(
        "ttnn.experimental.dit_rms_norm_unary_fused",
        [_t([1, 1, 4096, 3072]), {"k": "lit", "v": 1e-6}, _t([1, 1, 96, 32], layout="ROW_MAJOR")],
        {"activation": {"k": "lit", "v": "silu"}},
    )
    ex["dit_fused_rms_tp1"] = _rec(
        "ttnn.experimental.dit_fused_distributed_rmsnorm",
        [_t([1, 1, 4096, 3072]), {"k": "lit", "v": None}, {"k": "lit", "v": "mesh_device"}, {"k": "lit", "v": None}],
        {"weight": _t([1, 1, 96, 32], layout="ROW_MAJOR"), "epsilon": {"k": "lit", "v": 1e-6}},
    )
    ex["dit_fused_ln_ring4"] = {
        **_rec(
            "ttnn.experimental.dit_fused_distributed_layernorm",
            [_t([1, 1, 4096, 768]), {"k": "lit", "v": 1}, {"k": "lit", "v": "mesh_device"}, {"k": "lit", "v": "sems"}],
            {"weight": _t([1, 1, 24, 32], layout="ROW_MAJOR"), "bias": _t([1, 1, 24, 32], layout="ROW_MAJOR")},
        ),
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "ring_size": 4},
    }
    ex["dit_ln_post"] = _rec(
        "ttnn.experimental.dit_layernorm_post_allgather",
        [_t([1, 1, 4096, 1536]), _t([1, 1, 4096, 256])],
        {"weight": _t([1, 1, 48, 32], layout="ROW_MAJOR"), "bias": _t([1, 1, 48, 32], layout="ROW_MAJOR")},
    )
    # llama3_70b_galaxy TG decode (llama_ccl.py:1911): 8x4 galaxy, axis 1 Ring 4, 16 cores [1,0]-[2,7]
    _fr_in = _t([1, 1, 32, 2048], "BFLOAT8_B", mem=_shard("WIDTH_SHARDED", [[1, 0, 2, 7]], [32, 128]))
    _fr_out = _shard("WIDTH_SHARDED", [[6, 0, 6, 7], [5, 0, 5, 7], [1, 0, 2, 3]], [32, 96])
    ex["galaxy_fused_rms_attn"] = {
        "op": "ttnn.fused_rms_minimal",
        "mesh": {"shape": [8, 4], "skus": ["wh_galaxy_perf"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Ring", "num_links": 1, "dim": 3, "ring_size": 4},
        "args": [
            _fr_in,
            {
                "k": "cfg",
                "kind": "LayerNormShardedMultiCoreProgramConfig",
                "fields": {
                    "compute_with_storage_grid_size": [2, 8],
                    "subblock_w": 4,
                    "block_h": 1,
                    "block_w": 4,
                    "inplace": False,
                },
            },
            {"k": "lit", "v": 1},
            {"k": "lit", "v": "mesh_device"},
            {"k": "lit", "v": "global_semaphore"},
        ],
        "kwargs": {
            "topology": {"k": "lit", "v": "Ring"},
            "residual_input_tensor": {"k": "lit", "v": None},
            "num_links": {"k": "lit", "v": 1},
            "weight": _t([1, 1, 64, 32], layout="ROW_MAJOR"),
            "stats": _t([1, 1, 32, 128], mem=_shard("WIDTH_SHARDED", [[1, 0, 1, 0]], [32, 128])),
            "memory_config": dict(_fr_out, k="mem"),
        },
        "outs": [_t([1, 1, 32, 2048], "BFLOAT8_B", mem=_fr_out)],
    }
    # same op, ff_norm with residual, in-place output (memory_config null -> input memcfg -> SKIP_WRITE_BACK)
    _g = copy.deepcopy(ex["galaxy_fused_rms_attn"])
    _g["kwargs"]["residual_input_tensor"] = copy.deepcopy(_fr_in)
    _g["kwargs"]["memory_config"] = {"k": "lit", "v": None}
    _g["outs"] = [copy.deepcopy(_fr_in)]
    ex["galaxy_fused_rms_ff_res"] = _g
    _g2 = copy.deepcopy(_g)
    _g2["args"][0]["shape"][-1] = 1280
    _g2["args"][0]["mem"]["shard"]["grid"] = [[1, 0, 2, 4]]
    _g2["args"][1]["fields"]["compute_with_storage_grid_size"] = [2, 5]
    _g2["kwargs"]["residual_input_tensor"] = copy.deepcopy(_g2["args"][0])
    _g2["kwargs"]["weight"]["shape"] = [1, 1, 40, 32]
    _g2["outs"] = [copy.deepcopy(_g2["args"][0])]
    ex["galaxy_fused_rms_ff_res_1280"] = _g2
    # flux.2 VAE (tt_dit normalization.py:951): 2x2 mesh, axis 1, ring 2, C=256 G=16 (cpg 16 < 32), silu
    _dgn = {
        "op": "ttnn.experimental.dit_fused_distributed_groupnorm",
        "mesh": {"shape": [2, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": 3, "ring_size": 2},
        "args": [_t([1, 1, 8192, 256])],
        "kwargs": {
            "num_groups": {"k": "lit", "v": 16},
            "cluster_axis": {"k": "lit", "v": 1},
            "input_mask": _t([1, 16, 32, 32]),
            "weight": _t([1, 1, 8, 32], layout="ROW_MAJOR"),
            "bias": _t([1, 1, 8, 32], layout="ROW_MAJOR"),
            "persistent_output_buffer": {"k": "lit", "v": "stats buffer"},
            "activation": {"k": "lit", "v": "silu"},
        },
        "outs": [_t([1, 1, 8192, 256])],
    }
    ex["dit_gn_vae_ring2"] = _dgn
    _d2 = copy.deepcopy(_dgn)
    _d2["args"][0]["shape"] = [1, 1, 4096, 512]
    _d2["outs"][0]["shape"] = [1, 1, 4096, 512]
    _d2["kwargs"]["weight"]["shape"] = _d2["kwargs"]["bias"]["shape"] = [1, 1, 16, 32]
    ex["dit_gn_vae_ring2_c512"] = _d2  # cpg 32: different group-size CT flags
    ex["dit_gn_stats_buffer"] = {
        "op": "ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer",
        "mesh": {"shape": [2, 2], "skus": ["bh_quietbox_2"]},
        "multi_device": True,
        "ccl": {"cluster_axis": 1, "topology": "Linear", "num_links": 1, "dim": None, "ring_size": 2},
        "args": [
            _t([1, 1, 8192, 256]),
            {"k": "lit", "v": 16},
            {"k": "lit", "v": 1},
            {"k": "lit", "v": "mesh_device"},
        ],
        "kwargs": {},
        "outs": [{"k": "lit", "v": "stats buffer"}],
    }
    ex["unresolved"] = _rec("ttnn.rms_norm", [_t([1, 1, {"k": "expr", "v": "seq_len"}, 2048])])
    return ex


def _cores(rec):
    a = None
    try:
        a = _get(rec, "input_tensor")
    except Exception:
        return None
    if _is_t(a) and _sharded(a):
        return len(_grid_cores(_mem(a)["shard"]["grid"]))
    return None


if __name__ == "__main__":
    ex = _examples()
    keys = {}
    for name, r in ex.items():
        k = kernel_key(r)
        s = shrink(r)
        ks = kernel_key(s)
        assert ks == k, f"{name}: key changed\n  {k}\n  {ks}"
        assert _fits_8x4(s), name
        keys[name] = k
        a = _get(s, "input_tensor") if r["op"] not in HOST_ONLY_OPS else None
        shp = a["shape"] if _is_t(a) else None
        print(f"{name:34s} {k[0]:50s} shrunk={shp} cores={_cores(s)} notes={s.get('notes','')[:160]}")
    # near-duplicates collapse
    for a_, b_ in [
        ("qwen_decode_rms_ws_row", "qwen_decode_rms_ws_row_dup"),
        ("llama_prefill_rms_dram", "llama_prefill_rms_dram_dup"),
        ("vit_ln_dram", "vit_ln_dram_dup"),
        ("vae_gn_dram_tile", "vae_gn_dram_tile_dup"),
        ("sm_attn_scores_dram", "sm_attn_scores_dram_dup"),
    ]:
        assert keys[a_] == keys[b_], (a_, b_, keys[a_], keys[b_])
    # distinct things stay distinct
    assert keys["llama_decode_rms_ws_2stage"] != keys["qwen_decode_rms_ws_row"]
    assert keys["vit_ln_dram"] != keys["dit_ln_wide_large"]
    assert keys["unresolved"][0] == "UNRESOLVED"
    assert shrink(ex["unresolved"]) == ex["unresolved"]
    # core budgets
    assert _cores(shrink(ex["qwen_decode_rms_ws_row"])) == 2
    assert _cores(shrink(ex["llama_decode_rms_ws_2stage"])) == 4
    assert _cores(shrink(ex["sm_sharded_mask_bert"])) == 2
    assert _cores(shrink(ex["vae_gn_hs_rm"])) <= 2
    # dtype rule: MX only where LayerNormDeviceOperation accepts it, BFLOAT16 elsewhere
    q = shrink(ex["qwen_decode_rms_ws_row"])
    assert _get(q, "input_tensor")["dtype"] == MX and _get(q, "weight")["dtype"] == "BFLOAT16"
    sm = shrink(ex["sm_sharded_mask_bert"])
    assert _get(sm, "input_tensor")["dtype"] == "BFLOAT16" and "does not accept MX" in sm["notes"]
    gn = shrink(ex["vae_gn_hs_rm"])
    assert _get(gn, "input_mask")["dtype"] == "BFLOAT16"
    # granularity: user example 320x320 / 640x320 / 320x640 -> one case per op
    for op in ("ttnn.layer_norm", "ttnn.rms_norm", "ttnn.softmax"):
        ks = {kernel_key(_rec(op, [_t([1, 1, h, w])])) for h, w in ((320, 320), (640, 320), (320, 640))}
        assert len(ks) == 1, (op, ks)
    # no shrunk record keeps a block-float dtype
    for name, r in ex.items():
        assert not _has_bfp([shrink(r).get(k) for k in ("args", "kwargs", "outs")]), name
    # widths that do not select a code path are shrunk
    assert _get(shrink(ex["dit_ln_post"]), "input_tensor")["shape"][-1] == 256
    assert _get(shrink(ex["dit_fused_ln_ring4"]), "input_tensor")["shape"][-1] == 64
    assert _get(shrink(ex["dit_fused_rms_tp1"]), "input_tensor")["shape"][-1] == 3072  # 96 cols: streaming path
    assert _cores(shrink(ex["sd_gn_block_rm"])) <= 2
    assert _cores(shrink(ex["rms_nonrect_ws"])) == 2
    dg = shrink(ex["dit_gn_vae_ring2"])
    assert _get(dg, "input_tensor")["shape"] == [1, 1, 64, 32], _get(dg, "input_tensor")["shape"]
    assert _get(shrink(ex["dit_gn_vae_ring2_c512"]), "input_tensor")["shape"][-1] == 32
    assert keys["dit_gn_vae_ring2"] != keys["dit_gn_vae_ring2_c512"]
    assert keys["dit_gn_stats_buffer"][0] == "HOST_ONLY"
    sb = shrink(ex["dit_gn_stats_buffer"])
    assert _get(sb, "input_tensor")["shape"][-1] == 32
    assert sb["mesh"]["shape"] == [1, 2] and sb["ccl"]["ring_size"] == 2, sb["mesh"]
    assert sb["outs"][0]["shape"] == [1, 1, 2, 16], sb["outs"]  # C 32, G 1: 1 master, one 64 B stick
    fr = shrink(ex["galaxy_fused_rms_attn"])
    assert fr["mesh"]["shape"] == [1, 4] and fr["ccl"]["ring_size"] == 4 and fr["ccl"]["wraps"], fr["mesh"]
    assert _cores(fr) == 4 and _get(fr, "input_tensor")["dtype"] == "BFLOAT16"
    assert keys["galaxy_fused_rms_attn"][1:3] == ("Ring", "ring_even")
    assert keys["galaxy_fused_rms_ff_res"] == keys["galaxy_fused_rms_ff_res_1280"]
    assert keys["galaxy_fused_rms_ff_res"] != keys["galaxy_fused_rms_attn"]
    print(f"OK: {len(ex)} examples, {len(set(keys.values()))} distinct keys")
