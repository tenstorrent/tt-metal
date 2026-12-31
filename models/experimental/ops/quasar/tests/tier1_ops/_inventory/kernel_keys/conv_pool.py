# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kernel keys + shrinkers for the conv / pool family (static model of the QUASAR selection).

No ttnn / torch import: records are plain dicts (see ../SCHEMA.md).

kernel_key(record) -> tuple   (main device factory, (composite stage tuple), code-path flags ...)
shrink(record)     -> dict    smallest equivalent record (<= 2 cores where possible, always <= 8x4)

Every mainline conv / pool / halo factory builds legacy KernelDescriptor / CreateKernel kernels, which
throw "ComputeKernel is not supported on Quasar" (tt_metal/impl/kernels/kernel.hpp:880). On Quasar these
calls must run through the experimental/quasar fork (Metal 2.0 ProgramSpec factories, `*_metal2.cpp`
kernels), so ttnn.conv2d / conv1d / max_pool2d / avg_pool2d / fold / conv3d are keyed as their
ttnn.experimental.quasar.* twins. See conv_pool.md for the selection tables and C++ citations.
"""

from __future__ import annotations

import copy
import math

# ---------------------------------------------------------------------------------------------
# Quasar model constants
# ---------------------------------------------------------------------------------------------
GRID_X, GRID_Y = 8, 4  # tt-sim default compute grid
L1_ALIGN = 16  # hw/inc/internal/tt-2xx/quasar/noc/noc_parameters.h:500
QUASAR_L1 = 4 * 1024 * 1024
USABLE_L1 = int((QUASAR_L1 - 256 * 1024) * 0.95)  # free CB span estimate
TILE = 32
BFP = ("BFLOAT8_B", "BFLOAT4_B")
UNRESOLVED = "UNRESOLVED"

CONV2D_OPS = ["ttnn.conv2d", "ttnn.experimental.quasar.conv2d"]
CONV1D_OPS = ["ttnn.conv1d", "ttnn.experimental.quasar.conv1d"]
MAXPOOL_OPS = ["ttnn.max_pool2d", "ttnn.experimental.quasar.max_pool2d"]
AVGPOOL_OPS = ["ttnn.avg_pool2d", "ttnn.experimental.quasar.avg_pool2d"]
CONV3D_OPS = ["ttnn.experimental.conv3d", "ttnn.experimental.quasar.conv3d"]
CONV3D_PREP_OPS = ["ttnn.experimental.prepare_conv3d_weights", "ttnn.experimental.quasar.prepare_conv3d_weights"]
HOST_PREP_OPS = [
    "ttnn.prepare_conv_weights",
    "ttnn.prepare_conv_bias",
    "ttnn.experimental.quasar.prepare_conv_weights",
    "ttnn.experimental.quasar.prepare_conv_bias",
]
FOLD_OPS = ["ttnn.space_to_depth"]
NP_HALO_OPS = ["ttnn.experimental.neighbor_pad_halo"]
HALO_SCATTER_OPS = ["ttnn.experimental.halo_scatter"]

OPS = sorted(
    CONV2D_OPS
    + CONV1D_OPS
    + MAXPOOL_OPS
    + AVGPOOL_OPS
    + CONV3D_OPS
    + CONV3D_PREP_OPS
    + HOST_PREP_OPS
    + FOLD_OPS
    + NP_HALO_OPS
    + HALO_SCATTER_OPS
)

_POS = {
    "conv2d": [
        "input_tensor",
        "weight_tensor",
        "device",
        "in_channels",
        "out_channels",
        "batch_size",
        "input_height",
        "input_width",
        "kernel_size",
        "stride",
        "padding",
        "dilation",
        "groups",
    ],
    "conv1d": [
        "input_tensor",
        "weight_tensor",
        "device",
        "in_channels",
        "out_channels",
        "batch_size",
        "input_length",
        "kernel_size",
        "stride",
        "padding",
        "dilation",
        "groups",
    ],
    "max_pool2d": [
        "input_tensor",
        "batch_size",
        "input_h",
        "input_w",
        "channels",
        "kernel_size",
        "stride",
        "padding",
        "dilation",
        "ceil_mode",
    ],
    "avg_pool2d": [
        "input_tensor",
        "batch_size",
        "input_h",
        "input_w",
        "channels",
        "kernel_size",
        "stride",
        "padding",
        "ceil_mode",
        "count_include_pad",
        "divisor_override",
    ],
    "fold": ["input", "stride_h", "stride_w", "use_transpose_as_fold"],
    "conv3d": ["input_tensor", "weight_tensor"],
    "neighbor_pad_halo": ["input_tensor", "halo_buffer"],
    "halo_scatter": ["compact_buffer", "interior_src"],
}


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


def _auto_slice(rec):
    """The slice type conv picks when none is given: conv1d rejects DRAM_HEIGHT (height is always 1, conv1d.cpp:81)."""
    return "DRAM_WIDTH" if _family(rec["op"]) == "conv1d" else "DRAM_HEIGHT"


def _family(op):
    for fam, lst in (
        ("conv2d", CONV2D_OPS),
        ("conv1d", CONV1D_OPS),
        ("max_pool2d", MAXPOOL_OPS),
        ("avg_pool2d", AVGPOOL_OPS),
        ("conv3d", CONV3D_OPS),
        ("conv3d_prep", CONV3D_PREP_OPS),
        ("host_prep", HOST_PREP_OPS),
        ("fold", FOLD_OPS),
        ("neighbor_pad_halo", NP_HALO_OPS),
        ("halo_scatter", HALO_SCATTER_OPS),
    ):
        if op in lst:
            return fam
    return None


def _raw(rec, name):
    names = _POS.get(_family(rec["op"]), [])
    args = rec.get("args") or []
    if name in names and names.index(name) < len(args):
        return args[names.index(name)]
    return (rec.get("kwargs") or {}).get(name)


def _setv(rec, name, val):
    names = _POS.get(_family(rec["op"]), [])
    args = rec.get("args") or []
    if name in names and names.index(name) < len(args):
        args[names.index(name)] = val
    else:
        rec.setdefault("kwargs", {})[name] = val


def _val(v, default=None):
    """Decode an encoded value to a python value (tensor/cfg dicts returned as-is)."""
    if v is None:
        return default
    if isinstance(v, dict):
        k = v.get("k")
        if k == "expr":
            raise _Unresolved(v.get("v"))
        if k in ("lit", "dtype", "layout"):
            return default if v.get("v") is None else v.get("v")
        if k == "acts":
            return v.get("v")
        return v
    return v


def _get(rec, name, default=None):
    return _val(_raw(rec, name), default)


def _is_t(v):
    return isinstance(v, dict) and v.get("k") == "t"


def _cfg_fields(v):
    if isinstance(v, dict) and v.get("k") == "cfg":
        return dict(v.get("fields") or {})
    return {}


def _mem(t):
    if t is None:
        return None
    return t.get("mem")


def _mlayout(m):
    return (m or {}).get("layout") or "INTERLEAVED"


def _mbuf(m):
    return (m or {}).get("buffer") or "DRAM"


def _sharded(m):
    return m is not None and _mlayout(m) not in ("INTERLEAVED", None)


def _grid_bbox(grid):
    xs0 = min(g[0] for g in grid)
    ys0 = min(g[1] for g in grid)
    xs1 = max(g[2] for g in grid)
    ys1 = max(g[3] for g in grid)
    return xs1 - xs0 + 1, ys1 - ys0 + 1


def _grid_ncores(grid):
    s = set()
    for x0, y0, x1, y1 in grid:
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                s.add((x, y))
    return len(s)


def _pair(v, n=2):
    if isinstance(v, (list, tuple)):
        v = list(v)
        if len(v) == 1:
            return v * n
        return v
    return [v] * n


def _cdiv(a, b):
    return -(-a // b)


def _rup(a, b):
    return _cdiv(a, b) * b


def _bfp(d):
    return d in BFP


def _act_name(a):
    """Fused activation -> canonical name (None if absent)."""
    if a in (None, "None", "", False):
        return None
    if isinstance(a, dict):
        a = a.get("v") or a.get("op_type") or str(a)
    if isinstance(a, (list, tuple)):
        a = a[0] if a else None
        if a is None:
            return None
    s = str(a).upper()
    if "(" in s:
        s = s[s.index("(") + 1 :].split(")")[0]
    s = s.replace("UNARYOPTYPE.", "").replace("UNARYWITHPARAM", "").strip(" ,'\"")
    return s.split(",")[0].strip() or None


# ---------------------------------------------------------------------------------------------
# conv2d_utils.cpp ports (parallel config)
# ---------------------------------------------------------------------------------------------
def _fcld(num, start):  # find_closest_largest_divisor  conv2d_utils.cpp:55
    d = start
    while d > 1 and num % d:
        d -= 1
    return max(d, 1)


def _fcld2(n1, n2, start):  # conv2d_utils.cpp:63
    d = start
    while d > 1 and (n1 % d or n2 % d):
        d -= 1
    return max(d, 1)


def _fcld_pad(num, start):  # conv2d_utils.cpp:71
    d = start
    p = _rup(num, d)
    while d > 1 and (p - num) >= p // d:
        d -= 1
        p = _rup(num, d)
    return max(d, 1)


def _fcld_pad_mult(num, start, mult):  # conv2d_utils.cpp:81
    d = start
    p = _rup(num, d * mult)
    while (p - num) >= p // d and d > 1:
        d -= 1
        p = _rup(num, d * mult)
    return max(d, 1)


def _parallel_config(layout, B, cin, hout, wout, cout, align, orient="ROW_MAJOR", chan_pad=True, abh_override=0):
    """determine_parallel_config (conv2d_utils.cpp:171-240) on the 8x4 grid -> (n_nhw, n_c, ncores)."""
    out_nhw_nt = _cdiv(B * hout * wout, TILE)
    out_c_nt = _cdiv(cout, TILE)
    abh_nt = 1 if not abh_override else max(abh_override // TILE, 1)
    if layout == "HEIGHT_SHARDED":
        n = _fcld_pad_mult(out_nhw_nt, GRID_X * GRID_Y, abh_nt)
        return n, 1, n
    if layout == "BLOCK_SHARDED":
        in_c_blocks = _cdiv(cin, align)
        col = orient == "COL_MAJOR"
        n = _fcld_pad_mult(out_nhw_nt, GRID_X if col else GRID_Y, abh_nt)
        start_c = GRID_Y if col else GRID_X
        c = _fcld_pad(in_c_blocks, start_c) if chan_pad else _fcld2(out_c_nt, in_c_blocks, start_c)
        return n, c, n * c
    if layout == "WIDTH_SHARDED":
        c_nt = _cdiv(cin, TILE)
        c = _fcld_pad(c_nt, GRID_X * GRID_Y) if chan_pad else _fcld(c_nt, GRID_X * GRID_Y)
        return 1, c, c
    raise ValueError(layout)


def _input_channels_alignment(layout, in_layout, mm, shard_w=None):
    """get_input_channels_alignment (conv2d_utils.cpp:93-125)."""
    if not mm and layout != "WIDTH_SHARDED" and in_layout == "ROW_MAJOR":
        if shard_w is not None:
            for a in (32, 16, 8):
                if shard_w % a == 0:
                    return a
            return 32
        return L1_ALIGN // 2
    return TILE


# ---------------------------------------------------------------------------------------------
# conv2d / conv1d parsing
# ---------------------------------------------------------------------------------------------
_SLICE_ALIASES = {
    "L1_FULL": "L1_FULL",
    "CONV2DL1FULL": "L1_FULL",
    "L1FULL": "L1_FULL",
    "DRAM_HEIGHT": "DRAM_HEIGHT",
    "CONV2DDRAMSLICEHEIGHT": "DRAM_HEIGHT",
    "DRAMSLICEHEIGHT": "DRAM_HEIGHT",
    "DRAM_WIDTH": "DRAM_WIDTH",
    "CONV2DDRAMSLICEWIDTH": "DRAM_WIDTH",
    "DRAMSLICEWIDTH": "DRAM_WIDTH",
}


def _slice_cfg(rec):
    v = _raw(rec, "slice_config")
    if v is None:
        return None
    if isinstance(v, dict) and v.get("k") == "cfg":
        f = v.get("fields") or {}
        st = str(f.get("slice_type", "DRAM_HEIGHT")).split(".")[-1].upper().replace("SLICETYPE", "")
        return {"type": _SLICE_ALIASES.get(st, st), "n": int(f.get("num_slices") or 0)}
    lv = _val(v)
    if lv is None:
        return None
    s = str(lv)
    # tt_dit records "Conv2dSliceConfig(DRAMSliceWidth) if slice_params table hit else None": on a DRAM
    # input both alternatives take conv2d_DRAM with an auto slice count, so they key identically.
    if "if" in s and "else None" in s:
        return {"type": "DRAM_AUTO", "n": 0}
    up = s.upper()
    for k, t in _SLICE_ALIASES.items():
        if k in up.replace("_", "") or k in up:
            return {"type": t, "n": 0}
    return {"type": "DRAM_AUTO", "n": 0}


def _conv_params(rec):
    fam = _family(rec["op"])
    t = _raw(rec, "input_tensor")
    if not _is_t(t):
        raise _Unresolved("input")
    P = {"t": t}
    P["cin"] = int(_get(rec, "in_channels"))
    P["cout"] = int(_get(rec, "out_channels"))
    P["B"] = int(_get(rec, "batch_size", 1))
    if fam == "conv1d":
        P["H"] = 1
        P["W"] = int(_get(rec, "input_length"))
        k = _get(rec, "kernel_size")
        s = _get(rec, "stride", 1)
        p = _get(rec, "padding", 0)
        d = _get(rec, "dilation", 1)
        k = k[0] if isinstance(k, (list, tuple)) else k
        s = s[0] if isinstance(s, (list, tuple)) else s
        d = d[0] if isinstance(d, (list, tuple)) else d
        P["k"] = [1, int(k)]
        P["s"] = [1, int(s)]
        P["d"] = [1, int(d)]
        if isinstance(p, (list, tuple)):
            P["p"] = [0, 0, int(p[0]), int(p[1])]
        else:
            P["p"] = [0, 0, int(p), int(p)]
    else:
        P["H"] = int(_get(rec, "input_height"))
        P["W"] = int(_get(rec, "input_width"))
        P["k"] = [int(x) for x in _pair(_get(rec, "kernel_size"))]
        P["s"] = [int(x) for x in _pair(_get(rec, "stride", [1, 1]))]
        P["d"] = [int(x) for x in _pair(_get(rec, "dilation", [1, 1]))]
        p = _get(rec, "padding", [0, 0])
        p = _pair(p)
        P["p"] = [int(p[0]), int(p[0]), int(p[1]), int(p[1])] if len(p) == 2 else [int(x) for x in p]
    P["groups"] = int(_get(rec, "groups", 1) or 1)
    b = _raw(rec, "bias_tensor")
    P["bias"] = b is not None and not (isinstance(b, dict) and b.get("k") == "lit" and b.get("v") is None)
    cc = _cfg_fields(_raw(rec, "conv_config"))
    if _raw(rec, "conv_config") is not None and not cc and _val(_raw(rec, "conv_config")) is not None:
        raise _Unresolved("conv_config")
    P["cc"] = cc
    P["comp"] = _cfg_fields(_raw(rec, "compute_config"))
    P["slice"] = _slice_cfg(rec)
    mc = _raw(rec, "memory_config")
    P["memcfg"] = mc if isinstance(mc, dict) and mc.get("k") == "mem" else None
    dt = _raw(rec, "dtype")
    P["dtype"] = _val(dt) if dt is not None else t.get("dtype")
    return P


def _cc(P, name, default=None):
    v = P["cc"].get(name, default)
    return default if v is None else v


def _bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1")
    return bool(v)


def _out_hw(H, W, k, s, p, d):
    oh = (H + p[0] + p[1] - d[0] * (k[0] - 1) - 1) // s[0] + 1
    ow = (W + p[2] + p[3] - d[1] * (k[1] - 1) - 1) // s[1] + 1
    return oh, ow


def _mm_conv(k, s, p, d, shard_layout):
    # use_matmul_for_1x1_conv  conv2d_utils.cpp:553-564
    return k == [1, 1] and s == [1, 1] and p == [0, 0, 0, 0] and d == [1, 1] and shard_layout != "WIDTH_SHARDED"


def _is_dw1d(groups, cin, cout, kh, H, bias):  # conv2d_utils.cpp:569-580
    return groups == cin and groups == cout and kh == 1 and H == 1 and not bias


def _conv_l1_estimate(layout, B, H, W, cin, cout, k, s, oh, ow, abh=0):
    """Rough per-core L1 bytes of conv2d_L1 (stand-in for calculate_L1_usage_for_conv_op)."""
    try:
        n, c, ncores = _parallel_config(layout, B, cin, oh, ow, cout, 8 if layout != "WIDTH_SHARDED" else 32)
    except Exception:
        return 1 << 40, 0
    out_rows = _rup(_cdiv(B * oh * ow, n), TILE) if layout != "WIDTH_SHARDED" else B * oh * ow
    in_rows = out_rows * s[0] * s[1] + (k[0] - 1) * W if layout != "WIDTH_SHARDED" else B * H * W
    cin_c = _rup(_cdiv(cin, c), 8)
    cout_c = _rup(_cdiv(cout, c if layout != "HEIGHT_SHARDED" else 1), TILE)
    halo = in_rows * cin_c * 2
    act = min(out_rows, 128 if not abh else abh) * k[1] * cin_c * 2 * 2
    wts = k[1] * _rup(cin_c, TILE) * cout_c * 2 * (k[0] if layout == "WIDTH_SHARDED" else 1)
    out = out_rows * cout_c * 2
    return halo + act + wts + out + in_rows * cin_c * 2, ncores


def _auto_shard(B, H, W, cin, cout, k, s, oh, ow, mm, dw1d, abh):
    """determine_conv_config_for_auto_shard(_qsr) (conv2d_utils.cpp:1232-1327, QX conv2d.cpp:478-563).

    ESTIMATE: L1 sizes use _conv_l1_estimate, not the real CB model."""
    if dw1d:
        return "HEIGHT_SHARDED"
    h, _ = _conv_l1_estimate("HEIGHT_SHARDED", B, H, W, cin, cout, k, s, oh, ow, abh)
    b, bc = _conv_l1_estimate("BLOCK_SHARDED", B, H, W, cin, cout, k, s, oh, ow, abh)
    w, _ = _conv_l1_estimate("WIDTH_SHARDED", B, H, W, cin, cout, k, s, oh, ow, abh)
    win, best = "HEIGHT_SHARDED", h
    if b < best and bc >= GRID_X:
        win, best = "BLOCK_SHARDED", b
    if w < best and not mm:
        win, best = "WIDTH_SHARDED", w
    return win


def _fold_applies(P, in_mem, in_layout):
    """auto_enable_kernel_folding (conv2d_utils.cpp:1445-1478)."""
    ef = P["cc"].get("enable_kernel_stride_folding")
    k, s, d, p = P["k"], P["s"], P["d"], P["p"]
    if ef is not None:
        return _bool(ef) and (s[0] > 1 or s[1] > 1)
    if s != k or s == [1, 1] or d != [1, 1]:
        return False
    if (P["H"] + p[0] + p[1]) % s[0] or (P["W"] + p[2] + p[3]) % s[1]:
        return False
    zero = p == [0, 0, 0, 0]
    is_dram = in_mem is None or _mbuf(in_mem) == "DRAM"  # host tensors fold after to_device(DRAM)
    return (is_dram and (in_layout == "ROW_MAJOR" or zero)) or _mlayout(in_mem) == "HEIGHT_SHARDED"


def _conv_key(rec, aux=None):
    """Quasar composite model of ttnn.experimental.quasar.conv2d (QX/conv2d/conv2d.cpp:2070-2194)."""
    P = _conv_params(rec)
    t = P["t"]
    in_mem = _mem(t)
    in_layout = t.get("layout", "ROW_MAJOR")
    stages = []
    shard_layout = _cc(P, "shard_layout")
    shard_layout = str(shard_layout).split(".")[-1] if shard_layout else None
    k, s, d, p = list(P["k"]), list(P["s"]), list(P["d"]), list(P["p"])
    H, W, cin, B, cout = P["H"], P["W"], P["cin"], P["B"], P["cout"]

    # ---- execution path (conv2d_utils.cpp:1624-1643) ----
    sl = P["slice"]
    in_l1 = in_mem is not None and _mbuf(in_mem) == "L1"
    if sl is not None and sl["type"] == "L1_FULL":
        path = "L1"
    elif sl is None and in_l1:
        path = "L1"
    else:
        path = "DRAM"

    # ---- fold (conv2d_utils.cpp:1480-1528) ----
    mm = _mm_conv(k, s, p, d, shard_layout)
    if _fold_applies(P, in_mem, in_layout):
        stages.append("fold")
        H, W = (H + p[0] + p[1]) // s[0], (W + p[2] + p[3]) // s[1]
        cin = cin * s[0] * s[1]
        mm = k == s
        k = [_cdiv(k[0], s[0]), _cdiv(k[1], s[1])]
        s, p = [1, 1], [0, 0, 0, 0]
        in_mem, in_layout = {"layout": "INTERLEAVED", "buffer": "DRAM"}, "ROW_MAJOR"
    oh, ow = _out_hw(H, W, k, s, p, d)
    out_layout = str(_cc(P, "output_layout", "TILE")).split(".")[-1]

    if path == "DRAM" and not mm:
        # conv2d_DRAM (QX conv2d.cpp:1902-2066): TILE -> RM (QX to_layout), op_slicing::run_sliced_op
        if in_layout != "ROW_MAJOR":
            stages.append("to_layout(RM)")
        in_layout = "ROW_MAJOR"
        n = sl["n"] if sl is not None else 0
        if n <= 0:  # determine_slice_config (auto): ESTIMATE
            lay = shard_layout or _auto_shard(B, H, W, cin, cout, k, s, oh, ow, False, False, 0)
            est, _ = _conv_l1_estimate(lay, B, H, W, cin, cout, k, s, oh, ow)
            n = 1 if est <= USABLE_L1 else max(2, _cdiv(est, USABLE_L1))
        sliced = n > 1
        if sliced:
            stype = sl["type"] if sl is not None and sl["type"] in ("DRAM_HEIGHT", "DRAM_WIDTH") else _auto_slice(rec)
            if stype == "DRAM_HEIGHT":
                n = min(n, oh)
                H_s = _cdiv(H, n) + (k[0] - 1) * d[0]
                oh_s, ow_s, W_s = _cdiv(oh, n), ow, W
            else:
                n = min(n, ow)
                W_s = _cdiv(W, n) + (k[1] - 1) * d[1]
                oh_s, ow_s, H_s = oh, _cdiv(ow, n), H
            sliced = n > 1
        if sliced:
            stages.append("padded_slice(RM)")
            in_sharded_layout = shard_layout or _auto_shard(B, H_s, W_s, cin, cout, k, s, oh_s, ow_s, False, False, 0)
            inner = _conv_core(
                P,
                stages,
                B,
                H_s,
                W_s,
                cin,
                cout,
                k,
                s,
                p,
                d,
                oh_s,
                ow_s,
                "ROW_MAJOR",
                None,
                in_sharded_layout,
                False,
                "TILE",
                pre_sharded=True,
                aux=aux,
            )
            if out_layout == "ROW_MAJOR":
                if inner[1] == "WIDTH_SHARDED":
                    stages.append("s2i(L1)")
                stages.append("untilize")
            stages.append("slice_write")
            return (inner[0], tuple(stages)) + inner[2:] + ("DRAM:sliced",)
        # single slice: run_L1_op on the full (DRAM interleaved RM) input, then to DRAM interleaved
        inner = _conv_core(
            P,
            stages,
            B,
            H,
            W,
            cin,
            cout,
            k,
            s,
            p,
            d,
            oh,
            ow,
            "ROW_MAJOR",
            {"layout": "INTERLEAVED", "buffer": "DRAM"},
            shard_layout,
            False,
            "TILE",
            aux=aux,
        )
        stages.append("s2i(DRAM)")
        return (inner[0], tuple(stages)) + inner[2:] + ("DRAM:single",)

    inner = _conv_core(
        P, stages, B, H, W, cin, cout, k, s, p, d, oh, ow, in_layout, in_mem, shard_layout, mm, out_layout, aux=aux
    )
    if P["memcfg"] is not None:
        tgt = _mlayout(P["memcfg"])
        produced = inner[1]
        if tgt == "INTERLEAVED" and produced != "INTERLEAVED":
            stages.append("s2i(%s)" % _mbuf(P["memcfg"]))
        elif tgt != produced and tgt != "INTERLEAVED":
            stages.append("reshard")
    return (inner[0], tuple(stages)) + inner[2:] + ("L1",)


def _conv_core(
    P,
    stages,
    B,
    H,
    W,
    cin,
    cout,
    k,
    s,
    p,
    d,
    oh,
    ow,
    in_layout,
    in_mem,
    shard_layout,
    mm,
    out_layout,
    pre_sharded=False,
    aux=None,
):
    """conv2d_L1 (QX conv2d.cpp:622-1518). Appends composite stages, returns
    (factory, produced_layout, flags...)."""
    cc = P["cc"]
    dw1d = _is_dw1d(P["groups"], cin, cout, k[0], H, P["bias"])
    act = _act_name(cc.get("activation"))
    act_tok = None if act is None else ("pack_relu" if act == "RELU" else "ACTIVATION:" + act)
    fp32 = _bool(P["comp"].get("fp32_dest_acc_en", False))
    abh = int(cc.get("act_block_h_override") or 0)
    full_inner = _bool(cc.get("full_inner_dim", False))
    cfg_dram = _bool(cc.get("config_tensors_in_dram", False))
    rino = _bool(cc.get("reshard_if_not_optimal", False))
    transpose = _bool(cc.get("transpose_shards", False))
    orient = "COL_MAJOR" if transpose else "ROW_MAJOR"
    on_device = in_mem is not None
    in_sh = _sharded(in_mem) if on_device else False

    # QX conv2d.cpp:687-695: 1x1 matmul conv on a WS input without shard_layout -> DRAM interleaved
    if mm and shard_layout is None and in_sh and _mlayout(in_mem) == "WIDTH_SHARDED":
        stages.append("s2i(DRAM)")
        in_mem, in_sh = {"layout": "INTERLEAVED", "buffer": "DRAM"}, False

    auto = False
    if pre_sharded:
        layout = shard_layout
        n_nhw, n_c, ncores = _parallel_config(
            layout, B, cin, oh, ow, cout, _input_channels_alignment(layout, "ROW_MAJOR", mm), orient, not mm, abh
        )
        need = False
    else:
        if not in_sh and shard_layout is None:
            shard_layout = _auto_shard(B, H, W, cin, cout, k, s, oh, ow, mm, dw1d, abh)
            auto = True
        # get_conv_padded_input_shape_and_mem_config (conv2d_utils.cpp:699-847)
        need = not on_device or not in_sh
        if in_sh:
            layout = _mlayout(in_mem)
            sh = in_mem.get("shard") or {}
            grid = sh.get("grid") or [[0, 0, 0, 0]]
            shape = sh.get("shape") or [TILE, cin]
            o = sh.get("orientation", "ROW_MAJOR")
            gx, gy = _grid_bbox(grid)
            if layout == "HEIGHT_SHARDED":
                n_nhw, n_c = _grid_ncores(grid), 1
            elif layout == "WIDTH_SHARDED":
                n_nhw, n_c = 1, _grid_ncores(grid)
            else:
                n_nhw, n_c = (gx, gy) if o == "COL_MAJOR" else (gy, gx)
            align = _input_channels_alignment(layout, in_layout, mm, shape[1])
            if layout != "BLOCK_SHARDED" and o != "ROW_MAJOR":
                need = True
            if shape[1] % align:
                need = True
            if mm and layout == "BLOCK_SHARDED" and cin != n_c * shape[1]:
                need, shard_layout = True, "BLOCK_SHARDED"
            if mm and shape[0] % TILE:
                need = True
            target = shard_layout or layout
            if (rino or need) and target != layout:
                need = True
            if rino and not need:
                need = None  # "maybe": reshard only if the optimal grid differs from the input grid
            if need:
                layout = target
                n_nhw, n_c, ncores = _parallel_config(
                    layout, B, cin, oh, ow, cout, _input_channels_alignment(layout, in_layout, mm), orient, not mm, abh
                )
            else:
                ncores = n_nhw * n_c
        else:
            layout = shard_layout
            n_nhw, n_c, ncores = _parallel_config(
                layout, B, cin, oh, ow, cout, _input_channels_alignment(layout, in_layout, mm), orient, not mm, abh
            )
        # shard_or_reshard_tensor_if_required_qsr (QX conv2d.cpp:150-258)
        if need or need is None:
            auto_mm = auto and mm
            if on_device:
                if mm and in_layout == "ROW_MAJOR" and layout != "HEIGHT_SHARDED":
                    stages.append("tilize")  # #13979 workaround (QX tilize / to_layout)
                    in_layout = "TILE"
                if not auto_mm:
                    if need is None:
                        stages.append("reshard(if_not_optimal)")
                    else:
                        stages.append("reshard" if in_sh else "i2s(%s)" % _mbuf(in_mem))
            # host input: host-side pad + to_device(sharded or DRAM) -> no device program
            if auto_mm:
                layout = "INTERLEAVED"
    if aux is not None:
        aux["cores"] = ncores if layout != "INTERLEAVED" else 2
        aux["layout"] = layout
        aux["n_nhw"], aux["n_c"] = (n_nhw, n_c) if layout != "INTERLEAVED" else (1, 1)

    if mm:
        # 1x1 conv -> quasar matmul::linear (QX conv2d.cpp:1428-1505)
        if in_layout != "TILE":
            stages.append("tilize")
        if layout == "INTERLEAVED":
            fac = "qsr::MatmulUnifiedProgramFactory"
        elif layout == "HEIGHT_SHARDED":
            fac = "qsr::MatmulMultiCoreReuseMcast1DProgramFactory(mcast_in1)"
        else:
            fac = "qsr::MatmulMultiCoreReuseMcast2DProgramFactory"
        stages.append(fac)
        kspill = False
        if layout == "HEIGHT_SHARDED":  # QX conv2d.cpp:1460-1475 (512-tile single-block cap, 4 MB bank)
            full_k = _cdiv(_rup(cin, TILE), TILE)
            kspill = _cdiv(cout, TILE) * full_k > 512
        # mcast sender/receiver kernel sets only exist along a dim with > 1 core
        if layout == "HEIGHT_SHARDED":
            mc = (("mcast_in1", n_nhw > 1),)
        elif layout == "INTERLEAVED":
            mc = ()
        else:
            mc = (("mcast_in0", n_c > 1), ("mcast_in1", n_nhw > 1))
        return (fac, layout, ("act", act), ("bias", P["bias"]), ("kspill", kspill), ("fp32acc", fp32)) + mc

    # halo (QX conv2d.cpp:1308-1336)
    padded = any(p)
    if layout != "WIDTH_SHARDED" or in_layout != "ROW_MAJOR" or padded:
        stages.append(
            "halo[%s,%s,%s%s]"
            % (
                "RM" if in_layout == "ROW_MAJOR" else "TILE",
                {"HEIGHT_SHARDED": "HS", "BLOCK_SHARDED": "BS", "WIDTH_SHARDED": "WS"}[layout],
                "pad" if (padded or cfg_dram) else "nopad",
                ",cfg_dram" if cfg_dram else "",
            )
        )
    if layout == "WIDTH_SHARDED":
        fac = "qsr::Conv2dWidthShardedProgramFactory"
        stages.append(fac)
        out_c = _fcld_pad(_cdiv(cout, TILE), GRID_X * GRID_Y)
        flags = (
            ("untilize_out", out_layout == "ROW_MAJOR"),
            ("packer_untilize", out_layout == "ROW_MAJOR" and _cdiv(cout, TILE) // max(out_c, 1) <= 8),
            ("act", act_tok),
            ("bias", P["bias"]),
            ("skip_mcast", n_c == 1 and out_c == 1),
            ("cfg_dram", cfg_dram),
            ("fp32acc", fp32),
        )
        return (fac, layout) + flags

    fac = "qsr::Conv2dShardedProgramFactory"
    stages.append(fac)
    bs = layout == "BLOCK_SHARDED"
    if bs:
        out_c = _fcld_pad(_cdiv(cout, TILE), GRID_Y if orient == "COL_MAJOR" else GRID_X)
    else:
        out_c = 1
    wblk = _cdiv(_rup(cout, out_c * TILE), TILE) // out_c
    # QX sharded factory: slice_inner_dim :751 (activation reuse forced off :637), in0_num_blocks_w :990
    if dw1d:
        nbw = 1
    else:
        nbw = (n_c if bs else 1) * (k[0] if not full_inner else 1)
    packer_l1 = _bool(P["comp"].get("packer_l1_acc", False)) and ((P["bias"] and nbw > 1) or nbw > 2)
    if bs:
        skip_act = n_c == 1 and out_c == 1
        skip_w = n_nhw == 1
    else:
        skip_act = skip_w = (n_nhw * 1) == 1
    flags = (
        ("scheme", "BS" if bs else "HS"),
        ("dw1d", dw1d),
        ("untilize_out", out_layout == "ROW_MAJOR"),
        ("packer_untilize", out_layout == "ROW_MAJOR" and wblk <= 8),
        ("act", act_tok),
        ("bias", P["bias"]),
        ("spill", nbw > 1),
        ("packer_l1_acc", packer_l1),
        ("skip_act_mcast", skip_act if bs else None),
        ("skip_weights_mcast", skip_w),
        ("check_skip_compute", bs and n_c != out_c),
        ("cfg_dram", cfg_dram),
        ("fp32acc", fp32),
    )
    return (fac, layout) + flags


# ---------------------------------------------------------------------------------------------
# pools
# ---------------------------------------------------------------------------------------------
def _pool_key(rec, aux=None):
    fam = _family(rec["op"])
    t = _raw(rec, "input_tensor")
    if not _is_t(t):
        raise _Unresolved("input")
    is_avg = fam == "avg_pool2d"
    B = int(_get(rec, "batch_size"))
    H, W = int(_get(rec, "input_h")), int(_get(rec, "input_w"))
    C = int(_get(rec, "channels"))
    k = [int(x) for x in _pair(_get(rec, "kernel_size"))]
    s = [int(x) for x in _pair(_get(rec, "stride", k))]
    p = _pair(_get(rec, "padding", [0, 0]))
    p = [p[0], p[0], p[1], p[1]] if len(p) == 2 else list(p)
    dil = [int(x) for x in _pair(_get(rec, "dilation", [1, 1]) or [1, 1])]
    ceil_mode = _bool(_get(rec, "ceil_mode", False))
    cip = _bool(_get(rec, "count_include_pad", True))
    div = _get(rec, "divisor_override", None)
    ri = _bool(_get(rec, "return_indices", False))
    out_layout = str(_get(rec, "output_layout", "ROW_MAJOR")).split(".")[-1]
    out_dt = _get(rec, "dtype", "BFLOAT16")
    in_layout = t.get("layout", "ROW_MAJOR")
    m = _mem(t)
    applied = _get(rec, "applied_shard_scheme", None)
    applied = str(applied).split(".")[-1] if applied else None
    in_cfg_dram = _bool(_get(rec, "config_tensor_in_dram", False))
    stages = []
    sl = _get(rec, "dram_slice_config", None)
    # determine_pool2d_execution_path (QX generic_pools.cpp:993-1012)
    l1 = m is not None and _mbuf(m) == "L1"
    if not (l1 or ri):
        stages.append("DRAM_sliced(padded_slice>...>slice_write)")
    if _sharded(m):
        layout = _mlayout(m)
        sh = m.get("shard") or {}
        grid = sh.get("grid") or [[0, 0, 0, 0]]
        gx, gy = _grid_bbox(grid)
        nc = 1 if layout == "HEIGHT_SHARDED" else (_grid_ncores(grid) if layout == "WIDTH_SHARDED" else gx)
        ncores = _grid_ncores(grid)
    else:
        # auto: determine_pool_config_for_auto_shard (pool_utils.cpp:426-533) -> HS unless HS footprint is larger
        layout = applied or "HEIGHT_SHARDED"
        oh, ow = _out_hw(H, W, k, s, p, dil)
        a = TILE if in_layout == "TILE" else 8
        n_nhw, nc, ncores = _parallel_config(layout, B, C, oh, ow, C, a, "ROW_MAJOR", False)
        stages.append("i2s(%s)" % _mbuf(m))
    if aux is not None:
        aux["cores"] = ncores
    stages.append(
        "halo[%s,%s,%s]"
        % (
            "RM" if in_layout == "ROW_MAJOR" else "TILE",
            {"HEIGHT_SHARDED": "HS", "BLOCK_SHARDED": "BS", "WIDTH_SHARDED": "WS"}[layout],
            "pad" if (any(p) or ceil_mode or in_cfg_dram) else "nopad",
        )
    )
    fac = "qsr::Pool2D::MultiCore"
    stages.append(fac + ("[mpwi]" if ri else ""))
    # pool_utils.cpp:171-196, QX pool_multi_core_program_factory.cpp:614-622
    cps = C / nc
    in_ntiles = math.ceil(cps / TILE)
    last_partial = (C // nc) % TILE != 0 and (C // nc) % TILE <= 16
    max_rows = 16 if last_partial else TILE
    large = k[0] * k[1] > max_rows
    cap = 1 if ri else (4 if (is_avg and large) else 8)
    wide = in_ntiles > cap
    one_scalar = (not is_avg) or div is not None or (not ceil_mode and (cip or (p[0] + p[1] == 0 and p[2] + p[3] == 0)))
    zero_pages = out_layout == "TILE" and _bfp(out_dt)
    return (
        fac,
        tuple(stages),
        ("pool", "avg" if is_avg else "max"),
        ("scheme", layout),
        ("in_tiled", in_layout == "TILE"),
        ("out_tiled", out_layout == "TILE"),
        ("large_kernel", large),
        ("last_tile_partial", last_partial),
        ("wide_reduction", wide),
        ("one_scalar_per_core", one_scalar),
        ("return_indices", ri),
        ("zero_pages", zero_pages),
        ("cfg_dram", in_cfg_dram),
    )


# ---------------------------------------------------------------------------------------------
# fold / conv3d / prep / neighbor-pad halo
# ---------------------------------------------------------------------------------------------
def _fold_key(rec, aux=None):
    """ttnn.space_to_depth on Quasar = QX/fold/fold.cpp:405-660 (mainline fold factories are legacy kernels)."""
    t = _raw(rec, "input")
    if not _is_t(t):
        raise _Unresolved("input")
    m = _mem(t)
    pad = _get(rec, "padding", None)
    padded = bool(pad) and any(int(x) for x in (pad if isinstance(pad, (list, tuple)) else [pad]))
    if _bool(_get(rec, "use_transpose_as_fold", False)):
        if _sharded(m):
            # fold_with_transpose_sharded_ (fold.cpp:155-284): pad>transpose(hc)>pad>transpose(hw)>...>slice
            st = ("pad", "transpose(2,3)", "pad", "transpose(1,2)", "transpose(2,3)", "transpose(1,2)", "slice")
            return ("qsr::fold_with_transpose_sharded", st, _mlayout(m), t.get("layout"), ("pad", padded))
        st = (("pad",) if padded else ()) + (
            "transpose(1,3)",
            "reshape",
            "transpose(2,3)",
            "reshape",
            "transpose(1,2)",
            "slice",
        )
        return ("qsr::fold_with_transpose", st, t.get("layout"), ("pad", padded))
    if _bool(_get(rec, "input_is_nhwc", False)) or (_sharded(m) and _mbuf(m) == "L1"):
        return ("qsr::FoldMultiCore", ("i2s/halo", "FoldMultiCore"), _mlayout(m), t.get("layout"), ("pad", padded))
    return ("qsr::FoldMultiCoreDRAM", (("pad",) if padded else ()) + ("FoldMultiCoreDRAM",), t.get("layout"))


def _conv3d_key(rec, aux=None):
    """QX/conv3d (Conv3dProgramFactory only, conv3d_device_operation.hpp:26); kernels reader_vol2col /
    compute / writer; code-path CTAs/defines: HALO_MODE (:842), has_reduction (C_in blocks > 1, :412),
    spatial reuse (:118), mask mode, operand split, share_weights (groups)."""
    t = _raw(rec, "input_tensor")
    if not _is_t(t):
        raise _Unresolved("input")
    cfg = _cfg_fields(_raw(rec, "config"))
    k = [int(x) for x in _get(rec, "kernel_size")]
    pad = [int(x) for x in _get(rec, "padding", [0, 0, 0])]
    dil = [int(x) for x in _get(rec, "dilation", [1, 1, 1]) or [1, 1, 1]]
    cin = int(t["shape"][-1])
    cib = int(cfg.get("C_in_block") or 0) or cin
    groups = int(_get(rec, "groups", 1) or 1)
    stages = []
    w = _raw(rec, "weight_tensor")
    if _is_t(w) and len(w.get("shape", [])) == 5:
        stages.append("prepare_conv3d_weights(device)")
    stages.append("qsr::Conv3dProgramFactory")
    return (
        "qsr::Conv3dProgramFactory",
        tuple(stages),
        ("halo_mode", _raw(rec, "halo_buffer") is not None),
        ("padded", any(pad)),
        ("padding_mode", _get(rec, "padding_mode", "zeros")),
        ("reduction", _cdiv(cin, cib) > 1),
        ("spatial_reuse", any(x > 1 for x in k)),
        ("dilated", any(x != 1 for x in dil)),
        ("groups", groups > 1),
        ("bias", _raw(rec, "bias_tensor") is not None),
        ("out_layout", str(cfg.get("output_layout", "ROW_MAJOR")).split(".")[-1]),
        ("operand_split", _bool(cfg.get("enable_fp32_operand_split", False))),
    )


def _conv3d_prep_key(rec, aux=None):
    """QX/conv3d/prepare_conv3d_weights.cpp:160-205: to_device > permute > pad(C_in) > reshape > permute > reshape."""
    w = _raw(rec, "weight_tensor")
    if not _is_t(w):
        raise _Unresolved("weight")
    cin = int(w["shape"][1])
    cib = int(_get(rec, "C_in_block", 0) or 0) or cin
    align = int(_get(rec, "alignment", 32) or 32)
    need_pad = cin % cib != 0 or cin % align != 0
    st = ("to_device", "permute") + (("pad",) if need_pad else ()) + ("reshape", "permute", "reshape")
    return ("DEVICE_CHAIN:prepare_conv3d_weights", st)


def _shrink_conv3d_prep(rec, k0):
    """Weight-only device chain (no core grid): smallest [C_out, C_in, kD, kH, kW] / C_in_block with the same
    stage list (pad stage iff C_in % C_in_block or C_in % alignment); kernel dims kept."""
    w = _raw(rec, "weight_tensor")
    cin = int(w["shape"][1])
    cib = int(_get(rec, "C_in_block", 0) or 0) or cin
    for cin2, cib2 in ((64, 32), (32, 32), (48, 32), (40, 32), (cin % 32 + 32, 32), (16, 16), (8, 8)):
        if (cib2 < cin2) != (cib < cin):
            continue  # keep single- vs multi-block C_in
        c = copy.deepcopy(rec)
        w2 = _raw(c, "weight_tensor")
        w2["shape"] = [min(int(w["shape"][0]), 32), cin2] + list(w["shape"][2:])
        if _get(rec, "C_in_block", None) is not None:
            _setv(c, "C_in_block", {"k": "lit", "v": cib2})
        if _key(c) == k0:
            return c
    return None


def _np_halo_key(rec, aux=None):
    """experimental/ccl/neighbor_pad_halo (NpHaloProgramFactory; legacy CreateKernel -> not Quasar-ported).
    Kernels: np_h_reader / np_writer or np_h_mux_writer (+tt_fabric_mux) when h-coalescing and >1 H worker
    (:1043), np_phase2_w_reader + np_w_mux_writer (:1001), np_fused_scatter_writer when padded_output (:112)."""
    t = _raw(rec, "input_tensor")
    if not _is_t(t):
        raise _Unresolved("input")
    return (
        "NpHaloProgramFactory",
        ("NpHaloProgramFactory",),
        ("padding_mode", _get(rec, "padding_mode", "zeros")),
        ("padded_input", int(_get(rec, "input_pad_h", 0) or 0) > 0 or int(_get(rec, "input_pad_w", 0) or 0) > 0),
        ("fused_interior_copy", _raw(rec, "padded_output") is not None),
        ("h_line", _line_class(rec, "np_cluster_axis")),
        ("w_line", _line_class(rec, "np_pad2_cluster_axis")),
    )


def _line_class(rec, axis_name):
    mesh = list((rec.get("mesh") or {}).get("shape") or [1, 1])
    try:
        a = int(_get(rec, axis_name, 0) or 0)
    except _Unresolved:
        raise
    n = mesh[a] if a < len(mesh) else 1
    # First/last device are runtime args (neighbor_pad_halo_program_factory.cpp:486-506): 2 devices exercise both
    # send directions with the same kernels, so a longer line is not a separate class.
    return "line1" if n <= 1 else "line2+"


def _halo_scatter_key(rec, aux=None):
    """experimental/ccl/neighbor_pad_halo/halo_scatter (single-device; HaloScatterProgramFactory,
    halo_scatter_writer.cpp; border_only toggles interior reads, halo_scatter_program_factory.cpp:55-80)."""
    c = _raw(rec, "compact_buffer")
    x = _raw(rec, "interior_src")
    if not (_is_t(c) and _is_t(x)):
        raise _Unresolved("tensors")
    return (
        "HaloScatterProgramFactory",
        ("HaloScatterProgramFactory",),
        ("border_only", _bool(_get(rec, "border_only", False))),
    )


_KEYS = {
    "conv2d": _conv_key,
    "conv1d": _conv_key,
    "max_pool2d": _pool_key,
    "avg_pool2d": _pool_key,
    "fold": _fold_key,
    "conv3d": _conv3d_key,
    "conv3d_prep": _conv3d_prep_key,
    "neighbor_pad_halo": _np_halo_key,
    "halo_scatter": _halo_scatter_key,
}


def _key(rec, aux=None):
    fam = _family(rec["op"])
    if fam is None:
        return ("UNKNOWN_OP", rec["op"])
    if fam == "host_prep":
        # prepare_conv_weights / prepare_conv_bias: host-side tensor transforms + to_device copy
        # (conv/conv2d/prepare_conv2d_weights.cpp:1056 asserts host storage, :1688/:1721 to_device)
        return ("HOST_ONLY", rec["op"].split(".")[-1])
    if _has_expr([rec.get("args"), rec.get("kwargs")]):
        return (UNRESOLVED, rec["op"])
    try:
        return _KEYS[fam](rec, aux)
    except _Unresolved as e:
        return (UNRESOLVED, rec["op"], str(e))


def kernel_key(record) -> tuple:
    """Predicted Quasar device factory + composite stages + code-path flags."""
    return _key(record)


# ---------------------------------------------------------------------------------------------
# shrink
# ---------------------------------------------------------------------------------------------
def _note(rec, msg):
    rec["notes"] = (rec.get("notes") or "") + " | shrink: " + msg


def _swap_bfp(rec):
    """Every BFLOAT8_B / BFLOAT4_B -> BFLOAT16 (halo / untilize / pool RM paths only take BF16/FP32)."""
    changed = [False]

    def walk(x):
        if isinstance(x, dict):
            for kk, vv in list(x.items()):
                if isinstance(vv, str) and vv in BFP and kk in ("dtype", "v", "weights_dtype"):
                    x[kk] = "BFLOAT16"
                    changed[0] = True
                else:
                    walk(vv)
        elif isinstance(x, list):
            for vv in x:
                walk(vv)

    walk(rec.get("args"))
    walk(rec.get("kwargs"))
    rec["outs"] = []
    return changed[0]


def _grid_for(n_x, n_y):
    return [[0, 0, n_x - 1, n_y - 1]]


def _make_input(t0, layout, n_nhw, n_c, nhw, cin, orient="ROW_MAJOR", buffer="L1", shape4=None):
    t = copy.deepcopy(t0)
    t["shape"] = shape4 if shape4 is not None else [1, 1, nhw, cin]
    tiled = t.get("layout") == "TILE"
    if layout == "INTERLEAVED":
        t["mem"] = {"layout": "INTERLEAVED", "buffer": buffer, "shard": None}
        return t
    if layout == "HEIGHT_SHARDED":
        h = _cdiv(nhw, n_nhw)
        h = _rup(h, TILE) if tiled else h
        t["mem"] = {
            "layout": layout,
            "buffer": "L1",
            "shard": {"grid": _grid_for(n_nhw, 1), "shape": [h, cin], "orientation": "ROW_MAJOR"},
        }
    elif layout == "WIDTH_SHARDED":
        t["mem"] = {
            "layout": layout,
            "buffer": "L1",
            "shard": {
                "grid": _grid_for(n_c, 1),
                "shape": [_rup(nhw, TILE) if tiled else nhw, cin // n_c],
                "orientation": "ROW_MAJOR",
            },
        }
    else:
        h = _rup(_cdiv(nhw, n_nhw), TILE) if tiled else _cdiv(nhw, n_nhw)
        gx, gy = (n_nhw, n_c) if orient == "COL_MAJOR" else (n_c, n_nhw)
        t["mem"] = {
            "layout": layout,
            "buffer": "L1",
            "shard": {"grid": _grid_for(gx, gy), "shape": [h, cin // n_c], "orientation": orient},
        }
    return t


def _ch_cands(c, groups=1, mult=8):
    out = []
    for v in (8, 16, 32, 64, 96, 128, 192, 256, 320, 512, 1024):
        if v < c and v % mult == 0 and v % groups == 0:
            out.append(v)
    out.append(c)
    return out


def _conv_candidates(rec):
    P = _conv_params(rec)
    fam = _family(rec["op"])
    t = P["t"]
    m = _mem(t)
    k, s, p, d = P["k"], P["s"], P["p"], P["d"]
    groups = P["groups"]
    depthwise = groups > 1 and groups == P["cin"] and groups == P["cout"]
    sizes = []
    # output sizes: keep >=2 rows/cols when the original had them (edge / interior windows)
    oh0, ow0 = _out_hw(P["H"], P["W"], k, s, p, d)
    for oh in sorted({1, 2, 4, 8, 16, oh0} if P["H"] > 1 else {1}):
        for ow in sorted({1, 2, 4, 8, 16, 32, 64, 128, 256, ow0}):
            if oh > oh0 or ow > ow0 or oh < min(2, oh0) or ow < min(2, ow0):
                continue
            Hin = (oh - 1) * s[0] + d[0] * (k[0] - 1) + 1 - p[0] - p[1]
            Win = (ow - 1) * s[1] + d[1] * (k[1] - 1) + 1 - p[2] - p[3]
            if Hin < 1 or Win < 1 or Hin > P["H"] or Win > P["W"]:
                continue
            # keep the fold divisibility / non-divisibility class
            if (P["H"] + p[0] + p[1]) % s[0] == 0 and (Hin + p[0] + p[1]) % s[0]:
                Hin += s[0] - (Hin + p[0] + p[1]) % s[0]
            if (P["W"] + p[2] + p[3]) % s[1] == 0 and (Win + p[2] + p[3]) % s[1]:
                Win += s[1] - (Win + p[2] + p[3]) % s[1]
            sizes.append((Hin, Win))
    sizes.append((P["H"], P["W"]))
    sizes = sorted(set(sizes), key=lambda hw: hw[0] * hw[1])
    cins = [P["cin"]] if depthwise else _ch_cands(P["cin"], groups)
    couts = [P["cout"]] if depthwise else _ch_cands(P["cout"], groups)
    layout = _mlayout(m) if m is not None else None
    orient = ((m or {}).get("shard") or {}).get("orientation", "ROW_MAJOR")
    grids = [(1, 1)]
    if layout == "HEIGHT_SHARDED":
        grids = [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (32, 1)]
    elif layout == "WIDTH_SHARDED":
        grids = [(1, 1), (1, 2), (1, 4), (1, 8)]
    elif layout == "BLOCK_SHARDED":
        grids = [(1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4), (4, 2), (2, 4), (4, 4), (4, 8)]
    B = 1
    params = []
    for H, W in sizes:
        for cin in cins:
            for cout in couts:
                if depthwise:
                    cin = cout = P["cin"]
                for gn, gc in grids:
                    nhw = B * H * W
                    if layout in ("HEIGHT_SHARDED", "WIDTH_SHARDED", "BLOCK_SHARDED"):
                        if cin % gc:
                            continue
                        if t.get("layout") == "TILE" and (cin // gc) % TILE:
                            continue
                        if layout == "BLOCK_SHARDED" and gc * gn > 32:
                            continue
                        if gn > _cdiv(nhw, TILE if t.get("layout") == "TILE" else 1):
                            continue
                    params.append((gn * gc, B * H * W * (cin + cout), 0, H, W, cin, cout, gn, gc))
    params.sort()

    def build(H, W, cin, cout, gn, gc):
        nhw = B * H * W
        c = copy.deepcopy(rec)
        shape4 = None
        if not (len(t["shape"]) == 4 and t["shape"][0] == 1 and t["shape"][1] == 1):
            shape4 = [B, H, W, cin] if fam != "conv1d" or len(t["shape"]) == 4 else [B, W, cin]
            if fam == "conv1d" and len(t["shape"]) == 4:
                shape4 = [B, 1, W, cin]
        if m is None:
            nt = copy.deepcopy(t)
            nt["shape"] = shape4 or [1, 1, nhw, cin]
        elif layout == "INTERLEAVED":
            nt = _make_input(t, "INTERLEAVED", 1, 1, nhw, cin, buffer=_mbuf(m), shape4=shape4)
        else:
            nt = _make_input(t, layout, gn, gc, nhw, cin, orient, shape4=shape4)
        _setv(c, "input_tensor", nt)
        _setv(c, "in_channels", {"k": "lit", "v": cin})
        _setv(c, "out_channels", {"k": "lit", "v": cout})
        _setv(c, "batch_size", {"k": "lit", "v": B})
        if fam == "conv1d":
            _setv(c, "input_length", {"k": "lit", "v": W})
        else:
            _setv(c, "input_height", {"k": "lit", "v": H})
            _setv(c, "input_width", {"k": "lit", "v": W})
        w = _raw(c, "weight_tensor")
        if _is_t(w):
            ws = list(w["shape"])
            ws[0] = cout
            ws[1] = cin // groups
            w["shape"] = ws
        bt = _raw(c, "bias_tensor")
        if _is_t(bt):
            bt["shape"] = list(bt["shape"][:-1]) + [cout]
        return c

    for prm in params:
        yield build(*prm[3:])


def _pin_auto(rec, key):
    """Make auto-picked choices explicit so the small case reproduces the big case's pick
    (shard_layout from the auto-shard winner, slice count class)."""
    c = copy.deepcopy(rec)
    st = key[1] if len(key) > 1 and isinstance(key[1], tuple) else ()
    kw = c.setdefault("kwargs", {})
    if _family(c["op"]) in ("conv2d", "conv1d"):
        aux = {}
        _key(rec, aux)
        cc = kw.get("conv_config")
        if not (isinstance(cc, dict) and cc.get("k") == "cfg"):
            cc = {"k": "cfg", "kind": "Conv2dConfig" if _family(c["op"]) == "conv2d" else "Conv1dConfig", "fields": {}}
            kw["conv_config"] = cc
        lay = aux.get("layout")
        t = _raw(c, "input_tensor")
        if (
            lay in ("HEIGHT_SHARDED", "BLOCK_SHARDED", "WIDTH_SHARDED")
            and not _sharded(_mem(t))
            and "shard_layout" not in cc["fields"]
        ):
            cc["fields"]["shard_layout"] = lay
        if key[-1] == "DRAM:sliced":
            sl = _slice_cfg(c)
            typ = sl["type"] if sl and sl["type"] in ("DRAM_HEIGHT", "DRAM_WIDTH") else _auto_slice(c)
            kw["slice_config"] = {
                "k": "cfg",
                "kind": "Conv2dSliceConfig",
                "fields": {"slice_type": typ, "num_slices": 2},
            }
        elif key[-1] == "DRAM:single":
            kw["slice_config"] = {
                "k": "cfg",
                "kind": "Conv2dSliceConfig",
                "fields": {"slice_type": _auto_slice(c), "num_slices": 1},
            }
    del st
    return c


def _act_reuse_ok(P, aux, cores):
    """conv2d_utils.cpp:503: HEIGHT_SHARDED activation reuse needs act_block_h_ntiles > output width in tiles.

    act_block_h is the per-core output height (in tiles), or the override when that is smaller (approximate: the
    op snaps the override to a divisor of the per-core height)."""
    if aux.get("layout") != "HEIGHT_SHARDED" or not _bool(_cc(P, "enable_activation_reuse", False)):
        return True
    oh, ow = _out_hw(P["H"], P["W"], P["k"], P["s"], P["p"], P["d"])
    per_core = _cdiv(_cdiv(P["B"] * oh * ow, max(1, cores)), TILE)
    override = int(_cc(P, "act_block_h_override", 0) or 0) // TILE
    act_block_h = min(override, per_core) if override else per_core
    return act_block_h > _cdiv(ow, TILE)


def _shrink_conv(rec):
    k0 = _key(rec)
    pinned = _pin_auto(rec, k0)
    if _key(pinned) != k0:
        pinned = copy.deepcopy(rec)
    best, best_score = None, None
    evals = 0
    for c in _conv_candidates(pinned):
        evals += 1
        if evals > 20000 or best is not None:
            break
        try:
            aux = {}
            kk = _key(c, aux)
        except Exception:
            continue
        if kk != k0:
            continue
        cores = aux.get("cores", 1)
        if cores > GRID_X * GRID_Y:
            continue
        P = _conv_params(c)
        if not _act_reuse_ok(P, aux, cores):
            continue
        vol = P["B"] * P["H"] * P["W"] * (P["cin"] + P["cout"])
        score = (0 if cores <= 2 else 1, cores, vol)
        if best is None or score < best_score:
            best, best_score = c, score
    return best, best_score


def _shrink_pool(rec):
    k0 = _key(rec)
    t = _raw(rec, "input_tensor")
    m = _mem(t)
    k = [int(x) for x in _pair(_get(rec, "kernel_size"))]
    s = [int(x) for x in _pair(_get(rec, "stride", k))]
    pp = _pair(_get(rec, "padding", [0, 0]))
    pp = [pp[0], pp[0], pp[1], pp[1]] if len(pp) == 2 else list(pp)
    dil = [int(x) for x in _pair(_get(rec, "dilation", [1, 1]) or [1, 1])]
    C0 = int(_get(rec, "channels"))
    H0, W0 = int(_get(rec, "input_h")), int(_get(rec, "input_w"))
    layout = _mlayout(m)
    a0 = {}
    _key(rec, a0)
    orig_cores = a0.get("cores", 1)
    best, best_score = None, None
    hs = sorted(
        {x for x in (k[0], k[0] + s[0], 4, 8, H0) if (dil[0] * (k[0] - 1) + 1) <= x + pp[0] + pp[1] and x <= H0}
    )
    ws = sorted(
        {x for x in (k[1], k[1] + s[1], 4, 8, 16, W0) if (dil[1] * (k[1] - 1) + 1) <= x + pp[2] + pp[3] and x <= W0}
    )
    for H in hs:
        for W in ws:
            for C in _ch_cands(C0, 1, 16):
                for n in (1, 2, 4, 8, 16, 32):
                    if layout == "WIDTH_SHARDED" and (C % n or (C // n) % 16):
                        continue
                    c = copy.deepcopy(rec)
                    nhw = H * W
                    if _sharded(m):
                        nt = _make_input(
                            t,
                            layout,
                            n if layout == "HEIGHT_SHARDED" else 1,
                            n if layout == "WIDTH_SHARDED" else 1,
                            nhw,
                            C,
                        )
                    else:
                        nt = copy.deepcopy(t)
                        nt["shape"] = [1, H, W, C] if len(t["shape"]) == 4 and t["shape"][1] != 1 else [1, 1, nhw, C]
                    _setv(c, "input_tensor", nt)
                    _setv(c, "batch_size", {"k": "lit", "v": 1})
                    _setv(c, "input_h", {"k": "lit", "v": H})
                    _setv(c, "input_w", {"k": "lit", "v": W})
                    _setv(c, "channels", {"k": "lit", "v": C})
                    try:
                        aux = {}
                        kk = _key(c, aux)
                    except Exception:
                        continue
                    if kk != k0:
                        continue
                    cores = aux.get("cores", 1)
                    # prefer 2 cores when the original was multi-core (halo neighbour exchange is exercised)
                    score = (abs(cores - min(2, orig_cores)), cores, nhw * C)
                    if best is None or score < best_score:
                        best, best_score = c, score
    return best, best_score


def _shrink_fold(rec):
    t = _raw(rec, "input")
    sh, sw = int(_get(rec, "stride_h")), int(_get(rec, "stride_w"))
    s = list(t["shape"])
    if len(s) != 4:
        return None, None
    c = copy.deepcopy(rec)
    nt = copy.deepcopy(t)
    H, W = sh * 2, sw * 2
    if s[1] <= 8 and t.get("layout") == "ROW_MAJOR":
        # W is the row-major page: its bytes must be L1 aligned (16 B; quasar pad_device_operation.cpp:215, the
        # first stage of fold_with_transpose_sharded_ pads the input as is)
        per = max(1, 16 // {"FLOAT32": 4, "INT32": 4, "UINT32": 4}.get(t.get("dtype"), 2))
        while W % per:
            W += sw
    nt["shape"] = [1, s[1] if s[1] <= 4 else 4, H, W] if False else [1, s[1], H, W] if s[1] <= 8 else [1, H, W, s[3]]
    m = _mem(nt)
    if _sharded(m):
        ncores = 2
        sh_ = m["shard"]
        rows = _cdiv(nt["shape"][0] * nt["shape"][1] * nt["shape"][2], ncores)
        sh_["grid"] = _grid_for(ncores, 1)
        sh_["shape"] = [rows, nt["shape"][3]]
    _setv(c, "input", nt)
    if "grid_size" in (c.get("kwargs") or {}):
        c["kwargs"]["grid_size"] = {"k": "lit", "v": "CoreRangeSet{(0,0)-(1,0)}"}
    om = (c.get("kwargs") or {}).get("override_memory_config")
    if isinstance(om, dict) and om.get("shard"):
        om["shard"]["grid"] = _grid_for(2, 1)
        om["shard"]["shape"] = [_cdiv(om["shard"]["shape"][0] * 64, 2 * 64) if False else 64, om["shard"]["shape"][1]]
    return (c, (0, 2, 0)) if _key(c) == _key(rec) else (None, None)


def _shrink_conv3d(rec):
    """Shrink T/H/W of a resolved conv3d input (channels kept: the prepared weight matrix is [k*C_in, C_out])."""
    k0 = _key(rec)
    t = _raw(rec, "input_tensor")
    k = [int(x) for x in _get(rec, "kernel_size")]
    pad = [int(x) for x in _get(rec, "padding", [0, 0, 0])]
    s = list(t["shape"])
    c = copy.deepcopy(rec)
    nt = copy.deepcopy(t)
    # smallest volume with >= 2 output positions per spatial dim where the original had them
    for i, dim in enumerate((1, 2, 3)):
        need = max(k[i] - 2 * pad[i], 1) + (1 if s[dim] > max(k[i] - 2 * pad[i], 1) else 0)
        nt["shape"][dim] = min(s[dim], need)
    nt["shape"][0] = 1
    # Channels (validate quasar/conv3d/device/conv3d_device_operation.cpp:164-260): C_in % C_in_block == 0,
    # C_in_block % l1_align == 0 and kvol*C_in_block % 32 == 0 when split, C_in blocks <= cores, C_out_block % 32 == 0
    # dividing padded C_out; weight [kvol*C_in, C_out] (:177-188), bias [1, C_out]. Only C_in_blocks > 1 is keyed
    # ("reduction"), so: 2 blocks of 32 (or one 32-ch block), one 32-wide C_out block.
    _c3cfg = _raw(c, "config")
    cfgf = _c3cfg.setdefault("fields", {}) if isinstance(_c3cfg, dict) and _c3cfg.get("k") == "cfg" else {}
    groups = int(_get(rec, "groups", 1) or 1)
    cin = int(s[-1])
    cib = int(cfgf.get("C_in_block") or 0)
    cob = int(cfgf.get("C_out_block") or 0)
    cout = int(_get(rec, "output_channels"))
    if groups == 1 and cin % 32 == 0 and cout % 32 == 0 and (cib == 0 or cib % 32 == 0):
        red = cib and cin // cib > 1
        new_cin = 64 if red else 32
        new_cout = 32
        nt["shape"][-1] = new_cin
        if cib:
            cfgf["C_in_block"] = 32
        if cob:
            cfgf["C_out_block"] = 32
        _setv(c, "output_channels", {"k": "lit", "v": new_cout})
        kvol = k[0] * k[1] * k[2]
        for wn in ("weight_tensor", "weight_lo_tensor"):
            w = _raw(c, wn)
            if _is_t(w):
                w = copy.deepcopy(w)
                if len(w["shape"]) == 2:
                    w["shape"] = [kvol * new_cin, new_cout]
                elif len(w["shape"]) == 5:
                    w["shape"] = [new_cout, new_cin] + list(w["shape"][2:])
                _setv(c, wn, w)
        b = _raw(c, "bias_tensor")
        if _is_t(b):
            b = copy.deepcopy(b)
            b["shape"] = list(b["shape"][:-1]) + [new_cout]
            _setv(c, "bias_tensor", b)
    _setv(c, "input_tensor", nt)
    # Conv3dConfig.compute_with_storage_grid_size only places work (program factory :271-272 CoreRange from (0,0);
    # validate :227-233 requires <= device grid): 2x1 cores, the 2-node emulator grid, within Quasar 8x4.
    cfg = _raw(c, "config")
    if isinstance(cfg, dict) and cfg.get("k") == "cfg":
        g = (cfg.get("fields") or {}).get("compute_with_storage_grid_size")
        if isinstance(g, list) and len(g) == 2 and all(isinstance(x, int) for x in g):
            cfg["fields"]["compute_with_storage_grid_size"] = [min(g[0], 2), 1]
        elif isinstance(g, str):  # "device grid" placeholder: pin 2x1 (>= the 2 C_in blocks kept above)
            cfg["fields"]["compute_with_storage_grid_size"] = [2, 1]
    return (c, (0, 1, 0)) if _key(c) == k0 else (None, None)


def _shrink_mesh(rec):
    """neighbor_pad_halo: keep each exchange axis' line class (1 / >=2): every axis > 1 shrinks to 2."""
    c = copy.deepcopy(rec)
    mesh = list((rec.get("mesh") or {}).get("shape") or [1, 1])
    new = [1 if x <= 1 else 2 for x in mesh]
    c.setdefault("mesh", {})["shape"] = new
    if c.get("ccl"):
        if (c["ccl"].get("num_links") or 1) > 2:
            c["ccl"]["num_links"] = 2
    return c


def shrink(record) -> dict:
    rec = copy.deepcopy(record)
    fam = _family(rec["op"])
    k_orig = _key(record)
    eff = copy.deepcopy(record)
    swapped = _swap_bfp(eff)
    k0 = _key(eff)
    if k0[0] in (UNRESOLVED, "UNKNOWN_OP", "HOST_ONLY"):
        out = eff
        if fam == "neighbor_pad_halo":
            out = _shrink_mesh(out)
            _note(out, "key %s; mesh -> %s (line class kept), shapes unchanged" % (k0[0], out["mesh"]["shape"]))
        elif fam == "halo_scatter":
            out.setdefault("mesh", {})["shape"] = [1, 1]
            out["multi_device"] = False
            _note(out, "key %s; single-device local scatter -> mesh [1,1], shapes unchanged" % k0[0])
        else:
            _note(out, "key %s; shapes unchanged" % k0[0] + ("; block-float -> BFLOAT16" if swapped else ""))
        return out
    if k0 != k_orig:
        eff["notes"] = (eff.get("notes") or "") + " | bfp-only path unreachable on Quasar: key %s -> %s" % (k_orig, k0)
    best = None
    try:
        if fam in ("conv2d", "conv1d"):
            best, _ = _shrink_conv(eff)
        elif fam in ("max_pool2d", "avg_pool2d"):
            best, _ = _shrink_pool(eff)
        elif fam == "fold":
            best, _ = _shrink_fold(eff)
        elif fam == "conv3d":
            best, _ = _shrink_conv3d(eff)
        elif fam == "neighbor_pad_halo":
            best = _shrink_mesh(eff)
        elif fam == "halo_scatter":
            best = copy.deepcopy(eff)
            best.setdefault("mesh", {})["shape"] = [1, 1]
        elif fam == "conv3d_prep":
            best = _shrink_conv3d_prep(eff, k0)
    except Exception as e:  # pragma: no cover - defensive
        _note(eff, "candidate generation failed (%s)" % type(e).__name__)
        best = None
    if best is None:
        _note(eff, "cannot fit 8x4 / no smaller equivalent found; shapes unchanged")
        out = eff
    else:
        out = best
        out["outs"] = []
        _note(out, "shrunk (key preserved)")
    if k0 != k_orig:
        out["shrunk"] = dict(out.get("shrunk") or {}, key_changed_by_dtype=True)
        out["key_changed_by_dtype"] = True  # top-level flag (KEYS_BRIEF dtype rule; read by merge.py)
    return out


# =============================================================================================
# self-check
# =============================================================================================
if __name__ == "__main__":

    def T(shape, dtype="BFLOAT16", layout="ROW_MAJOR", mem=None):
        return {"k": "t", "shape": shape, "dtype": dtype, "layout": layout, "mem": mem}

    def L(v):
        return {"k": "lit", "v": v}

    def SH(layout, grid, shape, orient="ROW_MAJOR"):
        return {"layout": layout, "buffer": "L1", "shard": {"grid": grid, "shape": shape, "orientation": orient}}

    DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}

    def CONV(
        t,
        cin,
        cout,
        B,
        H,
        W,
        k,
        s,
        p,
        cc=None,
        bias=True,
        op="ttnn.conv2d",
        slice_cfg=None,
        memcfg=None,
        groups=1,
        comp=None,
    ):
        kw = {
            "input_tensor": t,
            "weight_tensor": T([cout, cin // groups, k[0], k[1]], "FLOAT32"),
            "in_channels": L(cin),
            "out_channels": L(cout),
            "batch_size": L(B),
            "input_height": L(H),
            "input_width": L(W),
            "kernel_size": L(k),
            "stride": L(s),
            "padding": L(p),
            "dilation": L([1, 1]),
            "groups": L(groups),
            "conv_config": {"k": "cfg", "kind": "Conv2dConfig", "fields": cc or {}},
        }
        if bias:
            kw["bias_tensor"] = T([1, 1, 1, cout], "FLOAT32")
        if slice_cfg is not None:
            kw["slice_config"] = slice_cfg
        if memcfg is not None:
            kw["memory_config"] = dict(memcfg, k="mem")
        if comp is not None:
            kw["compute_config"] = {"k": "cfg", "kind": "WormholeComputeKernelConfig", "fields": comp}
        return {"op": op, "args": [], "kwargs": kw, "outs": [], "notes": ""}

    RELU = "UnaryWithParam(RELU)"
    L1FULL = {"k": "cfg", "kind": "Conv2dSliceConfig", "fields": {"slice_type": "L1_FULL"}}
    recs = []
    # --- resnet50 (WH 8x8 grids, BFLOAT8_B) ---
    stem = CONV(
        T([1, 1, 211600, 16], "BFLOAT16", "ROW_MAJOR", SH("HEIGHT_SHARDED", [[0, 0, 7, 7]], [3307, 16])),
        16,
        64,
        16,
        115,
        115,
        [4, 4],
        [1, 1],
        [0, 0],
        {
            "weights_dtype": "BFLOAT8_B",
            "activation": RELU,
            "act_block_h_override": 1568,
            "enable_act_double_buffer": True,
            "shard_layout": "HEIGHT_SHARDED",
            "reshard_if_not_optimal": False,
            "enable_activation_reuse": True,
        },
    )
    recs.append(stem)
    l1_3x3 = CONV(
        T([1, 1, 50176, 64], "BFLOAT8_B", "TILE", SH("HEIGHT_SHARDED", [[0, 0, 7, 6]], [896, 64])),
        64,
        64,
        16,
        56,
        56,
        [3, 3],
        [1, 1],
        [1, 1],
        {
            "activation": RELU,
            "shard_layout": "HEIGHT_SHARDED",
            "full_inner_dim": True,
            "enable_act_double_buffer": True,
            "enable_weights_double_buffer": True,
        },
    )
    recs.append(l1_3x3)
    l1_1x1 = CONV(
        T([1, 1, 50176, 64], "BFLOAT8_B", "TILE", SH("HEIGHT_SHARDED", [[0, 0, 7, 6]], [896, 64])),
        64,
        256,
        16,
        56,
        56,
        [1, 1],
        [1, 1],
        [0, 0],
        {"shard_layout": "HEIGHT_SHARDED"},
    )
    recs.append(l1_1x1)
    l3_bs3x3 = CONV(
        T([1, 1, 3136, 256], "BFLOAT8_B", "TILE", SH("BLOCK_SHARDED", [[0, 0, 7, 7]], [416, 32])),
        256,
        256,
        16,
        14,
        14,
        [3, 3],
        [1, 1],
        [1, 1],
        {"activation": RELU, "shard_layout": "BLOCK_SHARDED", "full_inner_dim": True},
    )
    recs.append(l3_bs3x3)
    l3_bs1x1 = CONV(
        T([1, 1, 3136, 1024], "BFLOAT8_B", "TILE", SH("BLOCK_SHARDED", [[0, 0, 7, 7]], [416, 128])),
        1024,
        256,
        16,
        14,
        14,
        [1, 1],
        [1, 1],
        [0, 0],
        {"activation": RELU, "shard_layout": "BLOCK_SHARDED"},
    )
    recs.append(l3_bs1x1)
    ds_s2 = CONV(
        T([1, 1, 12544, 512], "BFLOAT8_B", "TILE", SH("BLOCK_SHARDED", [[0, 0, 7, 7]], [1568, 64])),
        512,
        1024,
        16,
        28,
        28,
        [1, 1],
        [2, 2],
        [0, 0],
        {"shard_layout": "BLOCK_SHARDED", "full_inner_dim": True},
    )
    recs.append(ds_s2)
    host_stem = CONV(
        T([1, 1024, 1024, 3], "BFLOAT16", "ROW_MAJOR", None),
        3,
        64,
        1,
        1024,
        1024,
        [7, 7],
        [2, 2],
        [3, 3],
        {"activation": RELU, "act_block_h_override": 256},
        slice_cfg=L1FULL,
    )
    recs.append(host_stem)
    # --- z_image_turbo VAE (DRAM TILE input) ---
    zi_l1 = CONV(
        T([1, 1, 4096, 512], "BFLOAT16", "TILE", DRAM),
        512,
        512,
        1,
        64,
        64,
        [3, 3],
        [1, 1],
        [1, 1, 1, 1],
        {"config_tensors_in_dram": True, "enable_kernel_stride_folding": False},
        slice_cfg={"k": "cfg", "kind": "Conv2dSliceConfig", "fields": {"slice_type": "Conv2dL1Full", "num_slices": 0}},
        memcfg=DRAM,
    )
    recs.append(zi_l1)
    zi_dram = CONV(
        T([1, 1, 262144, 128], "BFLOAT16", "TILE", DRAM),
        128,
        128,
        1,
        512,
        512,
        [3, 3],
        [1, 1],
        [1, 1, 1, 1],
        {"config_tensors_in_dram": True, "act_block_h_override": 1024, "enable_kernel_stride_folding": False},
        slice_cfg={
            "k": "cfg",
            "kind": "Conv2dSliceConfig",
            "fields": {"slice_type": "Conv2dDRAMSliceWidth", "num_slices": 0},
        },
        memcfg=DRAM,
    )
    recs.append(zi_dram)
    zi_1x1 = CONV(
        T([1, 1, 65536, 512], "BFLOAT16", "TILE", DRAM),
        512,
        256,
        1,
        256,
        256,
        [1, 1],
        [1, 1],
        [0, 0, 0, 0],
        {"config_tensors_in_dram": True},
        slice_cfg={"k": "cfg", "kind": "Conv2dSliceConfig", "fields": {"slice_type": "Conv2dL1Full"}},
        memcfg=DRAM,
    )
    recs.append(zi_1x1)
    # --- tt_dit VAE (DRAM RM, conditional slice config) ---
    dit = CONV(
        T([1, 128, 128, 512], "BFLOAT16", "ROW_MAJOR", DRAM),
        512,
        256,
        1,
        128,
        128,
        [3, 3],
        [1, 1],
        [1, 1],
        {"act_block_h_override": 32, "weights_dtype": "BFLOAT16"},
        bias=False,
        slice_cfg=L("Conv2dSliceConfig(DRAMSliceWidth) if slice_params table hit else None"),
    )
    recs.append(dit)
    # --- whisper conv1d ---
    wh1 = {
        "op": "ttnn.conv1d",
        "args": [],
        "notes": "",
        "outs": [],
        "kwargs": {
            "input_tensor": T([1, 1, 3000, 128], "BFLOAT16", "TILE", DRAM),
            "weight_tensor": T([1280, 128, 3]),
            "bias_tensor": T([1, 1, 1, 1280]),
            "in_channels": L(128),
            "out_channels": L(1280),
            "batch_size": L(1),
            "input_length": L(3000),
            "kernel_size": L(3),
            "stride": L(1),
            "padding": L(1),
            "dilation": L(1),
            "groups": L(1),
            "conv_config": {"k": "cfg", "kind": "Conv1dConfig", "fields": {"shard_layout": "HEIGHT_SHARDED"}},
        },
    }
    recs.append(wh1)
    wh2 = copy.deepcopy(wh1)
    wh2["kwargs"].update(
        {
            "input_tensor": T([1, 1, 3000, 1280], "BFLOAT16", "TILE", DRAM),
            "in_channels": L(1280),
            "out_channels": L(320),
            "stride": L(2),
            "weight_tensor": T([320, 1280, 3]),
            "bias_tensor": T([1, 1, 1, 320]),
        }
    )
    del wh2["kwargs"]["conv_config"]
    recs.append(wh2)
    # --- pools ---
    mp = {
        "op": "ttnn.max_pool2d",
        "args": [],
        "notes": "",
        "outs": [],
        "kwargs": {
            "input_tensor": T(
                [1, 1, 200704, 64], "BFLOAT8_B", "TILE", SH("HEIGHT_SHARDED", [[0, 0, 7, 7]], [3136, 64])
            ),
            "batch_size": L(16),
            "input_h": L(112),
            "input_w": L(112),
            "channels": L(64),
            "kernel_size": L([3, 3]),
            "stride": L([2, 2]),
            "padding": L([1, 1]),
            "dilation": L([1, 1]),
        },
    }
    recs.append(mp)
    mp_rm = copy.deepcopy(mp)
    mp_rm["kwargs"]["input_tensor"] = T(
        [1, 1, 12544, 64], "BFLOAT16", "ROW_MAJOR", SH("HEIGHT_SHARDED", [[0, 0, 7, 7]], [196, 64])
    )
    mp_rm["kwargs"].update({"batch_size": L(1), "input_h": L(112), "input_w": L(112)})
    recs.append(mp_rm)
    ap = {
        "op": "ttnn.avg_pool2d",
        "args": [],
        "notes": "",
        "outs": [],
        "kwargs": {
            "input_tensor": T([1, 1, 784, 2048], "BFLOAT8_B", "TILE", SH("WIDTH_SHARDED", [[0, 0, 7, 7]], [800, 32])),
            "batch_size": L(16),
            "input_h": L(7),
            "input_w": L(7),
            "channels": L(2048),
            "kernel_size": L([7, 7]),
            "stride": L([1, 1]),
            "padding": L([0, 0, 0, 0]),
            "output_layout": {"k": "layout", "v": "TILE"},
            "dtype": {"k": "dtype", "v": "BFLOAT8_B"},
        },
    }
    recs.append(ap)
    ap_bf = copy.deepcopy(ap)
    ap_bf["kwargs"]["dtype"] = {"k": "dtype", "v": "BFLOAT16"}
    recs.append(ap_bf)
    # --- fold / prep / conv3d / mesh halo ---
    fold = {
        "op": "ttnn.space_to_depth",
        "notes": "",
        "outs": [],
        "args": [
            T([16, 3, 224, 224], "BFLOAT16", "ROW_MAJOR", SH("HEIGHT_SHARDED", [[0, 0, 5, 7]], [224, 224])),
            L(2),
            L(2),
        ],
        "kwargs": {"use_transpose_as_fold": L(True), "padding": L([3, 3, 3, 3, 0, 1])},
    }
    recs.append(fold)
    recs.append(
        {
            "op": "ttnn.prepare_conv_weights",
            "args": [],
            "kwargs": {"weight_tensor": {"k": "expr", "v": "w"}},
            "notes": "",
            "outs": [],
        }
    )
    recs.append(
        {
            "op": "ttnn.experimental.conv3d",
            "args": [],
            "kwargs": {"input_tensor": {"k": "expr", "v": "x"}},
            "notes": "",
            "outs": [],
        }
    )
    c3 = {
        "op": "ttnn.experimental.conv3d",
        "args": [],
        "notes": "",
        "outs": [],
        "kwargs": {
            "input_tensor": T([1, 4, 60, 104, 96], "BFLOAT16", "ROW_MAJOR", DRAM),
            "weight_tensor": T([4608, 96], "BFLOAT16"),
            "config": {"k": "cfg", "kind": "Conv3dConfig", "fields": {"C_in_block": 96}},
            "kernel_size": L([3, 3, 3]),
            "padding": L([0, 1, 1]),
            "padding_mode": L("zeros"),
        },
    }
    recs.append(c3)
    nph = {
        "op": "ttnn.experimental.neighbor_pad_halo",
        "args": [{"k": "expr", "v": "tensor"}],
        "kwargs": {},
        "mesh": {"shape": [4, 8], "skus": ["bh_sc1"]},
        "multi_device": True,
        "ccl": {"topology": "Linear", "num_links": 2},
        "notes": "",
        "outs": [],
    }
    recs.append(nph)
    hsc = {
        "op": "ttnn.experimental.halo_scatter",
        "args": [T([1, 4, 2, 60, 96]), T([1, 4, 62, 106, 96])],
        "kwargs": {"np_padding_h": L(1), "np_padding_w": L(1), "border_only": L(True)},
        "mesh": {"shape": [2, 2], "skus": ["bh_quietbox_2"]},
        "notes": "",
        "outs": [],
    }
    recs.append(hsc)

    for r in recs:
        k = kernel_key(r)
        sr = shrink(r)
        ks = kernel_key(sr)
        if sr.get("shrunk", {}).get("key_changed_by_dtype"):
            eff = copy.deepcopy(r)
            _swap_bfp(eff)
            k = kernel_key(eff)
        assert ks == k, (r["op"], k, ks, sr.get("notes"))
        # never keep bfp
        assert "BFLOAT8_B" not in str(sr.get("args")) + str(sr.get("kwargs")), r["op"]
        t = _raw(sr, "input_tensor") or _raw(sr, "input")
        grid = (((t or {}).get("mem") or {}).get("shard") or {}).get("grid") if _is_t(t) else None
        if grid:
            gx, gy = _grid_bbox(grid)
            assert gx <= GRID_X and gy <= GRID_Y, (r["op"], grid, sr.get("notes"), k)
        print("%-34s %s\n    -> %s" % (r["op"], k, (sr.get("notes") or "")[-90:]))

    # duplicates collapse: resnet layer-1 style 3x3 HS at 56x56 / 28x28 / different channels -> one key
    a = copy.deepcopy(l1_3x3)
    b = CONV(
        T([1, 1, 12544, 128], "BFLOAT16", "TILE", SH("HEIGHT_SHARDED", [[0, 0, 7, 6]], [224, 128])),
        128,
        128,
        16,
        28,
        28,
        [3, 3],
        [1, 1],
        [1, 1],
        {"activation": RELU, "shard_layout": "HEIGHT_SHARDED", "full_inner_dim": True},
    )
    c = CONV(
        T([1, 1, 12544, 64], "BFLOAT16", "TILE", SH("HEIGHT_SHARDED", [[0, 0, 7, 6]], [224, 64])),
        64,
        128,
        16,
        28,
        28,
        [3, 3],
        [1, 1],
        [1, 1],
        {"activation": RELU, "shard_layout": "HEIGHT_SHARDED", "full_inner_dim": True},
    )
    assert kernel_key(a) == kernel_key(b) == kernel_key(c), (kernel_key(a), kernel_key(b), kernel_key(c))
    # block-sharded 1x1 matmul convs with different channel counts collapse
    d1 = CONV(
        T([1, 1, 3136, 1024], "BFLOAT16", "TILE", SH("BLOCK_SHARDED", [[0, 0, 7, 7]], [416, 128])),
        1024,
        512,
        16,
        14,
        14,
        [1, 1],
        [1, 1],
        [0, 0],
        {"activation": RELU, "shard_layout": "BLOCK_SHARDED"},
    )
    assert kernel_key(d1) == kernel_key(l3_bs1x1)
    # a real difference stays apart: relu vs no activation, HS vs BS, 3x3 vs 1x1
    assert kernel_key(l1_1x1) != kernel_key(l1_3x3)
    assert kernel_key(l3_bs3x3) != kernel_key(l1_3x3)
    print("conv_pool self-check OK (%d records)" % len(recs))
