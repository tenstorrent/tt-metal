# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kernel keys + shrinkers for the data_movement op family (static model, no ttnn/torch import).

``kernel_key(record)`` predicts the DEVICE program factory the call launches on QUASAR (arch-gated
codegen routes are off on Quasar, see common/common.cpp:1400-1407) plus the code-path-selecting
properties. Composite host lowerings are spelled ``A>B>C`` (e.g. an unaligned TILE slice runs
``untilize>SliceRm>tilize``). Metadata-only calls give ``"NO_DEVICE_OP"``.

``shrink(record)`` returns a deep-copied record with small shapes / <=2-core shard grids inside an 8x4 grid
whose kernel_key is unchanged (verified: every candidate is re-keyed and only accepted on a match).

See data_movement.md for the selection tables and C++ citations.
"""

import copy
import math

GRID_X, GRID_Y = 8, 4  # tt-sim default compute grid
GRID = GRID_X * GRID_Y
T = 32  # tile edge
L1_ALIGN = 16  # bytes; row-major shard / page alignment class used in keys
DRAM_ALIGN = 32

BFP = ("BFLOAT8_B", "BFLOAT4_B")
MX = "MXFP8_E4M3"  # Quasar substitute for block-float (ttnn.mxfp8_e4m3, LLK MxFp8P); TILE layout only
MXS = ("MXFP8_E4M3", "MXFP8_E5M2", "MXFP6_E2M3", "MXFP6_E3M2", "MXFP4")
ES = {
    "BFLOAT16": 2,
    "FLOAT32": 4,
    "UINT32": 4,
    "INT32": 4,
    "UINT16": 2,
    "UINT8": 1,
    "BFLOAT8_B": 1,
    "BFLOAT4_B": 1,
    "MXFP8_E4M3": 1,
}
MLS = {"INTERLEAVED": "I", "HEIGHT_SHARDED": "HS", "WIDTH_SHARDED": "WS", "BLOCK_SHARDED": "BS", "ND_SHARDED": "ND"}

OPS = [
    # reshape / view
    "ttnn.reshape",
    "ttnn.view",
    "ttnn.experimental.view",
    "ttnn.experimental.alias_view",
    "ttnn.squeeze",
    "ttnn.unsqueeze",
    "ttnn.unsqueeze_to_4D",
    "ttnn.experimental.quasar.reshape",
    # layout
    "ttnn.to_layout",
    "ttnn.experimental.quasar.to_layout",
    "ttnn.tilize",
    "ttnn.tilize_with_val_padding",
    "ttnn.tilize_with_zero_padding",
    "ttnn.experimental.quasar.tilize",
    "ttnn.experimental.quasar.tilize_with_val_padding",
    "ttnn.untilize",
    "ttnn.experimental.quasar.untilize",
    "ttnn.untilize_with_unpadding",
    "ttnn.experimental.quasar.untilize_with_unpadding",
    # memory config / copies
    "ttnn.to_memory_config",
    "ttnn.experimental.quasar.to_memory_config",
    "ttnn.interleaved_to_sharded",
    "ttnn.experimental.quasar.interleaved_to_sharded",
    "ttnn.sharded_to_interleaved",
    "ttnn.experimental.quasar.sharded_to_interleaved",
    "ttnn.reshard",
    "ttnn.experimental.quasar.reshard",
    "ttnn.copy",
    "ttnn.clone",
    "ttnn.assign",
    "ttnn.move",
    "ttnn.experimental.quasar.move",
    "ttnn.reallocate",
    "ttnn.experimental.quasar.reallocate",
    # slicing / joining
    "ttnn.slice",
    "ttnn.experimental.quasar.slice",
    "ttnn.Tensor.__getitem__",
    "ttnn.narrow",
    "ttnn.chunk",
    "ttnn.split",
    "ttnn.experimental.slice_write",
    "ttnn.experimental.quasar.slice_write",
    "ttnn.concat",
    "ttnn.pad",
    "ttnn.experimental.quasar.pad",
    # reorder / replicate
    "ttnn.permute",
    "ttnn.transpose",
    "ttnn.experimental.quasar.transpose",
    "ttnn.repeat",
    "ttnn.repeat_interleave",
    "ttnn.expand",
    "ttnn.embedding",
    "ttnn.upsample",
    "ttnn.experimental.quasar.upsample",
    "ttnn.experimental.quasar.fold",
]

_ALIASES = {"squeeze": "ttnn.squeeze", "unsqueeze": "ttnn.unsqueeze", "untilize": "ttnn.untilize"}


def _opname(record):
    op = record.get("op", "")
    if op in OPS:
        return op
    if op in _ALIASES:
        return _ALIASES[op]
    if "ttnn." + op in OPS:
        return "ttnn." + op
    return op


# =============================================================================
# record access
# =============================================================================


def _has_expr(x):
    if isinstance(x, dict):
        if x.get("k") == "expr":
            return True
        return any(_has_expr(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return any(_has_expr(v) for v in x)
    return False


def _dec(v):
    """Decode one encoded value to python (tensor specs stay dicts)."""
    if isinstance(v, dict):
        k = v.get("k")
        if k in ("lit", "dtype", "layout", "slices", "acts"):
            return v.get("v")
        if k == "tlist":
            return list(v.get("v", v.get("tensors", [])))
        return v  # t, mem, cfg
    return v


def _is_t(v):
    return isinstance(v, dict) and v.get("k") == "t"


def _arg(rec, i, name=None, default=None):
    args = rec.get("args", [])
    if i is not None and i < len(args):
        return _dec(args[i])
    kw = rec.get("kwargs", {})
    if name is not None and name in kw:
        return _dec(kw[name])
    return default


def _set_arg(rec, i, name, enc):
    args = rec.setdefault("args", [])
    if i is not None and i < len(args):
        args[i] = enc
    else:
        rec.setdefault("kwargs", {})[name] = enc


def _lit(v):
    return {"k": "lit", "v": v}


def _first_t(rec):
    for v in rec.get("args", []):
        if _is_t(v):
            return v
    for v in rec.get("kwargs", {}).values():
        if _is_t(v):
            return v
    return None


def _mem_arg(rec, i, name="memory_config"):
    v = _arg(rec, i, name)
    if isinstance(v, dict) and v.get("layout") in MLS:
        return v
    return None


def _ml(mem):
    return MLS.get((mem or {}).get("layout", "INTERLEAVED"), "I")


def _buf(mem):
    return (mem or {}).get("buffer", "DRAM")


def _sh(mem):
    return _ml(mem) != "I"


def _mkey(mem):
    """Compact memory descriptor for keys: 'I' for interleaved (DRAM vs L1 only changes TensorAccessor args), else
    sharding type + buffer, e.g. 'HS-L1' (sharded factories / validations branch on L1 vs DRAM)."""
    return "I" if _ml(mem) == "I" else f"{_ml(mem)}-{_buf(mem)}"


def _same_mem(a, b):
    if a is None or b is None:
        return a is b
    sa, sb = a.get("shard"), b.get("shard")
    return (a.get("layout"), a.get("buffer")) == (b.get("layout"), b.get("buffer")) and _norm_shard(sa) == _norm_shard(
        sb
    )


def _norm_shard(s):
    if not s:
        return None
    return (tuple(tuple(r) for r in s["grid"]), tuple(s["shape"]), s.get("orientation", "ROW_MAJOR"))


def _rup(n, m=T):
    return -(-n // m) * m


def _prod(xs):
    p = 1
    for x in xs:
        p *= x
    return p


def _es(dtype):
    return ES.get(dtype, 2)


def _bfp(dtype):
    return dtype in BFP


def _mx(dtype):
    return dtype in MXS


def _phys_hw(shape, layout):
    shape = list(shape) or [1]
    if len(shape) == 1:
        shape = [1] + shape
    if layout == "TILE":
        return _prod(shape[:-2]) * _rup(shape[-2]), _rup(shape[-1])
    return _prod(shape[:-1]), shape[-1]


def _tile_aligned2(shape):
    s = list(shape)
    if len(s) == 1:
        return s[-1] % T == 0 and False  # rank-1 TILE pads H 1->32
    return s[-1] % T == 0 and s[-2] % T == 0


def _aligned_bytes(n_elems, dtype, a=L1_ALIGN):
    return (n_elems * _es(dtype)) % a == 0


# =============================================================================
# shard spec rebuilding (for shrink)
# =============================================================================


def _mk_mem(mem, shape, layout, dtype, n=2, uneven=False):
    """Rebuild ``mem`` (same sharding type/buffer/orientation) for ``shape`` on <= n cores from (0,0)."""
    if mem is None or not _sh(mem) or _ml(mem) == "ND" or not isinstance(mem.get("shard"), dict):
        return copy.deepcopy(mem)  # interleaved / ND / placeholder-string shard (runner derives it from the shape)
    H, W = _phys_hw(shape, layout)
    unit_w = T if layout == "TILE" else max(1, L1_ALIGN // _es(dtype))
    unit_h = T if layout == "TILE" else 1
    orient = mem["shard"].get("orientation", "ROW_MAJOR")
    t = _ml(mem)

    def split(total, unit, k):
        if k <= 1 or total <= unit:
            return total if layout != "TILE" else _rup(total, unit), 1
        per = _rup(-(-total // k), unit)
        if uneven:
            per = _rup(per + unit, unit) if per * (k - 1) < total else per
        cnt = -(-total // per)
        return per, cnt

    if t == "HS":
        sh_h, c = split(H, unit_h, n)
        sh_w = W
        grid = [[0, 0, c - 1, 0]]
    elif t == "WS":
        if layout != "TILE" and W % unit_w:
            sh_w, c = W, 1
        else:
            sh_w, c = split(W, unit_w, n)
        sh_h = H
        grid = [[0, 0, c - 1, 0]]
    else:  # BS: grid x splits width (ROW_MAJOR orientation), y splits height; COL_MAJOR swaps
        if W >= 2 * unit_w and n >= 2 and (layout == "TILE" or W % unit_w == 0):
            sh_w, cw = split(W, unit_w, n)
            sh_h, chh = (_rup(H, unit_h) if layout == "TILE" else H), 1
        else:
            sh_w, cw = W, 1
            sh_h, chh = split(H, unit_h, n)
        gx, gy = (cw, chh) if orient == "ROW_MAJOR" else (chh, cw)
        grid = [[0, 0, gx - 1, gy - 1]]
    out = copy.deepcopy(mem)
    out["shard"] = {"grid": grid, "shape": [sh_h, sh_w], "orientation": orient}
    return out


def _mem_cores(mem):
    s = (mem or {}).get("shard")
    if not isinstance(s, dict) or not isinstance(s.get("grid"), list):
        return 0  # no shard, or a placeholder string the runtime resolves (e.g. "nlp_create_qkv_heads_decode default")
    return sum((r[2] - r[0] + 1) * (r[3] - r[1] + 1) for r in s["grid"])


def _walk_mems(x, out):
    if isinstance(x, dict):
        if "layout" in x and "buffer" in x and x.get("layout") in MLS:
            out.append(x)
        for v in x.values():
            _walk_mems(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _walk_mems(v, out)
    return out


def _fits(rec):
    for m in _walk_mems([rec.get("args"), rec.get("kwargs")], []):
        s = m.get("shard")
        if isinstance(s, dict) and isinstance(s.get("grid"), list) and m.get("buffer") == "L1":
            for r in s["grid"]:
                if r[2] >= GRID_X or r[3] >= GRID_Y:
                    return False
    return True


def _fit_sub_core_grids(rec):
    """A recorded sub_core_grids (galaxy / 8x8 worker sets) -> the smallest grid from (0,0) that still covers every
    L1 shard grid of the record (at least 2 cores). Only its presence is a code-path input (UntilizeSubCoreGrids /
    TilizeSingleCore picks); the ranges themselves are runtime core placement."""
    sub = (rec.get("kwargs") or {}).get("sub_core_grids")
    if not (
        isinstance(sub, dict)
        and sub.get("k") == "lit"
        and isinstance(sub.get("v"), list)
        and sub["v"]
        and isinstance(sub["v"][0], list)
    ):
        return rec
    mx, my = 1, 0
    for m in _walk_mems([rec.get("args"), {k: v for k, v in rec["kwargs"].items() if k != "sub_core_grids"}], []):
        s = m.get("shard")
        if s and m.get("buffer") == "L1" and isinstance(s.get("grid"), list):
            mx = max([mx] + [r[2] for r in s["grid"]])
            my = max([my] + [r[3] for r in s["grid"]])
    rec["kwargs"]["sub_core_grids"] = {"k": "lit", "v": [[0, 0, mx, my]]}
    return rec


def _max_cores(rec):
    return max([_mem_cores(m) for m in _walk_mems([rec.get("args"), rec.get("kwargs")], [])] + [0])


# =============================================================================
# dimension shrink helpers
# =============================================================================


def _sd(n, big=False):
    """Smallest size with the same tile class: 1->1, multiple of 32 -> 32 (64 if big), else n % 32."""
    if n <= 1:
        return n
    if n % T == 0:
        return 2 * T if big else T
    return n % T


def _sl(n, two=False):
    """Leading (non-tile) dim: 1 stays 1, else 1 or 2."""
    if n <= 1:
        return n
    return 2 if two else 1


def _t(spec, shape=None, dtype=None, mem=None, layout=None):
    out = copy.deepcopy(spec)
    if shape is not None:
        out["shape"] = list(shape)
    if dtype is not None:
        out["dtype"] = dtype
    if layout is not None:
        out["layout"] = layout
    if mem is not None:
        out["mem"] = mem
    return out


def _resize(spec, shape, n=2, uneven=False):
    """Tensor spec with a new shape and its own shard spec rebuilt for it."""
    return _t(spec, shape=shape, mem=_mk_mem(spec.get("mem"), shape, spec["layout"], spec["dtype"], n, uneven))


# =============================================================================
# key helpers for the layout ops (shared by to_layout / slice / concat lowerings)
# =============================================================================


def _wide_block(tpr, tpc, batch):
    """Wide-row Block rule (tilize_device_operation.cpp:442-453 & siblings) on a GRID-core device.

    Block iff tiles_per_row > 32 AND (tiles_per_col > 32 OR tiles_per_row > tiles_per_col) AND the Default
    factory would use fewer cores than Block. Default uses min(batch*tpc, GRID) cores, so with batch*tpc >= GRID
    Default already fills the grid and wins.
    """
    return tpr > 32 and (tpc > 32 or tpr > tpc) and batch * tpc < GRID


def _dt_flags(din, dout):
    """Dtype code-path flags for tilize/untilize compute: fp32 dest acc, Quasar int32 unpack-to-dest, conversion."""
    # tilize: FLOAT32/FP8 in or FP8/BFLOAT8_B out (tilize_with_val_padding default factory :33, tilize block :49);
    # untilize: requires_32bit_dest(FLOAT32/INT32/UINT32/UINT8) (untilize.cpp:70). MX output does NOT set it.
    fp32 = din in ("FLOAT32", "UINT8", "INT32", "UINT32") or dout == "BFLOAT8_B"
    return ("fp32acc" if fp32 else "bf16acc", "int32" if "INT32" in (din, dout) else "")


def _untilize_out(dtype):
    """untilize_output_dtype (data_movement/common/common.hpp:355): BFLOAT8_B / MX come out as BFLOAT16."""
    return "BFLOAT16" if (dtype == "BFLOAT8_B" or _mx(dtype)) else dtype


def _batch_rows(shape):
    s = list(shape) or [1]
    if len(s) == 1:
        s = [1] + s
    return _prod(s[:-2]), -(-s[-2] // T), -(-s[-1] // T)


def _tilize_factory(t, out_mem, dout, use_mc=True, sub=False, quasar_copy=False):
    m_in = t.get("mem")
    if not use_mc or sub:
        return "TilizeSingleCore"
    if _sh(m_in):
        ok = (
            _buf(m_in) == "L1"
            and _buf(out_mem) == "L1"
            and _ml(m_in) in ("HS", "WS", "BS")
            and m_in.get("shard")
            and m_in["shard"]["shape"][0] % T == 0
            and m_in["shard"]["shape"][1] % T == 0
        )
        if ok:
            if _ml(m_in) == "HS":
                ok = _ml(out_mem) in ("I", "HS")
            else:
                ok = _ml(out_mem) == _ml(m_in)
        if ok:
            if quasar_copy and _ml(m_in) == "WS":
                return "TilizeWidthSharded"
            return "TilizeMultiCoreSharded"
        return "TilizeMultiCoreDefault"
    b, tpc, tpr = _batch_rows(t["shape"])
    if _wide_block(tpr, tpc, b):
        return "TilizeMultiCoreDefault" if quasar_copy else "TilizeMultiCoreBlock"
    return "TilizeMultiCoreDefault"


def _key_tilize_core(op, t, out_mem, dout, use_mc=True, sub=False):
    q = op.startswith("ttnn.experimental.quasar")
    fac = _tilize_factory(t, out_mem, dout, use_mc, sub, quasar_copy=q)
    return (fac, _mkey(t.get("mem")), _mkey(out_mem)) + _dt_flags(t["dtype"], dout)


def _twvp_factory(t, out_padded, out_mem, use_mc=True, quasar_copy=False):
    m_in = t.get("mem")
    if _sh(m_in):
        ok = (
            _ml(m_in) == "WS"
            and _buf(m_in) == "L1"
            and _buf(out_mem) == "L1"
            and _ml(out_mem) == "WS"
            and list(t["shape"][:-2]) == list(out_padded[:-2])
            and t["shape"][-1] == out_padded[-1]
        )
        return "TilizeWithValPaddingMultiCoreDefault" if (quasar_copy or not ok) else "TilizeWithValPaddingSharded"
    if not use_mc:
        return "TilizeWithValPaddingSingleCore"
    if quasar_copy:
        return "TilizeWithValPaddingMultiCoreDefault"
    b, tpc, tpr = _batch_rows(out_padded)
    if tpr > 128 and b * tpc * -(-tpr // 128) < GRID:  # Quasar guard (device op :77-90)
        return "TilizeWithValPaddingMultiCoreBlockInterleaved"
    if _wide_block(tpr, tpc, b):
        return "TilizeWithValPaddingMultiCoreBlockInterleaved"
    return "TilizeWithValPaddingMultiCoreDefault"


def _key_twvp_core(op, t, out_padded, out_mem, dout, use_mc=True):
    q = op.startswith("ttnn.experimental.quasar")
    fac = _twvp_factory(t, out_padded, out_mem, use_mc, quasar_copy=q)
    # padding amounts are runtime args of the same reader (no define): not in the key
    return (fac, _mkey(t.get("mem")), _mkey(out_mem)) + _dt_flags(t["dtype"], dout)


def _untilize_factory(t, out_mem, use_mc=True, sub=False, quasar_copy=False):
    m_in = t.get("mem")
    if not use_mc:
        return "UntilizeSingleCore"
    if sub:
        return "UntilizeSubCoreGrids"
    if _sh(m_in) and _sh(out_mem) and _buf(m_in) == "L1" and _buf(out_mem) == "L1" and _ml(m_in) == _ml(out_mem):
        if _ml(m_in) == "ND":
            if quasar_copy:
                return "UntilizeNDIdentical"
        elif _norm_shard(m_in.get("shard")) == _norm_shard(out_mem.get("shard")):
            return "UntilizeShardSpecIdentical"
    if not _sh(m_in) and not _sh(out_mem):
        b, tpc, tpr = _batch_rows(t["shape"])
        if _wide_block(tpr, b * tpc, 1):
            return "UntilizeBlock"
    if _ml(m_in) == "ND":
        return "UntilizeNDShardInput"
    return "UntilizeMultiCore"


def _key_untilize_core(op, t, out_mem, use_mc=True, sub=False):
    q = op.startswith("ttnn.experimental.quasar")
    s = list(t["shape"]) or [1]
    if not _sh(t.get("mem")) and not _tile_aligned2(s):
        # untilize_native: padded non-sharded input -> untilize_with_unpadding (untilize.cpp:58-66)
        return ("untilize_with_unpadding",) + _key_uwu_core(op, t, s, out_mem, use_mc)
    fac = _untilize_factory(t, out_mem, use_mc, sub, quasar_copy=q)
    return (fac, _mkey(t.get("mem")), _mkey(out_mem)) + _dt_flags(t["dtype"], _untilize_out(t["dtype"]))


def _uwu_factory(t, out_mem, use_mc=True, quasar_copy=False):
    m_in = t.get("mem")
    if _sh(m_in):
        return (
            "UntilizeWithUnpaddingMultiCoreNDSharded" if _ml(m_in) == "ND" else "UntilizeWithUnpaddingMultiCoreSharded"
        )
    if _sh(out_mem) and not quasar_copy:
        return "UntilizeWithUnpaddingMultiCoreInterleaved"
    if not use_mc:
        return "UntilizeWithUnpaddingSingleCore"
    b, tpc, tpr = _batch_rows(t["shape"])
    if _wide_block(tpr, tpc, b):
        return "UntilizeWithUnpaddingMultiCoreBlockInterleaved"
    return "UntilizeWithUnpaddingMultiCoreInterleaved"


def _key_uwu_core(op, t, out_logical, out_mem, use_mc=True):
    q = op.startswith("ttnn.experimental.quasar")
    fac = _uwu_factory(t, out_mem, use_mc, quasar_copy=q)
    return (fac, _mkey(t.get("mem")), _mkey(out_mem)) + _dt_flags(t["dtype"], _untilize_out(t["dtype"]))


def _to_layout_core(op, t, target, dout, out_mem):
    """to_layout lowering (core/to_layout/to_layout_op.cpp:65-225)."""
    if t["layout"] == target:
        return ("NO_DEVICE_OP", "same_layout")
    s = list(t["shape"]) or [1]
    if len(s) == 1:
        s = [1] + s
    if target == "ROW_MAJOR":
        if _tile_aligned2(s):
            return ("untilize",) + _key_untilize_core(op, _t(t, shape=s), out_mem)
        return ("untilize_with_unpadding",) + _key_uwu_core(op, _t(t, shape=s), s, out_mem)
    if _tile_aligned2(s):
        return ("tilize",) + _key_tilize_core(op, _t(t, shape=s), out_mem, dout)
    padded = s[:-2] + [_rup(s[-2]), _rup(s[-1])]
    if _ml(t.get("mem")) == "HS":
        return ("pad>tilize", "HS")
    return ("tilize_with_val_padding",) + _key_twvp_core(op, _t(t, shape=s), padded, out_mem, dout)


def _flat(k):
    return "|".join(str(x) for x in k if x != "")


# =============================================================================
# reshape / view family
# =============================================================================


def _resolve_shape(target, vol):
    target = list(target)
    if -1 in target:
        known = _prod([d for d in target if d != -1]) or 1
        target[target.index(-1)] = vol // known
    return target


def _reshape_core(op, t, out_shape, out_padded, out_mem, pad_value=None):
    s = list(t["shape"]) or [1]
    lay, dt, m_in = t["layout"], t["dtype"], t.get("mem")
    out_mem = out_mem or m_in
    q = op == "ttnn.experimental.quasar.reshape"
    in_padded = s[:-2] + [_rup(s[-2]), _rup(s[-1])] if (lay == "TILE" and len(s) >= 2) else s
    if out_padded is None:
        out_padded = (
            out_shape[:-2] + [_rup(out_shape[-2]), _rup(out_shape[-1])]
            if (lay == "TILE" and len(out_shape) >= 2)
            else out_shape
        )
    if s == out_shape and in_padded == out_padded and _same_mem(m_in, out_mem):
        return ("NO_DEVICE_OP", "same_shape")
    if _prod(s) == 0:
        return ("NO_DEVICE_OP", "zero_volume")
    if s == out_shape and in_padded == out_padded:
        return ("to_memory_config",) + _tmc_core(op, t, out_mem, None)
    if _ml(m_in) == "ND" or _ml(out_mem) == "ND":
        return ("ND_SHARDED_RESHAPE", lay)  # R:741-793 (DRAM round-trip); not modelled further
    h_in = in_padded[-2] if len(in_padded) >= 2 else 1
    h_out = out_padded[-2] if len(out_padded) >= 2 else 1
    view = (
        s[-1] == out_shape[-1]
        and _sh(m_in) == _sh(out_mem)
        and _buf(m_in) == _buf(out_mem)
        and (lay == "ROW_MAJOR" or h_in == h_out or (h_in % T == 0 and h_out % T == 0))
    )
    if view:
        return ("NO_DEVICE_OP", "view")
    if _prod(s) != _prod(out_shape):
        return ("NO_DEVICE_OP", "padded_view") if lay == "TILE" else ("FATAL", "volume")
    pre = "s2i>" if _sh(m_in) and lay == "ROW_MAJOR" else ""
    post = ">i2s" if _sh(out_mem) and lay == "ROW_MAJOR" else ""
    if lay == "ROW_MAJOR":
        # src_aligned_to_16/64 are bool CTAs selecting kernel branches (reshape_rm_program_factory.cpp:197-198);
        # a second (writer) kernel instance exists iff pages divide and dst page %16==0 or output not DRAM (:97-98)
        two = (_aligned_bytes(out_shape[-1], dt) or _buf(out_mem) != "DRAM") and (
            (s[-1] % out_shape[-1] == 0) or (out_shape[-1] % s[-1] == 0)
        )
        return (
            f"{pre}ReshapeViewRM{post}",
            "src16" if _aligned_bytes(s[-1], dt) else "src_unal",
            "src64" if _aligned_bytes(s[-1], dt, 64) else "",
            "2kernels" if two else "1kernel",
        )
    if _mx(dt):  # qsr reshape.cpp:386 / reshape_device_operation.cpp:27; base validate lacks MX dtypes
        return ("FATAL", "mx_data_moving_reshape")
    tc = "typecast>" if (_bfp(dt) and (q and dt == "BFLOAT8_B" or not q)) else ""
    fill = "fill_pad>" if (tc or pad_value is not None) and not (_tile_aligned2(out_shape)) else ""
    return (
        f"{tc}ReshapeViewTiled{'>' + fill[:-1] if fill else ''}{'>typecast' if tc else ''}",
        _mkey(m_in),
        _mkey(out_mem),
    )


def _key_reshape(rec, op):
    t = _arg(rec, 0, "input_tensor")
    shp = _arg(rec, 1, "shape")
    pad = _arg(rec, 2, "padded_shape")
    if not _is_t(t) or shp is None:
        return (op, "UNRESOLVED")
    out = _resolve_shape(shp, _prod(t["shape"]))
    return _reshape_core(op, t, out, list(pad) if pad else None, _mem_arg(rec, 3), _arg(rec, None, "pad_value"))


def _sq_dims(d, rank):
    d = d if isinstance(d, (list, tuple)) else [d]
    return sorted({x % rank for x in d})


def _squeeze_out(t, dim):
    s = list(t["shape"])
    if dim is None:
        return [x for x in s if x != 1]
    dims = _sq_dims(dim, len(s))
    return [x for i, x in enumerate(s) if not (i in dims and x == 1)]


def _unsqueeze_out(t, dim):
    s = list(t["shape"])
    d = dim if dim >= 0 else dim + len(s) + 1
    return s[:d] + [1] + s[d:]


def _key_squeeze(rec, op):
    t = _arg(rec, 0)
    if not _is_t(t):
        return (op, "UNRESOLVED")
    if op == "ttnn.unsqueeze_to_4D":
        s = list(t["shape"])
        if len(s) > 4:
            return ("FATAL", "rank>4")
        out = [1] * (4 - len(s)) + s
    elif op == "ttnn.squeeze":
        out = _squeeze_out(t, _arg(rec, 1, "dim"))
    else:
        out = _unsqueeze_out(t, _arg(rec, 1, "dim"))
    if out == list(t["shape"]):
        return ("NO_DEVICE_OP", "same_shape")
    return _reshape_core("ttnn.reshape", t, out, None, None)


def _key_view(rec, op):
    t = _arg(rec, 0)
    if not _is_t(t):
        return (op, "UNRESOLVED")
    return ("NO_DEVICE_OP", op.split(".")[-1], t["layout"])


def _shrink_reshape(rec, op):
    t = _arg(rec, 0)
    k = kernel_key(rec)
    lay, dt = t["layout"], t["dtype"]
    rin = len(t["shape"])
    shp = _arg(rec, 1, "shape")
    rout = len(shp) if shp is not None else rin

    def pad_rank(x, r):
        if len(x) >= r:
            return x[len(x) - r :] if _prod(x[: len(x) - r]) == 1 else None
        return [1] * (r - len(x)) + x

    pairs = []
    if k[0] == "NO_DEVICE_OP" or lay == "TILE":
        h = 32
        pairs += [
            ([h, 32], [h, 32]),
            ([32, 64], [64, 32]),
            ([32, 32], [16, 64]),
            ([16, 64], [32, 32]),
            ([1, 64], [2, 32]),
        ]
        pairs += [([1, 32], [32]), ([32], [1, 32]), ([2, 32], [64]), ([64], [2, 32])]
        pairs += [([2, 32, 32], [64, 32]), ([64, 32], [2, 32, 32]), ([2, 1, 32], [1, 64])]
    if lay == "ROW_MAJOR":
        ws = {(True, True): 32, (True, False): 8, (False, False): 3}
        e = _es(dt)
        for a in (32 * 2 // e if e else 32, 8 * 2 // max(e, 1), 3, 1, 2):
            for b in (2 * a, a // 2 if a % 2 == 0 else None, 32, 8, 16, 3, 6, 1):
                if not b or a == b:
                    continue
                L = a * b // math.gcd(a, b)
                pairs.append(([L // a * (2 if L // a == 1 else 1), a], [L // b * (2 if L // a == 1 else 1), b]))
                pairs.append(([L // a, a], [L // b, b]))
        del ws
    cands = []
    for pin, pout in pairs:
        i2, o2 = pad_rank(list(pin), rin), pad_rank(list(pout), rout)
        if i2 is None or o2 is None:
            continue
        c = copy.deepcopy(rec)
        newt = _resize(t, i2)
        _set_arg(c, 0, "input_tensor", newt)
        _set_arg(c, 1, "shape", _lit(o2))
        if len(c.get("args", [])) > 2 and op not in ("ttnn.experimental.alias_view",):
            # explicit padded shape: keep its relation (logical vs padded) by recomputing as tile-rounded
            pad = _arg(rec, 2)
            if isinstance(pad, (list, tuple)) and len(pad) == rout:
                c["args"][2] = _lit(o2[:-2] + [_rup(o2[-2]), _rup(o2[-1])] if len(o2) >= 2 else o2)
        mo = _mem_arg(c, 3)
        if mo is not None and _sh(mo):
            c["kwargs"]["memory_config"] = _mk_mem(mo, o2, lay, dt) if "memory_config" in c.get("kwargs", {}) else None
        cands.append(c)
    return cands


def _shrink_squeeze(rec, op):
    t = _arg(rec, 0)
    s = list(t["shape"])
    cands = []
    for big in (False, True):
        new = [x if x == 1 else (_sd(x, big) if i >= len(s) - 2 else _sl(x, big)) for i, x in enumerate(s)]
        c = copy.deepcopy(rec)
        _set_arg(c, 0, "input_tensor", _resize(t, new))
        cands.append(c)
    return cands


def _shrink_view(rec, op):
    t = _arg(rec, 0)
    s = list(t["shape"])
    if op == "ttnn.experimental.alias_view":
        return []  # alias geometry is tied to DRAM bank counts (view.cpp:77); keep as captured
    shp = _arg(rec, 1, "shape")
    if shp is None:
        return []
    out = _resolve_shape(shp, _prod(s))
    cands = []
    # keep last two dims' tile class, collapse leading dims to 1
    nin = [1] * (len(s) - 2) + [_sd(s[-2]), _sd(s[-1])] if len(s) >= 2 else [_sd(s[-1])]
    if len(out) >= 2 and len(s) >= 2:
        nout = [1] * (len(out) - 2) + nin[-2:]
        c = copy.deepcopy(rec)
        _set_arg(c, 0, "input_tensor", _resize(t, nin))
        _set_arg(c, 1, "shape", _lit(nout))
        cands.append(c)
    return cands


# =============================================================================
# to_layout / tilize / untilize
# =============================================================================


def _key_to_layout(rec, op):
    t = _arg(rec, 0, "tensor")
    lay = _arg(rec, 1, "layout")
    if not _is_t(t) or lay is None:
        return (op, "UNRESOLVED")
    dout = _arg(rec, 2, "dtype") or t["dtype"]
    out_mem = _mem_arg(rec, 3) or t.get("mem")
    return _to_layout_core(op, t, lay, dout, out_mem)


def _key_tilize(rec, op):
    t = _arg(rec, 0, "input_tensor")
    if not _is_t(t):
        return (op, "UNRESOLVED")
    if t["layout"] == "TILE":
        return ("NO_DEVICE_OP", "already_tile")
    out_mem = _mem_arg(rec, None) or t.get("mem")
    dout = _arg(rec, None, "dtype") or t["dtype"]
    return _key_tilize_core(
        op, t, out_mem, dout, bool(_arg(rec, None, "use_multicore", True)), bool(_arg(rec, None, "sub_core_grids"))
    )


def _key_twvp(rec, op):
    t = _arg(rec, 0, "input_tensor")
    if not _is_t(t):
        return (op, "UNRESOLVED")
    if t["layout"] == "TILE":
        return ("NO_DEVICE_OP", "already_tile")
    s = list(t["shape"]) or [1]
    if op == "ttnn.tilize_with_zero_padding":
        padded = s[:-2] + [_rup(s[-2]), _rup(s[-1])] if len(s) >= 2 else [_rup(s[-1])]
    else:
        padded = list(_arg(rec, 1, "output_padded_shape") or _arg(rec, 1, "output_tensor_shape") or s)
    out_mem = _mem_arg(rec, None) or t.get("mem")
    dout = _arg(rec, None, "output_dtype") or t["dtype"]
    return _key_twvp_core(op, t, padded, out_mem, dout, bool(_arg(rec, None, "use_multicore", True)))


def _key_untilize(rec, op):
    t = _arg(rec, 0, "input_tensor")
    if not _is_t(t):
        return (op, "UNRESOLVED")
    if _prod(t["shape"]) == 0:
        return ("NO_DEVICE_OP", "empty")
    out_mem = _mem_arg(rec, None) or t.get("mem")
    sub = bool(_arg(rec, None, "sub_core_grids"))
    if sub and not _sh(t.get("mem")):
        # untilize_device_operation.cpp (quasar and mainline, #51216): the sub_core_grids writer only handles a single
        # tile row (ntiles_per_column = tensor height / 32 must be 1)
        s = list(t["shape"]) or [1]
        rows = _prod(s[:-2]) * (-(-s[-2] // T) * T) if len(s) >= 2 else T
        if rows // T != 1:
            return (op, "FATAL", "sub_core_grids_multi_tile_row")
    return _key_untilize_core(op, t, out_mem, bool(_arg(rec, None, "use_multicore", True)), sub)


def _key_uwu(rec, op):
    t = _arg(rec, 0, "input_tensor")
    end = _arg(rec, 1, "output_tensor_end")
    if not _is_t(t) or end is None:
        return (op, "UNRESOLVED")
    out_logical = [e + 1 for e in end]
    out_mem = _mem_arg(rec, None) or t.get("mem")
    return _key_uwu_core(op, t, out_logical, out_mem, bool(_arg(rec, None, "use_multicore", True)))


def _layout_shape_cands(s, two_rows_first=True):
    """Shapes for a single-tensor layout op: leading dims -> 1/2, last two dims -> tile-class minimum."""
    s = list(s) or [1]
    out = []
    lead = s[:-2]
    for big_h in (True, False) if two_rows_first else (False, True):
        for two in (False, True):
            if len(s) >= 2:
                h = s[-2]
                hh = _sd(h, big_h) if h % T == 0 else _sd(h)
                out.append([_sl(x, two) for x in lead] + [hh, _sd(s[-1])])
            else:
                out.append([_sd(s[-1])])
    # wide-row Block variants: 1 tile-row, 33 or 129 tiles wide, plus the original row residue
    if len(s) >= 2:
        for tpr in (33, 129):
            w = tpr * T if s[-1] % T == 0 else (tpr - 1) * T + s[-1] % T
            out.append([1 for _ in lead] + [_sd(s[-2]), w])
    out.append(s)
    return out


def _shrink_single_tensor(rec, op, extra=None):
    t = _arg(rec, 0, "input_tensor")
    cands = []
    for shp in _layout_shape_cands(t["shape"]):
        for n in (2, 1):
            c = copy.deepcopy(rec)
            _set_arg(c, 0, "input_tensor", _resize(t, shp, n))
            mo = c.get("kwargs", {}).get("memory_config")
            if isinstance(mo, dict) and _sh(mo):
                c["kwargs"]["memory_config"] = _mk_mem(mo, shp, _out_layout(op, t), t["dtype"], n)
                c["kwargs"]["memory_config"]["k"] = "mem"
            if extra:
                extra(c, t, shp)
            cands.append(c)
    return cands


def _out_layout(op, t):
    if "untilize" in op:
        return "ROW_MAJOR"
    if "tilize" in op:
        return "TILE"
    return t["layout"]


def _shrink_to_layout(rec, op):
    def fix(c, t, shp):
        mo = _arg(c, 3)
        if isinstance(mo, dict) and _sh(mo) and len(c["args"]) > 3:
            c["args"][3] = dict(_mk_mem(mo, shp, _arg(rec, 1), t["dtype"]), k="mem")

    cands = _shrink_single_tensor(rec, op, fix)
    if _arg(rec, 1, "layout") != "TILE":
        return cands

    # A sharded input keeps its shard spec through to_layout(TILE): tensor_layout.cpp:88 requires the physical
    # shard to be tile sized and tensor_spec.cpp:201 requires the tile-padded tensor to fit the shard grid. The
    # generic resize sizes a height shard from the row-major rows, so rebuild it as [32, W] tiles on as many
    # cores as the tile-padded height needs (the model's shard is [32, W] too); drop candidates that cannot fit.
    def tile_fit(c):
        t_in = _arg(c, 0, "input_tensor") or {}
        mem = t_in.get("mem") or {}
        sh = mem.get("shard")
        if not sh:
            return True
        if mem.get("layout") != "HEIGHT_SHARDED":
            return not any(int(x) % T for x in sh["shape"])
        shape = list(t_in["shape"])
        rows = _rup(shape[-2]) if len(shape) >= 2 else T
        for d in shape[:-2]:
            rows *= d
        n = -(-rows // T)
        if n > 2:
            return False
        sh["shape"] = [T, _rup(shape[-1])]
        sh["grid"] = [[0, 0, n - 1, 0]]
        return True

    return [c for c in cands if tile_fit(c)]


def _shrink_twvp(rec, op):
    def fix(c, t, shp):
        if op == "ttnn.tilize_with_zero_padding":
            return
        old = list(_arg(rec, 1, "output_padded_shape") or t["shape"])
        s = list(t["shape"])
        new = []
        for i, (a, b) in enumerate(zip(s, old)):
            d = b - a
            if i >= len(s) - 2:
                new.append(shp[i] + (d if d < T else _sd(d)))
            else:
                new.append(shp[i] + (0 if d == 0 else 1))
        if new and shp[-1] % T == 0 and old[-1] % T == 0:
            pass
        new[-1] = _rup(new[-1]) if old[-1] % T == 0 else new[-1]
        if len(new) >= 2:
            new[-2] = _rup(new[-2]) if old[-2] % T == 0 else new[-2]
        _set_arg(c, 1, "output_padded_shape", _lit(new))

    return _shrink_single_tensor(rec, op, fix)


def _shrink_uwu(rec, op):
    def fix(c, t, shp):
        end = list(_arg(rec, 1, "output_tensor_end"))
        s = list(t["shape"])
        new = []
        for i, (e, n) in enumerate(zip(end, s)):
            cut = _rup(n) - (e + 1) if i >= len(s) - 2 else n - (e + 1)
            if i >= len(s) - 2:
                new.append(_rup(shp[i]) - (0 if cut == 0 else (cut % T or T)) - 1)
            else:
                new.append(shp[i] - 1 - (0 if cut == 0 else min(cut, shp[i] - 1)))
        _set_arg(c, 1, "output_tensor_end", _lit([max(0, x) for x in new]))

    return _shrink_single_tensor(rec, op, fix)


# =============================================================================
# to_memory_config / i2s / s2i / reshard / copies
# =============================================================================


def _reshard_factory(t, m_in, m_out, quasar_copy=False):
    lay = t["layout"]
    li, lo = _ml(m_in), _ml(m_out)
    bi, bo = _buf(m_in), _buf(m_out)
    legacy = li != "ND" and lo != "ND"
    dram = "DRAM" in (bi, bo)
    if legacy:
        if li == lo and li in ("HS", "WS"):
            legal = "L1" in (bi, bo)
        else:
            legal = bo == "L1"
        if legal:
            if li == "HS" and lo == "HS":
                return f"ReshardSameWidth<{'L1' if bo == 'L1' else 'DRAM'}>"
            if li == "WS" and lo == "WS" and lay == "ROW_MAJOR":
                if bo == "L1":
                    W = _phys_hw(t["shape"], lay)[1]
                    so = m_out["shard"]
                    n = _mem_cores(m_out)
                    if quasar_copy:
                        g = so["grid"][0]
                        nx = g[2] - g[0] + 1
                        n = nx if nx > 1 else g[3] - g[1] + 1
                    return "ReshardGeneric(padW)" if n * so["shape"][1] > W else "ReshardSameHeight<L1>"
                return "ReshardSameHeight<DRAM>"
            if not dram or quasar_copy:
                diffw = m_in["shard"]["shape"][1] != m_out["shard"]["shape"][1]
                return "ReshardGeneric" + ("(diffwidth)" if diffw else "")
    if bi == "DRAM" and bo == "DRAM":
        return "NdReshardCopyPages"
    if bi == "L1" and bo == "L1":
        return "NdCopyLocal<out>"
    if bi == "DRAM":
        return "NdCopyLocal<in>"
    return "NdCopyLocal<out>"


def _tmc_core(op, t, out_mem, dtype):
    m_in = t.get("mem")
    q = op.startswith("ttnn.experimental.quasar")
    dchg = dtype is not None and dtype != t["dtype"]
    dflag = "dtype_chg" if dchg else ""
    if _same_mem(m_in, out_mem) and not dchg:
        return ("NO_DEVICE_OP", "same_memory_config")
    if (_ml(m_in) == "BS" and _buf(m_in) == "DRAM") or (_ml(out_mem) == "BS" and _buf(out_mem) == "DRAM"):
        return ("FATAL", "block_sharded_dram")
    lay = t["layout"]
    if _sh(m_in) and _sh(out_mem):
        wa = (
            m_in.get("shard")
            and out_mem.get("shard")
            and m_in["shard"]["shape"][1] != out_mem["shard"]["shape"][1]
            and _ml(m_in) != _ml(out_mem)
            and lay == "ROW_MAJOR"
            and _ml(m_in) != "ND"
            and _ml(out_mem) != "ND"
        )
        if not wa and dchg:
            return (
                "CopyDefault" + ("RowMajor" if lay == "ROW_MAJOR" else "Tilized"),
                _mkey(m_in),
                _mkey(out_mem),
                lay,
                dflag,
            )
        if not wa:
            return ("reshard", _reshard_factory(t, m_in, out_mem, q), _mkey(m_in), _mkey(out_mem), lay)
        return ("ShardedToInterleaved>InterleavedToSharded", _mkey(m_in), _mkey(out_mem), lay)
    if not _sh(m_in) and _sh(out_mem):
        return ("InterleavedToSharded",) + _i2s_flags(t, out_mem, dchg)
    if _sh(m_in) and not _sh(out_mem) and _buf(m_in) == "L1" and _ml(m_in) != "ND":
        return ("ShardedToInterleaved", _mkey(m_in), lay, dflag)
    return ("CopyDefault" + ("RowMajor" if lay == "ROW_MAJOR" else "Tilized"), _mkey(m_in), _mkey(out_mem), lay, dflag)


def _i2s_flags(t, out_mem, dchg):
    lay = t["layout"]
    return (
        _mkey(t.get("mem")),
        _mkey(out_mem),
        lay,
        "dtype_chg" if dchg else "",
    )


def _key_tmc(rec, op):
    t = _arg(rec, 0)
    out_mem = _mem_arg(rec, 1)
    if not _is_t(t) or out_mem is None:
        return (op, "UNRESOLVED")
    return _tmc_core(op, t, out_mem, _arg(rec, 2, "dtype"))


def _key_i2s(rec, op):
    t = _arg(rec, 0)
    out_mem = _mem_arg(rec, 1)
    if not _is_t(t):
        return (op, "UNRESOLVED")
    if out_mem is None:  # (grid, shard_shape, layout, orientation) overload
        lay = _arg(rec, 3, "shard_scheme")
        out_mem = {"layout": lay or "HEIGHT_SHARDED", "buffer": "L1", "shard": None}
    dt = _arg(rec, None, "output_dtype")
    return ("InterleavedToSharded",) + _i2s_flags(t, out_mem, dt is not None and dt != t["dtype"])


def _key_s2i(rec, op):
    t = _arg(rec, 0)
    if not _is_t(t):
        return (op, "UNRESOLVED")
    out_mem = _mem_arg(rec, 1) or {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
    m_in = t.get("mem")
    if _buf(m_in) != "L1" or _ml(m_in) == "ND":
        return ("FATAL", "s2i_input_not_L1_legacy")
    dt = _arg(rec, None, "output_dtype")
    return ("ShardedToInterleaved", _mkey(m_in), t["layout"], "dtype_chg" if dt and dt != t["dtype"] else "")


def _key_reshard(rec, op):
    t = _arg(rec, 0)
    out_mem = _mem_arg(rec, 1, "output_memory_config")
    if not _is_t(t) or out_mem is None:
        return (op, "UNRESOLVED")
    return (
        _reshard_factory(t, t["mem"], out_mem, op.startswith("ttnn.experimental.quasar")),
        _mkey(t["mem"]),
        _mkey(out_mem),
        t["layout"],
    )


def _key_copy(rec, op):
    a = _arg(rec, 0)
    if not _is_t(a):
        return (op, "UNRESOLVED")
    b = _arg(rec, 1)
    if _is_t(b):
        out_mem, dout = b.get("mem"), b["dtype"]
    else:
        out_mem = _mem_arg(rec, 1) or a.get("mem")
        dout = _arg(rec, 2, "dtype") or a["dtype"]
    lay = a["layout"]
    dchg = "dtype_chg" if dout != a["dtype"] else ""
    if _same_mem(a.get("mem"), out_mem) and _ml(a.get("mem")) != "ND":
        return ("CopySameMemoryConfig", _mkey(out_mem), lay, dchg)
    return (
        "CopyDefault" + ("RowMajor" if lay == "ROW_MAJOR" else "Tilized"),
        _mkey(a.get("mem")),
        _mkey(out_mem),
        lay,
        dchg,
    )


def _key_clone(rec, op):
    a = _arg(rec, 0)
    if not _is_t(a):
        return (op, "UNRESOLVED")
    out_mem = _mem_arg(rec, None) or a.get("mem")
    dout = _arg(rec, None, "dtype") or a["dtype"]
    mi = a.get("mem")
    if _sh(mi) != _sh(out_mem):
        return ("FATAL", "clone_sharded_interleaved_mix")
    l1sh = _sh(mi) and _buf(mi) == "L1" and _buf(out_mem) == "L1"
    return (
        "CloneProgramFactory",
        "shards_in_l1" if l1sh else "interleaved_kernels",
        a["layout"],
        "dtype_chg" if dout != a["dtype"] else "",
    )


def _key_move(rec, op):
    a = _arg(rec, 0)
    if not _is_t(a):
        return (op, "UNRESOLVED")
    if _sh(a.get("mem")):
        return ("MoveSharded", _ml(a.get("mem")), a["layout"])
    # overlap vs not depends on live allocator state; statically assume the common non-overlapping move
    q = op.startswith("ttnn.experimental.quasar")
    return ("MoveMultiCore" + ("(qsr_kernels)" if q else "(CopySameMemoryConfig)"), a["layout"])


def _canon_2d(t, n_h, n_w):
    """Small [.., H, W] shapes for a sharded tensor: H/W rounded to its tile/alignment class."""
    s = list(t["shape"]) or [1]
    lay = t["layout"]
    lead = [1] * (len(s) - 2)
    if lay == "TILE":
        h = (32 * n_h) if s[-2] % T == 0 else (32 * (n_h - 1) + (s[-2] % T))
        w = (32 * n_w) if s[-1] % T == 0 else (32 * (n_w - 1) + (s[-1] % T))
    else:
        unit = max(1, L1_ALIGN // _es(t["dtype"]))
        h = n_h
        w = (32 * n_w) if s[-1] % T == 0 else (unit * n_w if s[-1] % unit == 0 else 32 * (n_w - 1) + s[-1] % T)
    if len(s) == 1:
        return [w]
    return lead + [h, w]


def _shrink_mem_pair(rec, op, in_i=0, out_i=1, out_name="memory_config"):
    t = _arg(rec, in_i)
    out_mem = _mem_arg(rec, out_i, out_name)
    if any(
        _sh(m) and not isinstance(m.get("shard"), dict) for m in _walk_mems([rec.get("args"), rec.get("kwargs")], [])
    ):
        return []  # placeholder shard ("<op> default"): the runner derives it from the recorded shape; keep shapes
    cands = []
    for n_h, n_w in ((2, 2), (2, 1), (1, 2), (1, 1), (3, 2), (2, 3), (4, 4)):
        shp = _canon_2d(t, n_h, n_w)
        for n, n_out in ((2, 2), (2, 1), (1, 2), (1, 1)):
            for uneven in (False, True):
                c = copy.deepcopy(rec)
                c["args"][in_i] = _resize(t, shp, n, uneven)
                if out_mem is not None:
                    nm = dict(_mk_mem(out_mem, shp, t["layout"], t["dtype"], n_out, uneven), k="mem")
                    _set_arg(c, out_i, out_name, nm)
                b = _arg(c, 1)
                if _is_t(b):  # copy(src, dst)
                    c["args"][1] = _resize(_arg(rec, 1), shp, n, uneven)
                cands.append(c)
    return cands


# =============================================================================
# slice family
# =============================================================================


def _norm_slices(t, begins, ends, steps):
    s = list(t["shape"])
    r = len(s)
    b = [0] * r if begins is None else list(begins)
    e = list(s) if ends is None else list(ends)
    st = [1] * r if not steps else list(steps)
    b = [x + s[i] if x < 0 else x for i, x in enumerate(b)]
    e = [min(x + s[i] if x < 0 else x, s[i]) for i, x in enumerate(e)]
    return b, e, st


def _slice_core(op, t, b, e, st, out_mem):
    s = list(t["shape"])
    r = len(s)
    lay = t["layout"]
    m_in = t.get("mem")
    out_mem = out_mem or m_in
    if r == 0:
        return ("NO_DEVICE_OP", "rank0")
    if all(x == 1 for x in st) and all(x == 0 for x in b) and e == s:
        if _same_mem(m_in, out_mem):
            return ("NO_DEVICE_OP", "full_slice")
        return ("to_memory_config",) + _tmc_core(op, t, out_mem, None)
    out_shape = [-(-(e[i] - b[i]) // st[i]) for i in range(r)]
    if any(x <= 0 for x in out_shape):
        return ("NO_DEVICE_OP", "empty")
    strided = any(x != 1 for x in st)
    rm_only = lay != "TILE" or strided or r == 1 or b[-1] % T != 0 or (r >= 2 and b[-2] % T != 0)
    if lay == "TILE" and strided and t["dtype"] == "BFLOAT8_B":
        return ("FATAL", "strided_bfp8")
    if rm_only and _mx(t["dtype"]):  # experimental/quasar/slice/slice.cpp:410 (base has no MX row-major staging either)
        return ("FATAL", "mx_subtile_slice")
    composite = ""
    if _sh(m_in) and lay == "ROW_MAJOR":
        if _ml(m_in) in ("BS", "WS") and (s[-1] % T or b[-1]):
            composite = "via_L1_interleaved"
        elif _ml(m_in) == "HS" and (s[-1] % T or (r >= 2 and s[-2] % T)) and not (_ml(out_mem) == "HS" and not strided):
            composite = "via_L1_interleaved"
    if _ml(out_mem) in ("BS", "WS") and lay == "ROW_MAJOR" and s[-1] % T:
        composite = "via_L1_interleaved"
    if lay == "TILE" and rm_only and (_ml(m_in) in ("BS", "WS") or _ml(out_mem) in ("BS", "WS")):
        composite = "via_L1_interleaved"
    if rm_only:
        fac_mem_in = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None} if composite else m_in
        fac_mem_out = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None} if composite else out_mem
        if _ml(fac_mem_in) == "HS" and _ml(fac_mem_out) == "HS" and not strided and _aligned_bytes(b[-1], t["dtype"]):
            fac = "SliceRmSharded"
        elif strided:
            fac = "SliceRmStride" + ("4d" if r <= 4 else "Nd")
        else:
            fac = "SliceRm"  # begin misalignment is a runtime tt_memmove fixup (slice_program_factory_rm.cpp:204-225)
        if lay == "TILE":
            pre = _flat(_to_layout_core(op, _t(t, shape=s), "ROW_MAJOR", t["dtype"], m_in))
            post = _flat(_to_layout_core(op, _t(t, shape=out_shape, layout="ROW_MAJOR"), "TILE", t["dtype"], out_mem))
            return (f"[{pre}]>{fac}>[{post}]", composite)
        return (fac, composite, _mkey(fac_mem_in), _mkey(fac_mem_out))
    ntiles = _prod(out_shape[:-2]) * -(-out_shape[-2] // T) * -(-out_shape[-1] // T)
    per_core = -(-ntiles // min(ntiles, GRID))
    batched = per_core >= 8  # Quasar-only batched reader/writer (slice_program_factory_tile.cpp:27-48)
    return ("SliceTile" + ("(qsr_batched)" if batched else ""), composite, _mkey(m_in), _mkey(out_mem))


def _key_slice(rec, op):
    t = _arg(rec, 0, "input_tensor")
    if not _is_t(t):
        return (op, "UNRESOLVED")
    b, e = _arg(rec, 1, "starts"), _arg(rec, 2, "ends")
    if _is_t(b) or _is_t(e):
        return ("SliceTileTensorArgs" if t["layout"] == "TILE" else "host_read>slice", t["layout"])
    st = _arg(rec, 3, "steps") or _arg(rec, None, "slice_step")
    b, e, st = _norm_slices(t, b, e, st)
    return _slice_core(op, t, b, e, st, _mem_arg(rec, None))


def _getitem_bes(t, sl):
    s = list(t["shape"])
    b, e, st = [], [], []
    for i, n in enumerate(s):
        x = sl[i] if i < len(sl) else [None, None, None]
        if isinstance(x, int):
            x = [x, x + 1 if x != -1 else None, None]
        x = list(x) + [None] * (3 - len(x))
        bb = 0 if x[0] is None else (x[0] + n if x[0] < 0 else x[0])
        ee = n if x[1] is None else (x[1] + n if x[1] < 0 else min(x[1], n))
        b.append(bb)
        e.append(ee)
        st.append(1 if x[2] is None else x[2])
    return b, e, st


def _key_getitem(rec, op):
    t = _arg(rec, 0)
    sl = _arg(rec, 1)
    if not _is_t(t) or sl is None:
        return (op, "UNRESOLVED")
    b, e, st = _getitem_bes(t, sl)
    return _slice_core(op, t, b, e, st, None)


def _key_narrow(rec, op):
    t = _arg(rec, 0)
    if not _is_t(t):
        return (op, "UNRESOLVED")
    return ("NO_DEVICE_OP", "narrow_subbuffer_view", t["layout"], _mkey(t.get("mem")))


def _chunk_bounds(n, chunks):
    size = -(-n // chunks)
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def _key_chunk(rec, op):
    t = _arg(rec, 0)
    if not _is_t(t):
        return (op, "UNRESOLVED")
    chunks = _arg(rec, 1, "chunks")
    dim = _arg(rec, 2, "dim", 0)
    s = list(t["shape"])
    d = dim % len(s)
    keys = set()
    for lo, hi in _chunk_bounds(s[d], chunks):
        b = [0] * len(s)
        e = list(s)
        b[d], e[d] = lo, hi
        keys.add(_flat(_slice_core(op, t, b, e, [1] * len(s), None)))
    return ("chunk->slice*",) + tuple(sorted(keys))


def _split_sizes(n, split):
    if isinstance(split, (list, tuple)):
        return list(split)
    return [min(split, n - i) for i in range(0, n, split)]


def _key_split(rec, op):
    t = _arg(rec, 0)
    split = _arg(rec, 1, "split_size")
    if not _is_t(t) or split is None:
        return (op, "UNRESOLVED")
    dim = _arg(rec, 2, "dim", 0)
    s = list(t["shape"])
    r = len(s)
    d = dim % r
    sizes = _split_sizes(s[d], split)
    nch = len(sizes)
    equal = len(set(sizes)) == 1 and sum(sizes) == s[d]
    s4 = ([1] * (4 - r) + s) if r <= 4 else [_prod(s[:-3])] + s[-3:]
    z = s4[0] * s4[1] if nch == 2 else s4[1]
    ok = (
        equal
        and d == r - 1
        and t["layout"] == "TILE"
        and r >= 2
        and z < GRID_X + 1
        and s[-2] // T >= 2
        and s[-1] // T >= 2
        and (_rup(s[-1]) // T) % nch == 0
        and (nch == 2 or s4[0] == 1)
        and nch <= GRID_Y
        and s[-1] % T == 0
    )
    if ok:
        return ("SplitTiled", "two_chunks" if nch == 2 else "n_chunks", _mkey(t.get("mem")))
    keys = set()
    pos = 0
    for sz in sizes:
        b, e = [0] * r, list(s)
        b[d], e[d] = pos, pos + sz
        pos += sz
        keys.add(_flat(_slice_core(op, t, b, e, [1] * r, None)))
    return ("split->slice*",) + tuple(sorted(keys))


def _key_slice_write(rec, op):
    a = _arg(rec, 0)
    o = _arg(rec, 1)
    if not _is_t(a) or not _is_t(o):
        return (op, "UNRESOLVED")
    if _sh(o.get("mem")):
        return ("FATAL", "sharded_output")
    mi = a.get("mem")
    if _sh(mi):
        return (
            "SliceWriteRMShardedInput" if a["layout"] == "ROW_MAJOR" else "SliceWriteTiledShardedInput",
            _ml(mi),
            o["layout"],
        )
    conv = "to_RM>" if (a["layout"] == "TILE" or o["layout"] == "TILE") else ""
    return (f"{conv}SliceWriteRMInterleaved", a["layout"], o["layout"])


def _shrink_slice_dim(n, b, e, s, tiledim):
    L, tail = e - b, n - e
    if b == 0 and e == n and s == 1:
        nn = _sd(n) if tiledim else _sl(n)
        return nn, 0, nn
    if tiledim:
        b2 = 0 if b == 0 else (T if b % T == 0 else b % T)
        L2 = (s * 2 if L >= 2 * s else L) if s > 1 else (_sd(L) if L > 1 else L)
        t2 = 0 if tail == 0 else (T if tail % T == 0 else tail % T)
    else:
        b2 = 0 if b == 0 else 1
        L2 = min(L, 2 * s) if s > 1 else min(L, 1)
        t2 = 0 if tail == 0 else 1
    return b2 + L2 + t2, b2, b2 + L2


def _shrink_slice(rec, op):
    t = _arg(rec, 0, "input_tensor")
    if op == "ttnn.Tensor.__getitem__":
        b, e, st = _getitem_bes(t, _arg(rec, 1))
    else:
        bb, ee = _arg(rec, 1, "starts"), _arg(rec, 2, "ends")
        if _is_t(bb) or _is_t(ee):
            return _shrink_slice_tensor_args(rec, t)
        b, e, st = _norm_slices(t, bb, ee, _arg(rec, 3, "steps") or _arg(rec, None, "slice_step"))
    s = list(t["shape"])
    r = len(s)
    ns, nb, ne = [], [], []
    for i in range(r):
        tiled = i >= r - 2 if t["layout"] == "TILE" else i == r - 1
        x = _shrink_slice_dim(s[i], b[i], e[i], st[i], tiled)
        ns.append(x[0])
        nb.append(x[1])
        ne.append(x[2])
    base = (ns, nb, ne)
    variants = [base]
    # widen the sliced length of dim i by ``grow`` (keeps begin/tail/residue classes): reaches the wide-row Block
    # tilize/untilize of an rm_only TILE slice (33 tiles) and the Quasar batched SliceTile (>= 8 tiles/core on 32 cores)
    for i, grow in ((r - 1, 32 * T), (r - 2, 32 * T), (r - 2, 255 * T), (r - 1, 255 * T)):
        if i < 0 or (r >= 2 and i == r - 2 and t["layout"] != "TILE" and grow > 32 * T):
            continue
        v = [list(x) for x in base]
        v[0][i] += grow
        v[2][i] += grow
        variants.append(tuple(v))
        if r >= 2 and i == r - 1:  # same, plus a tall untouched tail on dim -2 (keeps the input untilize non-wide)
            w = [list(x) for x in v]
            w[0][r - 2] += 64 * T
            variants.append(tuple(w))
    cands = []
    for (ns, nb, ne), n in [(v, n) for v in variants for n in (2, 1)]:
        c = copy.deepcopy(rec)
        _set_arg(c, 0, "input_tensor", _resize(t, ns, n))
        if op == "ttnn.Tensor.__getitem__":
            sl = []
            for i in range(r):
                orig = _arg(rec, 1)[i] if i < len(_arg(rec, 1)) else [None, None, None]
                if isinstance(orig, int):
                    sl.append(nb[i])
                else:
                    sl.append(
                        [nb[i] if nb[i] else None, ne[i] if ne[i] != ns[i] else None, st[i] if st[i] != 1 else None]
                    )
            c["args"][1] = {"k": "slices", "v": sl}
        else:
            _set_arg(c, 1, "starts", _lit(nb))
            _set_arg(c, 2, "ends", _lit(ne))
        mo = c.get("kwargs", {}).get("memory_config")
        if isinstance(mo, dict) and _sh(mo):
            oshape = [-(-(ne[i] - nb[i]) // st[i]) for i in range(r)]
            c["kwargs"]["memory_config"] = dict(_mk_mem(mo, oshape, t["layout"], t["dtype"], n), k="mem")
        cands.append(c)
    return cands


def _shrink_slice_tensor_args(rec, t):
    """Device-tensor starts/ends (runner: starts 0, ends = full input extent; the [rank] INT32 bound tensors keep
    their shape). Output dim slice_dim = input / num_devices must stay divisible (and tile-aligned on TILE dims,
    slice_device_operation.cpp validate); every other dim shrinks to its smallest same-class size."""
    sd, nd = _arg(rec, None, "slice_dim"), _arg(rec, None, "num_devices")
    s = list(t["shape"])
    r = len(s)
    if not isinstance(sd, int) or not isinstance(nd, int) or nd <= 0:
        return []
    sd %= r
    cands = []
    for n in (2, 1):
        ns = [(_sd(x) if (i >= r - 2 and t["layout"] == "TILE") or i == r - 1 else _sl(x)) for i, x in enumerate(s)]
        tiled = t["layout"] == "TILE" and sd >= r - 2
        per = s[sd] // nd
        ns[sd] = nd * (_sd(per) if tiled or sd == r - 1 else _sl(per))
        c = copy.deepcopy(rec)
        _set_arg(c, 0, "input_tensor", _resize(t, ns, n))
        cands.append(c)
    return cands


def _shrink_split_chunk(rec, op):
    t = _arg(rec, 0)
    s = list(t["shape"])
    r = len(s)
    if op == "ttnn.chunk":
        d = _arg(rec, 2, "dim", 0) % r
        nch = _arg(rec, 1, "chunks")
    else:
        d = _arg(rec, 2, "dim", 0) % r
        sizes = _split_sizes(s[d], _arg(rec, 1, "split_size"))
        nch = len(sizes)
    cands = []
    for k_per, keep_n, big in [(k, n, b) for k in (1, 2, 256) for n in (min(nch, 2), nch) for b in (True, False)]:
        if True:
            ns = [(_sd(x, big) if i >= r - 2 else _sl(x)) for i, x in enumerate(s)]
            per = _sd(s[d] // max(nch, 1)) if s[d] % max(nch, 1) == 0 else None
            if per is None:
                continue
            per = per * k_per if per % T == 0 else per
            ns[d] = per * keep_n
            c = copy.deepcopy(rec)
            c["args"][0] = _resize(t, ns)
            if op == "ttnn.chunk":
                _set_arg(c, 1, "chunks", _lit(keep_n))
            else:
                sp = _arg(rec, 1, "split_size")
                _set_arg(c, 1, "split_size", _lit([per] * keep_n if isinstance(sp, (list, tuple)) else per))
            cands.append(c)
    return cands


def _shrink_slice_write(rec, op):
    a, o = _arg(rec, 0), _arg(rec, 1)
    cands = []
    b, e = _arg(rec, 2, "begins"), _arg(rec, 3, "ends")
    if b is None or e is None:
        return []
    if isinstance(b, str) or isinstance(e, str):
        # symbolic bounds: the runner writes the input at begins 0 / ends input.shape (graph_case _resolve_placeholder)
        si, so = list(a["shape"]), list(o["shape"])
        r = len(so)
        tl = lambda i, x: _sd(x) if i >= r - 2 or i == r - 1 else _sl(x)
        ni = [tl(i, x) for i, x in enumerate(si)]
        no = [max(tl(i, x), ni[i]) for i, x in enumerate(so)]
        if r >= 2 and so[-2] > si[-2]:
            no[-2] = ni[-2] + (T if so[-2] - si[-2] >= T else 1)  # keep the output taller than the written segment
        for n in (2, 1):
            c = copy.deepcopy(rec)
            c["args"][0] = _resize(a, ni, n)
            c["args"][1] = _resize(o, no, n)
            cands.append(c)
        return cands
    os_ = list(o["shape"])
    r = len(os_)
    ns, nb, ne = [], [], []
    for i in range(r):
        x = _shrink_slice_dim(os_[i], b[i], e[i], 1, i >= r - 2)
        ns.append(x[0])
        nb.append(x[1])
        ne.append(x[2])
    ins = [ne[i] - nb[i] for i in range(r)]
    for n in (2, 1):
        c = copy.deepcopy(rec)
        c["args"][0] = _resize(a, ins, n)
        c["args"][1] = _resize(o, ns, n)
        c["args"][2] = _lit(nb)
        c["args"][3] = _lit(ne)
        cands.append(c)
    return cands


# =============================================================================
# concat
# =============================================================================


def _key_concat(rec, op):
    ts = _arg(rec, 0, "input_tensors")
    if not isinstance(ts, list) or not ts or not all(_is_t(x) for x in ts):
        return (op, "UNRESOLVED")
    dim = _arg(rec, 1, "dim", 0)
    out_mem = _mem_arg(rec, None) or {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
    groups = _arg(rec, None, "groups", 1) or 1
    t0 = ts[0]
    r = len(t0["shape"])
    d = dim % r
    nonempty = [x for x in ts if _prod(x["shape"]) > 0]
    if len(nonempty) <= 1:
        return ("to_memory_config",) + (_tmc_core(op, nonempty[0], out_mem, None) if nonempty else ("empty",))
    lay = t0["layout"]
    pre = ""
    if lay == "TILE" and any((x["shape"][d] % T if d >= r - 2 else 0) for x in ts[:-1]) or (lay == "TILE" and r == 1):
        # ConcatTiledUnaligned is gated off on Quasar (concat_tiled_unaligned :80) -> untilize/concat/tilize
        pre = "untilize_with_unpadding>"
        lay = "ROW_MAJOR"
    elif lay == "ROW_MAJOR" and d == r - 1 and any(not _aligned_bytes(x["shape"][-1], x["dtype"]) for x in ts):
        pre = "transpose(-2,-1)>"
    post = ">tilize_with_val_padding" if pre.startswith("untilize") else (">transpose(-2,-1)" if pre else "")
    if pre.startswith("transpose"):
        d = r - 2
    mems = [x.get("mem") for x in ts]
    zero_copy = all(_sh(m) and _buf(m) == "L1" for m in mems) and _buf(out_mem) == "L1"
    width = d == r - 1
    if not zero_copy or pre:
        fac = "ConcatProgramFactory" + ("(WIDTH_CONCAT)" if lay == "ROW_MAJOR" and width else "")
    elif not _sh(out_mem):
        fac = "ConcatS2I"
    elif _ml(mems[0]) == "BS":
        fac = "ConcatBlockSharded"
    elif (
        len(ts) == 2
        and width
        and lay == "ROW_MAJOR"
        and _ml(mems[0]) == _ml(mems[1])
        and _phys_hw(t0["shape"], lay)[1] % groups == 0
    ):
        fac = "ConcatS2SRM"
    elif len(ts) == 2 and width and _ml(mems[0]) == _ml(mems[1]):
        fac = "ConcatS2STiled"
    elif _ml(mems[0]) == "ND":
        fac = "ConcatProgramFactory"
    else:
        fac = "ConcatS2SMulti"
    return (
        f"{pre}{fac}{post}",
        lay,
        _mkey(mems[0]),
        _mkey(out_mem),
        "groups" if groups > 1 else "",
    )


def _shrink_concat(rec, op):
    ts = _arg(rec, 0, "input_tensors")
    dim = _arg(rec, 1, "dim", 0)
    r = len(ts[0]["shape"])
    d = dim % r
    key_name = "v" if "v" in rec["args"][0] else "tensors"
    cands = []
    for keep in sorted({min(len(ts), 2), len(ts)}):
        for big in (False, True):
            for n in (2, 1):
                new = []
                for x in ts[:keep]:
                    s = list(x["shape"])
                    ns = []
                    for i, v in enumerate(s):
                        if i >= r - 2:
                            ns.append(_sd(v, big) if i != d else _sd(v))
                        else:
                            ns.append(_sl(v, big))
                    new.append(_resize(x, ns, n))
                c = copy.deepcopy(rec)
                c["args"][0] = {"k": "tlist", key_name: new}
                mo = c.get("kwargs", {}).get("memory_config")
                if isinstance(mo, dict) and _sh(mo):
                    oshape = list(new[0]["shape"])
                    oshape[d] = sum(x["shape"][d] for x in new)
                    c["kwargs"]["memory_config"] = dict(
                        _mk_mem(mo, oshape, ts[0]["layout"], ts[0]["dtype"], n), k="mem"
                    )
                cands.append(c)
    return cands


# =============================================================================
# pad
# =============================================================================


def _pad_spec(rec, t):
    """-> (front list, back list) per dim, or None."""
    p = _arg(rec, 1, "padding")
    s = list(t["shape"])
    r = len(s)
    if isinstance(p, (list, tuple)) and p and isinstance(p[0], (list, tuple)):
        pp = [list(x) for x in p]
        pp = [[0, 0]] * (r - len(pp)) + pp
        return [x[0] for x in pp], [x[1] for x in pp], "pairs"
    if isinstance(p, (list, tuple)):  # output_padded_shape, input_tensor_start
        start = _arg(rec, 2, "input_tensor_start") or [0] * r
        front = list(start)
        back = [p[i] - s[i] - front[i] for i in range(r)]
        return front, back, "shape"
    return None


def _key_pad(rec, op):
    t = _arg(rec, 0)
    if not _is_t(t):
        return (op, "UNRESOLVED")
    ps = _pad_spec(rec, t)
    if ps is None:
        return (op, "UNRESOLVED")
    front, back, _ = ps
    s = list(t["shape"])
    r = len(s)
    if not any(front) and not any(back):
        return ("NO_DEVICE_OP", "zero_padding")
    use_mc = bool(_arg(rec, None, "use_multicore", True))
    m_in = t.get("mem")
    out_mem = _mem_arg(rec, None) or m_in
    out = [s[i] + front[i] + back[i] for i in range(r)]
    if t["layout"] == "TILE":
        if any(front):
            return ("FATAL", "tile_front_pad")
        if _mx(t["dtype"]):
            # quasar pad.cpp:431-446: MX only interleaved, value 0, tile-aligned in and out; base pad validate has no MX
            val = _arg(rec, 2, "value", 0)
            ok = (
                op == "ttnn.experimental.quasar.pad"
                and not _sh(m_in)
                and not val
                and _tile_aligned2(s)
                and _tile_aligned2(out)
            )
            if not ok:
                return ("FATAL", "mx_pad")
        fill = "FillPad>" if not _tile_aligned2(s) else ""
        bf = "typecast>" if (_bfp(t["dtype"]) and (_arg(rec, 2, "value", 0) or 0) != 0 and s[-1] % 16) else ""
        upper = r > 2 and out[:-2] != s[:-2]
        same_tiles = r >= 2 and _rup(out[-1]) == _rup(s[-1]) and _rup(out[-2]) == _rup(s[-2])
        if r == 1 or (not upper and same_tiles):
            return ("NO_DEVICE_OP" if not fill else "FillPad(view)", "within_tile_padding")
        fac = "PadTileMulticore" if use_mc else "PadTileCore"
        if _bfp(t["dtype"]):
            bf = "typecast>"
        return (f"{bf}{fill}{fac}", _mkey(m_in))
    # ROW_MAJOR
    align_dfb = any(front) or not _aligned_bytes(out[-1], t["dtype"], DRAM_ALIGN)
    if _sh(m_in):
        opt = _ml(m_in) == "HS" and _buf(m_in) == "L1" and _ml(out_mem) == "HS" and _buf(out_mem) == "L1"
        if opt and _prod(out[:-1]) == _prod(s[:-1]) and out[-1] != s[-1]:
            fac = "PadRmShardedWidthOnly"
        elif opt and out[-1] == s[-1]:
            fac = "PadRmShardedHeightOnly"
        else:
            fac = "PadRmReaderWriterMultiCoreDefault"
    else:
        fac = "PadRmReaderWriterMultiCoreDefault" if use_mc else "PadRmReaderWriter"
    return (fac, _mkey(m_in), _mkey(out_mem), "PAD_ALIGN_DFB" if align_dfb else "")


def _shrink_pad(rec, op):
    t = _arg(rec, 0)
    front, back, kind = _pad_spec(rec, t)
    s = list(t["shape"])
    r = len(s)

    def red(v, tiled):
        if v == 0:
            return 0
        return (T if v % T == 0 else v % T) if tiled else 1

    cands = []
    tdim = (lambda i: i >= r - 2) if t["layout"] == "TILE" else (lambda i: i == r - 1)
    for big in (False, True):
        ns = [(_sd(x, big) if tdim(i) else _sl(x)) for i, x in enumerate(s)]
        nf = [red(front[i], tdim(i)) for i in range(r)]
        nb = [red(back[i], tdim(i)) for i in range(r)]
        if t["layout"] == "TILE":
            # keep "adds new tiles or not" per tile dim, and the output's residue mod 32
            for i in (r - 1, r - 2):
                if i < 0 or not back[i]:
                    continue
                if _rup(s[i] + back[i]) == _rup(s[i]):
                    nb[i] = min(nb[i], _rup(ns[i]) - ns[i])
                else:
                    res = (s[i] + back[i]) % T
                    nb[i] = _rup(ns[i]) + (res if res else T) - ns[i]
        for n in (2, 1):
            c = copy.deepcopy(rec)
            c["args"][0] = _resize(t, ns, n)
            if kind == "pairs":
                orig = _arg(rec, 1)
                off = r - len(orig)
                c["args"][1] = _lit([[nf[i], nb[i]] for i in range(off, r)])
            else:
                c["args"][1] = _lit([ns[i] + nf[i] + nb[i] for i in range(r)])
                if len(c["args"]) > 2 and isinstance(_arg(c, 2), (list, tuple)):
                    c["args"][2] = _lit(nf)
            mo = c.get("kwargs", {}).get("memory_config")
            if isinstance(mo, dict) and _sh(mo):
                c["kwargs"]["memory_config"] = dict(
                    _mk_mem(mo, [ns[i] + nf[i] + nb[i] for i in range(r)], t["layout"], t["dtype"], n), k="mem"
                )
            cands.append(c)
    return cands


# =============================================================================
# permute / transpose
# =============================================================================


def _permute_device(t, dims4, s4):
    lay = t["layout"]
    if lay == "ROW_MAJOR":
        if dims4[-1] == 3:
            return "PermuteMultiCoreRowInvariant"
        return "PermuteMultiCoreBlockedGeneric"
    last2 = set(dims4[-2:])
    if last2 == {2, 3}:
        return "PermuteMultiCoreTileInvariant"
    if len(last2 & {2, 3}) == 1:
        return "PermuteMultiCoreTileRowInvariant"
    return "PermuteMultiCoreTiledGeneric"


def _permute_core(op, t, dims, out_mem=None):
    s = list(t["shape"])
    r = len(s)
    dims = [d % r for d in dims]
    lay = t["layout"]
    m_in = t.get("mem")
    if r <= 1 or dims == list(range(r)):
        return ("NO_DEVICE_OP", "identity")
    out_shape = [s[d] for d in dims]
    if out_shape == s:
        keep = 2 if lay == "TILE" else 1
        if dims[-keep:] == list(range(r - keep, r)):
            moved = [i for i, d in enumerate(dims) if d != i]
            if all(s[i] == 1 for i in moved):
                return ("NO_DEVICE_OP", "size1_dims_only")
    pre = ""
    if lay == "ROW_MAJOR" and _ml(m_in) in ("BS", "WS") and (s[-1] % T or (r >= 2 and s[-2] % T)):
        pre = "to_L1_interleaved>"
        m_in = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}
    if r > 4:
        return (pre + _permute_device(t, [d - (r - 4) for d in dims[-4:]], s), lay, "rank>4")
    d4 = [0, 1, 2, 3][: 4 - r] + [d + 4 - r for d in dims] if r < 4 else dims
    s4 = [1] * (4 - r) + s
    tc = ""
    if _bfp(t["dtype"]) and d4 not in ([0, 1, 3, 2], [1, 0, 2, 3], [1, 0, 3, 2]) and not _sh(m_in):
        tc = "typecast>"
    if _mx(t["dtype"]) and d4 != [1, 0, 2, 3]:  # permute.cpp:82-99: MX goes through bf16 in DRAM except CN
        if _sh(m_in) or _sh(out_mem):
            return ("FATAL", "mx_sharded_permute")
        tc = "typecast>"
    tmap = {(0, 1, 3, 2): "WH", (0, 2, 1, 3): "HC", (1, 0, 2, 3): "CN"}
    if tuple(d4) in tmap and not _sh(m_in):
        sub = _transpose_core(op, _t(t, shape=s4, mem=m_in), tmap[tuple(d4)])
        return (f"{pre}{tc}transpose_{tmap[tuple(d4)]}{'>typecast' if tc else ''}",) + sub
    if _sh(m_in) and tuple(d4) in ((0, 1, 3, 2), (0, 2, 1, 3), (1, 0, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1)):
        return (f"{pre}transpose_chain", tuple(d4), lay, _mkey(m_in))
    fac = _permute_device(t, d4, s4)
    return (f"{pre}{tc}{fac}{'>typecast' if tc else ''}", lay, _mkey(m_in))


def _transpose_core(op, t4, kind):
    """Device transpose for a 4D tensor (transpose_device_operation.cpp:304-377)."""
    lay = t4["layout"]
    m = t4.get("mem")
    s = t4["shape"]
    if lay == "ROW_MAJOR" and not _sh(m) and kind in ("WH", "HC", "CN"):
        perm = {"WH": [0, 1, 3, 2], "HC": [0, 2, 1, 3], "CN": [1, 0, 2, 3]}[kind]
        return ("prim_permute", _permute_device(t4, perm, s), lay)
    if kind == "WH":
        if _sh(m) and _buf(m) == "L1" and _ml(m) != "BS":
            return ("TransposeWHShardedRM" if lay == "ROW_MAJOR" else "TransposeWHSharded", _ml(m))
        return ("TransposeWH", lay, _mkey(m))
    if kind == "HC":
        if lay == "ROW_MAJOR":
            return ("TransposeHCSharded" if _ml(m) == "HS" else "TransposeHCRM", _mkey(m))
        return ("TransposeHCTiledInterleaved", "padC" if s[1] % T else "alignedC", _mkey(m))
    return ("TransposeCN", "CN_RM" if lay == "ROW_MAJOR" else "tile", _mkey(m))


def _key_permute(rec, op):
    t = _arg(rec, 0)
    dims = _arg(rec, 1, "dims")
    if not _is_t(t) or dims is None:
        return (op, "UNRESOLVED")
    return _permute_core(op, t, list(dims))


def _key_transpose(rec, op):
    t = _arg(rec, 0)
    d0, d1 = _arg(rec, 1, "dim0"), _arg(rec, 2, "dim1")
    if not _is_t(t) or d0 is None or d1 is None:
        return (op, "UNRESOLVED")
    s = list(t["shape"])
    r = len(s)
    d0, d1 = d0 % r, d1 % r
    if r > 4:
        perm = list(range(r))
        perm[d0], perm[d1] = perm[d1], perm[d0]
        return ("permute",) + _permute_core(op, t, perm)
    s4 = [1] * (4 - r) + s
    a, b = sorted((d0 + 4 - r, d1 + 4 - r))
    lay = t["layout"]
    pad4 = s4[:2] + ([_rup(s4[2]), _rup(s4[3])] if lay == "TILE" else s4[2:])
    if a == b or (pad4[a] == 1 and pad4[b] == 1):
        return ("NO_DEVICE_OP", "trivial_transpose")
    kind = {(2, 3): "WH", (1, 2): "HC", (0, 1): "CN", (0, 2): "NH", (0, 3): "NW", (1, 3): "CW"}[(a, b)]
    if kind in ("NH", "NW", "CW"):
        perm = [0, 1, 2, 3]
        perm[a], perm[b] = perm[b], perm[a]
        return ("permute",) + _permute_core(op, _t(t, shape=s4), perm)
    tc = "typecast>" if _bfp(t["dtype"]) and kind not in ("WH", "CN") else ""
    if _mx(t["dtype"]) and kind != "CN":
        # base transpose.cpp:363-375 detours through bf16 in DRAM (interleaved only); the quasar copy rejects
        # every non-CN MX transpose (experimental/quasar/transpose/transpose.cpp:460)
        if op.startswith("ttnn.experimental.quasar") or _sh(t.get("mem")):
            return ("FATAL", "mx_transpose")
        tc = "typecast>"
    return (f"{tc}{kind}{'>typecast' if tc else ''}",) + _transpose_core(op, _t(t, shape=s4), kind)


def _shrink_reorder(rec, op):
    t = _arg(rec, 0)
    s = list(t["shape"])
    r = len(s)
    cands = []
    for big in (False, True):
        for two in (True, False, "tile"):
            ns = [(_sd(x, big) if i >= r - 2 else (_sd(x) if two == "tile" else _sl(x, two))) for i, x in enumerate(s)]
            for n in (2, 1):
                c = copy.deepcopy(rec)
                c["args"][0] = _resize(t, ns, n)
                cands.append(c)
    return cands


# =============================================================================
# repeat / expand / repeat_interleave
# =============================================================================


def _repeat_core(t, reps):
    s = list(t["shape"])
    r = max(len(s), len(reps))
    s = [1] * (r - len(s)) + s
    reps = [1] * (r - len(reps)) + list(reps)
    lay = t["layout"]
    if any(x == 0 for x in reps):
        return ("zeros",)
    if all(x == 1 for x in reps):
        return ("to_memory_config", "NO_DEVICE_OP_if_same_mem")
    pre = "to_L1_interleaved>" if _sh(t.get("mem")) else ""
    rep_last = reps[-1] > 1
    rep_hi = any(x > 1 for x in reps[:-1])
    if lay == "TILE" and _tile_aligned2(s):
        return (f"{pre}RepeatHigherDim(tile)",)  # one launch per repeated dim, same factory
    facs = []
    if rep_hi:
        facs.append("RepeatHigherDim(rm)")
    if rep_last:
        facs.append("RepeatLastDim")
    wrap = ("untilize>", ">tilize") if lay == "TILE" else ("", "")
    return (pre + wrap[0] + "+".join(facs) + wrap[1], lay)


def _key_repeat(rec, op):
    t = _arg(rec, 0)
    reps = _arg(rec, 1, "repetition_vector") or _arg(rec, 1, "shape")
    if not _is_t(t) or reps is None:
        return (op, "UNRESOLVED")
    return _repeat_core(t, list(reps))


def _expand_reps(t, shape):
    s = list(t["shape"])
    shape = list(shape)
    s = [1] * (len(shape) - len(s)) + s
    return [1 if (o == -1 or o == i) else o // max(i, 1) for i, o in zip(s, shape)]


def _key_expand(rec, op):
    t = _arg(rec, 0)
    shp = _arg(rec, 1, "output_shape") or _arg(rec, 1, "sizes")
    if not _is_t(t) or shp is None:
        return (op, "UNRESOLVED")
    return ("repeat",) + _repeat_core(t, _expand_reps(t, shp))


def _key_repeat_interleave(rec, op):
    t = _arg(rec, 0)
    reps = _arg(rec, 1, "repeats")
    dim = _arg(rec, 2, "dim", 0)
    if not _is_t(t) or reps is None:
        return (op, "UNRESOLVED")
    s = list(t["shape"])
    r = len(s)
    d = dim % r
    m = t.get("mem")
    if isinstance(reps, (list, tuple)):
        return ("repeat_interleave_tensor_repeats", t["layout"])
    if reps == 1:
        return ("to_memory_config",)
    if _sh(m) and _buf(m) == "L1" and t["layout"] == "ROW_MAJOR" and r == 4:
        return ("upsample_nearest(+reshape/transpose)", _ml(m))
    pre = "to_DRAM_interleaved>" if _sh(m) else ""
    if d == r - 1:
        return (pre + "transpose(-1,-2)>concat_chain>transpose(-1,-2)", t["layout"])
    return (
        pre + "to_RM>unsqueeze>ConcatProgramFactory>reshape>to_layout",
        t["layout"],
        "dimH" if d == r - 2 else "dimOuter",
    )


def _shrink_repeat(rec, op):
    t = _arg(rec, 0)
    s = list(t["shape"])
    r = len(s)
    cands = []
    for big in (False, True):
        ns = [(_sd(x, big) if i >= r - 2 else _sl(x)) for i, x in enumerate(s)]
        c = copy.deepcopy(rec)
        c["args"][0] = _resize(t, ns)
        if op == "ttnn.repeat":
            reps = list(_arg(rec, 1, "repetition_vector"))
            c["args"][1] = _lit([min(x, 2) for x in reps])
        elif op == "ttnn.expand":
            shp = list(_arg(rec, 1, "output_shape"))
            reps = _expand_reps(t, shp)
            lead = len(shp) - len(ns)
            ns_full = [1] * lead + ns
            c["args"][1] = _lit([(-1 if shp[i] == -1 else ns_full[i] * min(reps[i], 2)) for i in range(len(shp))])
        else:
            reps = _arg(rec, 1, "repeats")
            if isinstance(reps, int):
                c["args"][1] = _lit(min(reps, 2))
        cands.append(c)
    return cands


# =============================================================================
# embedding / upsample / fold
# =============================================================================


def _key_embedding(rec, op):
    idx = _arg(rec, 0, "input_tensor")
    w = _arg(rec, 1, "weight")
    if not _is_t(idx) or not _is_t(w):
        return (op, "UNRESOLVED")
    lay_out = _arg(rec, None, "layout") or w["layout"]
    out_mem = _mem_arg(rec, None) or {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
    pre = "untilize_weight>" if w["layout"] == "TILE" else ""
    ptype = "PADDED" if _arg(rec, None, "pad_token") is not None else (_arg(rec, None, "embeddings_type") or "GENERIC")
    itype = "UINT32" if idx["dtype"] in ("UINT32", "INT32") else "BF16"
    hidden = w["shape"][-1]
    if idx["layout"] == "TILE":
        fac = "EmbeddingsTilizedIndices"
    elif idx["shape"][-1] % T == 0 and hidden % T == 0 and lay_out == "TILE":
        fac = "EmbeddingsFused" + ("(OUT_SELF_LOOP)" if _sh(out_mem) else "")
    else:
        fac = "EmbeddingsRM"
        if lay_out == "TILE":
            fac += ">to_layout_TILE"
    return (pre + fac, ptype, itype, _mkey(out_mem))


def _shrink_embedding(rec, op):
    idx = _arg(rec, 0, "input_tensor")
    w = _arg(rec, 1, "weight")
    if not _is_t(idx) or not _is_t(w):
        return []
    cands = []
    if _sh(_mem_arg(rec, None)):
        return cands  # sharded output spec is tied to (indices, hidden); resizing them would break it
    si = list(idx["shape"])
    wi = list(w["shape"])
    for two in (False, True):
        ni = [1] * (len(si) - 1) + [(_sd(si[-1]) if si[-1] % T == 0 else min(si[-1], 2 if two else 1))]
        if two and si[-1] % T == 0:
            ni[-1] = 64
        # vocab is runtime only (the runner draws ids in [0, weight rows)); hidden keeps its tile class
        nw = [1] * (len(wi) - 2) + [64, _sd(wi[-1])]
        c = copy.deepcopy(rec)
        _set_arg(c, 0, "input_tensor", _resize(idx, ni))
        _set_arg(c, 1, "weight", _resize(w, nw))
        cands.append(c)
    return cands


def _key_upsample(rec, op):
    t = _arg(rec, 0)
    sf = _arg(rec, 1, "scale_factor")
    if not _is_t(t) or sf is None:
        return (op, "UNRESOLVED")
    mode = _arg(rec, None, "mode") or "nearest"
    sfs = list(sf) if isinstance(sf, (list, tuple)) else [sf, sf]
    integer = all(float(x).is_integer() for x in sfs)
    m = t.get("mem")
    lay = t["layout"]
    if _mx(t["dtype"]):  # experimental/quasar/upsample/upsample.cpp:93 "Typecast to bfloat16 first"
        return ("FATAL", "mx_upsample")
    if mode == "bilinear":
        return ("auto_HS>halo>UpsampleBilinear" if not _sh(m) else "halo>UpsampleBilinear", _ml(m))
    if integer and ((lay == "TILE" and not _sh(m)) or (lay == "ROW_MAJOR" and _ml(m) in ("I", "HS", "BS"))):
        return ("UpsampleMultiCoreSharded" if _sh(m) else "UpsampleMultiCoreInterleaved", lay, _ml(m))
    if lay == "ROW_MAJOR":
        return ("UpsampleNearestFloat", _ml(m))
    return ("FATAL", "tile_float_or_sharded")


def _shrink_upsample(rec, op):
    t = _arg(rec, 0)
    s = list(t["shape"])
    cands = []
    for hw in ((1, 1), (1, 2), (2, 2), (4, 4)):
        ns = [1, hw[0], hw[1], s[-1]] if len(s) == 4 else s
        if t["layout"] == "TILE":
            ns = [1, 1, 32, s[-1]] if len(s) == 4 else s
        for n in (2, 1):
            c = copy.deepcopy(rec)
            c["args"][0] = _resize(t, ns, n)
            cands.append(c)
    return cands


def _key_fold(rec, op):
    t = _arg(rec, 0)
    if not _is_t(t):
        return (op, "UNRESOLVED")
    if _mx(t["dtype"]):  # experimental/quasar/fold/fold.cpp:419
        return ("FATAL", "mx_fold")
    if _arg(rec, 3, "use_transpose_as_fold"):
        return ("pad>transpose>reshape_chain", t["layout"])
    m = t.get("mem")
    if _arg(rec, None, "input_is_nhwc") or (_sh(m) and _buf(m) == "L1"):
        return ("i2s>halo>FoldMultiCore(sharded)", _ml(m), t["layout"])
    return ("pad>FoldMultiCoreDRAM", t["layout"])


def _shrink_fold(rec, op):
    t = _arg(rec, 0)
    s = list(t["shape"])
    sh, sw = _arg(rec, 1, "stride_h"), _arg(rec, 2, "stride_w")
    if len(s) != 4 or not isinstance(sh, int) or not isinstance(sw, int) or _sh(t.get("mem")):
        return []
    c = copy.deepcopy(rec)
    c["args"][0] = _resize(t, [1, sh * 2, sw * 2, s[-1]] if s[1] % sh == 0 else s)
    return [c]


# =============================================================================
# dispatch
# =============================================================================

_KEY = {
    "ttnn.reshape": _key_reshape,
    "ttnn.experimental.quasar.reshape": _key_reshape,
    "ttnn.view": _key_view,
    "ttnn.experimental.view": _key_view,
    "ttnn.experimental.alias_view": _key_view,
    "ttnn.squeeze": _key_squeeze,
    "ttnn.unsqueeze": _key_squeeze,
    "ttnn.unsqueeze_to_4D": _key_squeeze,
    "ttnn.to_layout": _key_to_layout,
    "ttnn.experimental.quasar.to_layout": _key_to_layout,
    "ttnn.tilize": _key_tilize,
    "ttnn.experimental.quasar.tilize": _key_tilize,
    "ttnn.tilize_with_val_padding": _key_twvp,
    "ttnn.experimental.quasar.tilize_with_val_padding": _key_twvp,
    "ttnn.tilize_with_zero_padding": _key_twvp,
    "ttnn.untilize": _key_untilize,
    "ttnn.experimental.quasar.untilize": _key_untilize,
    "ttnn.untilize_with_unpadding": _key_uwu,
    "ttnn.experimental.quasar.untilize_with_unpadding": _key_uwu,
    "ttnn.to_memory_config": _key_tmc,
    "ttnn.experimental.quasar.to_memory_config": _key_tmc,
    "ttnn.interleaved_to_sharded": _key_i2s,
    "ttnn.experimental.quasar.interleaved_to_sharded": _key_i2s,
    "ttnn.sharded_to_interleaved": _key_s2i,
    "ttnn.experimental.quasar.sharded_to_interleaved": _key_s2i,
    "ttnn.reshard": _key_reshard,
    "ttnn.experimental.quasar.reshard": _key_reshard,
    "ttnn.copy": _key_copy,
    "ttnn.assign": _key_copy,
    "ttnn.clone": _key_clone,
    "ttnn.move": _key_move,
    "ttnn.experimental.quasar.move": _key_move,
    "ttnn.reallocate": _key_move,
    "ttnn.experimental.quasar.reallocate": _key_move,
    "ttnn.slice": _key_slice,
    "ttnn.experimental.quasar.slice": _key_slice,
    "ttnn.Tensor.__getitem__": _key_getitem,
    "ttnn.narrow": _key_narrow,
    "ttnn.chunk": _key_chunk,
    "ttnn.split": _key_split,
    "ttnn.experimental.slice_write": _key_slice_write,
    "ttnn.experimental.quasar.slice_write": _key_slice_write,
    "ttnn.concat": _key_concat,
    "ttnn.pad": _key_pad,
    "ttnn.experimental.quasar.pad": _key_pad,
    "ttnn.permute": _key_permute,
    "ttnn.transpose": _key_transpose,
    "ttnn.experimental.quasar.transpose": _key_transpose,
    "ttnn.repeat": _key_repeat,
    "ttnn.expand": _key_expand,
    "ttnn.repeat_interleave": _key_repeat_interleave,
    "ttnn.embedding": _key_embedding,
    "ttnn.upsample": _key_upsample,
    "ttnn.experimental.quasar.upsample": _key_upsample,
    "ttnn.experimental.quasar.fold": _key_fold,
}

_SHRINK = {
    "ttnn.reshape": _shrink_reshape,
    "ttnn.experimental.quasar.reshape": _shrink_reshape,
    "ttnn.view": _shrink_view,
    "ttnn.experimental.view": _shrink_view,
    "ttnn.experimental.alias_view": _shrink_view,
    "ttnn.squeeze": _shrink_squeeze,
    "ttnn.unsqueeze": _shrink_squeeze,
    "ttnn.unsqueeze_to_4D": _shrink_squeeze,
    "ttnn.to_layout": _shrink_to_layout,
    "ttnn.experimental.quasar.to_layout": _shrink_to_layout,
    "ttnn.tilize": _shrink_single_tensor,
    "ttnn.experimental.quasar.tilize": _shrink_single_tensor,
    "ttnn.tilize_with_val_padding": _shrink_twvp,
    "ttnn.experimental.quasar.tilize_with_val_padding": _shrink_twvp,
    "ttnn.tilize_with_zero_padding": _shrink_twvp,
    "ttnn.untilize": _shrink_single_tensor,
    "ttnn.experimental.quasar.untilize": _shrink_single_tensor,
    "ttnn.untilize_with_unpadding": _shrink_uwu,
    "ttnn.experimental.quasar.untilize_with_unpadding": _shrink_uwu,
    "ttnn.to_memory_config": _shrink_mem_pair,
    "ttnn.experimental.quasar.to_memory_config": _shrink_mem_pair,
    "ttnn.interleaved_to_sharded": _shrink_mem_pair,
    "ttnn.experimental.quasar.interleaved_to_sharded": _shrink_mem_pair,
    "ttnn.sharded_to_interleaved": _shrink_mem_pair,
    "ttnn.experimental.quasar.sharded_to_interleaved": _shrink_mem_pair,
    "ttnn.reshard": lambda r, o: _shrink_mem_pair(r, o, out_name="output_memory_config"),
    "ttnn.experimental.quasar.reshard": lambda r, o: _shrink_mem_pair(r, o, out_name="output_memory_config"),
    "ttnn.copy": _shrink_mem_pair,
    "ttnn.assign": _shrink_mem_pair,
    "ttnn.clone": _shrink_mem_pair,
    "ttnn.move": _shrink_mem_pair,
    "ttnn.experimental.quasar.move": _shrink_mem_pair,
    "ttnn.reallocate": _shrink_mem_pair,
    "ttnn.experimental.quasar.reallocate": _shrink_mem_pair,
    "ttnn.slice": _shrink_slice,
    "ttnn.experimental.quasar.slice": _shrink_slice,
    "ttnn.Tensor.__getitem__": _shrink_slice,
    "ttnn.narrow": None,  # see _shrink_narrow (needs dim/start/length rewrite)
    "ttnn.chunk": _shrink_split_chunk,
    "ttnn.split": _shrink_split_chunk,
    "ttnn.experimental.slice_write": _shrink_slice_write,
    "ttnn.experimental.quasar.slice_write": _shrink_slice_write,
    "ttnn.concat": _shrink_concat,
    "ttnn.pad": _shrink_pad,
    "ttnn.experimental.quasar.pad": _shrink_pad,
    "ttnn.permute": _shrink_reorder,
    "ttnn.transpose": _shrink_reorder,
    "ttnn.experimental.quasar.transpose": _shrink_reorder,
    "ttnn.repeat": _shrink_repeat,
    "ttnn.expand": _shrink_repeat,
    "ttnn.repeat_interleave": _shrink_repeat,
    "ttnn.embedding": _shrink_embedding,
    "ttnn.upsample": _shrink_upsample,
    "ttnn.experimental.quasar.upsample": _shrink_upsample,
    "ttnn.experimental.quasar.fold": _shrink_fold,
}


def _shrink_narrow(rec, op):
    t = _arg(rec, 0)
    s = list(t["shape"])
    r = len(s)
    dim = _arg(rec, 1, "dim") % r
    start, length = _arg(rec, 2, "start"), _arg(rec, 3, "length")
    n, b, e = _shrink_slice_dim(s[dim], start, start + length, 1, dim >= r - 2)
    ns = [(_sd(x) if i >= r - 2 else _sl(x)) for i, x in enumerate(s)]
    ns[dim] = n
    c = copy.deepcopy(rec)
    c["args"][0] = _resize(t, ns)
    c["args"][2] = _lit(b)
    c["args"][3] = _lit(e - b)
    return [c]


_SHRINK["ttnn.narrow"] = _shrink_narrow


def _raw_key(record):
    op = _opname(record)
    fn = _KEY.get(op)
    if fn is None:
        return (op, "UNMODELLED")
    try:
        return (op,) + tuple(fn(record, op))
    except Exception as e:  # never crash the inventory pass
        return (op, "KEY_ERROR", type(e).__name__)


def _swap_bfp(rec, to):
    """Deep copy with block-float dtypes replaced: TILE tensors and dtype arguments -> ``to``; ROW_MAJOR -> BF16."""
    out = copy.deepcopy(rec)
    changed = []

    def visit(x):
        if isinstance(x, dict):
            if x.get("k") == "t" and x.get("dtype") in BFP:
                changed.append(x["dtype"])
                x["dtype"] = to if x.get("layout") == "TILE" else "BFLOAT16"
            if x.get("k") == "dtype" and x.get("v") in BFP:
                changed.append(x["v"])
                x["v"] = to
            for v in x.values():
                visit(v)
        elif isinstance(x, list):
            for v in x:
                visit(v)

    visit(out.get("args"))
    visit(out.get("kwargs"))
    return out, bool(changed)


def _effective(record):
    """The record's Quasar dtype substitute: (record', how, key_changed).

    Quasar has no block-float: BFLOAT8_B/BFLOAT4_B become MXFP8_E4M3 (TILE tensors and dtype arguments) when the
    op accepts MX for this call and MX keeps the key; otherwise BFLOAT16 (also for ROW_MAJOR tensors). ``how`` is
    None (no block-float), "mx" or "bf16"; key_changed is True when even BFLOAT16 changes the key.
    """
    mx, changed = _swap_bfp(record, MX)
    if not changed:
        return record, None, False
    k_bfp = _raw_key(record)
    k_mx = _raw_key(mx)
    if k_mx == k_bfp:
        return mx, "mx", False
    bf = _swap_bfp(record, "BFLOAT16")[0]
    k_bf = _raw_key(bf)
    if k_bf != k_bfp and k_mx == k_bf and "FATAL" not in k_mx[1:2]:
        # the difference is a block-float-only path (e.g. fp32 dest for a BFLOAT8_B tilize output); MX is
        # accepted and lands on the same path as BFLOAT16, so keep the closer MX substitute
        return mx, "mx", True
    return bf, "bf16", k_bf != k_bfp


def kernel_key(record):
    """Predicted Quasar program factory + code-path properties of the call as recorded."""
    op = _opname(record)
    if _has_expr([record.get("args"), record.get("kwargs")]):
        return (op, "UNRESOLVED")
    return _raw_key(record)


def _note(rec, msg):
    rec["notes"] = (rec.get("notes") or "") + " | shrink: " + msg


def shrink(record):
    rec0 = copy.deepcopy(record)
    op = _opname(record)
    k0 = kernel_key(record)
    if "UNRESOLVED" in k0[:2] or "UNMODELLED" in k0[:2] or "KEY_ERROR" in k0[:2]:
        rec0, changed = _swap_bfp(record, MX)
        _note(rec0, f"shapes unchanged ({k0[1]})" + (f"; block-float -> {MX} (unverified)" if changed else ""))
        return rec0
    eff, how, kchg = _effective(record)
    if kchg:
        k0 = _raw_key(eff)  # bfp-only path: shrink must preserve the BFLOAT16 path instead
    fn = _SHRINK.get(op)
    try:
        cands = list(fn(eff, op)) if fn else []
    except Exception as e:
        cands = []
        _note(rec0, f"candidate generation failed ({type(e).__name__})")
    cands.append(copy.deepcopy(eff))  # dtype substitution / grid relocation only
    best = None
    for c in cands:
        _fit_sub_core_grids(c)
        try:
            ok = _raw_key(c) == k0 and _fits(c)
        except Exception:
            ok = False
        if ok:
            best = copy.deepcopy(c)
            break
    if best is None:
        rec0 = copy.deepcopy(eff)
        _note(rec0, f"cannot fit {GRID_X}x{GRID_Y} / no smaller shape keeps key; shapes unchanged")
        best = rec0
    if best.get("args") != record.get("args") or best.get("kwargs") != record.get("kwargs"):
        best["outs"] = []
        _note(best, "shapes reduced, key-preserving (outs dropped; recompute)")
    if how == "mx":
        _note(best, f"block-float -> {MX}")
        if kchg:
            best[
                "notes"
            ] += f" | bfp-only path unreachable on Quasar: key {_flat(kernel_key(record)[1:])} -> {_flat(k0[1:])}"
            best["key_changed_by_dtype"] = True
    elif how == "bf16":
        k_mx = _raw_key(_swap_bfp(record, MX)[0])
        why = "MX rejected on Quasar" if "FATAL" in k_mx[1:2] else "MX changes the code path"
        _note(best, f"block-float -> BFLOAT16 ({why}: {_flat(k_mx[1:])[:80]})")
        if kchg:
            best[
                "notes"
            ] += f" | bfp-only path unreachable on Quasar: key {_flat(kernel_key(record)[1:])} -> {_flat(k0[1:])}"
            best["key_changed_by_dtype"] = True
    if _max_cores(best) > 2:
        _note(best, f"shard grid still uses {_max_cores(best)} cores")
    return best


# =============================================================================
# self-check
# =============================================================================

if __name__ == "__main__":

    def M(layout="INTERLEAVED", buffer="DRAM", grid=None, shape=None, orient="ROW_MAJOR"):
        return {
            "layout": layout,
            "buffer": buffer,
            "shard": None if grid is None else {"grid": grid, "shape": shape, "orientation": orient},
        }

    def TT(shape, dtype="BFLOAT16", layout="TILE", mem=None):
        return {"k": "t", "shape": shape, "dtype": dtype, "layout": layout, "mem": mem or M()}

    def R(op, *args, **kwargs):
        return {"op": op, "args": list(args), "kwargs": kwargs, "outs": [], "notes": ""}

    L = _lit
    LAY = lambda v: {"k": "layout", "v": v}
    MEM = lambda m: dict(m, k="mem")

    EX = {
        "reshape": [
            R("ttnn.reshape", TT([1, 1, 32, 6144]), L([1, 1, 1, 6144]), L([1, 1, 32, 6144])),
            R("ttnn.reshape", TT([1, 32, 4096]), L([1, 32, 32, 128])),
            R("ttnn.reshape", TT([1, 32, 2048]), L([1, 32, 16, 128])),
            R("ttnn.reshape", TT([1, 1, 4096, 640], layout="ROW_MAJOR"), L([1, 4096, 10, 64])),
            R("ttnn.reshape", TT([1, 1, 2048, 320], layout="ROW_MAJOR"), L([1, 2048, 5, 64])),
            R("ttnn.reshape", TT([8, 128, 64]), L([1, 8, 128, 64])),
            R("ttnn.reshape", TT([1, 1, 4096, 128], "BFLOAT8_B"), L([1, 4096, 2, 64])),
            R("ttnn.experimental.quasar.reshape", TT([1, 1, 32, 640]), L([1, 32, 10, 64])),
            R("ttnn.squeeze", TT([1, 1, 32, 640]), L(0)),
            R("ttnn.unsqueeze", TT([32, 640]), L(0)),
            R("ttnn.unsqueeze", TT([32, 640]), L(-1)),
            R("ttnn.unsqueeze_to_4D", TT([32, 640])),
            R("ttnn.view", TT([1, 1, 64, 640]), L([1, 64, 640])),
            R("ttnn.experimental.view", TT([2, 64, 640]), L([1, 128, 640])),
        ],
        "to_layout": [
            R("ttnn.to_layout", TT([1, 1, 2752, 4096], layout="ROW_MAJOR"), LAY("TILE")),
            R("ttnn.to_layout", TT([1, 1, 11008, 1024]), LAY("ROW_MAJOR")),
            R("ttnn.to_layout", TT([1, 1, 32, 2048], layout="ROW_MAJOR"), LAY("TILE")),  # wide-short -> Block
            R("ttnn.to_layout", TT([1, 1, 32, 1024], layout="ROW_MAJOR"), LAY("TILE")),
            R("ttnn.to_layout", TT([1, 7, 2766], layout="ROW_MAJOR"), LAY("TILE")),
            R("ttnn.to_layout", TT([1, 7, 2766]), LAY("ROW_MAJOR")),
            R("ttnn.to_layout", TT([1, 1, 32, 8192]), LAY("ROW_MAJOR")),
            R("ttnn.to_layout", TT([1, 1, 32, 8192], layout="ROW_MAJOR"), LAY("TILE"), L("BFLOAT8_B")),
            R("ttnn.experimental.quasar.to_layout", TT([1, 1, 32, 2048], layout="ROW_MAJOR"), LAY("TILE")),
            R("ttnn.tilize", TT([1, 1, 640, 320], layout="ROW_MAJOR")),
            R("ttnn.tilize_with_val_padding", TT([1, 1, 100, 50], layout="ROW_MAJOR"), L([1, 1, 128, 64]), L(0.0)),
            R("ttnn.tilize_with_zero_padding", TT([1, 1, 7, 8200], layout="ROW_MAJOR")),
            R("ttnn.untilize", TT([1, 1, 320, 640])),
            R(
                "ttnn.untilize",
                TT([1, 1, 64, 64], mem=M("HEIGHT_SHARDED", "L1", [[0, 0, 1, 0]], [32, 64])),
                memory_config=MEM(M("HEIGHT_SHARDED", "L1", [[0, 0, 1, 0]], [32, 64])),
            ),
            R("ttnn.untilize_with_unpadding", TT([1, 1, 2784, 2560]), L([0, 0, 2765, 2559])),
            R("ttnn.experimental.quasar.untilize_with_unpadding", TT([1, 1, 64, 4096]), L([0, 0, 49, 4095])),
        ],
        "mem": [
            R("ttnn.to_memory_config", TT([1, 1, 32, 2560]), MEM(M("WIDTH_SHARDED", "L1", [[0, 0, 7, 4]], [32, 64]))),
            R("ttnn.to_memory_config", TT([1, 1, 32, 1280]), MEM(M("WIDTH_SHARDED", "L1", [[0, 0, 7, 4]], [32, 32]))),
            R(
                "ttnn.to_memory_config",
                TT([1, 1, 32, 2560], mem=M("WIDTH_SHARDED", "L1", [[0, 0, 7, 4]], [32, 64])),
                MEM(M("WIDTH_SHARDED", "L1", [[0, 0, 7, 1]], [32, 160])),
            ),
            R(
                "ttnn.to_memory_config",
                TT([1, 1, 32, 2560], mem=M("WIDTH_SHARDED", "L1", [[0, 0, 7, 4]], [32, 64])),
                MEM(M()),
            ),
            R("ttnn.to_memory_config", TT([1, 1, 4096, 2560]), MEM(M(buffer="L1"))),
            R(
                "ttnn.to_memory_config",
                TT([1, 1, 512, 640], mem=M("HEIGHT_SHARDED", "L1", [[0, 0, 7, 1]], [32, 640])),
                MEM(M("BLOCK_SHARDED", "L1", [[0, 0, 4, 3]], [128, 128])),
            ),
            R(
                "ttnn.interleaved_to_sharded",
                TT([1, 1, 1, 128]),
                MEM(M("HEIGHT_SHARDED", "L1", [[0, 0, 0, 0]], [32, 128])),
            ),
            R(
                "ttnn.interleaved_to_sharded",
                TT([1, 1, 32, 2560]),
                MEM(M("WIDTH_SHARDED", "L1", [[0, 0, 7, 4]], [32, 64])),
            ),
            R(
                "ttnn.sharded_to_interleaved",
                TT([1, 1, 32, 2560], mem=M("WIDTH_SHARDED", "L1", [[0, 0, 7, 4]], [32, 64])),
                MEM(M(buffer="L1")),
            ),
            R(
                "ttnn.reshard",
                TT([1, 1, 32, 2560], mem=M("WIDTH_SHARDED", "L1", [[0, 0, 7, 4]], [32, 64])),
                MEM(M("WIDTH_SHARDED", "L1", [[0, 0, 7, 1]], [32, 160])),
            ),
            R(
                "ttnn.reshard",
                TT([1, 1, 256, 64], layout="ROW_MAJOR", mem=M("HEIGHT_SHARDED", "L1", [[0, 0, 7, 0]], [32, 64])),
                MEM(M("HEIGHT_SHARDED", "L1", [[0, 0, 3, 0]], [64, 64])),
            ),
            R("ttnn.copy", TT([1, 1, 32, 128]), TT([1, 1, 32, 128])),
            R("ttnn.clone", TT([1, 1, 320, 128]), dtype={"k": "dtype", "v": "BFLOAT16"}),
            R("ttnn.reallocate", TT([1, 1, 1024, 128], mem=M(buffer="L1"))),
            R("ttnn.move", TT([1, 1, 256, 128], mem=M("HEIGHT_SHARDED", "L1", [[0, 0, 7, 0]], [32, 128]))),
        ],
        "slice": [
            R("ttnn.slice", TT([1, 1, 4096, 2560]), L((0, 0, 2752, 0)), L((1, 1, 2784, 2560))),
            R("ttnn.slice", TT([1, 1, 2048, 2560]), L((0, 0, 1024, 0)), L((1, 1, 1056, 2560))),
            R("ttnn.slice", TT([1, 1, 4096, 2560]), L((0, 0, 0, 0)), L((1, 1, 2766, 2560))),
            R("ttnn.slice", TT([1, 1, 4096, 2560]), L((0, 0, 0, 7)), L((1, 1, 32, 2560))),
            R("ttnn.slice", TT([1, 64, 128], layout="ROW_MAJOR"), L((0, 0, 0)), L((1, 64, 64))),
            R("ttnn.slice", TT([1, 64, 128], layout="ROW_MAJOR"), L((0, 0, 0)), L((1, 64, 128)), L((1, 2, 1))),
            R(
                "ttnn.Tensor.__getitem__",
                TT([1, 8, 4096, 128], "BFLOAT8_B"),
                {"k": "slices", "v": [[None, None, None], [None, None, None], [None, 2784, None], [None, None, None]]},
            ),
            R(
                "ttnn.Tensor.__getitem__",
                TT([1, 1, 1, 128]),
                {"k": "slices", "v": [[None, None, None], [None, 1, None], [None, None, None], [None, None, None]]},
            ),
            R("ttnn.split", TT([1, 1, 32, 151936], "BFLOAT8_B"), L(37984), dim=L(3)),
            R("ttnn.split", TT([1, 1, 64, 4096]), L(2048), dim=L(3)),
            R("ttnn.chunk", TT([1, 1, 32, 4096]), L(2), L(-1)),
            R("ttnn.narrow", TT([1, 1, 64, 256]), L(3), L(64), L(64)),
            R(
                "ttnn.experimental.slice_write",
                TT([1, 32, 32, 64], layout="ROW_MAJOR"),
                TT([1, 64, 64, 64], layout="ROW_MAJOR"),
                L([0, 32, 0, 0]),
                L([1, 64, 32, 64]),
                L([1, 1, 1, 1]),
            ),
        ],
        "concat": [
            R(
                "ttnn.concat",
                {"k": "tlist", "tensors": [TT([1, 1, 32, 26720], "BFLOAT8_B", mem=M(buffer="L1"))] * 4},
                dim=L(3),
            ),
            R("ttnn.concat", {"k": "tlist", "tensors": [TT([1, 1, 32, 37984], layout="ROW_MAJOR")] * 4}, dim=L(3)),
            R("ttnn.concat", {"k": "tlist", "v": [TT([1, 8, 100, 64]), TT([1, 8, 1, 64])]}, L(2)),
            R("ttnn.concat", {"k": "tlist", "v": [TT([1, 8, 128, 64]), TT([1, 8, 32, 64])]}, L(2)),
            R(
                "ttnn.concat",
                {"k": "tlist", "v": [TT([1, 1, 64, 64], mem=M("HEIGHT_SHARDED", "L1", [[0, 0, 1, 0]], [32, 64]))] * 2},
                L(3),
                memory_config=MEM(M("HEIGHT_SHARDED", "L1", [[0, 0, 1, 0]], [32, 128])),
            ),
            R("ttnn.concat", {"k": "tlist", "v": [TT([1, 1, 7, 3], layout="ROW_MAJOR")] * 3}, L(3)),
        ],
        "pad": [
            R("ttnn.pad", TT([2766, 2560]), L([(0, 1330), (0, 0)]), L(0)),
            R("ttnn.pad", TT([1, 1, 100, 64]), L([(0, 0), (0, 0), (0, 20), (0, 0)]), L(0.0)),
            R("ttnn.pad", TT([1, 1, 64, 64]), L([(0, 0), (0, 0), (0, 64), (0, 64)]), L(0.0)),
            R("ttnn.pad", TT([1, 3, 224, 224], layout="ROW_MAJOR"), L([(0, 0), (0, 13), (0, 0), (0, 0)]), L(0.0)),
            R("ttnn.pad", TT([1, 3, 224, 224], layout="ROW_MAJOR"), L([(0, 0), (0, 0), (1, 1), (1, 1)]), L(0.0)),
            R("ttnn.pad", TT([1, 1, 4096, 3], layout="ROW_MAJOR"), L([1, 1, 4096, 16]), L([0, 0, 0, 0]), L(0.0)),
        ],
        "permute": [
            R("ttnn.permute", TT([1, 32, 4096, 128]), L([0, 2, 1, 3])),
            R("ttnn.permute", TT([1, 16, 2048, 64]), L([0, 2, 1, 3])),
            R("ttnn.permute", TT([2, 3, 224, 224], layout="ROW_MAJOR"), L([0, 2, 3, 1])),
            R("ttnn.permute", TT([1, 64, 56, 56]), L([0, 2, 3, 1])),
            R("ttnn.permute", TT([1, 4096, 8, 64]), L([0, 2, 3, 1])),
            R("ttnn.permute", TT([8, 1, 32, 64]), L([1, 0, 2, 3])),
            R("ttnn.transpose", TT([1, 1, 1, 128]), L(1), L(2)),
            R("ttnn.transpose", TT([1, 8, 4096, 128]), L(-2), L(-1)),
            R("ttnn.transpose", TT([1, 8, 2048, 64]), L(-2), L(-1)),
            R("ttnn.transpose", TT([1, 100, 64, 128]), L(1), L(2)),
            R("ttnn.transpose", TT([1, 128, 64, 64], layout="ROW_MAJOR"), L(1), L(2)),
        ],
        "repeat": [
            R("ttnn.repeat", TT([1, 1, 32, 128]), L([1, 8, 1, 1])),
            R("ttnn.repeat", TT([1, 1, 7, 128]), L([1, 1, 1, 4])),
            R("ttnn.repeat", TT([1, 1, 1, 64], layout="ROW_MAJOR"), L([1, 1, 32, 1])),
            R("ttnn.expand", TT([1, 2560]), L((1330, -1))),
            R("ttnn.expand", TT([1, 1, 1, 640]), L((1, 1, 4096, 640))),
            R("ttnn.repeat_interleave", TT([1, 8, 128, 64]), L(4), L(1)),
            R("ttnn.repeat_interleave", TT([1, 2, 64, 64]), L(2), L(1)),
        ],
        "embedding": [
            R("ttnn.embedding", TT([1, 1], "UINT32", "ROW_MAJOR"), TT([1, 1, 4096, 128]), layout=LAY("TILE")),
            R(
                "ttnn.embedding",
                TT([1, 1, 1, 32], "UINT32", "ROW_MAJOR"),
                TT([1, 1, 151936, 2560], layout="ROW_MAJOR"),
                layout=LAY("TILE"),
                memory_config=MEM(M()),
            ),
            R(
                "ttnn.embedding",
                TT([1, 128], "UINT32", "ROW_MAJOR"),
                TT([1, 1, 32000, 2048], layout="ROW_MAJOR"),
                layout=LAY("TILE"),
            ),
            R("ttnn.embedding", TT([1, 7], "UINT32", "ROW_MAJOR"), TT([1, 1, 32000, 2048], layout="ROW_MAJOR")),
            R("ttnn.embedding", TT([1, 32], "UINT32", "TILE"), TT([1, 1, 32000, 2048], layout="ROW_MAJOR")),
            R(
                "ttnn.embedding",
                TT([1, 64], "UINT32", "ROW_MAJOR"),
                TT([1, 1, 32000, 2048], layout="ROW_MAJOR"),
                layout=LAY("TILE"),
                pad_token=L(0),
            ),
        ],
        "upsample": [
            R("ttnn.upsample", TT([1, 32, 32, 640], layout="ROW_MAJOR"), L(2)),
            R("ttnn.upsample", TT([1, 16, 16, 1280], layout="ROW_MAJOR"), L(2)),
            R(
                "ttnn.upsample",
                TT([1, 64, 64, 320], layout="ROW_MAJOR", mem=M("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [128, 320])),
                L(2),
            ),
            R("ttnn.upsample", TT([1, 32, 32, 64], layout="ROW_MAJOR"), L(2), mode=L("bilinear")),
            R("ttnn.upsample", TT([1, 16, 16, 64], layout="ROW_MAJOR"), L([1.5, 1.5])),
            R("ttnn.experimental.quasar.fold", TT([1, 224, 224, 8], layout="ROW_MAJOR"), L(4), L(4)),
        ],
        "blockfloat": [
            R(
                "ttnn.to_layout",
                TT([1, 1, 32, 8192], layout="ROW_MAJOR"),
                LAY("TILE"),
                {"k": "dtype", "v": "BFLOAT8_B"},
            ),
            R("ttnn.to_layout", TT([1, 1, 64, 4096], "BFLOAT8_B"), LAY("ROW_MAJOR"), {"k": "dtype", "v": "BFLOAT16"}),
            R("ttnn.permute", TT([1, 8, 128, 64], "BFLOAT8_B"), L([0, 2, 1, 3])),
            R("ttnn.permute", TT([8, 1, 128, 64], "BFLOAT8_B"), L([1, 0, 2, 3])),
            R("ttnn.pad", TT([1, 1, 64, 64], "BFLOAT8_B"), L([(0, 0), (0, 0), (0, 64), (0, 0)]), L(0.0)),
            R("ttnn.not_in_this_family", TT([1, 1, 32, 64], "BFLOAT4_B")),
            R(
                "ttnn.interleaved_to_sharded",
                TT([1, 1, 64, 64], "BFLOAT8_B"),
                MEM(M("HEIGHT_SHARDED", "L1", [[0, 0, 1, 0]], [32, 64])),
            ),
        ],
        "unresolved": [
            R("ttnn.reshape", TT([1, 1, 32, 64]), {"k": "expr", "v": "(1, seq_len, 64)"}),
            R(
                "ttnn.slice",
                {"k": "t", "shape": [1, {"k": "expr", "v": "s"}], "dtype": "BFLOAT16", "layout": "TILE", "mem": M()},
                L((0, 0)),
                L((1, 32)),
            ),
        ],
    }

    fails = 0
    for fam, recs in EX.items():
        for r in recs:
            k = kernel_key(r)
            s = shrink(r)
            ks = kernel_key(s)
            ok = (ks == k or s.get("key_changed_by_dtype")) and _fits(s)
            assert not _swap_bfp(s, MX)[1], ("block-float left in shrunk case", r["op"])
            if not ok:
                fails += 1
            print(("OK  " if ok else "FAIL"), fam, r["op"], k)
            if s is not r and s.get("args") != r.get("args"):
                t0 = _first_t(s) or (_arg(s, 0)[0] if isinstance(_arg(s, 0), list) else None)
                print("      ->", t0 and t0.get("shape"), "cores<=", _max_cores(s), (s.get("notes") or "")[-90:])
            elif s.get("notes"):
                print("      ->", s["notes"][-110:])
    # near-duplicates collapse
    a = R("ttnn.to_layout", TT([1, 1, 640, 320], layout="ROW_MAJOR"), LAY("TILE"))
    b = R("ttnn.to_layout", TT([1, 1, 320, 640], layout="ROW_MAJOR"), LAY("TILE"))
    c = R("ttnn.to_layout", TT([1, 1, 320, 320], layout="ROW_MAJOR"), LAY("TILE"))
    assert kernel_key(a) == kernel_key(b) == kernel_key(c), (kernel_key(a), kernel_key(b))
    assert shrink(a)["args"] == shrink(b)["args"] == shrink(c)["args"]
    p1 = R("ttnn.permute", TT([1, 32, 4096, 128]), L([0, 2, 1, 3]))
    p2 = R("ttnn.permute", TT([1, 64, 2048, 64]), L([0, 2, 1, 3]))
    assert kernel_key(p1) == kernel_key(p2) and shrink(p1)["args"] == shrink(p2)["args"]
    s1 = R("ttnn.slice", TT([1, 1, 4096, 2560]), L((0, 0, 2752, 0)), L((1, 1, 2784, 2560)))
    s2 = R("ttnn.slice", TT([1, 1, 2048, 2560]), L((0, 0, 1024, 0)), L((1, 1, 1056, 2560)))
    assert kernel_key(s1) == kernel_key(s2)
    t1 = R("ttnn.transpose", TT([1, 8, 4096, 128]), L(-2), L(-1))
    t2 = R("ttnn.transpose", TT([1, 8, 2048, 64]), L(-2), L(-1))
    assert kernel_key(t1) == kernel_key(t2)
    # wide-short tilize stays Block, 640x320 stays Default
    assert "Block" in str(kernel_key(EX["to_layout"][2])) and "Block" not in str(kernel_key(a))
    # unresolved never crashes
    for r in EX["unresolved"]:
        assert kernel_key(r)[1] == "UNRESOLVED" and shrink(r)["args"] == r["args"]
    # near-duplicate collapse across sizes (the user's 320x320 / 640x320 / 320x640 example) for other ops too
    for op_, a_, b_ in (
        ("ttnn.untilize", TT([1, 1, 320, 320]), TT([1, 1, 640, 320])),
        ("ttnn.tilize_with_val_padding", None, None),
    ):
        if a_ is not None:
            assert kernel_key(R(op_, a_)) == kernel_key(R(op_, b_))
    pa = R("ttnn.pad", TT([1, 1, 100, 64]), L([(0, 0), (0, 0), (0, 60), (0, 0)]), L(0.0))
    pb = R("ttnn.pad", TT([1, 1, 64, 100]), L([(0, 0), (0, 0), (0, 0), (0, 60)]), L(0.0))
    assert kernel_key(pa) == kernel_key(pb), (kernel_key(pa), kernel_key(pb))
    assert fails == 0, f"{fails} shrink(s) changed the key"
    print("all self-checks passed")
