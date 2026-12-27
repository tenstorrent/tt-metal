# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kernel keys for the linear-attention op family (KDA, GDN, DSA/MSA indexer). Static analysis, no ttnn import.

kernel_key(record) -> tuple: (predicted program factory, *code-path-deciding properties).
shrink(record)     -> dict : a NEW record, smallest shapes / meshes that keep kernel_key unchanged.

Every grid-dependent decision is evaluated on the tt-sim Quasar default compute grid 8x4 (TARGET_GRID) and tagged
"@8x4" in the key. The 2-node emulator can flip those. See linear_attn.md for the selection tables and C++ citations.
Paths in comments are relative to ttnn/cpp/ttnn/operations/.

ring_indexer_score_dsa is a fused CCL op. It is delegated to kernel_keys/ccl.py so both modules give the same key.
"""

import copy
import importlib.util
import math
import os

TARGET_GRID = (8, 4)  # tt-sim default compute grid (x cols, y rows)
TILE = 32
UNRESOLVED = "UNRESOLVED"
BFP = ("BFLOAT8_B", "BFLOAT4_B")

_KDA = "ttnn.experimental.kda."
_OPS_POS = {
    _KDA + "affine_exclusive_scan": ["summaries", "initial_state", "groups_per_head"],
    _KDA + "chain_affine_transforms": ["transforms", "initial_state"],
    _KDA + "prepare_chunk_recurrence": ["q", "k", "v", "g", "beta", "num_heads"],
    _KDA
    + "qkv_causal_conv1d_silu": ["input", "history", "tap0", "tap1", "tap2", "tap3", "q_width", "k_width", "v_width"],
    _KDA
    + "qkv_causal_conv1d_silu_with_carry": [
        "input",
        "history",
        "tap0",
        "tap1",
        "tap2",
        "tap3",
        "q_width",
        "k_width",
        "v_width",
    ],
    _KDA
    + "recurrent_chunk_scan": [
        "v_beta",
        "kd",
        "q_decay",
        "intra",
        "k_dec_t",
        "final_decay",
        "t_inv",
        "group_entry_states",
    ],
    _KDA + "summarize_chunk_recurrence": ["v_beta", "kd", "q_decay", "intra", "k_dec_t", "final_decay", "t_inv"],
    _KDA + "sigmoid_gated_rms_norm": ["input", "gate", "weight", "num_heads"],
    "ttnn.experimental.gdn.gdn_decode_step": [
        "qkv",
        "beta",
        "g",
        "state",
        "weight",
        "num_value_heads",
        "num_key_heads",
        "key_dim",
        "value_dim",
    ],
    "ttnn.transformer.chunk_gated_delta_rule": ["q", "k", "v", "g", "beta"],
    "ttnn.transformer.fused_recurrent_gated_delta_rule": ["q", "k", "v", "g", "beta"],
    "ttnn.experimental.indexer_score_dsa": ["q", "k", "weights"],
    "ttnn.experimental.indexer_score_msa": ["q", "k"],
}
# The Quasar copies (ttnn.experimental.quasar.{kda.*, indexer_score_*}) take the same arguments and run the same
# factory structure (experimental/quasar/{kda,indexer_score}); key them like the mainline op.
for _n in list(_OPS_POS):
    if _n.startswith(_KDA):
        _OPS_POS["ttnn.experimental.quasar.kda." + _n[len(_KDA) :]] = _OPS_POS[_n]
    if _n.startswith("ttnn.experimental.indexer_score"):
        _OPS_POS["ttnn.experimental.quasar." + _n[len("ttnn.experimental.") :]] = _OPS_POS[_n]
# Not ported to the Quasar copy: summarize/with_carry/slab exist only in mainline kda (the copy is an older snapshot).
for _n in ("summarize_chunk_recurrence", "qkv_causal_conv1d_silu_with_carry"):
    _OPS_POS.pop("ttnn.experimental.quasar.kda." + _n, None)

_RING_INDEXER = ("ttnn.experimental.ring_indexer_score_dsa", "ttnn.experimental.quasar.ring_indexer_score_dsa")
OPS = sorted(list(_OPS_POS) + list(_RING_INDEXER))

# Arguments whose value is runtime-only (hash-excluded or a runtime arg): an unresolved expr there does not block the key.
_RUNTIME_ONLY = {
    "chunk_start_idx",
    "kv_len",
    "cache_batch_idx",
    "scale",
    "epsilon",
    "l2_epsilon",
    "norm_epsilon",
    "memory_config",
    "emit_memory_config",
    "actual_start",
    "sequence_parallel_axis",
    "seq_shard_axes",
}


def _base(op):
    return op.replace("ttnn.experimental.quasar.", "ttnn.experimental.")


# --------------------------------------------------------------------------------------------
# record helpers
# --------------------------------------------------------------------------------------------
def _has_expr(o):
    if isinstance(o, dict):
        if o.get("k") == "expr":
            return True
        return any(_has_expr(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return any(_has_expr(v) for v in o)
    return False


def _loc(rec, name):
    kw = rec.get("kwargs") or {}
    if name in kw:
        return ("kw", name)
    pos = _OPS_POS.get(rec.get("op"), [])
    if name in pos:
        i = pos.index(name)
        if i < len(rec.get("args") or []):
            return ("pos", i)
    return None


def _get(rec, name):
    loc = _loc(rec, name)
    if loc is None:
        return None
    return rec["kwargs"][loc[1]] if loc[0] == "kw" else rec["args"][loc[1]]


def _set(rec, name, value):
    loc = _loc(rec, name)
    if loc is None:
        rec.setdefault("kwargs", {})[name] = value
    elif loc[0] == "kw":
        rec["kwargs"][loc[1]] = value
    else:
        rec["args"][loc[1]] = value


def _drop(rec, name):
    loc = _loc(rec, name)
    if loc is None:
        return
    if loc[0] == "kw":
        del rec["kwargs"][loc[1]]
    else:
        rec["args"][loc[1]] = {"k": "lit", "v": None}


def _val(rec, name, default=None):
    """Plain python value of a lit / dtype argument (tensors / cfgs returned as their dict)."""
    v = _get(rec, name)
    if v is None:
        return default
    if isinstance(v, dict):
        k = v.get("k")
        if k == "lit":
            return default if v.get("v") is None else v["v"]
        if k in ("dtype", "layout"):
            return v.get("v")
        return v
    return v


def _t(rec, name):
    v = _get(rec, name)
    return v if isinstance(v, dict) and v.get("k") == "t" else None


def _present(rec, name):
    v = _get(rec, name)
    if v is None:
        return False
    if isinstance(v, dict) and v.get("k") == "lit" and v.get("v") is None:
        return False
    return True


def _cfg(rec, name="program_config"):
    v = _get(rec, name)
    if isinstance(v, dict) and v.get("k") == "cfg":
        return v
    return None


def _cfg_field(rec, field, default=None, name="program_config"):
    c = _cfg(rec, name)
    if c is None:
        return default
    v = (c.get("fields") or {}).get(field, default)
    if isinstance(v, dict) and v.get("k") == "lit":
        v = v.get("v")
    return default if v is None else v


def _dt(t):
    return (t or {}).get("dtype")


def _shape(t):
    return list((t or {}).get("shape") or [])


def _note(rec, msg):
    rec["notes"] = ((rec.get("notes") or "") + " | " + msg).strip(" |")


def _mesh(rec):
    s = (rec.get("mesh") or {}).get("shape") or [1, 1]
    return list(s)


def _expr_blocks_key(rec):
    """True when an unresolved expr sits in an argument that the key (or the shapes) depend on."""
    for i, a in enumerate(rec.get("args") or []):
        pos = _OPS_POS.get(rec.get("op"), [])
        name = pos[i] if i < len(pos) else None
        if name not in _RUNTIME_ONLY and _has_expr(a):
            return True
    for k, v in (rec.get("kwargs") or {}).items():
        if k not in _RUNTIME_ONLY and _has_expr(v):
            return True
    return False


def _bfp_to_bf16(rec):
    """Replace BFLOAT8_B / BFLOAT4_B everywhere (tensors, dtype args, outs) with BFLOAT16. None of these ops accepts
    MX formats on any path (validate dtype lists: indexer bf16/bfp8, GDN/KDA bf16/fp32), so MX is never used."""
    changed = []

    def walk(o):
        if isinstance(o, dict):
            if o.get("k") == "t" and o.get("dtype") in BFP:
                changed.append(o["dtype"])
                o["dtype"] = "BFLOAT16"
            if o.get("k") == "dtype" and o.get("v") in BFP:
                changed.append(o["v"])
                o["v"] = "BFLOAT16"
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(rec.get("args"))
    walk(rec.get("kwargs"))
    walk(rec.get("outs"))
    return changed


def _tensor(shape, dtype="BFLOAT16", layout="TILE", mem=None):
    return {
        "k": "t",
        "shape": list(shape),
        "dtype": dtype,
        "layout": layout,
        "mem": mem or {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
    }


def _lit(v):
    return {"k": "lit", "v": v}


# --------------------------------------------------------------------------------------------
# shared KDA work distributions (experimental/kda/factory/kda_factory_utils.cpp)
# --------------------------------------------------------------------------------------------
def _value_blocks(grid, bh, vt):
    """distribute_value_blocks (kda_factory_utils.cpp:266-330): value blocks per head. >1 -> mcast_shared."""
    gx, gy = grid
    if bh > gx * gy:
        return None

    def best_split(line, lines):
        for cand in range(min(vt, line), 1, -1):
            if vt % cand == 0 and bh <= (line // cand) * lines:
                return cand
        return 1

    row_blocks = best_split(gx, gy)
    mixed = 1
    for cand in range(min(vt, gy), row_blocks, -1):
        cap = (gy // cand) * gx + (gy % cand) * (gx // cand)
        if vt % cand == 0 and bh <= cap:
            mixed = cand
            break
    return mixed if mixed > row_blocks else row_blocks


def _prep_cores(total, cap=1 << 30, grid=TARGET_GRID, exclude_one=False):
    """distribute_prep (kda_factory_utils.cpp:227-264): min(total, grid cores [- excluded], cap)."""
    n = grid[0] * grid[1] - (1 if exclude_one else 0)
    return max(1, min(total, n, cap))


def _sp_axis(rec):
    return int(_val(rec, "sequence_parallel_axis", 0) or 0)


def _sp_extent(rec):
    m = _mesh(rec)
    a = _sp_axis(rec)
    return m[a] if a < len(m) else 1


def _shrink_sp_mesh(rec, out, ranks=None):
    """Chronology ops (prepare / summarize / recurrent / affine scan / chain) bind sp_rank and sp_size from the mesh extent
    on sequence_parallel_axis as reader compile-time args (kda_factory_utils.hpp chronology_workload): a multi-device
    record keeps 2 ranks on that axis, every other mesh dim -> 1. Single-device records keep their mesh (gen_tests
    runs them on [1, 1]). Returns the new SP extent."""
    if ranks is None:
        ranks = 2 if rec.get("multi_device") and _sp_extent(rec) > 1 else None
    if ranks is None:
        return _sp_extent(out)
    m = [1, 1]
    m[min(_sp_axis(out), 1)] = ranks
    out.setdefault("mesh", {})["shape"] = m
    return ranks


# --------------------------------------------------------------------------------------------
# KDA ops
# --------------------------------------------------------------------------------------------
def _key_affine_exclusive_scan(rec):
    # kda/affine_exclusive_scan/device/affine_exclusive_scan_program_factory.cpp:146-151 (has_tail CT), :267
    # (has_actual_end via bind_actual_end); :171-175 FP32 summaries -> UnpackToSrc for initial_a/b + tail_affine.
    s = _t(rec, "summaries")
    return (
        "AffineExclusiveScanProgramFactory",
        ("tail", _present(rec, "tail_entry_states")),
        ("actual_end", _present(rec, "actual_end")),
        ("summ_fp32", _dt(s) == "FLOAT32"),
    )


def _shrink_affine_exclusive_scan(rec, out):
    s, st = _t(out, "summaries"), _t(out, "initial_state")
    g = int(_val(out, "groups_per_head", 1))
    if not s or not st:
        return
    bh_old = _shape(st)[0]
    # one group worker per (head, group): BH*G cores (affine_exclusive_scan_program_factory.cpp:41-42). G -> 1, BH -> 1.
    s["shape"][1] = 1
    st["shape"][0] = 1
    _set(out, "groups_per_head", _lit(1))
    tail = _t(out, "tail_entry_states")
    if tail:
        tail["shape"][0] = 1
    _set(out, "local_rows", _lit(TILE))
    sp = _shrink_sp_mesh(rec, out)
    _note(
        out,
        "shrink: BH %d->1, groups_per_head %d->1, local_rows->32 (1 core)%s"
        % (bh_old, g, "; mesh -> %s (SP %d)" % (_mesh(out), sp) if rec.get("multi_device") else ""),
    )


def _key_chain_affine_transforms(rec):
    # chain_affine_transforms_program_factory.cpp:42-45 mcast_shared = value_blocks > 1 (CT :111; if constexpr in
    # reader_writer_chain_affine_transforms.cpp). value_blocks from the DEVICE grid -> @8x4.
    # transforms [P, B*H, K, K+V]: validate requires P == the mesh extent on sequence_parallel_axis (:67-70); the
    # reader walks sp_size ranks from first_rank (reader_writer_chain_affine_transforms.cpp:107-117).
    st = _t(rec, "initial_state")
    bh, v = _shape(st)[0], _shape(st)[2]
    vb = _value_blocks(TARGET_GRID, bh, v // TILE)
    p = (_shape(_t(rec, "transforms")) or [1])[0]
    return (
        "ChainAffineTransformsProgramFactory",
        ("mcast_shared@8x4", None if vb is None else vb > 1),
        ("sp>1", p > 1),
    )


def _shrink_chain_affine_transforms(rec, out):
    tr, st = _t(out, "transforms"), _t(out, "initial_state")
    if not tr or not st:
        return
    k0 = _key_chain_affine_transforms(rec)
    bh, K, V = _shape(st)
    p_old = _shape(tr)[0]
    # one transform per SP rank: P -> 2 ranks on the SP axis (mesh follows, every other dim -> 1), or 1
    p_new = 2 if p_old > 1 else 1
    for v_new in (V,) if V < 2 * TILE else (2 * TILE, TILE, V):
        c = copy.deepcopy(out)
        ct, cs = _t(c, "transforms"), _t(c, "initial_state")
        cs["shape"] = [1, K, v_new]
        ct["shape"][0] = p_new
        ct["shape"][1] = 1
        ct["shape"][3] = K + v_new
        if _key_chain_affine_transforms(c) == k0:
            out.clear()
            out.update(c)
            if p_new > 1:
                _shrink_sp_mesh(rec, out, ranks=p_new)
            vb = _value_blocks(TARGET_GRID, 1, v_new // TILE)
            _note(
                out,
                "shrink: BH %d->1, V %d->%d (%d core(s) on 8x4), P %d->%d (mesh %s)"
                % (bh, V, v_new, vb, p_old, p_new, _mesh(out)),
            )
            return


def _recurrent_mode(rec):
    return "summary" if _base(rec["op"]).endswith("summarize_chunk_recurrence") else "recurrent"


def _key_recurrent_chunk_scan(rec):
    # recurrent_chunk_scan_program_factory.cpp:43-56: summary/emit/mcast_shared/late_on_writer, CTs :192-201 (reader),
    # :242-255 (writer: summary, tail, init, emit_outputs, late_on_writer), :349-353 (compute); has_actual_end :481.
    vb = _t(rec, "v_beta")
    bh, v = _shape(vb)[0], _shape(vb)[3]
    nblk = _value_blocks(TARGET_GRID, bh, v // TILE)
    mcast = None if nblk is None else nblk > 1
    summary = _recurrent_mode(rec) == "summary"
    tail = bool(_val(rec, "tail", False)) if summary else False
    init = bool(_val(rec, "init", True)) if summary else True
    emit = bool(_val(rec, "emit_outputs", False)) if summary else False
    return (
        "RecurrentChunkScanProgramFactory",
        ("mode", "SUMMARY" if summary else "RECURRENT"),
        ("tail", tail),
        ("init", init),
        ("emit_outputs", emit),
        ("mcast_shared@8x4", mcast),
        ("late_on_writer@8x4", None if mcast is None else (mcast and not summary)),
        ("actual_end", _present(rec, "actual_end")),
    )


def _shrink_recurrent_chunk_scan(rec, out):
    k0 = _key_recurrent_chunk_scan(rec)
    vb = _t(out, "v_beta")
    if not vb:
        return
    bh, nc, _, V = _shape(vb)
    g = int(_val(out, "groups_per_head", 1))
    names = ["v_beta", "kd", "q_decay", "intra", "k_dec_t", "final_decay", "t_inv"]
    # the summary requires K == V (validate "K must equal V"): K follows V there
    summary = _recurrent_mode(rec) == "summary"
    for v_new in [2 * TILE, TILE, V] if V > 2 * TILE else [V]:
        c = copy.deepcopy(out)
        for n in names:
            t = _t(c, n)
            if t and len(t["shape"]) == 4:
                t["shape"][0] = g
                t["shape"][1] = 1
        _t(c, "v_beta")["shape"][3] = v_new
        if summary:
            for n, d in (("kd", 3), ("q_decay", 3), ("k_dec_t", 2), ("final_decay", 2)):
                t = _t(c, n)
                if t and len(t["shape"]) == 4:
                    t["shape"][d] = v_new
        for n in ("group_entry_states", "tail_entry_states"):
            t = _t(c, n)
            if t and len(t["shape"]) == 3:
                t["shape"][0] = g if t["shape"][0] == bh else max(1, t["shape"][0] * g // max(bh, 1))
                t["shape"][2] = v_new
        if _key_recurrent_chunk_scan(c) == k0:
            out.clear()
            out.update(c)
            cores = g * _value_blocks(TARGET_GRID, g, v_new // TILE)
            sp = _shrink_sp_mesh(rec, out)
            _note(
                out,
                "shrink: BH %d->%d (=groups_per_head), chunks %d->1, %s %d->%d (%d core(s) on 8x4)%s"
                % (
                    bh,
                    g,
                    nc,
                    "K=V" if summary else "V",
                    V,
                    v_new,
                    cores,
                    "; mesh -> %s (SP %d)" % (_mesh(out), sp) if rec.get("multi_device") else "",
                ),
            )
            return


def _key_prepare_chunk_recurrence(rec):
    # prepare_chunk_recurrence_program_factory.cpp:413 has_actual_start CT, :415 has_actual_end; one factory;
    # compute kernel splits by TRISC_* only. Output dtypes (output_bf16_mask) / gate dtype only change DFB formats.
    return (
        "PrepareChunkRecurrenceProgramFactory",
        ("actual_start", _present(rec, "actual_start")),
        ("actual_end", _present(rec, "actual_end")),
    )


def _shrink_prepare_chunk_recurrence(rec, out):
    q = _t(out, "q")
    if not q:
        return
    H = int(_val(out, "num_heads", 1))
    T = _shape(q)[1]
    for n in ("q", "k", "v", "g"):
        t = _t(out, n)
        if t:
            t["shape"][1] = TILE
            t["shape"][2] = t["shape"][2] // H
    b = _t(out, "beta")
    if b:
        b["shape"][1] = TILE
        off = int(_val(out, "beta_logits_column_offset", 0))
        if off == 0:
            b["shape"][2] = max(1, b["shape"][2] - (H - 1))
        else:
            # beta_offset_tiles is an address-only reader CT arg (factory.cpp:210): keep it non-zero, one tile
            _set(out, "beta_logits_column_offset", _lit(TILE))
            b["shape"][2] = 2 * TILE
    _set(out, "num_heads", _lit(1))
    sp = _shrink_sp_mesh(rec, out)
    _note(
        out,
        "shrink: heads %d->1, T %d->32 (1 work item, 1 core)%s"
        % (H, T, "; mesh -> %s (SP %d)" % (_mesh(out), sp) if rec.get("multi_device") else ""),
    )


def _key_sigmoid_gated_rms_norm(rec):
    # sigmoid_gated_rms_norm_program_factory.cpp: one factory, compute CT only Vt (:170); FP32 input switches x DFB to
    # UnpackToSrc (:143-145).
    x = _t(rec, "input")
    return ("SigmoidGatedRmsNormProgramFactory", ("in_fp32", _dt(x) == "FLOAT32"))


def _shrink_sigmoid_gated_rms_norm(rec, out):
    x, g = _t(out, "input"), _t(out, "gate")
    if not x or not g:
        return
    H = int(_val(out, "num_heads", 1))
    bh, T, V = _shape(x)
    B = max(1, bh // max(H, 1))
    x["shape"] = [1, TILE, V]
    # gate_column_offset is only the reader CT gate_offset_tiles (an address offset, factory.cpp:119, reader :51):
    # keep a non-zero offset non-zero, one tile wide.
    off = int(_val(out, "gate_column_offset", 0))
    if off:
        off = TILE
        _set(out, "gate_column_offset", _lit(off))
    g["shape"] = [1, TILE, off + V]
    _set(out, "num_heads", _lit(1))
    _note(out, "shrink: B*H %d->1 (B %d, H %d), T %d->32 (1 row tile, 1 core)" % (bh, B, H, T))


def _qkv_widths(rec):
    w = [_val(rec, n) for n in ("q_width", "k_width", "v_width")]
    if all(isinstance(x, int) for x in w):
        return w
    alt = (rec.get("kwargs") or {}).get("q/k/v widths")  # extractor shorthand (glm records)
    if isinstance(alt, dict) and isinstance(alt.get("v"), list):
        return list(alt["v"])
    return None


def _key_qkv_conv(rec):
    # qkv_causal_conv1d_silu_program_factory.cpp:416 exchange = exchange_buffer present (with_carry op) -> reader/writer
    # CT "exchange" (:516,:553), compute "defer_first_rows" (:585), extra history_exchange kernel (:278) with fabric
    # defines (:339-342); token_paged = page_channels absent (factory.hpp:44-47; CT :517); slab = slab_index
    # (add_slab_args :44-60); has_actual_end on the writer (:701). wrapper qkv_causal_conv1d_silu.cpp:50-52: ROW_MAJOR
    # input -> ttnn.to_layout(TILE) first (extra launch).
    op = _base(rec["op"])
    carry = op.endswith("_with_carry")
    x = _t(rec, "input")
    sp_axis = int(_val(rec, "sequence_parallel_axis", 0) or 0)
    mesh = _mesh(rec)
    sp = mesh[sp_axis] if sp_axis < len(mesh) else 1
    key = [
        "QkvCausalConv1dSiluProgramFactory",
        ("exchange", carry),
        ("token_paged", not _present(rec, "page_channels")),
        ("slab", _present(rec, "slab_index")),
        ("actual_end", _present(rec, "actual_end")),
        ("rm_input_tilize", (x or {}).get("layout") == "ROW_MAJOR"),
    ]
    if carry:
        # history_exchange_qkv_causal_conv1d_silu.cpp: if constexpr (sp_size == 1); fabric 1D vs 2D (FABRIC_2D,
        # peer_routes / unicast_peers from the fabric config, factory.cpp:110-111) is a cluster property, not modelled.
        key.append(("sp>1", sp > 1))
    return tuple(key)


def _shrink_qkv_conv(rec, out):
    op = _base(rec["op"])
    carry = op.endswith("_with_carry")
    x = _t(out, "input")
    if not x:
        return
    T = _shape(x)[1]
    x["shape"][1] = TILE
    msg = ["T %d->32" % T]
    widths = _qkv_widths(out)
    slab = _present(out, "slab_index")
    sp_axis = int(_val(out, "sequence_parallel_axis", 0) or 0)
    sp_new = 2 if carry and _mesh(rec)[sp_axis] > 1 else 1
    if (
        widths is not None
        and _cfg(out) is not None
        and all(_present(out, n) for n in ("q_width", "k_width", "v_width"))
    ):
        w = TILE * (sp_new if slab else 1)
        ch = 3 * w
        for n in ("q_width", "k_width", "v_width"):
            _set(out, n, _lit(w))
        _cfg(out)["fields"]["channel_chunk_size"] = ch  # one channel block -> one work item (validate :103-112)
        if _present(out, "input_column_offset"):
            _set(out, "input_column_offset", _lit(0))
        x["shape"][2] = ch
        pc = 32 if _present(out, "page_channels") else None
        if pc:
            _set(out, "page_channels", _lit(pc))
        hist = _t(out, "history")
        if hist:
            e = hist["shape"][0]
            if pc is None:
                hist["shape"] = [e, 3, ch]
            elif slab:
                hist["shape"] = [e, ch // (pc * sp_new), 3 * pc]
            else:
                hist["shape"] = [e, ch // pc, 3 * pc]
        for n in ("tap0", "tap1", "tap2", "tap3"):
            t = _t(out, n)
            if t:
                t["shape"][-1] = ch
        pc_t = _t(out, "predecessor_carry")
        if pc_t:
            pc_t["shape"] = [1, 3, ch] if pc is None else [1, ch // pc, 3 * pc]
        eb = _t(out, "exchange_buffer")
        if eb:
            eb["shape"][2] = ch
        msg.append(
            "q=k=v=%d, channel_chunk_size=%d (1 conv core%s)" % (w, ch, " + exchange core (7,0)" if carry else "")
        )
    else:
        msg.append("widths/program_config unresolved: channels kept")
    if carry:
        m = [1, 1]
        m[sp_axis] = sp_new
        out.setdefault("mesh", {})["shape"] = m
        if isinstance(out.get("ccl"), dict):
            out["ccl"]["ring_size"] = sp_new
        msg.append("mesh -> %s (SP axis %d keeps sp>1)" % (m, sp_axis))
    else:
        out.setdefault("mesh", {})["shape"] = [1, 1]
    _note(out, "shrink: " + "; ".join(msg))


# --------------------------------------------------------------------------------------------
# GDN decode step (experimental/gdn/gdn_decode_step)
# --------------------------------------------------------------------------------------------
def _key_gdn_decode_step(rec):
    # gdn_decode_step_program_factory.cpp: fast_mode selects reader/compute sources (:213-214, :312);
    # fp32_state && fast_mode -> GDN_FP32_STATE + hd32 DFB + UnpackToDest (:155, :300-306, :322-325);
    # state_page_idx -> GDN_STATE_PAGE_IDX/_PAGES (:262-279); state_pool2 / conv_hist_pool2 -> GDN_*_POOL2 (:282-295);
    # beta / g fp32 -> reader CT dtb_fp32 / nea_fp32 -> template src_fp32 (gdn_step_gate_math.hpp:104).
    fast = bool(_val(rec, "fast_mode", False))
    return (
        "GdnDecodeStepProgramFactory",
        ("fast_mode", fast),
        ("fp32_state", bool(_val(rec, "fp32_state", False)) and fast),
        ("paged", _present(rec, "state_page_idx")),
        ("state_pool2", _present(rec, "state_pool2")),
        ("hist_pool2", _present(rec, "conv_hist_pool2")),
        ("beta_fp32", _dt(_t(rec, "beta")) == "FLOAT32"),
        ("g_fp32", _dt(_t(rec, "g")) == "FLOAT32"),
    )


def _shrink_gdn_decode_step(rec, out):
    q = _t(out, "qkv")
    if not q:
        return
    B = _shape(q)[-2]
    if B > 1:
        q["shape"][-2] = 1
        for n in ("beta", "g"):
            t = _t(out, n)
            if t and len(t["shape"]) >= 2 and t["shape"][-2] == B:
                t["shape"][-2] = 1
        p = _t(out, "state_page_idx")
        if p and len(p["shape"]) == 2 and p["shape"][1] == B:  # [2*Nv, >= B] (validate :147)
            p["shape"][1] = 1
    nv = _val(out, "num_value_heads")
    _note(out, "shrink: users %d->1; heads kept (qkv width couples Nk/Nv) -> %s cores = num_value_heads" % (B, nv))


# --------------------------------------------------------------------------------------------
# fused_recurrent_gated_delta_rule (transformer/fused_recurrent_gated_delta_rule)
# --------------------------------------------------------------------------------------------
def _key_fused_recurrent(rec):
    # fused_recurrent_gated_delta_rule_program_factory.cpp:48-63 (per_token, ring=use_blk_idx, has_state, in/g/b bf16),
    # :188-196 reader CT, :195 o_bf16 writer CT (output = q dtype, wrapper :237), :180 compute CT norm;
    # if constexpr in kernels/{dataflow,compute}. num_slices / cores are numeric.
    q, g, b = _t(rec, "q"), _t(rec, "g"), _t(rec, "beta")
    return (
        "FusedRecurrentGatedDeltaRuleProgramFactory",
        ("per_token", bool(_val(rec, "output_per_token_state", False))),
        ("ring", _present(rec, "initial_state_block_idx")),
        ("has_state", _present(rec, "initial_state")),
        ("in_bf16", _dt(q) == "BFLOAT16"),
        ("g_bf16", _dt(g) == "BFLOAT16"),
        ("b_bf16", _dt(b) == "BFLOAT16"),
        ("qk_l2norm", bool(_val(rec, "use_qk_l2norm_in_kernel", False))),
    )


def _shrink_fused_recurrent(rec, out):
    q = _t(out, "q")
    if not q:
        return
    B, T, H, K = _shape(q)
    v = _t(out, "v")
    HV, V = _shape(v)[2], _shape(v)[3]
    per_token = bool(_val(out, "output_per_token_state", False))
    for n in ("q", "k"):
        t = _t(out, n)
        t["shape"] = [1, 1, 1, K]
    v["shape"] = [1, 1, 1, V]
    for n in ("g", "beta"):
        t = _t(out, n)
        if t:
            t["shape"] = [1, 1, 1]
    s = _t(out, "initial_state")
    if s:
        if len(s["shape"]) == 4:
            s["shape"][:2] = [1, 1]  # [Bs, HV, K, V] -> one head
        else:
            s["shape"][0] = 1  # ring [T*B*HV, K, V] -> 1
    bi = _t(out, "initial_state_block_idx")
    if bi:
        bi["shape"] = [1]
    ot = _t(out, "output_tensor")
    if ot:
        ot["shape"] = [1, 1, 1, V]
    # default_num_slices would split one head into 4 V-slices (4 cores); pin num_slices=1 (numeric CT only, wrapper :18-26)
    _set(out, "program_config", {"k": "cfg", "kind": "FusedRecurrentGdnProgramConfig", "fields": {"num_slices": 1}})
    _note(
        out,
        "shrink: B %d->1, T %d->1, H %d->1, HV %d->1 (per_token=%s) + program_config num_slices=1 -> 1 core"
        % (B, T, H, HV, per_token),
    )


# --------------------------------------------------------------------------------------------
# chunk_gated_delta_rule (transformer/chunk_gated_delta_rule): phased vs fused cost model port
# --------------------------------------------------------------------------------------------
_KWP, _KCHAIN, _KSKA, _KSKB, _KTAIL = 15.98, 0.003, 6.0, 0.25, 4.0
_KFA, _KFB, _KFC, _KROWMAJ = 21.4, 0.34, 0.042, 8.4
_KBP, _KBW, _KPBP, _KPBW, _KPSKEW = 0.08, 0.15, 0.16, 0.40, 4.0
_KD2V1, _KD2V2 = 4.1, 2.9
_KHT, _KPREP, _KTB, _KL1 = 19, 48, 4096, 1400 * 1024
_NV_CANDS = (1, 2, 4, 8)
_PH_BH = (4.0, 8.0, 12.0, 16.0, 32.0, 48.0)
_PH_US = (359.8, 461.5, 603.0, 769.4, 1278.8, 1907.9)


def _t_step(vtl, pooled=False):
    return {1: 4.25 if pooled else 3.17, 2: 2.63, 4: 4.50}.get(vtl, -1.0)


def _balance(a, b, width, peak):
    if a <= 0 or b <= 0:
        return 0.0
    m = max(a, b)
    return peak * max(0.0, 1.0 - abs(a - b) / (width * m))


def _pool_load(BH, NC, NPH, NX, num, den):
    def extras_before(h, c):
        return (c * num * BH + (BH - 1 - h) * den) // (den * BH) if NX else 0

    nh = max(NC - extras_before(h, NC) for h in range(BH))
    ne = (NC * num * BH) // den if NX else 0
    return ((nh + NPH - 1) // NPH, (ne + NX - 1) // NX if NX else 0)


def _t_fused(BH, NC, Vtl, depth, placement, producers, load, pooled):
    pace = _t_step(Vtl, pooled) + _KCHAIN * BH
    if depth <= 2 and Vtl == 1:
        pace = max(pace, _KD2V1)
    elif depth <= 2 and Vtl == 2 and load[1] == 0:
        pace = max(pace, _KD2V2)
    H = (load[0] - 1) * _KWP if load[0] else 0.0
    X = (load[1] - 1) * _KWP if load[1] else 0.0
    if placement == 0 and max(H, X) < 2.0 * (NC - 1) * pace:
        pace = max(pace, _KROWMAJ)
    C = (NC - 1) * pace + _KSKA + _KSKB * BH + (_KPSKEW if pooled else 0.0)
    pen = 0.0
    if Vtl <= 2:
        pen = _balance(C, H, _KBW, _KBP)
        if pooled:
            m = max(C, H, X)
            g = max(0.0, 1.0 - (m - max(H, X)) / (_KPBW * m))
            pen = max(pen, g * _balance(H, X, _KPBW, _KPBP))
    return _KFA + _KFB * BH + _KFC * producers + max(C, H, X) * (1.0 + pen) + _KTAIL


def _fits_l1(Vtl, depth):
    return (_KHT * depth + 4 + max(20 * Vtl + 1, _KPREP)) * _KTB <= _KL1


def _t_phased(BH, NC):
    n = len(_PH_BH)
    bh = min(float(BH), _PH_BH[-1])
    i = 0
    while i + 2 < n and bh > _PH_BH[i + 1]:
        i += 1
    w = (bh - _PH_BH[i]) / (_PH_BH[i + 1] - _PH_BH[i])
    t = _PH_US[i] + w * (_PH_US[i + 1] - _PH_US[i])
    if BH > _PH_BH[-1]:
        t *= BH / _PH_BH[-1]
    return t * NC / 64.0


def _row_local_ok(gx, gy, BH, NV, NP):
    L = NV + NP
    if NV < 1 or NP < 1 or L > gx:
        return False
    k = gx // L
    if BH <= k * gy:
        return True
    rem = BH - k * gy
    wl = gx - k * L
    if wl < 1:
        return False
    rw = min(NV, wl)
    if NV % rw:
        return False
    return rem * (NV // rw + (NP + wl - 1) // wl) <= gy


def _pool_home(gx, gy, BH, NV, P):
    if BH < 1 or NV < 1:
        return 0
    for nph in range(min(P // BH, gx), 0, -1):
        if _row_local_ok(gx, gy, BH, NV, nph):
            return nph
    return 0


def _choose_fused(gx, gy, BH, NC, Vt):
    """choose_fused_geometry (chunk_gdn_device_operation.cpp:630-760) with nothing pinned, candidates=Both."""
    best = {"have": False, "t": 0.0, "cores": 0, "nv": 0, "nbuf": 2, "placement": 0, "np": 0}
    depths = (2, 3)

    def consider(nv, np_, placement, depth, num, den):
        Vtl = Vt // nv
        if not _fits_l1(Vtl, depth):
            return
        producers = np_ if placement == 2 else BH * np_
        cores = BH * nv + producers
        nph = _pool_home(gx, gy, BH, nv, np_) if placement == 2 else np_
        nx = np_ - BH * nph if placement == 2 else 0
        load = _pool_load(BH, NC, nph, nx, num, den) if nx else ((NC + nph - 1) // nph, 0)
        t = _t_fused(BH, NC, Vtl, depth, placement, producers, load, nx > 0)
        b = best
        better = (
            (not b["have"])
            or t < b["t"]
            or (
                t == b["t"]
                and (
                    cores < b["cores"]
                    or (cores == b["cores"] and (nv < b["nv"] or (nv == b["nv"] and depth < b["nbuf"])))
                )
            )
        )
        if better:
            best.update(have=True, t=t, cores=cores, nv=nv, nbuf=depth, placement=placement, np=np_)

    def consider_pool(nv, P, nx):
        for depth in depths:
            Vtl = Vt // nv
            nph = (P - nx) // BH
            best_num, best_t = nx, 0.0
            for num in range(nx, -1, -1):
                t = _t_fused(BH, NC, Vtl, depth, 2, P, _pool_load(BH, NC, nph, nx, num, P), True)
                if num == nx or t < best_t:
                    best_num, best_t = num, t
            consider(nv, P, 2, depth, best_num, P)

    def nv_ok(nv):
        return Vt % nv == 0 and _t_step(Vt // nv) >= 0.0

    for nv in _NV_CANDS:
        if not nv_ok(nv):
            continue
        np_ = 1
        while np_ + nv <= gx:
            npe = min(np_, NC)
            if BH * (nv + npe) > gx * gy:
                break
            if _row_local_ok(gx, gy, BH, nv, npe):
                for d in depths:
                    consider(nv, npe, 1, d, 0, 1)
            np_ += 1
    if not best["have"]:
        for nv in _NV_CANDS:
            if not nv_ok(nv) or nv > gx or BH > (gx // nv) * gy:
                continue
            free = gx * gy - BH * nv
            np_ = min(free // BH, NC)
            if np_ >= 1 and BH * (nv + np_) <= gx * gy:
                for d in depths:
                    consider(nv, np_, 0, d, 0, 1)
    for nv in _NV_CANDS:
        if not nv_ok(nv) or BH * nv >= gx * gy:
            continue
        P = min(gx * gy - BH * nv, BH * NC)
        if not (nv >= 1 and P >= 1 and BH * nv + P <= gx * gy and _pool_home(gx, gy, BH, nv, P) >= 1):
            continue
        nph = _pool_home(gx, gy, BH, nv, P)
        if P == BH * nph:
            for d in depths:
                consider(nv, nph, 1, d, 0, 1)
        else:
            consider_pool(nv, P, P - BH * nph)
    return best


def _plan_fused_waves(gx, gy, BH, NC, Vt):
    """plan_fused_waves (chunk_gdn_device_operation.cpp:790-830): (waves, fused_pays, t_fused)."""
    t_ph = _t_phased(BH, NC)
    if BH == 0:
        return [], False, None
    cache = {}

    def t_wave(W):
        if W not in cache:
            c = _choose_fused(gx, gy, W, NC, Vt)
            cache[W] = (c["t"] if c["have"] else math.inf, c)
        return cache[W][0]

    n = 1 if BH <= 32 else (BH + 23) // 24
    while n <= BH:
        nn = min(n, BH)
        waves = [BH // nn + (1 if i < BH % nn else 0) for i in range(nn)]
        t = sum(t_wave(W) for W in waves)
        if math.isfinite(t):
            return waves, t < t_ph, cache[waves[0]][1]
        n += 1
    return [], False, None


def _scan_nv(grid, BH, Vt, force_serial=False):
    """distribute_scan (chunk_gdn_phased_program_factory.cpp:149-170): v-blocks per head of the phased scan."""
    gx, gy = grid
    for cand in range(1 if force_serial else Vt, 0, -1):
        if Vt % cand or cand > gx:
            continue
        if BH <= (gx // cand) * gy:
            return cand
    return 1


def _cgdn_dims(rec):
    q, v, beta = _t(rec, "q"), _t(rec, "v"), _t(rec, "beta")
    qs, vs = _shape(q), _shape(v)
    flat_v = len(vs) == 3
    flat_qk = len(qs) == 3
    HV = _shape(beta)[2] if flat_v else vs[2]
    V = vs[2] // HV if flat_v else vs[3]
    nkh = _val(rec, "num_key_heads")
    if flat_qk:
        H = int(nkh) if isinstance(nkh, int) else qs[2] // V
        K = qs[2] // H
    else:
        H, K = qs[2], qs[3]
    B, T = qs[0], qs[1]
    C = int(_val(rec, "chunk_size", 64))
    pad = (C - T % C) % C
    return dict(
        B=B, T=T, H=H, K=K, HV=HV, V=V, C=C, pad=pad, NC=(T + pad) // C, BH=B * HV, flat_v=flat_v, flat_qk=flat_qk
    )


def _key_chunk_gdn(rec):
    # Wrapper chunk_gated_delta_rule.cpp: no program_config -> plan_fused_waves(grid, BH, NC, Vt) picks Fused when it
    # fits and pays (or phased does not fit BH <= cores), else Phased (:318-327). Phased = two prims
    # (ChunkGdnPrep + ChunkGdnScan, device/chunk_gdn_phased.hpp:82,153); Fused/Mono = ChunkGdnDeviceOperation
    # (device/chunk_gdn_device_operation.cpp:57-63).
    d = _cgdn_dims(rec)
    C, BH, NC, Vt = d["C"], d["BH"], d["NC"], d["V"] // TILE
    qk_norm = d["flat_qk"] and C == 32  # :217
    cfg = _cfg(rec)
    kind = (cfg or {}).get("kind")
    waves = None
    if kind == "ChunkGdnMonoProgramConfig":
        fac = "ChunkGdnMonoProgramFactory"
    elif kind == "ChunkGdnPhasedProgramConfig":
        fac = "ChunkGdnPrep+ChunkGdnScan"
    elif kind == "ChunkGdnFusedProgramConfig":
        fac = "ChunkGdnFusedProgramFactory"
    else:
        waves, pays, _c = _plan_fused_waves(TARGET_GRID[0], TARGET_GRID[1], BH, NC, Vt)
        fits = BH <= TARGET_GRID[0] * TARGET_GRID[1]
        fac = "ChunkGdnFusedProgramFactory" if (waves and (pays or not fits)) else "ChunkGdnPrep+ChunkGdnScan"
    # WY inverse: AUTO -> SFPU solve only on Blackhole with C==32 (device/chunk_gdn_compute_config.hpp:56-71) ->
    # GDN_TINV_SFPU define (:85-94). On Quasar AUTO resolves to HORNER (modelled here).
    wy = str(_val(rec, "wy_inverse", "AUTO")).split(".")[-1]
    tinv = "SFPU" if wy == "FORWARD_SUBSTITUTION" else "HORNER"
    key = [
        fac + ("@8x4" if cfg is None else ""),
        ("Ct", C // TILE),
        ("qk_flat", d["flat_qk"]),
        ("v_flat", d["flat_v"]),
        ("qk_norm", qk_norm),
        ("tinv", tinv),
    ]
    if fac == "ChunkGdnPrep+ChunkGdnScan":
        use_mcast = bool(_cfg_field(rec, "use_mcast", True))
        serial = bool(_cfg_field(rec, "scan_serial", False))
        nv = _scan_nv(TARGET_GRID, BH, Vt, serial)
        # chunk_gdn_phased_program_factory.cpp:440 do_mcast = use_mcast && NV > 1 -> GDN_MCAST_SENDER/RECEIVER (:532,:543)
        key.append(("scan_mcast@8x4", use_mcast and nv > 1))
    elif fac == "ChunkGdnFusedProgramFactory":
        # chunk_gdn_fused_program_factory.cpp:301-313 UNICAST/POSTED writer CT; :371-377 GDN_HANDOFF_CHECKS/FAULT
        key.append(("unicast", bool(_cfg_field(rec, "unicast", True))))
        key.append(("posted", bool(_cfg_field(rec, "posted", False))))
        key.append(("handoff_checks", bool(_cfg_field(rec, "handoff_checks", False))))
    # Host-side launches the composite adds around the device op(s) (other ops' factories).
    host = []
    q = _t(rec, "q")
    if not d["flat_qk"]:
        host.append("permute_qk")
        if d["HV"] // max(d["H"], 1) > 1:
            host.append("repeat_interleave")
    if not d["flat_v"]:
        host.append("permute_v")
    if any(_dt(_t(rec, n)) not in ("BFLOAT16", None) for n in ("q", "k", "v")):
        host.append("typecast_qkv")
    if any(_dt(_t(rec, n)) not in ("BFLOAT16", "FLOAT32", None) for n in ("g", "beta")):
        host.append("typecast_gates")
    if not qk_norm:
        host.append("q_scale_mul")
    if d["pad"]:
        host.append("pad_concat+slice")
    if not all(_present(rec, n) for n in ("eye", "tril", "ones", "masks")):
        host.append("const_tiles_from_host")
    if not _present(rec, "initial_state"):
        host.append("zeros_state")
    elif _dt(_t(rec, "initial_state")) != "FLOAT32":
        host.append("typecast_state")
    if not bool(_val(rec, "output_head_major", False)):
        host.append("out_to_rm_permute")
    del q
    key.append(("host_ops", tuple(host)))
    return tuple(key)


def _shrink_chunk_gdn(rec, out):
    d = _cgdn_dims(rec)
    k0 = _key_chunk_gdn(rec)
    best = None
    for V in sorted({d["V"], 2 * TILE, TILE}):
        if V > d["V"]:
            continue
        K = V if (d["flat_qk"] and not _present(rec, "num_key_heads")) or d["K"] == d["V"] else d["K"]
        for HV in range(1, d["HV"] + 1):
            for H in (1, 2, 4):
                if H > d["H"] or HV % H:
                    continue
                for NC in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
                    if NC > d["NC"]:
                        break
                    T = NC * d["C"] - (min(d["pad"], d["C"] - 1) if d["pad"] else 0)  # keep a partial last chunk
                    c = copy.deepcopy(out)
                    _cgdn_reshape(c, d, H, HV, T, K, V)
                    if _key_chunk_gdn(c) == k0:
                        cost = (_cgdn_cores(c), HV * T * V)
                        if best is None or cost < best[0]:
                            best = (cost, c, H, HV, T, K, V)
    if best is None:
        _note(out, "shrink: no smaller (H, HV, T, V) keeps the key on 8x4; unchanged")
        return
    out.clear()
    out.update(best[1])
    _note(
        out,
        "shrink: H %d->%d, HV %d->%d, T %d->%d, K/V %d/%d->%d/%d (~%d cores on 8x4)"
        % (d["H"], best[2], d["HV"], best[3], d["T"], best[4], d["K"], d["V"], best[5], best[6], best[0][0]),
    )


def _cgdn_reshape(c, d, H, HV, T, K, V):
    B = 1
    for n in ("q", "k"):
        t = _t(c, n)
        t["shape"] = [B, T, H * K] if d["flat_qk"] else [B, T, H, K]
    v = _t(c, "v")
    v["shape"] = [B, T, HV * V] if d["flat_v"] else [B, T, HV, V]
    for n in ("g", "beta"):
        t = _t(c, n)
        if t:
            t["shape"] = [B, T, HV]
    s = _t(c, "initial_state")
    if s:
        s["shape"] = [B, HV, K, V] if len(s["shape"]) == 4 else [B * HV, K, V]
    if _present(c, "num_key_heads"):
        _set(c, "num_key_heads", _lit(H))


def _cgdn_cores(rec):
    d = _cgdn_dims(rec)
    BH, NC, Vt = d["BH"], d["NC"], d["V"] // TILE
    k = _key_chunk_gdn(rec)
    if k[0].startswith("ChunkGdnFused"):
        c = _choose_fused(TARGET_GRID[0], TARGET_GRID[1], BH, NC, Vt)
        return c["cores"] if c["have"] else 99
    if k[0].startswith("ChunkGdnMono"):
        return BH
    prep = min(BH * NC, TARGET_GRID[0] * TARGET_GRID[1])
    return max(prep, BH * _scan_nv(TARGET_GRID, BH, Vt))


# --------------------------------------------------------------------------------------------
# indexer_score_dsa / indexer_score_msa (experimental/indexer_score) -- classic IndexerScoreProgramFactory
# --------------------------------------------------------------------------------------------
def _largest_div_leq(n, cap):
    best = 1
    for d in range(2, min(cap, n) + 1):
        if n % d == 0:
            best = d
    return best


def _idx_params(rec):
    msa = _base(rec["op"]).endswith("indexer_score_msa")
    q, k = _t(rec, "q"), _t(rec, "k")
    Hi, Sq, D = _shape(q)[1], _shape(q)[2], _shape(q)[3]
    T = _shape(k)[2]
    qc = int(_cfg_field(rec, "q_chunk_size", 32))
    kc = int(_cfg_field(rec, "k_chunk_size", 32))
    hg = int(_cfg_field(rec, "head_group_size", 1))
    G = int(_val(rec, "num_groups", 1)) if msa else 1
    bs = int(_val(rec, "block_size", 0) or 0) if msa else 0
    ratio = 1 if msa else int(_val(rec, "key_compression_ratio", 1) or 1)
    return dict(
        msa=msa,
        Hi=Hi,
        Sq=Sq,
        D=D,
        T=T,
        QC=qc // TILE,
        KC=kc // TILE,
        HB=Hi if hg == 0 else hg,
        G=G,
        bs=bs,
        ratio=ratio,
        q_dt=_dt(q),
        k_dt=_dt(k),
    )


def _idx_block_cyclic(rec, p, mesh):
    """launch_indexer_score (indexer_score_device_operation.cpp:1043-1105): block_cyclic iff sp > 1 or key split > 1."""
    ax = _val(rec, "block_cyclic_sp_axis")
    if not isinstance(ax, int) or not _present(rec, "block_cyclic_chunk_local"):
        return False
    sp = mesh[ax] if ax < len(mesh) else 1
    tp = max(1, (mesh[0] * mesh[1]) // max(sp, 1)) if len(mesh) == 2 else 1
    split = tp if bool(_val(rec, "block_cyclic_cache_tp_sharded", False)) else 1
    return sp > 1 or split > 1


def _idx_schedule(p, grid=TARGET_GRID):
    gx, gy = grid
    Sqt, Tt = p["Sq"] // TILE, p["T"] // TILE
    groups = max(1, Sqt // p["QC"])
    bands = (Tt + p["KC"] - 1) // p["KC"]
    group_rows = _largest_div_leq(groups, gy)
    cols = min(bands, gx)
    fill = gy // group_rows
    deep = bands // cols
    blocks = max(1, min(fill, deep))
    return group_rows, cols, blocks


def _key_indexer(rec):
    # select_program_factory (indexer_score_device_operation.cpp:422-428): no fused ring -> IndexerScoreProgramFactory.
    # indexer_score_program_factory.cpp: k/q mcast (:142-143, reader if constexpr), fuse_single / fused_stream_k
    # (:164-166), stream_heads = HB < Hi (:186), qk_col_batch > 1 (host_common.hpp:46-57, compute :683),
    # apply_relu (DSA) / synthesize_gate (MSA) CTs (:273,:336), block_pool (:80-81), block_cyclic (:277-292,
    # common.hpp:146-160). Blackhole-only validate (:540) on mainline AND on the Quasar copy.
    p = _idx_params(rec)
    mesh = _mesh(rec)
    plane_heads = p["Hi"] // max(p["G"], 1)
    basis = plane_heads if p["G"] > 1 else p["HB"]
    stream_heads = p["HB"] < p["Hi"]
    cap = basis if p["QC"] == 1 else TILE
    batch_heads = min(basis, cap)
    col_batch = p["KC"] if (p["KC"] >= 2 and batch_heads == basis and not stream_heads) else 1
    gr, cols, _blk = _idx_schedule(p)
    k_mcast, q_mcast = gr > 1, cols > 1
    q_bfp8 = p["q_dt"] == "BFLOAT8_B"
    fuse_single = plane_heads == 1 and p["msa"] and not q_bfp8  # apply_relu == !msa
    fused_stream_k = fuse_single and not k_mcast and not q_mcast
    key = [
        "IndexerScoreProgramFactory",
        ("flavour", "MSA" if p["msa"] else "DSA"),
        ("G>1", p["G"] > 1),
        ("block_pool", p["bs"] > 0),
    ]
    if p["bs"] > 0:
        # experimental/quasar/indexer_score/device/kernels/compute_indexer_score_metal2.cpp: if constexpr (blocks_per_unit <= 8)
        key.append(("bpu<=8", (p["KC"] // (p["bs"] // TILE)) <= 8))
    key += [
        ("fuse_single", fuse_single),
        ("fused_stream_k", fused_stream_k),
        ("stream_heads", stream_heads),
        ("qk_col_batch>1", col_batch > 1),
        ("k_mcast@8x4", k_mcast),
        ("q_mcast@8x4", q_mcast),
        ("block_cyclic", _idx_block_cyclic(rec, p, mesh)),
    ]
    return tuple(key)


def _idx_cores(p):
    gr, cols, blk = _idx_schedule(p)
    return gr * blk * cols


def _shrink_indexer(rec, out):
    k0 = _key_indexer(rec)
    p0 = _idx_params(rec)
    mesh0 = _mesh(rec)
    bc = _idx_block_cyclic(rec, p0, mesh0)
    has_cfg = _cfg(rec) is not None
    # mesh: block-cyclic needs sp > 1 on the SP axis (a 2-device mesh); everything else is single-device.
    if bc:
        ax = int(_val(rec, "block_cyclic_sp_axis"))
        mesh_new = [1, 1]
        mesh_new[ax] = 2
    else:
        mesh_new = [1, 1]
    # program-config candidates (only when the record passes one; the default is q=k=32, head_group=1)
    kc_cands, qc_cands, bs_cands = [p0["KC"]], [p0["QC"]], [p0["bs"]]
    if has_cfg:
        if p0["bs"]:
            bpu = p0["KC"] // (p0["bs"] // TILE)
            kc_cands, bs_cands = [bpu, p0["KC"]], [TILE, p0["bs"]]
        else:
            kc_cands = [1, 2, p0["KC"]]
        qc_cands = [1, p0["QC"]]
    hi_cands = sorted({h for h in (1, 2, 4, 8, 16, 32, p0["Hi"]) if h <= p0["Hi"]})
    best = None
    for kc in kc_cands:
        for bs in bs_cands:
            if bs and (kc * TILE) % bs:
                continue
            for qc in qc_cands:
                for Hi in hi_cands:
                    if Hi % p0["G"] or (p0["HB"] != p0["Hi"] and Hi % p0["HB"]):
                        continue
                    HB = Hi if p0["HB"] == p0["Hi"] else p0["HB"]
                    for gq in (1, 2, 3, 4, 5, 6, 8):
                        Sq = gq * qc * TILE
                        if Sq > p0["Sq"] and gq > 1:
                            break
                        for nb in (1, 2, 3, 4, 6, 8, 16):
                            T = nb * kc * TILE
                            if bc:
                                cl = Sq // p0["ratio"]  # chunk_local == Sq (tp = 1 on the shrunk mesh)
                                if cl % TILE or T % (2 * cl):
                                    continue
                            if T * p0["ratio"] < Sq or (bs and T % bs):
                                continue
                            c = _idx_apply(out, p0, Hi, HB, Sq, T, qc, kc, bs, mesh_new, has_cfg, bc)
                            if _key_indexer(c) != k0:
                                continue
                            pc = _idx_params(c)
                            cost = (_idx_cores(pc), Hi * Sq + T, -kc)
                            if best is None or cost < best[0]:
                                best = (cost, c)
    if best is None:
        _note(out, "shrink: no smaller shape keeps the key; unchanged")
        return
    out.clear()
    out.update(best[1])
    p = _idx_params(out)
    _note(
        out,
        "shrink: Hi %d->%d Sq %d->%d T %d->%d q/k_chunk %d/%d block %d mesh %s -> %d core(s) on 8x4"
        % (
            p0["Hi"],
            p["Hi"],
            p0["Sq"],
            p["Sq"],
            p0["T"],
            p["T"],
            p["QC"] * TILE,
            p["KC"] * TILE,
            p["bs"],
            _mesh(out),
            best[0][0],
        ),
    )


def _idx_apply(out, p0, Hi, HB, Sq, T, qc, kc, bs, mesh_new, has_cfg, bc):
    c = copy.deepcopy(out)
    q, k = _t(c, "q"), _t(c, "k")
    q["shape"] = [1, Hi, Sq, p0["D"]]
    k["shape"] = [k["shape"][0], 1, T, p0["D"]]
    w = _t(c, "weights")
    if w:
        w["shape"] = [1, 1, Sq, Hi]
    if has_cfg:
        f = _cfg(c)["fields"]
        f["q_chunk_size"] = qc * TILE
        f["k_chunk_size"] = kc * TILE
        f["head_group_size"] = 0 if HB == Hi and int(_cfg_field(out, "head_group_size", 1)) == 0 else HB
    if p0["msa"] and p0["bs"]:
        _set(c, "block_size", _lit(bs))
    c.setdefault("mesh", {})["shape"] = list(mesh_new)
    if bc:
        _set(c, "block_cyclic_chunk_local", _lit(Sq))
    # runtime-only values: keep them legal for the new shapes
    cs = _get(c, "chunk_start_idx")
    if isinstance(cs, dict) and cs.get("k") == "expr":
        _drop(c, "chunk_start_idx")
    elif _present(c, "chunk_start_idx"):
        old = int(_val(c, "chunk_start_idx"))
        _set(c, "chunk_start_idx", _lit(0 if old == 0 else max(0, T * p0["ratio"] - Sq)))
    if _present(c, "kv_len") and not _has_expr(_get(c, "kv_len")):
        _set(c, "kv_len", _lit(T))
    return c


# --------------------------------------------------------------------------------------------
# ring_indexer_score_dsa -> kernel_keys/ccl.py
# --------------------------------------------------------------------------------------------
_CCL = None


def _ccl():
    global _CCL
    if _CCL is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ccl.py")
        spec = importlib.util.spec_from_file_location("_kk_ccl_for_linear_attn", path)
        _CCL = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_CCL)
    return _CCL


def _ring_rec(rec):
    r = copy.deepcopy(rec)
    r["op"] = "ttnn.experimental.ring_indexer_score_dsa"
    return r


# --------------------------------------------------------------------------------------------
# dispatch
# --------------------------------------------------------------------------------------------
_KEYS = {
    "affine_exclusive_scan": (_key_affine_exclusive_scan, _shrink_affine_exclusive_scan),
    "chain_affine_transforms": (_key_chain_affine_transforms, _shrink_chain_affine_transforms),
    "prepare_chunk_recurrence": (_key_prepare_chunk_recurrence, _shrink_prepare_chunk_recurrence),
    "qkv_causal_conv1d_silu": (_key_qkv_conv, _shrink_qkv_conv),
    "qkv_causal_conv1d_silu_with_carry": (_key_qkv_conv, _shrink_qkv_conv),
    "recurrent_chunk_scan": (_key_recurrent_chunk_scan, _shrink_recurrent_chunk_scan),
    "summarize_chunk_recurrence": (_key_recurrent_chunk_scan, _shrink_recurrent_chunk_scan),
    "sigmoid_gated_rms_norm": (_key_sigmoid_gated_rms_norm, _shrink_sigmoid_gated_rms_norm),
    "gdn_decode_step": (_key_gdn_decode_step, _shrink_gdn_decode_step),
    "chunk_gated_delta_rule": (_key_chunk_gdn, _shrink_chunk_gdn),
    "fused_recurrent_gated_delta_rule": (_key_fused_recurrent, _shrink_fused_recurrent),
    "indexer_score_dsa": (_key_indexer, _shrink_indexer),
    "indexer_score_msa": (_key_indexer, _shrink_indexer),
}


def _fns(op):
    return _KEYS.get(op.rsplit(".", 1)[-1]) if op in _OPS_POS else None


def kernel_key(record) -> tuple:
    op = record.get("op")
    if op in _RING_INDEXER:
        return _ccl().kernel_key(_ring_rec(record))
    f = _fns(op)
    if f is None:
        return ("UNKNOWN_OP", op)
    if _expr_blocks_key(record):
        return (UNRESOLVED, op)
    try:
        return f[0](record)
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as e:
        return (UNRESOLVED, op, "key-error: %s" % e.__class__.__name__)


def shrink(record) -> dict:
    op = record.get("op")
    if op in _RING_INDEXER:
        s = _ccl().shrink(_ring_rec(record))
        s["op"] = op
        return s
    out = copy.deepcopy(record)
    k0 = kernel_key(record)
    changed = _bfp_to_bf16(out)
    if changed:
        _note(out, "dtype: %s -> BFLOAT16 (no MX format accepted by this op's validate)" % sorted(set(changed)))
    if k0[0] in (UNRESOLVED, "UNKNOWN_OP"):
        _note(out, "shrink: key %s; shapes unchanged" % k0[0])
        return out
    f = _fns(op)
    key_from = copy.deepcopy(out)
    try:
        f[1](key_from, out)
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as e:
        out = copy.deepcopy(key_from)
        _note(out, "shrink failed (%s); shapes unchanged" % e.__class__.__name__)
    keeps_mesh = record.get("multi_device") or _base(op).endswith("chain_affine_transforms")
    if (
        not any(x in op for x in ("indexer_score", "qkv_causal_conv1d_silu"))
        and not keeps_mesh
        and _mesh(out) != [1, 1]
    ):
        # single-device record: per-device programs, run on one chip. (The KDA chronology ops bind sp_rank / sp_size
        # from the mesh as reader compile-time args, kda_factory_utils.hpp chronology_workload; records whose model
        # path has SP > 1 are multi-device and keep 2 SP ranks, see _shrink_sp_mesh. chain_affine_transforms always
        # keeps its P ranks: validate needs transforms.shape[0] == the SP extent.)
        _note(out, "mesh %s -> [1, 1] (single-device op; per-device shapes kept)" % _mesh(out))
        out.setdefault("mesh", {})["shape"] = [1, 1]
    if out.get("outs"):
        out["outs"] = []
        _note(out, "outs cleared (shapes changed)")
    k1 = kernel_key(out)
    if changed and k1 != k0:
        out["key_changed_by_dtype"] = True
        _note(out, "bfp-only path unreachable on Quasar: key %s -> %s" % (k0, k1))
    elif k1 != k0:
        _note(out, "WARNING: shrink changed key %s -> %s" % (k0, k1))
    return out


# --------------------------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------------------------
if __name__ == "__main__":
    import json
    import glob

    DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
    F32, BF = "FLOAT32", "BFLOAT16"

    def T_(shape, dt=BF, layout="TILE"):
        return _tensor(shape, dt, layout, DRAM)

    def R(op, args, kwargs=None, mesh=(1, 1)):
        return {"op": op, "args": args, "kwargs": kwargs or {}, "mesh": {"shape": list(mesh)}, "outs": [], "notes": ""}

    def cfg(kind, **f):
        return {"k": "cfg", "kind": kind, "fields": f}

    def check(recs, collapse=None, distinct=None):
        keys = []
        for r in recs:
            k = kernel_key(r)
            s = shrink(r)
            ks = kernel_key(s)
            assert ks == k or s.get("key_changed_by_dtype"), (r["op"], k, ks, s.get("notes"))
            assert k[0] != UNRESOLVED, (r["op"], k)
            keys.append(k)
        if collapse:
            for grp in collapse:
                assert len({keys[i] for i in grp}) == 1, [keys[i] for i in grp]
        if distinct:
            for a, b in distinct:
                assert keys[a] != keys[b], (keys[a], keys[b])
        return keys

    # ---------------- indexer_score_msa (minimax_m3) ----------------
    MSA = "ttnn.experimental.indexer_score_msa"
    pc = cfg("IndexerScoreProgramConfig", q_chunk_size=64, k_chunk_size=1024, head_group_size=0)

    def msa(sq, t, mesh=(8, 4), bc=False, tp=False, G=1, Hi=1, bs=128, cs=0):
        kw = {
            "num_groups": _lit(G),
            "chunk_start_idx": _lit(cs),
            "scale": _lit(0.088),
            "block_size": _lit(bs),
            "program_config": pc,
            "seq_shard_axes": _lit([0]),
        }
        if bc:
            kw.update(block_cyclic_sp_axis=_lit(0), block_cyclic_chunk_local=_lit(sq), kv_len=_lit(t))
        if tp:
            kw["block_cyclic_cache_tp_sharded"] = _lit(True)
        return R(MSA, [T_([1, Hi, sq, 128]), T_([1, 1, t, 128])], kw, mesh)

    msa_recs = [
        msa(640, 5120),
        msa(1280, 10240),
        msa(256, 2048),
        msa(640, 10240, bc=True, cs=5120),
        msa(640, 20480, bc=True, cs=5120),
        msa(640, 10240, bc=True, tp=True, cs=5120),
        msa(128, 3072, bc=True),
        msa(640, 5120, mesh=(1, 1)),
        msa(640, 5120, G=4, Hi=8),
    ]
    k = check(msa_recs, collapse=[(0, 1, 2, 7), (3, 4, 5, 6)], distinct=[(0, 3), (0, 8)])
    s = shrink(msa_recs[0])
    assert _mesh(s) == [1, 1] and _idx_cores(_idx_params(s)) == 4, s["notes"]  # k+q mcast both on -> 2x2
    s = shrink(msa_recs[3])
    assert _mesh(s) == [2, 1], s["notes"]

    # ---------------- indexer_score_dsa (glm53_flash) ----------------
    DSA = "ttnn.experimental.indexer_score_dsa"
    ckc = cfg("compute_kernel_config", math_fidelity="HiFi4", fp32_dest_acc_en=False)

    def dsa(sq, t, hi=32, bfp=False, cfgd=None):
        kw = {
            "key_compression_ratio": _lit(4),
            "compute_kernel_config": ckc,
            "chunk_start_idx": {"k": "expr", "v": "t - C"},
        }
        if cfgd:
            kw["program_config"] = cfgd
        return R(
            DSA, [T_([1, hi, sq, 128], "BFLOAT8_B" if bfp else BF), T_([1, 1, t, 128]), T_([1, 1, sq, hi])], kw, (8, 4)
        )

    dsa_recs = [
        dsa(64, 8192),
        dsa(64, 16384),
        dsa(256, 32768),
        dsa(256, 8192),
        dsa(64, 8192, bfp=True),
        dsa(64, 8192, hi=1),
        dsa(32, 8192),
    ]
    check(dsa_recs, collapse=[(0, 1, 2, 3, 4)], distinct=[(0, 5), (0, 6)])
    s = shrink(dsa_recs[4])
    assert all(_dt(_t(s, n)) == BF for n in ("q", "k")), s

    # ---------------- chunk_gated_delta_rule (qwen36) ----------------
    CG = "ttnn.transformer.chunk_gated_delta_rule"

    def cg(t, hv, h=4, out_hm=True, consts=True, state=True, flat=True, cfgd=None):
        args = [
            T_([1, t, h * 128]) if flat else T_([1, t, h, 128]),
            T_([1, t, h * 128]) if flat else T_([1, t, h, 128]),
            T_([1, t, hv * 128]) if flat else T_([1, t, hv, 128]),
            T_([1, t, hv], F32),
            T_([1, t, hv], F32),
        ]
        kw = {
            "scale": _lit(0.088),
            "output_final_state": _lit(True),
            "chunk_size": _lit(32),
            "output_head_major": _lit(out_hm),
            "program_config": _lit(None),
        }
        if state:
            kw["initial_state"] = T_([1, hv, 128, 128], F32)
        if consts:
            kw.update(
                eye=T_([1, 1, 32, 32], F32),
                tril=T_([1, 1, 32, 32], F32),
                ones=T_([1, 1, 32, 32], F32),
                masks=T_([1, 1, 32, 96], F32),
            )
        if cfgd:
            kw["program_config"] = cfgd
        return R(CG, args, kw, (1, 4))

    cg_recs = [
        cg(2048, 12),
        cg(128, 12),
        cg(1024, 12),
        cg(2048, 8),
        cg(128, 8),
        cg(512, 8),
        cg(100, 8),
        cg(2048, 12, flat=False, out_hm=False),
        cg(2048, 12, cfgd=cfg("ChunkGdnPhasedProgramConfig")),
    ]
    keys = check(cg_recs)
    print("chunk_gdn keys:")
    for r, kk in zip(cg_recs, keys):
        print("  T=%-5d HV=%-3d" % (_shape(_t(r, "q"))[1], _shape(_t(r, "beta"))[2]), kk[0], kk[-1][1][:3])

    # ---------------- fused_recurrent_gated_delta_rule (qwen36) ----------------
    FR = "ttnn.transformer.fused_recurrent_gated_delta_rule"

    def fr(b, t, h, state=True, per_tok=False, ring=False, dt=F32, mesh=(1, 1)):
        args = [
            T_([b, t, h, 128], dt),
            T_([b, t, h, 128], dt),
            T_([b, t, h, 128], dt),
            T_([b, t, h], F32),
            T_([b, t, h], F32),
        ]
        kw = {"scale": _lit(0.088), "output_per_token_state": _lit(per_tok)}
        if state:
            kw["initial_state"] = T_([b * h * (t if per_tok else 1), 128, 128], F32)
        if ring:
            kw["initial_state_block_idx"] = T_([b * h], "UINT32", "ROW_MAJOR")
        return R(FR, args, kw, mesh)

    fr_recs = [
        fr(1, 1, 32),
        fr(1, 1, 32, state=False),
        fr(1, 4, 32, per_tok=True),
        fr(3, 4, 32, per_tok=True),
        fr(8, 4, 8, per_tok=True),
        fr(1, 12, 12, per_tok=True),
        fr(1, 4, 12, per_tok=True, ring=True, mesh=(1, 4)),
        fr(1, 1, 32, dt=BF),
    ]
    check(fr_recs, collapse=[(2, 3, 4, 5)], distinct=[(0, 1), (0, 2), (2, 6), (0, 7)])

    # ---------------- gdn_decode_step (qwen36) ----------------
    GD = "ttnn.experimental.gdn.gdn_decode_step"

    def gd(b, fast=True, fp32=True, paged=True, pool2=False):
        kw = {
            "fast_mode": _lit(fast),
            "fp32_state": _lit(fp32),
            "conv_hist": T_([48, 3, 4096]),
            "conv_taps": T_([4, 4096]),
        }
        if paged:
            kw["state_page_idx"] = T_([b], "INT32", "ROW_MAJOR")
        if pool2:
            kw["state_pool2"] = T_([96, 128, 128], F32)
        args = [
            T_([1, b, 4120], BF),
            T_([1, b, 12]),
            T_([1, b, 12]),
            T_([12, 128, 128], F32),
            T_([128]),
            _lit(12),
            _lit(4),
            _lit(128),
            _lit(128),
        ]
        return R(GD, args, kw, (1, 4))

    gd_recs = [gd(1), gd(2), gd(8), gd(4, fast=False), gd(1, paged=False), gd(1, pool2=True), gd(32)]
    check(gd_recs, collapse=[(0, 1, 2, 6)], distinct=[(0, 3), (0, 4), (0, 5)])
    assert kernel_key(gd(1, fast=False, fp32=True)) == kernel_key(
        gd(1, fast=False, fp32=False)
    )  # fp32_state needs fast

    # ---------------- qkv_causal_conv1d_silu (qwen36 / glm53) ----------------
    QC_ = "ttnn.experimental.kda.qkv_causal_conv1d_silu"
    QW = "ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry"

    def qkv(t, w, qw, kw_, vw, rm=False, chunk=512, op=QC_, mesh=(1, 4), pcn=None, end=False):
        args = (
            [T_([1, t, w], BF, "ROW_MAJOR" if rm else "TILE"), T_([1, 3, w], BF, "ROW_MAJOR")]
            + [T_([1, 1, w]) for _ in range(4)]
            + [_lit(qw), _lit(kw_), _lit(vw)]
        )
        kw = {
            "program_config": cfg("QkvCausalConv1dSiluProgramConfig", channel_chunk_size=chunk),
            "actual_start": T_([1], "UINT32", "ROW_MAJOR"),
        }
        if op == QC_:
            kw["predecessor_carry"] = T_([1, 3, w], BF, "ROW_MAJOR")
        else:
            kw["exchange_buffer"] = T_([1, 8, w], BF, "ROW_MAJOR")
            kw["exchange_semaphores"] = _lit("global_semaphores")
        if pcn:
            kw["page_channels"] = _lit(pcn)
            args[1] = T_([1, w // pcn, 3 * pcn], BF, "ROW_MAJOR")
        if end:
            kw["actual_end"] = T_([1], "UINT32", "ROW_MAJOR")
        return R(op, args, kw, mesh)

    qkv_recs = [
        qkv(2048, 2560, 512, 512, 1536),
        qkv(2048, 2048, 512, 512, 1024),
        qkv(8192, 768, 256, 256, 256, chunk=256),
        qkv(2048, 768, 256, 256, 256, rm=True, chunk=256),
        qkv(256, 6144, 2048, 2048, 2048, op=QW, mesh=(8, 4)),
        qkv(256, 6144, 2048, 2048, 2048, op=QW, mesh=(8, 4), pcn=128, end=True),
        qkv(256, 6144, 2048, 2048, 2048, op=QW, mesh=(1, 4)),
    ]
    check(qkv_recs, collapse=[(0, 1, 2)], distinct=[(0, 3), (0, 4), (4, 5), (4, 6)])
    s = shrink(qkv_recs[4])
    assert _mesh(s) == [2, 1] and _shape(_t(s, "input")) == [1, 32, 96], (s["mesh"], s["notes"])
    # merge.py puts the SP axis on mesh dim 1 (mesh [8,4] axis 0 -> [4,8] axis 1): the shrunk mesh follows it
    qn = qkv(256, 8336, 2048, 2048, 2048, op=QW, mesh=(4, 8), end=True)
    qn["kwargs"]["sequence_parallel_axis"] = _lit(1)
    s = shrink(qn)
    assert kernel_key(qn) == kernel_key(qkv_recs[4])[:4] + (("actual_end", True),) + kernel_key(qkv_recs[4])[5:]
    assert _mesh(s) == [1, 2] and kernel_key(s) == kernel_key(qn), (s["mesh"], s["notes"])

    # ---------------- KDA chain (glm53) ----------------
    K_ = "ttnn.experimental.kda."
    rs = T_([1], "UINT32", "ROW_MAJOR")
    kda_recs = [
        R(
            K_ + "sigmoid_gated_rms_norm",
            [T_([2, 2048, 128], F32), T_([1, 2048, 256]), T_([128]), _lit(2)],
            {"epsilon": _lit(1e-5), "output_dtype": {"k": "dtype", "v": BF}},
        ),
        R(K_ + "sigmoid_gated_rms_norm", [T_([16, 32, 128], F32), T_([1, 32, 2048]), T_([128]), _lit(16)]),
        R(K_ + "sigmoid_gated_rms_norm", [T_([2, 8192, 128], BF), T_([1, 8192, 256]), T_([128]), _lit(2)]),
        R(
            K_ + "prepare_chunk_recurrence",
            [
                T_([1, 2048, 256]),
                T_([1, 2048, 256]),
                T_([1, 2048, 256]),
                T_([1, 2048, 256], F32),
                T_([1, 2048, 2]),
                _lit(2),
            ],
            {"actual_start": rs},
        ),
        R(
            K_ + "prepare_chunk_recurrence",
            [
                T_([1, 8192, 256]),
                T_([1, 8192, 256]),
                T_([1, 8192, 256]),
                T_([1, 8192, 256], F32),
                T_([1, 8192, 2]),
                _lit(2),
            ],
            {"actual_start": rs},
        ),
        R(
            K_ + "prepare_chunk_recurrence",
            [
                T_([1, 2048, 256]),
                T_([1, 2048, 256]),
                T_([1, 2048, 256]),
                T_([1, 2048, 256], F32),
                T_([1, 2048, 2]),
                _lit(2),
            ],
            {"actual_start": rs, "actual_end": rs},
        ),
        R(
            K_ + "affine_exclusive_scan",
            [T_([2, 16, 128, 256], F32), T_([16, 128, 128], F32), _lit(1)],
            {"actual_start": rs, "local_rows": _lit(32), "tail_entry_states": T_([16, 128, 128], F32)},
            (8, 4),
        ),
        R(
            K_ + "affine_exclusive_scan",
            [T_([1, 2, 128, 256], F32), T_([2, 128, 128], F32), _lit(1)],
            {"actual_start": rs, "local_rows": _lit(64)},
        ),
        R(
            K_ + "chain_affine_transforms",
            [T_([8, 16, 128, 256], F32), T_([16, 128, 128], F32)],
            {"actual_start": rs, "local_rows": _lit(32)},
        ),
        R(
            K_ + "chain_affine_transforms",
            [T_([8, 32, 128, 256], F32), T_([32, 128, 128], F32)],
            {"actual_start": rs, "local_rows": _lit(32)},
        ),
        R(
            K_ + "chain_affine_transforms",
            [T_([8, 2, 128, 256], F32), T_([2, 128, 128], F32)],
            {"actual_start": rs, "local_rows": _lit(32)},
        ),
    ]
    rc_t = lambda bh, nc: [
        T_([bh, nc, 32, 128], F32),
        T_([bh, nc, 32, 128], F32),
        T_([bh, nc, 32, 128], F32),
        T_([bh, nc, 32, 32], F32),
        T_([bh, nc, 128, 32], F32),
        T_([bh, nc, 128, 1], F32),
        T_([bh, nc, 32, 32], F32),
    ]
    kda_recs += [
        R(
            K_ + "recurrent_chunk_scan",
            rc_t(2, 64) + [T_([2, 128, 128], F32)],
            {"actual_start": rs, "tail_entry_states": T_([2, 128, 128], F32)},
        ),
        R(
            K_ + "recurrent_chunk_scan",
            rc_t(2, 256) + [T_([2, 128, 128], F32)],
            {"actual_start": rs, "tail_entry_states": T_([2, 128, 128], F32)},
        ),
        R(
            K_ + "recurrent_chunk_scan",
            rc_t(32, 8) + [T_([32, 128, 128], F32)],
            {"actual_start": rs, "tail_entry_states": T_([32, 128, 128], F32)},
        ),
        R(K_ + "summarize_chunk_recurrence", rc_t(16, 1), {"actual_start": rs, "emit_outputs": _lit(True)}),
        R(
            K_ + "summarize_chunk_recurrence",
            rc_t(16, 1),
            {"actual_start": rs, "tail": _lit(True), "init": _lit(False)},
        ),
    ]
    check(
        kda_recs,
        collapse=[(0, 1), (3, 4), (8, 10), (11, 12)],
        distinct=[(0, 2), (3, 5), (6, 7), (8, 9), (11, 13), (11, 14), (14, 15)],
    )
    s = shrink(kda_recs[8])
    assert "1 -> " not in s["notes"] and _shape(_t(s, "initial_state")) == [1, 128, 64], s["notes"]
    assert _shape(_t(s, "transforms"))[0] == 2 and _mesh(s) == [2, 1], (s["mesh"], s["notes"])
    # glm53 SP chain after merge.py's mesh normalization ([8,4] SP axis 0 -> [4,8] SP axis 1), multi-device
    ch = R(
        K_ + "chain_affine_transforms",
        [T_([8, 16, 128, 256], BF), T_([16, 128, 128], F32)],
        {"actual_start": rs, "local_rows": _lit(32), "sequence_parallel_axis": _lit(1)},
        (4, 8),
    )
    ch["multi_device"] = True
    s = shrink(ch)
    assert _mesh(s) == [1, 2] and _shape(_t(s, "transforms")) == [2, 1, 128, 192], (s["mesh"], s["notes"])
    # multi-device chronology ops keep 2 ranks on the SP axis; the summary keeps K == V
    sm = R(
        K_ + "summarize_chunk_recurrence", rc_t(16, 1), {"actual_start": rs, "sequence_parallel_axis": _lit(1)}, (4, 8)
    )
    sm["multi_device"] = True
    s = shrink(sm)
    assert _mesh(s) == [1, 2] and kernel_key(s) == kernel_key(sm), (s["mesh"], s["notes"])
    assert _shape(_t(s, "kd"))[3] == _shape(_t(s, "v_beta"))[3] == _shape(_t(s, "final_decay"))[2], s["notes"]
    # glm53 ttKDA epilogue: gate = the fused projection, read from gate_column_offset (address-only CT arg)
    sg = R(
        K_ + "sigmoid_gated_rms_norm",
        [T_([16, 32, 128]), T_([1, 32, 8336]), T_([128]), _lit(16)],
        {"gate_column_offset": _lit(6272), "output_dtype": {"k": "dtype", "v": BF}},
    )
    s = shrink(sg)
    assert kernel_key(s) == kernel_key(kda_recs[2]), (kernel_key(s), kernel_key(kda_recs[2]))
    assert _val(s, "gate_column_offset") == 32 and _shape(_t(s, "gate")) == [1, 32, 160], s["notes"]

    # ---------------- unresolved + ring delegation ----------------
    u = R(
        K_ + "recurrent_chunk_scan",
        [{"k": "expr", "v": "prepare outputs"}, T_([2, 128, 128], F32)],
        {"groups_per_head": _lit(1)},
    )
    assert kernel_key(u)[0] == UNRESOLVED and shrink(u)["args"] == u["args"]
    ring = R(
        "ttnn.experimental.ring_indexer_score_dsa",
        [T_([1, 32, 64, 128]), T_([1, 1, 8192, 128]), T_([1, 1, 64, 32]), T_([1, 1, 1024, 128])],
        {"cluster_axis": _lit(0), "topology": _lit("Ring")},
        (8, 4),
    )
    ring["multi_device"] = True
    ring["ccl"] = {"cluster_axis": 0, "topology": "Ring", "num_links": 1, "ring_size": 8}
    assert kernel_key(ring)[0] == "RingIndexerScoreDsaMeshWorkloadFactory", kernel_key(ring)

    # ---------------- the real extracted records ----------------
    data = os.path.expanduser(os.environ.get("TIER1_OPS_DATA", "~/tier1_ops_json/_inventory"))
    n = bad = 0
    seen = {}
    for f in sorted(glob.glob(os.path.join(data, "extract", "*.json"))):
        for r in json.load(open(f))["records"]:
            if r["op"] not in OPS:
                continue
            n += 1
            k0 = kernel_key(r)
            s = shrink(r)
            k1 = kernel_key(s)
            ok = k1 == k0 or s.get("key_changed_by_dtype")
            bad += not ok
            seen.setdefault(r["op"], set()).add(k0)
            if not ok:
                print("MISMATCH", r["op"], k0, k1, s.get("notes"))
    print("extracted records: %d, mismatches: %d" % (n, bad))
    for op, ks in sorted(seen.items()):
        print("  %-55s %d key(s)" % (op, len(ks)))
        for kk in sorted(ks, key=str):
            print("      ", kk)
    assert bad == 0
    print("OK")
