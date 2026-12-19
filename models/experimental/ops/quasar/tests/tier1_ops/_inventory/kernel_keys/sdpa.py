# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kernel keys for the SDPA / attention-helper op family (static analysis, no ttnn import).

kernel_key(record) -> tuple: (predicted program factory, *code-path-deciding properties).
shrink(record)     -> dict : a NEW record, smallest shapes / grids that keep kernel_key unchanged.

Target device for every grid-dependent decision is the tt-sim Quasar default compute grid 8x4
(TARGET_GRID). The physical emulator has only 2 compute nodes; decisions that read the *device*
grid (not a program-config grid) can flip there -- each such key element is suffixed "@8x4".
See sdpa.md for the selection tables and C++ citations.
"""

import copy
import itertools
import math

TARGET_GRID = (8, 4)  # tt-sim default compute grid (x cols, y rows)
MAX_X, MAX_Y = 8, 4
TILE = 32
BFP = ("BFLOAT8_B", "BFLOAT4_B")
DTYPE_BYTES = {
    "BFLOAT16": 2,
    "FLOAT32": 4,
    "BFLOAT8_B": 1,
    "BFLOAT4_B": 1,
    "INT32": 4,
    "UINT32": 4,
    "UINT16": 2,
    "UINT8": 1,
}

# --------------------------------------------------------------------------------------------
# op name tables
# --------------------------------------------------------------------------------------------
_PFX = ("ttnn.transformer.", "ttnn.experimental.quasar.transformer.")
_SDPA_OPS = {
    "scaled_dot_product_attention": "sdpa",
    "chunked_scaled_dot_product_attention": "chunked",
    "flash_mla_prefill": "mla",
    "chunked_flash_mla_prefill": "chunked_mla",
}
_DECODE_OPS = {
    "scaled_dot_product_attention_decode": "decode",
    "paged_scaled_dot_product_attention_decode": "paged",
    "flash_multi_latent_attention_decode": "mla",
    "paged_flash_multi_latent_attention_decode": "paged_mla",
}
_OP_KIND = {}
for _p in _PFX:
    for _n, _v in _SDPA_OPS.items():
        _OP_KIND[_p + _n] = ("sdpa", _v)
    for _n, _v in _DECODE_OPS.items():
        _OP_KIND[_p + _n] = ("decode", _v)
    _OP_KIND[_p + "joint_scaled_dot_product_attention"] = ("joint", None)
_OP_KIND.update(
    {
        "ttnn.transformer.sparse_sdpa": ("sparse", None),
        "ttnn.transformer.sparse_sdpa_msa": ("sparse_msa", None),
        "ttnn.transformer.ring_joint_scaled_dot_product_attention": ("multidev", "RingJointSDPAProgramFactory"),
        "ttnn.transformer.exp_ring_joint_scaled_dot_product_attention": ("multidev", "ExpRingJointSDPAProgramFactory"),
        "ttnn.transformer.sparse_ring_sdpa": ("multidev", "SparseRingSDPAProgramFactory"),
        "ttnn.transformer.ring_distributed_scaled_dot_product_attention": (
            "multidev",
            "RingDistributedSDPAProgramFactory",
        ),
        "ttnn.experimental.nlp_create_qkv_heads": ("create_heads", None),
        "ttnn.experimental.nlp_create_q_heads_split": ("create_q_split", None),
        "ttnn.experimental.nlp_create_qkv_heads_decode": ("create_heads_decode", None),
        "ttnn.experimental.nlp_concat_heads": ("concat_heads", None),
        "ttnn.transformer.concatenate_heads": ("concatenate_heads", None),
        "ttnn.experimental.nlp_concat_heads_decode": ("concat_heads_decode", None),
        "ttnn.transformer.split_query_key_value_and_split_heads": ("split_qkv", None),
        "ttnn.experimental.rotary_embedding_llama": ("rope_llama", None),
        "ttnn.experimental.rotary_embedding_llama_fused_qk": ("rope_fused_qk", None),
        "ttnn.experimental.rotary_embedding_hf": ("rope_hf", None),
        "ttnn.experimental.rotary_embedding": ("rope", None),
        "ttnn.experimental.paged_update_cache": ("paged_update", None),
        "ttnn.experimental.paged_fused_update_cache": ("paged_fused_update", None),
        "ttnn.experimental.paged_fill_cache": ("paged_fill", None),
        "ttnn.fill_cache": ("kv_fill", None),
        "ttnn.kv_cache.fill_cache_for_user_": ("kv_fill", None),
        "ttnn.update_cache": ("kv_update", None),
        "ttnn.kv_cache.update_cache_for_token_": ("kv_update", None),
    }
)
OPS = sorted(_OP_KIND)

# positional parameter names per op kind (kw-only args are looked up by name only)
_POS = {
    ("sdpa", "sdpa"): ["input_tensor_q", "input_tensor_k", "input_tensor_v"],
    ("sdpa", "chunked"): ["input_tensor_q", "input_tensor_k", "input_tensor_v", "page_table_tensor", "chunk_start_idx"],
    ("sdpa", "mla"): ["input_tensor_q", "input_tensor_k", "head_dim_v"],
    ("sdpa", "chunked_mla"): ["input_tensor_q", "input_tensor_k", "head_dim_v", "page_table_tensor", "chunk_start_idx"],
    ("decode", "decode"): ["input_tensor_q", "input_tensor_k", "input_tensor_v"],
    ("decode", "paged"): ["input_tensor_q", "input_tensor_k", "input_tensor_v", "page_table_tensor"],
    ("decode", "mla"): ["input_tensor_q", "input_tensor_k", "input_tensor_v", "head_dim_v"],
    ("decode", "paged_mla"): ["input_tensor_q", "input_tensor_k", "input_tensor_v", "head_dim_v", "page_table_tensor"],
    ("joint", None): [
        "input_tensor_q",
        "input_tensor_k",
        "input_tensor_v",
        "joint_tensor_q",
        "joint_tensor_k",
        "joint_tensor_v",
    ],
    ("sparse", None): ["q", "kv", "indices", "v_dim"],
    ("sparse_msa", None): ["q", "k", "v", "indices"],
    ("create_heads", None): ["input", "input_kv"],
    ("create_q_split", None): ["input"],
    ("create_heads_decode", None): ["input_tensor"],
    ("concat_heads", None): ["input_tensor"],
    ("concatenate_heads", None): ["input_tensor"],
    ("concat_heads_decode", None): ["input_tensor"],
    ("split_qkv", None): ["input_tensor", "kv_input_tensor"],
    ("rope_llama", None): ["input_tensor", "cos_cache", "sin_cache", "trans_mat"],
    ("rope_fused_qk", None): ["q_input_tensor", "k_input_tensor", "cos_cache", "sin_cache", "trans_mat"],
    ("rope_hf", None): ["input_tensor", "cos_cache", "sin_cache"],
    ("rope", None): ["input_tensor", "cos_cache", "sin_cache", "token_index"],
    ("paged_update", None): ["cache_tensor", "input_tensor"],
    ("paged_fused_update", None): ["cache_tensor1", "input_tensor1", "cache_tensor2", "input_tensor2"],
    ("paged_fill", None): ["cache_tensor", "input_tensor", "page_table"],
    ("kv_fill", None): ["cache_tensor", "input_tensor", "batch_idx", "update_idx"],
    ("kv_update", None): ["cache_tensor", "input_tensor", "update_idx", "batch_offset"],
}
# aliases for argument names used by different python front-ends of the same op
_ALIASES = {
    "cache_tensor": ("cache",),
    "input_tensor": ("input",),
    "batch_idx": ("batch_index",),
    "update_idx": ("update_index",),
    "kv_input_tensor": ("input_tensor_kv",),
    "input": ("input_tensor",),
}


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


def _kind(rec):
    return _OP_KIND.get(rec.get("op"))


def _loc(rec, name):
    """('kw', key) or ('pos', idx) of an argument, or None."""
    kw = rec.get("kwargs") or {}
    for n in (name,) + _ALIASES.get(name, ()):
        if n in kw:
            return ("kw", n)
    pos = _POS.get(_kind(rec), [])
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


def _lit(rec, name, default=None):
    v = _get(rec, name)
    if v is None:
        return default
    if isinstance(v, dict):
        if v.get("k") == "lit":
            return default if v.get("v") is None else v["v"]
        if v.get("k") == "dtype":
            return v.get("v")
        return v  # tensor / cfg / mem: caller decides
    return v


def _t(rec, name):
    v = _get(rec, name)
    if isinstance(v, dict) and v.get("k") == "t":
        return v
    return None


def _cfg(rec, name="program_config"):
    v = _get(rec, name)
    if isinstance(v, dict) and v.get("k") == "cfg":
        return v.get("fields") or {}
    return None


def _mem_of(t):
    return (t or {}).get("mem") or {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}


def _sharded(t):
    return _mem_of(t).get("layout", "INTERLEAVED") != "INTERLEAVED"


def _grid_cores(grid):
    return sum((g[2] - g[0] + 1) * (g[3] - g[1] + 1) for g in grid)


def _grid_bbox(grid):
    return (min(g[0] for g in grid), min(g[1] for g in grid), max(g[2] for g in grid), max(g[3] for g in grid))


def _shard_ncores(t):
    sh = _mem_of(t).get("shard")
    return _grid_cores(sh["grid"]) if sh else 0


def _rng(n, x0=0):
    """Row-major grid ranges for n cores starting at (x0, 0) inside 8x4; None if it cannot fit."""
    if n <= 0:
        return None
    cells = [(x, y) for y in range(MAX_Y) for x in range(MAX_X)]
    start = x0
    if start + n > len(cells):
        return None
    cells = cells[start : start + n]
    ranges = []
    for y in range(MAX_Y):
        xs = [x for (x, yy) in cells if yy == y]
        if xs:
            ranges.append([min(xs), y, max(xs), y])
    return ranges


def _hshard(n, shape, x0=0, buffer="L1", layout="HEIGHT_SHARDED", orientation="ROW_MAJOR"):
    g = _rng(n, x0)
    if g is None:
        return None
    return {"layout": layout, "buffer": buffer, "shard": {"grid": g, "shape": list(shape), "orientation": orientation}}


def _tensor(shape, dtype="BFLOAT16", layout="TILE", mem=None):
    return {
        "k": "t",
        "shape": list(shape),
        "dtype": dtype,
        "layout": layout,
        "mem": mem or {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None},
    }


def _pad(x, m=TILE):
    return int(math.ceil(x / m) * m)


def _note(rec, msg):
    rec["notes"] = (rec.get("notes") or "") + " | " + msg


def _mk_cfg(kind, fields):
    return {"k": "cfg", "kind": kind, "fields": fields}


def _gridxy(grid):
    return (int(grid[0]), int(grid[1])) if grid is not None else None


# --------------------------------------------------------------------------------------------
# SDPA prefill (Quasar copy: experimental/quasar/transformer/sdpa) -- single factory
# --------------------------------------------------------------------------------------------
def _sdpa_kv_forwarding(B, NQH, q_num_chunks, grid, causal):
    """Mirror of the KV chain / mcast decision (quasar sdpa_program_factory.cpp:856-1324).

    Returns 'none' | 'unicast' | 'mcast'. Logical coords stand in for physical (same-row test)."""
    gx, gy = grid
    num_cores = gx * gy
    total = B * NQH * q_num_chunks
    if causal and q_num_chunks % 2 == 0:  # global_q_pair_distribute only for causal; chains are non-causal
        pass
    base, extra, extra_per = total // num_cores, total % num_cores, 1
    segs = {}  # head -> list of (core, q_count)
    core_heads = {}
    for i in range(num_cores):
        g_start = i * base + min(i, extra) * extra_per
        g_count = base + (extra_per if i < extra else 0)
        if g_start >= total:
            continue
        g_count = min(g_count, total - g_start)
        cur, end = g_start, g_start + g_count
        while cur < end:
            head = cur // q_num_chunks
            q_in = cur % q_num_chunks
            span = min(q_num_chunks - q_in, end - cur)
            segs.setdefault(head, []).append((i, span))
            core_heads.setdefault(i, []).append(head)
            cur += span
    participates = {}
    any_chain = False
    for head, s in sorted(segs.items()):
        if len(s) < 2:
            continue
        start = None
        for idx in range(len(s) - 1):
            c = s[idx][0]
            if c not in participates and len(core_heads[c]) == 1:
                start = idx
                break
        if start is None:
            for idx in range(len(s) - 1):
                if s[idx][0] not in participates:
                    start = idx
                    break
        if start is None:
            continue
        order = []
        for step in range(len(s)):
            c = s[(start + step) % len(s)][0]
            if c in participates:
                break
            order.append(c)
        if len(order) < 2:
            continue
        for c in order:
            participates[c] = head
        any_chain = True
    if not any_chain:
        return "none"
    for head, s in sorted(segs.items()):
        if len(s) < 2:
            continue
        chain = [(c, q) for (c, q) in s if participates.get(c) == head]
        if len(chain) < 2:
            continue
        rows = {c // gx for c, _ in chain}
        if len(rows) != 1:
            return "unicast"
        xs = [c % gx for c, _ in chain]
        lo, hi = min(xs), max(xs)
        row = rows.pop()
        for c, _ in s:
            if c // gx == row and lo <= c % gx <= hi and participates.get(c) != head:
                return "unicast"
        if len({q for _, q in chain}) != 1:
            return "unicast"
    return "mcast"


def _sdpa_params(rec):
    kind, var = _kind(rec)
    q = _t(rec, "input_tensor_q")
    k = _t(rec, "input_tensor_k")
    v = _t(rec, "input_tensor_v")
    if var in ("mla", "chunked_mla") and v is None:
        v = None
    pc = _cfg(rec)
    grid = _gridxy(pc.get("compute_with_storage_grid_size")) if pc else None
    grid = grid or TARGET_GRID
    qcs = int(pc.get("q_chunk_size", 32)) if pc else 32
    kcs = int(pc.get("k_chunk_size", 32)) if pc else 32
    exp_approx = pc.get("exp_approx_mode") if pc else None
    exp_approx = True if exp_approx is None else bool(exp_approx)
    chunked = var in ("chunked", "chunked_mla")
    causal = True if chunked else bool(_lit(rec, "is_causal", True))
    mask = _t(rec, "attn_mask")
    sink = _t(rec, "attention_sink")
    sw = _lit(rec, "sliding_window_size", 0) or 0
    cu = _t(rec, "cu_window_seqlens")
    woff_t = _t(rec, "windowed_q_token_offset_tensor")
    csi = _lit(rec, "chunk_start_idx", None) if chunked else None
    csi_t = _t(rec, "chunk_start_idx_tensor") if chunked else None
    pt = _t(rec, "page_table_tensor")
    B, NQH, Sq, DH = q["shape"][-4:]
    use_mla = var in ("mla", "chunked_mla")
    flexible = csi_t is not None
    legacy = (csi is not None) and not flexible
    if chunked:
        bs = k["shape"][2]
        if flexible:
            Sk = Sq + pt["shape"][-1] * bs
        else:
            Sk = int(csi or 0) + Sq
    else:
        Sk = k["shape"][2]
    return dict(
        var=var,
        q=q,
        k=k,
        v=v,
        pc=pc,
        grid=grid,
        qcs=qcs,
        kcs=kcs,
        exp_approx=exp_approx,
        causal=causal,
        mask=mask,
        sink=sink,
        sw=sw,
        cu=cu,
        woff_t=woff_t,
        csi=csi,
        csi_t=csi_t,
        pt=pt,
        B=B,
        NQH=NQH,
        Sq=Sq,
        DH=DH,
        Sk=Sk,
        use_mla=use_mla,
        flexible=flexible,
        legacy=legacy,
        chunked=chunked,
    )


def _sdpa_key(rec):
    p = _sdpa_params(rec)
    windowed = p["cu"] is not None
    padded_Sq, padded_Sk = _pad(p["Sq"], p["qcs"]), _pad(p["Sk"], p["kcs"])
    use_padded_mask = (not p["causal"]) and (padded_Sk != p["Sk"] or padded_Sq != p["Sq"])
    gen_pad = use_padded_mask and not windowed
    mask = p["mask"]
    bcast_b = bool(mask) and mask["shape"][0] == 1
    bcast_h = bool(mask) and mask["shape"][1] == 1
    q_num_chunks = padded_Sq // p["qcs"]
    has_sw = p["sw"] != 0
    if not p["causal"] and not p["chunked"] and not has_sw and not windowed:
        kvf = _sdpa_kv_forwarding(p["B"], p["NQH"], q_num_chunks, p["grid"], p["causal"])
    else:
        kvf = "none"
    mla_kv_overlap = p["use_mla"] and p["v"] is None
    notes = []
    if _get(rec, "output_concat_heads") is not None and _lit(rec, "output_concat_heads", False):
        notes.append("output_concat_heads(mainline-only)")
    if _t(rec, "attn_mask_block_map") is not None:
        notes.append("attn_mask_block_map(mainline-only)")
    if p["chunked"] and (p["sw"] or p["sink"] is not None):
        notes.append("chunked sw/sink ignored by quasar copy")
    return (
        "SDPAProgramFactory",
        "causal" if p["causal"] else "noncausal",
        ("mask", "bcastB" if bcast_b else "fullB", "bcastH" if bcast_h else "fullH") if mask else "nomask",
        "padmask" if gen_pad else "nopad",
        ("chunked", "flex" if p["flexible"] else "legacy") if p["chunked"] else "dense",
        "sliding" if has_sw else "nosw",
        "sink" if p["sink"] is not None else "nosink",
        "V=absent(mla_kv_overlap)" if mla_kv_overlap else "V=tensor",
        ("windowed", "offT" if p["woff_t"] is not None else "offS") if windowed else "nowin",
        "exp_approx" if p["exp_approx"] else "exp_exact",
        "kv_mcast" if kvf == "mcast" else "kv_nomcast",  # CT mcast_enabled -> if constexpr (reader :159,607,700)
    ) + tuple(notes)


def _sdpa_build(orig, p, grid, B, NQH, NKH, Sq, Sk, qcs, kcs, bs=None, csi=None):
    r = copy.deepcopy(orig)
    q = copy.deepcopy(p["q"])
    q["shape"] = q["shape"][:-4] + [B, NQH, Sq, p["DH"]]
    _set(r, "input_tensor_q", q)
    k = copy.deepcopy(p["k"])
    if p["chunked"]:
        max_blocks = 8
        k["shape"] = [B * max_blocks, NKH, bs, k["shape"][3]]
        pt = copy.deepcopy(p["pt"])
        pt["shape"] = [B, max_blocks]
        _set(r, "page_table_tensor", pt)
        if p["legacy"]:
            _set(r, "chunk_start_idx", {"k": "lit", "v": csi})
    else:
        k["shape"] = [B, NKH, Sk, k["shape"][3]]
    _set(r, "input_tensor_k", k)
    if p["v"] is not None:
        v = copy.deepcopy(p["v"])
        if p["chunked"]:
            v["shape"] = [B * 8, v["shape"][1] if p["use_mla"] else NKH, bs, v["shape"][3]]
        else:
            nvh = v["shape"][1] if p["use_mla"] and v["shape"][1] != p["k"]["shape"][1] else NKH
            if p["use_mla"] and v["shape"][1] != p["k"]["shape"][1]:
                nvh = NQH
            v["shape"] = [B, nvh, Sk, v["shape"][3]]
        _set(r, "input_tensor_v", v)
    if p["mask"] is not None:
        m = copy.deepcopy(p["mask"])
        m["shape"] = [1 if p["mask"]["shape"][0] == 1 else B, 1 if p["mask"]["shape"][1] == 1 else NQH, Sq, Sk]
        _set(r, "attn_mask", m)
    if p["sink"] is not None:
        s = copy.deepcopy(p["sink"])
        s["shape"] = [1, NQH, 1, 1]
        _set(r, "attention_sink", s)
    if p["cu"] is not None:
        cu = copy.deepcopy(p["cu"])
        cu["shape"] = [3]  # two windows over Sq
        _set(r, "cu_window_seqlens", cu)
    if p["sw"]:
        _set(r, "sliding_window_size", {"k": "lit", "v": min(int(p["sw"]), max(TILE, Sk // 2))})
    fields = dict(p["pc"] or {})
    fields.update(
        {
            "compute_with_storage_grid_size": [grid[0], grid[1]],
            "q_chunk_size": qcs,
            "k_chunk_size": kcs,
            "sub_core_grids": None,
        }
    )
    if not p["pc"]:
        fields.setdefault("exp_approx_mode", None)
        fields.setdefault("max_cores_per_head_batch", 16)
        _note(r, "shrink: added explicit SDPAProgramConfig (default grid would be the whole device)")
    _set(r, "program_config", _mk_cfg("SDPAProgramConfig", fields))
    return r


_GRIDS = [(1, 1), (2, 1), (2, 2), (3, 1), (4, 1), (4, 2), (8, 1), (8, 2), (8, 4)]


def _sdpa_shrink(rec):
    p = _sdpa_params(rec)
    want = _sdpa_key(rec)
    mask = p["mask"]
    B = 1 if (mask is None or mask["shape"][0] == 1) else 2
    nkh0 = p["k"]["shape"][1]
    gqa = (not p["use_mla"]) and p["NQH"] > nkh0
    full_h = mask is not None and mask["shape"][1] != 1
    nqh_opts = [2, 1] if gqa else ([2] if full_h else [1, 2, 3, 4])
    tile_aligned_q = p["Sq"] % TILE == 0
    rem_q = p["Sq"] % TILE
    seq_opts = [32, 64, 96, 128, 160, 192, 256] if tile_aligned_q else [rem_q + 32 * i for i in range(0, 8)]
    seq_opts = [s for s in seq_opts if s > 0]
    k_aligned = p["Sk"] % TILE == 0
    same = p["Sq"] == p["Sk"]
    chunk_opts = [(32, 32), (64, 64), (32, 64), (64, 32), (128, 128), (64, 128), (128, 64)]
    for grid in _GRIDS:
        for nqh in nqh_opts:
            nkh = 1 if (gqa or p["use_mla"]) else nqh
            for qcs, kcs in chunk_opts:
                for sq in seq_opts:
                    if p["chunked"]:
                        bs = p["k"]["shape"][2] if p["k"]["shape"][2] <= 64 else 64
                        lcm = qcs * kcs // math.gcd(qcs, kcs)
                        for csi in [0] if not p["csi"] else [lcm]:
                            if p["legacy"] and sq + csi > 8 * bs:
                                continue
                            r = _sdpa_build(rec, p, grid, B, nqh, nkh, sq, sq + csi, qcs, kcs, bs=bs, csi=csi)
                            if _sdpa_key(r) == want:
                                return r
                        continue
                    sk_opts = (
                        [sq]
                        if same
                        else ([32, 64, 96, 128, 192, 256] if k_aligned else [p["Sk"] % TILE + 32 * i for i in range(8)])
                    )
                    for sk in sk_opts:
                        if sk <= 0:
                            continue
                        r = _sdpa_build(rec, p, grid, B, nqh, nkh, sq, sk, qcs, kcs)
                        if _sdpa_key(r) == want:
                            return r
    return None


# --------------------------------------------------------------------------------------------
# joint SDPA (Quasar copy) -- single factory JointSDPAProgramFactory
# --------------------------------------------------------------------------------------------
def _joint_key(rec):
    q, jq = _t(rec, "input_tensor_q"), _t(rec, "joint_tensor_q")
    pc = _cfg(rec) or {}
    qcs, kcs = int(pc.get("q_chunk_size", 32)), int(pc.get("k_chunk_size", 32))
    N, L = q["shape"][2], jq["shape"][2]
    use_joint_mask = _pad(N, kcs) != N or _pad(L, kcs) != L
    ea = pc.get("exp_approx_mode")
    return (
        "JointSDPAProgramFactory",
        "joint_mask" if use_joint_mask else "nomask",
        "exp_approx" if (ea is None or ea) else "exp_exact",
    )


def _joint_shrink(rec):
    want = _joint_key(rec)
    pc = _cfg(rec) or {}
    for kcs, N, L in [(32, 32, 32), (64, 64, 64), (64, 32, 64), (64, 64, 32), (64, 32, 32), (128, 128, 128)]:
        r = copy.deepcopy(rec)
        for nm, S in (
            ("input_tensor_q", N),
            ("input_tensor_k", N),
            ("input_tensor_v", N),
            ("joint_tensor_q", L),
            ("joint_tensor_k", L),
            ("joint_tensor_v", L),
        ):
            t = copy.deepcopy(_t(rec, nm))
            t["shape"] = [1, 1, S, t["shape"][3]]
            _set(r, nm, t)
        f = dict(pc)
        f.update(
            {"compute_with_storage_grid_size": [2, 1], "q_chunk_size": 32, "k_chunk_size": kcs, "sub_core_grids": None}
        )
        _set(r, "program_config", _mk_cfg("SDPAProgramConfig", f))
        if _joint_key(r) == want:
            return r
    return None


# --------------------------------------------------------------------------------------------
# SDPA decode (Quasar copy: experimental/quasar/transformer/sdpa_decode) -- single factory
# --------------------------------------------------------------------------------------------
MAX_TREE_REDUCTION_ROUNDS = 6


def _decode_chunk_size(s):
    i = 1
    while i < s:
        if s % (1 << (i + 1)) != 0:
            break
        i += 1
    return min(512, 1 << i)


def _decode_params(rec):
    kind, var = _kind(rec)
    paged = var in ("paged", "paged_mla")
    use_mla = var in ("mla", "paged_mla")
    q, k, v = _t(rec, "input_tensor_q"), _t(rec, "input_tensor_k"), _t(rec, "input_tensor_v")
    pt = _t(rec, "page_table_tensor")
    pc = _cfg(rec)
    if paged and not use_mla and not pc:  # sdpa_decode.cpp:121-139 default config
        pc = {
            "compute_with_storage_grid_size": list(TARGET_GRID),
            "q_chunk_size": 32,
            "k_chunk_size": 32,
            "exp_approx_mode": None,
            "max_cores_per_head_batch": 1,
            "_default": True,
        }
    if paged or use_mla:
        kcs = int(pc.get("k_chunk_size", 0)) if pc else 0
    else:
        kcs = _decode_chunk_size(k["shape"][-2])
        if pc and int(pc.get("k_chunk_size", 0)) > 0:
            kcs = int(pc["k_chunk_size"])
    grid = _gridxy(pc.get("compute_with_storage_grid_size")) if pc else TARGET_GRID
    avail = grid[0] * grid[1]
    sub = bool(pc and pc.get("sub_core_grids"))
    causal = bool(_lit(rec, "is_causal", True))
    nq = q["shape"][2]
    PNH = _pad(nq)
    B = q["shape"][1]
    if paged:
        B = pt["shape"][0] if not _sharded(pt) else pt["shape"][0] // max(1, _shard_ncores(pt))
    geo = _get(rec, "paged_cache_geometry")
    geo_f = geo.get("fields") if isinstance(geo, dict) and geo.get("k") == "cfg" else None
    nkv = int(geo_f["num_kv_heads"]) if (geo_f and not use_mla) else k["shape"][1]
    block = int(geo_f["block_size"]) if (geo_f and not use_mla) else (k["shape"][2] if paged else 0)
    q_sharded = _sharded(q)
    qpf, q_local = 1, False
    if q_sharded and use_mla:
        sh = _mem_of(q)["shard"]
        q_shard_h = sh["shape"][0]
        max_cores = int(pc.get("max_cores_per_head_batch", 16)) if pc else 16
        nshards = _grid_cores(sh["grid"])
        groups = nshards // max_cores
        qpf = max(1, groups // max(1, B))
        q_local = _pad(nq) == B * q_shard_h * qpf * max_cores
        if q_local:
            nq = qpf * q_shard_h
        else:
            qpf = max(1, (nq + q_shard_h - 1) // q_shard_h)
        B *= qpf
    mcph = (
        int(pc.get("max_cores_per_head_batch"))
        if (pc and pc.get("max_cores_per_head_batch") is not None)
        else min(avail, 1 << MAX_TREE_REDUCTION_ROUNDS)
    )
    per_batch_unc = max(1, min(avail, mcph * B * nkv) // max(1, B))
    cores_per_head = max(1, per_batch_unc // nkv)
    heads_per_core = max(1, int(math.ceil(nkv / per_batch_unc)))
    while nkv % heads_per_core:
        heads_per_core += 1
    col_major = qpf > 1 and grid[1] >= cores_per_head and not sub and q_local
    out_mem = _get(rec, "memory_config")
    out_sharded = isinstance(out_mem, dict) and out_mem.get("layout", "INTERLEAVED") != "INTERLEAVED"
    cpt = _t(rec, "cur_pos_tensor")
    q_dtype = q.get("dtype", "BFLOAT16")
    return dict(
        var=var,
        paged=paged,
        use_mla=use_mla,
        q=q,
        k=k,
        v=v,
        pt=pt,
        pc=pc,
        kcs=kcs,
        grid=grid,
        avail=avail,
        causal=causal,
        nq=nq,
        B=B,
        nkv=nkv,
        block=block,
        q_sharded=q_sharded,
        q_local=q_local,
        qpf=qpf,
        cores_per_head=cores_per_head,
        heads_per_core=heads_per_core,
        col_major=col_major,
        out_sharded=out_sharded,
        cpt=cpt,
        mask=_t(rec, "attn_mask"),
        sink=_t(rec, "attention_sink"),
        sw=_lit(rec, "sliding_window_size", 0) or 0,
        share=bool(_lit(rec, "share_cache", False)),
        cpm=_lit(rec, "cache_position_modulo", None),
        geo=geo_f,
        q_dtype=q_dtype,
        sub=sub,
    )


def _decode_key(rec):
    p = _decode_params(rec)
    ea = p["pc"].get("exp_approx_mode") if p["pc"] else None
    half = p["causal"] and p["nq"] <= 16 and p["q_dtype"] == "BFLOAT16"
    return (
        "SdpaDecodeProgramFactory",
        "causal" if p["causal"] else "noncausal",
        "paged" if p["paged"] else "unpaged",
        "mask" if p["mask"] is not None else "nomask",
        "sink" if p["sink"] is not None else "nosink",
        "curposT" + ("sh" if (p["cpt"] is not None and _sharded(p["cpt"])) else "")
        if p["cpt"] is not None
        else "curposL",
        "ptSh" if (p["paged"] and _sharded(p["pt"])) else "ptI",
        "tilizeQ" if p["q"].get("layout") == "ROW_MAJOR" else "tileQ",
        "qSh" if p["q_sharded"] else "qI",
        "outSh" if p["out_sharded"] else "outI",
        "sliding" if p["sw"] > 0 else "nosw",
        "blockpad" if (p["paged"] and 0 < p["block"] < TILE) else "noblockpad",
        "reuseK" if p["v"] is None else "sepV",
        "qlocal" if p["q_local"] else "qremote",
        "dynchunk" if p["kcs"] == 0 else "fixedchunk",
        "halftile" if half else "fulltile",
        "intermed_out" if p["cores_per_head"] > 1 else "no_intermed_out",  # HAS_INTERMED_OUT define
        "kmcast" if p["col_major"] else "nokmcast",  # CT use_k_mcast -> if constexpr (dataflow_common.hpp:621)
        "capacity" if p["cpm"] else "nocap",  # CT capacity_t>0 -> if constexpr (sdpa_dataflow_common.hpp:66)
        "exp_approx" if (ea is None or ea) else "exp_exact",
    )


def _decode_build(rec, p, B, nq, nkv, S, grid, mcph):
    r = copy.deepcopy(rec)
    D = p["q"]["shape"][3]
    q = copy.deepcopy(p["q"])
    q["shape"] = [1, B, nq, D]
    if p["q_sharded"]:
        q["mem"] = _hshard(B, [_pad(nq), D])
        if q["mem"] is None:
            return None
    _set(r, "input_tensor_q", q)
    k = copy.deepcopy(p["k"])
    geo = _get(r, "paged_cache_geometry")
    geo_f = geo.get("fields") if isinstance(geo, dict) and geo.get("k") == "cfg" and not p["use_mla"] else None
    if p["paged"]:
        bs = p["k"]["shape"][2]
        if geo_f:
            # PagedCacheGeometryOverride: validate (sdpa_decode_device_operation.cpp, "geometry mismatch") needs
            # cache kv_heads * block_size * head_dim == override num_kv_heads * block_size * Q head_dim. Keep the
            # override's block size and make the cache's kv heads and the override follow the shrunk nkv.
            bs = int(geo_f["block_size"])
            geo = copy.deepcopy(geo)
            geo["fields"]["num_kv_heads"] = nkv
            _set(r, "paged_cache_geometry", geo)
        elif bs >= TILE:
            bs = TILE if not p["pc"] or int(p["pc"].get("k_chunk_size", 32) or 32) <= 64 else bs
        max_blocks = max(1, S // bs)
        k["shape"] = [B * max_blocks, nkv, bs, k["shape"][3]]
        pt = copy.deepcopy(p["pt"])
        pt["shape"] = [B, max_blocks]
        _set(r, "page_table_tensor", pt)
        S = max_blocks * bs
    else:
        kb = 1 if p["share"] else B
        k["shape"] = [kb, nkv, S, k["shape"][3]]
    _set(r, "input_tensor_k", k)
    if p["v"] is not None:
        v = copy.deepcopy(p["v"])
        v["shape"] = list(k["shape"][:3]) + [v["shape"][3]]
        _set(r, "input_tensor_v", v)
    if p["mask"] is not None:
        m = copy.deepcopy(p["mask"])
        sh = list(m["shape"])
        sh[0] = 1 if sh[0] == 1 else B
        sh[-2] = _pad(nq)
        sh[-1] = S
        m["shape"] = sh
        _set(r, "attn_mask", m)
    if p["sink"] is not None:
        s = copy.deepcopy(p["sink"])
        s["shape"] = [_pad(nq), TILE]
        _set(r, "attention_sink", s)
    if p["cpt"] is not None:
        c = copy.deepcopy(p["cpt"])
        c["shape"] = [B]
        _set(r, "cur_pos_tensor", c)
    cp = _get(rec, "cur_pos")
    if isinstance(cp, dict) and cp.get("k") == "lit" and isinstance(cp.get("v"), list) and cp["v"]:
        _set(r, "cur_pos", {"k": "lit", "v": [min(int(x), S - 1) for x in (cp["v"] * B)[:B]]})
    if p["sw"]:
        _set(r, "sliding_window_size", {"k": "lit", "v": min(int(p["sw"]), S // 2 if S >= 64 else S)})
    if p["cpm"]:
        _set(r, "cache_position_modulo", {"k": "lit", "v": S})
    if p["out_sharded"]:
        om = _hshard(B, [_pad(nq), p["v"]["shape"][3] if p["v"] is not None else D])
        if om is None:
            return None
        om["k"] = "mem"
        _set(r, "memory_config", om)
    fields = {k2: v2 for k2, v2 in (p["pc"] or {}).items() if not k2.startswith("_")}
    kc = p["kcs"]
    if not (p["paged"] or p["use_mla"]):
        kc = _decode_chunk_size(S)
    fields.update(
        {
            "compute_with_storage_grid_size": [grid[0], grid[1]],
            "sub_core_grids": None,
            "q_chunk_size": fields.get("q_chunk_size", 32),
            "k_chunk_size": kc,
            "max_cores_per_head_batch": mcph,
        }
    )
    fields.setdefault("exp_approx_mode", None)
    if not p["pc"] or (p["pc"] or {}).get("_default"):
        _note(r, "shrink: added explicit SDPAProgramConfig (default grid would be the whole device)")
    _set(r, "program_config", _mk_cfg("SDPAProgramConfig", fields))
    return r


def _decode_shrink(rec):
    p = _decode_params(rec)
    if p["sub"] or (p["paged"] and _sharded(p["pt"])) or (p["cpt"] is not None and _sharded(p["cpt"])):
        return None
    if p["q_sharded"] and p["use_mla"]:
        return None
    want = _decode_key(rec)
    gqa = p["nq"] > p["nkv"]
    nq_opts = [p["nq"]] if p["nq"] <= 16 else [32, p["nq"]]
    if p["nq"] <= 16 and p["nq"] > 8:
        nq_opts = [16 if gqa else p["nq"]]
    nkv_opts = [1, 2, 4, 8]
    S_opts = [128, 256, 64, 512]
    for B in (1, 2):
        for grid in _GRIDS:
            for nkv in nkv_opts:
                if nkv > p["nkv"]:
                    continue
                for nq in nq_opts:
                    if nq % nkv or (gqa and nq == nkv) or (not gqa and nq != nkv and not p["use_mla"]):
                        nqx = nkv if not gqa and not p["use_mla"] else nq
                    else:
                        nqx = nq
                    for mcph in (1, 2, 4, 8, 16, min(grid[0] * grid[1], 64)):
                        for S in S_opts:
                            r = _decode_build(rec, p, B, nqx, nkv, S, grid, mcph)
                            if r is not None and _decode_key(r) == want:
                                return r
    return None


# --------------------------------------------------------------------------------------------
# sparse SDPA family (mainline only, Gen1 CB-descriptor programs)
# --------------------------------------------------------------------------------------------
def _sparse_key(rec):
    fmt = _lit(rec, "kv_format", None)
    fmt = fmt if isinstance(fmt, str) else str(fmt)
    return (
        "SparseSDPAProgramFactory",
        "kv_format=" + fmt.split(".")[-1],
        "sink" if _t(rec, "attention_sink") is not None else "nosink",
        "block_cyclic" if _lit(rec, "block_cyclic_sp_axis", None) is not None else "dense_cache",
        "cache_batch_idx"
        if _get(rec, "cache_batch_idx") not in (None,) and _lit(rec, "cache_batch_idx", None) is not None
        else "no_cbi",
        "kv=" + _t(rec, "kv")["dtype"],
        "q=" + _t(rec, "q")["dtype"],
    )


def _sparse_msa_key(rec):
    return (
        "SparseSDPAMsaProgramFactory",
        "causal" if _lit(rec, "chunk_start_idx", None) is not None else "noncausal",
        "block_cyclic" if _lit(rec, "block_cyclic_sp_axis", None) is not None else "dense_cache",
        "kv_block_cache" if _lit(rec, "enable_kv_block_cache", False) else "no_block_cache",
        "q=" + _t(rec, "q")["dtype"],
    )


def _sparse_shrink(rec, qname):
    r = copy.deepcopy(rec)
    q = _t(r, qname)
    idx = _t(r, "indices")
    S = q["shape"][2]
    if S > 32:
        q["shape"][2] = 32
        if idx is not None and idx["shape"][2] == S:
            idx["shape"][2] = 32
    if _kind(r)[0] != "sparse":
        _note(r, "shrink: only query rows reduced; split-K / KV-staging plans (L1-footprint driven) not modeled")
        return r
    # sparse_sdpa (sparse_sdpa_device_operation.cpp): q [1,H,S,K_DIM] with H % 32 == 0; indices [1,1,S,TOPK] with
    # TOPK % k_chunk_size == 0; kv [B,1,T,K_DIM]. select_plan (sparse_sdpa_program_factory.cpp:265) gates split-K on
    # Sqt=H/32 <= 4 and n_chunks=TOPK/k_chunk > 1, so keep both sides of those tests: H -> 32 only when Sqt was
    # already <= 4, TOPK -> 2 chunks (or 1 when it was 1). S stays >= 32 so 2S > 32 cores keeps the whole-token plan.
    H = q["shape"][1]
    if H % TILE == 0 and H // TILE <= 4:
        q["shape"][1] = TILE
    kc = _lit(r, "k_chunk_size", None)
    if idx is not None and isinstance(kc, int) and kc > 0 and idx["shape"][3] % kc == 0:
        idx["shape"][3] = min(idx["shape"][3], 2 * kc)
    # kv cache length T: only index-driven reads, so any T > max index works. Scaled-FP8 KV staging and the
    # block-cyclic remap depend on T (block_shift / T % sp), so leave T alone there.
    kv = _t(r, "kv")
    fmt = str(_lit(r, "kv_format", "BF16"))
    if (
        kv is not None
        and idx is not None
        and "SCALED" not in fmt.upper()
        and _lit(r, "block_cyclic_sp_axis", None) is None
        and kv["shape"][2] > idx["shape"][3]
    ):
        kv["shape"][2] = max(idx["shape"][3], 2 * TILE)
        _note(r, "shrink: kv cache T -> %d; index values must be < T" % kv["shape"][2])
    _note(r, "shrink: q rows/heads, TOPK (n_chunks>1 kept) and kv T reduced; split-K plan side preserved")
    return r


# --------------------------------------------------------------------------------------------
# helper TM ops
# --------------------------------------------------------------------------------------------
def _nkv(rec, nq):
    """num_kv_heads: None -> num_heads (nlp_create_qkv_heads.cpp:131 value_or); an explicit 0 stays 0 (Q-only)."""
    v = _lit(rec, "num_kv_heads", None)
    return nq if v is None else int(v)


def _create_heads_key(rec, q_split=None):
    t = _t(rec, "input")
    kv = _t(rec, "input_kv") if q_split is None else None
    nq = int(_lit(rec, "num_heads"))
    tied = bool(_lit(rec, "kv_tied", False))
    nkv = 0 if q_split is not None else _nkv(rec, nq)
    transpose = False if q_split is not None else bool(_lit(rec, "transpose_k_heads", True))
    rr = bool(_lit(rec, "runtime_rows", False))
    W = t["shape"][3]
    if q_split is not None:
        hd = W // nq
    elif kv is not None:
        hd = W // nq
    elif tied:
        hd = W // (nq + nkv)
    else:
        hd = W // (nq + 2 * nkv)
    if hd % TILE:
        return (
            "RowMajorFallback(subtile_head_dim)",
            "kv" if kv else "fused",
            "tied" if tied else "untied",
            "transposeK" if transpose else "noT",
        )
    if _sharded(t):
        return ("NlpCreateHeadsDeviceOperation::Sharded", "kv" if kv else "fused", "tied" if tied else "untied")
    q_only = nkv == 0
    if rr:
        return (
            "NlpCreateHeadsDeviceOperation::InterleavedRuntimeRows",
            "kv" if kv else "fused",
            "tied" if tied else "untied",
            "transposeK" if transpose else "noT",
            "qsplit" if q_split else "noqsplit",
        )
    seq_blocks = t["shape"][0] * t["shape"][1] * t["shape"][2] // TILE
    slots = nq + 2 * nkv
    hp = (
        slots > 1
        and not transpose
        and seq_blocks < TARGET_GRID[0] * TARGET_GRID[1]
        and (q_only or (kv is None and q_split is None))
    )
    return (
        "NlpCreateHeadsDeviceOperation::Interleaved",
        "kv" if kv else "fused",
        "tied" if tied else "untied",
        "transposeK" if transpose else "noT",
        "qsplit" if q_split else "noqsplit",
        "head_parallel@8x4" if hp else "seq_parallel@8x4",
        "fp32" if t["dtype"] == "FLOAT32" else "bf",
    )


def _create_heads_shrink(rec, q_split=None):
    want = _create_heads_key(rec, q_split)
    t = _t(rec, "input")
    kv = _t(rec, "input_kv") if q_split is None else None
    nq = int(_lit(rec, "num_heads"))
    tied = bool(_lit(rec, "kv_tied", False))
    nkv = _nkv(rec, nq) if q_split is None else 0
    W = t["shape"][3]
    hd = W // nq if (kv is not None or q_split is not None) else (W // (nq + nkv) if tied else W // (nq + 2 * nkv))
    ratio = max(1, nq // max(1, nkv)) if nkv else 1
    if want[0].endswith("Sharded"):
        return None
    for nq2, S in itertools.product([ratio, 2 * ratio, 2], [32, 64, 1024, 2048]):
        if q_split is None and nq2 % ratio:
            continue
        nkv2 = 0 if (q_split is not None or nkv == 0) else max(1, nq2 // ratio)
        r = copy.deepcopy(rec)
        t2 = copy.deepcopy(t)
        if kv is not None or q_split is not None:
            W2 = nq2 * hd
        else:
            W2 = (nq2 + nkv2) * hd if tied else (nq2 + 2 * nkv2) * hd
        t2["shape"] = [1, 1, S, W2]
        _set(r, "input", t2)
        if kv is not None:
            kv2 = copy.deepcopy(kv)
            kv2["shape"] = [1, 1, S, (1 if tied else 2) * nkv2 * hd]
            _set(r, "input_kv", kv2)
        _set(r, "num_heads", {"k": "lit", "v": nq2})
        if q_split is None and _get(rec, "num_kv_heads") is not None:
            _set(r, "num_kv_heads", {"k": "lit", "v": nkv2})
        # recorded outs are stale after the shrink, and often list only the Q head the model kept
        # (the op always returns the (Q, K, V) triple, nlp_create_qkv_heads.cpp): recompute
        if q_split is None:
            r["outs"] = []
        if _create_heads_key(r, q_split) == want:
            return r
    return None


def _concat_heads_key(rec, wrapper=False):
    t = _t(rec, "input_tensor")
    om = _get(rec, "memory_config")
    out_sharded = isinstance(om, dict) and om.get("layout", "INTERLEAVED") != "INTERLEAVED"
    if om is None:
        out_sharded = _sharded(t)
    in_sharded = _sharded(t)
    pre = ()
    if wrapper and in_sharded and not out_sharded:
        pre, in_sharded = ("to_memory_config(interleaved)+",), False
    rr = bool(_lit(rec, "runtime_rows", False))
    if rr and not in_sharded and not out_sharded:
        return pre + ("NLPConcatHeadsRuntimeRowsProgramFactory",)
    B, nh, S = t["shape"][0], t["shape"][1], t["shape"][2]
    nblocks = B * _pad(S) // TILE
    hp = not in_sharded and not out_sharded and nh > 1 and nblocks < TARGET_GRID[0] * TARGET_GRID[1]
    return pre + ("NLPConcatHeadsProgramFactory", "inSh" if in_sharded else "inI", "outSh" if out_sharded else "outI")


def _concat_heads_shrink(rec, wrapper=False):
    want = _concat_heads_key(rec, wrapper)
    t = _t(rec, "input_tensor")
    if _sharded(t) and "to_memory_config(interleaved)+" not in want:
        r = copy.deepcopy(rec)
        hd = t["shape"][3]
        t2 = copy.deepcopy(t)
        t2["shape"] = [1, 2, 32, hd]
        t2["mem"] = _hshard(2, [32, hd], buffer=_mem_of(t)["buffer"])
        _set(r, "input_tensor", t2)
        om = _get(rec, "memory_config")
        if isinstance(om, dict):
            om2 = _hshard(2, [32, hd], layout=om["layout"], buffer=om.get("buffer", "L1"))
            om2["k"] = "mem"
            _set(r, "memory_config", om2)
        return r if _concat_heads_key(r, wrapper) == want else None
    for nh, S in itertools.product([2, 1, 4], [32, 1024, 2048]):
        r = copy.deepcopy(rec)
        t2 = copy.deepcopy(t)
        t2["shape"] = [1, nh, S, t["shape"][3]]
        if _sharded(t):  # wrapper path: sharded in, interleaved out -> keep a small sharded input
            t2["mem"] = _hshard(2, [S * nh // 2 if nh >= 2 else S, t["shape"][3]], buffer=_mem_of(t)["buffer"])
        _set(r, "input_tensor", t2)
        if _concat_heads_key(r, wrapper) == want:
            return r
    return None


def _concat_heads_decode_key(rec):
    t = _t(rec, "input_tensor")
    sub = _get(rec, "sub_core_grids") is not None and _lit(rec, "sub_core_grids", None) is not None
    # a shard given as {"shape", "cores"} (no grid) is laid out from core (0, 0) on one range
    grid = (_mem_of(t).get("shard") or {}).get("grid") if _sharded(t) else None
    sub = sub or (bool(grid) and (len(grid) > 1 or grid[0][:2] != [0, 0]))
    return (
        "NLPConcatHeadsDecodeSubcoregridsProgramFactory" if sub else "NLPConcatHeadsDecodeProgramFactory",
        "fp32" if t["dtype"] == "FLOAT32" else "bf",
    )


def _concat_heads_decode_shrink(rec):
    want = _concat_heads_decode_key(rec)
    t = _t(rec, "input_tensor")
    if "Subcoregrids" in want[0]:
        return None
    r = copy.deepcopy(rec)
    B, hd = 2, t["shape"][3]
    t2 = copy.deepcopy(t)
    t2["shape"] = [1, B, t["shape"][2], hd]
    # one user per core; a TILE shard holds the user's heads padded to whole tiles (tensor_layout.cpp: physical shard
    # shape must be tile sized)
    t2["mem"] = _hshard(B, [_pad(t["shape"][2]) if t["layout"] == "TILE" else t["shape"][2], hd])
    _set(r, "input_tensor", t2)
    _set(r, "num_heads", {"k": "lit", "v": 2})
    for o in r.get("outs") or []:
        if isinstance(o, dict) and o.get("shape"):
            # the op pads the user rows to 32 and always writes WIDTH_SHARDED L1 over num_heads cores
            # (nlp_concat_heads_decode_device_operation.cpp compute_output_specs)
            o["shape"] = [1, 1, max(B, TILE), 2 * hd]
            o["mem"] = {"layout": "WIDTH_SHARDED", "buffer": "L1", "shard": None}
    _note(r, "shrink: output is WIDTH_SHARDED over num_heads cores (2); users=2 cores")
    return r if _concat_heads_decode_key(r) == want else None


def _create_heads_decode_key(rec):
    t = _t(rec, "input_tensor")
    if _sharded(t):
        sh = _mem_of(t).get("shard")
        # no recorded shard (gpt_oss decode.py:148, matmul output): the runtime derives one core at (0,0)
        g = sh["grid"] if sh and sh.get("grid") else [[0, 0, 0, 0]]
        sub = len(g) > 1 or g[0][:2] != [0, 0]
        return (
            "NLPCreateQKVHeadsDecodeShardedSubcoregridProgramFactory"
            if sub
            else "NLPCreateQKVHeadsDecodeShardedProgramFactory",
            "overlap_qk" if _lit(rec, "overlap_qk_coregrid", True) else "split_qk",
            "batch_offset" if _t(rec, "batch_offset") is not None else "no_batch_offset",
        )
    is_dram = _mem_of(t)["buffer"] == "DRAM"
    return (
        "NLPCreateQKVHeadsDecodeInterleavedProgramFactory",
        "dram" if is_dram else "l1",
        "elem%d" % DTYPE_BYTES.get(t["dtype"], 2),
    )  # USE_ALIGNED_PATH = dram && 16*elem < dram_alignment


def _create_heads_decode_shrink(rec):
    want = _create_heads_decode_key(rec)
    t = _t(rec, "input_tensor")
    nq = int(_lit(rec, "num_heads"))
    nkv = int(_lit(rec, "num_kv_heads", nq) or nq)
    W = t["shape"][3]
    hd = W // (nq + 2 * nkv)
    overlap = bool(_lit(rec, "overlap_qk_coregrid", True))
    if _t(rec, "batch_offset") is not None:
        return None  # slice_size/batch_offset select a user window of the input; shrinking users would break it
    r = copy.deepcopy(rec)
    B = 2
    t2 = copy.deepcopy(t)
    t2["shape"] = [1, 1, B, W]
    if _sharded(t) and (_mem_of(t).get("shard") or {}).get("grid"):
        bb = _grid_bbox(_mem_of(t)["shard"]["grid"])
        if bb[2] >= MAX_X or bb[3] >= MAX_Y:
            return None
        t2["mem"] = copy.deepcopy(_mem_of(t))
        t2["mem"]["shard"]["shape"][0] = _pad(B)
    _set(r, "input_tensor", t2)
    ncores = B if overlap else 2 * B
    om = _hshard(ncores, [_pad(nq), hd])
    om["k"] = "mem"
    _set(r, "memory_config", om)
    if _create_heads_decode_key(r) != want:
        return None
    if not _sharded(t):
        _note(
            r,
            "shrink: users->2, output HEIGHT_SHARDED on %d cores (USE_ALIGNED_PATH depends on Quasar DRAM alignment)"
            % ncores,
        )
    return r


def _split_qkv_key(rec):
    t = _t(rec, "input_tensor")
    if bool(_lit(rec, "use_falcon7b_backend", False)):
        return ("NlpCreateQkvHeadsFalcon7BProgramFactory",)
    if _sharded(t):
        return ("CreateQKVHeadsProgramFactory", "kv" if _t(rec, "kv_input_tensor") is not None else "fused")
    nq = int(_lit(rec, "num_heads"))
    nkv = int(_lit(rec, "num_kv_heads", nq) or nq)
    kv = _t(rec, "kv_input_tensor")
    W = t["shape"][2]
    hd = W // nq if kv is not None else W // (nq + 2 * nkv)
    transpose = bool(_lit(rec, "transpose_key", True))
    if hd % TILE:
        return ("RowMajorFallback(subtile_head_dim)", "kv" if kv else "fused")
    seq_blocks = t["shape"][0] * _pad(t["shape"][1]) // TILE
    hp = (nq + 2 * nkv) > 1 and not transpose and seq_blocks < 32 and kv is None
    return (
        "NlpCreateHeadsDeviceOperation::Interleaved",
        "kv" if kv else "fused",
        "transposeK" if transpose else "noT",
        "head_parallel@8x4" if hp else "seq_parallel@8x4",
    )


def _split_qkv_shrink(rec):
    want = _split_qkv_key(rec)
    t = _t(rec, "input_tensor")
    if _sharded(t):
        return None
    kv = _t(rec, "kv_input_tensor")
    nq = int(_lit(rec, "num_heads"))
    nkv_given = _get(rec, "num_kv_heads") is not None and _lit(rec, "num_kv_heads", None) is not None
    nkv = int(_lit(rec, "num_kv_heads", nq) or nq)
    hd = t["shape"][2] // nq if kv is not None else t["shape"][2] // (nq + 2 * nkv)
    # head counts only change loop trip counts: try 1 head (head_dim kept, so the subtile/tile path holds) first
    head_opts = [(nq, nkv)]
    if (nq, nkv) != (1, 1) and t["shape"][2] % (nq + (0 if kv is not None else 2 * nkv)) == 0:
        head_opts.insert(0, (1, 1))
    for (q_h, kv_h), S in itertools.product(head_opts, (32, 64, 1024, 2048)):
        r = copy.deepcopy(rec)
        t2 = copy.deepcopy(t)
        t2["shape"] = [1, S, hd * q_h if kv is not None else hd * (q_h + 2 * kv_h)]
        _set(r, "input_tensor", t2)
        if kv is not None:
            kv2 = copy.deepcopy(kv)
            kv2["shape"] = [1, S, 2 * hd * kv_h]
            _set(r, "kv_input_tensor", kv2)
        if (q_h, kv_h) != (nq, nkv):
            _set(r, "num_heads", {"k": "lit", "v": q_h})
            if nkv_given:
                _set(r, "num_kv_heads", {"k": "lit", "v": kv_h})
            r["outs"] = []
        if _split_qkv_key(r) == want:
            return r
    return None


# ---- rotary ----
def _rope_llama_key(rec):
    t, cos, tm = _t(rec, "input_tensor"), _t(rec, "cos_cache"), _t(rec, "trans_mat")
    if bool(_lit(rec, "is_decode_mode", False)):
        return ("RotaryEmbeddingLlamaMultiCoreSharded",)
    B, nh, S, hd = t["shape"]
    seq_t = _pad(S) // TILE
    nc = TARGET_GRID[0] * TARGET_GRID[1]
    bpf = min(B, nc)
    spf = min(nc // bpf, seq_t)
    seq_per_core = -(-seq_t // spf)
    idle = nc // (bpf * spf)
    hpf = min(nh, idle) if idle >= 4 else 1
    hpc = -(-nh // hpf)
    rows = seq_per_core * hpc
    freq_per_head = cos["shape"][1] == nh
    cs_sh = _mem_of(cos).get("layout") == "HEIGHT_SHARDED"
    tm_sh = _mem_of(tm).get("layout") == "HEIGHT_SHARDED"
    if cs_sh or tm_sh:
        reload_ = rows > 8 or freq_per_head or cs_sh
        full = cs_sh and _shard_ncores(cos) == nc
        rm = cs_sh and (_mem_of(cos)["shard"]["orientation"] == "ROW_MAJOR")
        cs_reload = cs_sh and (
            seq_per_core > 1 or not full or not rm or bpf > 1 or seq_t > _pad(cos["shape"][2]) // TILE
        )
        tm_global = tm_sh and _shard_ncores(tm) == nc
        return (
            "RotaryEmbeddingLlamaMultiCorePrefillSharded",
            "reload@8x4" if reload_ else "noreload@8x4",
            "freq_per_head" if freq_per_head else "bcast_heads",
            "cos_sh" if cs_sh else "cos_I",
            "cs_reload@8x4" if cs_reload else "cs_fast@8x4",
            "tm_global@8x4" if tm_global else "tm_accessor@8x4",
        )
    return (
        "RotaryEmbeddingLlamaMultiCore",
        "reload@8x4" if (rows > 8 or freq_per_head) else "noreload@8x4",
        "freq_per_head" if freq_per_head else "bcast_heads",
    )


def _rope_llama_shrink(rec):
    want = _rope_llama_key(rec)
    t, cos, sin, tm = (_t(rec, n) for n in ("input_tensor", "cos_cache", "sin_cache", "trans_mat"))
    if want[0] == "RotaryEmbeddingLlamaMultiCoreSharded":
        B, hd = 2, t["shape"][3]
        r = copy.deepcopy(rec)
        x = copy.deepcopy(t)
        x["shape"] = [1, B, t["shape"][2], hd]
        x["mem"] = _hshard(B, [_pad(t["shape"][2]), hd])
        _set(r, "input_tensor", x)
        for nm, src in (("cos_cache", cos), ("sin_cache", sin)):
            c = copy.deepcopy(src)
            c["shape"] = [1, B, TILE, hd]
            c["mem"] = _hshard(B, [TILE, hd])
            _set(r, nm, c)
        m = copy.deepcopy(tm)
        m["shape"] = [1, 1, TILE * B, TILE]
        m["mem"] = _hshard(B, [TILE, TILE])
        _set(r, "trans_mat", m)
        om = _get(rec, "memory_config")
        if isinstance(om, dict) and om.get("shard"):
            om2 = _hshard(B, [_pad(t["shape"][2]), hd])
            om2["k"] = "mem"
            _set(r, "memory_config", om2)
        return r if _rope_llama_key(r) == want else None
    if want[0] == "RotaryEmbeddingLlamaMultiCorePrefillSharded":
        return None
    hd = t["shape"][3]
    fph = cos["shape"][1] == t["shape"][1]
    # "reload" needs rows = seq_per_core * heads_per_core > 8 on the 8x4 model; e.g. S=288 (9 seq tiles -> 2 idle
    # cores/batch, heads not split) with 9 heads gives rows 9 at ~166K elements, far below S=9216.
    cands = itertools.product([1, 2, 4, 9, 16], [32, 64, 128, 288, 1056, 8224, 9216, 10240])
    for nh, S in sorted(cands, key=lambda c: c[0] * c[1]):
        r = copy.deepcopy(rec)
        x = copy.deepcopy(t)
        x["shape"] = [1, nh, S, hd]
        _set(r, "input_tensor", x)
        for nm, src in (("cos_cache", cos), ("sin_cache", sin)):
            c = copy.deepcopy(src)
            c["shape"] = [1, nh if fph else 1, S, hd]
            _set(r, nm, c)
        if _rope_llama_key(r) == want:
            return r
    return None


def _rope_fused_key(rec):
    q, k = _t(rec, "q_input_tensor"), _t(rec, "k_input_tensor")
    rm = q.get("layout") == "ROW_MAJOR" and k.get("layout") == "ROW_MAJOR"
    return ("RotaryEmbeddingLlamaFusedQKProgramFactory", "row_major_QK" if rm else "tile_QK")


def _rope_fused_shrink(rec):
    want = _rope_fused_key(rec)
    q, k, cos, sin, tm = (
        _t(rec, n) for n in ("q_input_tensor", "k_input_tensor", "cos_cache", "sin_cache", "trans_mat")
    )
    r = copy.deepcopy(rec)
    hd = q["shape"][3]
    for nm, src, x0 in (("q_input_tensor", q, 0), ("k_input_tensor", k, 1)):
        x = copy.deepcopy(src)
        x["shape"] = [1, 1, src["shape"][2], hd]
        x["mem"] = _hshard(1, list(_mem_of(src)["shard"]["shape"]), x0=x0)
        _set(r, nm, x)
    for nm, src in (("cos_cache", cos), ("sin_cache", sin)):
        c = copy.deepcopy(src)
        c["shape"] = [1, 2] + list(src["shape"][2:])
        c["mem"] = _hshard(2, list(_mem_of(src)["shard"]["shape"]))
        _set(r, nm, c)
    m = copy.deepcopy(tm)
    m["shape"] = [1, 1, 2 * TILE, TILE]
    m["mem"] = _hshard(2, [TILE, TILE])
    _set(r, "trans_mat", m)
    _note(r, "shrink: batch 1 -> Q on core (0,0), K on core (1,0); cos/sin/trans_mat repeated over 2 cores")
    return r if _rope_fused_key(r) == want else None


def _rope_hf_key(rec):
    t = _t(rec, "input_tensor")
    om = _get(rec, "memory_config")
    out_sh = (isinstance(om, dict) and om.get("layout", "INTERLEAVED") != "INTERLEAVED") if om else _sharded(t)
    dec = bool(_lit(rec, "is_decode_mode", False))
    return (
        "RotaryEmbeddingHfMultiCoreSharded" if dec else "RotaryEmbeddingHfMultiCore",
        "inSh" if _sharded(t) else "inI",
        "outSh" if out_sh else "outI",
    )


def _rope_key(rec):
    t = _t(rec, "input_tensor")
    om = _get(rec, "memory_config")
    out_sh = (isinstance(om, dict) and om.get("layout", "INTERLEAVED") != "INTERLEAVED") if om else _sharded(t)
    tok = _lit(rec, "token_index", None)
    return (
        "RotaryEmbeddingProgramFactory",
        "single_tile" if t["shape"][-1] // TILE == 1 else "multi_tile",
        "decode(token_idx)" if tok is not None else "prefill",
        "inSh" if _sharded(t) else "inI",
        "outSh" if out_sh else "outI",
    )


def _rope_generic_shrink(rec, keyfn):
    want = keyfn(rec)
    t = _t(rec, "input_tensor")
    if _sharded(t):
        return None
    cos, sin = _t(rec, "cos_cache"), _t(rec, "sin_cache")
    hd = t["shape"][-1]
    r = copy.deepcopy(rec)
    x = copy.deepcopy(t)
    x["shape"] = list(t["shape"][:-4]) + [1, 1, min(t["shape"][-2], 64), hd]
    _set(r, "input_tensor", x)
    for nm, src in (("cos_cache", cos), ("sin_cache", sin)):
        if src is None:
            continue
        c = copy.deepcopy(src)
        c["shape"] = list(src["shape"][:-2]) + [max(64, min(src["shape"][-2], 128)), hd]
        c["shape"] = [1] * (len(c["shape"]) - 2) + c["shape"][-2:]
        _set(r, nm, c)
    tok = _lit(rec, "token_index", None)
    if tok is not None:
        _set(r, "token_index", {"k": "lit", "v": min(int(tok), 63)})
    return r if keyfn(r) == want else None


# ---- caches ----
def _paged_update_key(rec):
    cache, inp = _t(rec, "cache_tensor"), _t(rec, "input_tensor")
    pt = _t(rec, "page_table")
    if _get(rec, "mesh_coords") is not None and _lit(rec, "mesh_coords", None) is not None:
        fac = "PagedUpdateCacheMeshWorkloadFactory"
    else:
        fac = "PagedUpdateCacheProgramFactory"
    return (
        fac,
        "idxT" if _t(rec, "update_idxs_tensor") is not None else "idxList",
        ("paged", "pt_u16" if (pt and pt["dtype"] == "UINT16") else "pt_i32") if pt else "unpaged",
        "fp32cache" if cache["dtype"] == "FLOAT32" else "non_fp32_cache",
    )


def _paged_update_shrink(rec):
    want = _paged_update_key(rec)
    cache, inp, pt, idx = (_t(rec, n) for n in ("cache_tensor", "input_tensor", "page_table", "update_idxs_tensor"))
    if pt is not None and _sharded(pt):
        return None
    if not isinstance(_mem_of(inp).get("shard"), dict):
        return None  # interleaved or symbolic ("... default") input shard: already decode-sized, keep as recorded
    B, hd = 2, inp["shape"][3]
    nkv = cache["shape"][1]
    r = copy.deepcopy(rec)
    x = copy.deepcopy(inp)
    x["shape"] = [1, B, inp["shape"][2], hd]
    x["mem"] = _hshard(B, list(_mem_of(inp)["shard"]["shape"]), buffer=_mem_of(inp)["buffer"])
    _set(r, "input_tensor", x)
    c = copy.deepcopy(cache)
    if pt is not None:
        bs = cache["shape"][2]
        c["shape"] = [B * 4, nkv, bs, hd]
        p2 = copy.deepcopy(pt)
        p2["shape"] = [B, 4]
        _set(r, "page_table", p2)
    else:
        c["shape"] = [1 if _lit(rec, "share_cache", False) else B, nkv, 128, hd]
    _set(r, "cache_tensor", c)
    if idx is not None:
        i2 = copy.deepcopy(idx)
        i2["shape"] = [B]
        _set(r, "update_idxs_tensor", i2)
    ul = _get(rec, "update_idxs")
    if isinstance(ul, dict) and isinstance(ul.get("v"), list) and ul["v"]:
        _set(r, "update_idxs", {"k": "lit", "v": [min(int(v), 100) for v in (ul["v"] * B)[:B]]})
    return r if _paged_update_key(r) == want else None


def _paged_fused_key(rec):
    i1, i2 = _t(rec, "input_tensor1"), _t(rec, "input_tensor2")
    mesh = _lit(rec, "mesh_coords", None) is not None
    tiled = i1.get("layout") == "TILE"
    fac = (
        ("PagedTiled" if tiled else "PagedRowMajor")
        + "FusedUpdateCache"
        + ("MeshWorkload" if mesh else "Program")
        + "Factory"
    )
    idx, pt = _t(rec, "update_idxs_tensor"), _t(rec, "page_table")
    rpu = int(_lit(rec, "rows_per_user", 1) or 1)
    return (
        fac,
        ("idxT", "dram" if _mem_of(idx)["buffer"] == "DRAM" else "l1") if idx else "idxList",
        ("paged", "dram" if _mem_of(pt)["buffer"] == "DRAM" else "l1") if pt else "unpaged",
        "multi_row" if (tiled and rpu > 1) else "single_row",
        "fp32cache" if _t(rec, "cache_tensor1")["dtype"] == "FLOAT32" else "non_fp32_cache",
    )


def _paged_fused_shrink(rec):
    want = _paged_fused_key(rec)
    pt, idx = _t(rec, "page_table"), _t(rec, "update_idxs_tensor")
    if (pt is not None and _sharded(pt)) or (idx is not None and _sharded(idx)):
        return None
    r = copy.deepcopy(rec)
    B = 1
    for nm, cnm, x0 in (("input_tensor1", "cache_tensor1", 0), ("input_tensor2", "cache_tensor2", 1)):
        inp, cache = _t(rec, nm), _t(rec, cnm)
        x = copy.deepcopy(inp)
        x["shape"] = [1, B] + list(inp["shape"][2:])
        x["mem"] = _hshard(B, list(_mem_of(inp)["shard"]["shape"]), x0=x0, buffer=_mem_of(inp)["buffer"])
        _set(r, nm, x)
        c = copy.deepcopy(cache)
        if pt is not None:
            c["shape"] = [B * 4] + list(cache["shape"][1:])
        else:
            c["shape"] = [B, cache["shape"][1], 128, cache["shape"][3]]
        _set(r, cnm, c)
    if pt is not None:
        p2 = copy.deepcopy(pt)
        p2["shape"] = [B, 4]
        _set(r, "page_table", p2)
    if idx is not None:
        i2 = copy.deepcopy(idx)
        i2["shape"] = [B]
        _set(r, "update_idxs_tensor", i2)
    ul = _get(rec, "update_idxs")
    if isinstance(ul, dict) and isinstance(ul.get("v"), list) and ul["v"]:
        _set(r, "update_idxs", {"k": "lit", "v": [min(int(v), 100) for v in ul["v"][:B]]})
    _note(r, "shrink: 1 user; input1 on core (0,0), input2 on core (1,0)")
    return r if _paged_fused_key(r) == want else None


def _paged_fill_key(rec):
    mesh = _lit(rec, "mesh_coords", None) is not None
    return (
        "PagedFillCacheMeshWorkloadFactory" if mesh else "PagedFillCacheProgramFactory",
        "batch_idx_T" if _t(rec, "batch_idx_tensor") is not None else "batch_idx_lit",
        "valid_seq_len" if _t(rec, "valid_seq_len_tensor") is not None else "full_seq",
    )


def _paged_fill_shrink(rec):
    want = _paged_fill_key(rec)
    cache, inp, pt = _t(rec, "cache_tensor"), _t(rec, "input_tensor"), _t(rec, "page_table")
    r = copy.deepcopy(rec)
    bs = cache["shape"][2]
    S = max(64, bs)
    nkv = inp["shape"][1]
    x = copy.deepcopy(inp)
    x["shape"] = [1, nkv, S, inp["shape"][3]]
    _set(r, "input_tensor", x)
    maxb = max(8, S // bs)
    c = copy.deepcopy(cache)
    c["shape"] = [2 * maxb, cache["shape"][1], bs, cache["shape"][3]]
    _set(r, "cache_tensor", c)
    p2 = copy.deepcopy(pt)
    p2["shape"] = [2, maxb]
    _set(r, "page_table", p2)
    if _lit(rec, "batch_idx", 0):
        _set(r, "batch_idx", {"k": "lit", "v": 1})
    bit = _t(rec, "batch_idx_tensor")
    if bit is not None:
        # one batch index per input batch row (paged_fill_cache_device_operation.cpp validate)
        b2 = copy.deepcopy(bit)
        b2["shape"] = [x["shape"][0]]
        _set(r, "batch_idx_tensor", b2)
    if _t(rec, "valid_seq_len_tensor") is not None:
        _note(r, "shrink: valid_seq_len_tensor value must be <= %d" % S)
    return r if _paged_fill_key(r) == want else None


def _kv_key(rec, fill):
    inp, cache = _t(rec, "input_tensor"), _t(rec, "cache_tensor")
    return (
        "FillCacheMultiCoreProgramFactory" if fill else "UpdateCacheMultiCoreProgramFactory",
        "inSh" if _sharded(inp) else "inI",
        "fp32cache" if cache["dtype"] == "FLOAT32" else "non_fp32_cache",
    )


def _kv_shrink(rec, fill):
    want = _kv_key(rec, fill)
    inp, cache = _t(rec, "input_tensor"), _t(rec, "cache_tensor")
    if _sharded(inp):
        return None
    r = copy.deepcopy(rec)
    hd = cache["shape"][3]
    nh = cache["shape"][1]
    c = copy.deepcopy(cache)
    c["shape"] = [min(cache["shape"][0], 2), nh, 128, hd]
    _set(r, "cache_tensor", c)
    x = copy.deepcopy(inp)
    if fill:
        x["shape"] = [1, nh, 64, hd]
        if (_lit(rec, "batch_idx", 0) or 0) > 1:
            _set(r, "batch_idx", {"k": "lit", "v": 1})
        if _lit(rec, "update_idx", 0) or 0:
            _set(r, "update_idx", {"k": "lit", "v": 32})
    else:
        x["shape"] = [1, nh, _pad(min(inp["shape"][2], c["shape"][0])), hd]
        _set(r, "update_idx", {"k": "lit", "v": min(int(_lit(rec, "update_idx", 0) or 0), 127)})
    _set(r, "input_tensor", x)
    return r if _kv_key(r, fill) == want else None


# --------------------------------------------------------------------------------------------
# dispatch
# --------------------------------------------------------------------------------------------
def _key_dispatch(rec):
    kind, var = _kind(rec)
    if kind == "sdpa":
        return _sdpa_key(rec)
    if kind == "decode":
        return _decode_key(rec)
    if kind == "joint":
        return _joint_key(rec)
    if kind == "sparse":
        return _sparse_key(rec)
    if kind == "sparse_msa":
        return _sparse_msa_key(rec)
    if kind == "multidev":
        return (var, "multi_device(see CCL inventory)")
    if kind == "create_heads":
        return _create_heads_key(rec)
    if kind == "create_q_split":
        return _create_heads_key(rec, q_split=int(_lit(rec, "split_head_dim")))
    if kind == "create_heads_decode":
        return _create_heads_decode_key(rec)
    if kind == "concat_heads":
        return _concat_heads_key(rec)
    if kind == "concatenate_heads":
        return _concat_heads_key(rec, wrapper=True)
    if kind == "concat_heads_decode":
        return _concat_heads_decode_key(rec)
    if kind == "split_qkv":
        return _split_qkv_key(rec)
    if kind == "rope_llama":
        return _rope_llama_key(rec)
    if kind == "rope_fused_qk":
        return _rope_fused_key(rec)
    if kind == "rope_hf":
        return _rope_hf_key(rec)
    if kind == "rope":
        return _rope_key(rec)
    if kind == "paged_update":
        return _paged_update_key(rec)
    if kind == "paged_fused_update":
        return _paged_fused_key(rec)
    if kind == "paged_fill":
        return _paged_fill_key(rec)
    if kind == "kv_fill":
        return _kv_key(rec, True)
    if kind == "kv_update":
        return _kv_key(rec, False)
    raise KeyError(rec.get("op"))


def _ring_distributed_shrink(rec):
    """ring_distributed SDPA: no fabric (each device computes its own balanced Q chunks); ring_size only picks the
    ring id (program_factory.cpp:52-69: ring_size must equal a mesh dim) and the chunk offsets, which are numeric.
    ring_size must stay even (device_operation.cpp:47), so the smallest ring is 2 on a [1, 2] mesh. The sequence
    keeps the same per-device chunk count: S = (S / (2 * ring)) * 2 * 2 (validate :218-242)."""
    if not rec.get("op", "").endswith("ring_distributed_scaled_dot_product_attention"):
        return None
    rec = copy.deepcopy(rec)

    def is_t(t):
        return isinstance(t, dict) and t.get("k") == "t"

    ring = _lit(rec, "ring_size")
    if not isinstance(ring, int) or ring <= 2 or ring % 2:
        return None
    q = (rec.get("args") or [None])[0]
    if not is_t(q):
        return None
    s_old = q["shape"][2]
    if s_old % (2 * ring):
        return None
    s_new = (s_old // (2 * ring)) * 4
    for t in (rec.get("args") or [])[:3] + list(rec.get("outs") or []):
        if is_t(t) and t["shape"][2] == s_old:
            t["shape"] = list(t["shape"][:2]) + [s_new] + list(t["shape"][3:])
    rec["kwargs"]["ring_size"] = {"k": "lit", "v": 2}
    m = list((rec.get("mesh") or {}).get("shape") or [1, 1])
    rec.setdefault("mesh", {})["shape"] = [1, 2]
    if rec.get("ccl") is not None:
        rec["ccl"].update(cluster_axis=1, ring_size=2)
    _note(rec, f"shrink: ring_size {ring} -> 2, mesh {m} -> [1, 2], seq {s_old} -> {s_new} (same chunks per device)")
    return rec


def _shrink_dispatch(rec):
    kind, var = _kind(rec)
    return {
        "sdpa": _sdpa_shrink,
        "decode": _decode_shrink,
        "joint": _joint_shrink,
        "sparse": lambda r: _sparse_shrink(r, "q"),
        "sparse_msa": lambda r: _sparse_shrink(r, "q"),
        "multidev": _ring_distributed_shrink,
        "create_heads": _create_heads_shrink,
        "create_q_split": lambda r: _create_heads_shrink(r, q_split=int(_lit(r, "split_head_dim"))),
        "create_heads_decode": _create_heads_decode_shrink,
        "concat_heads": _concat_heads_shrink,
        "concatenate_heads": lambda r: _concat_heads_shrink(r, wrapper=True),
        "concat_heads_decode": _concat_heads_decode_shrink,
        "split_qkv": _split_qkv_shrink,
        "rope_llama": _rope_llama_shrink,
        "rope_fused_qk": _rope_fused_shrink,
        "rope_hf": lambda r: _rope_generic_shrink(r, _rope_hf_key),
        "rope": lambda r: _rope_generic_shrink(r, _rope_key),
        "paged_update": _paged_update_shrink,
        "paged_fused_update": _paged_fused_shrink,
        "paged_fill": _paged_fill_shrink,
        "kv_fill": lambda r: _kv_shrink(r, True),
        "kv_update": lambda r: _kv_shrink(r, False),
    }[kind](rec)


def kernel_key(record):
    if _kind(record) is None:
        return ("UNKNOWN_OP", record.get("op"))
    if _has_expr(record.get("args")) or _has_expr(record.get("kwargs")):
        return (_kind(record)[0], "UNRESOLVED")
    try:
        return _key_dispatch(record)
    except (KeyError, TypeError, IndexError, ValueError, ZeroDivisionError, AttributeError) as e:
        return (_kind(record)[0], "UNMODELED", type(e).__name__)


# Ops whose Quasar validate() accepts MX dtypes, and for which argument(s):
# paged_update_cache_device_operation.cpp:47-52, paged_fused_update_cache_device_operation.cpp:68-73 (cache only;
# the update inputs must be FLOAT32/BFLOAT16, :324 / :240). Every other op in this family rejects MX
# (e.g. quasar sdpa_decode validate :40-44 allows only BFLOAT16 on Quasar; quasar sdpa validate :40 BF16/BFP8/BFP4).
MX_DTYPE = "MXFP8_E4M3"
_MX_ARGS = {"paged_update": ("cache_tensor",), "paged_fused_update": ("cache_tensor1", "cache_tensor2")}


def _replace_bfp(rec, use_mx):
    """Replace block-float dtypes in place. Returns (n_mx, n_bf16)."""
    mx_names = _MX_ARGS.get(_kind(rec)[0], ()) if use_mx else ()
    mx_ids = set()
    for nm in mx_names:
        t = _t(rec, nm)
        if t is not None and t.get("layout", "TILE") == "TILE":
            mx_ids.add(id(t))
    n_mx = n_bf = 0
    for v in list(rec.get("args") or []) + list((rec.get("kwargs") or {}).values()):
        for t in v.get("v") if isinstance(v, dict) and v.get("k") == "tlist" else [v]:
            if isinstance(t, dict) and t.get("k") == "t" and t.get("dtype") in BFP:
                if id(t) in mx_ids:
                    t["dtype"] = MX_DTYPE
                    n_mx += 1
                else:
                    t["dtype"] = "BFLOAT16"
                    n_bf += 1
    return n_mx, n_bf


def _max_extent_ok(rec):
    for v in list(rec.get("args") or []) + list((rec.get("kwargs") or {}).values()):
        mem = (
            v.get("mem")
            if isinstance(v, dict) and v.get("k") == "t"
            else (v if isinstance(v, dict) and v.get("k") == "mem" else None)
        )
        sh = mem.get("shard") if mem else None
        if isinstance(sh, dict) and isinstance(sh.get("grid"), list) and sh["grid"]:
            bb = _grid_bbox(sh["grid"])
            if bb[2] >= MAX_X or bb[3] >= MAX_Y:
                return False
        if isinstance(v, dict) and v.get("k") == "cfg":
            g = (v.get("fields") or {}).get("compute_with_storage_grid_size")
            if g and (g[0] > MAX_X or g[1] > MAX_Y):
                return False
    return True


def shrink(record):
    rec = copy.deepcopy(record)
    if _kind(rec) is None:
        _note(rec, "shrink: op not handled by sdpa kernel_keys")
        return rec
    if _has_expr(rec.get("args")) or _has_expr(rec.get("kwargs")):
        return rec
    want = kernel_key(rec)
    if "UNMODELED" in want:
        _note(rec, "shrink: key not modeled for this record")
        return rec
    try:
        out = _shrink_dispatch(rec)
    except (KeyError, TypeError, IndexError, ValueError, ZeroDivisionError, AttributeError) as e:
        out = None
        _note(rec, "shrink: error %s" % type(e).__name__)
    if out is None or kernel_key(out) != want or not _max_extent_ok(out):
        if _max_extent_ok(rec):
            _note(rec, "shrink: no smaller config found that preserves the key; kept original (fits 8x4)")
        else:
            _note(rec, "shrink: cannot fit 8x4 while preserving kernel_key; kept original")
        out = rec
    trial = copy.deepcopy(out)
    n_mx, n_bf = _replace_bfp(trial, use_mx=True)
    if n_mx or n_bf:
        if kernel_key(trial) == want:
            out = trial
            if n_bf:
                _note(
                    out,
                    "shrink: block-float -> BFLOAT16 (op rejects MX on Quasar; MXFP8_E4M3 only for paged cache tensors)",
                )
        else:
            trial = copy.deepcopy(out)
            _replace_bfp(trial, use_mx=False)
            if kernel_key(trial) == want:
                out = trial
                _note(out, "shrink: block-float -> BFLOAT16 (MXFP8_E4M3 would change kernel_key)")
            else:
                diff = set(kernel_key(trial)) ^ set(want)
                out = trial
                out["key_changed_by_dtype"] = True
                _note(out, "shrink: block-float -> BFLOAT16 CHANGES kernel_key (Quasar has no BFP): %s" % diff)
    if out is not rec and out.get("outs") and _kind(out)[0] in _INPLACE_CACHE_KINDS:
        # The cache ops return the cache they update: the recorded outs keep the unshrunk shape and dtype.
        out["outs"] = []
        _note(out, "shrink: outs dropped (in-place cache op returns the shrunk cache)")
    return out


_INPLACE_CACHE_KINDS = ("paged_update", "paged_fused_update", "paged_fill", "kv_fill", "kv_update")


# --------------------------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------------------------
if __name__ == "__main__":
    T = _tensor

    def R(op, args, kwargs=None, notes=""):
        return {"op": op, "args": args, "kwargs": kwargs or {}, "notes": notes, "confidence": "resolved"}

    def lit(v):
        return {"k": "lit", "v": v}

    def pcfg(grid, q, k, ea=None, mcph=16):
        return _mk_cfg(
            "SDPAProgramConfig",
            {
                "compute_with_storage_grid_size": list(grid),
                "sub_core_grids": None,
                "q_chunk_size": q,
                "k_chunk_size": k,
                "exp_approx_mode": ea,
                "max_cores_per_head_batch": mcph,
            },
        )

    def mem(layout="INTERLEAVED", buffer="DRAM", grid=None, shape=None):
        return {
            "k": "mem",
            "layout": layout,
            "buffer": buffer,
            "shard": None if grid is None else {"grid": grid, "shape": shape, "orientation": "ROW_MAJOR"},
        }

    SD = "ttnn.transformer.scaled_dot_product_attention"
    cases = {}
    # ---- prefill SDPA ----
    cases["sdpa"] = [
        R(
            SD,
            [T([1, 32, 4096, 128]), T([1, 8, 4096, 128], "BFLOAT8_B"), T([1, 8, 4096, 128], "BFLOAT8_B")],
            {"is_causal": lit(True), "program_config": pcfg((8, 8), 256, 256, False)},
        ),  # llama prefill 4k
        R(
            SD,
            [T([1, 32, 128, 128]), T([1, 8, 128, 128]), T([1, 8, 128, 128])],
            {"is_causal": lit(True), "program_config": pcfg((8, 8), 64, 64, False)},
        ),  # llama prefill 128
        R(
            SD,
            [T([1, 16, 12288, 64]), T([1, 16, 12288, 64]), T([1, 16, 12288, 64])],
            {"is_causal": lit(False), "scale": lit(0.125), "program_config": pcfg((8, 4), 256, 256, False)},
        ),  # qwen-vl vision
        R(
            SD,
            [T([1, 16, 1000, 64]), T([1, 16, 1000, 64]), T([1, 16, 1000, 64])],
            {"is_causal": lit(False), "program_config": pcfg((8, 8), 128, 128)},
        ),  # padded non-causal
        R(
            SD,
            [T([1, 64, 128, 64]), T([1, 8, 128, 64]), T([1, 8, 128, 64])],
            {
                "is_causal": lit(True),
                "sliding_window_size": lit(128),
                "attention_sink": T([1, 64, 1, 1]),
                "program_config": pcfg((8, 8), 128, 128),
            },
        ),  # gpt-oss sliding + sink
        R(
            SD,
            [T([1, 8, 1024, 256]), T([1, 4, 1024, 256]), T([1, 4, 1024, 256])],
            {
                "is_causal": lit(False),
                "attn_mask": T([1, 1, 1024, 1024], "BFLOAT4_B"),
                "program_config": pcfg((8, 8), 256, 256),
            },
        ),  # gemma masked
        R(
            SD,
            [T([1, 8, 1024, 256]), T([1, 4, 1024, 256]), T([1, 4, 1024, 256])],
            {"is_causal": lit(False), "attn_mask": T([1, 8, 1024, 1024]), "program_config": pcfg((8, 8), 256, 256)},
        ),  # full-head mask
        R(
            SD, [T([1, 24, 4096, 128]), T([1, 24, 4096, 128]), T([1, 24, 4096, 128])], {"is_causal": lit(False)}
        ),  # no program config (default chunks 32, device grid)
        R(
            "ttnn.transformer.chunked_scaled_dot_product_attention",
            [
                T([1, 32, 2048, 128]),
                T([1024, 8, 64, 128], "BFLOAT8_B"),
                T([1024, 8, 64, 128], "BFLOAT8_B"),
                T([1, 128], "INT32", "ROW_MAJOR"),
                lit(2048),
            ],
            {"program_config": pcfg((8, 8), 256, 256)},
        ),
        R(
            "ttnn.transformer.scaled_dot_product_attention",
            [T([1, 16, 1024, 80]), T([1, 16, 1024, 80]), T([1, 16, 1024, 80])],
            {
                "is_causal": lit(False),
                "cu_window_seqlens": T([9], "INT32", "ROW_MAJOR"),
                "program_config": pcfg((8, 4), 64, 64),
            },
        ),  # windowed vision
    ]
    # near-duplicates for prefill
    dup_prefill = [
        R(
            SD,
            [T([1, 32, 2048, 128]), T([1, 8, 2048, 128]), T([1, 8, 2048, 128])],
            {"is_causal": lit(True), "program_config": pcfg((8, 8), 256, 256, False)},
        ),
        R(
            SD,
            [T([1, 32, 8192, 128]), T([1, 8, 8192, 128]), T([1, 8, 8192, 128])],
            {"is_causal": lit(True), "program_config": pcfg((8, 8), 128, 256, False)},
        ),
    ]
    # ---- decode ----
    PD = "ttnn.transformer.paged_scaled_dot_product_attention_decode"
    qsh = mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 128])
    cases["decode"] = [
        R(
            PD,
            [
                T([1, 32, 32, 128], mem=qsh),
                T([2048, 8, 64, 128], "BFLOAT8_B"),
                T([2048, 8, 64, 128], "BFLOAT8_B"),
                T([32, 64], "INT32", "ROW_MAJOR"),
            ],
            {
                "cur_pos_tensor": T([32], "INT32", "ROW_MAJOR"),
                "program_config": pcfg((8, 4), 32, 256, False),
                "memory_config": mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 128]),
            },
        ),  # llama70b-ish decode
        R(
            PD,
            [T([1, 1, 8, 128]), T([256, 2, 32, 128]), T([256, 2, 32, 128]), T([1, 256], "INT32", "ROW_MAJOR")],
            {"cur_pos_tensor": T([1], "INT32", "ROW_MAJOR")},
        ),  # default config, batch 1, gqa
        R(
            PD,
            [T([1, 4, 64, 64]), T([512, 8, 64, 64]), T([512, 8, 64, 64]), T([4, 128], "INT32", "ROW_MAJOR")],
            {
                "cur_pos_tensor": T([4], "INT32", "ROW_MAJOR"),
                "sliding_window_size": lit(128),
                "attention_sink": T([64, 32]),
                "program_config": pcfg((8, 4), 32, 64),
            },
        ),  # gpt-oss
        R(
            "ttnn.transformer.scaled_dot_product_attention_decode",
            [T([1, 8, 16, 256]), T([8, 4, 8192, 256]), T([8, 4, 8192, 256])],
            {"cur_pos": lit([100] * 8), "program_config": pcfg((8, 4), 32, 128)},
        ),  # unpaged list pos (gemma)
        R(
            "ttnn.transformer.scaled_dot_product_attention_decode",
            [T([1, 32, 16, 128]), T([1, 8, 4096, 128]), T([1, 8, 4096, 128])],
            {"cur_pos_tensor": T([32], "INT32", "ROW_MAJOR"), "share_cache": lit(True)},
        ),
        R(
            "ttnn.transformer.paged_flash_multi_latent_attention_decode",
            [
                T([1, 4, 16, 576]),
                T([256, 1, 64, 576]),
                {"k": "lit", "v": None},
                lit(512),
                T([4, 64], "INT32", "ROW_MAJOR"),
            ],
            {"cur_pos_tensor": T([4], "INT32", "ROW_MAJOR")},
        ),  # deepseek MLA
        R(
            "ttnn.transformer.scaled_dot_product_attention_decode",
            [T([1, 1, 32, 64]), T([1, 8, 2048, 64]), T([1, 8, 2048, 64])],
            {"is_causal": lit(False), "attn_mask": T([1, 1, 32, 2048]), "program_config": pcfg((8, 4), 32, 64)},
        ),
    ]
    dup_decode = [
        R(
            PD,
            [
                T([1, 32, 32, 128], mem=qsh),
                T([4096, 8, 64, 128]),
                T([4096, 8, 64, 128]),
                T([32, 128], "INT32", "ROW_MAJOR"),
            ],
            {
                "cur_pos_tensor": T([32], "INT32", "ROW_MAJOR"),
                "program_config": pcfg((8, 4), 32, 512, False),
                "memory_config": mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 128]),
            },
        ),
    ]
    # ---- joint ----
    JS = "ttnn.transformer.joint_scaled_dot_product_attention"
    cases["joint"] = [
        R(
            JS,
            [T([1, 24, 4096, 128])] * 3 + [T([1, 24, 512, 128])] * 3,
            {"joint_strategy": lit("rear"), "program_config": pcfg((8, 8), 256, 512)},
        ),  # flux
        R(
            JS,
            [T([1, 24, 4080, 128])] * 3 + [T([1, 24, 333, 128])] * 3,
            {"joint_strategy": lit("rear"), "program_config": pcfg((8, 8), 128, 256)},
        ),  # padded
        R(
            JS,
            [T([1, 40, 8192, 128])] * 3 + [T([1, 40, 128, 128])] * 3,
            {"joint_strategy": lit("rear"), "program_config": pcfg((8, 8), 256, 128, False)},
        ),  # wan
        R(
            JS,
            [T([1, 12, 1024, 64])] * 3 + [T([1, 12, 64, 64])] * 3,
            {"joint_strategy": lit("rear"), "program_config": pcfg((8, 4), 64, 64)},
        ),
        R(
            JS,
            [T([1, 24, 4096, 128], "BFLOAT8_B")] * 3 + [T([1, 24, 512, 128], "BFLOAT8_B")] * 3,
            {"joint_strategy": lit("rear"), "program_config": pcfg((8, 8), 256, 512)},
        ),
        R(
            JS,
            [T([1, 24, 1000, 128])] * 3 + [T([1, 24, 512, 128])] * 3,
            {"joint_strategy": lit("rear"), "program_config": pcfg((8, 8), 128, 128)},
        ),
    ]
    # ---- helpers ----
    cases["helpers"] = [
        R(
            "ttnn.experimental.nlp_create_qkv_heads",
            [T([1, 1, 4096, 6144])],
            {"num_heads": lit(32), "num_kv_heads": lit(8), "transpose_k_heads": lit(False)},
        ),
        R(
            "ttnn.experimental.nlp_create_qkv_heads",
            [T([1, 1, 32, 6144])],
            {"num_heads": lit(32), "num_kv_heads": lit(8), "transpose_k_heads": lit(False)},
        ),
        R(
            "ttnn.experimental.nlp_create_qkv_heads_decode",
            [T([1, 1, 32, 6144])],
            {
                "num_heads": lit(32),
                "num_kv_heads": lit(8),
                "memory_config": mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 128]),
            },
        ),
        R("ttnn.experimental.nlp_concat_heads", [T([1, 32, 4096, 128])]),
        R("ttnn.experimental.nlp_concat_heads", [T([1, 32, 128, 128])]),
        R(
            "ttnn.experimental.nlp_concat_heads_decode",
            [T([1, 32, 32, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 128]))],
            {"num_heads": lit(32)},
        ),
        R("ttnn.transformer.concatenate_heads", [T([1, 16, 1024, 64])]),
        R(
            "ttnn.transformer.split_query_key_value_and_split_heads",
            [T([1, 1024, 3 * 1024])],
            {"num_heads": lit(16), "transpose_key": lit(False)},
        ),
        R(
            "ttnn.experimental.nlp_create_q_heads_split",
            [T([1, 1, 128, 4096])],
            {"num_heads": lit(32), "split_head_dim": lit(64)},
        ),
        R(
            "ttnn.experimental.rotary_embedding_llama",
            [T([1, 32, 4096, 128]), T([1, 1, 4096, 128]), T([1, 1, 4096, 128]), T([1, 1, 32, 32])],
            {},
        ),
        R(
            "ttnn.experimental.rotary_embedding_llama",
            [T([1, 32, 128, 128]), T([1, 1, 128, 128]), T([1, 1, 128, 128]), T([1, 1, 32, 32])],
            {},
        ),
        R(
            "ttnn.experimental.rotary_embedding_llama",
            [
                T([1, 32, 8, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 128])),
                T([1, 32, 32, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 128])),
                T([1, 32, 32, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 128])),
                T([1, 1, 1024, 32], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 32])),
            ],
            {"is_decode_mode": lit(True)},
        ),
        R(
            "ttnn.experimental.rotary_embedding_llama_fused_qk",
            [
                T([1, 8, 8, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 0]], [32, 128])),
                T([1, 8, 8, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 1, 7, 1]], [32, 128])),
                T([1, 16, 32, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 1]], [32, 128])),
                T([1, 16, 32, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 1]], [32, 128])),
                T([1, 1, 512, 32], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 1]], [32, 32])),
            ],
            {},
        ),
        R(
            "ttnn.experimental.rotary_embedding_hf",
            [T([1, 16, 2048, 128]), T([1, 1, 2048, 128]), T([1, 1, 2048, 128])],
            {},
        ),
        R("ttnn.experimental.rotary_embedding", [T([1, 71, 128, 64]), T([1, 1, 2048, 64]), T([1, 1, 2048, 64])], {}),
        R(
            "ttnn.experimental.paged_update_cache",
            [
                T([1024, 8, 64, 128], "BFLOAT8_B"),
                T([1, 32, 32, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 3]], [32, 128])),
            ],
            {"update_idxs_tensor": T([32], "INT32", "ROW_MAJOR"), "page_table": T([32, 32], "INT32", "ROW_MAJOR")},
        ),
        R(
            "ttnn.experimental.paged_fused_update_cache",
            [
                T([1024, 8, 64, 128]),
                T([1, 8, 32, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 0, 7, 0]], [32, 128])),
                T([1024, 8, 64, 128]),
                T([1, 8, 32, 128], mem=mem("HEIGHT_SHARDED", "L1", [[0, 1, 7, 1]], [32, 128])),
            ],
            {"update_idxs_tensor": T([8], "INT32", "ROW_MAJOR"), "page_table": T([8, 128], "INT32", "ROW_MAJOR")},
        ),
        R(
            "ttnn.experimental.paged_fill_cache",
            [T([1024, 8, 64, 128], "BFLOAT8_B"), T([1, 8, 4096, 128], "BFLOAT8_B"), T([32, 128], "INT32", "ROW_MAJOR")],
            {"batch_idx": lit(3)},
        ),
        R("ttnn.fill_cache", [T([32, 8, 2048, 128]), T([1, 8, 1024, 128]), lit(5)], {}),
        R("ttnn.update_cache", [T([32, 8, 2048, 128]), T([1, 8, 32, 128]), lit(77)], {}),
    ]

    fails = 0
    for fam, recs in cases.items():
        for r in recs:
            k0 = kernel_key(r)
            s = shrink(r)
            k1 = kernel_key(s)
            ok = k0 == k1 or s.get("key_changed_by_dtype")
            fails += not ok
            pc = _cfg(s)
            g = pc.get("compute_with_storage_grid_size") if pc else None
            print(
                ("OK  " if ok else "FAIL"),
                fam,
                r["op"].split(".")[-1],
                "grid=%s" % (g,),
                k0[:4],
                ("notes=" + s["notes"]) if s.get("notes") else "",
            )
            assert ok, (k0, k1)
            assert "UNMODELED" not in k0, k0
            assert _max_extent_ok(s)
            assert not any(
                isinstance(t, dict) and t.get("dtype") in BFP for t in list(s["args"]) + list(s["kwargs"].values())
            )
            for nm in _MX_ARGS.get(_kind(s)[0], ()):
                t0 = _t(r, nm)
                if t0 is not None and t0["dtype"] in BFP:
                    assert _t(s, nm)["dtype"] == MX_DTYPE, (nm, _t(s, nm)["dtype"])
    # near-duplicate collapse
    assert kernel_key(cases["sdpa"][0]) == kernel_key(dup_prefill[0]) == kernel_key(dup_prefill[1]), "prefill dup"
    assert kernel_key(cases["decode"][0]) == kernel_key(dup_decode[0]), "decode dup"
    assert kernel_key(cases["joint"][0]) == kernel_key(cases["joint"][4]), "joint bfp dup"
    assert kernel_key(cases["sdpa"][0]) != kernel_key(cases["sdpa"][2]), "causal vs non-causal must differ"
    # granularity: chunk-count / per-core-count / partial-core differences must collapse
    one_chunk = R(
        SD,
        [T([1, 32, 64, 128]), T([1, 8, 64, 128]), T([1, 8, 64, 128])],
        {"is_causal": lit(True), "program_config": pcfg((8, 8), 64, 64, False)},
    )
    assert kernel_key(one_chunk) == kernel_key(cases["sdpa"][0]), "single vs multi K chunk must collapse"
    d_many_heads = R(
        PD,
        [T([1, 1, 8, 128]), T([256, 8, 32, 128]), T([256, 8, 32, 128]), T([1, 256], "INT32", "ROW_MAJOR")],
        {"cur_pos_tensor": T([1], "INT32", "ROW_MAJOR"), "program_config": pcfg((2, 1), 32, 32, mcph=1)},
    )
    assert kernel_key(d_many_heads) == kernel_key(cases["decode"][1]), "heads/core must collapse"
    ch = [r for r in cases["helpers"] if r["op"].endswith(".nlp_concat_heads")]
    assert kernel_key(ch[0]) == kernel_key(ch[1]), "concat head_parallel must collapse"
    # dtype change that alters the key (half-tile needs a BF16 Q) -> BF16 anyway + flag
    hb = R(
        PD,
        [T([1, 1, 8, 128], "BFLOAT8_B"), T([256, 2, 32, 128]), T([256, 2, 32, 128]), T([1, 256], "INT32", "ROW_MAJOR")],
        {"cur_pos_tensor": T([1], "INT32", "ROW_MAJOR")},
    )
    sh = shrink(hb)
    assert sh.get("key_changed_by_dtype") and _t(sh, "input_tensor_q")["dtype"] == "BFLOAT16", sh.get("notes")
    # MX for paged cache tensors
    pu = [r for r in cases["helpers"] if r["op"].endswith("paged_update_cache")][0]
    assert _t(shrink(pu), "cache_tensor")["dtype"] == MX_DTYPE
    # unresolved records
    ur = R(SD, [T([1, 32, 128, 128]), {"k": "expr", "v": "k"}, T([1, 8, 128, 128])])
    assert kernel_key(ur)[1] == "UNRESOLVED" and shrink(ur) == ur
    # small-core check
    big = 0
    for fam, recs in cases.items():
        for r in recs:
            s = shrink(r)
            pc = _cfg(s)
            if pc and pc.get("compute_with_storage_grid_size"):
                gx, gy = pc["compute_with_storage_grid_size"]
                if gx * gy > 2:
                    big += 1
                    print("  >2 cores:", r["op"].split(".")[-1], (gx, gy), kernel_key(r))
    print("all %d cases OK, %d with >2-core program grid" % (sum(len(v) for v in cases.values()), big))
