# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_KF_ATTN_QKS=1 (default OFF, read at call time): qk_heads + paged KV step (tt/qkh_kvstep.qkh_kv_step, program 19 of the
decode layer) and the decode sparse SDPA (tt/sdpa2.sparse_sdpa_v2, with or without its fused post, program 20) as ONE program.

Why: in window / compressed-reader layers the SDPA's key indices and old keys exist before the layer, yet the SDPA program starts only
after program 19 ends. Here the SDPA cores start with program 19's cores and only wait where they read what those cores write:
  * index row t: after the KV_SPLIT KV-step cores of row t have written their slices (they count on semaphore sem_idx of the row's G
    SDPA cores after a write barrier);
  * Q (q_rot row t): before its stock read point (the first QK), after the 14 copy cores and 2 rope cores of row t have counted their
    tile column (sem_q, 16 counts);
  * K slabs: a slab that may hold a pool row written by this program (the ring rows of the user's active rows inside the window, and,
    when a latent is written, every page entry) is requested only after every KV core's writes have landed (each KV core counts at the
    hub KV core after its final write barrier; the hub then multicasts 1 into sem_pool of every SDPA core). Older keys are gathered at once.
Every kernel's arithmetic and its order are the stock ones (same CB pushes in the same order); only waits, signals and placement are
new, so every written value equals the stock path's.

Placement (choose_layout): the SDPA cores keep their stock place (sdpa2 layout from core (0, 0); S2_NORTA_W derives the row from it);
the qk_heads copy / rope cores and the KV cores (idle cores first, then BRISC of the copy cores) take the other cores. qk_heads rows per
core and the KV split are reduced to fit (neither changes a value); the stock two programs run (logged once) when nothing fits.
"""

import os

_LOGGED = set()
# semaphore ids: SDPA cores use 0..G (merge) and G+1..G+3 (sem_idx, sem_q, sem_pool); the hub KV core 1 (count), 2 (word = 1)
SEM_HUB, SEM_ONE = 1, 2
NQSIG = 16  # q_rot tile columns per row: 14 copy cores + 2 rope cores


def enabled():
    return os.environ.get("DSV41_KF_ATTN_QKS", "0") == "1"


def _log_once(msg):
    if msg not in _LOGGED:
        _LOGGED.add(msg)
        print(f"DSV41_KF_ATTN_QKS: {msg}", flush=True)


class _Grid:
    def __init__(self, x, y):
        self.x, self.y = x, y


def _rects(cores):
    """The cores as rectangles (x0, y0, x1, y1): consecutive cores of a grid row, equal spans of consecutive rows merged."""
    rows = {}
    for cx, cy in sorted(set(cores), key=lambda c: (c[1], c[0])):
        spans = rows.setdefault(cy, [])
        if spans and spans[-1][1] == cx - 1:
            spans[-1][1] = cx
        else:
            spans.append([cx, cx])
    rects = []
    for cy in sorted(rows):
        for x0, x1 in rows[cy]:
            for r in rects:
                if r[0] == x0 and r[2] == x1 and r[3] == cy - 1:
                    r[3] = cy
                    break
            else:
                rects.append([x0, cy, x1, cy])
    return [tuple(r) for r in rects]


def s2_cores(gx, gy, S, split, env=os.environ):
    """(G, cores, w) of sdpa2.sparse_sdpa_v2 at this grid: core of (row t, split g) = cores[t * G + g] = (i % w, i // w)."""
    from models.demos.blackhole.deepseek_v41_flash.tt.sdpa2 import _rect_width

    G = max(1, min(int(split), (gx * gy) // S))
    n = S * G
    gw = _rect_width(n, G, _Grid(gx, gy)) if env.get("DSV41_L4_RANGES", "0") == "1" else 0
    w = gw or gx
    return G, [(i % w, i // w) for i in range(n)], w


def choose_layout(gx, gy, T, rows, split, topk_out, env=os.environ):
    """-> (layout, None) or (None, why). layout: G, w (SDPA layout width), s2 (SDPA cores), upc / upr (qk_heads rows per copy / rope
    core), ca / cb (copy / rope cores), kv (KV cores, core i = row i // nsplit, part i % nsplit), nsplit, hub (index into kv), rects
    (the SDPA cores as multicast rectangles)."""
    if rows != T or T > 32 or T < 2:
        return None, f"rows {rows} T {T}"
    G, s2, w = s2_cores(gx, gy, T, split, env)
    if max(c[1] for c in s2) >= gy:
        return None, f"sdpa2 layout off the grid (T {T})"
    taken = set(s2)
    rest = [(x, y) for y in range(gy) for x in range(gx) if (x, y) not in taken]
    upc0 = max(1, min(T, int(env.get("DSV41_QKH_UPC", "8"))))
    upr0 = max(1, min(T, int(env.get("DSV41_QKH_UPR", "4"))))
    cands = []
    if env.get("DSV41_L4_QKH", "0") == "1":
        cands.append((max(1, upc0 // 2), max(1, upr0 // 2)))
    cands.append((upc0, upr0))  # (then the unhalved rows per core: same per-tile arithmetic, fewer cores)
    ns0 = int(env.get("DSV41_L4_KVSPLIT", "0") or 0) or int(env.get("DSV41_KVSTEP_SPLIT", "1"))
    why = f"no layout beside the {len(s2)} SDPA cores (T {T})"
    for upc, upr in cands:
        if upc > 8 or upr > 8:
            continue
        na, nb = 14 * -(-T // upc), 2 * -(-T // upr)
        if na + nb > len(rest):
            why = f"qk_heads {na} + {nb} cores do not fit beside the {len(s2)} SDPA cores (T {T})"
            continue
        ca, cb = rest[:na], rest[na : na + nb]
        free = rest[na + nb :] + ca  # idle cores first, then BRISC of the copy cores
        ns = ns0
        while ns in (4, 8) and rows * ns > len(free):
            ns //= 2
        if ns not in (2, 4, 8) or rows * ns > len(free) or topk_out % (16 * ns):
            why = f"KV split {ns} does not fit ({len(free)} free cores, T {T})"
            continue
        kv = free[: rows * ns]
        return (
            dict(G=G, w=w, s2=s2, upc=upc, upr=upr, ca=ca, cb=cb, kv=kv, nsplit=ns, hub=0, rects=_rects(s2)),
            None,
        )
    return None, why


def hazard_bounds(pos, tok, nq, ring, win, lat, ratio):
    """(hz_lo, hz_nr, hz_lat) as sdpa2_kernels/s2_reader.cpp (S2_QKS) computes them for index row ``tok``: entries [hz_lo, hz_nr)
    and, if hz_lat, every entry >= hz_nr wait for the pool writes. ``pos``: the int32 pos row (negative = inactive)."""
    p = max(int(pos[tok]), 0)
    nr = min(p + 1, win)
    lo = nr
    u0 = (tok // nq) * nq
    for r in range(u0, min(u0 + nq, len(pos))):
        if pos[r] < 0:
            continue
        d = (p - int(pos[r])) % ring
        if d < nr:
            lo = min(lo, nr - 1 - d)
    hz_lat = bool(lat) and any(v >= 0 and (int(v) + 1) % ratio == 0 for v in pos)
    return lo, nr, hz_lat


def cb_bytes(layout, T, topk_out, maxp, post, fp8=True):
    """CB bytes per core set of the fused program (the CBs of every kernel placed on a core; the core sets are disjoint except
    copy + KV). Mirrors the CB lists of qkh_kvstep.qkh_kv_step and sdpa2.sparse_sdpa_v2 (k_chunk 128, W 4)."""
    TILE, D, H, W = 2048, 512, 32, 4
    G = layout["G"]
    kv_b = 1 if fp8 else 2
    k_in_tile = 1088 if fp8 else 2048
    s2 = (
        D * 2
        + TILE * 16
        + D * kv_b * 128
        + k_in_tile * 4 * 16
        + TILE * 3
        + TILE * 4  # QK_IM
        + TILE * 4  # MAX / SUM A, B
        + TILE * 16 * 2  # OUT_A / OUT_B
        + TILE  # CORR
        + TILE * 16 * 2  # OUT_IM / OUT_RM
        + topk_out * 4
        + 32 * 2
        + TILE * 2
        + 32 * 2
        + 16 * 2
        + TILE
        + H * 2
        + TILE * G * W
        + TILE * G * 2
        + TILE * 2
        + TILE * G
    )
    if post is not None:
        s2 += TILE * 2 * 2 + 512
    pos_cb = (T * 4 + 63) // 64 * 64
    upc, upr = layout["upc"], layout["upr"]
    copy = 9 * TILE + upc * TILE
    rope = 9 * TILE + upr * TILE * 3 + TILE
    kvcb = (T * 4 + 63) // 64 * 64 + 16384 + 16384 + (maxp * 4 + 63) // 64 * 64 + 2048 + 1024 + 1024 + topk_out * 4
    kvcb = (kvcb + 63) // 64 * 64
    n_copy_kv = len(set(layout["ca"]) & set(layout["kv"]))
    return {
        "sdpa": (len(layout["s2"]), s2 + pos_cb, s2),
        "copy+kv": (n_copy_kv, copy + kvcb, None),
        "copy": (len(layout["ca"]) - n_copy_kv, copy, None),
        "rope": (len(layout["cb"]), rope, None),
        "kv": (len(layout["kv"]) - n_copy_kv, kvcb, None),
    }


def attend(d, pool, lat, pos, page_table, ids, kvs, *, scale, split, ckc, sink, post, kc=None):
    """qkh_kv_step(d, ...) + sparse_sdpa_v2(q_rot, pool, idx, ...) as one program -> (q_rot, idx, sdpa output), or None (not covered:
    the caller runs the stock programs)."""
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
    from models.demos.blackhole.deepseek_v41_flash.tt import qkh_kvstep as QKF
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_fused import _hash

    md = pool.device()
    grid = md.compute_with_storage_grid_size()
    T, rows = d.T, int(pos.shape[-1])
    only = os.environ.get(
        "DSV41_KF_ATTN_QKS_T", ""
    )  # (optional: the T values to fuse, e.g. "4,6,8,12"; empty = every T that fits)
    if only and str(T) not in only.split(","):
        _log_once(f"stock programs (T {T} not in DSV41_KF_ATTN_QKS_T={only})")
        return None
    ring = int(kvs["ring_rows"])
    if ring < P.WINDOW or rows * 4 > 128:
        _log_once(f"stock programs (ring rows {ring}, rows {rows})")
        return None
    lay, why = choose_layout(int(grid.x), int(grid.y), T, rows, split, int(kvs["topk_out"]))
    if lay is None:
        _log_once(f"stock programs ({why})")
        return None
    G = lay["G"]
    lay.update(sem_idx=G + 1, sem_q=G + 2, sem_pool=G + 3, sem_hub=SEM_HUB, sem_one=SEM_ONE)
    a = QKF.qkh_kv_step(d, pool, lat, pos, page_table, ids, **kvs, qks=lay)
    if a is None:
        return None
    qrot, idx = a["qrot"], a["idx"]
    q32 = ttnn.reshape(qrot, (1, T, 32, 512), (1, T, 32, 512))
    ratio = int(kvs["ratio"])
    b = S2.sparse_sdpa_v2(
        q32,
        pool,
        idx,
        512,
        scale,
        128,
        split,
        ckc,
        sink,
        W=4,
        post=post,
        qks=dict(
            pos=pos,
            rows=rows,
            nq=int(kvs["nq"]),
            ring=ring,
            win=P.WINDOW,
            lat=int(lat is not None and ratio > 0),
            ratio=max(1, ratio),
            kvsplit=lay["nsplit"],
            sem_idx=lay["sem_idx"],
            sem_q=lay["sem_q"],
            sem_pool=lay["sem_pool"],
            nqsig=NQSIG,
            # DSV41_RFL_S2IDX=1 (call time; default off): the SDPA cores build their index entries (s2_reader.cpp S2_SIDX), at
            # T >= DSV41_RFL_S2IDX_T (default 12: at T <= 8 the KV step's row is ready before the core's own build ends, f9)
            sidx=dict(
                ratio=ratio,
                src_off=int(kvs["src_off"]),
                page_tok=P.PAGE_TOKENS,
                page_rows=P.PAGE_ROWS,
                maxp=int(page_table.shape[-1]),
                ring_base=int(kvs["ring_base"]),
                pt=page_table,
                ids=ids if ids is not None else pos,
            )
            if os.environ.get("DSV41_RFL_S2IDX", "0") == "1" and T >= int(os.environ.get("DSV41_RFL_S2IDX_T", "12"))
            else None,
        ),
        kc=kc,
    )
    assert b["cores"] == lay["s2"] and b["G"] == G, "sdpa2 layout differs from kf_attn_qks.s2_cores"
    prog = ttnn.ProgramDescriptor(
        kernels=a["kernels"] + b["kernels"], semaphores=a["sems"] + b["sems"], cbs=a["cbs"] + b["cbs"]
    )
    prog.custom_program_hash = _hash(0xA7C, a["key"], b["key"])
    io = []
    for t in a["io"] + b["io"]:
        if not any(t is u for u in io):
            io.append(t)
    ttnn.generic_op(io, prog)
    return qrot, idx, b["out"]


def kind_ok(T, owner):
    """DSV41_KF_ATTN_QKS_GATE (default 'kind'): the fused program wins at T <= 8 on every layer and at T = 12 on layers that write no latent
    (window / compressed readers); at T = 12 / 16 owner layers run the KV step on half the split and lose, T = 16 readers gain < 1 us
    [M kf_attn runs/one_qks_s2]. 'all' = every T the layout fits; 'r16' = as 'kind' plus the T = 16 readers (B=16 k=3).
    """
    gate = os.environ.get("DSV41_KF_ATTN_QKS_GATE", "kind")
    if gate == "all":
        return True
    if gate == "r16":
        return T <= 8 or (T <= 16 and not owner)
    return T <= 8 or (T <= 12 and not owner)


def attend_layer(layer, d, lat, st, ids, kvs):
    """``_PagedMixin._paged_attend`` from the Deferred q on, for the sdpa2 tile-q path: the fused program, then the stock tail
    (same deallocations, same return values). None when not covered (the caller runs the stock path)."""
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused as AF
    from models.demos.blackhole.deepseek_v41_flash.tt import fz_sdpa_kc as _FZKC
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2
    from models.demos.blackhole.deepseek_v41_flash.tt.attention import NH

    T = layer.T
    if not kind_ok(T, lat is not None):
        _log_once(f"stock programs (gate: T {T}, {'owner' if lat is not None else 'reader / window'} layer)")
        return None
    split = int(os.environ.get("DSV41_SPARSE_SPLIT", "0"))
    if not (
        split > 1
        and T > 1
        and os.environ.get("DSV41_SPARSE_SPLIT_QTILE", "1") == "1"
        and os.environ.get("DSV41_SDPA2") == "1"
    ):
        _log_once(f"stock programs (not the sdpa2 tile-q path: split {split} T {T})")
        return None
    ckc = layer._ckc_sp_call()
    post = None
    if T <= 32 and AF.flag("DSV41_ATTN_POSTFUSE") and S2.post_ok(T, ckc) and "Ch" in st and "nSh" in st:
        post = dict(
            c=st["Ch"],
            s=st["nSh"],
            nh=NH,
            compact=layer._skin_on() and os.environ.get("DSV41_SKINNY_COMPACT", "1") == "1",
        )
    r = attend(
        d,
        layer.kv.pool,
        lat,
        st["pos"],
        layer.kv.page_table,
        ids,
        kvs,
        scale=layer.scale,
        split=split,
        ckc=ckc,
        sink=layer.sp_sink,
        post=post,
        kc=_FZKC.kc_arg(layer),
    )
    if r is None:
        return None
    _, idx, o = r
    ttnn.deallocate(idx)
    if post is not None:
        layer._s2post_out = o
        return o
    if T <= 32 and AF.flag("DSV41_ATTN_POSTFUSE"):
        return o
    return ttnn.to_layout(ttnn.permute(o, (0, 2, 1, 3)), ttnn.TILE_LAYOUT)  # [1,T,32,512]
