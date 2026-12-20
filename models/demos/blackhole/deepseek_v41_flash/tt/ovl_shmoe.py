# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The shared expert inside moe_compute's program (DSV41_OVL_SHMOE=1, call time; default off).

Today the router and the shared expert are one program (tt/router_shared.py, 21.5 us at B=8: the router from L1, then the shared
expert's 4.7 MB stream on the 8 DRAM-bank cores), and moe_compute starts after it with ~12 us of routing bookkeeping (indices, mapping,
counts) before its expert stream, the DRAM idle. The shared expert needs only the FFN front's h and its partial is read by moe_tail, so
with the switch the router runs alone and SkinnyShared runs as a guest inside moe_compute's program (ttnn set_moe_compute_guest) on 8
worker cores moe_compute leaves idle: its stream lands under moe_compute's start-up instead of in front of it.

Same kernels, same weights per bank (reads by bank id, any core may issue them), same per-bank order and compute: the partial is
bit-identical. Changes: the cores (no DENSE_RECT spans, so no idle span core can fall on a moe core), the CB ids (moe_compute keeps
c_0 / c_1 / c_20 on every core: its output shard), the NoC virtual channels (timing only).

L1 on a guest core during moe_compute: the 655,360 B output shard sits under the lowest live L1 (1,233,088 B above the base at B=8),
so 577,728 B of CB room against SkinnyShared's 501,248 (T <= 8) / 611,840 (T 9..16, does NOT fit: T <= 8 only unless the room grows).
tt-metal rejects a clash at enqueue (no silent overlap).
"""

import os

import ttnn

# 19 CB ids clear of moe_compute's ids on every core (c_0, c_1 and c_20, the output shard's views)
CB_IDS = tuple(i for i in range(2, 22) if i != 20)
_PENDING = {}


def binding():
    try:
        cx = ttnn._ttnn.operations.experimental.ccl_experimental
        return cx if hasattr(cx, "set_moe_compute_guest") and hasattr(cx, "moe_compute_used_cores") else None
    except AttributeError:
        return None


_SAID = set()


def _say(msg):
    if msg not in _SAID:
        _SAID.add(msg)
        print(f"OVL_SHMOE {msg}", flush=True)


def enabled(T):
    if os.environ.get("DSV41_OVL_SHMOE", "0") == "1" and binding() is None:
        _say("off: these ttnn libraries have no set_moe_compute_guest binding")
    return (
        os.environ.get("DSV41_OVL_SHMOE", "0") == "1"
        and T <= int(os.environ.get("DSV41_OVL_SHMOE_MAXT", "8"))
        and os.environ.get("DSV41_ROUTER_SHARED", "0") == "1"
        and os.environ.get("DSV41_SKINNY_SHARED") == "1"
        and binding() is not None
    )


def pick_cores(bank, used, grid):
    """one guest core per DRAM bank (bank order), the free core nearest to that bank's reader core; ties: lower row, then lower column"""
    free = [(x, y) for y in range(grid[1]) for x in range(grid[0]) if (x, y) not in used]
    out = []
    for bx, by in bank:
        c = min((c for c in free if c not in out), key=lambda c: (abs(c[0] - bx) + abs(c[1] - by), c[1], c[0]))
        out.append(c)
    return out


def used_cores(md, cfg, w2):
    """the cores moe_compute runs kernels on (ttnn's own core selection for this call's ring), mux cores included"""
    kw = cfg.compute.model_dump()
    mux = kw.get("mux_core_range_set") or ttnn.CoreRangeSet([])
    tp = int(kw["output_height_shard_dim"])
    ht = 5120 // 32
    dp = next(d for d in (4, 3, 2, 1) if ht % d == 0)
    ring = int(w2.shape[0]) if len(w2.shape) == 6 else 0
    crs = binding().moe_compute_used_cores(md, tp, dp, 5120, mux, ring)
    used = set()
    for r in crs.ranges():
        for x in range(r.start.x, r.end.x + 1):
            for y in range(r.start.y, r.end.y + 1):
                used.add((x, y))
    return used


def post(md, sk, h, T, out):
    """the layer: the next moe_compute on ``md`` carries SkinnyShared(h) -> out as its guest"""
    _PENDING[id(md)] = (sk, h, T, out)


def take(md):
    return _PENDING.pop(id(md), None)


def guest_program(sk, h, T, out, cores):
    MT = 1 if T <= 8 else 2
    cc = [ttnn.CoreCoord(x, y) for x, y in cores]
    return sk._program(cc, h, MT, out, rect=False, cb_ids=CB_IDS)


def arm(md, cfg, w2):
    """moe_block, right before moe_compute: hand the pending shared expert to the op as its guest (None when nothing is pending)"""
    got = take(md)
    if got is None:
        return None
    sk, h, T, out = got
    from models.demos.blackhole.deepseek_v41_flash.tt import bank_place as BP

    key = (id(md), T)
    cores = _CORES.get(key)
    if cores is None:
        g = md.compute_with_storage_grid_size()
        bank = [(c.x, c.y) for c in BP.front_cores(md)]
        cores = pick_cores(bank, used_cores(md, cfg, w2), (int(g.x), int(g.y)))
        _CORES[key] = cores
    prog = guest_program(sk, h, T, out, cores)
    binding().set_moe_compute_guest(prog)
    _say(f"guest T={T} cores {cores}")
    return out


_CORES = {}
