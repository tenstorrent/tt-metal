# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Static checks of a RoutedExperts program (fused/moe/program.py) for the mock tests: no board, nothing runs.

cb_audit    every circular buffer of the program has exactly one producing and one consuming kernel on a core (the
            pack thread publishes its OWN count of pushed tiles: a second producer makes tiles vanish for the
            consumer, whose wait then never ends). The buffer ids are read from each kernel's compile-time
            arguments, so it is the descriptor that is checked, whatever options built it.
feed_audit  for a union of U slots (n_plain of them plain), released or not: per compute kernel and buffer the tiles
            its unpack side waits for and the tiles its data-movement kernel pushes, each from that kernel's own
            loop as written in kernels/*.cpp (the two sides compute their counts separately on the device: the
            reader from the control words, compute from its mailbox). They must be equal: a compute kernel left
            waiting on a buffer nobody fills is not recovered by the operation timeout.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from .layout import K_TILES

GATE_UP_KB = 48  # program.py


def _roles(kernel):
    """(buffers the kernel pushes into, buffers it consumes: pops or only waits on), or None for a kernel that
    touches no circular buffer's counters (the hubs take addresses only)."""
    name = Path(str(kernel.kernel_source)).name
    ct = [int(v) for v in kernel.compile_time_args]
    if name == "stream_reader.cpp":
        return {ct[0]}, set()
    if name == "gate_up_writer.cpp":  # [cb_x, cb_meta, cb_ctl, cb_part, cb_out, ..]: x counted in, partials taken
        return {ct[0]}, {ct[4]}
    if name in ("gate_up_compute.cpp", "gate_up_compute_hifi.cpp", "router_compute.cpp", "router_compute_hifi.cpp"):
        return {ct[2]}, {ct[0], ct[1]}  # [cb_x, cb_w, cb_out, ..]
    if name == "finish_writer.cpp":  # [cb_meta, cb_part, cb_sc, cb_act_out, cb_act, ..]
        return {ct[1], ct[2]}, {ct[3]}
    if name == "finish_compute.cpp":  # [cb_part, cb_sc, cb_act, ..]
        return {ct[2]}, {ct[0], ct[1]}
    if name == "down_writer.cpp":  # [cb_meta, cb_ctl, cb_act, cb_out, ..]
        return {ct[2]}, {ct[3]}
    if name in ("down_compute.cpp", "down_compute_hifi.cpp"):  # [cb_act, cb_w, cb_out, ..]
        return {ct[2]}, {ct[0], ct[1]}
    if name == "router_writer.cpp":  # [cb_x, cb_ctl, cb_out, ..]
        return {ct[0]}, {ct[2]}
    if name in ("hub.cpp", "hub_router.cpp", "mlp_hub.cpp"):
        return None
    raise AssertionError(f"cb_audit does not know {name}")


MOE_KERNELS = {p.name for p in (Path(__file__).parent / "kernels").glob("*.cpp")} | {"mlp_hub.cpp"}


def cb_audit(desc):
    """[(core, buffer, producers, consumers)] over the MoE kernels of ``desc`` (a composed program's kernels of other
    pieces are skipped: their buffers are on their own cores); raises on a buffer without exactly one producer and
    one consumer."""
    table = {}
    for kernel in desc.kernels:
        name = Path(str(kernel.kernel_source)).name
        if name not in MOE_KERNELS:
            continue
        roles = _roles(kernel)
        if roles is None:
            continue
        for kind, ids in zip(("push", "pop"), roles):
            for core in ttnn.corerange_to_cores(kernel.core_ranges):
                for cb in ids:
                    table.setdefault(((core.x, core.y), cb), {"push": [], "pop": []})[kind].append(name)
    rows = [(core, cb, v["push"], v["pop"]) for (core, cb), v in sorted(table.items())]
    bad = [r for r in rows if len(r[2]) != 1 or len(r[3]) != 1]
    assert not bad, f"circular buffers without exactly one producer and one consumer: {bad[:6]}"
    return rows


def feed_audit(op, U, n_plain=None, released=True):
    """[(kernel, core kind, buffer, tiles waited for, tiles pushed)] for a union of U slots; raises when a compute
    kernel waits for more than its producer pushes, or a producer pushes weight tiles nobody takes."""
    P, S, NF, G = op.share.P, op.share.S, op.NF, op.G
    pb, terms = op.share.pb, op.plain_terms
    n_plain = op.n_plain if n_plain is None else n_plain
    U = U if released else 0  # (a core that saw no release works on an empty union)
    first_plain = U - n_plain if U > n_plain else 0
    # plain_early (a chip with plain slots): they are the FIRST slots, and a core's plain item is streamed and (gate |
    # up) computed before the release; "released False" is then "x came, the release did not": the gate | up cores
    # still take their plain item, and a down core's plain blocks stay in its ring (its reader never waits for room
    # for them: a static assert of stream_reader.cpp)
    early = bool(getattr(op, "plain_early", False)) and op.n_plain > 0
    if early:
        if n_plain != op.n_plain or (released and U < n_plain):
            return []  # (not a union this chip's hub builds)
        is_plain = lambda slot: slot < n_plain
    else:
        is_plain = lambda slot: slot >= first_plain
    item_blocks = op.share.piece_k // GATE_UP_KB
    g_block_tiles = GATE_UP_KB * 2
    rows = []

    # gate | up core with index j of its bank (the same for every bank); 0xFFFF: an idle core of the rectangle
    total = U * pb
    for j in list(range(G)) + [0xFFFF]:
        idle = j == 0xFFFF
        work = [] if (j >= total or idle) else list(range(j, total, G))
        blocks = lambda v: terms * item_blocks if is_plain(v // pb) else item_blocks
        reader = sum(blocks(v) * g_block_tiles for v in work)  # stream_reader.cpp
        n_items = (total - j + G - 1) // G if total > j else 0  # gate_up_writer.cpp -> the mailboxes
        if early and not idle and j < n_plain * pb:  # the plain item, taken before the release whatever follows
            n_items = max(n_items, 1)
            reader = max(reader, blocks(j) * g_block_tiles)
        compute_w = sum(blocks(j + it * G) * GATE_UP_KB * 2 for it in range(n_items))  # gate_up_compute*.cpp
        kind = "idle" if idle else f"index {j}"
        rows.append(("gate_up_compute", kind, "cb_x", K_TILES if n_items else 0, K_TILES if released or early else 0))
        rows.append(("gate_up_compute", kind, "cb_w", compute_w, reader))
        # (plain_early without a release: the plain item's partial sums stay in the output buffer, nobody waits)
        rows.append(
            ("gate_up_writer", kind, "cb_out", 2 * len(work), 2 * (n_items if released or not early else len(work)))
        )

    # finisher f: slots f, f + NF, ..
    for f in range(NF):
        n_slots = (U - f + NF - 1) // NF if U > f else 0
        n_units = n_slots * P
        rows.append(
            ("finish_compute", f"f{f}", "cb_part", n_units * 2 * S, n_units * 2 * S)
        )  # finish_writer.cpp pushes
        rows.append(("finish_compute", f"f{f}", "cb_sc", n_slots, n_slots))  # every unit, a timeout included
        rows.append(("finish_writer", f"f{f}", "cb_act_out", n_units, n_units))

    # down core (every working core the same), and an idle one
    for idle in (False, True):
        u = 0 if idle else U
        n_terms = lambda i: terms if is_plain(i) else 1
        compute_w = sum(n_terms(i) * op.cols * P for i in range(u))  # down_compute*.cpp
        reader = 0 if idle else sum(n_terms(i) * op.cols * P for i in range(U))  # stream_reader.cpp (returns when idle)
        if early and not released:
            reader = compute_w  # (the plain blocks read before the release are left in the ring: see above)
        kind = "idle" if idle else "working"
        rows.append(
            ("down_compute", kind, "cb_act", u * P, u * P)
        )  # down_writer.cpp pushes P per slot, timed out or not
        rows.append(("down_compute", kind, "cb_w", compute_w, reader))
        rows.append(("down_writer", kind, "cb_out", op.cols if u else 0, op.cols if u else 0))
    bad = [r for r in rows if r[3] != r[4] and not (r[2] == "cb_x" and r[3] <= r[4])]
    assert not bad, f"U={U} n_plain={n_plain} released={released}: a buffer is not fed as it is consumed: {bad}"
    return rows


def router_feed_audit(op, x_arrived=True):
    """The router cores' buffers: (kernel, buffer, waited for, pushed). x_arrived False: the hub's start word never
    came (router_writer.cpp's bounded wait ran out). Without router_prefetch the reader's item count is that word
    and compute returns at once; with it the reader streams every block whatever happens and compute takes every
    block (ROUTER_DRAIN)."""
    r = 1 if x_arrived else 0
    rb, kb, _, _ = op._router_ring()  # the reader's block, compute's (K tiles a matmul call)
    stream = 1 if op.router_prefetch else r
    rows = [
        ("router_compute", "cb_x", K_TILES * r, K_TILES * r),  # router_writer.cpp pushes x when it saw the start
        ("router_compute", "cb_w", (K_TILES // kb) * kb * stream, (K_TILES // rb) * rb * stream),
        ("router_writer", "cb_out", r, r),
    ]
    bad = [row for row in rows if row[2] != row[3]]
    assert not bad, bad
    if op.router_prefetch:
        # the ring holds whole blocks of the reader and of compute, and the two cannot wait for each other: with p
        # tiles pushed and not yet taken, the reader waits (cb_reserve_back of 4 of its blocks, 64 tiles) only while
        # p > ring - 64 and compute (cb_wait_front of its block: 48, or 32) only while p < that: both at once needs
        # ring < 64 + compute's block
        assert op.router_prefetch % rb == 0 and op.router_prefetch % kb == 0 and K_TILES % kb == 0
        assert op.router_prefetch >= 64 + kb, op.router_prefetch
    return rows
