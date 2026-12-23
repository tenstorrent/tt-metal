# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""lane rf-phost: single served non-final P keys captured at boot (DSV41_PH_ONE_KEYS, default empty = nothing; read once in the capture
pass, before the main size's hit extras so they rank first in the trace region).

The served traffic asks two non-final 5120 keys that no boot warm request produces (phost/runs/nf_keys_per_B.txt):
  bsel   a continued chunk deep in a long prompt, where the indexer's block-select path is on (kv_len >= INDEXER_BLOCK_SELECT_MIN:
         chunk starts >= ~522,240): key 'cont', bsel=True, ring -1, decoder windows masked + kept (a mid-request chunk). B=16 AgentX
         asks it ~311 times an hour; it runs eager (117 vs 76 ms traced).
  cont0  the first piece of an APC hit at a start class 0 whose suffix is longer than a chunk: key 'cont', bsel=False, ring -1, windows
         (()) (the junk hit's own prefix computed the decoder rows [h - 128, h), as the served hit restored with part B). ~64 / 18 asks
         an hour at B=16 / 8, eager 168 ms.
Each item is one junk request whose pieces run with the capture pass OFF except the one piece that asks the key, so it takes only that
key's trace memory (and the pieces' own replays / eager runs before it). Items: comma list of names; DSV41_PH_BSEL_AT (default 522240)
moves the bsel chunk's start (a multiple of the chunk). The capture is the same capture as every other P key: the replay is the eager
chunk's programs (bit-exact by construction; the lane's probe checks it served)."""

import os
import time

import torch

ITEMS = ("bsel", "cont0")


def one_keys():
    """the DSV41_PH_ONE_KEYS items, in the order given (unknown names are an error)"""
    v = [x.strip() for x in os.environ.get("DSV41_PH_ONE_KEYS", "").split(",") if x.strip()]
    bad = [x for x in v if x not in ITEMS]
    if bad:
        raise ValueError(f"DSV41_PH_ONE_KEYS: unknown item(s) {bad} (known: {ITEMS})")
    return v


def plan(item, cs):
    """-> (h, n, cap_lo) of an item's junk request: the hit point h (0: a cold request), its length n, the start of the one piece that
    captures"""
    cs = int(cs)
    if item == "bsel":
        at = int(os.environ.get("DSV41_PH_BSEL_AT", "522240"))
        assert at % cs == 0 and at > 0, f"DSV41_PH_BSEL_AT {at}: a positive multiple of the chunk {cs}"
        return 0, at + cs + cs + 1536, at  # (the captured chunk is a mid chunk: a full chunk after it, then the tail)
    if item == "cont0":
        h = 2 * cs
        return h, h + cs + cs + 1536, h
    raise ValueError(item)


def run_item(w, user, item, halos, id0):
    """one item's junk request on the wire ``w`` (PoneBackend) during its capture pass. -> (keys added, trace MiB a bank added, s)"""
    from models.demos.blackhole.deepseek_v41_flash.tt.p_apc import part_layers
    from models.demos.blackhole.deepseek_v41_flash.tt.pone_wire import piece_ends

    t0 = time.perf_counter()
    rt = w.p.runtime
    ts = getattr(rt, "ptraces", None)
    keys0 = set(getattr(ts, "traces", {}) or {})
    mib0 = w._trace_mib()
    cs = int(w.csize)
    h, n, cap_lo = plan(item, cs)
    if n > int(rt.config.max_seq_len):
        w.log(f"pone wire: one key {item}: request of {n} tokens > max_seq_len {rt.config.max_seq_len}: skipped")
        return 0, 0.0, 0.0
    ids = torch.full((n,), int(id0), dtype=torch.long)
    rid = f"pone-wire-onekey-{item}"
    cap0 = getattr(rt, "ptrace_capture", False)
    try:
        rt.ptrace_capture = False
        if h > 0:  # (the hit's prefix: its own request, nothing captured)
            w.begin(user, f"{rid}-prefix", 0, h, True)
            w._warm_pieces(user, ids, 0, h, False, halos)
            w.first([user], False)
            got = w.begin(user, rid, h, n, True)
            if got != h:
                raise RuntimeError(f"pone wire: one key {item}: junk request at {h} began at {got}")
            built = [int(L) for L in rt.layer_ids]
            part_b = [L for L in built if L in set(part_layers()["B"])] if w.decoder else []
            w.seed_history(user, ids, h)
            w.carry_restored(user, "A", h, w._part_a())
            if part_b:
                w.carry_restored(user, "B", h, part_b)
        else:
            w.begin(user, rid, 0, n, True)
        lo = h
        ends = piece_ends(n, w.R, start=lo, chunk=cs) if w.decoder else range(lo + cs, n + cs, cs)
        hit = False
        for hi in ends:
            hi = min(int(hi), n)
            rt.ptrace_capture = bool(cap0) and lo == cap_lo and hi == lo + cs
            hit = hit or rt.ptrace_capture
            w.chunk(user, ids, lo, hi, cs, hi == n, None, False)
            lo = hi
        rt.ptrace_capture = False
        w.first([user], False)
        w.m.release_user(user)
        getattr(w.m, "tap_n", {}).pop(int(user), None)
        if not hit:
            w.log(f"pone wire: one key {item}: no full chunk at {cap_lo} in the request's pieces: nothing captured")
    finally:
        rt.ptrace_capture = cap0
    new = set(getattr(ts, "traces", {}) or {}) - keys0
    rt.ph_one_keys = getattr(rt, "ph_one_keys", set()) | new
    return len(new), w._trace_mib() - mib0, time.perf_counter() - t0


def run(w, user, halos):
    """every DSV41_PH_ONE_KEYS item, logged one line each (keys, MiB a bank, seconds of boot). -> items run"""
    items = one_keys()
    free_min = float(os.environ.get("DSV41_PFOPT_HIT_FREE_MIN", "4"))
    for i, item in enumerate(items):
        if w._trace_free_mib() < free_min:
            w.log(
                f"pone wire: one key {item}: trace region free {w._trace_free_mib():.1f} < {free_min} MiB/bank: skipped"
            )
            continue
        k, mib, s = run_item(w, user, item, halos, id0=7001 + i)
        w.log(f"pone wire: one key {item}: {k} key(s), {mib:.2f} MiB/bank trace region, {s:.1f} s of boot")
    return len(items)
