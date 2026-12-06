# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Is the SP4 batch run-to-run deterministic, and does anything in the process change that?  (``--sp4-det N1,N2``; gate R found host#1 != host#2 tokens for SP4 + 16 decode steps after an identical old reset.)

No decode between the two batches of a pair: per prompt length n, ``reps`` x (``prefill_batch`` = reset + SP4, then the first tokens and a per-lane digest of EVERY state tensor on every device).
  ``order="feed_first"`` (the gate / sweep order, default): decode feed of the first n (captures every trace) + a window, then phase A, then a replay-only window, then phase B.  The persistent tensors SP4 creates
  lazily (``MeshIO._const``) are allocated in phase A, i.e. AFTER the captures, and every replay of the window between A and B can overwrite whatever aliases a trace intermediate.
``order="sp4_first"`` (the product order, the control): phase A before any trace is captured, then the feed (captures) + a window, then phase B.  The lazy tensors exist before the captures.
Per n: A pair equal?  B pair equal?  A#1 vs B#1 equal?
  A pair differs            -> SP4 itself is not deterministic (stale / uninitialised scratch through the padded rows: compare n = 64 with n = 128, which has no padding);
  A pair equal, B differs   -> something SP4 keeps across batches is changed by the decode traces / captures (persistent tensors allocated after the captures aliasing trace intermediates);
  everything equal          -> not SP4 (the decode or the reset side).
A difference names the first differing tensor, device and lane (``first``) and the count of differing tensors per kind (``kinds``).
The lazily created persistent tensors of ``MeshIO._const`` (the QSA owner flags ``_flag_rows`` per pair / width, ``MeshSeams.sel``) are logged per round (count, new keys, shapes, addresses), and their
CONTENT is digested after phase A, after the feed + window and after phase B: ``consts_changed`` = keys whose bits changed = direct evidence that a decode replay overwrote them (aliasing).
"""

import hashlib
import random

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry, persist_guard, reset_gate

SHOW = 6
LANE_AXIS = {
    "gdn_state": 1,
    "gdn_ring": 2,
    "qsa_kv": 1,
    "qsa_idx": 0,
    "qsa_ring": 1,
    "ple_slot": 2,
    "ple_state": 2,
}  # lane (or pool slot) axis of the logical tensor, by kind


def kind(name: str) -> str:
    return name.split(".", 1)[-1].rstrip("0123456789")


def digest_lanes(name: str, x) -> tuple:
    """(digest of the tensor, non-zero bit patterns, [digest per lane / pool slot]) of one device's copy."""
    ax = LANE_AXIS.get(kind(name))
    if ax is None or ax >= x.dim():
        return (*reset_gate.digest(x), [])
    lanes = [reset_gate.digest(x.select(ax, i))[0] for i in range(x.shape[ax])]
    return hashlib.blake2b("".join(lanes).encode(), digest_size=8).hexdigest(), reset_gate.digest(x)[1], lanes


def snapshot(model) -> dict:
    return {name: [digest_lanes(name, x) for x in reset_gate.shards(t)] for name, t in reset_gate.state_tensors(model)}


def consts(io) -> dict:
    """The lazily created persistent tensors of the SP4 ``MeshIO``: key -> (shape, address, per-device digests of the CONTENT)."""
    return {
        repr(k): (tuple(t.shape), t.buffer_address(), [reset_gate.digest(x)[0] for x in reset_gate.shards(t)])
        for k, t in getattr(io, "_const", {}).items()
    }


def _cmp(x, y) -> dict | str:
    """Compare two rounds ``(first tokens, snapshot)``: 'equal' or what differs (first tensor / device / lane, per-kind counts)."""
    if x == y:
        return "equal"
    bad = [k for k in x[1] if x[1][k] != y[1].get(k)]
    kinds = {}
    for k in bad:
        kinds[kind(k)] = kinds.get(kind(k), 0) + 1
    first = None
    if bad:
        k = bad[0]
        dev = next(d for d, (a, b) in enumerate(zip(x[1][k], y[1][k])) if a != b)
        a, b = x[1][k][dev], y[1][k][dev]
        first = dict(tensor=k, device=dev, lanes=[i for i, (p, q) in enumerate(zip(a[2], b[2])) if p != q][:8])
    return dict(first_tokens_differ=x[0] != y[0], n_differing=len(bad), kinds=kinds, first=first, differing=bad[:SHOW])


def run(model, driver, io, ns, *, seed=0, steps=16, reps=2, order="feed_first", rec=print) -> dict:
    B = model.opts.live
    prompts = {
        n: [[random.Random(f"{seed}/{n}/{u}").randrange(1000, 150000) for _ in range(n)] for u in range(B)] for n in ns
    }
    rounds, seen = {}, set(getattr(io, "_const", {}))

    def phase(tag):
        nonlocal seen
        for n in ns:
            for i in range(reps):
                pf = entry.prefill_batch(model, prompts[n], driver=driver, io=io, mode_="sp4", strict=True)
                rounds[tag, n, i] = (list(pf.first), snapshot(model))
                now = set(getattr(io, "_const", {}))
                new = {repr(k): (tuple(io._const[k].shape), io._const[k].buffer_address()) for k in now - seen}
                seen = now
                rec(ev="sp4_det_round", B=B, phase=tag, n=n, rep=i, first=rounds[tag, n, i][0], consts_total=len(now), consts_new=new,
                    nonzero_tensors=sum(any(nz for _, nz, _ in v) for v in rounds[tag, n, i][1].values()))  # fmt: skip

    if order not in ("feed_first", "sp4_first"):
        raise ValueError(order)
    if order == "feed_first":
        entry._feed_plain(model, prompts[ns[0]], io)  # captures every trace variant (n >= 36)
        entry._decode_window(model, io, ns[0], steps)
    phase("A")
    c_a = consts(io)  # content right after phase A (no replay since they were created)
    if order == "sp4_first":
        entry._feed_plain(model, prompts[ns[0]], io)
    entry._decode_window(model, io, ns[0], steps)  # replays every captured trace
    c_w = consts(io)
    phase("B")
    c_b = consts(io)
    changed = lambda p, q: sorted(k for k in p if k in q and (p[k][2] != q[k][2] or p[k][1] != q[k][1]))  # noqa: E731
    cells = {
        n: dict(
            A=_cmp(rounds["A", n, 0], rounds["A", n, 1]),
            B=_cmp(rounds["B", n, 0], rounds["B", n, 1]),
            AB=_cmp(rounds["A", n, 0], rounds["B", n, 0]),
        )
        for n in ns
    }
    v = dict(
        ev="sp4_det_verdict", B=B, ns=list(ns), order=order, cells=cells,
        sp4_deterministic=all(c["A"] == "equal" and c["B"] == "equal" for c in cells.values()),
        stable_across_decode=all(c["AB"] == "equal" for c in cells.values()),
        consts={k: dict(shape=s, addr=a) for k, (s, a, _) in c_b.items()},
        consts_changed_by_feed_and_window=changed(c_a, c_w), consts_changed_by_phase_b=changed(c_w, c_b),
        persist_late=[f"{w}: {k}" for w, k in persist_guard.LATE],  # persistent allocations after a trace capture seen by the tripwire (must be empty)
    )  # fmt: skip
    rec(**v)
    return v
