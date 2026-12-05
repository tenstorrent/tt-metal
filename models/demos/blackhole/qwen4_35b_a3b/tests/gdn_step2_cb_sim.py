# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Circular-buffer protocol simulator of one ``gdn_step2`` core (b2-gdn/WP1_DESIGN.md section 5): the three RISCs' CB operations
transcribed from reader.cpp / writer.cpp / compute.cpp (cross-RISC and compute-local CBs of the new design; the unchanged compute-local
scratch of the 1-row kernel is not modelled), run by a scheduler that blocks every op exactly like the hardware CB API:

  reserve_back(n)  blocks until capacity - (pushed - popped) >= n;  push_back(n): pushed += n;
  wait_front(n)    blocks until (pushed - popped) >= n;             pop_front(n): popped += n;

A run ends in COMPLETE (all three RISCs finished), DEADLOCK (every unfinished RISC is blocked; the blocked ops are reported) or an
error: CORRUPTION (the aliased-views check below), BALANCE (a CB is not empty at the end, other than the documented never-popped
ones) or UNDERSIZE (an op asks for more pages than the CB holds, which can never be satisfied).

Alias views: several CB ids over one L1 allocation (S0: cb_state + cb_smm; S1: cb_snew + cb_outs + cb_s1c; S2: cb_snew2 + cb_outs2; the
NoC-1 tails likewise) keep INDEPENDENT fifo pointers, so they only address the same bytes while every view does the same N-page
operations per item.  Each group tracks which view-slot (unit pages, ring of depth slots) holds which item: a `produce` view's reserve
needs the slot dead in all views, a `use` / `wait` on any view must find the slot holding the item that view expects.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

HEAD_TILES, QKV_TILES, STATE_TILES = 4, 12, 16


class Stuck(Exception):
    pass


class Corruption(Exception):
    pass


@dataclass
class CB:
    name: str
    cap: int
    pushed: int = 0
    popped: int = 0
    group: "Group | None" = None
    producer: bool = False
    kind: str = ""  # the data (producer) this view reads / produces
    may_overwrite: tuple = ()  # kinds whose data this producer may overwrite once their consumers are `done` with it

    @property
    def occ(self):
        return self.pushed - self.popped


@dataclass
class Group:
    """One allocation viewed by several CBs: ``depth`` slots of ``unit`` pages.  A slot can hold several KINDS of data over time (footprint
    mode: S0 and then S2 in the same pages); each kind has its own consumer views."""

    name: str
    unit: int
    depth: int
    views: list = field(default_factory=list)
    tag: dict = field(default_factory=dict)  # (slot, kind) -> item index it holds
    live: dict = field(default_factory=dict)  # slot -> {view name: kind} that still have to pop it
    used: dict = field(default_factory=dict)  # slot -> views that declared their last read of the data (`done`)

    def slot(self, pages):
        return (pages // self.unit) % self.depth

    def consumers(self, kind):
        return [v.name for v in self.views if v.kind == kind]


def make_cbs(items, split, out_split, depth_in, depth_s1, depth_s2, s2_in_s0=False, outg_shared=False, qkv_cap=12):
    cbs = {}

    def plain(name, cap):
        cbs[name] = CB(name, cap)

    # reader -> compute front end (whole-kernel buffers), row A and row B
    for name, cap in (("p", 12), ("s", 36), ("t", 48), ("p2", 12), ("scaler", 2), ("ab", 2), ("ab2", 2), ("dtna", 2), ("z", 4), ("z2", 4),
                      ("w", 4), ("gall", 2), ("gall2", 2), ("decay", 2), ("beta", 2), ("decay2", 2), ("beta2", 2), ("mask", 2),
                      ("qkv", qkv_cap), ("qkv2", qkv_cap), ("convsum", 4), ("qrow", 4), ("krow", 4), ("kcol", 4), ("qrow2", 4),
                      ("krow2", 4), ("kcol2", 4), ("vread", 4), ("deltab", 4), ("osend", 4), ("osend2", 4), ("om", 4), ("om2", 4),
                      ("outg", 4)):  # fmt: skip
        plain(name, cap)
    if not outg_shared:
        plain("outg2", 4)

    def alias(group_name, unit, depth, views):
        """views: (name, kind, is_producer, may_overwrite)."""
        g = Group(group_name, unit, depth)
        for name, kind, producer, overwrite in views:
            cbs[name] = CB(name, unit * depth, group=g, producer=producer, kind=kind, may_overwrite=overwrite)
            g.views.append(cbs[name])

    a, b = STATE_TILES - split, STATE_TILES - out_split
    if s2_in_s0:
        assert not split and not out_split and depth_s2 == depth_in
        alias("S0", a, depth_in, (("state", "S0", True, ()), ("smm", "S0", False, ()), ("snew2", "S2", True, ("S0",)),
                                  ("outs2", "S2", False, ())))  # fmt: skip
    else:
        alias("S0", a, depth_in, (("state", "S0", True, ()), ("smm", "S0", False, ())))
        alias("S2", b, depth_s2, (("snew2", "S2", True, ()), ("outs2", "S2", False, ())))
    alias("S1", b, depth_s1, (("snew", "S1", True, ()), ("outs", "S1", False, ()), ("s1c", "S1", False, ())))
    if split:
        alias("S0b", split, depth_in, (("stateb", "S0", True, ()), ("smmb", "S0", False, ())))
    if out_split:
        alias(
            "S1b",
            out_split,
            depth_s1,
            (("snewb", "S1", True, ()), ("outsb", "S1", False, ()), ("s1cb", "S1", False, ())),
        )
        alias("S2b", out_split, depth_s2, (("snew2b", "S2", True, ()), ("outs2b", "S2", False, ())))
    return cbs


class Sim:
    def __init__(self, cbs):
        self.cbs = cbs

    # an op is (kind, cb name, n [, item]); kinds: reserve push wait pop use
    def ready(self, op):
        kind, name, n = op[:3]
        cb = self.cbs[name]
        if n > cb.cap:
            raise Stuck(f"UNDERSIZE: {kind} {name} {n} pages > capacity {cb.cap}")
        if kind == "reserve":
            return cb.cap - cb.occ >= n
        if kind == "wait":
            return cb.occ >= n
        return True

    def do(self, op):
        kind_op, name, n = op[:3]
        cb = self.cbs[name]
        g = cb.group
        if (
            kind_op == "reserve" and g and cb.producer
        ):  # new data will be written here: the slots must be dead (or used up and overwritable)
            for k in range(n // g.unit):
                slot = g.slot(cb.pushed + k * g.unit)
                for view, kind in g.live.get(slot, {}).items():
                    if not (view in g.used.get(slot, ()) and kind in cb.may_overwrite):
                        raise Corruption(
                            f"CORRUPTION: {name} reserves {g.name} slot {slot} still held by {view} ({kind})"
                        )
        elif kind_op == "push":
            if g and cb.producer:
                for k in range(n // g.unit):
                    item = cb.pushed // g.unit + k
                    slot = g.slot(cb.pushed + k * g.unit)
                    g.tag[(slot, cb.kind)] = item
                    g.live[slot] = {v: cb.kind for v in g.consumers(cb.kind)}  # whatever it overwrote is gone
                    g.used[slot] = set()
            cb.pushed += n
            if cb.pushed - cb.popped > cb.cap:
                raise Corruption(f"CORRUPTION: {name} overfull")
        elif kind_op in ("wait", "use") and g:
            for k in range(n // g.unit):
                item = cb.popped // g.unit + k
                slot = g.slot(cb.popped + k * g.unit)
                if g.tag.get((slot, cb.kind)) != item or g.live.get(slot, {}).get(name) != cb.kind:
                    raise Corruption(
                        f"CORRUPTION: {name} {kind_op} expects {cb.kind} item {item} in {g.name} slot {slot}, holds "
                        f"{g.tag.get((slot, cb.kind))} (live for {sorted(g.live.get(slot, {}))})"
                    )
        elif (
            kind_op == "done" and g
        ):  # the last read of the front item's data through this view is finished (its pop may come later)
            g.used.setdefault(g.slot(cb.popped), set()).add(name)
        elif kind_op == "pop":
            if cb.occ < n:
                raise Corruption(f"CORRUPTION: pop of {n} from {name} with {cb.occ} pages")
            if g:
                for k in range(n // g.unit):
                    slot = g.slot(cb.popped + k * g.unit)
                    g.live[slot].pop(name, None)
                    g.used.get(slot, set()).discard(name)
            cb.popped += n
        if kind_op == "use" and cb.occ < n:
            raise Corruption(f"CORRUPTION: use of {name} before {n} pages are visible")

    def run(self, procs, never_popped=(), seed=None):
        """Single-op steps; the next RISC to step is the first runnable one (seed None) or a random runnable one, drawn with per-seed
        speeds (any relative speed of the three RISCs is possible on the device: slow DRAM, a busy NoC, a long compute phase).
        """
        rng = random.Random(seed)
        speed = {k: rng.choice((1, 3, 10, 30, 100)) for k in procs}
        pending = {k: next(gen, None) for k, gen in procs.items()}
        while any(op is not None for op in pending.values()):
            runnable = [k for k, op in pending.items() if op is not None and self.ready(op)]
            if not runnable:
                blocked = {k: op for k, op in pending.items() if op is not None}
                raise Stuck(
                    "DEADLOCK: " + "; ".join(f"{k} blocked in {op[0]} {op[1]} {op[2]}" for k, op in blocked.items())
                )
            k = runnable[0] if seed is None else rng.choices(runnable, [speed[r] for r in runnable])[0]
            self.do(pending[k])
            pending[k] = next(procs[k], None)
        for cb in self.cbs.values():
            if cb.occ and cb.name not in never_popped:
                raise Stuck(f"BALANCE: {cb.name} holds {cb.occ} pages at the end")
        return "COMPLETE"


# ---- the RISCs, transcribed from the kernels ----------------------------------------------------------------------------------------
def reader(items, split, out_split, mutant=None):
    R, W, P, Pk = "reserve", "wait", "push", "pop"
    yield (R, "p", 12)
    yield (R, "s", 36)
    yield (R, "t", 48)
    yield (R, "scaler", 2)
    yield (P, "scaler", 2)
    for _ in range(QKV_TILES):
        yield (P, "p", 1)
        yield (P, "s", 3)
        yield (P, "t", 4)
    yield (R, "p2", 12)
    yield (P, "p2", 12)
    for cb in ("ab", "ab2", "dtna"):
        yield (R, cb, 2)
    for cb in ("ab", "ab2", "dtna"):
        yield (P, cb, 2)
    if split:
        yield (R, "stateb", items * split)
        yield (P, "stateb", items * split)

    def drain(j):
        if out_split:
            for stage_cb in ("outsb", "outs2b"):
                yield (W, stage_cb, out_split)
                yield ("use", stage_cb, out_split)
                yield (Pk, stage_cb, out_split)

    for item in range(items):
        if mutant == "tails_first" and item > 0:
            yield from drain(item - 1)
        if item == 0:
            yield (W, "gall", 2)
            yield (W, "gall2", 2)
        for dec, bet in (("decay", "beta"), ("decay2", "beta2")):
            yield (R, dec, 1)
            yield (P, dec, 1)
            yield (R, bet, 1)
            yield (P, bet, 1)
        if item + 1 == items:
            yield (Pk, "gall", 2)
            yield (Pk, "gall2", 2)
        yield (R, "mask", 1)
        yield (P, "mask", 1)
        if item == 0:
            for cb in ("z", "z2", "w"):
                yield (R, cb, 4)
            for cb in ("z", "z2", "w"):
                yield (P, cb, 4)
        if item > 0 and mutant != "tails_first":
            yield from drain(item - 1)
    yield from drain(items - 1)


def writer(items, split, out_split, mutant=None, s2_in_s0=False, outg_shared=False, depth_in=3):
    R, W, P, Pk = "reserve", "wait", "push", "pop"
    a, b = STATE_TILES - split, STATE_TILES - out_split

    def prefetch():
        yield (R, "state", a)
        yield (P, "state", a)

    ahead = (
        min(items, depth_in) if s2_in_s0 else items
    )  # the head tiles of the items' S0, at once (footprint mode: what fits)
    for _ in range(ahead):
        yield from prefetch()
    yield (R, "om", 4)
    yield (R, "om2", 4)
    for item in range(items):
        if s2_in_s0 and item + depth_in < items and mutant == "prefetch_before_s2_drain":
            yield from prefetch()  # the bug: the slot still holds this item's S2 (not yet written out)
        for outs, osend in (("outs", "osend"), ("outs2", "osend2")):
            yield (W, outs, b)
            yield ("use", outs, b)
            yield (W, osend, 4)
            yield (Pk, osend, 4)
            yield (Pk, outs, b)
        if item + 1 == items:
            yield (P, "om", 4)
            yield (P, "om2", 4)
        if s2_in_s0 and item + depth_in < items and mutant != "prefetch_before_s2_drain":
            yield from prefetch()  # the item's S2 is written out and popped above; the compute pops its S0 pages after the last S2 read
    for outg in ("outg", "outg" if outg_shared else "outg2"):
        yield (W, outg, 4)
        yield (Pk, outg, 4)


def compute(items, split, out_split, mutant=None, s2_in_s0=False, outg_shared=False):
    R, W, P, Pk, U = "reserve", "wait", "push", "pop", "use"
    a, b = STATE_TILES - split, STATE_TILES - out_split

    def conv(cb_p, cb_dst, begin, end):
        for t0 in range(begin, end, 4):
            yield (W, cb_p, t0 + 4)
            yield (W, "s", 3 * (t0 + 4))
            yield (W, "t", 4 * (t0 + 4))
            yield (R, "convsum", 4)
            yield (P, "convsum", 4)
            yield (W, "convsum", 4)
            yield (R, cb_dst, 4)
            yield (P, cb_dst, 4)
            yield (Pk, "convsum", 4)

    def l2(cb_qkv, out_cbs):  # the q / k l2 norms: the compute-local scratch is not modelled, the outputs are
        yield (W, cb_qkv, 8)
        for out in out_cbs:
            yield (R, out, 4)
            yield (P, out, 4)

    def gates(ab, gall, pop_dtna):
        yield (W, ab, 2)
        yield (W, "dtna", 2)
        yield (R, gall, 2)
        yield (P, gall, 2)
        yield (Pk, ab, 2)
        if pop_dtna:
            yield (Pk, "dtna", 2)

    def new_state(stage):
        outs, snew = ("outs2", "snew2") if stage else ("outs", "snew")
        outs_b, snew_b = ("outs2b", "snew2b") if stage else ("outsb", "snewb")
        return outs, snew, outs_b, snew_b

    for item in range(items):
        first, last = item == 0, item + 1 == items
        if first:
            yield (W, "p", 1)
            yield (W, "s", 3)
            yield (W, "t", 4)
            yield from conv("p", "qkv", 0, 8)
            yield (W, "scaler", 2)
            yield from l2("qkv", ("qrow", "krow"))
            yield (Pk, "qkv", 8)
            yield from conv("p", "qkv", 8, 12)
            yield from gates("ab", "gall", False)
            yield from conv("p2", "qkv2", 0, 8)
            yield from l2("qkv2", ("qrow2", "krow2"))
            yield (Pk, "qkv2", 8)
            yield from conv("p2", "qkv2", 8, 12)
            yield from gates("ab2", "gall2", True)
            yield (Pk, "p", 12)
            yield (Pk, "p2", 12)
            yield (Pk, "s", 36)
            yield (Pk, "t", 48)
        # recurrence
        yield (W, "state", a)
        if split:
            yield (W, "stateb", split)
        for cb, n in (("decay", 1), ("beta", 1), ("decay2", 1), ("beta2", 1), ("mask", 1), ("krow", 4), ("qrow", 4), ("qkv", 4),
                      ("krow2", 4), ("qrow2", 4), ("qkv2", 4)):  # fmt: skip
            yield (W, cb, n)
        # row A: matmul view of S0 (reserve + push + wait on the alias), k S0
        yield (R, "smm", a)
        yield (P, "smm", a)
        yield (W, "smm", a)
        yield (U, "smm", a)
        if split:
            yield (R, "smmb", split)
            yield (P, "smmb", split)
            yield (W, "smmb", split)
            yield (U, "smmb", split)
        yield (R, "vread", 4)
        yield (P, "vread", 4)
        yield (Pk, "smm", a)
        if split:
            yield (Pk, "smmb", split)
        yield (W, "vread", 4)
        yield (R, "deltab", 4)
        yield (P, "deltab", 4)
        yield (Pk, "vread", 4)
        if first:
            for kcol in ("kcol", "kcol2"):
                yield (R, kcol, 4)
                yield (P, kcol, 4)
        yield (W, "kcol", 4)
        yield (W, "deltab", 4)
        outs, snew, outs_b, snew_b = new_state(0)  # S1
        if (
            mutant != "no_outs_reserve"
        ):  # the writers' view must be free (the previous S1 written out) before the packer reuses it
            yield (R, outs, b)
        yield (R, snew, b)
        if out_split:
            yield (R, outs_b, out_split)
            yield (R, snew_b, out_split)
        if mutant == "state_pop_early":
            yield (Pk, "state", a)
        yield (U, "state", a)  # update_state<0> copies S0 from the copy view
        if split:
            yield (U, "stateb", split)
        if s2_in_s0:
            yield (
                "done",
                "state",
                0,
            )  # the last read of S0 (read_k's matmul view was done before): S2 may overwrite the pages
        yield (P, snew, b)
        yield (P, outs, b)
        if out_split:
            yield (P, snew_b, out_split)
            yield (P, outs_b, out_split)
        yield (Pk, "deltab", 4)
        if mutant != "state_pop_early" and not s2_in_s0:
            yield (Pk, "state", a)
        if split:
            yield (Pk, "stateb", split)
        yield (Pk, "decay", 1)
        yield (Pk, "beta", 1)
        # o_A = q S1
        yield (W, snew, b)
        if out_split:
            yield (W, snew_b, out_split)
        yield (U, snew, b)
        yield (R, "osend", 4)
        yield (P, "osend", 4)
        # row B: k_B S1 (matmul view), delta, then S1's exact copy view
        yield (R, "vread", 4)
        yield (P, "vread", 4)
        yield (W, "vread", 4)
        yield (R, "deltab", 4)
        yield (P, "deltab", 4)
        yield (Pk, "vread", 4)
        yield (U, snew, b)  # read_k(krow2, S1): the matmul view
        if mutant != "s1c_no_push":  # the copy view of S1 is made visible by its own reserve + push (the alias trick)
            yield (R, "s1c", b)
            yield (P, "s1c", b)
        yield (W, "s1c", b)
        if out_split:
            yield (R, "s1cb", out_split)
            yield (P, "s1cb", out_split)
            yield (W, "s1cb", out_split)
        yield (W, "kcol2", 4)
        yield (W, "deltab", 4)
        outs2, snew2, outs2_b, snew2_b = new_state(1)  # S2
        yield (R, outs2, b)
        yield (R, snew2, b)
        if out_split:
            yield (R, outs2_b, out_split)
            yield (R, snew2_b, out_split)
        yield (U, "s1c", b)  # update_state<1> copies S1 from its copy view
        if out_split:
            yield (U, "s1cb", out_split)
        yield (P, snew2, b)
        yield (P, outs2, b)
        if out_split:
            yield (P, snew2_b, out_split)
            yield (P, outs2_b, out_split)
        yield (Pk, "s1c", b)
        if out_split:
            yield (Pk, "s1cb", out_split)
        yield (Pk, snew, b)
        if out_split:
            yield (Pk, snew_b, out_split)
        yield (Pk, "deltab", 4)
        yield (Pk, "decay2", 1)
        yield (Pk, "beta2", 1)
        yield (Pk, "mask", 1)
        # o_B = q S2
        yield (W, snew2, b)
        if out_split:
            yield (W, snew2_b, out_split)
        yield (U, snew2, b)
        yield (R, "osend2", 4)
        yield (P, "osend2", 4)
        yield (Pk, snew2, b)
        if out_split:
            yield (Pk, snew2_b, out_split)
        if s2_in_s0:
            yield (
                Pk,
                "state",
                a,
            )  # the S0 pages (S2's too) are free: the writer prefetches the item depth_in ahead into them
        if last:
            for cb in ("krow", "qrow", "qkv", "kcol", "krow2", "qrow2", "qkv2", "kcol2"):
                yield (Pk, cb, 4)
            for obf, z, outg in (
                ("om", "z", "outg"),
                ("om2", "z2", "outg" if outg_shared else "outg2"),
            ):  # the gated norms
                yield (W, obf, 4)
                yield (W, "w", 4)
                yield (W, z, 4)
                yield (Pk, obf, 4)
                yield (Pk, z, 4)
                yield (R, outg, 4)
                yield (P, outg, 4)


NEVER_POPPED = ("scaler", "w")


def simulate(
    items,
    split=0,
    out_split=0,
    depth_in=3,
    depth_s1=1,
    depth_s2=1,
    mutant=None,
    seed=None,
    footprint=False,
    qkv_cap=None,
):
    """footprint=True: the model-footprint variant (S2 packed over the item's S0 pages, one shared gated-output CB, qkv CBs of 8 pages)."""
    if footprint:
        depth_s2 = depth_in
        qkv_cap = 8 if qkv_cap is None else qkv_cap
    sim = Sim(make_cbs(items, split, out_split, depth_in, depth_s1, depth_s2, s2_in_s0=footprint, outg_shared=footprint,
                       qkv_cap=12 if qkv_cap is None else qkv_cap))  # fmt: skip
    # fixed priority order: a process runs while it can; the scheduler loops until nobody can
    procs = {
        "reader": reader(items, split, out_split, mutant),
        "writer": writer(items, split, out_split, mutant, s2_in_s0=footprint, outg_shared=footprint, depth_in=depth_in),
        "compute": compute(items, split, out_split, mutant, s2_in_s0=footprint, outg_shared=footprint),
    }
    return sim.run(procs, never_popped=NEVER_POPPED, seed=seed)
