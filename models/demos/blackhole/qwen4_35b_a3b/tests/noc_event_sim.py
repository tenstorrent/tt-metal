# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU model of ONE data-movement core's NoC program with TIME: a static hazard checker and a random-completion simulator for the op lists of ``kv_gather_plan.core_trace`` (R1) and
``kv_quant_rows_plan.core_trace`` (W2).  P2 M3 design v2 (b5-model ``p2/P2_M3_R1_DESIGN_v2.md`` s2, s2b, s6), answering audit finding F-1: the untimed plan model ran every read then every write atomically, so a skipped
barrier was invisible.  numpy only, no device, independent of the plan modules (it knows only the op vocabulary below).

Op vocabulary (tuples):
  ("ids_read", buf, page)                       async read: ids page ``page`` of the ids tensor -> L1 ids buffer ``buf``
  ("read_pool", slot, j, buf, idx)              async read (R1): pool row ``L1.ids[buf][idx]`` (the id is read from L1 AT ISSUE) -> ring ``slot`` row ``j``
  ("read_src", slot, j, row)                    async read (W2): source row ``row`` -> src ring ``slot`` row ``j``
  ("write_out", slot, j, row)                   async write (R1): ring ``slot`` row ``j`` (sampled when the write COMPLETES) -> out row ``row``
  ("quant", slot, first_row, nrows)             compute (W2, program order): quantize src ``slot`` rows 0..nrows-1 into staging rows 0..nrows-1; rows ``first_row + j < t_real`` add their NaN count
  ("write_pool", j, buf, idx)                   async write (W2): staging row ``j`` (sampled at completion) -> pool row ``L1.ids[buf][idx]`` (id read AT ISSUE)
  ("own_latch", buf, idx)                       W2 flag build: ``owner = L1.ids[buf][idx] >= OWN_MIN_ID`` (the first row id of the core is read from L1 AT ISSUE; an id on the scratch page 0 means the core owns no
                                                request row: the per-device flag gate of design v3 s4, audit F-11)
  ("flag_write_if_nan", lane)                   W2: if the core is ``owner`` and its NaN count is non-zero stage a 64 B page ``[count, 0 x 15]`` and issue its async write to flag page ``lane``
  ("rbar",) / ("wbar",)                         complete ALL outstanding reads / writes of the core (the NoC barriers are global per kind)
L1 cells are ``("ids", buf)``, ``("ring", slot, j)``, ``("src", slot, j)``, ``("stag", j)``.  An L1 cell nobody has written holds POISON; a read of poison bytes into DRAM shows up as a wrong byte.  The POISON of a
SOURCE row is a bf16 NaN (``SRC_POISON_BITS``): a quantizer run (or a NaN count) over rows that never landed is seen as a wrong pool byte and a false flag (audit F-13).
"""

from __future__ import annotations

import numpy as np

POISON = 0xDD
SRC_POISON_BITS = 0xFFFF  # a bf16 NaN: never-landed source rows must not be quantizable into anything plausible
ID_PAGE = 256
OWN_MIN_ID = 128  # one pool page (PAGE rows): ids below it are scratch page 0, where every non-owner device and every padded row writes


# ----------------------------------------------------------------------------------------------------------------------- static hazard checker
def _cells(op):
    """``(async_lands, async_samples, sync_reads, sync_writes)`` of one op: the L1 cells it makes land later, samples later, reads now, writes now."""
    k = op[0]
    if k == "ids_read":
        return [("ids", op[1])], [], [], []
    if k == "read_pool":
        return [("ring", op[1], op[2])], [], [("ids", op[3])], []
    if k == "read_src":
        return [("src", op[1], op[2])], [], [], []
    if k == "write_out":
        return [], [("ring", op[1], op[2])], [], []
    if k == "quant":
        return [], [], [("src", op[1], j) for j in range(op[3])], [("stag", j) for j in range(op[3])]
    if k == "write_pool":
        return [], [("stag", op[1])], [("ids", op[2])], []
    if k == "own_latch":
        return [], [], [("ids", op[1])], []
    if k in ("rbar", "wbar", "flag_write_if_nan"):
        return [], [], [], []
    raise ValueError(f"unknown op {op!r}")


def check_trace(trace) -> list[str]:
    """Hazards of a trace under the NoC contract (global barriers, asynchronous completion): returns the list of violations (empty = none).
    (a) a cell is overwritten (async landing or sync write) while an unacked write that samples it is outstanding (write-after-read);
    (b) a cell is read (sync) or sampled by an async write while a read that lands into it is unbarriered (read-after-write);
    (c) two unbarriered reads land into the same cell; (d) outstanding reads / writes at the end (the kernel returns without its final barrier).
    """
    bad = []
    pend_r: dict = {}  # cell -> op index of an unbarriered landing read
    pend_w: dict = {}  # cell -> op index of an unacked sampling write
    for n, op in enumerate(trace):
        if op[0] == "rbar":
            pend_r.clear()
            continue
        if op[0] == "wbar":
            pend_w.clear()
            continue
        lands, samples, reads, writes = _cells(op)
        for c in lands + writes:
            if c in pend_w:
                bad.append(f"op {n} {op}: overwrites {c} while the write of op {pend_w[c]} still samples it (no wbar)")
        for c in reads + samples:
            if c in pend_r:
                bad.append(f"op {n} {op}: uses {c} before the read of op {pend_r[c]} is barriered (no rbar)")
        for c in lands:
            if c in pend_r:
                bad.append(f"op {n} {op}: second unbarriered read into {c} (first at op {pend_r[c]})")
        for c in lands:
            pend_r[c] = n
        for c in samples:
            pend_w[c] = n
        if op[0] == "flag_write_if_nan":
            pend_w[("flag", op[1])] = n
    if pend_r:
        bad.append(f"kernel ends with unbarriered reads {sorted(map(str, pend_r))}")
    if pend_w:
        bad.append(f"kernel ends with unacked writes {sorted(map(str, pend_w))}")
    return bad


# ----------------------------------------------------------------------------------------------------------------------- random-completion simulator
def nan_count(bits: np.ndarray) -> int:
    b = np.asarray(bits).astype(np.uint32) & 0x7FFF
    return int((b > 0x7F80).sum())


class Core:
    """One core: private L1, shared DRAM dict ``dram`` with the arrays the ops name: ``ids`` ``[n_id_pages, 256]`` uint32, ``pool`` ``[R, C]`` uint8, ``out`` ``[lk, C]`` uint8 (R1), ``src`` ``[tp, 512]`` uint16 (W2),
    ``flag`` ``[32, 16]`` uint32 (W2).  ``quant(src_row_bits) -> uint8[C]`` is the W2 quantizer step.  ``writes`` counts completed row writes per (array, row).
    """

    def __init__(self, rng, dram, *, quant=None, t_real=None, p_complete=0.3, row_bytes=None):
        self.rng, self.dram, self.quant, self.t_real, self.p = rng, dram, quant, t_real, p_complete
        self.row_bytes = row_bytes or (dram["pool"].shape[1] if "pool" in dram else 0)
        self.ids = [None, None]
        self.ring: dict = {}
        self.src: dict = {}
        self.stag: dict = {}
        self.nan = 0
        self.owner = False
        self.pend: list = []  # [kind, apply_fn]
        self.pool_reads = 0
        self.writes: dict = {}

    # -- helpers
    def _poison_row(self, width):
        return np.full(width, POISON, dtype=np.uint8)

    def _id(self, buf, idx):
        page = self.ids[buf]
        if page is None:
            return (
                None  # the ids page has not landed: the kernel would dereference garbage; the row read lands as poison
            )
        v = int(page[idx])
        if v >= len(self.dram["pool"]):
            raise IndexError(f"dereferenced id {v} >= pool rows {len(self.dram['pool'])}")
        return v

    def _issue(self, kind, apply_fn):
        self.pend.append([kind, apply_fn])

    def _complete(self, kinds, force=False):
        order = list(range(len(self.pend)))
        self.rng.shuffle(order)
        done = []
        for n in order:
            if self.pend[n][0] in kinds and (force or self.rng.random() < self.p):
                self.pend[n][1]()
                done.append(n)
        self.pend = [x for n, x in enumerate(self.pend) if n not in done]

    # -- op execution
    def run(self, trace):
        for op in trace:
            self._complete(("r", "w"))
            k = op[0]
            if k == "ids_read":
                _, buf, page = op
                self._issue("r", lambda buf=buf, page=page: self.ids.__setitem__(buf, self.dram["ids"][page].copy()))
            elif k == "read_pool":
                _, slot, j, buf, idx = op
                rid = self._id(buf, idx)
                self.pool_reads += 1
                data = self._poison_row(self.row_bytes) if rid is None else self.dram["pool"][rid].copy()
                self._issue("r", lambda slot=slot, j=j, data=data: self.ring.__setitem__((slot, j), data))
            elif k == "read_src":
                _, slot, j, row = op
                data = self.dram["src"][row].copy()
                self._issue("r", lambda slot=slot, j=j, data=data: self.src.__setitem__((slot, j), data))
            elif k == "write_out":
                _, slot, j, row = op

                def land(slot=slot, j=j, row=row):
                    d = self.ring.get((slot, j))
                    self.dram["out"][row] = self._poison_row(self.row_bytes) if d is None else d
                    self.writes[("out", row)] = self.writes.get(("out", row), 0) + 1

                self._issue("w", land)
            elif k == "quant":
                _, slot, first, n = op
                for j in range(n):
                    s = self.src.get((slot, j))
                    if s is None:
                        s = np.full(512, SRC_POISON_BITS, dtype=np.uint16)
                    self.stag[j] = self.quant(s)
                    if first + j < self.t_real:
                        self.nan += nan_count(s)
            elif k == "write_pool":
                _, j, buf, idx = op
                rid = self._id(buf, idx)

                def land(j=j, rid=rid):
                    d = self.stag.get(j)
                    if rid is None:
                        return  # a write to garbage: the pool is untouched here, the missing-ids bug shows as missing rows
                    self.dram["pool"][rid] = self._poison_row(self.row_bytes) if d is None else d
                    self.writes[("pool", rid)] = self.writes.get(("pool", rid), 0) + 1

                self._issue("w", land)
            elif k == "own_latch":
                page = self.ids[op[1]]
                self.owner = page is not None and int(page[op[2]]) >= OWN_MIN_ID
            elif k == "flag_write_if_nan":
                if self.nan and self.owner:
                    page = np.zeros(16, dtype=np.uint32)
                    page[0] = self.nan
                    self._issue("w", lambda lane=op[1], page=page: self.dram["flag"].__setitem__(lane, page))
            elif k == "rbar":
                self._complete(("r",), force=True)
            elif k == "wbar":
                self._complete(("w",), force=True)
            else:
                raise ValueError(f"unknown op {op!r}")
        # the kernel returns: the next program reuses the L1, so whatever is still in flight samples poisoned cells
        self.ids = [None, None]
        self.ring, self.src, self.stag = {}, {}, {}
        self._complete(("r", "w"), force=True)
        return self


def simulate(traces, rng, dram, **kw):
    """Run every core's trace (cores are independent: disjoint rows) against the shared ``dram``; returns the list of ``Core`` (counters)."""
    return [Core(rng, dram, **kw).run(t) for t in traces]
