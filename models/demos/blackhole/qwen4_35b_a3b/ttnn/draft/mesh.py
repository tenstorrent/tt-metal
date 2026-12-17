# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 3: the MESH drafter = draft rank r on chip r of the verify model's 1 x tp mesh (DFLASH2_PLAN K-E phase 3, DECISIONS D-710 addendum 6).

``LockstepDrafter`` runs the tp ranks one after the other on one chip (wall ~ tp x the per-rank figure); here ONE SPMD rank object (``DraftFused`` with ``place.Mesh``: weights per device, activations replicated) runs on every
chip at once, so the round costs the per-rank figure of G-E2b (3.159 ms traced) + the collectives:

    taps  (K-G ``Taps.slots``: five replicated [1, 1, 32, 2048] mesh tensors, ALREADY on every chip: no host hop)
      -> append + block of the rank program on every chip     the 10 per-round partial sums (o_proj, down_proj of 5 layers) are ``ttnn.all_reduce`` on the ring (``reduce``)
      -> selector A: select rows, lm_head shard, per-chip top-16 (vocab shard of 62080 columns)                      == trace A (append .. top-16 of every chip, ONE trace)
      -> HOST MERGE: one read of the tp top-16 lists (vals + ids, ~7 KB), merged by (value desc, id asc) (``lockstep.merge_candidates``), one write of the merged candidates + every chip's codebook row indices
      -> selector B: codebook rows of the chip's vocab shard (zero row for ids it does not own), ``ttnn.all_reduce`` of the two gathers, edge matmul, ``draft_walk``       == trace B
      -> proposals: ``words`` [1, 1, 1, 32] uint32 on every chip (read from chip 0 by ``DraftOutput.read``)

``ranks`` is ONE SPMD rank on a ``Mesh`` placement (the real thing) or tp ``ViewRank`` ranks on one device (the ttsim stand-in: ``reduce`` = the lockstep sum; bit-identical to ``LockstepDrafter`` by construction, tested in
``tests/mesh_drafter_sim.py`` / ``tests/test_draft_mesh_no_device.py``). What is still host-staged per round: ``stage_round`` (cos / sin / mask / positions / ids, the same tables as ``LockstepDrafter``), the merge round trip.
Traces: A and B are captured after ``warm`` eager rounds (the sim has no trace: a failing capture falls back to eager and is reported in ``trace_errors``)."""

from __future__ import annotations

import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import trackernotes
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.devmerge import DeviceMerge
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.devmergek import DeviceMergeK
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import DRAM, RM, TILE
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import LockstepDrafter
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.lockstep import (
    local_ids,
    merge_candidates,
    pred_ids,
    run_lockstep,
    sum_parts,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_walk import out_words

U32 = ttnn.uint32


def ccl_reduce(tp: int, **kw):
    """The all-reduce of the SPMD rank's partial: ``ttnn.all_reduce`` on the 1 x tp ring (the model's ``RingHooks``: cluster axis 1, ring topology, result in DRAM); tp = 1: nothing to reduce."""
    if tp == 1:
        return lambda parts: parts[0]
    kw = dict(dict(cluster_axis=1, topology=ttnn.Topology.Ring, memory_config=DRAM), **kw)
    return lambda parts: ttnn.all_reduce(parts[0], **kw)


def _ident(x):
    if isinstance(x, (list, tuple)):
        return tuple(_ident(v) for v in x)
    return x if x is None or isinstance(x, (int, float, str)) else id(x)


class TraceStage:
    """``fn(*args)`` run eagerly ``warm`` times, then captured ONCE and replayed (the captured call also executes); ``args`` must be the same persistent tensors every call. A failing capture (the ttsim has no trace) is
    recorded in ``error`` and the stage stays eager. The returned tensors are the capture's (written in place by every replay) and MUST be persistent ones, allocated BEFORE any capture (``fn`` copies / writes its
    results into them): a tensor ``fn`` allocates and returns is allocated while the OTHER stages' traces exist, its address may be one of their (freed) intermediates, and their replay overwrites it (tt-metal's
    "unsafe allocation": G-E4 traced smoke, D-730 follow-up). Same for any tensor the caller holds across a replay: allocate it before the first capture.
    """

    def __init__(self, dev, fn, *, trace: bool = True, warm: int = 2):
        self.dev, self.fn, self.trace, self.warm = dev, fn, trace, warm
        self.tid = self.out = self.key = self.error = None
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        if not self.trace or self.error or (self.tid is None and self.calls <= self.warm):
            return self.fn(*args)
        key = _ident(args)
        if self.tid is None:
            tid = None
            try:
                tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
                out = self.fn(*args)
                ttnn.end_trace_capture(self.dev, tid, cq_id=0)
            except Exception as e:  # noqa: BLE001
                if tid is not None:  # leave capture mode: a device left capturing records, not runs, every later op
                    try:
                        ttnn.end_trace_capture(self.dev, tid, cq_id=0)
                        ttnn.release_trace(self.dev, tid)
                    except Exception:  # noqa: BLE001
                        pass
                msg = str(e).strip().splitlines()
                self.error = f"{type(e).__name__}: {msg[0][:300] if msg else ''}"
                return self.fn(*args)
            self.tid, self.out, self.key = tid, out, key
            trackernotes.NOTES.mine.add(
                tid
            )  # (TT_METAL_TRACE_ALLOC_TRACKING=1: the tracker's flags at this trace's replays are the drafter's, see ``trackernotes``)
        elif key != self.key:
            raise RuntimeError("TraceStage: the argument tensors changed since the capture (persistent buffers only)")
        ttnn.execute_trace(self.dev, self.tid, cq_id=0, blocking=False)
        return self.out

    def release(self):
        if self.tid is not None:
            ttnn.release_trace(self.dev, self.tid)
            trackernotes.NOTES.mine.discard(self.tid)
            self.tid = None


class MeshDrafter(LockstepDrafter):
    def __init__(
        self,
        ranks,
        *,
        tp: int | None = None,
        reduce=None,
        ks=iface.K_SET,
        trace=False,
        warm=2,
        W=iface.MAX_W,
        keep_hidden: bool | None = None,
        merge: str = "host",
    ):
        """``ranks``: ONE ``DraftFused`` on a ``Mesh`` placement (SPMD; ``tp`` = the mesh's devices), or ``tp`` ``DraftFused`` on ``ViewRank`` placements of one device. ``reduce(parts)``: the all-reduce of the ranks'
        partials (default: ``ccl_reduce`` for the SPMD rank, the lockstep sum for the views). ``ks``: the K values served (their persistent tensors are allocated here, before any capture).
        ``keep_hidden``: expose the block's hidden as ``last_hid`` (default: when not tracing; a traced A would have to return a capture-time tensor, see ``TraceStage``: the traced drafter's hidden is ``rows[k]``).
        ``merge`` (D-738 2b, ``devmerge``): ``host`` = the host merge (measured, default); ``dev`` = one all_gather + two top-ks + gathers (sort by global id; top-16 by value with the position as tie field) on the device, trace A ends with trace B's inputs (no host round trip between A and B);
        ``check`` = both: the host merge stays the one B reads, the device merge's results are compared with it every round (``merge_mismatch`` / ``merge_diff``).
        ``devk`` / ``checkk`` (D-749 R1, default off): ``dev`` / ``check`` with the stock-op merge replaced by the two ``draft_merge`` single-core programs (``DeviceMergeK``: pack -> the same all_gather -> merge).
        """
        if merge not in ("host", "dev", "check", "devk", "checkk"):
            raise ValueError(f"merge {merge!r}: host | dev | check | devk | checkk")
        self.mk = merge.endswith(
            "k"
        )  # D-749 R1: the merge as the two ``draft_merge`` kernels (``DeviceMergeK``) instead of the stock-op chain
        merge = merge[:-1] if self.mk else merge
        super().__init__(ranks, W=W)
        r0 = ranks[0]
        self.spmd = len(ranks) == 1
        self.tp = int(tp or (r0.place.n if self.spmd else len(ranks)))
        if self.spmd and self.tp != r0.place.n:
            raise ValueError(f"tp {self.tp} != the mesh's {r0.place.n} devices")
        if not self.spmd and len(ranks) != self.tp:
            raise ValueError(f"{len(ranks)} view ranks for tp {self.tp}")
        self.reduce = reduce or (ccl_reduce(self.tp) if self.spmd else sum_parts)
        self.merge, self.merge_mismatch, self.merge_diff = merge, 0, []
        self.trace, self.warm, self.ks = trace, warm, tuple(ks)
        self.keep_hidden = (not trace) if keep_hidden is None else keep_hidden
        if trace and self.keep_hidden:
            raise ValueError(
                "keep_hidden with trace: the hidden would be a tensor allocated during a capture (see TraceStage)"
            )
        cfg, B = self.cfg, self.B
        if merge != "host" and self.tp * cfg.topk < 64:
            raise ValueError(
                f"merge {merge!r}: ttnn.topk needs a width >= 64, the merge sees tp * {cfg.topk} = {self.tp * cfg.topk}"
            )
        self.per = cfg.vocab // self.tp
        self.rows, self.cand, self.vals, self.pidx, self.sidx, self.words = {}, {}, {}, {}, {}, {}
        self.tkv, self.tki = (
            {},
            {},
        )  # traced: per rank the persistent per-chip top-16 (values bf16, local ids uint16) trace A copies into
        for k in self.ks:  # persistent per-K tensors (written in place by the host merge, read by trace B)
            n = B * k
            for r in ranks:
                r.prep_k(k)
            zeros = torch.zeros(n, cfg.topk, dtype=torch.int32)
            self.rows[k] = r0.up(
                torch.zeros(1, 1, n, cfg.hidden)
            )  # the selected hidden rows (written in place by A, read by B)
            self.cand[k] = r0.place.put(zeros, U32, RM)
            self.vals[k] = r0.up(torch.zeros(1, 1, n, cfg.topk))
            self.pidx[k] = [r.place.put(zeros, U32, RM) for r in ranks]
            self.sidx[k] = [r.place.put(zeros, U32, RM) for r in ranks]
            if (
                trace
            ):  # D-738: the words (trace B's result) are persistent too: allocated HERE, before any capture of the model's traces or ours
                self.words[k] = r0.place.put(torch.zeros(1, 1, 1, out_words(B, k), dtype=torch.int32), U32, RM)
                z16 = torch.zeros(1, 1, n, cfg.topk, dtype=torch.int32)
                self.tkv[k] = [r.up(z16.to(torch.bfloat16)) for r in ranks]
                self.tki[k] = [r.place.put(z16, ttnn.uint16, TILE) for r in ranks]
        self.dm = {}
        if merge != "host":  # persistent constants / anchors of the device merge: allocated here, before any capture
            for k in self.ks:
                self.dm[k] = [
                    (DeviceMergeK if self.mk else DeviceMerge)(
                        r.place,
                        self.tp,
                        self.per,
                        B,
                        k,
                        dict(cand=self.cand[k], vals=self.vals[k], pidx=self.pidx[k][i], sidx=self.sidx[k][i]),
                        topk=cfg.topk,
                        shared=i == 0,
                    )
                    for i, r in enumerate(ranks)
                ]
        self._a, self._b = {}, {}
        if trace:
            trackernotes.install()  # no-op unless the process runs with TT_METAL_TRACE_ALLOC_TRACKING=1
        self.prof = []  # per round: host split in ms (enqueue of A, read + merge + stage, enqueue of B)
        self.profile = False

    def load_rings(self, rings):
        """Bulk-load the context window of every rank from host rings (``rings[r]`` = rank r's ``ring.HostRing``, e.g. ``mirror.rings``). The ring tensors are rewritten IN PLACE (``DraftTT.load_ring``): the traces
        capture their addresses, so a load after the first capture (the next lane group) must not move them; a move raises.
        """
        before = self._ring_addrs()
        if self.spmd:
            self.ranks[0].load_ring(list(rings[: self.tp]))
        else:
            for r, rk in enumerate(self.ranks):
                rk.load_ring(rings[r])
        if before != self._ring_addrs() and any(
            s.tid is not None for s in list(self._a.values()) + list(self._b.values())
        ):
            raise RuntimeError(
                "load_rings moved a ring buffer after a trace was captured: the traces keep the old address"
            )

    def _ring_addrs(self):
        return [t.buffer_address() for r in self.ranks for t in (*r.ringK, *r.ringV)]

    @property
    def trace_errors(self):
        return sorted({s.error for s in list(self._a.values()) + list(self._b.values()) if s.error})

    @property
    def trace_error(self):
        """The failed captures joined into one string (the ``g2_run`` record field), None when every stage that was asked to trace did."""
        return "; ".join(self.trace_errors) or None

    @property
    def traces_live(self):
        """Captured traces (stage A per K + stage B per K): 2 per K served once both have captured and are replaying."""
        return sum(s.tid is not None for s in list(self._a.values()) + list(self._b.values()))

    @property
    def trace_unsafe(self):
        """(replays with a HAZARD buffer, the first hazards as text): TT_METAL_TRACE_ALLOC_TRACKING=1 (``trackernotes``): a buffer of the drafter's code alive at any replay, or any buffer alive at a replay of the drafter's traces that
        is not one of the verify model's by-design holders: the replay overwrites it. Each line names the allocating op, its code site and the Python names holding it. (0, []) without the tracker.
        """
        return trackernotes.NOTES.hazard_replays, trackernotes.NOTES.hazards(3)

    @property
    def trace_known(self):
        """The verify model's own post-capture buffers the tracker flagged (K-H's by-design ``_cand`` / ``R_head`` / ``_traces[..]``): report only."""
        return trackernotes.NOTES.known()

    def words_dev(self, k: int | None = None):
        """D-749 R4 (K-H contract, default off): trace B's proposal words as a DEVICE tensor, replicated [1, 1, 1, 32] uint32 at a FIXED address (the persistent ``words[k]`` the traced stage B writes in place; word ``j B + u`` = proposal
        ``j + 1`` of lane u): the verify trace gathers its next ids from it, so the words never have to visit the host first. Traced drafters only (an eager round allocates a fresh tensor).
        """
        if not self.words:
            raise RuntimeError(
                "words_dev: no persistent words (build the MeshDrafter with trace=True: the eager walk returns a fresh tensor every round)"
            )
        if k is None:
            if len(self.words) != 1:
                raise ValueError(f"words_dev(k): the drafter serves {sorted(self.words)}")
            k = next(iter(self.words))
        return self.words[k]

    def words_async(self):
        """D-749 R4: the last ``step``'s words as ``(host tensor, event)``: the D2H of device 0's copy (128 B) enqueued right behind trace B's replay, no wait; the same output's ``read()`` consumes it (waits on the event only)."""
        if getattr(self, "_last_out", None) is None:
            raise RuntimeError("words_async: no round yet")
        return self._last_out.start()

    def prof_summary(self, skip: int = 5):
        """Median host split (ms) of the steady rounds recorded with ``profile = True``: enqueue of A, read + merge + stage (= read_ms + cpu_ms + stage_ms), enqueue of B."""
        rows = self.prof[skip:] or self.prof
        return (
            {
                k: round(sorted(r[k] for r in rows)[len(rows) // 2], 3)
                for k in ("a_ms", "merge_ms", "b_ms", "read_ms", "cpu_ms", "stage_ms")
            }
            if rows
            else None
        )

    # ------------------------------------------------------------------------------------------------------------------------------ the round
    def _block(self, taps):
        for r in self.ranks:
            if getattr(r.o, "stage_pack", False):
                r.unpack_round()  # D-749 R-T1: the packed round tables -> the persistent tensors (inside the capture when traced)
        if taps is not None:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import cat_taps

            cat = cat_taps(taps, self.cfg, self.ranks[0].n)
            for r in self.ranks:
                r.append(cat, None)
        return run_lockstep(self.ranks, None, None, self.reduce)

    def _stage_a(self, taps, k):
        """The device part up to the per-chip top-16: block (with the all-reduces), select rows, lm_head shard, top-16. Traced: the top-16 is copied into the persistent ``tkv`` / ``tki`` (the only tensors that leave
        the capture), the block's hidden is not returned (``keep_hidden``)."""
        cfg = self.cfg
        hid = self._block(taps)
        rows = self.ranks[0].select_rows(hid, k, out=self.rows[k])
        outs = [
            ttnn.topk(r.mm(rows, r.head), k=cfg.topk, dim=-1, largest=True, sorted=True) for r in self.ranks
        ]  # (vals bf16 [1, 1, B k, 16], local ids uint16) per rank / per chip
        if (
            self.merge != "host"
        ):  # D-738 2b: every chip's top-16 -> the merged candidates + trace B's inputs, on the device
            g = self._gather([dm.pack(v, ix) for dm, (v, ix) in zip(self.dm[k], outs)])
            for dm in self.dm[k]:
                dm.finish(g)
            if (
                self.merge == "dev"
            ):  # nothing leaves the capture (a returned tensor would be allocated while the model's traces exist)
                return (hid if self.keep_hidden else None), None
        if self.trace:
            outs = [(ttnn.copy(v, self.tkv[k][i]), ttnn.copy(ix, self.tki[k][i])) for i, (v, ix) in enumerate(outs)]
        return (hid if self.keep_hidden else None), outs

    def _gather(self, keys):
        """The one collective of the device merge: every chip's pack tensor [1, 1, n, 32] fp32 RM (values | global ids) -> [1, 1, n, tp * 32] on every chip (the model's own ``candidate_gather`` call); the view stand-in concatenates on the one device."""
        if self.spmd:
            return (
                ttnn.all_gather(keys[0], dim=3, cluster_axis=1, topology=ttnn.Topology.Ring) if self.tp > 1 else keys[0]
            )
        return ttnn.concat(keys, dim=3)

    def _stage_b(self, k):
        """The codebook rows of each chip's vocab shard (index = the merged candidate's local row, or the zero row), all-reduced, then the edge scores and the walk -> the device words."""
        ranks = self.ranks
        pc = self.reduce([r._gather(r.pred_cb, self.pidx[k][i]) for i, r in enumerate(ranks)])
        sc = self.reduce([r._gather(r.succ_cb, self.sidx[k][i]) for i, r in enumerate(ranks)])
        return ranks[0].finish_proposals(
            self.rows[k], self.vals[k], self.cand[k], None, k, pc_sc=(pc, sc), read=False, out=self.words.get(k)
        )

    def _read_topk(self, outs, n):
        """Every chip's top-16 on the host: (vals [n, tp * 16] float, GLOBAL ids [n, tp * 16] int64), rank-major."""
        tk, per = self.cfg.topk, self.per
        if self.spmd:
            pl = self.ranks[0].place
            v, i = outs[0]
            rd = (lambda t: pl.read_ranks(t, 3)) if pl.n > 1 else pl.read
            vals, ids = rd(v).reshape(n, self.tp * tk).float(), rd(i).reshape(n, self.tp * tk).to(torch.int64)
        else:
            vals = torch.cat([ttnn.to_torch(v).reshape(n, tk).float() for v, _ in outs], 1)
            ids = torch.cat([ttnn.to_torch(i).reshape(n, tk).to(torch.int64) for _, i in outs], 1)
        return vals, ids + (torch.arange(self.tp) * per).repeat_interleave(tk)

    def _stage_host(self, k, x, cand, val):
        """Merged candidates -> the persistent tensors trace B reads: candidates (global ids), values (bf16), and per chip the rows of its codebook shards for the predecessor / candidate ids."""
        B, tk, n = self.B, self.cfg.topk, self.B * k
        r0 = self.ranks[0]
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(cand.to(torch.int32), dtype=U32, layout=RM), self.cand[k])
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(val.reshape(1, 1, n, tk).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=TILE), self.vals[k]
        )
        pred = pred_ids(x, cand, B, k, tk)
        pp = [local_ids(pred, d * self.per, self.per).to(torch.int32) for d in range(self.tp)]
        ss = [local_ids(cand, d * self.per, self.per).to(torch.int32) for d in range(self.tp)]
        for i, r in enumerate(self.ranks):
            r.place.feed(self.pidx[k][i], pp, U32, RM)
            r.place.feed(self.sidx[k][i], ss, U32, RM)

    def _check_merge(self, k, x, cand, val):
        """``merge="check"``: the device merge's results (read BEFORE the host merge overwrites them) against the host merge of the same lists: cand, vals and every chip's pidx / sidx. A mismatch is counted, the first two kept."""
        B, tk, n = self.B, self.cfg.topk, self.B * k
        r0 = self.ranks[0]
        pred = pred_ids(x, cand, B, k, tk)
        want = dict(cand=cand, val=val.to(torch.bfloat16).float())
        want["pp"] = torch.cat([local_ids(pred, d * self.per, self.per) for d in range(self.tp)])
        want["ss"] = torch.cat([local_ids(cand, d * self.per, self.per) for d in range(self.tp)])

        def rd(ts):  # every chip's [n, 16] stacked on rows
            if self.spmd:
                return r0.place.read_ranks(ts[0], 0).reshape(self.tp * n, tk).to(torch.int64) & 0xFFFFFFFF
            return torch.cat(
                [r.place.read(t).reshape(n, tk).to(torch.int64) & 0xFFFFFFFF for r, t in zip(self.ranks, ts)]
            )

        got = dict(
            cand=r0.place.read(self.cand[k]).reshape(n, tk).to(torch.int64) & 0xFFFFFFFF,
            val=r0.place.read(self.vals[k]).reshape(n, tk).float(),
            pp=rd(self.pidx[k]),
            ss=rd(self.sidx[k]),
        )
        bad = [name for name in want if not torch.equal(got[name], want[name].to(got[name].dtype))]
        if bad:
            self.merge_mismatch += 1
            if len(self.merge_diff) < 2:
                self.merge_diff.append(
                    f"k={k} {bad}: first row got {got[bad[0]][0].tolist()} want {want[bad[0]][0].tolist()}"
                )

    def _round(self, taps, x, k):
        if k not in self.ks:
            raise ValueError(f"k = {k}: this drafter allocated {self.ks}")
        t0 = time.perf_counter()
        a = self._a.get((k, taps is None))
        if a is None:
            a = self._a[(k, taps is None)] = TraceStage(
                self.dev, lambda t, kk: self._stage_a(t, kk), trace=self.trace and taps is not None, warm=self.warm
            )
        if self.merge != "host":
            for dm in self.dm[k]:
                dm.set_anchors(x)  # (host write: in place, ordered before trace A on the queue)
        hid, outs = a(taps, k)
        self.last_hid = hid
        t1 = time.perf_counter()
        if self.merge == "dev":
            b = self._b.get(k)
            if b is None:
                b = self._b[k] = TraceStage(self.dev, self._stage_b, trace=self.trace, warm=self.warm)
            words = b(k)  # trace A already wrote B's inputs: the host is out of the loop until the words are read
            if self.profile:
                self.prof.append(
                    dict(
                        a_ms=(t1 - t0) * 1e3,
                        merge_ms=0.0,
                        b_ms=(time.perf_counter() - t1) * 1e3,
                        read_ms=0.0,
                        cpu_ms=0.0,
                        stage_ms=0.0,
                    )
                )
            return words
        vals, ids = self._read_topk(outs, self.B * k)  # (traced: blocks until trace A has finished)
        t1r = time.perf_counter()
        cand, val = merge_candidates(vals, ids, self.cfg.topk)
        t1m = time.perf_counter()
        if self.merge == "check":
            self._check_merge(k, x, cand, val)
        self._stage_host(k, x, cand, val)
        t2 = time.perf_counter()
        b = self._b.get(k)
        if b is None:
            b = self._b[k] = TraceStage(self.dev, self._stage_b, trace=self.trace, warm=self.warm)
        words = b(k)
        if self.profile:
            self.prof.append(
                dict(
                    a_ms=(t1 - t0) * 1e3,
                    merge_ms=(t2 - t1) * 1e3,
                    b_ms=(time.perf_counter() - t2) * 1e3,
                    read_ms=(t1r - t1)
                    * 1e3,  # merge_ms = read_ms (the top-16 readback: traced = the wait for A) + cpu_ms (merge_candidates) + stage_ms (the host -> device writes for B)
                    cpu_ms=(t1m - t1r) * 1e3,
                    stage_ms=(t2 - t1m) * 1e3,
                )
            )
        return words


def build_mesh_drafter(
    mesh,
    raw,
    cfg,
    embed,
    head,
    *,
    tp: int = 4,
    B: int = 4,
    opts=None,
    spmd: bool = True,
    lane_rows: int | None = None,
    **kw,
):
    """The mesh drafter of the real draft: ``raw`` = ``weights.load_raw`` output, ``embed`` = the target's [vocab, hidden] table (a torch tensor, or a ttnn tensor already on the device: the model's own
    ``parts.emb.table``), ``head`` = the target's [vocab, hidden] lm_head rows (vocab shard r of tp = rows r per .. (r + 1) per). ``spmd=True``: ONE rank object on ``mesh`` (a 1 x tp ``MeshDevice``); False: tp
    ``ViewRank`` ranks on the one device ``mesh`` (ttsim; the lockstep stand-in of the same code)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import Mesh, PerRank, ViewRank, stack_ranks
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import shard_weights

    per = cfg.vocab // tp
    stack = stack_ranks([shard_weights(raw, cfg, tp, r) for r in range(tp)])
    heads = PerRank([head[r * per : (r + 1) * per] for r in range(tp)])
    opts = opts or FusedOpts()
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface

    cap = iface.max_rows()  # 32 unless QWEN4_WIDE_ROWS64 / ROWS128 (D-796: B 8 = 8 block rows per lane = 64 rows)
    if lane_rows is None:  # D-759: B 4 = 8 block rows per lane (today); B 8 = 4 (K <= 3), B 16 = 2 (K = 1): B * R = 32
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import default_lane_rows

        lane_rows = default_lane_rows(B, cap)
    if B * lane_rows > cap:
        raise ValueError(f"B = {B} x {lane_rows} block rows do not fit the {cap}-row limit")
    if lane_rows < 8:
        kw.setdefault("ks", tuple(range(1, lane_rows)))  # the proposals per lane: K <= R - 1
    if spmd:
        ranks = [
            DraftFused(
                mesh,
                stack,
                cfg,
                lanes=B,
                embed=embed,
                lm_head_shard=heads,
                opts=opts,
                place=Mesh(mesh),
                lane_rows=lane_rows,
            )
        ]
    else:
        if not isinstance(embed, ttnn.Tensor):  # the view ranks of one device share one table
            embed = ViewRank(mesh, 0).put(embed.to(torch.bfloat16).clone(), ttnn.bfloat16, RM)
        ranks = [
            DraftFused(
                mesh,
                stack,
                cfg,
                lanes=B,
                embed=embed,
                lm_head_shard=heads,
                opts=opts,
                place=ViewRank(mesh, r),
                lane_rows=lane_rows,
            )
            for r in range(tp)
        ]
    return MeshDrafter(ranks, tp=tp, **kw)
