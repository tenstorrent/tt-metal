# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Launching and collecting rounds: the lane rounds' page-table / input uploads, the dispatch to the batch-1, two-user
or lane path (_launch), reading any round's result into RetainedProposals (_collect), INSKIP and the early
lane round (LANE_EARLY)."""

import time

import torch
from loguru import logger

import ttnn

from .verify import split_flag
from .vllm import K, RetainedProposal
from .vllm_batched_config import (
    _dbin,
    B1_ROWS,
    B1_V4,
    B1_V4_FULL,
    B2_3,
    B2_GATE,
    B2_LOOK,
    BA_SORT,
    COMPACT,
    DIST_NAMES,
    INSKIP,
    KQ,
    LANE4_LOOK,
    LANE_EARLY,
    LANE_LOOK,
    LOOKUP,
    SAMPLE,
    SWR,
    USERS,
)


class _RoundsMixin:
    """GptOssBatchedDFlashForCausalLM (vllm_batched.py) methods: round launch / collect and the lane rounds."""

    # -- rounds ------------------------------------------------------------------------------------------------------
    def _upload_tables(self, live, r, order=None):
        """Lane r's device page tables for one round. live[u]: whether row u is live; a live row reads its target page
        table row and its slot's drafter cache, any other row the null block and the spare drafter cache. order: the
        slot of each lane row (compacted lanes), else row u is slot u."""
        U = r.users
        sl = order if order is not None else list(range(U))
        tgt = torch.zeros(U, self._dflash_pt_width, dtype=torch.int32)
        drf = r.draft.user_tables[[self._phys[sl[u]] if live[u] else self._spare for u in range(U)]].contiguous()
        for u in range(U):
            if live[u]:
                tgt[u] = self._pt[sl[u]]
        old = self._uploaded.get(U, (None, None, None))
        todo = [(tgt, old[0], r.page_table), (drf, old[1], r.draft.page_table)]
        swa = None
        if SWR:
            swa = torch.zeros(U, self._dflash_pt_width, dtype=torch.int32)
            for u in range(U):
                if live[u]:
                    swa[u] = self._swr.rows[self._phys[sl[u]]]
            todo.append((swa, old[2], r.swa_page_table))
        for new, prev, dst in todo:
            if prev is None or not torch.equal(new, prev):
                host = ttnn.from_torch(new, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))
                ttnn.copy_host_to_device_tensor(host, dst)
        self._uploaded[U] = (tgt, drf, swa)
        if SAMPLE and getattr(getattr(r, "lane", None), "samp", None) is not None:
            # (SAMPLE) each lane row's user's sampling parameters, written when they change
            from .batched import _LaneSample

            samp = getattr(self, "_samp", None) or [(0, 0.0, 1, 1.0)] * USERS
            words = _LaneSample.param_words([samp[sl[u]] if live[u] else (0, 0.0, 1, 1.0) for u in range(U)])
            if r.lane.samp_w != words:
                host = ttnn.from_torch(torch.tensor(words, dtype=torch.int32).reshape(1, 4 * U), dtype=ttnn.uint32,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, r.lane.samp)
                r.lane.samp_w = words
                self._lstat["samp_w"] = self._lstat.get("samp_w", 0) + 1
        kcap = None
        if LANE_EARLY and getattr(r.lane, "kcap", None) is not None:
            # each live row's last allocated KV position (dead rows: no cap); the limit: live rows uncapped, dead 0
            bs = int(self._dflash.draft.block_size)
            nb = (tgt != 0).int().cumprod(-1).sum(-1).tolist()
            kcap = [int(nb[u]) * bs - 1 if live[u] else 10**7 for u in range(U)]
            if self._kcap_up.get(U) != kcap:
                t = torch.tensor(kcap, dtype=torch.float32).reshape(1, 1, 1, U)
                host = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, r.lane.kcap)
                self._kcap_up[U] = kcap
            if self._limit_live.get(U) != tuple(live):
                t = torch.tensor([1.0e7 if x else 0.0 for x in live], dtype=torch.float32).reshape(1, 1, 1, U)
                host = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, r.lane.limit)
                self._limit_live[U] = tuple(live)
        return kcap

    def _launch(self, rows):
        out = self._launch_impl(rows)
        self._last_launch = out
        return out

    def _launch_impl(self, rows):
        """Queue one traced round and non-blocking reads of its ids. rows: {row: (anchor token, anchor position)} of
        the live rows (the inputs are written from the host: the round does not depend on the device's own next
        inputs, so any other round may run in between)."""
        self._lkpre = None
        self._b2_devk, self._b2_dev = getattr(self, "_b2_dev", None), None
        pen_ = self._pen is not None and any(self._pen.active(u) for u in rows if u < USERS)
        if pen_:  # (DFLASH_PEN: the lanes apply penalties; B1_PEN: batch-1 rounds too)
            if (
                self._b1_pen
                and len(rows) <= B1_ROWS
                and all(self._pen_b1(u) for u in rows if u < USERS and self._pen.active(u))
            ):
                self._lstat["pb1_launch"] = self._lstat.get("pb1_launch", 0) + 1
                return self._launch_lanes(rows, pen_b1=True)
            return self._launch_lanes(rows, pen_=True)
        return self._launch_lanes(rows)

    def _launch_lanes(self, rows, pen_=False, pen_b1=False):
        if self._b2 is not None and len(rows) == 2 and not pen_ and not pen_b1:
            if not (B2_GATE and LOOKUP and self._b1.lookup_trace is not None and self._b2_any_lookup(rows)):
                return self._launch_b2(rows)
            if B2_LOOK and self._b2.tlook and self._lkpre is not None:
                look = {u: v[1] for u, v in self._lkpre.items() if v[1] is not None}
                self._lkpre, self._shadow = None, None
                return self._launch_b2(rows, look=look)
            self._lstat["b2skip"] = self._lstat.get("b2skip", 0) + 1
        if (
            B2_3
            and not pen_
            and not pen_b1
            and self._b2 is not None
            and self._b2.trace is not None
            and len(rows) == 3
            and self._b1.round_trace is not None
        ):
            pair = self._b2_pair(rows)
            if pair is not None:
                b2d = self._launch_b2({u: rows[u] for u in pair})
                subs = [self._launch_b1(u, *rows[u]) for u in sorted(rows) if u not in pair]
                self._lstat["b23"] = self._lstat.get("b23", 0) + 1
                return dict(
                    rows=dict(rows), subs=subs, b2sub=b2d, event=subs[-1][2], users=1, b1=True, t0=time.perf_counter()
                )
            self._lstat["b23skip"] = self._lstat.get("b23skip", 0) + 1
        if self._b1 is not None and len(rows) <= B1_ROWS and not pen_:
            subs = [self._launch_b1(u, *rows[u]) for u in sorted(rows)]
            return dict(rows=dict(rows), subs=subs, event=subs[-1][2], users=1, b1=True, t0=time.perf_counter())
        isk_order = None
        if COMPACT:  # lane row j runs slot order[j]: the smallest lane holding as many rows as are live
            # (DFLASH_BA_SORT: longest context first, so each block-attention program's users have similar
            # histories: a program takes as long as its longest user)
            order = sorted(rows, key=lambda u: (-rows[u][1], u)) if BA_SORT else sorted(rows)
            if pen_:  # (DFLASH_PEN: the smallest lane with the penalised round; one slot per row)
                U = min(L for L, r_ in self._lanes.items() if r_.pen is not None and L >= len(order))
                r = self._lanes[U]
            else:
                U = min(L for L in self._lanes if L >= len(order))
                r = self._lanes[U]
                isk_order = self._inskip_order(rows, U) if INSKIP and LANE_EARLY else None
                if isk_order is not None:
                    order = isk_order
            live = [j < len(order) for j in range(U)]
            mask = int(r.draft.mask_token_id)
            starts = [rows[order[j]][1] if live[j] else 0 for j in range(U)]
            lasts = [rows[order[j]][0] if live[j] else mask for j in range(U)]
            kcap_ = self._upload_tables(live, r, list(order) + [0] * (U - len(order)))
            col = {u: j for j, u in enumerate(order)}
        else:
            top = max(rows) + 1
            U = min(L for L in self._lanes if L >= top and (not pen_ or self._lanes[L].pen is not None))
            r = self._lanes[U]
            live = [u in rows for u in range(U)]
            mask = int(r.draft.mask_token_id)
            starts = [rows[u][1] if live[u] else 0 for u in range(U)]
            lasts = [rows[u][0] if live[u] else mask for u in range(U)]
            kcap_ = self._upload_tables(live, r)
            col = {u: u for u in rows}
        if COMPACT and isk_order is not None:
            self._bstats["inskip"] = self._bstats.get("inskip", 0) + 1  # (the device wrote these inputs)
        else:
            r._set_inputs(starts, lasts)
        looks = {}
        if LOOKUP and LANE_LOOK and (r.block == K + 1 or (LANE4_LOOK and r.block > 1)):
            lk = None
            for u in rows:
                if self._hist[u] is None:
                    continue
                c = self._lookup(u, int(rows[u][0]), int(rows[u][1]))
                self._shadow = None
                if c is None:
                    continue
                if lk is None:
                    lk = torch.full((1, 1, r.rows, 1), -1.0)
                for i in range(1, r.block):  # (a 4-row lane takes the first 3 lookup drafts)
                    lk[0, 0, i * U + col[u], 0] = float(c[i - 1])
                looks[u] = 1 + self._lsrc
            r.set_look(lk)
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(U, 0)
        self._bstats["lane_rounds"][U] += 1
        self._lseq = getattr(self, "_lseq", 0) + 1  # (INSKIP: lane rounds enqueued)
        r._m_last_head = None  # (DFLASH_MASK: a full round reuses the lane's inputs: no tail on an earlier head)
        if r.pen is not None:  # (DFLASH_PEN: lane user j -> its row's penalty slot; the penalised trace when any)
            sl_ = [-1] * U
            for u_, j_ in col.items():
                if u_ < USERS and self._pen.active(u_):
                    sl_[j_] = u_
            r.set_pen_slots(sl_)
            r.pen_on = pen_
        if r.traces is not None:
            host, event = r._enqueue_round()
        else:  # (before the warmup's capture)
            host, event = [t.cpu() for t in r._round_pass()], None
        out_ = dict(
            rows=dict(rows),
            host=host,
            event=event,
            users=U,
            looks=looks,
            col=col,
            t_enq=time.perf_counter(),
            block=r.block,
            kcap=kcap_,
            pf=self._pf_n,
            lseq=self._lseq,
        )
        return out_

    def _pen_word(self, u):
        """(B1_PEN) the batch-1 merges' penalty word for row u (slot + 1; 0: no penalties)."""
        return u + 1 if self._b1_pen and self._pen.active(u) and self._pen_b1(u) else 0

    def _pen_b1(self, u):
        """(B1_PEN) whether row u's penalties can run in the batch-1 verify merge: non-negative penalties, its
        state written."""
        if not self._b1_pen or u >= USERS or not self._pen.active(u) or not self._pen.ready[u]:
            return False
        pres, freq, rep = self._pen.params[u]
        return pres >= 0.0 and freq >= 0.0 and rep >= 1.0

    def _collect(self, pending, cb=None):
        """{row: RetainedProposal} of a launched round. cb (batch-1 rounds only): called with (row, proposal) as each
        row's own round is read (each waited for on its own event)."""
        t = time.perf_counter()
        if cb is not None and not pending.get("b1"):
            cb = None
        if pending["event"] is not None and cb is None:
            ttnn.event_synchronize(pending["event"])
        self._t_coll = time.perf_counter()  # (the device is idle from here until the next round is enqueued)
        self._t_prev_ready, self._t_ready = getattr(self, "_t_ready", 0.0), self._t_coll
        self._bstats["t_wait"] += self._t_coll - t
        if (
            pending.get("t0") is not None
            and self._t_coll - t > 1e-4
            and len(pending["subs"]) == 1
            and pending.get("b2sub") is None
        ):
            # (diagnosis) launch -> done wall of a pipelined batch-1 round the host waited for: d = drafter, l = lookup
            k_ = "wl" if pending["subs"][0][4] else "wd"
            w_ = self._lstat.setdefault(k_, [0.0, 0, 0.0])
            w_[0] += (self._t_coll - pending["t0"]) * 1e3
            w_[1] += 1
            w_[2] += (self._t_coll - t) * 1e3
        if pending.get("b2"):
            if pending.get("t2") is not None and self._t_coll - t > 1e-4:
                w_ = self._lstat.setdefault("w2", [0.0, 0, 0.0])
                w_[0] += (self._t_coll - pending["t2"]) * 1e3
                w_[1] += 1
                w_[2] += (self._t_coll - t) * 1e3
            return self._collect_b2(pending)
        if False:
            from .two_user import R as R2

            res = ttnn.to_torch(ttnn.get_device_tensors(pending["host"])[0]).reshape(-1).long().tolist()
            out = {}
            for s_, u in enumerate(pending["b2"]):
                anchor, pos = pending["rows"][u]
                assert res[R2 * s_] == anchor, f"two-user DFlash round anchor {res[R2 * s_]} != {anchor} (row {u})"
                post = res[2 * R2 + R2 * s_ : 2 * R2 + R2 * s_ + R2]
                # R2 - 1 drafts, then valid ids that cannot match (acceptance stops at R2 - 1)
                drafts = res[R2 * s_ + 1 : R2 * s_ + R2] + [(post[-1] + 1) % 200000] * (K + 1 - R2)
                post = post + [post[-1]] * (K + 1 - R2)
                out[u] = RetainedProposal(anchor, pos, drafts, post)
                a = out[u].accepted() + 1
                self._lstat["b2r"] = self._lstat.get("b2r", 0) + 1
                self._lstat["b2a"] = self._lstat.get("b2a", 0) + a
            return out
        if pending.get("b1"):
            M, out = self._b1.verify.M, {}
            if pending.get("b2sub") is not None:  # (r1x B2_3: the step's two-user round, queued first)
                b2p = pending["b2sub"]
                if cb is not None and b2p["event"] is not None:
                    ttnn.event_synchronize(b2p["event"])
                for u_, p_ in self._collect_b2(b2p).items():
                    out[u_] = p_
                    if cb is not None:
                        cb(u_, p_)
            for u, host, ev_, seq, look in pending["subs"]:
                if cb is not None and ev_ is not None:
                    t_w = time.perf_counter()
                    ttnn.event_synchronize(ev_)
                    self._t_coll = time.perf_counter()
                    self._bstats["t_wait"] += self._t_coll - t_w
                res = ttnn.to_torch(ttnn.get_device_tensors(host)[0]).reshape(-1).long().tolist()
                pfl_ = None
                if self._b1_pen:  # (B1_PEN: a penalised round whose argmax may lie outside the candidates)
                    res, pfl_ = split_flag(res)
                    if pfl_ is not None:
                        self._lstat["pb1f"] = self._lstat.get("pb1f", 0) + 1
                        self._lstat.setdefault("pb1fr", [0] * 8)[pfl_] += 1
                v4s_ = getattr(self, "_v4seq", None)
                v4_ = bool(v4s_) and seq in v4s_
                if v4_:  # (B1_V4) [4 block tokens, 4 target argmaxes]
                    v4s_.discard(seq)
                    anchor, pos = pending["rows"][u]
                    assert res[0] == anchor, f"batch-1 4-row round anchor {res[0]} != {anchor} (row {u})"
                    # (TREE: the merged tree output marks unused rows INV; as the two-user rounds, valid ids that
                    # cannot match there: acceptance stops at the first)
                    p4_ = [0 if x == 0xFFFFFFFF else x for x in res[4:8]]  # (unused rows: past the accepted count)
                    d4_ = [(p4_[i] + 1) % 200000 if res[1 + i] == 0xFFFFFFFF else res[1 + i] for i in range(3)]
                    out[u] = RetainedProposal(anchor, pos, d4_, p4_)
                    out[u].pen_flag = pfl_
                    a = out[u].accepted() + 1
                    self._lstat.setdefault("h4", [0] * 5)[min(a, 4)] += 1
                    self._lstat["dr"] += 1
                    self._lstat["da"] += a
                    self._lstat["h"][min(a, 8)] += 1
                    self._dema[u] += 0.1 * ((B1_V4_FULL if a >= 4 else a) - self._dema[u])
                    self._rq[u][2] += 1
                    self._rq[u][3] += a
                    self._shseq = None
                    if seq == self._b1_seq:
                        self._b1_dev = (u, *(int(x) for x in out[u].device_next())) if pfl_ is None else None
                    if cb is not None:
                        cb(u, out[u])
                    continue
                for i_ in range(1, K + 1):
                    if res[i_] == 4294967295:  # (an invalid draft row: a token that cannot match)
                        res[i_] = (res[M + i_ - 1] + 1) % 200000
                anchor, pos = pending["rows"][u]
                assert res[0] == anchor, f"batch-1 DFlash round anchor {res[0]} != {anchor} (row {u})"
                out[u] = RetainedProposal(anchor, pos, res[1 : K + 1], res[M : M + K + 1])
                out[u].pen_flag = pfl_
                a = out[u].accepted() + 1
                if B1_V4 and not look:
                    self._lstat.setdefault("h8d", [0] * 9)[min(a, 8)] += 1
                q_ = self._rq[u]
                pk_ = ("l" if look else "d") + ("post" if self._post[u] else "pre")
                pv_ = self._lstat.setdefault(pk_, [0, 0])
                pv_[0] += 1
                pv_[1] += a
                t_now = time.perf_counter()
                if (
                    q_[4] and t_now - q_[4] < 0.05
                ):  # wall time between this row's consecutive results, by the previous round's kind
                    if q_[9]:
                        q_[7] += t_now - q_[4]
                        q_[8] += 1
                    else:
                        q_[5] += t_now - q_[4]
                        q_[6] += 1
                q_[4], q_[9] = t_now, 1 if look else 0
                if look:
                    self._dtaken(u, a)
                    self._lstat["lr"] += 1
                    self._lstat["la"] += a
                    e = self._lema[u]
                    e[look - 1] += 0.25 * (a - e[look - 1])
                    self._rq[u][0] += 1
                    self._rq[u][1] += a
                else:
                    self._lstat["dr"] += 1
                    self._lstat["da"] += a
                    self._lstat["h"][min(a, 8)] += 1
                    # (img_b1k) drafter-round tokens by the row's pre-round dema bucket (dh: [<1.5, <2, .., >=4]) and by
                    # its previous drafter round's tokens (ph): data for the 4-row verify policy (B1_V4)
                    db_ = min(6, max(0, int((self._dema[u] - 1.0) * 2)))
                    self._lstat.setdefault("dh", [[0] * 9 for _ in range(7)])[db_][min(a, 8)] += 1
                    pv_ = getattr(self, "_dprev", None)
                    if pv_ is None:
                        pv_ = self._dprev = [0] * USERS
                    self._lstat.setdefault("ph", [[0] * 9 for _ in range(9)])[min(pv_[u], 8)][min(a, 8)] += 1
                    pv_[u] = a
                    ss = getattr(self, "_shseq", None)
                    if ss is not None and ss[0] == seq:
                        self._shseq = None
                        cand, tg = ss[1][2], res[M : M + a]  # (the target's true next tokens: a of them are valid)
                        c = 1
                        while c <= len(tg) and c - 1 < len(cand) and cand[c - 1] == tg[c - 1]:
                            c += 1
                        c = min(c, a + 1 if c > a else c)  # (c == a + 1: every valid one matched, a lower bound)
                        b = self._lstat.setdefault("sh", {}).setdefault(ss[1][1], [0, 0, 0, 0, 0])
                        b[0] += 1
                        b[1] += a
                        b[2] += c
                        b[3] += 1 if c > a else 0
                        b[4] += 1 if a == 1 else 0
                        if (
                            len(ss[1]) > 3
                        ):  # (per distance bucket: [skipped candidates checked, drafter tokens, candidate tokens])
                            b = self._lstat.setdefault("dsk_eval", [[0, 0, 0] for _ in DIST_NAMES])[_dbin(ss[1][3])]
                            b[0] += 1
                            b[1] += a
                            b[2] += c
                    self._dema[u] += 0.1 * (a - self._dema[u])
                    self._rq[u][2] += 1
                    self._rq[u][3] += a
                    o_ = (
                        int(pos) - self._plen[u]
                    )  # drafter acceptance by output position bucket (0-128, -512, -1024, more)
                    bk = 0 if o_ < 128 else 1 if o_ < 512 else 2 if o_ < 1024 else 3
                    self._rq[u][10 + 2 * bk] += a
                    self._rq[u][11 + 2 * bk] += 1
                if seq == self._b1_seq:  # (the latest batch-1 round: the device holds its next inputs)
                    self._b1_dev = (u, *(int(x) for x in out[u].device_next())) if pfl_ is None else None
                if cb is not None:
                    cb(u, out[u])
            return out
        dr, post = (
            ttnn.to_torch(ttnn.get_device_tensors(h)[0]).reshape(-1).long().tolist() for h in pending["host"][:2]
        )
        U, rows = pending["users"], pending["rows"]
        col = pending.get("col") or {u: u for u in rows}
        if pending.get("t_enq") is not None:
            t_r = self._t_coll
            t_s = max(pending["t_enq"], self._t_prev_ready)
            if t_r - t - 1e-4 > 0 and t_r - t_s < 0.2:
                st_ = self._lstat.setdefault(f"L{U}", [0, 0.0, 0, 0])
                st_[0] += 1
                st_[1] += (t_r - t_s) * 1e3
                st_[2] += len(rows)
                st_[3] += sum(int(rows[u][1]) for u in rows) // max(1, len(rows))
        B_ = pending.get("block", K + 1)
        out = {}
        for u in rows:
            d_ = [dr[i * U + col[u]] for i in range(1, B_)]
            p_ = [post[i * U + col[u]] for i in range(B_)]
            out[u] = RetainedProposal(rows[u][0], rows[u][1], d_, p_)
        if INSKIP and LANE_EARLY:
            self._inskip_note(pending, out, U, col, B_)
        if LOOKUP and LANE_LOOK:
            looks = pending.get("looks") or {}
            for u, p in out.items():
                a = p.accepted() + 1
                look = looks.get(u)
                if look:
                    self._dtaken(u, a)
                    self._lstat["llr"] = self._lstat.get("llr", 0) + 1
                    self._lstat["lla"] = self._lstat.get("lla", 0) + a
                    e = self._lema[u]
                    e[look - 1] += 0.25 * (a - e[look - 1])
                else:
                    self._lstat["ldr"] = self._lstat.get("ldr", 0) + 1
                    self._lstat["lda"] = self._lstat.get("lda", 0) + a
                    self._dema[u] += 0.1 * (a - self._dema[u])
        return out

    def _inskip_note(self, pending, out, U, col, B_):
        """(INSKIP) after a lane round's collect: each row's (token, position) its acceptance wrote on the device
        as the lane's next inputs, if every lane row was live and no row's acceptance hit its KV cap (as _early_finish
        checks); else nothing."""
        self._inskip = None
        kc = pending.get("kcap")
        if (
            kc is None
            or B_ != K + 1
            or len(out) != U
            or pending.get("lseq") is None
            or pending.get("lseq") != getattr(self, "_lseq", None)
        ):
            return
        nxt = {}
        for u, p in out.items():
            k = p.accepted()
            if k != min(k, kc[col[u]] - int(p.anchor_position)):
                return
            tok, pos = p.device_next()
            nxt[u] = (int(tok), int(pos))
        self._inskip = dict(U=U, col=dict(col), nxt=nxt, lseq=pending["lseq"], pf=pending.get("pf"))

    def _inskip_check(self, r, starts, lasts):
        """(DFLASH_INSKIP_CHECK) the lane's device inputs vs what _set_inputs would write (blocking reads)."""
        U, B = r.users, r.block
        lane = r.lane
        toks = torch.full((1, r.rows), int(r.draft.mask_token_id), dtype=torch.int32)
        toks[0, :U] = torch.tensor(lasts, dtype=torch.int32)
        st = torch.tensor(starts, dtype=torch.int32)
        steps = st[None] + torch.arange(B)[:, None]
        vi = torch.cat([steps.reshape(-1), steps.T.reshape(-1), st + B - 1]).to(torch.int64)
        vu = torch.cat([toks.reshape(-1), steps.reshape(-1)]).to(torch.int64)
        di = ttnn.to_torch(ttnn.get_device_tensors(lane.in_i)[0]).reshape(-1)[: vi.numel()].to(torch.int64)
        du = ttnn.to_torch(ttnn.get_device_tensors(lane.in_u)[0]).reshape(-1)[: vu.numel()].to(torch.int64) & 0xFFFFFFFF
        s = self._bstats
        s["inskip_chk"] = s.get("inskip_chk", 0) + 1
        if not (torch.equal(di, vi) and torch.equal(du, vu & 0xFFFFFFFF)):
            s["inskip_bad"] = s.get("inskip_bad", 0) + 1
            if s["inskip_bad"] <= 5:
                bi = (di != vi).nonzero().reshape(-1)[:6].tolist()
                bu = (du != (vu & 0xFFFFFFFF)).nonzero().reshape(-1)[:6].tolist()
                logger.info(
                    f"DFLASH_INSKIP_CHECK mismatch lane {U}: in_i idx {bi} dev {[int(di[i]) for i in bi]} "
                    f"host {[int(vi[i]) for i in bi]}; in_u idx {bu} dev {[int(du[i]) for i in bu]} "
                    f"host {[int(vu[i]) for i in bu]}"
                )
        if s["inskip_chk"] % 500 == 0:
            logger.info(f"DFLASH_INSKIP_CHECK {s['inskip_chk']} checked, {s.get('inskip_bad', 0)} mismatched")

    def _inskip_order(self, rows, U):
        """(INSKIP) the lane order of the noted round when lane U's device-written inputs are exactly rows'
        (token, position) and no lane round or prefill ran since, else None."""
        d = getattr(self, "_inskip", None)
        if (
            d is None
            or d["U"] != U
            or d["lseq"] != getattr(self, "_lseq", None)
            or d["pf"] != self._pf_n
            or len(rows) != U
            or set(rows) != set(d["col"])
            or self._lanes[U].block != K + 1
        ):
            return None
        for u, rp in rows.items():
            if (int(rp[0]), int(rp[1])) != d["nxt"][u]:
                return None
        order = [None] * U
        for u, j in d["col"].items():
            order[j] = u
        return order

    def _round(self, rows):
        """One round now. Returns {row: RetainedProposal}."""
        return self._collect(self._launch(rows))

    def _lane_early(self, ahead, keep):
        """(LANE_EARLY) Wait for `ahead` (a lane round, the latest queued) and queue the round after it from the inputs
        its acceptance wrote on the device, for the rows `keep` (every live row), without lookup drafts. None when it
        cannot."""
        s = self._bstats
        if (
            ahead.get("b1")
            or ahead.get("b2")
            or ahead.get("kcap") is None
            or ahead is not self._last_launch
            or ahead.get("pf") != self._pf_n
        ):
            return None
        if ahead.get("looks"):  # (the host's way keeps the lookup drafts going)
            s["early_skip_look"] = s.get("early_skip_look", 0) + 1
            return None
        if self._le_block:
            self._le_block = False
            s["early_skip_look"] = s.get("early_skip_look", 0) + 1
            return None
        if self._stale or self._fresh or any(self._withheld[u] for u in keep):
            return None
        U = ahead["users"]
        r = self._lanes.get(U)
        if r is None or r.traces is None or ahead.get("block", K + 1) != r.block:
            return None
        col = ahead.get("col") or {u: u for u in ahead["rows"]}
        if set(col) != set(keep) or len(set(col.values())) != len(col) or max(col.values()) >= U:
            return None
        order = [None] * U
        for u, j in col.items():
            order[j] = u
        live = [x is not None for x in order]
        order = [x if x is not None else 0 for x in order]
        t = time.perf_counter()
        if ahead["event"] is not None:
            ttnn.event_synchronize(ahead["event"])
        s["t_wait"] += time.perf_counter() - t
        kcap = self._upload_tables(live, r, order)
        if kcap is None:
            return None
        self._b2_dev = None  # (as _launch_impl: any other launch invalidates the two-user round's device inputs)
        r.set_look(None)
        self._lseq = getattr(self, "_lseq", 0) + 1  # (INSKIP: lane rounds enqueued)
        if r.pen is not None:  # (DFLASH_PEN: the rows' penalty slots, after any slot remap)
            sl_ = [-1] * U
            for u_, j_ in col.items():
                if u_ < USERS and self._pen.active(u_):
                    sl_[j_] = u_
            r.set_pen_slots(sl_)
            r.pen_on = any(x >= 0 for x in sl_)
        elif self._pen is not None and any(self._pen.active(u_) for u_ in col if u_ < USERS):
            return None
        r._m_last_head = None  # (DFLASH_MASK: no tail on an earlier head after a full round)
        host, event = r._enqueue_round()
        s["rounds"] += 1
        s.setdefault("lane_rounds", {}).setdefault(U, 0)
        s["lane_rounds"][U] += 1
        s["early_launched"] = s.get("early_launched", 0) + 1
        pending = dict(
            rows=None,
            host=host,
            event=event,
            users=U,
            looks={},
            col=dict(col),
            t_enq=time.perf_counter(),
            block=r.block,
            kcap=kcap,
            pf=self._pf_n,
            early=True,
            lseq=self._lseq,
        )
        self._last_launch = pending
        return pending

    def _early_finish(self, early, ahead, props, max_len):
        """(LANE_EARLY) Make the early round the round queued ahead if each row's next (token, position) the host
        derives (as _queue_next would) equals the device's (accepted drafts capped at the row's KV cap of `ahead`) and
        every next anchor is allocated."""
        rows = set(early["col"])
        if set(props) != rows:
            return False
        col, kc = early["col"], ahead["kcap"]
        nxt, alloc = {}, {}
        for u in sorted(rows):
            p = props[u]
            if self._withheld[u]:
                return False
            k = p.accepted()
            if k != min(k, kc[col[u]] - int(p.anchor_position)):
                return False
            tok, pos = p.device_next()
            if LOOKUP and self._hist[u] is not None:
                self._hist_set(u, p.anchor_position, [p.anchor_token] + list(p.drafts[:k]) + [tok])
            n = min(KQ, self._allocated_drafts(u, pos), max_len - 1 - pos)
            if n <= 0:
                return False
            nxt[u], alloc[u] = (tok, pos), n
        early["rows"], early["alloc"] = nxt, alloc
        self._ahead = early
        s = self._bstats
        s["early_used"] = s.get("early_used", 0) + 1
        r = self._lanes[early["users"]]
        if (
            LOOKUP
            and LANE_LOOK
            and (r.block == K + 1 or (LANE4_LOOK and r.block > 1))
        ):
            # (would the host's round have had lookup drafts? then the next round goes the host's way; the probe
            # leaves the lookup gate's state as it was)
            for u, (tok, pos) in nxt.items():
                if self._hist[u] is None:
                    continue
                sk_, lkd_ = self._lskip[u], dict(getattr(self, "_lkd", None) or {})
                sh_, src_ = getattr(self, "_shadow", None), getattr(self, "_lsrc", 0)
                c = self._lookup(u, int(tok), int(pos))
                self._lskip[u], self._lkd, self._shadow, self._lsrc = sk_, lkd_, sh_, src_
                if c is not None:
                    self._le_block = True
                    s["early_look_block"] = s.get("early_look_block", 0) + 1
                    break
        return True
