# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-step bookkeeping around the rounds: slot_remap and page tables of a decode step, the plain decode for rows no
round answers, the round queued ahead (_queue_next, _drop_ahead) and the KV-allocated draft count."""

import time

import torch
from loguru import logger

import ttnn

from .verify import split_flag
from .vllm import K, RetainedProposal
from .vllm_batched_config import KQ, LOOKUP, MASK_SALT, SAMPLE, USERS


class _StepMixin:
    """GptOssBatchedDFlashForCausalLM (vllm_batched.py) methods: decode-step bookkeeping and the round queued ahead."""

    def _drop_ahead(self, why="other"):
        if self._ahead is not None:
            k_ = f"drop_{why}_{'b1' if self._ahead.get('b1') else 'L%d' % len(self._ahead.get('rows') or ())}"
            self._lstat[k_] = self._lstat.get(k_, 0) + 1
            ev = self._ahead["event"]
            if ev is not None:
                ttnn.event_synchronize(ev)
            self._ahead = None
            self._bstats["ahead_dropped"] += 1

    def _allocated_drafts(self, row, position):
        """How many of the round's drafts at `position` have their KV slots allocated: the anchor (position) and the
        accepted drafts (position + 1 ..) must land in real blocks; block 0 is vLLM's null block. Blocks of vLLM's
        KV block size (the page table's), not the drafter's."""
        bs = int(self._kv_block_size)
        pt = self._pt[row]
        n = -1
        for p in range(position, position + KQ + 1):
            b = p // bs
            if b >= pt.numel() or int(pt[b]) == 0:
                break
            n += 1
        return n  # -1: the anchor itself is unallocated

    # -- decode / verify ---------------------------------------------------------------------------------------------
    def _note_step(self, kwargs, rows):
        remap = kwargs.get("slot_remap")
        if remap is not None:
            # row i now holds the state of slot remap[i]: the drafter caches and proposals follow
            remap = [int(x) for x in torch.as_tensor(remap).reshape(-1).tolist()][:USERS]
            if sorted(remap) != list(range(len(remap))):
                raise RuntimeError(f"gpt-oss batched DFlash: slot_remap {remap} is not a permutation of its rows")
            if remap != list(range(len(remap))):
                if self._pen is not None:  # (DFLASH_PEN: the penalty state moves with the request, on device)
                    self._pen.permute(remap)
                self._phys = [self._phys[s] for s in remap] + self._phys[len(remap) :]
                self._props = [self._props[s] for s in remap] + self._props[len(remap) :]
                self._withheld = [self._withheld[s] for s in remap] + self._withheld[len(remap) :]
                self._mmode = [self._mmode[s] for s in remap] + self._mmode[len(remap) :]
                self._mhead = None  # (DFLASH_MASK: the queued head used the old rows)
                self._hist = [self._hist[s] for s in remap] + self._hist[len(remap) :]
                self._lidx = [self._lidx[s] for s in remap] + self._lidx[len(remap) :]
                for name in ("_plen", "_dema", "_lema", "_lskip", "_rq", "_post", "_pe"):
                    v = getattr(self, name)
                    setattr(self, name, [v[s] for s in remap] + v[len(remap) :])
                inv = {o: i for i, o in enumerate(remap)}
                ah = self._ahead
                lane_ok_ = ah is not None and not ah.get("b1") and not ah.get("b2")
                if ah is not None and (ah.get("b1") or lane_ok_) and all(u in inv for u in ah["rows"]):
                    # (a round's result for a row depends only on that row's own inputs, and the remap moves no
                    # device data: rename its rows; a lane round's columns follow through its col map)
                    ah["rows"] = {inv[u]: v for u, v in ah["rows"].items()}
                    if "alloc" in ah:
                        ah["alloc"] = {inv[u]: v for u, v in ah["alloc"].items()}
                    if "subs" in ah:
                        ah["subs"] = [(inv[sb[0]],) + tuple(sb[1:]) for sb in ah["subs"]]
                    if ah.get("b2sub") is not None:  # (r1x B2_3)
                        b_ = ah["b2sub"]
                        b_["rows"] = {inv[u]: v for u, v in b_["rows"].items()}
                        b_["b2"] = [inv[u] for u in b_["b2"]]
                    if ah.get("col"):
                        ah["col"] = {inv[u]: v for u, v in ah["col"].items()}
                    if ah.get("looks"):
                        ah["looks"] = {inv[u]: v for u, v in ah["looks"].items() if u in inv}
                    if ah.get("got"):
                        ah["got"] = {inv[u]: v for u, v in ah["got"].items() if u in inv}
                    if lane_ok_:
                        self._bstats["ahead_remapped_lane"] = self._bstats.get("ahead_remapped_lane", 0) + 1
                        ah["remapped"] = True
                    if self._b1_dev is not None and self._b1_dev[0] in inv:
                        self._b1_dev = (inv[self._b1_dev[0]],) + tuple(self._b1_dev[1:])
                    self._fresh = {inv.get(u, u) for u in self._fresh}
                    self._bstats["ahead_remapped"] = self._bstats.get("ahead_remapped", 0) + 1
                else:
                    self._stale = True  # (a round queued ahead used the old rows)
        pt = kwargs.get("page_table")
        if pt is not None:
            n = min(pt.shape[-1], self._dflash_pt_width)
            self._pt.zero_()
            self._pt[: min(rows, USERS), :n] = pt[: min(rows, USERS), :n].int()

    def _pen_update(self, kwargs, live, anchors=None):
        """(DFLASH_PEN) Each live row's penalties from the step's sampling parameters; a penalised row whose state is
        not written for its request (new, or moved by a slot remap) gets it from the step's token histories. Returns
        those rows: their proposals predate the state and are recomputed (and no round queued ahead holds them)."""
        P, sp = self._pen, kwargs.get("sampling_params")
        pt, ot = kwargs.get("prompt_tokens"), kwargs.get("output_tokens")
        out = set()
        for u in live:
            if sp is None:
                P.release(u)
                continue
            P.set_params(
                u,
                self._value(getattr(sp, "presence_penalty", None), u, 0.0),
                self._value(getattr(sp, "frequency_penalty", None), u, 0.0),
                self._value(getattr(sp, "repetition_penalty", None), u, 1.0),
            )
            if not P.active(u) or P.ready[u]:
                continue
            if pt is None or ot is None or u >= pt.shape[0] or u >= ot.shape[0]:
                if not self._pen_warned:
                    logger.warning(
                        "gpt-oss batched DFlash: DFLASH_PEN: a penalised row without token histories; "
                        "its penalties are not applied"
                    )
                    self._pen_warned = True
                P.release(u)
                continue
            p_ = pt[u].reshape(-1)
            o_ = ot[u].reshape(-1)
            P.write_rows(u, p_[p_ >= 0].tolist(), o_[o_ >= 0].tolist(), anchor=(anchors or {}).get(u))
            self._lstat["pen_anchor"] = list(P.anchor_stat)
            out.add(u)
            self._fresh.add(u)
        return out

    def _m_b1(self, u, tokens, start_pos, rows, valid, spec_mode, wide=False):
        """(B1_MASK) row u's masked step on the batch-1 runner: a lookup round of the offered drafts (from row
        r of a sampled row's miss: anchor d_r at position + r, its seed salted) whose verify merge applies
        the step's mask columns. Returns the step's proposal, or None (not eligible, or a flagged round: the lanes)."""
        r = self._b1
        gm = self._mstep.get("mask") if self._mstep is not None else None
        ag = getattr(getattr(r, "verify", None), "argmax_gather", None) if r is not None else None
        if gm is None or ag is None or getattr(ag, "mask", None) is None or r.lookup_trace is None or u >= gm.shape[0]:
            return None
        g_ = self._m_greedy(u)
        if getattr(self._props[u], "split", None) is not None:  # (a head on a lane waits for its tail)
            return None
        if self._pen is not None and self._pen.active(u) and not self._pen_word(u):  # (penalties the merge can't apply)
            return None
        blk = [int(x) for x in self._row(tokens, rows, u)]
        pos = int(self._row(start_pos, rows, u)[0])
        n = int(valid[u]) if spec_mode is not None and u < len(valid) else 0
        o_ = self._msub.get(u, 0)
        salt = u in self._msub
        if self._allocated_drafts(u, pos + o_) < K:
            return None
        drafts = blk[1 + o_ : 1 + n]
        orig = list(self._props[u].drafts) if (o_ and self._props[u] is not None) else None
        look = (drafts + (orig[n:] if orig else []) + [drafts[-1] if drafts else blk[o_]] * K)[:K]
        cols = gm[u, o_ : o_ + min(n - o_ + 1, K + 1)]
        # the round: the row's tables, its sampling parameters (salted for a re-drawn position), the mask, the block
        if wide:  # (B1_MASK_WIDE: the lane round queued ahead keeps the other rows; this one starts afresh)
            self._fresh.add(u)
        else:
            self._stale = True  # (a round queued ahead used the unmasked step: the next rounds start from host inputs)
        self._last_launch = None
        self._dl_b1((u,))
        self._b1_page_table(self._pt[u], u)
        self._b1_draft_table(self._phys[u])
        self._b1_swa(self._phys[u])
        sav = self._samp[u] if getattr(self, "_samp", None) is not None else None
        if salt and sav is not None:
            self._samp[u] = ((int(sav[0]) ^ MASK_SALT) & 0x7FFFFFFF,) + tuple(sav[1:])
        try:
            self._samp_apply(r.verify, [u], self._pen_word(u), 1)
        finally:
            if sav is not None:
                self._samp[u] = sav
        ag.upload_mask(cols)
        r.verify.set_positions(pos + o_)
        self._b1_dev = None
        self._b1_seq += 1
        self._bstats["rounds"] += 1
        host, event = r._enqueue_lookup([blk[o_]] + look)
        t = time.perf_counter()
        ttnn.event_synchronize(event)
        self._bstats["t_wait"] += time.perf_counter() - t
        raw = ttnn.to_torch(ttnn.get_device_tensors(host)[0]).reshape(-1).long().tolist()
        res, fl = split_flag(raw)
        B_ = len(res) // 2
        kk = "mb1" if g_ else "mb1t"
        self._lstat[kk] = self._lstat.get(kk, 0) + 1
        if fl is not None:
            self._lstat["mb1_flag"] = self._lstat.get("mb1_flag", 0) + 1
            return None
        post = [0 if x == 0xFFFFFFFF else x for x in res[B_ : 2 * B_]]
        dr = orig if orig is not None else ([int(x) for x in blk[1 : 1 + n]] + look[n:])[:K]
        p = RetainedProposal(blk[0], pos, dr, (blk[1 : o_ + 1] + post)[:B_])
        self._props[u] = p
        return p

    def _m_verify(self, mrows, tokens, start_pos, rows, valid, spec_mode):
        """Answers for mrows from a masked tail: on the head that proposed their drafts when it holds exactly them,
        else on a new head from host inputs (the offered drafts as lookup drafts). The next head is queued behind
        the tail from the device's next inputs."""
        gm = self._mstep.get("mask") if self._mstep is not None else None
        blk, nv, posu, moff = {}, {}, {}, {}
        # (sampled rows) rows whose step re-runs from row r: the kept drafts d_1 .. d_r, the block from d_r
        sub = {u: r_ for u, r_ in self._msub.items() if u in mrows}
        full, dorig = {}, {}
        for u in mrows:
            blk[u] = self._row(tokens, rows, u)
            nv[u] = int(valid[u]) if spec_mode is not None and u < len(valid) else 0
            posu[u] = int(self._row(start_pos, rows, u)[0])
            moff[u] = sub.get(u, 0)
            if u in sub:
                p_ = self._props[u]
                full[u], dorig[u] = list(blk[u]), (list(p_.drafts) if p_ is not None and moff[u] > 0 else [])
                blk[u] = list(blk[u][moff[u] :])
                nv[u] -= moff[u]
                posu[u] += moff[u]
        sav = {}
        if sub:  # (an independent draw at the rejected position: the row's seed salted for this re-run)
            for u in sub:
                sav[u] = self._samp[u]
                self._samp[u] = ((int(sav[u][0]) ^ MASK_SALT) & 0x7FFFFFFF,) + tuple(sav[u][1:])
            self._lstat["m_sub"] = self._lstat.get("m_sub", 0) + len(sub)
        h = None
        hs = {id(getattr(self._props[u], "split", None)) for u in mrows}
        p0 = self._props[next(iter(mrows))]
        if len(hs) == 1 and getattr(p0, "split", None) is not None:
            h_ = p0.split
            if (set(h_["col"]) == set(mrows) and h_ is getattr(h_["r"], "_m_last_head", None)) and all(
                self._props[u].anchor_token == blk[u][0]
                and self._props[u].anchor_position == posu[u]
                and list(blk[u][1 : 1 + nv[u]]) == self._props[u].drafts[: nv[u]]
                and u not in sub
                for u in mrows
            ):
                h = h_
        if h is None:  # (a new head: the offered drafts kept as lookup drafts)
            self._lstat["m_fresh"] = self._lstat.get("m_fresh", 0) + 1
            h = self._m_head(
                {u: (int(blk[u][0]), posu[u]) for u in mrows},
                look={u: list(blk[u][1 : 1 + nv[u]]) for u in mrows if nv[u] > 0},
            )
        r, U, col = h["r"], h["U"], h["col"]
        B_ = r.block
        mk = None
        if gm is not None:
            words = gm.shape[-1]
            for u, j in col.items():
                o_ = moff[u]
                if u < gm.shape[0] and bool((gm[u, o_ : o_ + nv[u] + 1] != -1).any()):
                    if mk is None:
                        mk = torch.full((r.rows, words), -1, dtype=torch.int32)
                    for i in range(min(B_, nv[u] + 1)):
                        mk[i * U + j] = gm[u, o_ + i]
        # the rows' page tables as of this step (a head queued a step ahead holds the previous step's: a row that
        # crossed into a new KV block would write its verify K / V to the null block)
        order_ = sorted(col, key=lambda u_: col[u_])
        self._upload_tables([j < len(order_) for j in range(U)], r, order_ + [0] * (U - len(order_)))
        self._m_pen(r, col, U)
        vhost, vev = r.enqueue_tail(mk)
        for u, x_ in sav.items():
            self._samp[u] = x_
        r._m_last_head = None
        # the rows' next rounds are ordinary ones, from host inputs: only these rows restart when the lanes round
        # queued ahead may keep the others
        self._last_launch = None
        if self._m_keep_ahead(col):
            self._fresh.update(col)
            self._lstat["m_keep"] = self._lstat.get("m_keep", 0) + 1
        else:
            self._stale = True
        self._bstats["rounds"] += 1
        t = time.perf_counter()
        ttnn.event_synchronize(vev)
        self._bstats["t_wait"] += time.perf_counter() - t
        v = ttnn.to_torch(ttnn.get_device_tensors(vhost)[0]).reshape(-1).long().tolist()
        dfull = self._m_drafts(h)  # (read behind the head, before the tail: done)
        out, nxt = {}, {}
        for u, j in col.items():
            post = [v[i * U + j] for i in range(B_)]
            if u in sub:  # (the kept drafts d_1 .. d_r, then the re-run's targets from row r)
                o_ = moff[u]
                p = RetainedProposal(int(full[u][0]), posu[u] - o_, dorig[u], (list(full[u][1 : o_ + 1]) + post)[:B_])
            else:
                p = RetainedProposal(int(blk[u][0]), posu[u], list(dfull[u]), post)
            out[u] = p
            nxt[u] = p.device_next()
            self._props[u] = p
        self._mhead = None
        self._lstat["m_tail"] = self._lstat.get("m_tail", 0) + 1
        if mk is not None:
            self._lstat["m_masked"] = self._lstat.get("m_masked", 0) + 1
        return out

    def _m_propose(self, rows):
        """Split proposals (drafts, the verify pending) for rows {u: (anchor, position)}: the head queued behind the
        latest tail when it predicted these rows, else a head from host inputs."""
        h, self._mhead = self._mhead, None
        if not (
            h is not None
            and h["pf"] == self._pf_n
            and not self._stale
            and set(h["rows"]) == set(rows)
            and all(h["rows"][u] == rp for u, rp in rows.items())
            and not (set(rows) & self._fresh)
        ):
            self._lstat["m_head_miss" if h is not None else "m_head_new"] = (
                self._lstat.get("m_head_miss" if h is not None else "m_head_new", 0) + 1
            )
            h = self._m_head(rows)
        dfull = self._m_drafts(h)
        out = {}
        for u, (a, pos) in rows.items():
            p = RetainedProposal(a, pos, list(dfull[u]), None)
            p.split = h
            out[u] = p
        return out

    def _m_drafts(self, h):
        """The head's drafts per row (read once)."""
        if h["dfull"] is None:
            t = time.perf_counter()
            ttnn.event_synchronize(h["event"])
            self._bstats["t_wait"] += time.perf_counter() - t
            d = ttnn.to_torch(ttnn.get_device_tensors(h["host"])[0]).reshape(-1).long().tolist()
            U, B_ = h["U"], h["r"].block
            h["dfull"] = {u: [d[i * U + j] for i in range(1, B_)] for u, j in h["col"].items()}
        return h["dfull"]

    def _m_pen(self, r, col, U):
        if r.pen is not None:
            sl_ = [-1] * U
            for u_, j_ in col.items():
                if self._pen.active(u_):
                    sl_[j_] = u_
            r.set_pen_slots(sl_)
            r.pen_on = any(x >= 0 for x in sl_)

    def _m_head(self, rows, look=None):
        """Queue a head for rows {u: (anchor token, position)} from host inputs (look: {u: drafts} replacing the
        drafter's). Returns the launch."""
        order = sorted(rows)
        U = self._m_lane(len(order))
        r = self._lanes[U]
        live = [j < len(order) for j in range(U)]
        sl = order + [0] * (U - len(order))
        self._upload_tables(live, r, sl)
        mtok = int(r.draft.mask_token_id)
        r._set_inputs(
            [rows[sl[j]][1] if live[j] else 0 for j in range(U)],
            [rows[sl[j]][0] if live[j] else mtok for j in range(U)],
        )
        col = {u: j for j, u in enumerate(order)}
        lk = None
        if look:
            lk = torch.full((1, 1, r.rows, 1), -1.0)
            for u, ds in look.items():
                for i, d in enumerate(list(ds)[: r.block - 1], start=1):
                    lk[0, 0, i * U + col[u], 0] = float(d)
        r.set_look(lk)
        self._m_pen(r, col, U)
        host, event = r.enqueue_head()
        self._lseq = getattr(self, "_lseq", 0) + 1  # (DFLASH_INSKIP: the lane's device-written inputs are the head's)
        self._last_launch = None  # (a lane's early round cannot follow a split round)
        self._bstats["rounds"] += 1
        self._lstat["m_head"] = self._lstat.get("m_head", 0) + 1
        h = dict(r=r, U=U, col=col, rows=dict(rows), host=host, event=event, pf=self._pf_n, dfull=None)
        r._m_last_head = h
        return h

    def _m_lane(self, n):
        Ls = [L for L, r_ in self._lanes.items() if getattr(r_, "mask_traces", None) and L >= n]
        if not Ls:
            raise RuntimeError(f"gpt-oss batched DFlash: DFLASH_MASK: no lane with split rounds holds {n} rows")
        return min(Ls)

    def _m_opt_row(self, u, gm, n, tokens, start_pos, rows, reseed):
        """Whether row u's ordinary proposal answers this step under the mask: usable (its anchor,
        position and drafts are the step's) and every token it commits (the accepted drafts' targets and the next
        one) allowed by its column of the mask. None: it does; else the first committed row whose token the mask
        forbids (-1: no usable proposal)."""
        p = self._props[u]
        b = self._row(tokens, rows, u)
        pos = self._row(start_pos, rows, u)[0]
        if (
            p is None
            or p.consumed
            or p.posterior is None
            or getattr(p, "split", None) is not None
            or u in reseed
            or p.anchor_token != b[0]
            or p.anchor_position != pos
            or list(b[1 : 1 + n]) != list(p.drafts[:n])
        ):
            return -1
        k = 0
        while k < n and p.drafts[k] == p.posterior[k]:
            k += 1
        for i in range(k + 1):
            t = int(p.posterior[i])
            if not (int(gm[u, i, t // 32]) >> (t % 32)) & 1:
                return i
        return None

    def _m_greedy(self, u):
        samp = getattr(self, "_samp", None)
        return not SAMPLE or samp is None or float(samp[u][1]) == 0.0

    def _m_keep_ahead(self, rows):
        """whether a split re-run of rows may leave the round queued ahead to the other rows: a lanes
        round (not a batch-1 / two-user round or a chain from its device-written inputs), no penalised row."""
        ah = self._ahead
        if self._stale or ah is None:
            return False
        if ah.get("b1") or ah.get("b2") or ah.get("chain") is not None or ah.get("b2sub") is not None or ah.get("fold"):
            return False
        if ah.get("pf") != self._pf_n:
            return False
        return not (self._pen is not None and any(self._pen.active(u) for u in list(rows) + list(ah["rows"] or ())))

    def _m_bootable(self, u, tokens, start_pos, rows, reseed):
        """(a sampled masked row's first step) row u has no usable proposal (decode_forward's bootstrap case) and
        nothing else (a pending head, penalties) needs its masked re-run."""
        p = self._props[u]
        b = self._row(tokens, rows, u)
        pos = self._row(start_pos, rows, u)[0]
        if p is not None and not p.consumed and p.anchor_token == b[0] and p.anchor_position == pos and u not in reseed:
            return False
        if getattr(p, "split", None) is not None and not p.consumed:
            return False
        return not (self._pen is not None and self._pen.active(u))

    def _m_rows(self, live, valid, spec_mode, tokens, start_pos, rows, reseed=(), kwargs=None):
        """Rows a masked tail answers this step: those the step's mask constrains (at a column the row can commit),
        those whose proposal is a head's (split) and, when there are any, every row without a usable proposal (no
        other round may run on a lane between a head and its tail). Updates each live row's mask mode."""
        gm = self._mstep.get("mask") if self._mstep is not None else None
        gm = gm.numpy() if gm is not None else None  # (host checks on a numpy view: no per-element torch indexing)
        out = set()
        self._msub = {}
        self._mboot = set()
        for u in live:
            n = int(valid[u]) if spec_mode is not None and u < len(valid) else 0
            con = gm is not None and u < gm.shape[0] and bool((gm[u, : n + 1] != -1).any())
            if con and n == 0 and not self._m_greedy(u) and self._m_bootable(u, tokens, start_pos, rows, reseed):
                self._mmode[u] = False
                self._mboot.add(u)  # (the bootstrap round answers; checked after it)
                continue
            p_ = self._props[u]
            if getattr(p_, "pen_flag", None) is not None and not p_.consumed and u not in reseed:
                # (B1_PEN: the batch-1 round's penalised argmax is uncertain; the step runs on the lanes, whose
                # REWIND undoes the round's commits)
                self._lstat["pb1_miss"] = self._lstat.get("pb1_miss", 0) + 1
                if con:
                    self._mmode[u] = False
                out.add(u)
                continue
            if con:
                self._mmode[u] = False  # (the next rounds unmasked; this one split only when its tokens break the mask)
                g_ = self._m_greedy(u)
                r_ = self._m_opt_row(u, gm, n, tokens, start_pos, rows, reseed)
                if r_ is None:
                    self._lstat["m_opt" if g_ else "m_opt_s"] = self._lstat.get("m_opt" if g_ else "m_opt_s", 0) + 1
                    continue
                if g_:
                    self._lstat["m_opt_miss"] = self._lstat.get("m_opt_miss", 0) + 1
                else:  # (sampled) rows 0 .. r - 1 kept, row r on re-run (salted); r -1: no usable proposal
                    h_ = self._lstat.setdefault("m_opt_smiss", [0] * 10)
                    h_[min(r_ + 1, 9)] += 1
                    if r_ >= 0:
                        self._msub[u] = r_
                out.add(u)
                continue
            self._mmode[u] = con
            if con or getattr(self._props[u], "split", None) is not None:
                out.add(u)
        if out:
            for u in live:
                if u in out:
                    continue
                if u in self._mboot:  # (no other round between a head and its tail: re-run masked with the rest)
                    self._mboot.discard(u)
                    if not self._m_greedy(u):
                        self._msub[u] = 0
                    out.add(u)
                    continue
                p = self._props[u]
                b = self._row(tokens, rows, u)
                pos = self._row(start_pos, rows, u)[0]
                usable = p is not None and not p.consumed and p.anchor_token == b[0] and p.anchor_position == pos
                if u in reseed or not usable:
                    out.add(u)
        return out

    def sample_deferred_decode(self, payload, sampling_params=None, grammar_bitmask=None, num_valid_drafts=None):
        """The deferred verify (decode_forward(defer_device_sampling=True)) under the step's token mask:
        grammar_bitmask int32 [rows, 1 + K, ceil(V / 32)] (xgrammar packing, -1 words: unconstrained) or None."""
        if payload is None or payload is not self._mpay:
            raise ValueError("gpt-oss batched DFlash: a stale deferred verify payload")
        self._mpay = None
        kw = dict(payload["kwargs"])
        kw["sampling_params"] = sampling_params
        if num_valid_drafts is not None:
            kw["num_valid_drafts"] = num_valid_drafts
        if grammar_bitmask is not None:
            gm = torch.as_tensor(grammar_bitmask)
            words = -(-int(getattr(self.model_args[0], "vocab_size", 201088)) // 32)
            if gm.dim() != 3 or gm.shape[-1] != words or gm.dtype != torch.int32:
                raise ValueError(
                    f"gpt-oss batched DFlash: a token mask {tuple(gm.shape)} {gm.dtype}, not [rows, 1 + K, "
                    f"{words}] int32"
                )
            grammar_bitmask = gm
        self._mstep = dict(mask=grammar_bitmask)
        try:
            return self.decode_forward(*payload["args"], **kw)
        finally:
            self._mstep = None

    def _round_reject(self, sampling, row, kwargs):
        """Why a round cannot answer this row (None: it can): GptOssDFlashForCausalLM._not_greedy; with SAMPLE
        the rounds draw temperature / top-k / top-p samples, so only a penalty, logprobs, a grammar or a host-sampled
        step rule the row out."""
        why = self._not_greedy(sampling, row, kwargs)
        if why is None or not (SAMPLE and why.startswith("temperature=")):
            return why
        for name, neutral in (("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0)):
            v = float(self._value(getattr(sampling, name, None), row, neutral))
            if v != neutral:
                return f"{name}={v}"
        return None

    def _plain_answer(self, args, kwargs, page_tables_per_layer, spec_mode, valid, live, answers, plain, unalloc, t0):
        """A step with rows no round answers (plain: sampled rows, unalloc: rows without a proposal whose anchor has no
        KV block, where a bootstrap round would write the row into the null block) runs the plain decode for every row
        (one batched pass; it also runs the device sampler). A verify step's rows with drafts keep their proposals'
        argmaxes; the other rows get the plain decode of column 0. vLLM offers the next step no drafts (no round at the
        following propose)."""
        from vllm_tt_plugin.spec_decode import PLACEHOLDER_TOKEN_ID, VerifyOutput

        tokens, start_pos = self._inputs(args, kwargs)
        rows = self._rows(tokens)
        drafted = [u for u in live if spec_mode is not None and u < len(valid) and int(valid[u]) > 0]
        if (unalloc and drafted) or set(plain) & set(drafted):
            raise RuntimeError(
                f"gpt-oss batched DFlash: rows {unalloc} have no KV block at their anchor / rows {plain} are not "
                f"served by rounds, and the step verifies drafts of rows {drafted}: the plain decode cannot verify them"
            )
        self._drop_ahead("plain")
        self._b1_dev = None
        self._plain_step = True
        for u in live:
            if u not in drafted:
                self._props[u] = None
        for u in drafted:
            answers[u].consumed = True
        if spec_mode is None:
            out = self._plain(args, kwargs, page_tables_per_layer)
        else:
            first = self._plain_first_column(args, kwargs, page_tables_per_layer, tokens, start_pos, rows)
            out = torch.full((rows, KQ + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            for u in live:
                if u in drafted:
                    pp_ = answers[u].posterior[: KQ + 1]
                    out[u, : len(pp_)] = torch.tensor(pp_, dtype=torch.int32)
                else:
                    out[u, 0] = int(first[u])
            out = VerifyOutput(spec_mode="argmax_ids", argmax_ids=out, hidden=None)
        self._bstats["plain_steps"] = self._bstats.get("plain_steps", 0) + 1
        self._t_last = time.perf_counter()
        self._bstats["t_decode"] += self._t_last - t0
        return out

    def _gap(self, t):
        if self._t_last is not None:
            self._bstats["t_gap"] += t - self._t_last

    def _queue_next(self, props, max_len):
        """Queue the round after this one now, from each row's next (token, position) if the host accepts what the
        device's greedy walk accepts, so the device runs it while the host finishes this step. Skipped when a row's
        next anchor has no KV block yet."""
        nxt, alloc = {}, {}
        if any(getattr(p, "pen_flag", None) is not None for p in props.values()):
            # (B1_PEN: a row's next anchor is uncertain: the step re-runs it on the lanes; nothing queued)
            self._lstat["pb1_noq"] = self._lstat.get("pb1_noq", 0) + 1
            return
        for u, p in props.items():
            # (a withheld row commits only the target's first argmax)
            tok, pos = (p.posterior[0], p.anchor_position + 1) if self._withheld[u] else p.device_next()
            if LOOKUP and self._hist[u] is not None:
                k = 0 if self._withheld[u] else p.accepted()
                self._hist_set(u, p.anchor_position, [p.anchor_token] + list(p.drafts[:k]) + [tok])
            n = min(KQ, self._allocated_drafts(u, pos), max_len - 1 - pos)
            if n <= 0:
                return
            nxt[u], alloc[u] = (tok, pos), n
        pending = self._launch(nxt)
        pending["alloc"] = alloc
        self._ahead = pending
