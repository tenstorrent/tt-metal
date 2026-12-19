# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-step bookkeeping around the rounds: slot_remap and page tables of a decode step, the plain decode for rows no
round answers, the round queued ahead (_queue_next, _drop_ahead, DFLASH_SHIFT) and the KV-allocated draft count."""

import os
import time

import torch

import ttnn

from .vllm import RetainedProposal
from .vllm_batched_config import KQ, LOOKUP, SAMPLE, USERS


class _StepMixin:
    """GptOssBatchedDFlashForCausalLM (vllm_batched.py) methods: decode-step bookkeeping and the round queued ahead."""

    def _drop_ahead(self, why="other"):
        if self._ahead is not None and self._ahead.get("dl") and self._dlh is not None:
            self._dlh.dropped(self, self._ahead)  # (DFLASH_DEV_LOOK: its history writes are unknown to the host)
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
                self._phys = [self._phys[s] for s in remap] + self._phys[len(remap) :]
                self._props = [self._props[s] for s in remap] + self._props[len(remap) :]
                self._withheld = [self._withheld[s] for s in remap] + self._withheld[len(remap) :]
                self._hist = [self._hist[s] for s in remap] + self._hist[len(remap) :]
                self._lidx = [self._lidx[s] for s in remap] + self._lidx[len(remap) :]
                for name in ("_plen", "_dema", "_lema", "_lskip", "_rq", "_post", "_pe"):
                    v = getattr(self, name)
                    setattr(self, name, [v[s] for s in remap] + v[len(remap) :])
                inv = {o: i for i, o in enumerate(remap)}
                ah = self._ahead
                lane_ok_ = (
                    ah is not None
                    and not ah.get("b1")
                    and not ah.get("b2")
                    and os.environ.get("DFLASH_AHEAD_REMAP_LANE", "0") == "1"
                )
                if (
                    ah is not None
                    and (ah.get("b1") or lane_ok_)
                    and all(u in inv for u in ah["rows"])
                    and os.environ.get("DFLASH_AHEAD_REMAP", "1") == "1"
                ):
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
                    for k_ in ("dl_lo", "dl_looks"):
                        if ah.get(k_):
                            ah[k_] = {inv[u]: v for u, v in ah[k_].items()}
                    if ah.get("looks"):
                        ah["looks"] = {inv[u]: v for u, v in ah["looks"].items() if u in inv}
                    if ah.get("fold"):
                        ah["fold"] = {inv[u] for u in ah["fold"] if u in inv}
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

    def _round_reject(self, sampling, row, kwargs):
        """Why a round cannot answer this row (None: it can): GptOssDFlashForCausalLM._not_greedy; with DFLASH_SAMPLE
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

    def _shift_rows(self, rows, ahead, got):
        """(lv SHIFT) {row: RetainedProposal} for the rows whose (anchor, position) lies inside the accepted run of the
        latest round that wrote their positions: that round's drafts after it are verified (its posterior), and the
        round after it starts where that round's own next round would (no position it wrote is rewritten before)."""
        out = {}
        stale = self._stale and ahead is not None
        for u, (anchor, pos) in rows.items():
            srcs = []
            if u in self._fresh:
                if u in self._bootp:  # (this step's bootstrap round: after the prefill, the latest round for the row)
                    srcs.append(self._bootp[u])
            elif not stale:
                ar = ahead["rows"].get(u) if ahead is not None else None
                if ar is not None and got is not None and u in got:
                    srcs.append(got[u])  # (the queued round: the latest writer of the row's positions)
                p0 = self._props[u]
                if p0 is not None and (ar is None or int(ar[1]) >= int(p0.device_next()[1])):
                    srcs.append(p0)  # (the queued round, if any, wrote only past this one's next start)
            for src in srcs:
                c = int(pos) - int(src.anchor_position)
                if c < 1 or c > len(src.drafts):
                    continue
                if any(src.drafts[i] != src.posterior[i] for i in range(c)) or int(src.posterior[c - 1]) != int(anchor):
                    continue
                out[u] = RetainedProposal(int(anchor), int(pos), list(src.drafts[c:]), list(src.posterior[c:]))
                break
        if out:
            self._bstats["shift_rows"] = self._bstats.get("shift_rows", 0) + len(out)
        return out

    def _gap(self, t):
        if self._t_last is not None:
            self._bstats["t_gap"] += t - self._t_last

    def _queue_next(self, props, max_len, extra=None):
        """Queue the round after this one now, from each row's next (token, position) if the host accepts what the
        device's greedy walk accepts, so the device runs it while the host finishes this step. Skipped when a row's
        next anchor has no KV block yet."""
        nxt, alloc = {}, {}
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
        for u, (rp, n) in (extra or {}).items():  # (lv FOLD) rows that join from their current (anchor, position)
            nxt[u], alloc[u] = rp, n
        pending = self._launch(nxt)
        pending["alloc"] = alloc
        if extra:
            pending["fold"] = set(extra)
        self._ahead = pending
