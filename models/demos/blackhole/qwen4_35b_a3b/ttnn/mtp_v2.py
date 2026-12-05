# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2b (MTP k=1, V2): PER-USER advance on the WP2 round machinery.  Python and stock ops only: no kernel, no new cross-core sync.

V1 (``mtp_rows``) shares three static scalars between the users of a round (QSA position, GDN conv-ring phase, PLE slot), so all users advance 1 or 2 positions
together (1 + alpha^B tokens per round).  Here every user has its own position and the three become per-lane DATA:

  QSA  lanes = (user, row) chain of b2-qsa WP3 (``QsaShard(rows_per_user=2)``): per-lane positions (``set_lane_pos``, host tables), both rows of every user in ONE chain,
       the users balanced over the two pairs.  Rollback = the user's position does not advance.  The compact carrier (x row lane u, d row lane B + u) goes through two
       exact 0/1 permutation matmuls around the chain (``V2Ctx.lane_perms``).
  GDN  the conv ring has ROLES instead of a rotation: ring[0..2] = history rows t-3, t-2, t-1, ring[3] = W1 (x row's), ``w2`` = W2 (d row's).  Step 1 reads (A, B, C) writes W1,
       step 2 reads (B, C, W1) writes W2 (+ the V1 state snapshot S1).  After the host knows the accept flags, ``commit`` moves every lane by 1 or 2 with ``ttnn.where`` (per-lane
       masks, in place): A' = m ? C : B, B' = m ? W1 : C, C' = m ? W2 : W1, state = m ? S2 : S1.  No trace variant depends on a phase.
  PLE  (one layer) the 9-slot ring is ONE stacked tensor [9,4,32,2048]; the three taps of every lane are gathered by one-hot slot masks (host: slot = (n_lane + call + 3 j) % 9),
       the two normalized rows are stashed and written to slot n % 9 (always) / (n + 1) % 9 (accepted) by the commit.
  Host per-user positions, accept flags, n-gram contexts, x / d tokens.  The trace variants are A | P | B + ONE commit trace (nothing depends on a position).

Prefill = forced-accept rounds over the prompt pairs (x = p[t], d = p[t+1], the MTP token row overridden by the true tokens so the draft KV is filled), one forced-reject round for an odd tail.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import Qwen4Model, Seam, StepCtx
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp import MtpDraft
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import ROWS, RoundOut, RowShift

DRAM = ttnn.DRAM_MEMORY_CONFIG
SLOTS, STREAMS, HIDDEN, DIL = 9, 4, 2048, 3


def _dev(mesh, t: torch.Tensor, mc=DRAM):
    return ttnn.from_torch(
        t.bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc
    )


def _upload(t: torch.Tensor, buf):
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(t.bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), buf
    )


def users_of_pair(pair: int, B: int, h: int) -> list[int]:
    """Users served by QSA ``pair``: ``[pair * h, min((pair + 1) * h, B))``."""
    return list(range(pair * h, min((pair + 1) * h, B)))


def lane_row(pair: int, k: int, r: int) -> int:
    """Tile row of (user k of the pair, row r) in the lanes layout."""
    return 16 * pair + 2 * k + r


def lane_perm_matrix(B: int, h: int, pair: int) -> torch.Tensor:
    """0/1 [32, 32]: ``(P @ x)[lane row] = x[compact row]`` with compact = user (x row) / B + user (d row); every other row zero."""
    P = torch.zeros(ROWS, ROWS)
    for k, u in enumerate(users_of_pair(pair, B, h)):
        for r in range(2):
            P[lane_row(pair, k, r), u + r * B] = 1
    return P


def lane_positions(pos, B: int, h: int) -> list[int]:
    """The 32 per-lane positions of the full tile for ``set_lane_pos``: user u (row 0) at pos[u], row 1 at pos[u] + 1, on both pairs."""
    lp = [0] * ROWS
    for pair in (0, 1):
        for k, u in enumerate(users_of_pair(pair, B, h)):
            for r in range(2):
                lp[lane_row(pair, k, r)] = int(pos[u]) + r
    return lp


class V2Ctx:
    """Resources shared by every layer of one V2 model: the row shift, the per-lane accept masks (device, rewritten every round), the QSA lane permutations and the
    scratch GDN output."""

    def __init__(self, mesh, B: int, h: int, shared: dict):
        self.mesh, self.B, self.h = mesh, B, h
        self.shift = RowShift(mesh, B)
        out2 = shared.get("gdn_out2")
        if out2 is None:
            out2 = shared["gdn_out2"] = ttnn.from_torch(
                torch.zeros(1, 1, 32, D.VALUE_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )  # fmt: skip
        self.out2 = out2
        self.m_ring2 = _dev(mesh, torch.zeros(1, 1, B, 1))  # 1 = the lane advanced 2 (GDN ring roles)
        self.m_state1 = _dev(mesh, torch.zeros(1, B, 1, 1))  # 1 = the lane advanced 1 (GDN state back to the snapshot)
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self._perms: dict = {}
        self.mutate_ring = False

    def lane_perms(self, pair: int):
        if pair not in self._perms:
            P = lane_perm_matrix(self.B, self.h, pair).reshape(1, 1, ROWS, ROWS)
            self._perms[pair] = (_dev(self.mesh, P), _dev(self.mesh, P.transpose(-1, -2)), self.ckc)
        return self._perms[pair]

    def set_accept(self, acc: np.ndarray):
        a = torch.as_tensor(acc, dtype=torch.float32)
        r = 1 - a if self.mutate_ring else a  # mutation sanity: the GDN ring roles move by the WRONG amount
        _upload(r.reshape(1, 1, self.B, 1), self.m_ring2)
        _upload((1 - a).reshape(1, self.B, 1, 1), self.m_state1)


class PleLaneRing:
    """The PLE conv ring with a per-lane slot: ``ring`` [9,4,32,2048], taps gathered by one-hot masks, writes by the commit (``PleDevice.lane_hook``)."""

    def __init__(self, mesh, B: int):
        self.mesh, self.B = mesh, B
        z = lambda s: _dev(mesh, torch.zeros(s))  # noqa: E731
        self.ring = z((SLOTS, STREAMS, ROWS, HIDDEN))
        self.stash_buf = [z((1, STREAMS, ROWS, HIDDEN)) for _ in range(2)]
        self.tap_masks = [[z((SLOTS, 1, ROWS, 1)) for _ in range(3)] for _ in range(2)]
        self.write_masks = [z((SLOTS, 1, ROWS, 1)) for _ in range(2)]
        self.call, self._tmp, self.slot_offset = 0, [], 0  # slot_offset != 0 = mutation sanity (a wrong per-lane slot)

    def _onehot(self, slots) -> torch.Tensor:
        m = torch.zeros(SLOTS, 1, ROWS, 1)
        for lane, s in enumerate(slots):
            if s is not None:
                m[s % SLOTS, 0, lane, 0] = 1
        return m

    def reset(self):
        _upload(torch.zeros(SLOTS, STREAMS, ROWS, HIDDEN), self.ring)

    def set_taps(self, pos):
        for c in range(2):
            for j in range(3):
                _upload(self._onehot([int(p) + c + DIL * j + self.slot_offset for p in pos]), self.tap_masks[c][j])

    def set_writes(self, pos, acc):
        _upload(self._onehot([int(p) for p in pos]), self.write_masks[0])
        _upload(self._onehot([int(p) + 1 if a else None for p, a in zip(pos, acc)]), self.write_masks[1])

    # ---- PleDevice hooks
    def tap(self, j: int):
        prod = ttnn.multiply(self.ring, self.tap_masks[self.call][j], memory_config=DRAM)
        g = ttnn.sum(prod, dim=0, keepdim=True, memory_config=DRAM)
        ttnn.deallocate(prod)
        self._tmp.append(g)
        return g

    def stash(self, xn):
        ttnn.copy(xn, self.stash_buf[self.call])
        for t in self._tmp:
            ttnn.deallocate(t)
        self._tmp.clear()

    def commit(self):
        for c in range(2):
            ttnn.where(self.write_masks[c], self.stash_buf[c], self.ring, output_tensor=self.ring)


def ple_two_v2(ple, hook: PleLaneRing, rows1, rows2, h, shift: RowShift):
    """``mtp_rows.ple_two`` on the lane ring: both calls read the pre-round ring (the taps are >= 2 positions back), nothing is written until ``commit``."""
    hook.call = 0
    h1, _ = ple.step(rows1, h)
    hook.call = 1
    hs = shift.up(h)
    h2s, _ = ple.step(rows2, hs)
    ttnn.deallocate(hs)
    lo = shift.down(h2s)
    ttnn.deallocate(h2s)
    top = shift.keep_x(h1)
    ttnn.deallocate(h1)
    out = ttnn.add(top, lo, memory_config=top.memory_config())
    ttnn.deallocate(top)
    ttnn.deallocate(lo)
    return out


@dataclass
class V2Result:
    tokens: list  # per user: the generated ids (new_tokens of them)
    rounds: list  # per round: dict(pos [B], acc [B] bool)
    prefill_s: float
    rounds_s: float


class MtpV2Model(Qwen4Model):
    """``Qwen4Model`` whose step is the V2 round (needs ``opts.mtp_lanes``, ``B = opts.live <= 16`` real users).  Plain stepping is NOT available (use a plain model of the
    same options minus ``mtp_lanes`` for the reference: G1')."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        o = self.opts
        if not o.mtp_lanes:
            raise ValueError("MtpV2Model needs ModelOptions(mtp_lanes=True)")
        if o.device_feed or o.early_positions:
            raise ValueError("the MTP round feeds its ids from the host (device_feed / early_positions off)")
        B = o.live
        self.B, self.h = B, o.mtp_pair_users or B // 2
        self.v2 = V2Ctx(self.mesh, B, self.h, self.build.shared)
        for layer in self.layers:
            layer.enable_v2(self.v2)
        self.draft = MtpDraft(self.build, self.parts)
        self.draft.layer.enable_v2(self.v2)
        self.ple_rows2 = self.ple_lane = None
        if self.uses_ple:
            self.ple_rows2 = self.parts.alloc_ple_rows()
            self.ple_lane = PleLaneRing(self.mesh, B)
            self.parts.ple.lane_hook = self.ple_lane
        self._cm = None  # the commit trace
        self._override = None  # prefill rounds (eager): (lane u tokens, lane B + u tokens | None) for the MTP token row
        self.lane_mutation = 0  # mutation sanity: QSA lane positions of user 1 off by this much

    def reset_state(self):
        super().reset_state()
        self.draft.reset()
        if self.ple_lane is not None:
            self.ple_lane.reset()

    # ---- the round body ---------------------------------------------------------------------------------------------------------------
    def _ple(self, R):
        return ple_two_v2(self.parts.ple, self.ple_lane, self.ple_rows, self.ple_rows2, R, self.v2.shift)

    def _stage_body(self, st, ctx):
        p = self.parts
        R = p.residual(self.ids4) if st.embed else self.R_buf
        if st.name == "P":
            R = self._ple(R)
        for i in st.layers:
            if st.name == "ALL" and st.ple and i in self.cfg.ple_layers:
                R = self._ple(R)
            layer = self.layers[self.layer_ids.index(i)]
            lc = StepCtx(0, 0, 0, i)
            block, coef = layer.hc_read("attn", R)
            partial = layer.mixer_v2(block, lc)
            reduced = yield Seam("allreduce", i, "attn", partial)
            R = layer.hc_write("attn", reduced, R, coef)
            block, coef = layer.hc_read("mlp", R)
            partial = layer.moe(block, lc)
            reduced = yield Seam("allreduce", i, "mlp", partial)
            R = layer.hc_write("mlp", reduced, R, coef)
        if st.head:
            self.R_head = R
            logits = p.head_logits(R)
            cand = p.tail(logits)
            gathered = yield Seam("candidate_gather", -1, "", cand)
            self._cand = gathered
            if not p.can_resolve(gathered):
                raise RuntimeError(
                    "the MTP round needs the resolved token row (ring, or SliceGatherHooks in slice mode)"
                )
            p.resolve(gathered, into=self.token_row)
            if self._override is not None:  # eager prefill round: the draft sees the TRUE next tokens
                lane0, lane1 = self._override
                row = p.read_tokens(self.token_row, gathered, self.chip).clone()
                row[: self.B] = lane0
                if lane1 is not None:
                    row[self.B : 2 * self.B] = lane1
                p.upload_token_row(row, self.token_row)
            yield from self.draft.body(R, self.token_row, ctx, rows2=True, v2=True)
            return
        p.copy_into(R, self.R_buf)

    # ---- host feeds -------------------------------------------------------------------------------------------------------------------
    def _feed_positions(self, pos):
        lp = lane_positions(pos, self.B, self.h)
        if self.lane_mutation:
            lp[lane_row(0, 1, 0)] += self.lane_mutation
            lp[lane_row(0, 1, 1)] += self.lane_mutation
        for layer in self.layers:
            layer.set_lane_pos(lp)
        self.draft.layer.set_lane_pos(lp)

    def _feed_ple_round(self, x: torch.Tensor, d: torch.Tensor) -> np.ndarray:
        """As ``MtpModel._feed_ple_round``: host rows of the x tokens (lane u) and the d tokens (lane u of the second call); returns the contexts after 0 / 1 / 2 tokens."""
        host, n = self.parts.ple_host, x.numel()
        toks = torch.stack([x, d], dim=1).numpy().astype(np.int64)
        rows, ctx_after = host.table.lookup_tokens_lanes(toks, host.contexts[:n])
        for r, buf in enumerate((self.ple_rows, self.ple_rows2)):
            st = torch.zeros(self.opts.users, rows.shape[2], dtype=torch.int16)
            st[:n] = torch.from_numpy(np.ascontiguousarray(rows[:, r]))
            self.parts.upload_ple_rows(st.view(torch.bfloat16), buf)
        return ctx_after

    def round(self, x: torch.Tensor, d: torch.Tensor, pos):
        """One verify round: x [B] current tokens, d [B] drafts, pos [B] the position of every user's x.  Nothing is committed yet (``commit`` next).  Returns
        ``(RoundOut, ctx_after)``."""
        t0 = time.perf_counter()
        n, users, B = x.numel(), self.opts.users, self.B
        if n != B:
            raise ValueError(f"V2 rounds need all {B} users, got {n}")
        pos = np.asarray(pos, dtype=np.int64)
        if int(pos.max()) + 2 > self.opts.context:
            raise ValueError(f"position {int(pos.max())} + 2 exceeds the context {self.opts.context}")
        ids = torch.zeros(users, dtype=torch.int64)
        ids[:n], ids[B : B + n] = x, d
        self.parts.upload_ids(ids, self.ids4)
        self._feed_positions(pos)
        ctx_after = None
        if self.uses_ple:
            ctx_after = self._feed_ple_round(x, d)
            self.ple_lane.set_taps(pos)
        ctx = StepCtx(0, 0, 0)  # no variant depends on a position
        flags = [self._run_stage(st, ctx)[1] for st in self.stages]
        y = self.parts.read_tokens(self.token_row, self._cand, self.chip)
        dd = self.parts.read_tokens(self.draft.draft_row, self.draft.cand, self.chip)
        self.stats["steps"] += 1
        return RoundOut(y[:B], y[B : 2 * B], dd[:B], dd[B : 2 * B], time.perf_counter() - t0, all(flags)), ctx_after

    # ---- commit ---------------------------------------------------------------------------------------------------------------------------
    def _commit_body(self):
        for layer in self.layers:
            layer.commit_v2()
        if self.ple_lane is not None:
            self.ple_lane.commit()

    def commit(self, pos, acc):
        """Per-lane commit of the round just run: ``acc`` [B] bool (advanced 2), ``pos`` [B] = the round's positions.  One trace once traces are on."""
        self.v2.set_accept(np.asarray(acc))
        if self.ple_lane is not None:
            self.ple_lane.set_writes(pos, acc)
        if self.opts.use_trace and self.driver is not None:
            if self._cm is None:
                self._commit_body()  # eager (compile), a real commit
                self.driver.sync()
                self._cm, _ = self.driver.capture(self._commit_body)  # records only
            else:
                self.driver.replay(self._cm, blocking=False)
        else:
            self._commit_body()

    def round_us(self, reps: int = 20, windows: int = 5):
        """Replay-only microseconds of (the stage traces back to back, the commit trace); both must have been captured."""

        def timed(fn):
            wins = []
            for _ in range(windows):
                self.driver.sync()
                t0 = time.perf_counter()
                for _ in range(reps):
                    fn()
                self.driver.sync()
                wins.append((time.perf_counter() - t0) / reps * 1e6)
            return sorted(wins)[len(wins) // 2]

        handles = [self._traces[st.key(StepCtx(0, 0, 0))][0] for st in self.stages]
        rnd = timed(lambda: [self.driver.replay(h, blocking=False) for h in handles])
        return rnd, timed(lambda: self.driver.replay(self._cm, blocking=False))

    def close(self):
        if self._cm is not None:
            self.driver.release(self._cm)
            self._cm = None
        for handle, _ in self._traces.values():
            self.driver.release(handle)
        self._traces.clear()
        super().close()

    # ---- prefill + rounds -----------------------------------------------------------------------------------------------------------------
    def generate_mtp(self, prompts, new_tokens: int, *, draft_hook=None, on_round=None) -> V2Result:
        """Greedy decode of B equal-length prompts with per-user advance.  ``draft_hook(round, emitted, d) -> d`` replaces the drafts (tests: an independent random
        accept / reject per user and round).  The emitted ids equal the plain greedy ids of the same build (the gate G1').
        """
        B, host = self.B, (self.parts.ple_host if self.uses_ple else None)
        if len(prompts) != B or len({len(p) for p in prompts}) != 1:
            raise ValueError(f"{B} prompts of one length")
        P = len(prompts[0])
        if P + new_tokens + 2 > self.opts.context:
            raise ValueError("context too small")
        tp = time.perf_counter()
        traced, self.opts.use_trace = self.opts.use_trace, False  # prefill is eager (the token-row override)
        self.reset_state()
        pr = torch.as_tensor(prompts, dtype=torch.int64)
        pos = np.zeros(B, dtype=np.int64)
        t = 0
        ones, zeros = np.ones(B, dtype=bool), np.zeros(B, dtype=bool)
        while t + 1 < P:  # forced-accept rounds over the pairs (t, t + 1)
            self._override = (pr[:, t + 1], pr[:, t + 2] if t + 2 < P else None)
            ro, ctx_after = self.round(pr[:, t].clone(), pr[:, t + 1].clone(), pos)
            self.commit(pos, ones)
            if host is not None:
                host.contexts[:B] = ctx_after[:, 2]
            pos += 2
            t += 2
        self._override = None
        if t < P:  # odd tail: one position, forced reject
            ro, ctx_after = self.round(pr[:, t].clone(), torch.zeros(B, dtype=torch.int64), pos)
            self.commit(pos, zeros)
            if host is not None:
                host.contexts[:B] = ctx_after[:, 1]
            pos += 1
            x, d = ro.y0.clone(), ro.d0.clone()
        else:
            x, d = ro.y1.clone(), ro.d1.clone()
        emitted = [[int(x[u])] for u in range(B)]
        prefill_s, tr = time.perf_counter() - tp, time.perf_counter()
        self.opts.use_trace = traced
        rounds = []
        while min(len(e) for e in emitted) < new_tokens:
            if draft_hook is not None:
                d = draft_hook(len(rounds), emitted, d)
            ro, ctx_after = self.round(x, d, pos)
            acc = (ro.y0 == d).numpy()
            self.commit(pos, acc)
            adv = 1 + acc.astype(np.int64)
            for u in range(B):
                emitted[u].extend((int(ro.y0[u]), int(ro.y1[u])) if acc[u] else (int(ro.y0[u]),))
            x = torch.where(torch.as_tensor(acc), ro.y1, ro.y0)
            d = torch.where(torch.as_tensor(acc), ro.d1, ro.d0)
            if host is not None:
                host.contexts[:B] = ctx_after[np.arange(B), adv]
            rounds.append(dict(pos=pos.tolist(), acc=acc.tolist()))
            if on_round is not None:
                on_round(rounds[-1], ro)
            pos = pos + adv
        return V2Result([e[:new_tokens] for e in emitted], rounds, prefill_s, time.perf_counter() - tr)
