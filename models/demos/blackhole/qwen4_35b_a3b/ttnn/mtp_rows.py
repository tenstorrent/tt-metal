# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2 (MTP k=1, naive, existing kernels): the row machinery of a verify round.

A round feeds TWO rows per user: lane u = the x row (position n), lane B + u = the draft row d (position n + 1); every row-proportional op (HC, dense
matmuls, MoE, head, tail) takes the 32-row tile as is.  The three stateful mixers have one lane per USER in their kernels, so their second row is a
second PASS over the d rows moved to lanes 0..B-1 (``RowShift``, exact 0/1 matmuls) and merged back:

  GDN  ``GdnShard.mixer_rows2``   gdn_step(x rows) -> snapshot S1 -> gdn_step(d rows) -> merge          (rollback: ``restore_rows2``)
  QSA  ``QsaShard.mixer_rows2``   chain(x rows) ; chain(d rows, positions + 1) -> merge                 (rollback: none, the d row's KV is overwritten)
  PLE  ``ple_two``                step(x rows, phase) ; step(d rows moved to lanes 0..B-1, phase + 1) -> merge   (rollback: the ring slot of phase + 1)

``MtpRounds`` drives the round on a ``Qwen4Model`` + ``MtpDraft`` (uniform rounds: every user advances 1 or 2 positions together, see ``MtpRounds``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import Qwen4Model, Seam, StepCtx, phases
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp import MtpDraft

ROWS = 32
DRAM = ttnn.DRAM_MEMORY_CONFIG


def shift_matrices(live: int):
    """``(up, down, keep)`` host constants of ``RowShift``: ``up @ x`` moves rows B..2B-1 to 0..B-1 (the rest zero), ``down @ x`` moves rows 0..B-1 to
    B..2B-1 (the rest zero), ``keep`` [32, 1] is 1 on rows < B."""
    if not 1 <= live <= ROWS // 2:
        raise ValueError(f"2 rows per user need B <= 16, got {live}")
    up, dn, keep = torch.zeros(ROWS, ROWS), torch.zeros(ROWS, ROWS), torch.zeros(ROWS, 1)
    for i in range(live):
        up[i, live + i] = 1
        dn[live + i, i] = 1
    keep[:live] = 1
    return up, dn, keep


class RowShift:
    """Constant 0/1 matrices: ``up(x)`` rows B..2B-1 -> 0..B-1 (rows >= B zero), ``down(x)`` rows 0..B-1 -> B..2B-1 (all other rows zero)."""

    def __init__(self, mesh, live: int):
        self.mesh, self.live = mesh, live
        up, dn, keep = shift_matrices(live)
        mk = lambda t: ttnn.from_torch(  # noqa: E731
            t.reshape(1, 1, *t.shape[-2:]).bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=mesh, memory_config=DRAM,
        )  # fmt: skip
        self.p_up, self.p_dn, self.keep = mk(up), mk(dn), mk(keep)
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )  # fmt: skip

    def _mm(self, p, x, memory_config=None):
        mc = memory_config or x.memory_config()
        if x.shape[1] == 1:
            return ttnn.matmul(p, x, memory_config=mc, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc)
        parts = []
        for k in range(x.shape[1]):  # [1,4,32,W]: per stream
            xk = ttnn.slice(x, (0, k, 0, 0), (1, k + 1, ROWS, x.shape[3]), memory_config=DRAM)
            parts.append(ttnn.matmul(p, xk, memory_config=DRAM, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc))
            ttnn.deallocate(xk)
        out = ttnn.concat(parts, dim=1, memory_config=mc)
        for q in parts:
            ttnn.deallocate(q)
        return out

    def up(self, x, memory_config=None):
        return self._mm(self.p_up, x, memory_config)

    def down(self, x, memory_config=None):
        return self._mm(self.p_dn, x, memory_config)

    def keep_x(self, x, memory_config=None):
        """x with rows >= B zeroed."""
        return ttnn.multiply(x, self.keep, memory_config=memory_config or x.memory_config())


def ple_two(ple, rows1, rows2, h, phase: int, shift: RowShift, snap):
    """PLE injection of the two rows per user.  ``rows1`` = host rows of the x tokens (lane u), ``rows2`` = host rows of the d tokens (lane u of the
    SECOND call, i.e. the d rows moved to lanes 0..B-1), ``h`` = R [1,4,32,2048].  The ring slot the second call overwrites (slot ``(phase + 1) % 9``,
    x_{n-8}, still needed at position n + 1 if the d row is rejected) is copied to ``snap`` first; ``restore_ple`` puts it back.
    """
    h1, _ = ple.step(rows1, h, phase=phase)
    slot2 = (phase + 1) % len(ple.slots)
    ttnn.copy(ple.slots[slot2], snap)
    hs = shift.up(h)
    h2s, _ = ple.step(rows2, hs, phase=phase + 1)
    ttnn.deallocate(hs)
    lo = shift.down(h2s)
    ttnn.deallocate(h2s)
    top = shift.keep_x(h1)
    ttnn.deallocate(h1)
    out = ttnn.add(top, lo, memory_config=top.memory_config())
    ttnn.deallocate(top)
    ttnn.deallocate(lo)
    return out


def restore_ple(ple, phase: int, snap):
    ttnn.copy(snap, ple.slots[(phase + 1) % len(ple.slots)])


# ------------------------------------------------------------------------------------------------------------------------------------
# the model: Qwen4Model whose step is a verify round
@dataclass
class RoundOut:
    y0: torch.Tensor  # [B] main token after x (position n + 1)  (lane u = x row of user u)
    y1: torch.Tensor  # [B] main token after d (position n + 2)  (lane B + u = d row)
    d0: torch.Tensor  # [B] the next draft if the round advances ONE position (from the x row)
    d1: torch.Tensor  # [B] the next draft if the round advances TWO (from the d row)
    wall_s: float
    traced: bool


@dataclass
class MtpResult:
    tokens: list  # per user: the generated ids (new_tokens of them)
    rounds: list  # per round: dict(pos, acc [n bool], advance)
    prefill_s: float
    rounds_s: float


class MtpModel(Qwen4Model):
    """``Qwen4Model`` + the MTP k=1 verify round (V1: every user advances 1 or 2 positions together).

    Plain mode (``round_mode`` False, the default) is the unchanged ``Qwen4Model``.  Round mode (``set_mode(True)``) swaps the stage bodies for ``_round_body``
    and the trace tables for a second set, so one model instance runs prefill by plain steps, then rounds.  Needs ``B = opts.live <= 16``.
    """

    RESET_DEFAULT = (
        "host"  # CPU-tested only: QWEN4_RESET=device must be set explicitly until a chip check (ttnn/reset_fast.py)
    )

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.opts.device_feed or self.opts.early_positions:
            raise ValueError("the MTP round feeds its ids from the host (device_feed / early_positions off)")
        self.shift = RowShift(self.mesh, self.opts.live)
        for layer in self.layers:
            layer.enable_rows2(self.shift, self.build.shared)
        self.draft = MtpDraft(self.build, self.parts)
        self.draft.enable_rows2(self.shift, self.build.shared)
        self.ple_rows2 = self.ple_snap = None
        if self.uses_ple:
            self.ple_rows2 = self.parts.alloc_ple_rows()
            self.ple_snap = self.parts.ple._zeros((1, self.cfg.residual_branches, ROWS, self.cfg.hidden_size))
        self.round_mode = False
        self._rb = None  # trace of the GDN rollback copies
        self._tables = {False: (self._traces, self._eager_calls), True: ({}, {})}

    # ---- mode ---------------------------------------------------------------------------------------------------------------------
    def set_mode(self, rounds: bool):
        self._traces, self._eager_calls = self._tables[rounds]
        self.round_mode = rounds

    def reset_state(self):
        super().reset_state()
        self.draft.reset()

    def generate(self, *a, **kw):
        """The plain greedy loop (the gate G1's reference): always plain mode."""
        self.set_mode(False)
        return super().generate(*a, **kw)

    def _feed_positions(self, pos: int):
        super()._feed_positions(pos)
        self.draft.layer.set_position(pos)  # no-op while the MTP layer aliases the main QSA step inputs
        if self.round_mode:
            for layer in self.layers:
                layer.set_position2(pos)
            self.draft.layer.set_position2(pos)

    # ---- the round body (generator of seams, like ``_stage_body``) --------------------------------------------------------------------
    def _stage_body(self, st, ctx):
        return self._round_body(st, ctx) if self.round_mode else super()._stage_body(st, ctx)

    def _ple(self, R, ctx):
        return ple_two(self.parts.ple, self.ple_rows, self.ple_rows2, R, ctx.ple_phase, self.shift, self.ple_snap)

    def _round_body(self, st, ctx):
        p = self.parts
        R = p.residual(self.ids4) if st.embed else self.R_buf
        if st.name == "P":
            R = self._ple(R, ctx)
        for i in st.layers:
            if st.name == "ALL" and st.ple and i in self.cfg.ple_layers:
                R = self._ple(R, ctx)
            layer = self.layers[self.layer_ids.index(i)]
            lc = StepCtx(ctx.pos, ctx.gdn_phase, ctx.ple_phase, i)
            block, coef = layer.hc_read("attn", R)
            partial = layer.mixer2(block, lc)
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
            yield from self.draft.body(R, self.token_row, ctx, rows2=True)
            return
        p.copy_into(R, self.R_buf)

    # ---- host feeds ---------------------------------------------------------------------------------------------------------------
    def _feed_ple_round(self, x: torch.Tensor, d: torch.Tensor) -> np.ndarray:
        """PLE rows of the x tokens (lane u) and the d tokens (lane u of the second call) -> the two device buffers.  Returns the host contexts after
        0 / 1 / 2 tokens, ``[n, 3, k]`` (the caller commits the one that matches the outcome)."""
        host, n = self.parts.ple_host, x.numel()
        toks = torch.stack([x, d], dim=1).numpy().astype(np.int64)  # [n, 2]
        rows, ctx_after = host.table.lookup_tokens_lanes(toks, host.contexts[:n])
        for r, buf in enumerate((self.ple_rows, self.ple_rows2)):
            st = torch.zeros(self.opts.users, rows.shape[2], dtype=torch.int16)
            st[:n] = torch.from_numpy(np.ascontiguousarray(rows[:, r]))
            self.parts.upload_ple_rows(st.view(torch.bfloat16), buf)
        return ctx_after

    def round(self, x: torch.Tensor, d: torch.Tensor, pos: int):
        """One verify round at position ``pos``: x [n] = the current token of every user, d [n] = its draft.  Returns ``(RoundOut, ctx_after | None)``."""
        t0 = time.perf_counter()
        n, users, B = x.numel(), self.opts.users, self.opts.live
        if not self.round_mode:
            raise RuntimeError("set_mode(True) first")
        if pos + 2 > self.opts.context:
            raise ValueError(f"position {pos} + 2 exceeds the context {self.opts.context}")
        ids = torch.zeros(users, dtype=torch.int64)
        ids[:n], ids[B : B + n] = x, d
        self.parts.upload_ids(ids, self.ids4)
        self._feed_positions(pos)
        ctx_after = self._feed_ple_round(x, d) if self.uses_ple else None
        ctx = phases(self.cfg, pos)
        flags = [self._run_stage(st, ctx)[1] for st in self.stages]
        y = self.parts.read_tokens(self.token_row, self._cand, self.chip)
        dd = self.parts.read_tokens(self.draft.draft_row, self.draft.cand, self.chip)
        self.stats["steps"] += 1
        return RoundOut(y[:B], y[B : 2 * B], dd[:B], dd[B : 2 * B], time.perf_counter() - t0, all(flags)), ctx_after

    # ---- rollback (the d row rejected: the state is that after the x row) -----------------------------------------------------------------
    def _restore_gdn(self):
        for layer in self.layers:
            layer.restore_rows2()

    def rollback(self, pos: int):
        """GDN states back to S1 (one trace of every layer's copy once traces are on) and the PLE ring slot ``(pos + 1) % 9``."""
        if self.opts.use_trace and self.driver is not None:
            if self._rb is None:
                self._restore_gdn()
                self.driver.sync()
                self._rb, _ = self.driver.capture(self._restore_gdn)
            else:
                self.driver.replay(self._rb, blocking=False)
        else:
            self._restore_gdn()
        if self.uses_ple:
            restore_ple(self.parts.ple, phases(self.cfg, pos).ple_phase, self.ple_snap)

    def rollback_us(self, reps: int = 20, windows: int = 5) -> float:
        """Replay-only microseconds of the GDN rollback trace (``rollback`` must have run once with traces on)."""
        wins = []
        for _ in range(windows):
            self.driver.sync()
            t0 = time.perf_counter()
            for _ in range(reps):
                self.driver.replay(self._rb, blocking=False)
            self.driver.sync()
            wins.append((time.perf_counter() - t0) / reps * 1e6)
        return sorted(wins)[len(wins) // 2]

    def close(self):
        if self._rb is not None:
            self.driver.release(self._rb)
            self._rb = None
        for traces, _ in self._tables.values():
            for handle, _ in traces.values():
                self.driver.release(handle)
            traces.clear()
        super().close()

    # ---- prefill + rounds (eager) ------------------------------------------------------------------------------------------------------
    def _draft_slot(self, nxt: torch.Tensor, t: int):
        """MTP draft of slot ``t`` from the main R of the last plain step and the token ``nxt`` (= x_{t+1}); fills the MTP KV slot ``t``."""
        self.parts.upload_token_row(nxt, self.draft.next_row)
        self.draft.layer.set_position(t)
        self._drive(self.draft.body(self.R_head, self.draft.next_row, phases(self.cfg, t)))

    def generate_mtp(self, prompts, new_tokens: int, *, draft_hook=None, on_round=None) -> MtpResult:
        """Greedy decode with the MTP k=1 rounds.  Equal-length prompts (n <= B); eager prefill, rounds eager or traced (``opts.use_trace``).
        ``draft_hook(round, emitted, d) -> d`` replaces the drafts (tests: force accept / reject patterns).  The emitted ids equal ``generate``
        of the same build (the gate G1)."""
        n = len(prompts)
        if not 0 < n <= self.opts.live or len({len(p) for p in prompts}) != 1:
            raise ValueError(f"1..{self.opts.live} prompts of one length")
        P, users = len(prompts[0]), self.opts.users
        if P + new_tokens + 2 > self.opts.context:
            raise ValueError("context too small")
        tp = time.perf_counter()
        traced, self.opts.use_trace = (
            self.opts.use_trace,
            False,
        )  # prefill is eager: its R feeds the draft slots on the host side
        self.set_mode(False)
        self.reset_state()
        pr = torch.as_tensor(prompts, dtype=torch.int64)
        for t in range(P):
            cur = torch.zeros(users, dtype=torch.int64)
            cur[:n] = pr[:, t]
            r = self.step(cur, t)
            nxt = torch.zeros(users, dtype=torch.int64)
            nxt[:n] = pr[:, t + 1] if t + 1 < P else r.tokens[:n]
            self._draft_slot(nxt, t)
        x = r.tokens[:n].clone()
        d = self.draft.read_draft(self.chip)[:n].clone()
        emitted = [[int(x[u])] for u in range(n)]
        prefill_s, tr = time.perf_counter() - tp, time.perf_counter()
        self.opts.use_trace = traced  # the rounds replay their captured variants
        self.set_mode(True)
        pos, rounds = P, []
        host = self.parts.ple_host if self.uses_ple else None
        while min(len(e) for e in emitted) < new_tokens:
            if draft_hook is not None:
                d = draft_hook(len(rounds), emitted, d)
            ro, ctx_after = self.round(x, d, pos)
            acc = ro.y0[:n] == d
            adv = 2 if bool(acc.all()) else 1
            if adv == 2:
                new = [(int(ro.y0[u]), int(ro.y1[u])) for u in range(n)]
                x, d = ro.y1[:n].clone(), ro.d1[:n].clone()
            else:
                self.rollback(pos)
                new = [(int(ro.y0[u]),) for u in range(n)]
                x, d = ro.y0[:n].clone(), ro.d0[:n].clone()
            if host is not None:
                host.contexts[:n] = ctx_after[:, adv]
            for u in range(n):
                emitted[u].extend(new[u])
            rounds.append(dict(pos=pos, acc=[bool(a) for a in acc], advance=adv))
            if on_round is not None:
                on_round(rounds[-1], ro)
            pos += adv
        return MtpResult([e[:new_tokens] for e in emitted], rounds, prefill_s, time.perf_counter() - tr)
