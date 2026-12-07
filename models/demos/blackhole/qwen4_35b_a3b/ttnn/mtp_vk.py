# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP6 (MTP k = 2 | 3): the V2 round with ``k + 1`` rows per user, per-user advance 1 .. k + 1.  Python and stock ops only (the interim where-chain commit; ``gdn_commit`` takes the same per-lane
advance index later).  ``QWEN4_MTP_K=1`` (default) never reaches this file: ``mtp_v2.MtpV2Model`` is untouched and bit-identical.

Layout and semantics: ``ttnn/mtp_k.py`` (compact rows ``j B + u``, verdict, GDN roles ``[A, B, C, W1 .. W(k+1)]`` + snapshots S1 .. Sk, PLE taps / writes, all host-testable).

  GDN  ``GdnShard.mixer_vk`` / ``commit_vk``: k + 1 ``gdn_step`` calls per layer on the row groups moved to lanes 0..B-1 (``RowShiftK``), the where-chain over the roles and the snapshots.
  PLE  k + 1 calls of the one ``PleDevice`` (each group moved to the lanes of the users), taps by one-hot slot masks; for k = 3 the third tap of row 3 is the stashed value of row 0 of the same round.
  QSA  needs ``rows_per_user = k + 1`` (``qsa_stock.py`` supports 1 | 2: b2-qsa): the QSA layers and the MTP layer of k >= 2 are NOT available yet.  ``QWEN4_MTP_NO_DRAFT=1`` runs the verify rounds
       with the drafts given by the caller (``draft_hook``; zeros otherwise): the GDN-only trunk gates (sim, G1').

Commit: the host feeds ONE per-lane advance index (``VkCtx.set_adv``); the where-chain masks are derived on device inside the commit trace (``VkCtx.derive_masks``).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_k as K
from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import pair_users
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_commit
from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import Qwen4Model, Seam, StepCtx
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import ROWS, RowShift
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import (
    DRAM,
    HIDDEN,
    SLOTS,
    STREAMS,
    MtpV2Model,
    PleLaneRing,
    _dev,
    _upload,
)

logger = logging.getLogger(__name__)
NO_DRAFT_ENV = "QWEN4_MTP_NO_DRAFT"


def no_draft() -> bool:
    return os.environ.get(NO_DRAFT_ENV, "0") == "1"


class RowShiftK(RowShift):
    """``RowShift`` for k + 1 row groups: ``up(j, x)`` moves rows ``j B .. j B + B - 1`` to ``0 .. B - 1``, ``down(j, x)`` the reverse; ``keep_x`` zeroes rows >= B."""

    def __init__(self, mesh, k: int, live: int):
        self.mesh, self.live, self.k = mesh, live, k
        ups, downs, keep = K.shift_matrices(k, live)
        mk = lambda t: ttnn.from_torch(  # noqa: E731
            t.reshape(1, 1, *t.shape[-2:]).bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=mesh, memory_config=DRAM,
        )  # fmt: skip
        self.ups, self.downs, self.keep = [mk(t) for t in ups], [mk(t) for t in downs], mk(keep)
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )  # fmt: skip

    def up(self, j, x, memory_config=None):
        return self._mm(self.ups[j - 1], x, memory_config)

    def down(self, j, x, memory_config=None):
        return self._mm(self.downs[j - 1], x, memory_config)


def dead_fill_matrix(k: int, B: int) -> torch.Tensor:
    """0/1 [32, 32]: identity on the live rows ``< (k + 1) B``, row 0 on the dead rows."""
    n = (k + 1) * B
    fill = torch.zeros(ROWS, ROWS)
    fill[:n, :n] = torch.eye(n)
    fill[n:, 0] = 1
    return fill


class VkCtx:
    """Resources shared by every layer of one k >= 2 model: row shifts, the advance index and the masks derived from it, the dead-row fill, the scratch GDN output."""

    def __init__(self, mesh, k: int, B: int, shared: dict, dead_rows: str = "off"):
        K.check_users(k, B)
        self.mesh, self.k, self.B = mesh, k, B
        if dead_rows == "ple":
            raise ValueError("v2_dead_rows = ple is a k = 1 mode; use moe or off with QWEN4_MTP_K >= 2")
        self.dead_rows = dead_rows if K.dead_rows(k, B) > 0 else "off"
        self.pd = None
        self.mutate_ring = False  # mutation sanity (``--mutate gdn``): the device advance index is wrong
        self.rs = RowShiftK(mesh, k, B)
        self.p_fill = _dev(mesh, dead_fill_matrix(k, B).reshape(1, 1, ROWS, ROWS)) if self.dead_rows != "off" else None
        out2 = shared.get("gdn_out2")
        if out2 is None:
            out2 = shared["gdn_out2"] = ttnn.from_torch(
                torch.zeros(1, 1, 32, D.VALUE_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )  # fmt: skip
        self.out2 = out2
        # the per-lane advance index (1 .. k + 1; bf16 holds it exactly) in the two layouts the wheres need; the masks are derived from it on device
        self.adv_ring = _dev(mesh, torch.ones(1, 1, B, 1))
        self.adv_state = _dev(mesh, torch.ones(1, B, 1, 1))
        z = lambda s: _dev(mesh, torch.zeros(s))  # noqa: E731
        self.ge = {m: z((1, 1, B, 1)) for m in range(2, k + 2)}  # adv >= m (ring roles)
        self.eq = {m: z((1, B, 1, 1)) for m in range(1, k + 1)}  # adv == m (state snapshots)
        self.host_masks = (
            os.environ.get("QWEN4_VK_HOST_MASKS", "0") == "1"
        )  # fallback: the host uploads the masks (no device derivation)

    def fill_dead(self, block):
        return self.rs._mm(self.p_fill, block)

    def set_adv(self, adv: np.ndarray):
        a = torch.as_tensor(np.asarray(adv), dtype=torch.float32)
        if a.numel() != self.B or int(a.min()) < 1 or int(a.max()) > self.k + 1:
            raise ValueError(f"advance index must be {self.B} values in 1..{self.k + 1}, got {a.tolist()}")
        if (
            self.mutate_ring
        ):  # mutation sanity: every lane's ring roles / state move by the WRONG amount (adv -> adv % (k + 1) + 1)
            a = a % (self.k + 1) + 1
        _upload(a.reshape(1, 1, self.B, 1), self.adv_ring)
        _upload(a.reshape(1, self.B, 1, 1), self.adv_state)
        if self.host_masks:
            for m, t in self.ge.items():
                _upload((a >= m).float().reshape(1, 1, self.B, 1), t)
            for m, t in self.eq.items():
                _upload((a == m).float().reshape(1, self.B, 1, 1), t)

    def derive_masks(self):
        """Inside the commit trace: the where-chain masks from the advance index (persistent outputs, addresses stable under replay)."""
        if self.host_masks:
            return
        for m, t in self.ge.items():
            ttnn.ge(self.adv_ring, float(m), output_tensor=t)
        for m, t in self.eq.items():
            ttnn.eq(self.adv_state, float(m), output_tensor=t)


class PleLaneRingK(PleLaneRing):
    """``PleLaneRing`` for k + 1 calls per round: tap masks / write masks / stash per call; the same-round tap (k = 3, call 3, tap 2) is the stash of call 0."""

    def __init__(self, mesh, B: int, k: int):
        self.mesh, self.B, self.k = mesh, B, k
        z = lambda s: _dev(mesh, torch.zeros(s))  # noqa: E731
        self.ring = z((SLOTS, STREAMS, ROWS, HIDDEN))
        self.stash_buf = [z((1, STREAMS, ROWS, HIDDEN)) for _ in range(k + 1)]
        self.tap_masks = [[z((SLOTS, 1, ROWS, 1)) for _ in range(3)] for _ in range(k + 1)]
        self.write_masks = [z((SLOTS, 1, ROWS, 1)) for _ in range(k + 1)]
        self.call, self._tmp, self.slot_offset = 0, [], 0

    def set_taps(self, pos):
        for c, taps in enumerate(K.ple_tap_plan(self.k, pos)):
            for j, (kind, src) in enumerate(taps):
                if kind == "ring":
                    _upload(self._onehot((src + self.slot_offset) % SLOTS), self.tap_masks[c][j])

    def set_write(self, c: int, pos, adv):
        slots = K.ple_write_slots(self.k, pos, adv)[c]
        _upload(self._onehot([None if x < 0 else int(x) for x in slots]), self.write_masks[c])

    def set_write0(self, pos):
        _upload(self._onehot(np.asarray(pos, dtype=np.int64)), self.write_masks[0])

    def set_writes(self, pos, adv):
        for c in range(self.k + 1):
            self.set_write(c, pos, adv)

    def tap(self, j: int):
        if self.k == 3 and self.call == 3 and j == 2:  # x_{t-3} of row 3 is row 0 of this round: not in the ring yet
            return self.stash_buf[0]
        return super().tap(j)

    def commit(self):
        for c in range(self.k + 1):
            ttnn.where(self.write_masks[c], self.stash_buf[c], self.ring, output_tensor=self.ring)


def ple_vk(ple, hook: PleLaneRingK, rows, h, rs: RowShiftK):
    """The PLE injection of k + 1 rows per user: call c on the group c moved to the lanes of the users (c = 0: as is), the results merged back.  All calls read the pre-round ring."""
    hook.call = 0
    h0, _ = ple.step(rows[0], h)
    acc = rs.keep_x(h0)
    ttnn.deallocate(h0)
    for c in range(1, len(rows)):
        hook.call = c
        hs = rs.up(c, h)
        hc, _ = ple.step(rows[c], hs)
        ttnn.deallocate(hs)
        lo = rs.down(c, hc)
        ttnn.deallocate(hc)
        nxt = ttnn.add(acc, lo, memory_config=acc.memory_config())
        ttnn.deallocate(acc)
        ttnn.deallocate(lo)
        acc = nxt
    return acc


@dataclass
class VkRound:
    y: np.ndarray  # [B, k + 1] main tokens after every row
    wall_s: float
    traced: bool


@dataclass
class VkResult:
    tokens: list
    rounds: list  # per round: dict(pos [B], acc [B] accepted drafts, adv [B])
    prefill_s: float
    rounds_s: float


def advance_committer(layers, mesh, k: int):
    """The one-program commit for k >= 2 (b2-gdn ``gdn_commit`` advance index, COMMIT_ADVANCE_DESIGN.md section 4), or None for the per-layer where-chain.

    ``QWEN4_GDN_COMMIT`` unset: None. Set: the build must carry ``gdn_commit.advance_api()`` with ``max_k >= k``; an older build keeps the loud k = 1-only error. Built AFTER
    ``enable_vk`` (the shards need their ``wk`` / ``snaps``)."""
    if not gdn_commit.enabled():
        return None
    api = getattr(gdn_commit, "advance_api", None)
    if api is None or int(api().get("max_k", 0)) < k:
        raise ValueError(
            "QWEN4_GDN_COMMIT is k = 1 only for now (b2-gdn generalises the program to an advance index): this build has no gdn_commit.advance_api() for k = %d"
            % k
        )
    return gdn_commit.GdnCommit([layer.mix for layer in layers if layer.kind == "gdn"], mesh, k=k)


class MtpVkModel(MtpV2Model):
    """``Qwen4Model`` whose step is the k + 1 row verify round (needs ``opts.mtp_lanes``, ``opts.mtp_k`` >= 2).  See the module docstring for what is missing."""

    def __init__(self, *a, draft_factory=None, **kw):
        Qwen4Model.__init__(self, *a, **kw)  # not MtpV2Model.__init__: its k = 1 structures are not built
        o = self.opts
        if o.mtp_k < 2:
            raise ValueError("MtpVkModel serves QWEN4_MTP_K >= 2 (k = 1 is mtp_v2.MtpV2Model)")
        if not o.mtp_lanes:
            raise ValueError("MtpVkModel needs ModelOptions(mtp_lanes=True)")
        if o.device_feed or o.early_positions:
            raise ValueError("the MTP round feeds its ids from the host (device_feed / early_positions off)")
        if (
            gdn_commit.enabled() and getattr(gdn_commit, "advance_api", None) is None
        ):  # fail before the build, as before
            raise ValueError(
                "QWEN4_GDN_COMMIT is k = 1 only for now (b2-gdn generalises the program to an advance index)"
            )
        k, B = o.mtp_k, o.live
        K.check_users(k, B)
        self.K, self.B, self.h = k, B, pair_users(B, o.mtp_pair_users)
        self.pairs = None
        if getattr(self.parts, "multi", False):
            raise NotImplementedError("MTP k >= 2 on the ring waits for the QSA lanes chain (rows_per_user = k + 1)")
        self.feed_pairs, self.lane_mutation = None, 0
        self.check_chips = False
        self.async_read = False
        self.v2 = self.vk = VkCtx(self.mesh, k, B, self.build.shared, dead_rows=o.v2_dead_rows)
        for layer in self.layers:
            layer.enable_vk(self.vk)
        self.committer = advance_committer(self.layers, self.mesh, k)  # None = the where-chain commit
        self.no_draft = no_draft()
        self.draft = None
        if not self.no_draft:
            raise NotImplementedError(
                "the MTP layer at k >= 2 needs QSA rows_per_user = k + 1 and a second pass with positions + 1 (b2-qsa); QWEN4_MTP_NO_DRAFT=1 runs the verify rounds with given drafts"
            )
        self.expert_log = None
        self.ple_rows2 = self.ple_lane = None
        self.ple_rows_k = []
        if self.uses_ple:
            self.ple_rows_k = [self.ple_rows] + [self.parts.alloc_ple_rows() for _ in range(k)]
            self.ple_lane = PleLaneRingK(self.mesh, B, k)
            self.parts.ple.lane_hook = self.ple_lane
        self._cm = None
        self._override = None
        self._write0_pos = None
        self.phase_s = None

    # ---- the round body -----------------------------------------------------------------------------------------------------------------
    def _ple(self, R):
        return ple_vk(self.parts.ple, self.ple_lane, self.ple_rows_k, R, self.vk.rs)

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
            partial = layer.mixer_vk(block, lc)
            reduced = yield Seam("allreduce", i, "attn", partial)
            R = layer.hc_write("attn", reduced, R, coef)
            block, coef = layer.hc_read("mlp", R)
            if self.vk.dead_rows == "moe":
                moe_in = self.vk.fill_dead(block)
                partial = layer.moe(moe_in, lc)
                ttnn.deallocate(moe_in)
            else:
                partial = layer.moe(block, lc)
            if self.expert_log is not None:
                self.expert_log.record(i, layer)
            reduced = yield Seam("allreduce", i, "mlp", partial)
            R = layer.hc_write("mlp", reduced, R, coef)
        if st.head:
            self.R_head = R
            logits = p.head_logits(R)
            cand = p.tail(logits)
            gathered = yield Seam("candidate_gather", -1, "", cand)
            self._cand = gathered
            if not p.can_resolve(gathered):
                raise RuntimeError("the MTP round needs the resolved token row")
            p.resolve(gathered, into=self.token_row)
            return
        p.copy_into(R, self.R_buf)

    # ---- host feeds ---------------------------------------------------------------------------------------------------------------------
    def _feed_positions(self, pos):
        lp = K.lane_positions(self.K, pos, self.B, self.h)
        for layer in self.layers:
            layer.set_lane_pos(lp, None, None)

    def _feed_ple_round(self, rows_tok: np.ndarray) -> np.ndarray:
        """``rows_tok`` [B, k + 1]: the round's tokens per user; uploads the k + 1 PLE row buffers (lane u of call c = row c of user u); returns the host contexts after 0 .. k + 1 tokens."""
        host, n = self.parts.ple_host, rows_tok.shape[0]
        rows, ctx_after = host.table.lookup_tokens_lanes(rows_tok.astype(np.int64), host.contexts[:n])
        for c, buf in enumerate(self.ple_rows_k):
            st = torch.zeros(self.opts.users, rows.shape[2], dtype=torch.int16)
            st[:n] = torch.from_numpy(np.ascontiguousarray(rows[:, c]))
            self.parts.upload_ple_rows(st.view(torch.bfloat16), buf)
        return ctx_after

    def round(self, x: torch.Tensor, d: torch.Tensor, pos):
        """One verify round: x [B] current tokens, d [B, k] drafts, pos [B].  Nothing is committed yet (``commit`` next).  Returns ``(VkRound, ctx_after)``."""
        t0 = time.perf_counter()
        if self._pending:
            raise RuntimeError(
                "MtpVkModel.round: the previous round was not committed (one commit per round, in order)"
            )
        B, k, users = self.B, self.K, self.opts.users
        d = torch.as_tensor(d).reshape(B, k)
        pos = np.asarray(pos, dtype=np.int64)
        if x.numel() != B:
            raise ValueError(f"rounds need all {B} users, got {x.numel()}")
        if int(pos.max()) + k + 1 > self.opts.context:
            raise ValueError(f"position {int(pos.max())} + {k + 1} exceeds the context {self.opts.context}")
        rows_tok = torch.cat([x.reshape(B, 1), d], dim=1)  # [B, k + 1]
        tp = time.perf_counter()
        ids = torch.zeros(users, dtype=torch.int64)
        for j in range(k + 1):
            ids[j * B : (j + 1) * B] = rows_tok[:, j]
        self.parts.upload_ids(ids, self.ids4)
        tp = self._ph("ids", tp)
        self._feed_positions(pos)
        tp = self._ph("lane_pos", tp)
        ctx_after = None
        if self.uses_ple:
            ctx_after = self._feed_ple_round(rows_tok.numpy())
            tp = self._ph("ple_rows", tp)
            self.ple_lane.set_taps(pos)
            self.ple_lane.set_write0(pos)
            self._write0_pos = pos.copy()
            tp = self._ph("ple_taps", tp)
        ctx = StepCtx(0, 0, 0)
        flags = [self._run_stage(st, ctx)[1] for st in self.stages]
        tp = self._ph("stages_launch", tp)
        row = self.parts.read_tokens(self.token_row, self._cand, self.chip)
        self._ph("read_wait", tp)
        self.stats["steps"] += 1
        self._pending = True
        y = np.stack([row[j * B : (j + 1) * B].numpy() for j in range(k + 1)], axis=1)
        return VkRound(y, time.perf_counter() - t0, all(flags)), ctx_after

    # ---- commit -------------------------------------------------------------------------------------------------------------------------
    def _commit_body(self):
        self.vk.derive_masks()
        if (
            self.committer is not None
        ):  # ONE program for every GDN layer (ring roles + state by the per-lane advance); the layers carry nothing else to commit
            self.committer.run()
        else:
            for layer in self.layers:
                layer.commit_vk()
        if self.ple_lane is not None:
            self.ple_lane.commit()

    def commit(self, pos, adv):
        """Per lane commit of the round just run: ``adv`` [B] = positions advanced (1 .. k + 1; the verdict's ``adv``)."""
        tp = time.perf_counter()
        if not self._pending:
            raise RuntimeError("MtpVkModel.commit: no uncommitted round (a commit is not idempotent)")
        self._pending = False
        adv = np.asarray(adv, dtype=np.int64)
        self.vk.set_adv(adv)
        if self.committer is not None:
            self.committer.set_advance(
                adv
            )  # n = adv in 1..k+1 per lane (table word n - 1); host -> device copy, not traced
        if self.ple_lane is not None:
            if self._write0_pos is None or not np.array_equal(self._write0_pos, np.asarray(pos)):
                self.ple_lane.set_write0(pos)
            for c in range(1, self.K + 1):
                self.ple_lane.set_write(c, pos, adv)
            self._write0_pos = None
        tp = self._ph("accept_masks", tp)
        if self.opts.use_trace and self.driver is not None:
            if self._cm is None:
                self._commit_body()
                self.driver.sync()
                self._cm, _ = self.driver.capture(self._commit_body)
            else:
                self.driver.replay(self._cm, blocking=False)
                self._ph("commit_launch", tp)
        else:
            self._commit_body()

    def reset_state(self):
        Qwen4Model.reset_state(self)
        self._pending = False
        if self.ple_lane is not None:
            self.ple_lane.reset()

    # ---- prefill + rounds -----------------------------------------------------------------------------------------------------------------
    def generate_mtp(self, prompts, new_tokens: int, *, draft_hook=None, on_round=None) -> VkResult:
        """Greedy decode of B equal-length prompts with per-user advance 1 .. k + 1.  ``draft_hook(round, emitted, d [B, k]) -> d`` gives the drafts (zeros without a hook: no draft chain yet).
        The emitted ids equal the plain greedy ids of the same build (the gate G1')."""
        B, k, host = self.B, self.K, (self.parts.ple_host if self.uses_ple else None)
        if len(prompts) != B or len({len(p) for p in prompts}) != 1:
            raise ValueError(f"{B} prompts of one length")
        P = len(prompts[0])
        if P + new_tokens + k + 1 > self.opts.context:
            raise ValueError("context too small")
        tp = time.perf_counter()
        traced, self.opts.use_trace = self.opts.use_trace, False
        self.reset_state()
        pr = torch.as_tensor(prompts, dtype=torch.int64)
        pos = np.zeros(B, dtype=np.int64)
        t = 0
        full = np.full(B, k + 1, dtype=np.int64)
        while P - t >= k + 1:  # forced-accept rounds over the groups (t .. t + k)
            ro, ctx_after = self.round(pr[:, t].clone(), pr[:, t + 1 : t + k + 1].clone(), pos)
            self.commit(pos, full)
            if host is not None:
                host.contexts[:B] = ctx_after[:, k + 1]
            pos += k + 1
            t += k + 1
        r = P - t  # 0 .. k prompt tokens left: one round, the tail rows true, the rest wrong (never committed)
        if r > 0:
            d = torch.zeros(B, k, dtype=torch.int64)
            d[:, : r - 1] = pr[:, t + 1 : t + r]
            ro, ctx_after = self.round(pr[:, t].clone(), d, pos)
            self.commit(pos, np.full(B, r, dtype=np.int64))
            if host is not None:
                host.contexts[:B] = ctx_after[:, r]
            pos += r
            x = torch.as_tensor(ro.y[:, r - 1]).clone()
        else:
            x = torch.as_tensor(ro.y[:, k]).clone()
        d = torch.zeros(B, k, dtype=torch.int64)
        emitted = [[int(x[u])] for u in range(B)]
        prefill_s, tr = time.perf_counter() - tp, time.perf_counter()
        self.opts.use_trace = traced
        rounds = []
        while min(len(e) for e in emitted) < new_tokens:
            if draft_hook is not None:
                d = torch.as_tensor(draft_hook(len(rounds), emitted, d)).reshape(B, k)
            ro, ctx_after = self.round(x, d, pos)
            a, adv, new, x_np, _ = K.verdict(ro.y, d.numpy(), np.zeros((B, k + 1, k), dtype=np.int64))
            self.commit(pos, adv)
            for u in range(B):
                emitted[u].extend(new[u])
            x = torch.as_tensor(x_np).clone()
            if host is not None:
                host.contexts[:B] = ctx_after[np.arange(B), adv]
            rounds.append(dict(pos=pos.tolist(), acc=a.tolist(), adv=adv.tolist()))
            if on_round is not None:
                on_round(rounds[-1], ro)
            pos = pos + adv
        return VkResult([e[:new_tokens] for e in emitted], rounds, prefill_s, time.perf_counter() - tr)
