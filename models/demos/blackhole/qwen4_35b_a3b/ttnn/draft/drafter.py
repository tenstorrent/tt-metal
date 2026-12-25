# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The draft-in-the-loop interface of K-H's ``round_wide`` (K-E phase 2): ONE call per round between the verdict and the next verify.

    out = drafter.step(taps, RoundIn(pos, adv, x_next, live), k)      # -> DraftOutput: [B, K] proposals + num_valid, on device

Contract (``ttnn/dfl/iface.py`` I3 / I4 / I6, FROZEN; this file only USES it):

* ``taps`` = the persistent TAPS buffer of the chip, bf16 TILE ``[5, 1, 32, hidden]`` (tap k = batch k) OR the five slot tensors ``[1, 1, 32, hidden]`` of K-G's ``hc_taps.Taps.slots`` as a list (``cat_taps``: one concat program); rows = the verify rows, compact layout ``j B + u`` at positions ``p_u + j``; padded rows hold
  garbage).  Its tile order IS the feature concat of the five taps, so the draft reads it as ``[1, 1, 32, 5 hidden]`` with ``ttnn.experimental.view`` (no program).  ``None``: the FIRST draft of a lane
  after prefill (no verify round yet): no append, the block is anchored at ``pos``.
* ``RoundIn.pos`` [B] = the anchor positions ``p_u`` of the verify round the taps come from (== the lane's DLEN: checked); ``adv`` [B] = ``accepted_counts`` in 1..W (the device ADV: ``DLEN += adv``,
  the rejected rows ``adv .. 7`` of the append are garbage at positions >= the new DLEN: never visible, overwritten by the block's in-place K/V and the next append); ``x_next`` [B] = the next anchors
  ``y[u, a]``; ``live`` [B]: a dead lane appends nothing and its proposals are ``num_valid = 0``.
* ``k`` in ``iface.K_SET`` = (3, 4, 5, 7): ONE W = 8 draft serves every K (the block of K + 1 rows is the exact prefix of the 8-row block: everything is causal; the proposals of ``k`` rows are the first ``k``
  of the 7-row walk, row-wise identical ops).  B = 4 only today (``n = 8 B`` rows fill the 32-row tile); B = 8 (K = 3: 4 rows per lane) needs the rows-per-lane generalisation of ``draft_ring`` /
  ``head_shuffle`` / the tables (K-E phase 3, DFLASH2_PLAN K-E status).
* ring state is INTERNAL (persistent device tensors + the host DLEN counters).  A lane starts with ``start_lane(u, p0, record)``: a record (``snapshot_lane`` of the lane at the prefix-cache record
  position ``p0``) restores the ring image and DLEN = p0; ``None`` is the COLD-MISS fallback: nothing restored, DLEN = p0, and the lane's first valid key position ``lo[u] = p0`` hides every position
  below p0 (an empty ring is *invisible*, not zero keys: ``ring.vis_mask(lo)``).  ``reset_lane`` = lane release: DLEN = 0.
* nothing is allocated per round: every per-round table is a persistent device tensor rewritten in place by ``stage_round`` (``copy_host_to_device_tensor``, the only H2D traffic), so the
  append + block of one round replay from a trace.  The selector merge of the tp ranks and the walk read are host-visible in ``LockstepDrafter`` (one chip, tp ranks in lockstep = the G-E1 arrangement);
  ``mesh.MeshDrafter`` (K-E phase 3) keeps the host merge of the per-chip top-16 lists (one small round trip per round; a device merge kernel is its next step) and traces the rest.
* DEFAULT CONFIG (G-E2b, silicon, one rank per chip, traced): ``dflash2f.FusedOpts()`` = "v3": explicit 1D-mcast weight matmuls (``mm_tiles`` 32), the [32, 2048] rms_norm sharded over 16 cores, the selector's lm_head in
  bfloat8_b (the target's production head).  Round (append + block + selector) 3.159 ms traced, D = 3.315 ms with the host remainder (``stage_round`` H2D, the selector merge); ``FusedOpts.v0()`` = the pre-profile round
  (4.331 ms).  The bfp8 head moves the proposals (CPU measurement: proposals equal to the CPU trajectories 0.906 vs 0.913, AL 3.526 vs 3.531); the numerics gate on silicon is ``ke_ge3b_window.sh`` (per-layer PCC v3 vs v0).
  ``LockstepDrafter`` runs the tp ranks one after the other on ONE chip: its wall is ~tp x the per-rank figure (the G-E2b D is per rank on its own chip: ``mesh.MeshDrafter`` = tp ranks on tp chips of the verify mesh with a CCL all-reduce is K-E phase 3: D estimate 3.6-3.9 ms [E] with the host merge, ~3.5 with a device merge).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import build_tables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.lockstep import run_lockstep, selector_lockstep
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.ring_lane import RingLaneCopy, alloc_record


def cat_taps(taps, cfg, rows: int = 32):
    """``taps`` -> the feature concat [1, 1, 32, 5 hidden] the draft appends. Two forms: the stacked tensor bf16 TILE [5, 1, 32, hidden] (``ttnn.experimental.view``: its tile order IS the concat, no program) or the
    five slot tensors [1, 1, 32, hidden] of K-G's ``hc_taps.Taps.slots`` (the persistent TAPS of the verify round: ONE ``ttnn.concat``, one program).
    """
    h = cfg.hidden
    if isinstance(taps, (list, tuple)):
        if len(taps) != cfg.ntaps:
            raise ValueError(f"{len(taps)} tap slots, expected {cfg.ntaps}")
        for t in taps:
            if tuple(t.shape) != (1, 1, rows, h) or t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
                raise ValueError(
                    f"tap slot: {t.dtype} {t.layout} {tuple(t.shape)}, expected bf16 TILE (1, 1, {rows}, {h})"
                )
        return ttnn.concat(list(taps), dim=3)
    want = (cfg.ntaps, 1, rows, h)
    if tuple(taps.shape) != want or taps.dtype != ttnn.bfloat16 or taps.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"taps: {taps.dtype} {taps.layout} {tuple(taps.shape)}, expected bf16 TILE {want}")
    return ttnn.experimental.view(taps, (1, 1, rows, cfg.ntaps * h))


@dataclass(frozen=True)
class RoundIn:
    pos: np.ndarray  # [B] anchor positions of the verify round (== DLEN of a live lane)
    adv: np.ndarray  # [B] accepted_counts in 1..W (ignored for a dead lane)
    x_next: np.ndarray  # [B] next anchors
    live: np.ndarray  # [B] bool

    def check(self, B: int, W: int) -> None:
        for name in ("pos", "adv", "x_next", "live"):
            if np.asarray(getattr(self, name)).shape != (B,):
                raise ValueError(f"RoundIn.{name}: shape {np.asarray(getattr(self, name)).shape}, expected ({B},)")
        adv, live = np.asarray(self.adv), np.asarray(self.live, bool)
        if ((adv < 1) | (adv > W))[live].any():
            raise ValueError(f"adv {adv.tolist()} outside [1, {W}] on a live lane")


@dataclass
class LaneRecord:
    """One lane's draft state as a prefix-cache tail record carries it: DLEN (== the record position P_r), the lane's first valid key position ``lo`` (0 for a ring filled from the start, P0 of a lane
    that began cold) and the ring image: one record tensor [2 L, 1, RS, hd] bf16 per distinct kv head (K0 V0 K1 V1 ...; 5.3 MB each, 10.65 MB for the 2 kv heads of the draft).
    """

    dlen: int
    lo: int
    tensors: dict  # kv head -> ttnn tensor


class DraftOutput:
    """The proposals of one round, still on device: ``words`` uint32 [1, 1, 1, 32] (word ``j B + u`` = proposal ``j + 1`` of lane u, compact layout of the D2H buffer); ``read()`` syncs and returns
    ``(draft_token_ids [B, K] int32, num_valid [B] int32)`` after ``iface.check_draft_output``."""

    def __init__(self, words, B: int, k: int, live, rd=None, ra=None, rf=None):
        self.words, self.B, self.k, self.live, self.rd = words, B, k, np.asarray(live, bool), rd or ttnn.to_torch
        self.ra, self.rf, self.pending = (
            ra,
            rf,
            None,
        )  # D-749 R4: ``ra(words)`` -> (host, event) enqueued, ``rf(pending)`` -> the host words after the event
        self.num_valid = np.where(self.live, k, 0).astype(
            np.int32
        )  # a live lane's K proposals are always valid (the walk always emits K ids); a dead lane's are dummies

    def start(self):
        """D-749 R4 (K-H contract): enqueue the non-blocking D2H of the words behind the work already on the queue (trace B's replay) + one event; returns ``(host tensor, event)``. ``read`` then waits on the event only
        (the host is free in between: the PLE lookup, the uploads). Needs a drafter whose placement has ``read_async``.
        """
        if self.ra is None:
            raise RuntimeError("DraftOutput.start: this drafter has no async read")
        if self.pending is None:
            self.pending = self.ra(self.words)
        return self.pending

    def read(self):
        if self.pending is not None:
            raw, self.pending = self.rf(self.pending), None
        else:
            raw = self.rd(self.words)
        w = raw.reshape(-1).to(torch.int64) & 0xFFFFFFFF
        d = w[: self.k * self.B].reshape(self.k, self.B).t().contiguous().numpy().astype(np.int32)
        iface.check_draft_output(iface.Cfg(self.B, self.k), d, self.num_valid)
        return d, self.num_valid.copy()


class Drafter:
    """The interface (documented in the module docstring); implementations: ``LockstepDrafter`` (one chip, tp ranks in lockstep) and ``mesh.MeshDrafter`` (K-E phase 3: one SPMD rank object on the verify model's 1 x tp mesh, ``ttnn.all_reduce`` on the ring, per-chip top-16 + a small host merge, two traces per round)"""

    B: int
    cfg: object

    def step(self, taps, rnd: RoundIn, k: int) -> DraftOutput:
        raise NotImplementedError

    def start_lane(self, u: int, p0: int, record=None) -> None:
        raise NotImplementedError

    def reset_lane(self, u: int) -> None:
        raise NotImplementedError

    def snapshot_lane(self, u: int, into=None):
        raise NotImplementedError

    def restore_lane(self, u: int, record) -> None:
        raise NotImplementedError

    def prefill_rows(self, taps, u: int, p0: int, n_real: int) -> None:
        raise NotImplementedError

    def prefill_slab(self, taps, u: int, p0: int, n_real: int, ng: int) -> None:
        raise NotImplementedError


class LockstepDrafter(Drafter):
    def __init__(self, ranks, *, W: int = iface.MAX_W):
        """``ranks``: the tp ``DraftFused`` ranks of ONE device (rank r = the shard of chip r; each its own weights, ring and codebook shard)."""
        r0 = ranks[0]
        R = getattr(r0, "R", LANE_ROWS)  # block rows per lane (D-759: 8 = B 4, 4 = B 8, 2 = B 16)
        if r0.lanes * R > iface.max_rows() or not getattr(r0.o, "ring", False):
            raise ValueError(
                f"LockstepDrafter: B = {r0.lanes} x {R} block rows do not fit the {iface.max_rows()}-row limit (or ranks without DraftFused(ring=True))"
            )
        W = min(W, R)  # the verify width of one lane = its block rows
        self.ranks, self.cfg, self.B, self.dev, self.W, self.R = ranks, r0.cfg, r0.lanes, r0.dev, W, R
        self.dlen = np.zeros(self.B, np.int64)
        self.lo = np.zeros(self.B, np.int64)  # first position each lane's ring holds keys for
        self.kv_ranks = (
            {}
        )  # kv head -> the ranks holding it (tp 4: ranks (0, 1) share head 0, (2, 3) head 1): a record holds one image per head, a restore refills every rank of the head
        for i, r in enumerate(ranks):
            self.kv_ranks.setdefault(r.s.kv_lo, []).append(i)

    # ------------------------------------------------------------------------------------------------------------------------------- lanes
    def start_lane(self, u: int, p0: int, record=None) -> None:
        """A lane enters decode at position ``p0``: ``record`` = what ``snapshot_lane`` returned at the prefix-cache record position (the ring image is restored; its DLEN must be p0); None = cold miss."""
        if record is None:
            self.dlen[u], self.lo[u] = p0, p0
            return
        self.restore_lane(u, record)
        if int(self.dlen[u]) != int(p0):
            raise ValueError(f"lane {u}: record DLEN {self.dlen[u]} != decode start {p0}")

    def reset_lane(self, u: int) -> None:
        self.dlen[u] = self.lo[u] = 0

    # ----------------------------------------------------------------------------------------------------------------------- record carry
    def _rings(self, rank):
        return [t for l in range(self.cfg.layers) for t in (rank.ringK[l], rank.ringV[l])]  # K0 V0 K1 V1 ...

    def alloc_record(self) -> LaneRecord:
        """An empty record (the arena slot: allocated ONCE, before any capture)."""
        cfg = self.cfg
        return LaneRecord(
            0, 0, {h: alloc_record(self.dev, 2 * cfg.layers, cfg.ring_slots, cfg.hd) for h in self.kv_ranks}
        )

    def snapshot_lane(self, u: int, into: LaneRecord | None = None) -> LaneRecord:
        """Copy lane ``u``'s ring image (every kv head, from the first rank holding it) + DLEN + lo into ``into`` (a new record when None). ONE DM program per kv head."""
        rec = into or self.alloc_record()
        for h, rs in self.kv_ranks.items():
            RingLaneCopy(self.dev, self._rings(self.ranks[rs[0]]), u, 0).run(rec.tensors[h])
        rec.dlen, rec.lo = int(self.dlen[u]), int(self.lo[u])
        return rec

    def restore_lane(self, u: int, record: LaneRecord) -> None:
        """Refill lane ``u``'s rings (every rank of every kv head) from the record: DLEN = the record's, lo = the record's. A restored lane's draft equals the warm lane's (the ring image is bit-exact)."""
        if set(record.tensors) != set(self.kv_ranks):
            raise ValueError(f"record holds kv heads {sorted(record.tensors)}, the drafter has {sorted(self.kv_ranks)}")
        for h, rs in self.kv_ranks.items():
            for i in rs:
                RingLaneCopy(self.dev, self._rings(self.ranks[i]), u, 1).run(record.tensors[h])
        self.dlen[u], self.lo[u] = record.dlen, record.lo

    def prefill_rows(self, taps, u: int, p0: int, n_real: int) -> None:
        """Feed a prefill chunk of 32 consecutive rows of lane ``u`` (positions p0 .. p0 + 31, ``taps`` [5, 1, 32, h] like ``step``'s) into the lane's ring; ``n_real`` rows are real (the rest are garbage past the
        lane's end). Chunks come in order: ``p0 == DLEN``."""
        if int(p0) != int(self.dlen[u]):
            raise ValueError(f"lane {u}: prefill rows at {p0} but DLEN = {self.dlen[u]}")
        if not 1 <= n_real <= 32:
            raise ValueError(f"n_real {n_real} outside [1, 32]")
        cat = cat_taps(taps, self.cfg)  # a prefill chunk is always one 32-row tile of one lane
        for r in self.ranks:
            r.prefill(cat, u, int(p0))
        self.dlen[u] = p0 + n_real

    def prefill_slab(self, taps, u: int, p0: int, n_real: int, ng: int) -> None:
        """D-797: ``ng`` granules = 32 * ng consecutive rows of lane ``u`` (positions p0 .. p0 + 32 * ng - 1, ``taps`` [5, 1, 32 * ng, h]) into the lane's ring in ONE ring program per rank (the prefill fill's
        host dispatch was ~0.9 ms per 32-row granule). ``n_real`` rows are real (the rest are garbage past the lane's end, invisible: the ring keeps 32 slots of margin over the window). Slabs come in order: ``p0 == DLEN``.
        """
        if int(p0) != int(self.dlen[u]):
            raise ValueError(f"lane {u}: prefill slab at {p0} but DLEN = {self.dlen[u]}")
        if not 1 <= ng <= self.cfg.ring_slots // 32:
            raise ValueError(f"slab ng {ng} outside [1, {self.cfg.ring_slots // 32}]")
        if not 1 <= n_real <= 32 * ng:
            raise ValueError(f"slab n_real {n_real} outside [1, {32 * ng}]")
        cat = cat_taps(taps, self.cfg, 32 * ng)
        for r in self.ranks:
            r.prefill(cat, u, int(p0), 32 * ng)
        self.dlen[u] = p0 + n_real

    # -------------------------------------------------------------------------------------------------------------------------------- round
    def _block(self, taps):
        """The device part of a round after ``stage_round``: the D5 append of the taps rows (none when ``taps`` is None) and the block of every rank in lockstep -> HID [1, 1, 32, hidden]. Nothing here reads the host or
        allocates a persistent object: a traced subclass captures exactly this (the selector merge that follows reads the host).
        """
        for r in self.ranks:
            if getattr(r.o, "stage_pack", False):
                r.unpack_round()  # D-749 R-T1: the packed round tables -> the persistent tensors (inside the capture when traced)
        if taps is not None:
            cat = cat_taps(taps, self.cfg, self.B * self.R)
            for r in self.ranks:
                r.append(cat, None)
        return run_lockstep(self.ranks, None, None)

    def step(self, taps, rnd: RoundIn, k: int) -> DraftOutput:
        B, cfg = self.B, self.cfg
        if (k not in iface.K_SET) if self.R == LANE_ROWS else not 1 <= k <= self.R - 1:
            raise ValueError(f"k = {k}: one of {iface.K_SET} (W = 8 draft, truncated; B > 4: 1..{self.R - 1})")
        rnd.check(B, self.W)
        live = np.asarray(rnd.live, bool)
        pos = np.asarray(rnd.pos, np.int64)
        adv = np.where(live, np.asarray(rnd.adv, np.int64), 0) if taps is not None else np.zeros(B, np.int64)
        if (pos[live] != self.dlen[live]).any():
            raise ValueError(
                f"round positions {pos.tolist()} != DLEN {self.dlen.tolist()} on a live lane (append would leave a hole or overwrite visible keys)"
            )
        p_ctx = np.where(
            live, pos, self.dlen
        )  # a dead lane writes at its own DLEN (garbage at positions >= DLEN: invisible)
        p_blk = p_ctx + adv
        T = build_tables(
            cfg,
            B,
            p_ctx,
            p_blk,
            self.ranks[0].s.q_heads,
            lo=self.lo,
            lean=bool(getattr(self.ranks[0].o, "host_lean", False)),
            rows=self.R,
        )
        x = np.asarray(rnd.x_next, np.int64)
        ids = torch.full((B, self.R), cfg.mask_id, dtype=torch.long)
        ids[:, 0] = torch.as_tensor(x)
        for r in self.ranks:
            (r.stage_round_packed if getattr(r.o, "stage_pack", False) else r.stage_round)(T, ids.reshape(-1))
        words = self._round(taps, x, k)
        self.dlen += adv
        pl = self.ranks[0].place
        self._last_out = DraftOutput(
            words, B, k, live, pl.read, getattr(pl, "read_async", None), getattr(pl, "read_finish", None)
        )
        return self._last_out

    def _round(self, taps, x, k):
        """The device part of a round after ``stage_round``: block + selector -> the device words of the walk (the seam ``MeshDrafter`` replaces: all-reduce, merge, traces)."""
        hid = self._block(taps)
        self.last_hid = hid  # the block's hidden [1, 1, 32, hidden] (tests / the G-E1 style PCC checks read it)
        return selector_lockstep(self.ranks, hid, x, k, read=False)
