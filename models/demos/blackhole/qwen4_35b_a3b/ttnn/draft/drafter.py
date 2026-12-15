# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The draft-in-the-loop interface of K-H's ``round_wide`` (K-E phase 2): ONE call per round between the verdict and the next verify.

    out = drafter.step(taps, RoundIn(pos, adv, x_next, live), k)      # -> DraftOutput: [B, K] proposals + num_valid, on device

Contract (``ttnn/dfl/iface.py`` I3 / I4 / I6, FROZEN; this file only USES it):

* ``taps`` = the persistent TAPS buffer of the chip, bf16 TILE ``[5, 1, 32, hidden]`` (tap k = batch k; rows = the verify rows, compact layout ``j B + u`` at positions ``p_u + j``; padded rows hold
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
  the mesh drafter replaces them by the device top-k merge (K-E phase 2 status).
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


class DraftOutput:
    """The proposals of one round, still on device: ``words`` uint32 [1, 1, 1, 32] (word ``j B + u`` = proposal ``j + 1`` of lane u, compact layout of the D2H buffer); ``read()`` syncs and returns
    ``(draft_token_ids [B, K] int32, num_valid [B] int32)`` after ``iface.check_draft_output``."""

    def __init__(self, words, B: int, k: int, live):
        self.words, self.B, self.k, self.live = words, B, k, np.asarray(live, bool)
        self.num_valid = np.where(self.live, k, 0).astype(
            np.int32
        )  # a live lane's K proposals are always valid (the walk always emits K ids); a dead lane's are dummies

    def read(self):
        w = ttnn.to_torch(self.words).reshape(-1).to(torch.int64) & 0xFFFFFFFF
        d = w[: self.k * self.B].reshape(self.k, self.B).t().contiguous().numpy().astype(np.int32)
        iface.check_draft_output(iface.Cfg(self.B, self.k), d, self.num_valid)
        return d, self.num_valid.copy()


class Drafter:
    """The interface (documented in the module docstring); implementations: ``LockstepDrafter`` (one chip, tp ranks in lockstep); the mesh drafter is K-E phase 2's next step."""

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


class LockstepDrafter(Drafter):
    def __init__(self, ranks, *, W: int = iface.MAX_W):
        """``ranks``: the tp ``DraftFused`` ranks of ONE device (rank r = the shard of chip r; each its own weights, ring and codebook shard)."""
        r0 = ranks[0]
        if r0.lanes * LANE_ROWS > 32 or not getattr(r0.o, "ring", False):
            raise ValueError(
                f"LockstepDrafter: B = {r0.lanes} (<= 4: 8 B rows in the 32-row tile) on DraftFused(ring=True) ranks"
            )
        self.ranks, self.cfg, self.B, self.dev, self.W = ranks, r0.cfg, r0.lanes, r0.dev, W
        self.dlen = np.zeros(self.B, np.int64)
        self.lo = np.zeros(self.B, np.int64)  # first position each lane's ring holds keys for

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

    def snapshot_lane(self, u: int, into=None):
        raise NotImplementedError("ring record carry: ttnn/draft/carry.py")

    def restore_lane(self, u: int, record) -> None:
        raise NotImplementedError("ring record carry: ttnn/draft/carry.py")

    # -------------------------------------------------------------------------------------------------------------------------------- round
    def step(self, taps, rnd: RoundIn, k: int) -> DraftOutput:
        B, cfg = self.B, self.cfg
        if k not in iface.K_SET:
            raise ValueError(f"k = {k}: one of {iface.K_SET} (W = 8 draft, truncated)")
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
        T = build_tables(cfg, B, p_ctx, p_blk, self.ranks[0].s.q_heads, lo=self.lo)
        x = np.asarray(rnd.x_next, np.int64)
        ids = torch.full((B, LANE_ROWS), cfg.mask_id, dtype=torch.long)
        ids[:, 0] = torch.as_tensor(x)
        for r in self.ranks:
            r.stage_round(T, ids.reshape(-1))
        if taps is not None:
            want = (cfg.ntaps, 1, 32, cfg.hidden)
            if tuple(taps.shape) != want or taps.dtype != ttnn.bfloat16 or taps.layout != ttnn.TILE_LAYOUT:
                raise ValueError(f"taps: {taps.dtype} {taps.layout} {tuple(taps.shape)}, expected bf16 TILE {want}")
            cat = ttnn.experimental.view(
                taps, (1, 1, 32, cfg.ntaps * cfg.hidden)
            )  # tile order of [5, 32, h] == the feature concat: free
            for r in self.ranks:
                r.append(cat, None)
        hid = run_lockstep(self.ranks, None, None)
        words = selector_lockstep(self.ranks, hid, x, k, read=False)
        self.last_hid = hid  # the block's hidden [1, 1, 32, hidden] (tests / the G-E1 style PCC checks read it)
        self.dlen += adv
        return DraftOutput(words, B, k, live)
