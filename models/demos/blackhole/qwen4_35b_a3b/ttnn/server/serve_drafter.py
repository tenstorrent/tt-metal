# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-S (SERVE_SPEC_DESIGN.md): the Dflash2 drafter behind the plugin adapter's ``drafter.propose(ro, adv, live, K)`` seam (``wide.WideState``), for ``QWEN4_DFL_K=<K>`` (K >= 2).

``ServeDrafter`` wraps ANY ``draft.drafter.Drafter`` (``MeshDrafter`` = the production arrangement: one SPMD rank per chip on the verify model's own 1 x 4 mesh) and owns the three things the adapter's K-F code leaves to
"the drafter": (1) the round hand-off (``x_next`` = the verdict's next anchor, ``RoundIn``, the tap slots of the round, ``DraftOutput.read``), (2) the lane lifecycle (a lane's ring is valid from its prefill's end, empty at a
release), (3) the warm-up that captures the drafter's traces AFTER the verify model's (D-738 capture-order rule).  Pure Python + numpy (no ttnn / torch import: ``round_in`` is injected, the default imports the real
``RoundIn`` lazily), so the host tests drive it with a fake ring drafter (tests/server/fake_ring_drafter.py).

The adapter calls (all optional, feature-detected, every one a no-op when the drafter lacks the method; ``QWEN4_DFL_K`` unset never reaches this file):
    wants_pos (attribute)     ``propose(..., pos=)`` gets the round's anchor positions (lane order): checked against the ring's DLEN (a desync is an error here, not a silent bad draft)
    lane_prefilled(lane, n)   a prefill of n tokens ended on ``lane`` (the decode anchor sits at position n): the ring must hold n keys, else the lane starts COLD (empty ring, ``lo = n``)
    lane_released(lane)       the request left the lane: DLEN = 0
    reset()                   the model's ``reset_state()`` (end of warm-up): every lane released
    warmup(model)             run the dummy rounds that capture the drafter's traces, after the model's own warm-up rounds (the adapter calls it right before the final ``reset_state``)
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide

logger = logging.getLogger("vllm.qwen4.serve_drafter")

ENV_DRAFTER = "QWEN4_DFL_DRAFTER"  # 'mesh' (default when QWEN4_DFL_K >= 2) | 'lockstep' (one chip, tp ranks in turn: ~13 ms/round [E], debug only) | 'off' = refuse to build (no drafter: the adapter raises)
ENV_ROOT = "QWEN4_DRAFT_ROOT"  # the Dflash2 draft checkpoint dir (config.json + model.safetensors; ``g0/draft`` of the bring-up program): REQUIRED when a drafter is built
ENV_TRACE = "QWEN4_DRAFT_TRACE"  # '1' (default) = the drafter's two traces; '0' = eager drafter (D ~14 ms: for a first boot / bisect only)


def drafter_kind(environ=None) -> str:
    raw = str((os.environ if environ is None else environ).get(ENV_DRAFTER, "")).strip().lower() or "mesh"
    if raw not in ("mesh", "lockstep", "off"):
        raise ValueError(f"{ENV_DRAFTER}={raw!r}: mesh | lockstep | off")
    return raw


def draft_root(environ=None) -> str:
    root = str((os.environ if environ is None else environ).get(ENV_ROOT, "")).strip()
    if not root:
        raise ValueError(
            f"{ENV_ROOT}=<dir of the Dflash2 draft checkpoint (config.json + model.safetensors)> is required with {wide.ENV}"
        )
    return root


def _real_round_in():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import RoundIn

    return RoundIn


class ServeDrafter:
    wants_pos = True

    def __init__(self, drafter, B, K, *, round_in=None, taps=None, warm_steps=None, clock=time.perf_counter):
        """``drafter``: a ``Drafter`` (``step`` / ``start_lane`` / ``reset_lane`` / ``dlen``); ``taps``: optional callable -> what ``Drafter.step`` takes as ``taps`` (default: the round's own
        ``ro.taps.slots``, the persistent TAPS of the verify model); ``round_in``: the ``RoundIn`` constructor (default: the real one); ``warm_steps``: dummy rounds of ``warmup`` (default ``drafter.warm + 3``:
        the eager steps, the capture, one replay)."""
        for n in ("step", "start_lane", "reset_lane"):
            if not callable(getattr(drafter, n, None)):
                raise ValueError(f"ServeDrafter: the drafter has no {n}() (draft.drafter.Drafter interface)")
        if int(B) != int(getattr(drafter, "B", B)):
            raise ValueError(f"ServeDrafter: B = {B} but the drafter was built for {drafter.B} lanes")
        self.dr, self.B, self.K, self.clock = drafter, int(B), int(K), clock
        self._round_in, self._taps = round_in, taps
        self.warm_steps = int(getattr(drafter, "warm", 2) + 3 if warm_steps is None else warm_steps)
        self.stats = dict(rounds=0, cold_starts=0, ring_starts=0, releases=0, warm=0, step_s=0.0, read_s=0.0)

    # ------------------------------------------------------------------------------------------------------------------ the round
    def _taps_of(self, ro):
        if self._taps is not None:
            return self._taps()
        t = getattr(ro, "taps", None)
        return getattr(t, "slots", t)

    def _rin(self, pos, adv, x_next, live):
        if self._round_in is None:
            self._round_in = _real_round_in()
        return self._round_in(pos, adv, x_next, live)

    def propose(self, ro, adv, live, K, pos=None):
        """The adapter's drafter call after a commit: ``ro`` = the round's ``WideOut`` (lane order), ``adv`` [B] = committed rows (1 on a dead lane), ``live`` [B] bool -> ``wide.DraftResult`` (lane order, [B, K])."""
        B = self.B
        if int(K) != self.K:
            raise ValueError(f"ServeDrafter built for K = {self.K}, asked for {K}")
        adv, live = np.asarray(adv, dtype=np.int64), np.asarray(live, dtype=bool)
        if adv.shape != (B,) or live.shape != (B,):
            raise ValueError(f"propose: adv {adv.shape} / live {live.shape}, expected ({B},)")
        if not live.any():  # nothing to draft: no device work, no ring append
            return wide.DraftResult(ids=np.zeros((B, K), dtype=np.int64), num_valid=np.zeros(B, dtype=np.int64))
        y = np.asarray(ro.y.numpy() if hasattr(ro.y, "numpy") else ro.y)
        if y.ndim != 2 or y.shape[0] != B or (adv[live] > y.shape[1]).any():
            raise ValueError(f"propose: verdict y {y.shape} does not hold commit lengths {adv[live].tolist()}")
        x_next = np.where(live, y[np.arange(B), np.clip(adv, 1, y.shape[1]) - 1], 0).astype(
            np.int64
        )  # y[u, adv - 1]: the next anchor
        dlen = np.asarray(getattr(self.dr, "dlen", None)) if hasattr(self.dr, "dlen") else None
        if pos is not None:
            pos = np.asarray(pos, dtype=np.int64)
            if dlen is not None and (pos[live] != dlen[live]).any():
                bad = np.flatnonzero(live & (pos != dlen)).tolist()
                raise ValueError(
                    f"drafter ring / model desync: lanes {bad}: round anchor positions {pos[bad].tolist()} != ring DLEN {dlen[bad].tolist()} "
                    f"(a lane started without lane_prefilled(), or a release / reset was missed)"
                )
        else:
            pos = dlen if dlen is not None else np.zeros(B, dtype=np.int64)
        pos = np.where(live, pos, dlen if dlen is not None else 0).astype(np.int64)
        t0 = self.clock()
        out = self.dr.step(self._taps_of(ro), self._rin(pos, np.where(live, adv, 1), x_next, live), self.K)
        t1 = self.clock()
        ids, nv = out.read()  # blocks on the drafter's device work
        t2 = self.clock()
        self.stats["rounds"] += 1
        self.stats["step_s"] += t1 - t0
        self.stats["read_s"] += t2 - t1
        return wide.DraftResult(ids=np.asarray(ids, dtype=np.int64), num_valid=np.asarray(nv, dtype=np.int64))

    def flush_unproposed(self, ro, live, pos):
        """The adapter committed a round as 'nothing accepted' (adv = 1 on every lane) without a propose: the model advanced one row, so the ring appends that anchor row too (the drafts are discarded).  A lane released
        since the round (ring already reset: DLEN != pos) is skipped."""
        live, pos = np.asarray(live, dtype=bool), np.asarray(pos, dtype=np.int64)
        live = live & (pos == np.asarray(self.dr.dlen, dtype=np.int64))
        if live.any():
            self.propose(ro, np.ones(self.B, dtype=np.int64), live, self.K, pos)

    # ------------------------------------------------------------------------------------------------------------------ lanes
    def lane_prefilled(self, lane, n):
        """A prefill of ``n`` tokens ended on ``lane``: with the prefill hook armed the ring holds the positions up to n (DLEN == n); otherwise (hook off, an image request, a record without a ring) the lane starts COLD."""
        lane, n = int(lane), int(n)
        dl = int(self.dr.dlen[lane]) if hasattr(self.dr, "dlen") else None
        if dl == n:
            self.stats["ring_starts"] += 1
            return
        self.dr.start_lane(
            lane, n, None
        )  # empty ring, ``lo = n`` (the first drafts are weak until the ring fills: cold AL loss ~17 % [M, G2 v4])
        self.stats["cold_starts"] += 1
        logger.info("[qwen4] drafter lane %d starts COLD at %d (ring DLEN was %s)", lane, n, dl)

    def lane_released(self, lane):
        self.dr.reset_lane(int(lane))
        self.stats["releases"] += 1

    def reset(self):
        for u in range(self.B):
            self.dr.reset_lane(u)

    def warmup(self, model):
        """Dummy rounds on live, empty lanes (pos = DLEN, adv 1, anchor 0) that run the drafter's eager steps and capture its traces, AFTER the verify model's captures (D-738: a tensor allocated after a capture and alive
        at that trace's replay can be overwritten by it).  The lanes are released after: no state survives."""
        taps = self._taps() if self._taps is not None else getattr(getattr(model, "taps", None), "slots", None)
        live = np.ones(self.B, dtype=bool)
        one = np.ones(self.B, dtype=np.int64)
        t0 = self.clock()
        for _ in range(self.warm_steps):
            dl = (
                np.asarray(self.dr.dlen, dtype=np.int64).copy()
                if hasattr(self.dr, "dlen")
                else np.zeros(self.B, np.int64)
            )
            out = self.dr.step(taps, self._rin(dl, one, np.zeros(self.B, dtype=np.int64), live), self.K)
            out.read()
            self.stats["warm"] += 1
        self.reset()
        logger.info("[qwen4] drafter warm-up: %d dummy rounds, %.2f s", self.warm_steps, self.clock() - t0)
