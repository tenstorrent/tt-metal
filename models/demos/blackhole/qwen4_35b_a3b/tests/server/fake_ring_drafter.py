# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-S host fakes for the serve-spec adapter tests: a ``draft.drafter.Drafter``-shaped drafter with a REAL ring contract (DLEN / lo, ``p0 == DLEN`` on a live lane, ``adv`` rows appended per round, cold / hooked starts) over the
per-row 'states' of ``fake_wide.FakeWide`` (``ro.taps`` = S [B, width]), a driver that stands in for the armed prefill hook, and a FakeWide that really parks bound-but-not-live lanes (``commit_live``)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402
import fake_wide as fw  # noqa: E402


class _Out:
    def __init__(self, ids, nv):
        self._r = (ids.astype(np.int32), nv.astype(np.int32))

    def read(self):
        return self._r


class FakeRingDrafter:
    """``Drafter.step(taps, RoundIn, k) -> .read()`` over per-lane 'rings' {position: state row}.  Drafts = the toy continuation from the lane's last ring row (what the real draft computes from its ring), so a wrong DLEN,
    a missed append or a wrong x_next is an error HERE (the real drafter raises on a DLEN mismatch too), not a silently worse draft.
    """

    def __init__(self, B=4, warm=2):
        self.B, self.warm = B, warm
        self.dlen, self.lo = np.zeros(B, np.int64), np.zeros(B, np.int64)
        self.ring = [dict() for _ in range(B)]
        self.log = []  # ('start', u, p0) | ('reset', u) | ('step', pos, adv, live) in call order

    def start_lane(self, u, p0, record=None):
        assert record is None, "the fake has no record carry"
        self.ring[u], self.dlen[u], self.lo[u] = {}, p0, p0
        self.log.append(("start", u, p0))

    def reset_lane(self, u):
        self.ring[u], self.dlen[u], self.lo[u] = {}, 0, 0
        self.log.append(("reset", u))

    def step(self, taps, rnd, k):
        B, live = self.B, np.asarray(rnd.live, bool)
        pos, adv, x_next = (np.asarray(v, np.int64) for v in (rnd.pos, rnd.adv, rnd.x_next))
        if hasattr(rnd, "check"):
            rnd.check(B, 8)  # the real RoundIn's own checks
        if (pos[live] != self.dlen[live]).any():
            raise ValueError(f"round positions {pos.tolist()} != DLEN {self.dlen.tolist()} on a live lane")
        if taps is None:  # a warm-up round (the model has no tap slots here): nothing to append, nothing to check
            self.log.append(("step", pos.copy(), adv.copy(), live.copy()))
            return _Out(np.zeros((B, k), np.int64), np.where(live, k, 0))
        S = np.asarray(taps)
        s_c = np.zeros(B, np.int64)
        for u in np.flatnonzero(live):
            for j in range(int(adv[u])):
                self.ring[u][int(pos[u]) + j] = int(S[u, j])
            self.dlen[u] += adv[u]
            s_c[u] = self.ring[u][int(self.dlen[u]) - 1]
            assert x_next[u] == fw.vnxt(s_c[u]), (
                u,
                int(x_next[u]),
                int(fw.vnxt(s_c[u])),
            )  # the anchor the verdict chose
        self.log.append(("step", pos.copy(), adv.copy(), live.copy()))
        return _Out(fw.chain_from(s_c, k), np.where(live, k, 0))


class HookDriver(fk.FakeDriver):
    """The FakeDriver with the prefill hook 'armed': a finished prefill leaves the lane's ring holding the prompt (DLEN == n), as ``DraftChunkHook`` does; ``arm=False`` = no hook (the ring stays as it was)."""

    def __init__(self, model, drafter, arm=True):
        super().__init__(model)
        self.dr, self.arm = drafter, arm

    def prefill_forward(self, ids, tag, user=None, **kw):
        res = super().prefill_forward(ids, tag, user=user)
        if self.arm:
            self.dr.start_lane(user, 0)
            self.dr.ring[user] = {p: 0 for p in range(len(ids))}
            self.dr.dlen[user] = len(ids)
        return res


class ParkWide(fw.FakeWide):
    """FakeWide whose commit leaves a lane that was not live in the round exactly where it was (the real model parks its row at PARK_POS and replays no record: ``commit_live``)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, commit_live=True, **kw)

    def _commit(self, pos, adv, folded, live=None):
        before = self.s.copy()
        super()._commit(pos, adv, folded, live)
        if live is not None:
            self.s = np.where(np.asarray(live), self.s, before)


def ring_of(model, B, K, drafter=None, arm=True, cls=fw.FakeWide, **kw):
    """(model, drafter, driver) for ``make(monkeypatch, B, K, model=, drafter=)`` with the ServeDrafter wrapped by the caller."""
    model = cls(B, K, **kw)
    dr = drafter or FakeRingDrafter(B)
    return model, dr, HookDriver(model, dr, arm)


__all__ = ["FakeRingDrafter", "HookDriver", "ParkWide", "ring_of", "SimpleNamespace"]
