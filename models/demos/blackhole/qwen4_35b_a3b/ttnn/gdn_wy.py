# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""R1b host side of K1 (b2-gdn ``QWEN4_GDN_WY=1``, default OFF, read at CALL time): ONE ``gdn_step`` launch per GDN layer for all ``r = k + 1`` rows of every user.

Interface (b2-gdn, 12-07): ``gdn_step.run(projected, [a, b, c], w1, taps, constants, norm, state, out, rows=B, rpu=r, wextra=[w2 .. w_r], snaps=[S_1 .. S_{r-1}])``
  projected  [1,1,B*r,3136]: row s*B+u = user u, slot s (slot 0 = the committed x token, slots 1.. = the drafts): the V2 / Vk layout, no ``shift.up``
  a, b, c    the committed conv history roles (read only);  w1 .. w_r the r write roles (w1 = the ring's scratch, w2.. = ``GdnShard.wk`` / ``w2``)
  out        [1,1,32,1024]: the gated rows land at lane s*B+u (what ``mixer_v2`` / ``mixer_vk`` hand to ``out_project`` after shift.down + add)
  state      S0 read, updated IN PLACE to S_r;  snaps  S_j = the state after slot j - 1 (the commit's rollback targets; ``GdnShard.snaps``, S_1 = ``snap``)
  limits     r in 2 .. 4 and B * r <= 32 (one tile of lanes), the p3 head-major state.
The kernel is not in this tree until b2-gdn's K1 passes the audit: ``require`` probes ``gdn_step.wy_api()`` and fails with a clear
message otherwise, so a flag set by mistake dies at the first trace capture and not as a TypeError inside it.
"""
from __future__ import annotations

import os

ENV = "QWEN4_GDN_WY"
R_MIN, R_MAX, LANES = 2, 4, 32
KWARGS = frozenset({"rpu", "wextra", "snaps"})  # the keyword names gdn_step.run must accept (``rows`` is old)


def enabled() -> bool:
    v = os.environ.get(ENV, "0")
    if v not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, got {v!r}")
    return v == "1"


def check_rows(users: int, r: int) -> None:
    """The K1 kernel's row limits: r rows per user in 2 .. 4, all B * r lanes in one 32-row tile."""
    if not (R_MIN <= r <= R_MAX):
        raise ValueError(f"{ENV}: rows per user must be {R_MIN}..{R_MAX} (k = 1..3), got {r}")
    if users * r > LANES:
        raise ValueError(
            f"{ENV}: B * rows per user = {users} * {r} = {users * r} exceeds the {LANES} lanes of one tile (B = 16 runs k = 1 only)"
        )


def require(gs, users: int, r: int) -> None:
    """``gs.wy_api()`` (b2-gdn): ``{"version": 1, "kwargs": ("rpu", "wextra", "snaps"), "max_rpu": 4, "enabled": ...}``; absent = the kernel is not in this tree."""
    check_rows(users, r)
    probe = getattr(gs, "wy_api", None)
    api = probe() if probe is not None else {}
    if not KWARGS <= set(api.get("kwargs", ())) or int(api.get("max_rpu", 0)) < r:
        raise NotImplementedError(
            f"{ENV}=1 needs b2-gdn's K1 kernel (gdn_step.wy_api() with kwargs {sorted(KWARGS)} and max_rpu >= {r}); this tree has "
            f"{'no wy_api' if probe is None else api}: unset {ENV}"
        )
