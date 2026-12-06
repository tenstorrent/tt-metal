# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP6 (MTP k = 1 | 2 | 3): the host-side arithmetic of a k-draft verify round, no device, no ttnn.

A round feeds ``G = k + 1`` rows per user: row ``j`` is the token at position ``p + j`` (row 0 = the current token ``x``, rows 1..k = the drafts ``d_1..d_k``).  Compact carrier (32
tile rows, ``B`` users): row ``j`` of user ``u`` lives in lane ``j * B + u`` (group ``j`` = lanes ``jB .. jB + B - 1``), so ``(k + 1) * B <= 32``: B <= 16 | 10 | 8 for k = 1 | 2 | 3.
With ``k = 1`` every function here equals the V2 function it generalises (``mtp_v2.lane_perm_matrix`` / ``lane_positions`` / ``mtp_rows.shift_matrices`` / the accept test ``y0 == d``);
the tests assert that, so the default stays bit-identical.

Verdict: ``y_j`` = the main model's token after row ``j`` (position ``p + j + 1``).  Draft ``d_j`` is accepted iff ``y_{j-1} == d_j`` and all earlier drafts are; ``a`` = the number of
accepted drafts, the user ADVANCES ``adv = a + 1`` positions and emits ``y_0 .. y_a``; its next current token is ``y_a``, its next drafts are the draft chain's candidates of row ``a``.

GDN conv ring roles ``seq = [A, B, C, W1 .. W(k+1)]`` (A, B, C = the history rows t-3, t-2, t-1; ``W_j`` = the conv row of round row ``j - 1``): step ``j`` (0-based) reads
``seq[j .. j + 2]`` and writes ``seq[j + 3]``; after the verdict the lane's ring is ``(seq[adv], seq[adv + 1], seq[adv + 2])`` and its recurrent state is the snapshot S_adv
(``S_j`` = the state after row ``j - 1``; ``S_{k+1}`` = the live state).  The interim in-place chain (``chain_*``) is the ``ttnn.where`` order the device runs; the batched ``gdn_commit``
program takes the same per-lane ``adv`` (one uint per lane) and replaces it.

PLE (dilation 3, 9 slots, ring slot of position ``t`` = ``t % 9``): row ``c`` taps the slots of the positions ``p + c - 9, p + c - 6, p + c - 3``.  Rows ``c <= 2`` read only the ring as it was
before the round; for ``c = 3`` (k = 3) the last tap is row 0 of the SAME round: its stashed normalised value, not a ring slot (``ple_tap_plan``).  The commit writes row ``c`` to slot
``(p + c) % 9`` iff ``adv >= c + 1`` (a rejected row's slot still holds the value it will need again).
"""

from __future__ import annotations

import numpy as np
import torch

ROWS = 32
MAX_K = 3
SLOTS, DIL = 9, 3
LANES_PER_PAIR = 16


def check_k(k: int) -> int:
    if k not in (1, 2, 3):
        raise ValueError(f"QWEN4_MTP_K must be 1, 2 or 3, got {k!r}")
    return k


def max_users(k: int) -> int:
    """Largest B whose ``(k + 1) * B`` rows fit the 32-row tile: 16 | 10 | 8."""
    return ROWS // (check_k(k) + 1)


def check_users(k: int, B: int) -> int:
    if not 1 <= B <= max_users(k):
        raise ValueError(f"k = {k}: {k + 1} rows per user need B <= {max_users(k)}, got {B}")
    return B


def users_per_pair_max(k: int) -> int:
    """Users per QSA pair: ``(k + 1)`` lanes each in the pair's 16 lanes: 8 | 5 | 4."""
    return LANES_PER_PAIR // (check_k(k) + 1)


def compact_lane(B: int, u: int, j: int) -> int:
    """Compact carrier lane of row ``j`` of user ``u``."""
    return j * B + u


# ---- QSA lanes (user, row) ------------------------------------------------------------------------------------------------------------
def users_of_pair(pair: int, B: int, h: int) -> list[int]:
    return list(range(pair * h, min((pair + 1) * h, B)))


def lane_row(k: int, pair: int, user_in_pair: int, j: int, canonical: bool = False) -> int:
    """Tile row of (user ``user_in_pair`` of the pair, row ``j``) in the lanes layout (``rows_per_user = k + 1``)."""
    g = check_k(k) + 1
    return g * user_in_pair + j if canonical else LANES_PER_PAIR * pair + g * user_in_pair + j


def lane_perm_matrix(k: int, B: int, h: int, pair: int, canonical: bool = False) -> torch.Tensor:
    """0/1 [32, 32]: ``(P @ x)[lane row] = x[compact row]``; every other row zero."""
    g = check_k(k) + 1
    if g * h > LANES_PER_PAIR:
        raise ValueError(f"k = {k}: {h} users per pair need {g * h} lanes > {LANES_PER_PAIR}")
    P = torch.zeros(ROWS, ROWS)
    for i, u in enumerate(users_of_pair(pair, B, h)):
        for j in range(g):
            P[lane_row(k, pair, i, j, canonical), compact_lane(B, u, j)] = 1
    return P


def lane_positions(k: int, pos, B: int, h: int) -> list[int]:
    """The 32 per-lane QSA positions: user u row j at ``pos[u] + j`` on both pairs (dead lanes 0)."""
    g = check_k(k) + 1
    lp = [0] * ROWS
    for pair in (0, 1):
        for i, u in enumerate(users_of_pair(pair, B, h)):
            for j in range(g):
                lp[lane_row(k, pair, i, j)] = int(pos[u]) + j
    return lp


# ---- row shifts --------------------------------------------------------------------------------------------------------------------------
def shift_matrices(k: int, B: int) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """``(ups, downs, keep)``: ``ups[j-1] @ x`` moves rows ``jB .. jB + B - 1`` to ``0 .. B - 1`` (rest zero), ``downs[j-1] @ x`` the reverse (all other rows zero), ``keep`` [32, 1] = 1 on rows < B."""
    check_users(k, B)
    ups, downs = [], []
    for j in range(1, k + 1):
        up, dn = torch.zeros(ROWS, ROWS), torch.zeros(ROWS, ROWS)
        for i in range(B):
            up[i, j * B + i] = 1
            dn[j * B + i, i] = 1
        ups.append(up)
        downs.append(dn)
    keep = torch.zeros(ROWS, 1)
    keep[:B] = 1
    return ups, downs, keep


# ---- the verdict ---------------------------------------------------------------------------------------------------------------------------
def accepted(y: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``y`` [B, k + 1] main tokens, ``d`` [B, k] drafts -> accepted drafts per user ``a`` [B] in 0..k (leading run of ``y[:, j - 1] == d[:, j - 1]``)."""
    y, d = np.asarray(y), np.asarray(d)
    eq = y[:, : d.shape[1]] == d  # eq[:, j-1]: draft j accepted given the earlier ones
    return np.cumprod(eq, axis=1).sum(axis=1).astype(np.int64)


def verdict(y: np.ndarray, d: np.ndarray, cand: np.ndarray):
    """One round's outcome per user.

    ``y`` [B, k+1], ``d`` [B, k] (the drafts of the round), ``cand`` [B, k+1, k]: the draft chain's candidate drafts of row ``j`` (the k drafts that follow if exactly ``j`` drafts are accepted).
    Returns ``(a [B], adv [B], emitted [list of B lists], x_next [B], d_next [B, k])``.
    """
    y, d, cand = np.asarray(y), np.asarray(d), np.asarray(cand)
    a = accepted(y, d)
    adv = a + 1
    idx = np.arange(y.shape[0])
    emitted = [[int(t) for t in y[u, : a[u] + 1]] for u in idx]
    return a, adv, emitted, y[idx, a], cand[idx, a]


# ---- GDN: roles, snapshots, the interim in-place where-chain --------------------------------------------------------------------------------
def roles(k: int) -> list[str]:
    """``[A, B, C, W1 .. W(k+1)]``."""
    return ["A", "B", "C"] + [f"W{j}" for j in range(1, check_k(k) + 2)]


def step_reads(k: int, j: int) -> tuple[list[str], str]:
    """Role names step ``j`` (0 .. k) reads (oldest first) and writes."""
    seq = roles(k)
    return seq[j : j + 3], seq[j + 3]


def ring_after(k: int, adv) -> tuple[list[str], list[str], list[str]]:
    """Per lane: the roles that become (A, B, C) after advancing ``adv`` (1 .. k + 1)."""
    seq = roles(k)
    return [seq[a] for a in adv], [seq[a + 1] for a in adv], [seq[a + 2] for a in adv]


def chain_masks(k: int, adv: np.ndarray) -> dict:
    """The 0/1 per-lane masks the where-chain uses, derived from the advance index: ``ge[m]`` = (adv >= m) for m = 2 .. k + 1 (ring), ``eq[m]`` = (adv == m) for m = 1 .. k (state)."""
    adv = np.asarray(adv)
    return {
        "ge": {m: (adv >= m).astype(np.float32) for m in range(2, k + 2)},
        "eq": {m: (adv == m).astype(np.float32) for m in range(1, k + 1)},
    }


def chain_ring(k: int, seq: dict, adv: np.ndarray) -> dict:
    """The in-place ring update the device runs, on ``seq`` = {role: [B, W] array}: A' first, then B', then C' (each reads only roles not yet overwritten):

        A' = B; A' = ge2 ? C : A'; ... A' = ge(k+1) ? W_{k-1} : A'     (a copy + k wheres)
        B' = C; B' = ge2 ? W1 : B'; ...                                  (reads C, W1.. : C still old)
        C' = W1; C' = ge2 ? W2 : C'; ...

    Returns the new dict (the input is not modified)."""
    m = chain_masks(k, adv)["ge"]
    s = {r: np.array(v, copy=True) for r, v in seq.items()}
    names = roles(k)  # A B C W1 W2 ...
    for dst, base in (("A", 1), ("B", 2), ("C", 3)):  # dst' = seq[base] for adv 1; adv >= m -> seq[base + m - 1]
        s[dst] = np.array(s[names[base]], copy=True)
        for mm in range(2, k + 2):
            sel = m[mm][:, None] > 0
            s[dst] = np.where(sel, s[names[base + mm - 1]], s[dst])
    return s


def chain_state(k: int, snaps: list, state: np.ndarray, adv: np.ndarray) -> np.ndarray:
    """``state'`` = the snapshot ``S_adv``: ``snaps`` = [S1 .. Sk] ([B, ...] arrays), ``state`` = S_{k+1}.  In place: ``state = eq_m ? S_m : state`` for m = 1 .. k."""
    eq = chain_masks(k, adv)["eq"]
    s = np.array(state, copy=True)
    for mm in range(1, k + 1):
        sel = eq[mm].reshape((-1,) + (1,) * (s.ndim - 1)) > 0
        s = np.where(sel, snaps[mm - 1], s)
    return s


# ---- PLE ---------------------------------------------------------------------------------------------------------------------------------------
def ple_tap_plan(k: int, pos) -> list[list[tuple]]:
    """Per call ``c`` (0 .. k), per tap ``i`` (0 .. 2): ``("ring", slots)`` with ``slots[u] = (pos[u] + c + 3 i) % 9`` or ``("stash", c - 3)`` when the tap reads a row of the same round
    (position ``p + c + 3 i - 9 >= p``: only c = 3, i = 2 -> the stash of row 0)."""
    pos = np.asarray(pos, dtype=np.int64)
    plan = []
    for c in range(check_k(k) + 1):
        taps = []
        for i in range(3):
            back = 9 - DIL * i  # the tap reads position p + c - back
            taps.append(("stash", c - back) if c - back >= 0 else ("ring", (pos + c + DIL * i) % SLOTS))
        plan.append(taps)
    return plan


def ple_write_slots(k: int, pos, adv) -> list[np.ndarray]:
    """Per row ``c`` (0 .. k): the slot ``(pos + c) % 9`` the commit writes, -1 where the row is not committed (``adv < c + 1``)."""
    pos, adv = np.asarray(pos, dtype=np.int64), np.asarray(adv, dtype=np.int64)
    return [np.where(adv >= c + 1, (pos + c) % SLOTS, -1) for c in range(check_k(k) + 1)]


def onehot(slots) -> np.ndarray:
    """[9, 1, 32, 1]: one-hot of ``slots[lane]`` (negative / None = no slot)."""
    s = np.array([-1 if x is None else int(x) for x in slots], dtype=np.int64)
    m = np.zeros((SLOTS, 1, ROWS, 1), dtype=np.float32)
    lanes = np.flatnonzero(s >= 0)
    m[s[lanes] % SLOTS, 0, lanes, 0] = 1
    return m


# ---- sizes -------------------------------------------------------------------------------------------------------------------------------------
def dead_rows(k: int, B: int) -> int:
    """Dead carrier rows ``(k + 1) B .. 31`` (the WP5 lever fills them from row 0)."""
    return ROWS - (check_k(k) + 1) * check_users(k, B)
