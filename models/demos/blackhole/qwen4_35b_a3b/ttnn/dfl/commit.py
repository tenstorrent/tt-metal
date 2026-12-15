# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dflash2 commit (track K-B1, D-718): the host side of I2 "verdict + commit" for ``W <= 8`` rows per user.  Pure python + numpy (imports ``iface`` only): the table words the device commit program
(``ttnn/fused/gdn_commit/wide.py``) reads, the per-lane commit plan (conv ring roles, state source, PLE write slots / one-hots, next positions), the byte / time cost model and a host oracle that checks the
whole commit against the SEQUENTIAL ground truth (advance the lane ``adv`` single rows from the start of the round).

Contract (``adv`` = the plugin's ``accepted_counts`` = ``a + 1`` in 1..W on a live lane, 0 on an idle / absent lane):

* table lane word ``l`` = ``adv`` (uint32; 0 = IDLE lane: its state is not touched, its ring takes the plain shift of adv 1 and its content is garbage nobody reads; words are clamped to W by the kernel).  K-A's V2
  prologue replay reads the SAME word.
* conv ring: roles ``seq = [A, B, C, W1 .. W_W]`` (W + 3 pages, ``iface.roles``), new history ``(seq[adv], seq[adv + 1], seq[adv + 2])`` (``iface.ring_after``); ``adv = 1`` moves nothing but the page shift.
* state, mode ``SNAPSHOT`` (V1): ``adv < W`` copies snapshot ``S_adv`` (``iface.snapshot_index``) into the state, ``adv == W`` keeps the live ``S_W``.  Mode ``PENDING`` (V2): the commit program moves NO state: the next
  round's GDN prologue replays the first ``adv`` pending records ``(k_j, u_j, g_j)`` onto ``S_0`` (``replay_records``) while it loads the state.
* PLE 9-slot ring: row ``c`` is written to slot ``(p + c) % 9`` iff ``adv >= c + 1`` (``ple_commit``).  QSA / KV: the next anchor position is ``p + adv`` (``next_positions``); rows ``>= adv`` leave garbage KV above it
  that the next round overwrites: no rollback.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import iface as I

SNAPSHOT, PENDING = "snapshot", "pending"
MODES = (SNAPSHOT, PENDING)
LANE_WORDS = 32  # one tile of lanes (users)
LAYER_WORDS = 4  # per layer: ring stack base address, snapshot slab base address, state address, one unused word (base + stride: O(1) words per layer, independent of W)
W_RING, W_SNAP, W_STATE = 0, 1, 2
RING_ROLE_PAGES = (
    64  # tile pages of one role tile row (QKV_WIDTH 2048 / 32): the role stride of the stacked ring in page ids
)
ITEM_BYTES = I.GDN_STATE_BYTES  # one (lane, head) state item, 64 KB
PAGE_BYTES_BF16 = 2048
DRAM_BW = 400e9  # [E] effective bytes / s of one chip for a gather-style data-movement program (peak ~512 GB/s)


def table_words(layers: int) -> int:
    """Words of the commit table: 32 lane words + ``LAYER_WORDS`` per layer (152 at 30 layers, W-independent; the k-per-role scheme needed 19 words per layer at W = 8 = 602 > 512)."""
    return LANE_WORDS + LAYER_WORDS * int(layers)


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"commit state mode {mode!r}: expected one of {MODES}")
    return mode


def _live(cfg: I.Cfg, live):
    return np.ones(cfg.B, bool) if live is None else np.asarray(live, bool).reshape(cfg.B)


def masked_adv(cfg: I.Cfg, adv, live=None, dev_adv=None) -> np.ndarray:
    """``adv`` [B] int64 with idle lanes forced to 0; live lanes validated in 1..W (and equal to ``dev_adv`` when the device has its own: ``iface.AdvMismatch``)."""
    live = _live(cfg, live)
    c = I.check_accepted_counts(cfg, adv, dev_adv, live)
    return np.where(live, c, 0).astype(np.int64)


def adv_words(cfg: I.Cfg, adv, live=None, dev_adv=None) -> np.ndarray:
    """The 32 lane words of the table (uint32): ``adv`` on live lanes, 0 on idle lanes and padding lanes."""
    w = np.zeros(LANE_WORDS, np.uint32)
    w[: cfg.B] = masked_adv(cfg, adv, live, dev_adv).astype(np.uint32)
    return w


def kernel_adv(word: int, W: int) -> int:
    """What the kernel does with a lane word: ``min(word, W)`` (a garbage word can only select the full accept, never an out-of-range role or snapshot)."""
    return min(int(word), int(W))


# ---- per-lane actions -----------------------------------------------------------------------------------------------------------------
def state_action(W: int, adv: int, mode: str = SNAPSHOT) -> tuple[str, int]:
    """What happens to the recurrent state of a lane: ``("none", 0)`` idle; ``("snap", adv)`` copy ``S_adv`` in; ``("live", W)`` ``S_W`` already is the state; ``("replay", adv)`` (PENDING) the next prologue replays ``adv`` records."""
    adv = int(adv)
    check_mode(mode)
    if adv == 0:
        return ("none", 0)
    if not 1 <= adv <= W:
        raise ValueError(f"adv {adv} outside 0..{W}")
    if mode == PENDING:
        return ("replay", adv)
    return ("snap", adv) if adv < W else ("live", W)


def snapshot_units(cfg: I.Cfg, lane: int, adv: int) -> list[int]:
    """The 8 snapshot unit indices (head 0..7) a SNAPSHOT commit of ``(lane, adv)`` reads (``adv < W``), in units of 64 KB from the layer's slab base; tile page = unit * 16."""
    return [I.snapshot_index(cfg.W, cfg.B, lane, adv, h) for h in range(I.GDN_HEADS_PER_CHIP)]


def ple_commit(cfg: I.Cfg, pos, adv) -> list[np.ndarray]:
    """Per row ``c`` the PLE slot ``(p + c) % 9`` to write per lane, -1 where the row is not committed (``adv`` 0 = idle lanes commit nothing)."""
    return I.ple_write_slots(cfg.W, pos, adv)


def ple_masks(cfg: I.Cfg, pos, adv) -> list[np.ndarray]:
    """Per row ``c`` the [9, 1, 32, 1] float32 one-hot the device ``ple_write`` consumes (lane = user tile row; lanes >= B and uncommitted rows are all zero)."""
    out = []
    for slots in ple_commit(cfg, pos, adv):
        full = np.full(I.TILE_ROWS, -1, np.int64)
        full[: cfg.B] = slots
        out.append(I.ple_onehot(full))
    return out


def ple_tap_masks(cfg: I.Cfg, pos) -> list[list[tuple]]:
    """Per row ``c`` and tap ``i`` (0 .. 2) the read the PLE n-gram tap makes: ``("ring", one-hot [9, 1, 32, 1])`` of the slot ``(p + c + 3 i) % 9`` per lane (position ``p + c - 9 + 3 i`` of the committed ring), or
    ``("stash", row)`` when that position is row ``row`` of the SAME round (``iface.ple_tap_plan``: rows 3 .. 7 at W = 8, rows 6 and 7 twice): the host / device reads the round's own PLE row instead of the ring.
    """
    out = []
    for row_taps in I.ple_tap_plan(cfg.W, pos):
        taps = []
        for kind, v in row_taps:
            if kind == "ring":
                full = np.full(I.TILE_ROWS, -1, np.int64)
                full[: cfg.B] = v
                taps.append(("ring", I.ple_onehot(full)))
            else:
                taps.append(("stash", int(v)))
        out.append(taps)
    return out


def next_positions(cfg: I.Cfg, pos, adv) -> np.ndarray:
    """Next anchor position per user: ``p + adv`` (live), unchanged (idle)."""
    return np.asarray(pos, np.int64) + np.asarray(adv, np.int64)


@dataclass(frozen=True)
class CommitPlan:
    cfg: I.Cfg
    mode: str
    adv: np.ndarray  # [B], 0 = idle
    words: np.ndarray  # uint32 [32] table lane words
    ring_roles: list  # per lane: the roles that become (A, B, C), or None (idle)
    state: list  # per lane: ``state_action``
    ple_slots: list  # W arrays [B] (slot or -1)
    ple_masks: list  # W one-hots [9, 1, 32, 1]
    pos_next: np.ndarray  # [B]
    lane_pos_next: list  # 32 QSA lane positions of the next round (``iface.lane_positions``)


def plan_commit(cfg: I.Cfg, pos, adv, live=None, mode: str = SNAPSHOT, dev_adv=None) -> CommitPlan:
    """The commit of one round for every lane: validated ``adv`` -> table words, ring roles, state source, PLE slots + one-hots, next positions."""
    a = masked_adv(cfg, adv, live, dev_adv)
    pos = np.asarray(pos, np.int64)
    roles = [None if x == 0 else tuple(r[0] for r in I.ring_after(cfg.W, [x])) for x in a]
    pn = next_positions(cfg, pos, a)
    return CommitPlan(
        cfg=cfg,
        mode=check_mode(mode),
        adv=a,
        words=adv_words(cfg, a, live=a > 0),
        ring_roles=roles,
        state=[state_action(cfg.W, x, mode) for x in a],
        ple_slots=ple_commit(cfg, pos, a),
        ple_masks=ple_masks(cfg, pos, a),
        pos_next=pn,
        lane_pos_next=I.lane_positions(cfg, pn),
    )


# ---- cost model ---------------------------------------------------------------------------------------------------------------------------
def cost_bytes(
    B: int, W: int, mode: str = SNAPSHOT, layers: int = I.GDN_LAYERS, lanes_with_state_copy: int | None = None
) -> dict:
    """DRAM traffic of one commit program (per chip): ring = per (layer, page) unit read ``W + 2`` role pages (B, C, W1..W_W) and write 3; state (SNAPSHOT) = 64 KB read + 64 KB write per (layer, head) of every lane with
    ``adv < W`` (``lanes_with_state_copy``, default all ``B`` = the worst case; PENDING moves none)."""
    units = layers * RING_ROLE_PAGES
    ring_r, ring_w = units * (W + 2) * PAGE_BYTES_BF16, units * 3 * PAGE_BYTES_BF16
    n = B if lanes_with_state_copy is None else lanes_with_state_copy
    st = 0 if mode == PENDING else n * I.GDN_HEADS_PER_CHIP * layers * 2 * ITEM_BYTES
    return {"ring_read": ring_r, "ring_write": ring_w, "state": st, "total": ring_r + ring_w + st}


def cost_us(B: int, W: int, mode: str = SNAPSHOT, **kw) -> float:
    """[E] microseconds at ``DRAM_BW`` (a floor: the program also pays NoC latency per unit, a few us)."""
    return cost_bytes(B, W, mode, **kw)["total"] / DRAM_BW * 1e6


def per_row_us(B: int, W: int, mode: str = SNAPSHOT) -> float:
    """[E] extra commit microseconds of the W-th row: the ring reads one more role page per unit (the state copy does not depend on W)."""
    return (cost_us(B, W, mode) - cost_us(B, W - 1, mode)) if W > 2 else 0.0


# ---- host oracle: the whole commit vs the sequential ground truth ----------------------------------------------------------------------------
def replay_records(S0, recs, adv: int):
    """V2: ``S_adv`` from ``S_0`` and the first ``adv`` pending records ``(k, u, g)`` of the round (rank-1 gated update ``S <- g S + k u^T``; K-A defines the record, this is the contract the prologue must meet)."""
    S = np.array(S0, copy=True)
    for k, u, g in recs[: int(adv)]:
        S = g * S + np.outer(k, u)
    return S


def make_round(rng: np.random.Generator, W: int, dim: int = 4):
    """Synthetic lane: history (A, B, C), state S_0, W rows of (conv row, record, PLE value), PLE ring.  Small integers: every update is exact."""
    ri = lambda *s: rng.integers(-5, 6, size=s).astype(np.int64)  # noqa: E731
    return {
        "hist": [ri(dim) for _ in range(3)],
        "S0": ri(dim, dim),
        "conv": [ri(dim) for _ in range(W)],
        "recs": [(ri(dim), ri(dim), int(rng.integers(-2, 3))) for _ in range(W)],
        "ple_vals": [int(1000 + rng.integers(0, 1000)) for _ in range(W)],
        "ple": ri(I.PLE_SLOTS) + 7777,
    }


def sequential(rnd: dict, pos: int, n: int) -> dict:
    """Ground truth: advance the lane ``n`` single rows from the start of the round (what the production path computes token by token)."""
    a, b, c = (x.copy() for x in rnd["hist"])
    S, ple = rnd["S0"].copy(), rnd["ple"].copy()
    for j in range(n):
        a, b, c = b, c, rnd["conv"][j]
        k, u, g = rnd["recs"][j]
        S = g * S + np.outer(k, u)
        ple[(pos + j) % I.PLE_SLOTS] = rnd["ple_vals"][j]
    return {"ring": (a, b, c), "S": S, "ple": ple, "pos": pos + n}


def commit_round(rnd: dict, pos: int, adv: int, W: int, mode: str = SNAPSHOT) -> dict:
    """The device commit of ONE lane applied to the products of a W-row round: ring roles (``iface.ring_after``), state source (``state_action``), PLE slots (``ple_write_slots``), next position."""
    seq = [*rnd["hist"], *rnd["conv"]]  # roles A, B, C, W1 .. W_W
    ring = tuple(
        seq[max(adv, 1) + i].copy() for i in range(3)
    )  # an idle lane (adv 0) takes the plain shift: garbage by contract
    if adv == 0:
        return {"ring": ring, "S": rnd["S0"].copy(), "ple": rnd["ple"].copy(), "pos": pos}
    Ss = [rnd["S0"]]
    for k, u, g in rnd["recs"]:  # the round's forward pass: S_1 .. S_W (S_W = the live state, the others the snapshots)
        Ss.append(g * Ss[-1] + np.outer(k, u))
    what, idx = state_action(W, adv, mode)
    S = {"snap": lambda: Ss[idx], "live": lambda: Ss[W], "replay": lambda: replay_records(rnd["S0"], rnd["recs"], idx)}[
        what
    ]().copy()
    ple = rnd["ple"].copy()
    slots = I.ple_write_slots(W, np.array([pos]), np.array([adv]))
    for c in range(W):
        if slots[c][0] >= 0:
            ple[slots[c][0]] = rnd["ple_vals"][c]
    return {"ring": ring, "S": S, "ple": ple, "pos": pos + adv}
