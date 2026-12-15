# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-D (D-713): QSA with W query rows per user (Dflash2 wide round).  Pure python / numpy (NO ttnn import: file-loadable in CPU tests).

What this module is: the host reference of what the QSA decode chain must do for ``rows_per_user`` (rpu) = W = 5..8 lanes of one user in ONE round, the hazard that the
existing 4-slot index ring has beyond rpu 2, the fix (``RING_POS``: position-keyed ring snapshots + lane-parallel index program, kernel flag ``QWEN4_QSA_INDEX_K2``), the page /
reservation arithmetic of a W-row round, the one-upload layout of the per-lane vectors, and the per-row cost / depth model behind the G-D1 / G-D2 gates.

1. INDEX-RING HAZARD (found while freezing K-D; applies to the shipped rpu 3 / 4 path, ``QWEN4_QSA_ROWS34``, too).  The index key ring holds the raw keys of the OPEN block: 4 slots, slot = position & 3.
   A wide round runs ``W`` lanes of a user in position order and the lane at position p + j overwrites slot (p + j) & 3.  Rows j >= adv are rejected (their tokens are wrong drafts) but have
   already written the ring.  A garbage key at position q + 4 lands in the slot of the TRUE key at q; if q is still in the open block of the next anchor p' = p + adv, the next round pools a
   ring with a wrong key at block completion and writes a wrong compressed index row (the block's top-k score is then wrong for the rest of the request: the target is no longer the
   greedy target the verdict assumes).  rpu <= 2 never aliases (lane j + 1 only overwrites a key whose block is already compressed).  ``hazard_cases`` enumerates it: first failing case
   rpu 3, p % 4 == 2, adv = 1.
2. FIX (K2, ``RING_POS``): (a) the ring gets 16 snapshot GROUPS per user, group = position & 15, and a lane at position P writes the ring state AFTER its own key into group P & 15; the round
   reads the committed ring from group (P_first - 1) & 15 (P_first = position of the user's first lane: the kernel already holds the position vector), so rejected rows write groups nobody reads
   (rows j < W <= 8 write W distinct groups, none equal to the read group: ``race_free``) and the commit costs NOTHING (no rollback op, no ADV input to the QSA); (b) each lane gets its OWN core pair
   (the program shape of the plain 16-lane decode, count 1 per core): the lane patches its raw key AND the raw keys of the earlier lanes of its user into the group it read, so the
   lanes run in parallel with no ring read-modify-write race; (c) a lane writes the compressed cache row only if P & 3 == 3 (a block completion; the partial rows of the open block are
   never read: the scorer masks every column >= the lane's complete blocks), so two lanes of one block never race on one row.  Program count is 1 for every W; time is flat in W.
3. Tables: K2 needs NO new per-round table (positions are in ``it_pos``, tile ids in ``it_tile``).  The lane tables of a W-row round are the same ~11 per-pair tensors as for rpu 2 (32 lane rows, W-independent).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I

RATIO = 4  # tokens per compressed index block
RING_SLOTS = 4  # raw keys of the open block (slot = position & 3)
RING_GROUPS = 16  # K2 snapshot groups per user (group = position & 15); >= W + 1 distinct groups per round
MAX_W = I.MAX_W  # 8
LANES_PER_PAIR = I.LANES_PER_PAIR  # 16
TILE = 32

ENV_ROWS8 = "QWEN4_QSA_ROWS8"  # default OFF: rows_per_user up to 8 (needs the K2 index program for rpu > 4, see ``ring_pos_required``)
ENV_K2 = "QWEN4_QSA_INDEX_K2"  # default OFF: the lane-parallel position-keyed index program (RING_POS)


# ---------------------------------------------------------------------------------------------------------------------------- flags / geometry
def rows_cap(env=None) -> int:
    """Largest ``rows_per_user`` the env allows (default 2; ``QWEN4_QSA_ROWS34`` 4; ``QWEN4_QSA_ROWS8`` or ``QWEN4_WIDE`` 8)."""
    e = os.environ if env is None else env
    if e.get(ENV_ROWS8, "0") == "1":
        return MAX_W
    if I.wide_from_env(e) is not None:
        return MAX_W
    return 4 if e.get("QWEN4_QSA_ROWS34", "0") == "1" else 2


def k2_on(env=None) -> bool:
    e = os.environ if env is None else env
    return e.get(ENV_K2, "0") == "1" or (e.get(ENV_ROWS8, "0") == "1" and e.get(ENV_K2) != "0")


def ring_pos_required(rpu: int) -> bool:
    """rpu >= 5 can never run on the 4-slot ring (a round's rows alias their own block's slots even before any rejection): K2 is mandatory there."""
    return rpu > RING_SLOTS


def check_rows(rpu: int, users_per_pair: int, cap: int | None = None, k2: bool | None = None) -> None:
    """``qsa_flag.check_rows_per_user`` for the wide cap: rpu in 1..cap, lanes of a pair <= 16, rpu > 4 only with K2."""
    cap = rows_cap() if cap is None else cap
    k2 = k2_on() if k2 is None else k2
    if rpu not in range(1, cap + 1) or users_per_pair * rpu > LANES_PER_PAIR:
        raise ValueError(
            f"rows_per_user 1..{cap} with at most {LANES_PER_PAIR} lanes per pair, got {rpu} x {users_per_pair}"
        )
    if ring_pos_required(rpu) and not k2:
        raise ValueError(f"rows_per_user {rpu} > {RING_SLOTS} needs the K2 index program ({ENV_K2}=1)")


def lanes_of_user(cfg: I.Cfg, pair: int, i: int) -> list[int]:
    """Tile rows of the W lanes of user ``i`` of ``pair`` (the canonical 1x4-mesh layout, = ``QsaShard.lane_row(..., canonical=False)`` at B x W = 16 per pair)."""
    return [I.lane_row(cfg, pair, i, j) for j in range(cfg.W)]


def user_first_lane(cfg: I.Cfg, pair: int, i: int) -> int:
    return I.lane_row(cfg, pair, i, 0)


# ---------------------------------------------------------------------------------------------------------------------------- index-state model
@dataclass(frozen=True)
class Key:
    """Abstract raw index key: the token ``tok`` embedded at position ``pos`` (a wrong draft has a token that differs from the true stream)."""

    pos: int
    tok: int


class IndexState:
    """One user, one QSA layer: raw-key ring, compressed rows, KV rows, K2 snapshot groups."""

    def __init__(self):
        self.ring: list = [None] * RING_SLOTS
        self.comp: dict = (
            {}
        )  # block -> tuple of the 4 ring slots when the row was written (legacy: every lane writes; K2: block completions only)
        self.kv: dict = {}  # position -> (tok, pos)
        self.groups: list = [[None] * RING_SLOTS for _ in range(RING_GROUPS)]

    def step(self, pos: int, tok: int) -> None:
        """One single-row decode step (the oracle, and what K0 / K1 do per lane in position order)."""
        self.kv[pos] = (tok, pos)
        self.ring[pos % RING_SLOTS] = Key(pos, tok)
        self.comp[pos // RATIO] = tuple(self.ring)
        self.groups[pos % RING_GROUPS] = list(self.ring)  # K2 seeding: the ring after position ``pos``

    def view(self, P: int) -> tuple:
        """What the lane at position P attends: the compressed rows of its complete blocks + the KV rows of its open block (``selection``: top-k of those rows is a function of exactly these)."""
        cb = (P + 1) // RATIO
        return tuple(self.comp.get(b) for b in range(cb)), tuple(self.kv.get(q) for q in range(RATIO * cb, P + 1))


def round_legacy(st: IndexState, p: int, toks) -> list:
    """K0 (one program per row) / K1 (one program, lanes in order): lane j patches the shared ring in place after lane j - 1; every lane writes its compressed row (the partial ones too).
    Views are taken after the whole index pass (the selection runs after every index program)."""
    for j, t in enumerate(toks):
        st.step(p + j, t)
    return [st.view(p + j) for j in range(len(toks))]


def round_k2(st: IndexState, p: int, toks, groups: int = RING_GROUPS) -> list:
    """K2: every lane reads the committed ring from group (p - 1) mod groups, patches the keys of lanes 0..j, writes group (p + j) mod groups, and writes its compressed row iff P & 3 == 3.
    All lane reads happen before any lane write (the groups are distinct: see ``race_free``)."""
    base = st.groups[(p - 1) % groups]
    snaps = []
    for j in range(len(toks)):
        s = list(base)
        for i in range(j + 1):
            s[(p + i) % RING_SLOTS] = Key(p + i, toks[i])
        snaps.append(s)
    for j, t in enumerate(toks):
        P = p + j
        st.kv[P] = (t, P)
        st.groups[P % groups] = snaps[j]
        if P % RATIO == RATIO - 1:
            st.comp[P // RATIO] = tuple(snaps[j])
    return [st.view(p + j) for j in range(len(toks))]


def race_free(W: int, groups: int = RING_GROUPS) -> bool:
    """The W lane writes (groups (p + j) mod ``groups``) and the one committed read (group (p - 1) mod ``groups``) are pairwise distinct for every p: W + 1 <= groups."""
    return W + 1 <= groups


def run_trace(
    mode: str,
    W: int,
    rounds: int,
    seed: int = 0,
    n0: int | None = None,
    adv_bias: float = 0.4,
    groups: int = RING_GROUPS,
) -> list:
    """Random rounds of a single user against the sequential oracle; returns the violations [(round, lane, what)] (empty = the wide index state / views equal W sequential single-row calls).
    ``mode`` legacy | k2.  Per round: adv in 1..W (adv = 1 with probability ``adv_bias``), rows j < adv carry the true tokens, rows >= adv wrong drafts.
    """
    rng = np.random.default_rng(seed)
    total = (n0 or 0) + rounds * W + W + 8
    truth = rng.integers(1000, 10**6, size=total + 64).tolist()
    p = int(rng.integers(0, 40)) if n0 is None else n0
    ref, st = IndexState(), IndexState()
    for q in range(p):
        ref.step(q, truth[q])
        st.step(q, truth[q])
    bad = []
    for r in range(rounds):
        adv = 1 if rng.random() < adv_bias else int(rng.integers(1, W + 1))
        toks = [truth[p + j] if j < adv else -(1 + 7 * r + j) for j in range(W)]
        views = (round_legacy if mode == "legacy" else (lambda s, a, b: round_k2(s, a, b, groups)))(st, p, toks)
        for j in range(adv):  # sequential oracle: step the TRUE tokens, compare the view of lane j
            ref.step(p + j, truth[p + j])
            if views[j] != ref.view(p + j):
                bad.append((r, j, f"view of position {p + j} differs (p {p} adv {adv} W {W})"))
        p += adv
    return bad


def hazard_cases(W: int, mode: str = "legacy", rounds: int = 40, seeds: int = 40) -> list:
    """Failing (seed, round, lane, text) of ``run_trace`` over ``seeds`` seeds: the proof that the 4-slot ring corrupts the compressed rows for W >= 3 and that K2 does not."""
    out = []
    for s in range(seeds):
        out += [(s,) + b for b in run_trace(mode, W, rounds, seed=s)]
    return out


# ---------------------------------------------------------------------------------------------------------------------------- numeric twin of the index pass (the sim / chip rung's expected values)
def _canon(row: np.ndarray) -> np.ndarray:
    return np.where(row == 0, np.float32(0.0), row)  # -0.0 -> +0.0 (the SFPU one-hot select rule of the ring patch)


def index_pass_legacy(ring0: np.ndarray, raw: np.ndarray, P) -> tuple:
    """K1 numeric reference: ring0 [4, D] f32 (the committed ring), raw [W, D] (the lanes' raw keys, lane order), P [W] positions.  Returns (pooled [W, D] = 0.25 * column sum of the ring after
    lane j's patch, ring_after [W, 4, D])."""
    ring = ring0.astype(np.float32).copy()
    pooled, after = [], []
    for j in range(len(P)):
        ring[int(P[j]) % RING_SLOTS] = _canon(raw[j].astype(np.float32))
        pooled.append(np.float32(0.25) * ring.sum(axis=0, dtype=np.float32))
        after.append(ring.copy())
    return np.stack(pooled), np.stack(after)


def index_pass_k2(groups: np.ndarray, user_first_pos: int, raw: np.ndarray, P) -> tuple:
    """K2 numeric reference (what each lane core computes on its own): ``groups`` [16, 4, D] f32 (the user's snapshot groups), read group (P_first - 1) & 15, patch lanes 0..j in order, snapshot
    written to group P_j & 15.  Returns (pooled [W, D], snapshots [W, 4, D], written group ids [W]); bit-equal to ``index_pass_legacy`` by construction (same patch order).
    """
    base = groups[(user_first_pos - 1) % RING_GROUPS].astype(np.float32)
    pooled, snaps = [], []
    for j in range(len(P)):
        s = base.copy()
        for i in range(j + 1):
            s[int(P[i]) % RING_SLOTS] = _canon(raw[i].astype(np.float32))
        pooled.append(np.float32(0.25) * s.sum(axis=0, dtype=np.float32))
        snaps.append(s)
    return np.stack(pooled), np.stack(snaps), np.array([int(q) % RING_GROUPS for q in P])


def cache_write_lanes(P) -> list:
    """Lanes of a round that write a compressed row under K2: block completions (P & 3 == 3)."""
    return [j for j, q in enumerate(P) if int(q) % RATIO == RATIO - 1]


# ---------------------------------------------------------------------------------------------------------------------------- pages / reservation of a W-row round
def extra_rows(W: int) -> int:
    """Rows past a request's last token a W-row round may write (``paged_kv.EXTRA`` = 2 holds for W <= 3): the round at the last position n - 1 writes positions n - 1 .. n + W - 2; one more is kept (conservative)."""
    return max(2, int(W))


def positions_written(pos, W: int) -> np.ndarray:
    """[B, W] positions a round writes (KV rows, ring groups, compressed rows): pos[u] + j."""
    return np.asarray(pos, dtype=np.int64)[:, None] + np.arange(W)[None, :]


def page_coverage_violation(mapped_pages, pos, W: int, live=None) -> str | None:
    """None if every live user has pages mapped through position pos + W - 1 (``PagedRows.rows`` is strict: an unmapped page raises at feed time); else the message."""
    pos = np.asarray(pos, dtype=np.int64)
    live = np.ones(pos.shape, bool) if live is None else np.asarray(live, bool)
    need = (pos + W - 1) // 128 + 1
    for u in np.flatnonzero(live):
        if need[u] > int(mapped_pages[u]):
            return f"user {u}: positions up to {int(pos[u]) + W - 1} need {int(need[u])} pages, {int(mapped_pages[u])} mapped (reserve n_tokens + extra_rows({W}))"
    return None


def page_segments(p: int, W: int, page: int = 128) -> list:
    """[(j0, n, page_index)] pieces of the W rows of a lane group split at the 128-token page edges (a round of 8 rows crosses at most one edge)."""
    out, j = [], 0
    while j < W:
        n = min(page - (p + j) % page, W - j)
        out.append((j, n, (p + j) // page))
        j += n
    return out


# ---------------------------------------------------------------------------------------------------------------------------- one-upload layout of the per-lane vectors
PACK_NAMES = (
    "it_pos",
    "mt_row",
    "it_tile",
    "valid_rows",
)  # u32 [32] lane vectors; 4 spare rows (ring flags etc.) keep the tensor [8, 32]
PACK_ROWS = 8


def pack_lane_vectors(vecs: dict) -> np.ndarray:
    """uint32 [PACK_ROWS, 32]: row k = vector ``PACK_NAMES[k]`` (one 128 B page each, the page a kernel's ``read_positions_u32`` reads), rows 4..7 zero.  ONE host buffer / ONE H2D per device for the
    lane vectors that today are 4 separate from_torch + copy_host_to_device_tensor calls (the page offset is a runtime arg of the consuming kernels: see D-713).
    """
    out = np.zeros((PACK_ROWS, TILE), dtype=np.uint32)
    for k, name in enumerate(PACK_NAMES):
        v = np.asarray(vecs[name]).reshape(-1)
        if v.size != TILE:
            raise ValueError(f"{name}: {v.size} entries, expected {TILE}")
        out[k] = v.astype(np.uint32)
    return out


def unpack_lane_vectors(buf: np.ndarray) -> dict:
    buf = np.asarray(buf)
    if buf.shape != (PACK_ROWS, TILE):
        raise ValueError(f"packed lane vectors must be [{PACK_ROWS}, {TILE}], got {buf.shape}")
    return {name: buf[k].copy() for k, name in enumerate(PACK_NAMES)}


# ---------------------------------------------------------------------------------------------------------------------------- cost model (us per QSA layer; 10 layers per round at B = 4)
# anchors: E2 probe, b2-qsa RESULT.md (layer 3, 8K context, FAST set, trace replay, us per layer, chip 0, K0 index programs): chain at 4 / 8 / 16 live lanes of one pair
CHAIN_US = {4: 241.05, 8: 243.94, 16: 268.46}  # rpu 2: B = 4 balanced (2 users x 2 lanes), 4 x 2, 8 x 2 on one pair
K0_PROG_US = 13.2  # one extra K0 index program (probe: 16 lanes with the row-1 program skipped 255.29 vs 268.46) [M]
K1_X_US = 5.5  # K1: the extra time of each further lane in the pair's single program [P, D-237: 14.4 + 13.6 -> 19.9 us at rpu 2]
K2_X_US = 1.0  # K2: lanes run on their own core pairs (the plain 16-lane index program is 15.1 us vs 14.9 at 4 lanes, E2 table) + the reader patch of up to 7 earlier keys (4 tiles x 32 elements each, ~2 us worst lane at W = 8) [E]
SCORE_LANE_US = 1.0  # S1 paged scorer per extra lane-step at 8K (0.5 MB of index keys per lane, ~17 us for 16 lanes of one pair, shared across DRAM banks) [E]
LAYERS = 10  # QSA layers of the target (the MTP head layer is not run by Dflash2)


def chain_us(lanes: int) -> float:
    """rpu-2 chain per QSA layer at ``lanes`` live lanes of a pair (piecewise linear through the three measured points; 2 lanes ~ 4 lanes: the chain is flat below 4)."""
    xs = sorted(CHAIN_US)
    if lanes <= xs[0]:
        return CHAIN_US[xs[0]]
    for a, b in zip(xs, xs[1:]):
        if lanes <= b:
            return CHAIN_US[a] + (CHAIN_US[b] - CHAIN_US[a]) * (lanes - a) / (b - a)
    return CHAIN_US[xs[-1]]


def index_extra_us(W: int, mode: str) -> float:
    """Index-pass time beyond today's two rows (rpu 2), per layer."""
    n = W - 2
    return n * {"k0": K0_PROG_US, "k1": K1_X_US, "k2": K2_X_US}[mode]


def layer_us(W: int, mode: str, users_per_pair: int = 2, paged_score: bool = True) -> float:
    """QSA layer time at W rows per user, ``users_per_pair`` users (B = 4: 2), 8K context: the rpu-2 chain at the same lane count + the index-pass extra + the per-lane score extra."""
    return (
        chain_us(W * users_per_pair) + index_extra_us(W, mode) + (W - 2) * SCORE_LANE_US * (1.0 if paged_score else 0.0)
    )


def per_row_ms(W: int, mode: str, users_per_pair: int = 2, paged_score: bool = True) -> float:
    """Marginal QSA ms per extra row-step (one more W) averaged over W - 2 steps at 8K, 10 layers: the c_QSA of the plan."""
    return (
        (layer_us(W, mode, users_per_pair, paged_score) - layer_us(2, mode, users_per_pair, paged_score))
        * LAYERS
        / (W - 2)
        / 1000.0
    )


# depth: D-682 / D-629 / D-680 (S1.v2 scorer + TK2 are linear in each live lane's context; the round is the slowest CHIP, a chip serves the users of one pair): the depth term is ~4.8 us per K tokens of the
# per-chip SUMMED live context at 2 rows per user [M: B = 4 1M mix 4.9 ms over a 1.03 M-token chip sum = 4.8; B = 8 1M mix 6.2 ms over 1.14 M = 5.4; B = 8 uniform 128K 2.2 ms over 0.51 M = 4.3]
# = 2.4 us per K tokens per lane-row.  Split [E]: the index-key stream is 64 KB per K tokens per layer per lane = 0.64 MB per round = ~1.4 us per K tokens per lane at ~450 GB/s; the other ~1.0 us per K
# tokens per lane is TK2 / selection (compute, per lane, no sharing: every row has its own scores).  G-D2 measures the two parts separately (per-op profile at 128K / 1M, rpu 2 vs rpu 8).
DEPTH_US_PER_KTOK_LANE = 2.4
DEPTH_SCORE_FRAC = 1.4 / 2.4  # share of the per-lane depth cost that is the index-key stream (bytes) [E]


def depth_ms(W: int, ktok_chip: float, shared_scorer: bool = False) -> float:
    """Depth term of a round (ms) for a chip whose live users sum to ``ktok_chip`` K tokens of context: W lanes per user, each scored over its own keys (today's S1.v2 scorer: m = W) or with the
    key stream shared by the W lanes of a user (a multi-row scorer: the stream is read once, TK2 stays per lane)."""
    per = DEPTH_US_PER_KTOK_LANE
    score, rest = per * DEPTH_SCORE_FRAC, per * (1 - DEPTH_SCORE_FRAC)
    lane_us = (score + rest * W) if shared_scorer else (score + rest) * W
    return lane_us * ktok_chip / 1000.0


def depth_row_slope_ms(ktok_chip: float, shared_scorer: bool = False) -> float:
    """Marginal depth ms of ONE more row per user (all users of the chip): the per-lane part only with a shared scorer, the whole per-lane cost without."""
    per = DEPTH_US_PER_KTOK_LANE * ((1 - DEPTH_SCORE_FRAC) if shared_scorer else 1.0)
    return per * ktok_chip / 1000.0


def depth_m(W: int, shared_scorer: bool = False) -> float:
    """m = depth term at W rows / depth term at today's 2 rows."""
    return depth_ms(W, 1.0, shared_scorer) / depth_ms(2, 1.0, False)
