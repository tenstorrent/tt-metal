# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dflash2 interface contract (track K-0, FROZEN as IFACE_VERSION 1): what every track (K-A .. K-I) may assume about one wide round.  Pure python + numpy, no ttnn, no torch, no device.

One round at ``B`` users and ``W = K + 1`` rows per user (``K`` drafts), see ``INTERFACE.md`` for the prose, DFLASH2_PLAN.md section 2 for the dataflow:

  I1  row / lane layout      compact carrier row ``j * B + u`` of the 32-row tile; QSA lanes ``16 pair + W i + j``; padded rows replicate compact row 0
  I2  verdict + commit       ``adv = a + 1`` in [1, W]; conv ring roles ``A B C W1..W_W`` (W + 3 pages); PLE 9-slot ring commit rule "write row c iff adv >= c + 1"
  I3  TAPS buffer            [5, 32, 2048] bf16, tap k = the ``hc_read('attn')`` block of target layer k + 1, row order = compact verify rows
  I4  draft ring             RS = 2080 slots per (layer, lane, kv head), slot = position % RS, DLEN counter, append W rows / advance ADV, record = ring image + DLEN
  I5  GDN row kernel         snapshots S_1..S_{W-1} (dense, W - 1 slots per lane; S_W is the live state), conv roles, byte accounting
  I6  adapter contract       verify block [B, W], ``accepted_counts`` in [1, W], ``DraftOutput`` [B, K] + ``num_valid``, D2H buffer ``X' | D' | ADV | Y``, ``SpecPlan`` fields

Generalises ``ttnn/mtp_k.py`` (k = 1 | 2 | 3) to ``W <= 8``: the golden tests assert bit equality with ``mtp_k`` / ``mtp_v2`` for ``W = 2 .. 4``.  Nothing here imports the model code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

IFACE_VERSION = (
    1  # a change request (INTERFACE.md section 9) bumps this and every receipt that covers this file goes stale
)

# ---- I1: tile / width constants ---------------------------------------------------------------------------------------------------------
TILE_ROWS = 32  # one tile of carrier rows
LANES_PER_PAIR = 16  # QSA lanes per DP pair (two pairs)
PAIRS = 2
MAX_W = 8  # rows per user (anchor + 7 proposals)
MAX_K = MAX_W - 1
K_SET = (
    3,
    4,
    5,
    7,
)  # compile-time draft counts served by the wide program (W = 4 | 5 | 6 | 8); K = 1 is today's MTP path, not this contract
SERVED = (
    (4, 3),
    (4, 4),
    (4, 5),
    (4, 7),
    (8, 3),
    (16, 1),
)  # (B, K) pairs that get a compiled program: B = 4 any K, B = 8 only K = 3, B = 16 only K = 1 (W = 2, drafter-fed: QWEN4_DFL_DRAFTER=1)
SERVED_K = tuple(
    sorted({k for _, k in SERVED})
)  # every K some served B compiles (1 | 3 | 4 | 5 | 7): the widths QWEN4_WIDE may name
VOCAB = 248320

# ---- K-V (D-796): multi-tile rows ------------------------------------------------------------------------------------------------------
ENV_ROWS64 = "QWEN4_WIDE_ROWS64"  # K-H flags, same levels as QWEN4_K7_ROWS = 1 / 2
ENV_ROWS128 = "QWEN4_WIDE_ROWS128"
ENV_K7_ROWS = "QWEN4_K7_ROWS"  # default OFF (unset / 0): B W <= 32 as frozen.  1 = up to 64 compact rows (2 tiles: (8, 7) is a compile target), 2 = up to 128 (4 tiles: (16, 7) too)
SERVED_MULTI = {1: ((8, 7),), 2: ((8, 7), (16, 7))}  # extra (B, K) compile targets per flag level (``served_pairs``)


def k7_rows_level(env=None) -> int:
    """Row-cap level: 0 (off, the frozen 32-row contract), 1 (64 rows, B = 8 K = 7) or 2 (128 rows, + B = 16 K = 7).  ``QWEN4_K7_ROWS`` (0/1/2) or the K-H flags ``QWEN4_WIDE_ROWS64`` / ``QWEN4_WIDE_ROWS128`` (=1) open it; the max wins.  Read on every call (never at import)."""
    env = os.environ if env is None else env
    v = str(env.get(ENV_K7_ROWS, "0")).strip() or "0"
    if v not in ("0", "1", "2"):
        raise ValueError(f"{ENV_K7_ROWS}={v!r}: 0 (off), 1 (64 rows, B = 8 K = 7) or 2 (128 rows, + B = 16 K = 7)")
    on = lambda k: str(env.get(k, "")).strip() == "1"  # noqa: E731
    return max(int(v), 2 if on(ENV_ROWS128) else 1 if on(ENV_ROWS64) else 0)


def rows_cap(env=None) -> int:
    """Largest ``B W`` a ``Cfg`` accepts: 32 unless a rows flag raises it."""
    return TILE_ROWS * (1, 2, 4)[k7_rows_level(env)]


max_rows = rows_cap  # K-H name


def served_pairs(env=None) -> tuple:
    """``SERVED`` + the multi-tile compile targets the flag opens (``SERVED`` itself stays the frozen tuple)."""
    return SERVED + (SERVED_MULTI.get(k7_rows_level(env), ()) if k7_rows_level(env) else ())


PAD_SOURCE_ROW = 0  # host-built data of the padded compact rows (>= B W) replicate compact row 0; the MoE guarantee (no extra experts) is the front's fold / table / fill (moe_front/wide.py), NOT this padding; their outputs are never read


@dataclass(frozen=True)
class Cfg:
    """One compiled geometry: ``B`` users x ``W = K + 1`` rows in the 32-row tile.  Generic over K in 1..7 (``mtp_k`` equivalence tests use K = 1..3); a compile target is ``compile_cfg``."""

    B: int
    K: int

    def __post_init__(self):
        B, K = int(self.B), int(self.K)
        object.__setattr__(self, "B", B)
        object.__setattr__(self, "K", K)
        if not 1 <= K <= MAX_K:
            raise ValueError(f"K = {K}: draft count must be in 1..{MAX_K}")
        if not 1 <= B <= TILE_ROWS // 2:
            raise ValueError(f"B = {B}: users must be in 1..{TILE_ROWS // 2}")
        cap = rows_cap()
        if B * self.W > cap:
            raise ValueError(
                f"B = {B}, W = {self.W}: {B * self.W} rows do not fit the {cap}-row carrier"
                + ("" if cap > TILE_ROWS else f" ({ENV_K7_ROWS}=1 / 2 opens 64 / 128 rows)")
            )
        if self.tiles == 1:
            if self.h * self.W > LANES_PER_PAIR:
                raise ValueError(
                    f"B = {B}, W = {self.W}: {self.h} users per pair need {self.h * self.W} lanes > {LANES_PER_PAIR}"
                )
        elif TILE_ROWS % self.W:  # a user's W rows must sit in ONE 32-lane QSA tile of its pair
            raise ValueError(f"B = {B}, W = {self.W}: a multi-tile round needs W | {TILE_ROWS} (W = 2, 4, 8)")

    @property
    def W(self) -> int:
        return self.K + 1

    @property
    def rows(self) -> int:
        """Live compact rows ``B W``."""
        return self.B * self.W

    @property
    def tiles(self) -> int:
        """32-row carrier tiles: 1 for every frozen geometry, 2 at B = 8 K = 7 (64 rows), 4 at B = 16 K = 7.  Tile t holds compact rows 32 t .. 32 t + 31 = rows ``j`` in 32 t / B ..: whole round groups (B | 32)."""
        return -(-self.rows // TILE_ROWS)

    @property
    def padded_rows(self) -> int:
        return TILE_ROWS * self.tiles

    @property
    def tile_rows(self) -> int:  # K-H alias of padded_rows
        return self.padded_rows

    @property
    def pair_lanes(self) -> int:  # K-H alias of lanes_per_pair
        return self.lanes_per_pair

    @property
    def pad_rows(self) -> int:
        return self.padded_rows - self.rows

    @property
    def lanes_per_pair(self) -> int:
        """QSA lanes per DP pair: 16 (two pairs share one 32-lane tile) in a one-tile round; a multi-tile round gives every pair whole 32-lane tiles (B = 8 K = 7: h = 4 users x 8 = 32 = ONE tile per pair)."""
        return LANES_PER_PAIR if self.tiles == 1 else TILE_ROWS * -(-self.h * self.W // TILE_ROWS)

    @property
    def lane_rows(self) -> int:
        """Rows of the QSA lane layout (all pairs): 32 in a one-tile round, 64 at B = 8 K = 7, 128 at B = 16 K = 7."""
        return PAIRS * self.lanes_per_pair

    @property
    def h(self) -> int:
        """Users per QSA pair (pair 0 = users 0..h-1, pair 1 = the rest)."""
        return (self.B + 1) // 2

    @property
    def served(self) -> bool:
        return (self.B, self.K) in served_pairs()


served = served_pairs  # K-H name


def compile_cfg(B: int, K: int) -> Cfg:
    """The geometry of a compiled wide program: ``(B, K)`` must be one of ``SERVED``."""
    if (int(B), int(K)) not in served_pairs():
        raise ValueError(f"(B, K) = ({B}, {K}) is not a compile target; served: {served_pairs()}")
    return Cfg(B, K)


def check_w(W: int) -> int:
    """Row count of the generic helpers (conv roles, PLE, snapshots): 2 (today's MTP round) .. 8."""
    if not 2 <= int(W) <= MAX_W:
        raise ValueError(f"W = {W}: rows per user must be in 2..{MAX_W}")
    return int(W)


def wide_from_env(env=None) -> int | None:
    """``QWEN4_WIDE`` = W in {2 (B = 16 only), 4, 5, 6, 8} selects the compiled width (K = W - 1); unset / empty = the production path (returns None, every wide code path stays off)."""
    v = (os.environ if env is None else env).get("QWEN4_WIDE", "").strip()
    if not v:
        return None
    if not v.isdigit() or int(v) - 1 not in SERVED_K:
        raise ValueError(f"QWEN4_WIDE={v!r}: W must be one of {tuple(k + 1 for k in SERVED_K)}")
    return int(v)


# ---- I1: row / lane maps ------------------------------------------------------------------------------------------------------------------
def compact_row(cfg: Cfg, u: int, j: int) -> int:
    """Carrier row of row ``j`` (0 = anchor, 1..K = drafts) of user ``u``: ``j B + u``."""
    if not (0 <= u < cfg.B and 0 <= j < cfg.W):
        raise ValueError(f"(u, j) = ({u}, {j}) outside B = {cfg.B}, W = {cfg.W}")
    return j * cfg.B + u


def compact_user_row(cfg: Cfg, r: int):
    """Inverse of ``compact_row``: ``(u, j)``; ``None`` for a padded row."""
    if not 0 <= r < cfg.padded_rows:
        raise ValueError(f"row {r} outside the {cfg.padded_rows}-row carrier")
    return None if r >= cfg.rows else (r % cfg.B, r // cfg.B)


def users_of_pair(cfg: Cfg, pair: int) -> list[int]:
    return list(range(pair * cfg.h, min((pair + 1) * cfg.h, cfg.B)))


def lane_row(cfg: Cfg, pair: int, i: int, j: int) -> int:
    """Row of (user ``i`` of the pair, row ``j``) in the QSA lanes layout: ``lanes_per_pair * pair + W i + j`` (16 pair + W i + j in a one-tile round; row // 32 = the lane tile, row % 32 its row)."""
    return cfg.lanes_per_pair * pair + cfg.W * i + j


def lane_to_compact(cfg: Cfg) -> np.ndarray:
    """int64 [lane_rows] (32 in a one-tile round): for every QSA lane row the compact row that feeds it, -1 for a dead lane."""
    t = np.full(cfg.lane_rows, -1, np.int64)
    for pair in range(PAIRS):
        for i, u in enumerate(users_of_pair(cfg, pair)):
            for j in range(cfg.W):
                t[lane_row(cfg, pair, i, j)] = compact_row(cfg, u, j)
    return t


def lane_perm_matrix(cfg: Cfg, pair: int) -> np.ndarray:
    """0/1 float32 [lane_rows, padded_rows] ([32, 32] in a one-tile round): ``(P @ x)[lane row] = x[compact row]`` for the users of ``pair``; every other row zero."""
    P = np.zeros((cfg.lane_rows, cfg.padded_rows), np.float32)
    for i, u in enumerate(users_of_pair(cfg, pair)):
        for j in range(cfg.W):
            P[lane_row(cfg, pair, i, j), compact_row(cfg, u, j)] = 1
    return P


def lane_positions(cfg: Cfg, pos) -> list[int]:
    """The ``lane_rows`` per-lane QSA positions: user u row j at ``pos[u] + j`` (the row's own position, so a row sees keys <= its position); dead lanes 0."""
    lp = [0] * cfg.lane_rows
    for pair in range(PAIRS):
        for i, u in enumerate(users_of_pair(cfg, pair)):
            for j in range(cfg.W):
                lp[lane_row(cfg, pair, i, j)] = int(pos[u]) + j
    return lp


def pad_compact(cfg: Cfg, rows_arr) -> np.ndarray:
    """``[..., B W]`` or ``[..., 32 tiles]`` compact data -> ``[..., padded_rows]`` (32 in a one-tile round) with the padded rows replicating compact row ``PAD_SOURCE_ROW``."""
    a = np.asarray(rows_arr)
    if a.shape[-1] not in (cfg.rows, cfg.padded_rows):
        raise ValueError(f"last dim {a.shape[-1]} is neither B W = {cfg.rows} nor {cfg.padded_rows}")
    out = np.empty(a.shape[:-1] + (cfg.padded_rows,), a.dtype)
    out[..., : cfg.rows] = a[..., : cfg.rows]
    out[..., cfg.rows :] = a[..., PAD_SOURCE_ROW : PAD_SOURCE_ROW + 1]
    return out


def pack_ids(cfg: Cfg, x, d) -> np.ndarray:
    """Verify input ids, uint32 [padded_rows] (32 in a one-tile round; tile t = words 32 t .. 32 t + 31): row ``u`` = anchor ``x[u]``, row ``j B + u`` = draft ``d[u, j - 1]``, padding per ``pad_compact``."""
    x, d = np.asarray(x, np.int64), np.asarray(d, np.int64)
    _shape("x", x, (cfg.B,))
    _shape("d", d, (cfg.B, cfg.K))
    return pad_compact(cfg, np.concatenate([x, d.T.reshape(-1)]).astype(np.uint32))


def unpack_rows(cfg: Cfg, v) -> np.ndarray:
    """Per-row result vector [padded_rows] (compact) -> [B, W] (``out[u, j]`` = row ``j`` of user ``u``)."""
    v = np.asarray(v)
    _shape("rows", v, (cfg.padded_rows,))
    return v[: cfg.rows].reshape(cfg.W, cfg.B).T.copy()


def _shape(name, a, shape):
    if tuple(a.shape) != tuple(shape):
        raise ValueError(f"{name}: shape {tuple(a.shape)}, expected {tuple(shape)}")


# ---- I2: verdict ------------------------------------------------------------------------------------------------------------------------
def accepted_drafts(y, d, num_valid=None) -> np.ndarray:
    """``y`` [B, W] target argmax per row (token for position p + j + 1), ``d`` [B, K] drafts -> accepted drafts ``a`` [B] in 0..K.
    Draft ``i`` (1-based) is accepted iff ``y[:, i - 1] == d[:, i - 1]``, all earlier drafts were, and ``i <= num_valid`` (a padded / dummy draft never counts).
    """
    y, d = np.asarray(y, np.int64), np.asarray(d, np.int64)
    K = d.shape[1]
    eq = y[:, :K] == d
    if num_valid is not None:
        eq = eq & (np.arange(1, K + 1)[None, :] <= np.asarray(num_valid, np.int64)[:, None])
    return np.cumprod(eq, axis=1).sum(axis=1).astype(np.int64)


@dataclass(frozen=True)
class Verdict:
    a: np.ndarray  # [B] accepted drafts, 0..K
    adv: np.ndarray  # [B] positions advanced = a + 1, 1..W (the plugin's ``accepted_counts``)
    x_next: np.ndarray  # [B] next anchor = y[u, a]
    p_next: np.ndarray  # [B] next anchor position = p + adv
    emitted: list  # B lists: y[u, :adv] (the tokens the user emits this round)


def verdict(cfg: Cfg, y, d, pos, num_valid=None) -> Verdict:
    y, d, pos = np.asarray(y, np.int64), np.asarray(d, np.int64), np.asarray(pos, np.int64)
    _shape("y", y, (cfg.B, cfg.W))
    _shape("d", d, (cfg.B, cfg.K))
    _shape("pos", pos, (cfg.B,))
    a = accepted_drafts(y, d, num_valid)
    adv = a + 1
    return Verdict(a, adv, y[np.arange(cfg.B), a], pos + adv, [y[u, : adv[u]].tolist() for u in range(cfg.B)])


def consumed_tokens(x, d, adv) -> list[int]:
    """The tokens one user's KV / PLE / GDN state has consumed after a round that advanced ``adv``: ``[x, d_1 .. d_{adv - 1}]`` (positions p .. p + adv - 1); the next anchor is NOT among them."""
    return [int(x)] + [int(t) for t in np.asarray(d)[: int(adv) - 1]]


class AdvMismatch(ValueError):
    """The plugin's ``accepted_counts`` and the device ADV disagree: the chained-verify contract requires a raise, never a silent repair."""


def check_accepted_counts(cfg: Cfg, counts, dev_adv=None, live=None) -> np.ndarray:
    """``counts`` [B] in [1, W]; if ``dev_adv`` (the device verdict, stage 2) is given it must equal ``counts`` on the live lanes."""
    c = np.asarray(counts, np.int64)
    _shape("accepted_counts", c, (cfg.B,))
    live = np.ones(cfg.B, bool) if live is None else np.asarray(live, bool)
    if ((c < 1) | (c > cfg.W))[live].any():
        raise ValueError(f"accepted_counts {c.tolist()} outside [1, {cfg.W}]")
    if dev_adv is not None:
        dv = np.asarray(dev_adv, np.int64)
        if (dv != c)[live].any():
            raise AdvMismatch(f"device ADV {dv.tolist()} != plugin accepted_counts {c.tolist()}")
    return c


# ---- I2: GDN conv ring roles --------------------------------------------------------------------------------------------------------------
def roles(W: int) -> list[str]:
    """``[A, B, C, W1 .. W_W]`` = W + 3 pages: A, B, C = history rows t-3, t-2, t-1; ``W_j`` = the conv row of round row ``j - 1``."""
    return ["A", "B", "C"] + [f"W{j}" for j in range(1, check_w(W) + 1)]


def ring_pages(W: int) -> int:
    return check_w(W) + 3


def step_reads(W: int, j: int) -> tuple[list[str], str]:
    """Roles step ``j`` (0 .. W - 1) reads (oldest first) and writes."""
    seq = roles(W)
    return seq[j : j + 3], seq[j + 3]


def ring_after(W: int, adv) -> tuple[list[str], list[str], list[str]]:
    """Per lane the roles that become (A, B, C) after advancing ``adv`` in 1..W: ``seq[adv], seq[adv + 1], seq[adv + 2]``."""
    seq = roles(W)
    return [seq[int(a)] for a in adv], [seq[int(a) + 1] for a in adv], [seq[int(a) + 2] for a in adv]


def commit_flags(W: int, adv) -> dict:
    """Per-lane 0/1 float32 masks the where-chain uses: ``ge[m]`` = (adv >= m) for m = 2..W (ring), ``eq[m]`` = (adv == m) for m = 1..W-1 (state)."""
    adv = np.asarray(adv)
    return {
        "ge": {m: (adv >= m).astype(np.float32) for m in range(2, check_w(W) + 1)},
        "eq": {m: (adv == m).astype(np.float32) for m in range(1, W)},
    }


def chain_ring(W: int, seq: dict, adv) -> dict:
    """The in-place ring update the device runs on ``seq`` = {role: [B, ...] array}: A' first, then B', then C' (each reads only roles not yet overwritten); returns a new dict."""
    ge = commit_flags(W, adv)["ge"]
    s = {r: np.array(v, copy=True) for r, v in seq.items()}
    names = roles(W)
    for dst, base in (("A", 1), ("B", 2), ("C", 3)):
        s[dst] = np.array(s[names[base]], copy=True)
        for m in range(2, W + 1):
            sel = ge[m].reshape((-1,) + (1,) * (s[dst].ndim - 1)) > 0
            s[dst] = np.where(sel, s[names[base + m - 1]], s[dst])
    return s


def chain_state(W: int, snaps: list, state, adv) -> np.ndarray:
    """``state'`` = ``S_adv``: ``snaps`` = [S_1 .. S_{W-1}] ([B, ...] arrays), ``state`` = S_W (the live state after all W rows)."""
    eq = commit_flags(W, adv)["eq"]
    s = np.array(state, copy=True)
    for m in range(1, W):
        sel = eq[m].reshape((-1,) + (1,) * (s.ndim - 1)) > 0
        s = np.where(sel, snaps[m - 1], s)
    return s


# ---- I2: PLE 9-slot ring (dilation 3) ----------------------------------------------------------------------------------------------------
PLE_SLOTS, PLE_DIL = 9, 3


def ple_tap_plan(W: int, pos) -> list[list[tuple]]:
    """Per row ``c`` (0 .. W-1), per tap ``i`` (0 .. 2): ``("ring", slots)`` with ``slots[u] = (pos[u] + c + 3 i) % 9`` (the slot of position p + c - 9 + 3 i), or ``("stash", c - back)`` when that
    position is a row of the SAME round (``back = 9 - 3 i``; at W = 8 rows 3..7 tap one same-round row, rows 6 and 7 tap two).
    """
    pos = np.asarray(pos, dtype=np.int64)
    plan = []
    for c in range(check_w(W)):
        taps = []
        for i in range(3):
            back = PLE_SLOTS - PLE_DIL * i
            taps.append(("stash", c - back) if c - back >= 0 else ("ring", (pos + c + PLE_DIL * i) % PLE_SLOTS))
        plan.append(taps)
    return plan


def ple_write_slots(W: int, pos, adv) -> list[np.ndarray]:
    """Per row ``c``: the slot ``(pos + c) % 9`` the commit writes, -1 where the row is not committed (``adv < c + 1``): a rejected row's slot still holds the value the next round needs."""
    pos, adv = np.asarray(pos, dtype=np.int64), np.asarray(adv, dtype=np.int64)
    return [np.where(adv >= c + 1, (pos + c) % PLE_SLOTS, -1) for c in range(check_w(W))]


def ple_onehot(slots, rows: int = TILE_ROWS) -> np.ndarray:
    """[9, 1, 32, 1] float32 one-hot of ``slots[lane]`` (negative / None = no slot)."""
    s = np.array([-1 if x is None else int(x) for x in slots], dtype=np.int64)
    m = np.zeros((PLE_SLOTS, 1, rows, 1), dtype=np.float32)
    lanes = np.flatnonzero(s >= 0)
    m[s[lanes] % PLE_SLOTS, 0, lanes, 0] = 1
    return m


# ---- I3: taps -----------------------------------------------------------------------------------------------------------------------------
HIDDEN = 2048
NUM_TAPS = 5
TAP_TARGET_LAYERS = (19, 23, 27, 31, 35)  # the draft's ``target_layer_ids`` = the tap order (fc input is tap-major)
TAP_READ_LAYERS = tuple(
    k + 1 for k in TAP_TARGET_LAYERS
)  # candidate A (post_next_hc_mix): the ``block`` of ``hc_read("attn")`` of layer k + 1
FC_IN = NUM_TAPS * HIDDEN
TAPS_DTYPE = "bfloat16"


def taps_shape(rows: int = TILE_ROWS) -> tuple[int, int, int]:
    """The persistent TAPS buffer: replicated on the 4 chips, DRAM, stable address allocated before any trace capture; row r = verify row r (compact layout), padded rows hold garbage."""
    return (NUM_TAPS, rows, HIDDEN)


def taps_bytes() -> int:
    return NUM_TAPS * TILE_ROWS * HIDDEN * 2


def taps_shape_for(cfg: Cfg) -> tuple[int, int, int]:
    """``taps_shape`` of a (possibly multi-tile) round: ``padded_rows`` rows (= ``taps_shape()`` in a one-tile round)."""
    return (NUM_TAPS, cfg.padded_rows, HIDDEN)


def taps_user_rows(cfg: Cfg, taps, u: int) -> np.ndarray:
    """[5, W, 2048] taps of user ``u`` in row order j = 0..W-1 (``taps[:, j B + u]``)."""
    taps = np.asarray(taps)
    _shape("taps", taps, taps_shape_for(cfg))
    return taps[:, [compact_row(cfg, u, j) for j in range(cfg.W)], :]


def fc_input(taps_rows) -> np.ndarray:
    """[5, m, 2048] -> [m, 10240], tap-major within a row (the draft's ``fc`` input order: ``concat(tap_0 .. tap_4)``)."""
    t = np.asarray(taps_rows)
    if t.ndim != 3 or t.shape[0] != NUM_TAPS or t.shape[2] != HIDDEN:
        raise ValueError(f"taps rows: shape {tuple(t.shape)}, expected (5, m, 2048)")
    return np.transpose(t, (1, 0, 2)).reshape(t.shape[1], FC_IN)


# ---- I4: draft sliding-window KV ring ---------------------------------------------------------------------------------------------------
DRAFT_LAYERS = 5
DRAFT_KV_HEADS = 2
DRAFT_HEAD_DIM = 128
WINDOW = 2048  # sliding window of every draft layer: row at position q sees keys k with 0 <= q - k < WINDOW (in-block keys included)
RING_SLOTS = 2080  # RS: 2048 + 32 (tile aligned); the proven minimum is ``ring_min_slots(W)`` = 2054 at W = 8
DRAFT_BLOCK = (
    MAX_W  # draft model block size: anchor + 7 proposal rows; a K-row block is the exact prefix (causal everywhere)
)
MASK_TOKEN_ID = 248077
SELECTOR_TOP_K = 16
SELECTOR_RANK = 256
KV_BYTES_PER_TOKEN = (
    DRAFT_LAYERS * DRAFT_KV_HEADS * DRAFT_HEAD_DIM * 2 * 2
)  # 5120: layers x kv heads x head_dim x (K, V) x bf16
CHIPS = 4


def ring_min_slots(W: int, window: int = WINDOW) -> int:
    """Smallest ring that never serves a stale key: the append writes position ``p + W - 1`` (slot of ``p + W - 1 - RS``) before the draft of anchor ``p + adv >= p + 1`` reads keys ``>= p + 2 - window``."""
    return window + check_w(W) - 2


def kv_head_of_chip(chip: int) -> int:
    """TP4 mapping: 16 q heads / 4 chips = 4 q heads per chip, all on one kv head (q head h uses kv head h // 8): chips 0, 1 -> kv head 0, chips 2, 3 -> kv head 1."""
    return int(chip) // 2


def ring_bytes_per_chip(B: int, slots: int = RING_SLOTS) -> int:
    """K + V of one kv head, 5 layers, B lanes, bf16: 21.3 MB at B = 4."""
    return DRAFT_LAYERS * B * slots * DRAFT_HEAD_DIM * 2 * 2


def ring_record_bytes(slots: int = RING_SLOTS) -> int:
    """One lane's ring image (all kv heads, all chips) = what a prefix-cache record carries: 10.65 MB."""
    return slots * KV_BYTES_PER_TOKEN


def ring_slot(pos, slots: int = RING_SLOTS):
    return pos % slots


def ring_append_segments(p: int, W: int, slots: int = RING_SLOTS) -> list[tuple[int, int, int]]:
    """The append of W rows at positions p .. p + W - 1 as contiguous writes ``(first slot, first row, n rows)``: one segment, or two when the rows straddle the end of the ring."""
    s = p % slots
    n1 = min(W, slots - s)
    return [(s, 0, n1)] + ([(0, n1, W - n1)] if n1 < W else [])


def draft_block_ids(cfg: Cfg, x) -> np.ndarray:
    """uint32 [32] ids of the draft block: row ``u`` = the anchor ``x[u]``, rows ``j B + u`` (j >= 1) = MASK; padding per ``pad_compact``."""
    x = np.asarray(x, np.int64)
    _shape("x", x, (cfg.B,))
    ids = np.concatenate([x, np.full(cfg.K * cfg.B, MASK_TOKEN_ID, np.int64)]).astype(np.uint32)
    return pad_compact(cfg, ids)


def draft_ctx_range(anchor_pos: int, j: int, dlen: int, window: int = WINDOW) -> tuple[int, int]:
    """Half-open range of ring (context) positions visible to draft block row ``j`` of an anchor at ``anchor_pos``: ``[max(0, q - window + 1), dlen)`` with ``q = anchor_pos + j``
    (the anchor's own position is NOT in the ring: DLEN == anchor_pos).  In-block keys j' <= j come on top (causal)."""
    q = anchor_pos + j
    return max(0, q - window + 1), int(dlen)


@dataclass(frozen=True)
class RingRecord:
    """The draft ring of one lane as a prefix-cache record carries it: the slot-order ring image + DLEN (a restore is one memcpy of the image and ``dlen = P_r``)."""

    dlen: int
    image: (
        np.ndarray
    )  # [slots] stand-in for the per-slot K / V payload (host model: the absolute position stored, -1 = empty)


class RingStale(AssertionError):
    """A visible key's slot does not hold that key's position: the ring contract is violated."""


class DraftRing:
    """Host model of the draft ring ([B lanes, slots] position tags stand in for the K / V rows; the DEVICE ring holds ``KV_BYTES_PER_TOKEN`` bytes per slot).

    Append (D5): write all W rows of a lane at slots ``(p + j) % RS``, then ``dlen += adv``.  Rows ``j >= adv`` (rejected drafts) are garbage at positions ``>= dlen``: never visible (visibility is bounded by
    ``dlen``, not by slot content) and overwritten by the next append before ``dlen`` reaches them.  Nothing speculative is stored, so there is no rollback other than the counter.
    """

    def __init__(self, cfg: Cfg, slots: int = RING_SLOTS, window: int = WINDOW):
        if slots < ring_min_slots(cfg.W, window):
            raise ValueError(
                f"ring of {slots} slots < the minimum {ring_min_slots(cfg.W, window)} for W = {cfg.W}, window {window}"
            )
        self.cfg, self.slots, self.window = cfg, int(slots), int(window)
        self.tag = np.full((cfg.B, self.slots), -1, np.int64)
        self.dlen = np.zeros(cfg.B, np.int64)

    def reset(self, lane: int) -> None:
        """reset_state / reset_fast / lane release: DLEN = 0 (the content is dead without it)."""
        self.dlen[lane] = 0
        self.tag[lane] = -1

    def append(self, lane: int, p: int, adv: int) -> None:
        if int(p) != int(self.dlen[lane]):
            raise ValueError(
                f"lane {lane}: append at p = {p} but DLEN = {self.dlen[lane]} (rows would leave a hole or overwrite visible keys)"
            )
        if not 1 <= adv <= self.cfg.W:
            raise ValueError(f"adv {adv} outside [1, {self.cfg.W}]")
        for j in range(self.cfg.W):
            self.tag[lane, (p + j) % self.slots] = p + j
        self.dlen[lane] = p + adv

    def check_visible(self, lane: int) -> int:
        """Every key the draft block of the lane's next anchor (anchor position = DLEN, rows 0..K) may read must sit in its slot; returns the number of context keys of row 0."""
        a = int(self.dlen[lane])
        for j in range(self.cfg.W):
            lo, hi = draft_ctx_range(a, j, a, self.window)
            q = np.arange(lo, hi)
            bad = self.tag[lane, q % self.slots] != q
            if bad.any():
                q0 = int(q[bad][0])
                raise RingStale(
                    f"lane {lane}: anchor {a} row {j} reads position {q0} but slot {q0 % self.slots} holds {self.tag[lane, q0 % self.slots]}"
                )
        lo, hi = draft_ctx_range(a, 0, a, self.window)
        return hi - lo

    def snapshot(self, lane: int) -> RingRecord:
        return RingRecord(int(self.dlen[lane]), self.tag[lane].copy())

    def restore(self, lane: int, rec: RingRecord) -> None:
        if rec.image.shape != (self.slots,):
            raise ValueError(f"record image {rec.image.shape} != ring {(self.slots,)}")
        self.tag[lane] = rec.image
        self.dlen[lane] = rec.dlen


# ---- I5: GDN row kernel -------------------------------------------------------------------------------------------------------------------
GDN_LAYERS = 30
GDN_HEADS_PER_CHIP = 8  # 32 value heads / 4 chips
GDN_STATE_BYTES = 128 * 128 * 4  # fp32 [128, 128] per (lane, head)


def snapshot_slots(W: int) -> int:
    """S_1 .. S_{W-1}: the state after j rows.  S_0 is the input (never a commit target since adv >= 1), S_W is the live in-place state (adv == W)."""
    return check_w(W) - 1


def snapshot_index(W: int, B: int, lane: int, adv: int, head: int) -> int:
    """Index (in units of ``GDN_STATE_BYTES``) of snapshot ``S_adv`` (adv in 1..W-1) of (lane, head) from the layer's snapshot base: ``((lane (W - 1) + adv - 1) heads + head)``.  Dense, base + stride per layer."""
    if not (0 <= lane < B and 1 <= adv <= W - 1 and 0 <= head < GDN_HEADS_PER_CHIP):
        raise ValueError(f"(lane, adv, head) = ({lane}, {adv}, {head}) outside B = {B}, W = {W}")
    return (lane * (W - 1) + adv - 1) * GDN_HEADS_PER_CHIP + head


def snapshot_bytes_per_chip(W: int, B: int) -> int:
    """V1 snapshots, all GDN layers: 440.4 MB at B = 4, W = 8."""
    return B * snapshot_slots(W) * GDN_HEADS_PER_CHIP * GDN_STATE_BYTES * GDN_LAYERS


# ---- I6: adapter / plugin contract --------------------------------------------------------------------------------------------------------
def check_verify_block(cfg: Cfg, tokens, start_pos) -> np.ndarray:
    """The plugin's verify block: ``tokens`` and ``start_pos`` are [B, W]; a live user has ``start_pos[u, j] == start_pos[u, 0] + j >= 0``, a dead row ``start_pos[u, :] == -1``.  Returns live [B] bool."""
    t, s = np.asarray(tokens, np.int64), np.asarray(start_pos, np.int64)
    _shape("tokens", t, (cfg.B, cfg.W))
    _shape("start_pos", s, (cfg.B, cfg.W))
    live = s[:, 0] >= 0
    j = np.arange(cfg.W)[None, :]
    if (live[:, None] & (s != s[:, :1] + j)).any():
        raise ValueError("live user's start_pos is not consecutive (p, p + 1, ..)")
    if (~live[:, None] & (s != -1)).any():
        raise ValueError("a dead user's start_pos must be -1 in every row")
    if ((t < 0) | (t >= VOCAB)).any():
        raise ValueError("token id outside the vocabulary")
    return live


def check_draft_output(cfg: Cfg, draft_token_ids, num_valid) -> None:
    d, nv = np.asarray(draft_token_ids, np.int64), np.asarray(num_valid, np.int64)
    _shape("draft_token_ids", d, (cfg.B, cfg.K))
    _shape("num_valid", nv, (cfg.B,))
    if ((nv < 0) | (nv > cfg.K)).any():
        raise ValueError(f"num_valid {nv.tolist()} outside [0, {cfg.K}]")
    if ((d < 0) | (d >= VOCAB)).any():
        raise ValueError("draft token id outside the vocabulary")


def d2h_words(cfg: Cfg) -> int:
    """One int32 buffer per round, read with one sync: ``X' [B] | D' [K B, compact] | ADV [B] | Y [32]`` = 68 words at B = 4, K = 7.  The first ``B W`` words ARE the next round's verify ids."""
    return cfg.rows + cfg.B + cfg.padded_rows


def pack_d2h(cfg: Cfg, x_next, d_next, adv, y_rows) -> np.ndarray:
    x, d, adv, y = (np.asarray(v, np.int64) for v in (x_next, d_next, adv, y_rows))
    _shape("x_next", x, (cfg.B,))
    _shape("d_next", d, (cfg.B, cfg.K))
    _shape("adv", adv, (cfg.B,))
    _shape("y_rows", y, (cfg.padded_rows,))
    return np.concatenate([x, d.T.reshape(-1), adv, y]).astype(np.int32)


def unpack_d2h(cfg: Cfg, buf) -> dict:
    b = np.asarray(buf)
    _shape("d2h", b, (d2h_words(cfg),))
    n = cfg.rows
    return {
        "x_next": b[: cfg.B].copy(),
        "d_next": b[cfg.B : n].reshape(cfg.K, cfg.B).T.copy(),
        "adv": b[n : n + cfg.B].copy(),
        "y": unpack_rows(cfg, b[n + cfg.B :]),
    }


def next_ids(cfg: Cfg, buf) -> np.ndarray:
    """The next round's verify ids (uint32 [padded_rows]) straight from the D2H buffer prefix (device-side: one copy; host-side: what ``pack_ids(x_next, d_next)`` gives)."""
    b = np.asarray(buf)
    _shape("d2h", b, (d2h_words(cfg),))
    return pad_compact(cfg, b[: cfg.rows].astype(np.uint32))


def spec_plan_fields(cfg: Cfg) -> dict:
    """The ``SpecPlan`` the adapter publishes (plain dict: the plugin type is not imported here).  The draft ring and the GDN snapshots are model-owned, sized at build."""
    return {
        "effective_k": cfg.K,
        "lanes_per_request": cfg.W,
        "extra_bytes_per_seq": ring_record_bytes() + snapshot_slots(cfg.W) * 32 * GDN_STATE_BYTES * GDN_LAYERS,
        "extra_bytes_per_token": 0,
        "accept_modes": ("argmax_ids",),
        "drafter_state": "internal",
        "supports_narrow_decode": False,
        "k_by_rows": ((cfg.B, cfg.K),),
    }


# ---- K-V: per-tile views of the multi-tile maps -------------------------------------------------------------------------------------------
def tile_of_row(r: int) -> tuple[int, int]:
    """Compact (or lane) row -> (tile, row in the tile)."""
    return divmod(int(r), TILE_ROWS)


def split_tiles(v, cfg: Cfg) -> list:
    """A per-row vector / row-major array ``[padded_rows, ...]`` -> ``cfg.tiles`` views of 32 rows (what every 32-row op sees)."""
    a = np.asarray(v)
    _shape("rows", a[..., 0] if a.ndim > 1 else a, (cfg.padded_rows,))
    return [a[TILE_ROWS * t : TILE_ROWS * (t + 1)] for t in range(cfg.tiles)]


def lane_perm_blocks(cfg: Cfg, pair: int) -> dict:
    """``lane_perm_matrix`` as the 32 x 32 blocks a device matmul chain runs: ``{(lane tile lt, compact tile ct): block}`` of the NON-zero blocks only; lane tile ``lt`` = ``lane row // 32``
    (the pair's own tiles in a multi-tile round), ``(P @ x)[lt] = sum_ct block[lt, ct] @ x[ct]``.  A one-tile round has the single block (0, 0).
    """
    P = lane_perm_matrix(cfg, pair)
    out = {}
    for lt in range(P.shape[0] // TILE_ROWS):
        for ct in range(cfg.tiles):
            b = P[TILE_ROWS * lt : TILE_ROWS * (lt + 1), TILE_ROWS * ct : TILE_ROWS * (ct + 1)]
            if b.any():
                out[(lt, ct)] = b.copy()
    return out
