# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-724): the W-row round's per-round host feed with fewer, smaller host -> device writes.  Pure numpy / torch helpers (no device, no ttnn call): the model (``mtp_wide.py``) and the host tests share them.

``QWEN4_WIDE_FEED`` (default off = the D-720 feed, byte for byte):

* ``host``  the same uploads, built in ONE vectorised pass: the tap / write slots of every call at once (no per-call ``iface.ple_tap_plan`` / ``ple_write_slots`` recomputation), the one-hot masks of a round in one array,
            equal masks converted to a host tensor once, the PLE row staging persistent (no per-call allocation).  Same device buffers, same bytes (host tests), nothing changes on the device.
* ``dev``   (implies ``host``'s numpy) a round uploads FOUR small tensors instead of ~27 masks + W PLE row buffers: the slot row (``slot9`` [9, 1, 32, 1], the per-lane slot ``pos % 9`` or -1), the advance column (``adv32``),
            ONE compact PLE row tensor [32, 2048] (row ``j B + u`` = row j of user u: the verify ids' compact layout), the ids.  The device derives the rest inside the traces:
              - the 9 rotated tap masks ``rot[o]`` = (``slot9 == C_o``) with ``C_o[s] = (s - o) % 9`` (tap (c, i) of the plan reads ``rot[(c + 3 i) % 9]``; the commit's write slot of row 0 is ``rot[0]``),
              - the write mask of row c >= 1 = ``rot[c] * (adv >= c + 1)`` (``ple_write_slots``),
              - the PLE rows of call c = ``S_c @ P`` (``S_c[u, c B + u] = 1``: a one-hot selection, exact in bf16 with the fp32 accumulator).
            Device cost +~25 small ops per round (9 ``eq``, 7 ``ge`` + 7 ``multiply``, W selection matmuls); host cost -~23 uploads and -(W - 1) x 128 KB x 4 chips of PCIe writes.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I

ENV_FEED = "QWEN4_WIDE_FEED"
MODES = ("off", "host", "dev")
SLOTS = I.PLE_SLOTS  # 9 ring slots
DIL = I.PLE_DIL  # 3: tap i reads the position p + c - 9 + 3 i
ROWS = I.TILE_ROWS  # 32 lanes
HIDDEN = I.HIDDEN  # 2048: the PLE row width (16 heads x 128)


def feed_mode(env=None) -> str:
    """``QWEN4_WIDE_FEED``: off (unset / 0 / off / empty) | host | dev."""
    raw = str((os.environ if env is None else env).get(ENV_FEED, "")).strip().lower()
    mode = {"": "off", "0": "off", "off": "off", "host": "host", "1": "host", "dev": "dev", "device": "dev"}.get(raw)
    if mode is None:
        raise ValueError(f"{ENV_FEED} must be one of off | host | dev, got {raw!r}")
    return mode


# ---- the slot plan (vectorised ``iface.ple_tap_plan`` / ``ple_write_slots``) ------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def ring_mask(w: int) -> np.ndarray:
    """[w, 3] bool: tap (c, i) reads the ring (False = the same-round stash row ``c - (9 - 3 i)``); the same for every user."""
    c = np.arange(I.check_w(w))[:, None]
    back = SLOTS - DIL * np.arange(3)[None, :]
    m = c - back < 0
    m.setflags(write=False)
    return m


@lru_cache(maxsize=None)
def ring_taps(w: int) -> tuple:
    """((c, i), ...) of the ring taps of a w-row round, call-major (the order ``iface.ple_tap_plan`` lists them)."""
    c, i = np.nonzero(ring_mask(w))
    return tuple(zip(c.tolist(), i.tolist()))


def tap_slots(w: int, pos, slot_offset: int = 0) -> np.ndarray:
    """[n_ring, B] int64: the ring slot of every ring tap (``ring_taps(w)`` order) = ``(pos + c + 3 i + slot_offset) % 9`` -- ``iface.ple_tap_plan`` + the model's ``slot_offset`` (the mutation hook), all at once."""
    pos = np.asarray(pos, dtype=np.int64)
    ci = np.asarray(ring_taps(w), dtype=np.int64).reshape(-1, 2)
    return (pos[None, :] + (ci[:, 0] + DIL * ci[:, 1] + int(slot_offset))[:, None]) % SLOTS


def write_slots(w: int, pos, adv) -> np.ndarray:
    """[w, B] int64: ``iface.ple_write_slots`` as one array (-1 where the row is not committed)."""
    pos, adv = np.asarray(pos, dtype=np.int64), np.asarray(adv, dtype=np.int64)
    c = np.arange(I.check_w(w))[:, None]
    return np.where(adv[None, :] >= c + 1, (pos[None, :] + c) % SLOTS, -1)


def onehot_batch(slots: np.ndarray) -> torch.Tensor:
    """[N, 9, 1, 32, 1] bf16: row k = ``mtp_v2.PleLaneRing._onehot(slots[k])`` (slot -1 = an all-zero column; lanes >= B all zero), built by ONE index assignment."""
    slots = np.asarray(slots, dtype=np.int64)
    if slots.ndim != 2 or slots.shape[1] > ROWS:
        raise ValueError(f"slots must be [N, <= {ROWS}], got {slots.shape}")
    m = np.zeros((slots.shape[0], SLOTS, 1, ROWS, 1), dtype=np.float32)
    k, lane = np.nonzero(slots >= 0)
    m[k, slots[k, lane] % SLOTS, 0, lane, 0] = 1
    return torch.from_numpy(m).bfloat16()


# ---- the host PLE row staging ------------------------------------------------------------------------------------------------------------------------
def stage_rows(stage: torch.Tensor, rows: np.ndarray) -> None:
    """``stage`` int16 [W, 32, C] (persistent): ``stage[c, u] = rows[u, c]`` for the n users x w calls of this round, every other row stays zero (rows past n are never written)."""
    n, w, _ = rows.shape
    stage[:w, :n] = torch.from_numpy(rows).transpose(0, 1)


def pack_rows(stage: torch.Tensor, rows: np.ndarray) -> torch.Tensor:
    """``stage`` int16 [32, C] (persistent): compact row ``j n + u`` = ``rows[u, j]`` (the verify ids' layout), the rest zero; returns ``stage``.
    K-V (QWEN4_K7_ROWS): a multi-tile ``stage`` is ``[32 tiles, C]`` (``stage.shape[0]`` rows, a multiple of 32): tile t = rows 32 t .. 32 t + 31, one persistent PLE row tensor per tile on the device.
    """
    n, w, c = rows.shape
    if w * n > stage.shape[0]:
        raise ValueError(f"{n} users x {w} rows exceed the {stage.shape[0]} lanes of the PLE row tensor")
    stage[: w * n] = torch.from_numpy(np.ascontiguousarray(rows.transpose(1, 0, 2))).reshape(w * n, c)
    stage[w * n :] = 0
    return stage


# ---- the device-derived inputs (dev mode) -------------------------------------------------------------------------------------------------------------
def slot9_host(pos, slot_offset: int = 0) -> torch.Tensor:
    """[9, 1, 32, 1] bf16: ``(pos[u] + slot_offset) % 9`` of lane u in every one of the 9 rows, -1 on the dead lanes (no slot matches: an all-zero mask column)."""
    pos = np.asarray(pos, dtype=np.int64)
    col = np.full(ROWS, -1.0, dtype=np.float32)
    col[: pos.size] = (pos + int(slot_offset)) % SLOTS
    return torch.from_numpy(np.broadcast_to(col.reshape(1, 1, ROWS, 1), (SLOTS, 1, ROWS, 1)).copy()).bfloat16()


def adv32_host(adv) -> torch.Tensor:
    """[1, 1, 32, 1] bf16: the advance of lane u (1 .. w), 0 on the dead lanes (``adv >= c + 1`` is false there: no write)."""
    adv = np.asarray(adv, dtype=np.int64)
    col = np.zeros(ROWS, dtype=np.float32)
    col[: adv.size] = adv
    return torch.from_numpy(col.reshape(1, 1, ROWS, 1)).bfloat16()


def rot_const(o: int) -> torch.Tensor:
    """[9, 1, 32, 1] bf16 ``C_o[s, 0, l, 0] = (s - o) % 9``: ``slot9 == C_o`` is the one-hot of slot ``(slot + o) % 9`` (0 outside the live lanes' slots)."""
    col = ((np.arange(SLOTS) - int(o)) % SLOTS).astype(np.float32)
    return torch.from_numpy(np.broadcast_to(col.reshape(SLOTS, 1, 1, 1), (SLOTS, 1, ROWS, 1)).copy()).bfloat16()


def select_matrix(c: int, n: int, rows: int = ROWS) -> torch.Tensor:
    """[1, 1, 32, rows] bf16 ``S_c[u, c n + u] = 1`` (u < n): ``S_c @ P`` picks the compact rows of call c into the lanes 0 .. n - 1 (the layout of the old per-call PLE row buffer).
    ``rows`` = the compact rows of the round (K-V: 64 / 128; the lanes stay 32)."""
    s = np.zeros((1, 1, ROWS, rows), dtype=np.float32)
    u = np.arange(n)
    if c * n + n > rows:
        raise ValueError(f"call {c} x {n} users does not fit the {rows} compact rows")
    s[0, 0, u, c * n + u] = 1
    return torch.from_numpy(s).bfloat16()


# numpy models of the device math (the host tests prove them equal to the old masks / rows; the device ops are ``eq`` / ``ge`` / ``multiply`` / a one-hot ``matmul``)
def derive_rot(slot9: torch.Tensor) -> list:
    """The 9 rotated one-hot masks the device derives (``ttnn.eq(slot9, C_o)``): [9, 1, 32, 1] bf16 each (the pad columns of a real TILE tensor differ: only column 0 is read, by the column broadcast)."""
    return [(slot9 == rot_const(o)).bfloat16() for o in range(SLOTS)]


def derive_writes(rot: list, adv32: torch.Tensor, w: int) -> list:
    """Write mask of row c: row 0 = ``rot[0]``; c >= 1 = ``rot[c % 9] * (adv32 >= c + 1)`` (the device: ``ge`` + broadcast ``multiply``)."""
    return [rot[0]] + [rot[c % SLOTS] * (adv32 >= float(c + 1)).bfloat16() for c in range(1, w)]


def select_rows(packed: torch.Tensor, c: int, n: int) -> torch.Tensor:
    """``S_c @ P`` in fp32 (what the HiFi4 / fp32-accumulate matmul computes: one 1.0 product per output element, the rest exact zeros): [32, C] of the lanes of call c."""
    return (
        select_matrix(c, n, packed.shape[-2]).float().reshape(ROWS, -1) @ packed.float().reshape(packed.shape[-2], -1)
    ).bfloat16()


# ---- QWEN4_WIDE_PLE_BATCH (D-732): ONE PLE pass over the compact rows -----------------------------------------------------------------------------------
ENV_PLE_BATCH = "QWEN4_WIDE_PLE_BATCH"


PLE_BATCH_DEFAULT = True  # D-733 follow-up: measured on silicon (G1 v5: ids bit-identical, P(W=8) 3273 -> 482 us, loop wall -3.5 / -2.9 ms): the wide default; =0 is the escape hatch


def ple_batch(env=None) -> bool:
    """``QWEN4_WIDE_PLE_BATCH`` 0 | 1 (unset = 1): the W PLE calls of a verify round as ONE ``PleDevice.step`` over the W x B compact rows (row ``j B + u``), the conv taps / stash by row-gather matmuls (``wide_ple_batch.py``).  ``0`` = the per-call ``ple_vk`` path."""
    raw = str((os.environ if env is None else env).get(ENV_PLE_BATCH, "")).strip().lower()
    mode = {"": PLE_BATCH_DEFAULT, "0": False, "off": False, "1": True, "on": True}.get(raw)
    if mode is None:
        raise ValueError(f"{ENV_PLE_BATCH} must be 0 or 1, got {raw!r}")
    return mode


def slot9_carrier_host(pos, w: int, slot_offset: int = 0, rows: int = ROWS) -> torch.Tensor:
    """[9, 1, rows, 1] bf16 (rows = 32 unless K-V's multi-tile round): row ``j B + u`` (j < w) = the slot ``(pos[u] + slot_offset) % 9`` of user u's position (the slot x_{t-9} lives in), -1 on every other row (no slot matches)."""
    pos = np.asarray(pos, dtype=np.int64)
    n = pos.size
    if w * n > rows:
        raise ValueError(f"{n} users x {w} rows exceed the {rows} compact rows")
    col = np.full(rows, -1.0, dtype=np.float32)
    col[: w * n] = np.tile((pos + int(slot_offset)) % SLOTS, w)
    return torch.from_numpy(np.broadcast_to(col.reshape(1, 1, rows, 1), (SLOTS, 1, rows, 1)).copy()).bfloat16()


def tap_const(i: int, n: int, rows: int = ROWS) -> torch.Tensor:
    """[9, 1, 32, 1] bf16 ``K_i[s, 0, r, 0]``: ``slot9_carrier == K_i`` is the one-hot of slot ``(slot + j + 3 i) % 9`` for the ring rows of tap i (call j = r // n reads the position p + j - 9 + 3 i, a ring slot while
    ``j + 3 i < 9``), and 9 (never equal to a slot or to -1) for the rows whose tap is a row of the same round."""
    s = np.arange(SLOTS)[:, None]
    j = np.arange(rows)[None, :] // n
    k = np.where(j + DIL * i < SLOTS, (s - j - DIL * i) % SLOTS, SLOTS).astype(np.float32)
    return torch.from_numpy(k.reshape(SLOTS, 1, rows, 1)).bfloat16()


def bcast_matrix(n: int, rows: int = ROWS) -> torch.Tensor:
    """[rows, 32] bf16 ``Bc[r, r % n] = 1``: ``Bc @ ring_row`` repeats the lane rows 0 .. n - 1 over every compact group (row ``j n + u`` = lane u)."""
    m = torch.zeros(rows, ROWS)
    r = torch.arange(rows)
    m[r, r % n] = 1
    return m.bfloat16()


def shift_back_matrix(back: int, n: int, rows: int = ROWS) -> torch.Tensor:
    """[rows, rows] bf16 ``S[r, r - back n] = 1`` (r >= back n): ``S @ xn`` = the normalised row of call ``j - back`` in the rows of call j (zero for j < back): the same-round conv tap.
    Multi-tile: block (t, t') of 32 x 32 is non-zero only for t' <= t (``tile_blocks``): a tap may read a row of the PREVIOUS tile.
    """
    m = torch.zeros(rows, rows)
    r = torch.arange(back * n, rows)
    m[r, r - back * n] = 1
    return m.bfloat16()


def live_col(rows: int, total: int = ROWS) -> torch.Tensor:
    """[1, 1, total, 1] bf16 (total = 32 unless multi-tile): 1 on the compact rows < ``rows``, 0 on the dead rows (the per-call path zeroes them)."""
    c = torch.zeros(1, 1, total, 1)
    c[:, :, :rows] = 1
    return c.bfloat16()


def same_round_taps(w: int) -> tuple:
    """Taps i whose call rows j < w include a same-round source (``j >= 9 - 3 i``): the shift matrices a width needs."""
    return tuple(i for i in range(3) if SLOTS - DIL * i < w)


# numpy models of the batched device math (the host tests prove them equal to the per-call taps / stash)
def batched_ring_taps(ring: torch.Tensor, slot9c: torch.Tensor, n: int) -> list:
    """The ring part of the three taps, [4, rows, H] each (rows = ``slot9c.shape[-2]``): ``rep = Bc @ ring`` (per slot and stream), ``sum_s rep[s] * (slot9c == K_i)[s]``."""
    rows = int(slot9c.shape[-2])
    bc = bcast_matrix(n, rows).float()
    rep = torch.einsum("rl,sklh->skrh", bc, ring.float())
    return [(rep * (slot9c == tap_const(i, n, rows)).float()).sum(0) for i in range(3)]


def batched_taps(ring: torch.Tensor, slot9c: torch.Tensor, xn: torch.Tensor, n: int, w: int) -> list:
    """The three conv taps of the compact rows: the ring part + ``S_back @ xn`` where the tap is a row of the same round, [4, 32, H] each."""
    out = batched_ring_taps(ring, slot9c, n)
    for i in same_round_taps(w):
        out[i] = out[i] + torch.einsum(
            "rl,klh->krh", shift_back_matrix(SLOTS - DIL * i, n, int(xn.shape[-2])).float(), xn.float()
        )
    return out


def batched_stash(xn: torch.Tensor, c: int, n: int) -> torch.Tensor:
    """``stash_buf[c]`` = ``S_c @ xn``: the normalised rows of call c in the lanes 0 .. n - 1 (zero elsewhere; call 0 is ``xn`` itself)."""
    if c == 0:
        return xn.float()[:, :ROWS]  # the lanes 0 .. n - 1 are rows 0 .. n - 1 (tile 0 of a multi-tile xn)
    return torch.einsum("rl,klh->krh", select_matrix(c, n, int(xn.shape[-2])).float().reshape(ROWS, -1), xn.float())


# ---- QWEN4_WIDE_COMMIT_BATCH (D-734): the commit's ring write as ONE gather matmul + ONE where -------------------------------------------------------------------
ENV_COMMIT_BATCH = "QWEN4_WIDE_COMMIT_BATCH"


COMMIT_BATCH_DEFAULT = (
    True  # D-737: ON since the G1 v6 window (D-736: ids bit-identical, commit trace 629 -> 350 us at W = 8)
)


def commit_batch(env=None) -> bool:
    """``QWEN4_WIDE_COMMIT_BATCH`` 0 | 1 (default 1 since D-737; ``0`` / ``off`` = the per-call where chain, the escape hatch): the commit trace's W ``where(write_mask[c], stash_buf[c], ring)`` as ``ring = where(any, G @ xn, ring)`` (``wide_ple_batch.CommitBatch``).  It gathers from the batched PLE pass's xn, so it only applies when ``QWEN4_WIDE_PLE_BATCH`` is on (the unset default follows it; an explicit ``=1`` with the PLE batch off is refused by ``MtpWideModel``, see ``commit_batch_explicit``)."""
    raw = str((os.environ if env is None else env).get(ENV_COMMIT_BATCH, "")).strip().lower()
    mode = {"": COMMIT_BATCH_DEFAULT, "0": False, "off": False, "1": True, "on": True}.get(raw)
    if mode is None:
        raise ValueError(f"{ENV_COMMIT_BATCH} must be 0 or 1, got {raw!r}")
    return mode


def commit_batch_explicit(env=None) -> bool:
    """True when the flag is SET to 1 / on (a request, not the default): ``=1`` with ``QWEN4_WIDE_PLE_BATCH=0`` is a contradiction and is refused; unset with the PLE batch off just means no commit batch."""
    return commit_batch(env) and str((os.environ if env is None else env).get(ENV_COMMIT_BATCH, "")).strip() != ""


def bcast_t_matrix(n: int, rows: int = ROWS) -> torch.Tensor:
    """[32, rows] bf16 ``BcT[l, r] = (r % n == l)`` for l < n: row l of the gather matrix picks the compact rows ``j n + l`` of lane l (the transpose of ``bcast_matrix``)."""
    return bcast_matrix(n, rows).t().contiguous()


def commit_masks_host(pos, adv, w: int, rows: int = ROWS) -> tuple:
    """The two per-round commit tensors of ``QWEN4_WIDE_COMMIT_BATCH`` (both from ``write_slots``: the slots the old write masks one-hot):
    ``wrow`` [9, 1, 1, 32] bf16 ``wrow[s, 0, 0, j B + u] = 1`` iff call j writes the slot s of lane u (row layout: broadcast along the gather matrix's rows), ``anyc`` [9, 1, 32, 1] bf16 ``anyc[s, 0, u, 0] = 1`` iff ANY call
    writes the slot s of lane u (the ``where`` condition; the slots of one lane are distinct: w <= 8 < 9)."""
    slots = write_slots(w, pos, adv)  # [w, B]
    n = slots.shape[1]
    if w * n > rows:
        raise ValueError(f"{n} users x {w} rows exceed the {rows} compact rows")
    wrow = np.zeros((SLOTS, 1, 1, rows), dtype=np.float32)
    anyc = np.zeros((SLOTS, 1, ROWS, 1), dtype=np.float32)
    c, u = np.nonzero(slots >= 0)
    wrow[slots[c, u], 0, 0, c * n + u] = 1
    anyc[slots[c, u], 0, u, 0] = 1
    return torch.from_numpy(wrow).bfloat16(), torch.from_numpy(anyc).bfloat16()


def batched_commit(
    ring: torch.Tensor, xn: torch.Tensor, wrow: torch.Tensor, anyc: torch.Tensor, n: int
) -> torch.Tensor:
    """numpy model of the device math: ``G[s, l, r] = BcT[l, r] * wrow[s, r]``, ``U[s, k, l] = sum_r G[s, l, r] xn[k, r]`` (one 1.0 product per element: exact), ``ring' = where(anyc, U, ring)``; ring [9, 4, 32, H], xn [4, 32, H]."""
    g = bcast_t_matrix(n, int(xn.shape[-2])).float()[None] * wrow.float().reshape(SLOTS, 1, -1)
    u = torch.einsum("slr,krh->sklh", g, xn.float())
    return torch.where(anyc.float() > 0, u, ring.float())


# ---- K-V (D-796, QWEN4_K7_ROWS): the same matrices over 64 / 128 compact rows, as the 32 x 32 blocks one tile of the device chain runs ---------------------------------
def tile_blocks(m: torch.Tensor) -> dict:
    """A 2-D matrix ``[A, B]`` (both multiples of 32) -> ``{(i, j): block [32, 32]}`` of its NON-zero 32 x 32 blocks.  ``(m @ x)[32 i : 32 i + 32] = sum_j block[i, j] @ x[32 j : 32 j + 32]``: a multi-tile round
    runs every row-wise op per 32-row tile and every row-mixing matrix (``bcast`` / ``shift_back`` / ``select`` / ``bcast_t``) as these blocks.
    """
    m = m.float()
    if m.ndim != 2 or m.shape[0] % ROWS or m.shape[1] % ROWS:
        raise ValueError(f"tile_blocks takes a 2-D matrix in whole 32-row tiles, got {tuple(m.shape)}")
    out = {}
    for i in range(m.shape[0] // ROWS):
        for j in range(m.shape[1] // ROWS):
            b = m[ROWS * i : ROWS * (i + 1), ROWS * j : ROWS * (j + 1)]
            if b.any():
                out[(i, j)] = b.clone()
    return out


def apply_blocks(blocks: dict, x: torch.Tensor, out_tiles: int) -> torch.Tensor:
    """``(m @ x)`` from ``tile_blocks(m)``; ``x`` [..., rows, H] (rows = 32 x the column tiles): the sum over column tiles of block matmuls, per output tile (bit-equal to the dense matmul for the 0/1 matrices above)."""
    h = x.shape[-1]
    out = torch.zeros(*x.shape[:-2], ROWS * out_tiles, h)
    for (i, j), b in blocks.items():
        out[..., ROWS * i : ROWS * (i + 1), :] += torch.einsum(
            "rl,...lh->...rh", b, x[..., ROWS * j : ROWS * (j + 1), :].float()
        )
    return out
