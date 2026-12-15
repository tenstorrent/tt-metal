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
    """``stage`` int16 [32, C] (persistent): compact row ``j n + u`` = ``rows[u, j]`` (the verify ids' layout), the rest zero; returns ``stage``."""
    n, w, c = rows.shape
    if w * n > ROWS:
        raise ValueError(f"{n} users x {w} rows exceed the {ROWS} lanes of the PLE row tensor")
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


def select_matrix(c: int, n: int) -> torch.Tensor:
    """[1, 1, 32, 32] bf16 ``S_c[u, c n + u] = 1`` (u < n): ``S_c @ P`` picks the compact rows of call c into the lanes 0 .. n - 1 (the layout of the old per-call PLE row buffer)."""
    s = np.zeros((1, 1, ROWS, ROWS), dtype=np.float32)
    u = np.arange(n)
    if c * n + n > ROWS:
        raise ValueError(f"call {c} x {n} users does not fit the {ROWS} compact rows")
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
    return (select_matrix(c, n).float().reshape(ROWS, ROWS) @ packed.float().reshape(ROWS, -1)).bfloat16()
