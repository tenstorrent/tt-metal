# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-724): the device half of ``QWEN4_WIDE_FEED`` (see ``wide_feed.py``): ``PleLaneRingH`` (``host``: the one-pass mask feed) and ``PleLaneRingD`` / ``PleRowsPacked`` (``dev``: masks and PLE call rows derived on device).
Not covered by a numeric device test here (the host tests prove the numpy models of the derivations equal the old buffers); the G1 v3 window's token gate is the check."""
from __future__ import annotations

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import ROWS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import DRAM, SLOTS, _dev, _upload
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_wide import PleLaneRingW


def _to_host(t: torch.Tensor):
    return ttnn.from_torch(t.bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


class PleLaneRingH(PleLaneRingW):
    """``QWEN4_WIDE_FEED=host``: the same uploads of the same masks into the same buffers as ``PleLaneRingW``, built in one vectorised pass, equal masks converted to a host tensor once per round."""

    def _upload_masks(self, masks: torch.Tensor, slots: np.ndarray, bufs: list) -> None:
        seen: dict = {}
        for k, buf in enumerate(bufs):
            key = slots[k].tobytes()
            host = seen.get(key)
            if host is None:
                host = seen[key] = _to_host(masks[k])
            ttnn.copy_host_to_device_tensor(host, buf)

    def set_feed(self, pos, w):
        """Launch side: the ring tap masks of the round + the write mask of row 0 (``set_taps`` + ``set_write0``; row 0's write slot ``pos % 9`` is tap (0, 0)'s mask: converted once)."""
        slots = np.concatenate(
            [WF.tap_slots(w, pos, self.slot_offset), (np.asarray(pos, dtype=np.int64) % SLOTS)[None]]
        )
        bufs = [self.tap_masks[c][i] for c, i in WF.ring_taps(w)] + [self.write_masks[0]]
        self._upload_masks(WF.onehot_batch(slots), slots, bufs)

    def set_taps(self, pos, w=None):
        w = self.W if w is None else w
        slots = WF.tap_slots(w, pos, self.slot_offset)
        self._upload_masks(WF.onehot_batch(slots), slots, [self.tap_masks[c][i] for c, i in WF.ring_taps(w)])

    def set_write_rows(self, pos, adv, w):
        """The commit's write masks of rows 1 .. w - 1 (row 0 was fed with the taps)."""
        slots = WF.write_slots(w, pos, adv)[1:]
        self._upload_masks(WF.onehot_batch(slots), slots, self.write_masks[1:w])


class PleLaneRingD(PleLaneRingW):
    """``QWEN4_WIDE_FEED=dev``: ``slot9`` / ``adv32`` are the only per-round mask uploads; ``tap`` reads the rotated masks ``rot[o]`` the first PLE call of the round derives (``derive_taps``, inside the stage trace), ``commit``
    derives the write masks (``derive_writes``, inside the commit trace) and runs the where-chain of ``PleLaneRingW``.
    """

    def __init__(self, mesh, B: int, W: int):
        super().__init__(mesh, B, W)
        z = lambda s: _dev(mesh, torch.zeros(s))  # noqa: E731
        self.slot9 = _dev(mesh, torch.full((SLOTS, 1, ROWS, 1), -1.0))
        self.adv32 = z((1, 1, ROWS, 1))
        self.consts = [_dev(mesh, WF.rot_const(o)) for o in range(SLOTS)]
        self.rot = [z((SLOTS, 1, ROWS, 1)) for _ in range(SLOTS)]
        self.gates = [None] + [z((1, 1, ROWS, 1)) for _ in range(1, W)]
        self.write_masks = [self.rot[0]] + self.write_masks[
            1:
        ]  # the write slot of row 0 is the slot of the position itself: rot[0]

    # ---- host feeds (one small upload each)
    def set_slots(self, pos):
        _upload(WF.slot9_host(pos), self.slot9)

    def set_adv32(self, adv):
        _upload(WF.adv32_host(adv), self.adv32)

    # ---- inside the traces
    def derive_taps(self):
        """The 9 rotations of the position's slot: ``rot[o][s, lane] = (s == (slot_lane + o) % 9)``; written in place (persistent outputs: the addresses a trace replays against stay fixed)."""
        for o in range(SLOTS):
            ttnn.eq(self.slot9, self.consts[o], output_tensor=self.rot[o])

    def derive_writes(self, w: int):
        for c in range(1, w):
            ttnn.ge(
                self.adv32, float(c + 1), output_tensor=self.gates[c]
            )  # row c is committed when the lane advances >= c + 1
            ttnn.multiply(self.rot[c % SLOTS], self.gates[c], output_tensor=self.write_masks[c])

    def tap(self, j: int):
        kind, src = self.kinds[self.call][j]
        if kind == "stash":  # x_{t-back} of this row is row ``src`` of THIS round: not in the ring yet
            return self.stash_buf[src]
        mask = self.rot[(self.call + WF.DIL * j + self.slot_offset) % SLOTS]
        prod = ttnn.multiply(self.ring, mask, memory_config=self.tap_mem)
        g = ttnn.sum(prod, dim=0, keepdim=True, memory_config=DRAM)
        ttnn.deallocate(prod)
        self._tmp.append(g)
        return g

    def commit(self, w=None):
        w = self.W if w is None else w
        self.derive_writes(w)
        super().commit(w)


class PleRowsPacked:
    """The PLE rows of the W calls as ONE compact tensor ``P`` [1, 1, 32, 2048] (row ``j B + u`` = row j of user u, one 128 KB upload) and the one-hot selections ``S_c`` that move call c's rows to the lanes 0 .. B - 1."""

    def __init__(self, mesh, B: int, W: int, hidden: int, select: bool = True):
        self.mesh, self.B, self.W, self.hidden = mesh, B, W, hidden
        self.packed = _dev(mesh, torch.zeros(1, 1, ROWS, hidden))
        self.sel = (
            [_dev(mesh, WF.select_matrix(c, B)) for c in range(W)] if select else []
        )  # D-732: the batched PLE pass reads ``packed`` whole
        self.stage = torch.zeros(ROWS, hidden, dtype=torch.int16)
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )  # a one-hot selection is exact: one 1.0 product per output element

    def upload(self, rows: np.ndarray) -> None:
        """``rows`` int16 [B, w, C] (the PLE gather, bf16 bits) -> the compact tensor."""
        WF.pack_rows(self.stage, rows)
        ttnn.copy_host_to_device_tensor(
            _to_host(self.stage.view(torch.bfloat16).reshape(1, 1, ROWS, self.hidden)), self.packed
        )

    def rows(self, c: int):
        """Call c's [1, 1, 32, 2048] row tensor (a fresh DRAM TILE tensor; the caller frees it)."""
        return ttnn.matmul(
            self.sel[c], self.packed, compute_kernel_config=self.ckc, memory_config=DRAM, dtype=ttnn.bfloat16
        )


class PleRowsPackedTiles(PleRowsPacked):
    """K-V (D-796): the compact PLE rows over ``tiles`` 32-row tiles: ``packed[t]`` = [1, 1, 32, 2048] (rows 32 t ..); one upload per tile.  The batched pass only (no per-call selections)."""

    def __init__(self, mesh, B: int, W: int, hidden: int, tiles: int):
        self.mesh, self.B, self.W, self.hidden, self.tiles = mesh, B, W, hidden, tiles
        self.packed = [_dev(mesh, torch.zeros(1, 1, ROWS, hidden)) for _ in range(tiles)]
        self.sel = []
        self.stage = torch.zeros(ROWS * tiles, hidden, dtype=torch.int16)

    def upload(self, rows: np.ndarray) -> None:
        """``rows`` int16 [B, w, C] -> the per-tile compact tensors."""
        WF.pack_rows(self.stage, rows)
        full = self.stage.view(torch.bfloat16)
        for t, buf in enumerate(self.packed):
            ttnn.copy_host_to_device_tensor(
                _to_host(full[ROWS * t : ROWS * (t + 1)].reshape(1, 1, ROWS, self.hidden)), buf
            )

    def rows(self, c: int):
        raise NotImplementedError("PleRowsPackedTiles: the batched PLE pass reads the compact tiles whole")
