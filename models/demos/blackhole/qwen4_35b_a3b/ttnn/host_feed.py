# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP7a: the host side of the per-round QSA feeds of the V2 round, vectorised.

``StepInputs.host_lanes`` (qsa_stock.py) is the reference: 21 tables per pair, built with python loops over the lanes (~260 us per pair at B = 8).  Two facts make it cheap:

* the chain the V2 round runs (fused + idx_tail + idx_fast + kv_mode "row", the ``QWEN4_QSA_FAST`` default) reads only 8 of the 21 tables every round (``used_inputs``): ``cos`` / ``sin``,
  ``cosb32`` / ``sinb32``, ``it_pos``, ``keep_bits`` / ``fill``, ``mt_row``.  The other 13 (the legacy one-hot ring / slab inputs, ``cosb`` / ``sinb``, ``neg_mask`` with ``seg_mask``, ``row_mask``
  with ``mask_out`` off, ``ring_slot`` with ``idx_tail``; ``mt_hit`` is shape-checked by ``qsa_block._position_inputs`` but "never read") keep the values of the first feed;
* ``keep_bits`` / ``fill`` (266 KB each) are rows of two constant templates (``done_tok`` = ``ratio * min(blocks, topk)`` selects the row) plus at most ``ratio - 1`` tail entries per lane.

``LaneTables(si, names)(lane_pos)`` returns the same ``name -> (torch tensor, ttnn dtype, layout)`` dict as ``si.host_lanes(lane_pos)`` for ``names`` (bit-exact: tests/test_host_feed.py).
"""

from __future__ import annotations

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import NEG, SENT, TILE, StepInputs

# every name ``LaneTables`` can build (all of them are bit-exact with ``StepInputs.host_lanes``)
SUPPORTED = frozenset(
    {"cos", "sin", "cosb32", "sinb32", "it_pos", "keep_bits", "fill", "mt_row", "neg_mask", "row_mask"}
)


def used_inputs(chain) -> frozenset | None:
    """The step-input names ``chain`` (a ``QsaChipStock``) reads in EVERY round, or None when its configuration is not the one analysed here (then every table is fed)."""
    if not (chain.fused and chain.idx_tail and chain.idx_fast and chain.kv_mode == "row"):
        return None
    names = {"cos", "sin", "cosb32", "sinb32", "it_pos", "keep_bits", "fill", "mt_row"}
    if not chain.seg_mask:
        names.add("neg_mask")  # mask_topk adds it to the scores (seg_mask: segment_rows applied the length mask)
    if chain.mask_out:
        names.add("row_mask")  # f_out_proj multiplies by it
    return frozenset(names)


class LaneTables:
    """Vectorised ``StepInputs.host_lanes`` restricted to ``names`` (a subset of ``SUPPORTED``)."""

    def __init__(self, si: StepInputs, names):
        names = frozenset(names)
        if not names <= SUPPORTED:
            raise ValueError(f"unsupported step inputs {sorted(names - SUPPORTED)}")
        s = si.s
        self.si, self.names, self.s = si, names, s
        self.r0, self.rpu = si.row0, si.rpu
        self.nl, self.nlive = s.users * si.rpu, si.live * si.rpu
        self.ratio, self.topk, self.ctx, self.width = s.ratio, s.topk, s.ctx, s.sel_width
        self.cos16, self.sin16 = si.cos.bfloat16(), si.sin.bfloat16()
        self.rows = np.arange(self.r0, self.r0 + self.nlive)
        self.user = np.arange(self.nlive) // self.rpu  # the user of every live lane
        self.pool_user = (
            np.arange(self.nl) // self.rpu
        )  # ... of every pool lane (dead pool lanes write their own private slots)
        if names & {"keep_bits", "fill"}:
            cols = np.arange(self.width)
            done = self.ratio * np.arange(self.topk + 1)  # done_tok of 0 .. topk complete blocks
            below = cols[None, :] < done[:, None]
            self.keep_t = np.vstack([np.where(below, SENT, 0), np.zeros((1, self.width))]).astype(
                np.uint32
            )  # row topk + 1 = dead row (= row 0)
            dead = np.full((1, self.width), SENT)
            dead[0, 0] = self.ctx - 1  # the one all-zero KV row
            self.fill_t = np.vstack([np.where(below, 0, SENT), dead]).astype(np.uint32)

    def __call__(self, lane_pos) -> dict:
        s, r0, nlive, ratio, ctx = self.s, self.r0, self.nlive, self.ratio, self.ctx
        lp = np.asarray([int(p) for p in lane_pos], dtype=np.int64)
        if lp.size != nlive:
            raise ValueError(
                f"need {nlive} lane positions ({self.si.live} live users x {self.rpu} rows), got {lp.size}"
            )
        if ((lp < 0) | (lp >= ctx - 1)).any():
            raise ValueError(
                f"lane positions must be in 0..{ctx - 2} (row ctx - 1 is the all-zero dead-lane row): {[int(p) for p in lp]}"
            )
        names, bf, u32 = self.names, ttnn.bfloat16, ttnn.uint32
        P = np.zeros(TILE, dtype=np.int64)
        P[r0 : r0 + nlive] = lp
        out = {}
        length = lp + 1
        cb = length // ratio  # complete blocks of every live lane
        if names & {"cos", "sin", "cosb32", "sinb32"}:
            Pt = torch.from_numpy(P)
            Pb = torch.from_numpy((P // ratio) * ratio)
            if "cos" in names:
                out["cos"] = (self.cos16[Pt].reshape(1, 1, TILE, -1).contiguous(), bf, ttnn.TILE_LAYOUT)
            if "sin" in names:
                out["sin"] = (self.sin16[Pt].reshape(1, 1, TILE, -1).contiguous(), bf, ttnn.TILE_LAYOUT)
            if "cosb32" in names:
                out["cosb32"] = (self.cos16[Pb].reshape(1, 1, TILE, -1).contiguous(), bf, ttnn.TILE_LAYOUT)
            if "sinb32" in names:
                out["sinb32"] = (self.sin16[Pb].reshape(1, 1, TILE, -1).contiguous(), bf, ttnn.TILE_LAYOUT)
        if "it_pos" in names:
            out["it_pos"] = (torch.from_numpy(P.astype(np.uint32)).reshape(1, 1, 1, TILE), u32, ttnn.ROW_MAJOR_LAYOUT)
        if names & {"keep_bits", "fill"}:
            nb = self.topk + 1
            blocks = np.minimum(cb, self.topk)
            if "keep_bits" in names:
                ki = np.full(TILE, nb)
                ki[self.rows] = blocks
                out["keep_bits"] = (
                    torch.from_numpy(self.keep_t[ki]).reshape(1, 1, TILE, -1),
                    u32,
                    ttnn.ROW_MAJOR_LAYOUT,
                )
            if "fill" in names:
                fi = np.full(TILE, nb)
                fi[self.rows] = blocks
                fill = self.fill_t[fi]
                done, tail_start, tail = ratio * blocks, ratio * cb, length - ratio * cb
                for j in range(
                    ratio - 1
                ):  # the tokens of the incomplete block: fill[r, done + j] = KV row of (user, tail_start + j)
                    m = tail > j
                    fill[self.rows[m], done[m] + j] = tail_start[m] + j + self.user[m] * ctx
                out["fill"] = (torch.from_numpy(fill).reshape(1, 1, TILE, -1), u32, ttnn.ROW_MAJOR_LAYOUT)
        if "mt_row" in names:
            rows_abs = np.zeros(TILE, dtype=np.int64)
            rows_abs[r0 : r0 + self.nl] = self.pool_user * ctx + P[r0 : r0 + self.nl]
            out["mt_row"] = (
                torch.from_numpy(rows_abs.astype(np.uint32)).reshape(1, 1, 1, TILE),
                u32,
                ttnn.ROW_MAJOR_LAYOUT,
            )
        if "neg_mask" in names:
            neg = np.full((TILE, s.block_rows), NEG, dtype=np.float32)  # dead rows: everything masked
            neg[self.rows] = np.where(np.arange(s.block_rows)[None, :] >= cb[:, None], NEG, 0.0)
            out["neg_mask"] = (torch.from_numpy(neg).reshape(1, 1, TILE, -1).bfloat16(), bf, ttnn.ROW_MAJOR_LAYOUT)
        if "row_mask" in names:
            rowmask = np.zeros(TILE, dtype=np.float32)
            rowmask[r0 : r0 + nlive] = 1
            out["row_mask"] = (torch.from_numpy(rowmask).reshape(1, 1, TILE, 1).bfloat16(), bf, ttnn.TILE_LAYOUT)
        return out
