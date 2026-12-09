# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP7a: the host side of the per-round QSA feeds of the V2 round, vectorised.

``StepInputs.host_lanes`` (qsa_stock.py) is the reference: 21 tables per pair, built with python loops over the lanes (~260 us per pair at B = 8).  Two facts make it cheap:

* the chain the V2 round runs (fused + idx_tail + idx_fast + kv_mode "row", the ``QWEN4_QSA_FAST`` default) reads only 8 of the 21 tables every round (``used_inputs``): ``cos`` / ``sin``,
  ``cosb32`` / ``sinb32``, ``it_pos``, ``keep_bits`` / ``fill``, ``mt_row``.  The other 13 (the legacy one-hot ring / slab inputs, ``cosb`` / ``sinb``, ``neg_mask`` with ``seg_mask``, ``row_mask``
  with ``mask_out`` off, ``ring_slot`` with ``idx_tail``; ``mt_hit`` is shape-checked by ``qsa_block._position_inputs`` but "never read") keep the values of the first feed;
* ``keep_bits`` / ``fill`` (266 KB each) are rows of two constant templates (``done_tok`` = ``ratio * min(blocks, topk)`` selects the row) plus at most ``ratio - 1`` tail entries per lane.

``LaneTables(si, names)(lane_pos)`` returns the same ``name -> (torch tensor, ttnn dtype, layout)`` dict as ``si.host_lanes(lane_pos)`` for ``names`` (bit-exact: tests/test_host_feed.py).

K-split chain (``LaneTables(si, names, ks=KSplit)``, stage C / K4): ``QsaChipStock.ksplit_host`` turns the [32, 2112] ``keep_bits`` / ``fill`` into the [rows, 2048 / k + 64] tables of the virtual rows with python loops
over lanes x k and int64 round trips, ~215 us per call at B = 4 (K = 8) and once per DEVICE (4 per round): the +0.90 ms host lane_pos of D-160 that made the K-split wall-negative.  The virtual-row tables
are as position-only as the rest: virtual row (lane, s) holds ``lead = clip(done - s * bc, 0, bc)`` leading SENT / zero entries (a row of two constant templates) plus at most ``ratio - 1`` tail tokens, so
they are built directly from the templates (a gather + a few scatters, ~15-25 us per pair, 2 pairs per round).  The result is a ``Ready`` dict that ``ksplit_host`` passes through; bit-exact with
``ksplit_host(host_lanes(lane_pos))`` (tests/test_host_feed_no_device.py::test_ksplit_tables_bit_exact).
"""

from __future__ import annotations

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import NEG, SENT, TILE, StepInputs

# every name ``LaneTables`` can build (all of them are bit-exact with ``StepInputs.host_lanes``)
SUPPORTED = frozenset(
    {"cos", "sin", "cosb32", "sinb32", "it_pos", "keep_bits", "fill", "mt_row", "neg_mask", "row_mask"}
)


SUPPORTED_EXTRA = frozenset(
    {"it_tile", "valid_rows", "bound"}
)  # IDX: tile row of the paged index writer (no ``host_lanes`` counterpart: the static slab computes it in the kernel), the scorer's per-lane complete blocks and its live bound
PIDX_NAMES = frozenset(
    {"it_tile", "valid_rows", "bound"}
)  # the step inputs a chain with a paged index (``chain.pidx``) reads on top of the 8 tables


def used_inputs(chain) -> frozenset | None:
    """The step-input names ``chain`` (a ``QsaChipStock``) reads in EVERY round, or None when its configuration is not the one analysed here (then every table is fed)."""
    if not (chain.fused and chain.idx_tail and chain.idx_fast and chain.kv_mode == "row"):
        return None
    names = {"cos", "sin", "cosb32", "sinb32", "it_pos", "keep_bits", "fill", "mt_row"}
    if not chain.seg_mask:
        names.add("neg_mask")  # mask_topk adds it to the scores (seg_mask: segment_rows applied the length mask)
    if chain.mask_out:
        names.add("row_mask")  # f_out_proj multiplies by it
    if getattr(chain, "pidx", None) is not None:
        names |= PIDX_NAMES  # IDX: writer tile ids + the scorer's valid rows / bound
    return frozenset(names)


class Ready(dict):
    """A step-input dict whose ``keep_bits`` / ``fill`` are ALREADY the K-split virtual-row tables: ``QsaChipStock.ksplit_host`` returns it unchanged."""

    ks_ready = True


_SPLIT_TEMPLATES: dict = {}


def _split_templates(bc: int):
    """(keep, fill) [bc + 1, bc] uint32: row j = j leading SENT (keep) / 0 (fill) entries, then 0 (keep) / SENT (fill): the body of a virtual row with ``lead`` = j."""
    t = _SPLIT_TEMPLATES.get(bc)
    if t is None:
        below = np.arange(bc)[None, :] < np.arange(bc + 1)[:, None]
        t = _SPLIT_TEMPLATES[bc] = (
            np.where(below, SENT, 0).astype(np.uint32),
            np.where(below, 0, SENT).astype(np.uint32),
        )
    return t


class LaneTables:
    """Vectorised ``StepInputs.host_lanes`` restricted to ``names`` (a subset of ``SUPPORTED``); ``ks`` (a ``KSplit`` over exactly the live lanes) makes ``keep_bits`` / ``fill`` the K-split tables."""

    def __init__(self, si: StepInputs, names, ks=None):
        names = frozenset(names)
        if not names <= SUPPORTED | SUPPORTED_EXTRA:
            raise ValueError(f"unsupported step inputs {sorted(names - SUPPORTED - SUPPORTED_EXTRA)}")
        s = si.s
        self.si, self.names, self.s = si, names, s
        if ks is not None and not (
            ks.lanes == si.live * si.rpu and s.sel_width == ksp.BODY + ksp.TAIL and (names & {"keep_bits", "fill"})
        ):
            raise ValueError(
                f"K-split tables need ks.lanes == live lanes ({si.live * si.rpu}), selection width {ksp.BODY + ksp.TAIL} (pad 2112) and keep_bits / fill: {ks}, {s.sel_width}"
            )
        self.ks = ks
        self.r0, self.rpu = si.row0, si.rpu
        self.nl, self.nlive = s.users * si.rpu, si.live * si.rpu
        self.ratio, self.topk, self.ctx, self.width = s.ratio, s.topk, s.ctx, s.sel_width
        self.rm = s.rm  # KV row addressing (``kv_rows``): static slab or paged
        self.cos16, self.sin16 = si.cos.bfloat16(), si.sin.bfloat16()
        self.rows = np.arange(self.r0, self.r0 + self.nlive)
        self.user = np.arange(self.nlive) // self.rpu  # the user of every live lane
        self.pool_user = (
            np.arange(self.nl) // self.rpu
        )  # ... of every pool lane (dead pool lanes write their own private slots)
        if names & {"keep_bits", "fill"} and ks is None:
            cols = np.arange(self.width)
            done = self.ratio * np.arange(self.topk + 1)  # done_tok of 0 .. topk complete blocks
            below = cols[None, :] < done[:, None]
            self.keep_t = np.vstack([np.where(below, SENT, 0), np.zeros((1, self.width))]).astype(
                np.uint32
            )  # row topk + 1 = dead row (= row 0)
            dead = np.full((1, self.width), SENT)
            dead[0, 0] = self.rm.zero  # the one all-zero KV row
            self.fill_t = np.vstack([np.where(below, 0, SENT), dead]).astype(np.uint32)

    def __call__(self, lane_pos, rope_shift=None) -> dict:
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
        act = self.rm.active(
            self.user
        )  # request liveness of every live lane (paged: idle / released / not decoding lanes are dead rows; static: all True)
        length = np.where(act, lp + 1, 0)
        cb = length // ratio  # complete blocks of every live lane (an inactive lane has none and no tail)
        if names & {"cos", "sin", "cosb32", "sinb32"}:
            Pr, Pbr = (
                P,
                (P // ratio) * ratio,
            )  # the rows the RoPE tables are read at (``rope_shift``: image requests, rows of P - S / block start - S; None = the text path)
            if rope_shift is not None:
                S = np.zeros(TILE, dtype=np.int64)
                S[r0 : r0 + nlive] = [int(v) for v in rope_shift]
                Pr, Pbr = P - S, Pbr - S
                if (S < 0).any() or (Pbr < 0).any():
                    raise ValueError(
                        f"rope shift must be 0 <= S <= block start of the lane position: S {S[r0 : r0 + nlive].tolist()}, lanes {lp.tolist()}"
                    )
            Pt = torch.from_numpy(Pr)
            Pb = torch.from_numpy(Pbr)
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
        if self.ks is not None:  # K-split chain: the virtual-row tables, straight from the templates
            keep_v, fill_v = self._split_tables(cb, length)
            out["keep_bits"] = (torch.from_numpy(keep_v).reshape(1, 1, self.ks.rows, -1), u32, ttnn.ROW_MAJOR_LAYOUT)
            out["fill"] = (torch.from_numpy(fill_v).reshape(1, 1, self.ks.rows, -1), u32, ttnn.ROW_MAJOR_LAYOUT)
        elif names & {"keep_bits", "fill"}:
            nb = self.topk + 1
            blocks = np.minimum(cb, self.topk)
            if "keep_bits" in names:
                ki = np.full(TILE, nb)
                ki[self.rows] = np.where(act, blocks, nb)  # an inactive lane selects the dead row = the one zero KV row
                out["keep_bits"] = (
                    torch.from_numpy(self.keep_t[ki]).reshape(1, 1, TILE, -1),
                    u32,
                    ttnn.ROW_MAJOR_LAYOUT,
                )
            if "fill" in names:
                fi = np.full(TILE, nb)
                fi[self.rows] = np.where(act, blocks, nb)
                fill = self.fill_t[fi]
                done, tail_start, tail = ratio * blocks, ratio * cb, length - ratio * cb
                for j in range(
                    ratio - 1
                ):  # the tokens of the incomplete block: fill[r, done + j] = KV row of (user, tail_start + j)
                    m = tail > j
                    fill[self.rows[m], done[m] + j] = self.rm.rows(self.user[m], tail_start[m] + j)
                out["fill"] = (torch.from_numpy(fill).reshape(1, 1, TILE, -1), u32, ttnn.ROW_MAJOR_LAYOUT)
        if "mt_row" in names:
            rows_abs = np.zeros(TILE, dtype=np.int64)
            live_pool = (np.arange(self.nl) < nlive) & self.rm.active(self.pool_user)
            rows_abs[r0 : r0 + self.nl] = self.rm.write_rows(self.pool_user, P[r0 : r0 + self.nl], live_pool)
            out["mt_row"] = (
                torch.from_numpy(rows_abs.astype(np.uint32)).reshape(1, 1, 1, TILE),
                u32,
                ttnn.ROW_MAJOR_LAYOUT,
            )
        if "it_tile" in names:  # rows outside the pool lanes never write an index row: tile 0 (the scratch page)
            tile = np.zeros(TILE, dtype=np.int64)
            live_pool = (np.arange(self.nl) < nlive) & self.rm.active(self.pool_user)
            tile[r0 : r0 + self.nl] = self.rm.idx_tile(self.pool_user, P[r0 : r0 + self.nl], live_pool)
            out["it_tile"] = (
                torch.from_numpy(tile.astype(np.uint32)).reshape(1, 1, 1, TILE),
                u32,
                ttnn.ROW_MAJOR_LAYOUT,
            )
        if (
            "valid_rows" in names
        ):  # IDX scorer: complete blocks of every POOL lane row (an inactive / dead lane has none: its whole row is masked)
            vr = np.zeros(self.nl, dtype=np.int64)
            vr[: self.nlive] = cb
            out["valid_rows"] = (torch.from_numpy(vr.astype(np.uint32)).reshape(self.nl, 1), u32, ttnn.ROW_MAJOR_LAYOUT)
        if (
            "bound" in names
        ):  # IDX scorer: columns in use this step (one value per chip), floored at the scorer's minimum, capped at the padded row width
            from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx

            width = paged_idx.s1_width(s.block_rows)
            bd = min(max(int(cb.max(initial=0)), paged_idx.MIN_BOUND), width)
            out["bound"] = (
                torch.tensor([[bd]], dtype=torch.int64).to(torch.uint32).reshape(1, 1),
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
        return out if self.ks is None else Ready(out)

    def _split_tables(self, cb, length):
        """``ksp.split_tables`` of the K=1 tables ``host_lanes`` would build, without building them: ``cb`` / ``length`` = complete blocks / context length of every live lane (the lane l = virtual
        rows l * k .. l * k + k - 1).  Row (l, s): body = ``lead`` leading SENT / 0 entries (templates), the tail tokens of the incomplete block (<= ratio - 1, at columns done + j: the split holding
        that column, or the tail columns of the last split when done == 2048), the F-1 dummy key (ctx - 1) in every EMPTY row.
        """
        ks, ratio, ctx = self.ks, self.ratio, self.ctx
        k, bc, lanes, rows, cols = ks.k, ks.body_cols, ks.lanes, ks.rows, ks.cols
        kt, ft = _split_templates(bc)
        done = ratio * np.minimum(cb, self.topk)  # tokens taken from the top-k blocks, per lane
        lane = np.arange(lanes)
        lead = np.clip(done[:, None] - np.arange(k)[None, :] * bc, 0, bc).reshape(rows)
        keep_v = np.zeros((rows, cols), dtype=np.uint32)
        fill_v = np.full((rows, cols), SENT, dtype=np.uint32)
        keep_v[:, :bc] = kt[lead]
        fill_v[:, :bc] = ft[lead]
        tail, tail_start = length - ratio * cb, ratio * cb
        for j in range(ratio - 1):
            m = tail > j
            g = done[m] + j  # column of the K = 1 row
            body = g < ksp.BODY
            v = lane[m] * k + np.where(body, g // bc, k - 1)
            c = np.where(body, g % bc, bc + g - ksp.BODY)
            fill_v[v, c] = self.rm.rows(self.user[m], tail_start[m] + j)
        empty = (fill_v == SENT).all(axis=1)
        keep_v[empty, 0] = 0
        fill_v[empty, 0] = self.rm.zero
        return keep_v, fill_v
