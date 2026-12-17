# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-732): ``QWEN4_WIDE_PLE_BATCH=1``: the W PLE calls of a verify round as ONE ``PleDevice.step`` over the W x B compact rows.

The stage P of the wide round (``ple_vk``) runs ``PleDevice.step`` once per call c: call c moves the rows ``c B .. c B + B - 1`` of the residual to the lanes 0 .. B - 1 (``RowShiftK.up``, 9 ops: a per-stream slice + matmul +
concat), runs the ~31 ops of ``step`` on a 32-row tile of which B rows are live, moves the result back (``down``, 9 ops) and adds: 3.27 ms at W = 8 (420 us per call, G1 v4 ``stage_us``) against ~0.4 ms of one pass.
The calls do not depend on each other: every row's key / query / gate / ``xn`` is a function of that row's own PLE row and residual row; only the conv taps look at other rows (the ring of the previous positions, or ``xn`` of an
earlier row of the same round).  Every op of ``step`` but the taps and the stash is row-wise, so ONE ``step`` over the compact rows (the layout the whole round already uses: row ``j B + u`` = row j of user u) gives every row
the value the per-call path computes (the same program, the same row values: bit-equal, no accumulation order changes with the row).  This class is the ``lane_hook`` of that one call:

* ``tap(j)``        the ring part: ``rep = Bc @ ring`` repeats the lane rows of the [9, 4, 32, 2048] ring over the compact groups (ONE batched matmul over the 36 slot x stream tiles: ``a`` [9, 4, 32, 32] holds ``Bc`` in
                    every batch element, a one-hot product, exact), then ``sum_s rep[s] * M_i[s]`` with the per-row one-hot masks ``M_i = (slot9_carrier == K_i)`` (``wide_feed.tap_const``: tap i of call j reads slot
                    ``(slot + j + 3 i) % 9`` while ``j + 3 i < 9``); plus the same-round part ``S_back @ xn`` (``wide_feed.shift_back_matrix``; only the taps with ``9 - 3 i < w``: i = 2 from W = 4, i = 1 from W = 7).
* ``stash(xn)``     ``stash_buf[c]`` (the commit's ``where`` chain is UNCHANGED) = ``S_c @ xn`` for c = 1 .. w - 1 (one batched matmul each, written in place), ``stash_buf[0]`` = ``xn``.
* the dead rows (>= w B) of the result are zeroed like the per-call path does (``live``).
The commit trace, the write masks, the ring layout, the hc taps and the per-layer PLE rows are untouched (``CommitBatch``, D-734, is the opt-in change of the commit's ring write).  Not covered by a numeric device test in the host suite (the host tests prove the numpy models equal the per-call taps /
stash / ring state); the ttsim gate ``tests/perf/wide/ple_batch_sim.py`` and the G1 v5 window's cross-flag id gate are the checks.
"""
from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import ROWS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import DRAM, SLOTS, STREAMS, _dev, _upload


class PleBatch:
    """The ``lane_hook`` of the batched PLE pass.  ``ring`` = the model's ``PleLaneRingW`` (ring, stash_buf, tap_mem, slot_offset: the commit keeps using it); ``get_w()`` = the round's width."""

    wants_xn = True  # ``PleDevice.step`` hands the current ``xn`` to the hook before the taps

    def __init__(self, mesh, ring, B: int, W: int, get_w, xn_keep=None):
        if W * B > ROWS:
            raise ValueError(f"{B} users x {W} rows exceed the {ROWS} compact rows")
        self.mesh, self.ring, self.B, self.W, self.get_w = mesh, ring, B, W, get_w
        self.xn_keep = (
            xn_keep  # D-734: the compact xn kept for ``CommitBatch`` (the per-call stash buffers are then not written)
        )
        self.slot9c = _dev(mesh, torch.full((SLOTS, 1, ROWS, 1), -1.0))
        self.consts = [_dev(mesh, WF.tap_const(i, B)) for i in range(3)]
        rep = lambda m, *lead: _dev(mesh, m.float().reshape(1, 1, ROWS, ROWS).expand(*lead, ROWS, ROWS))  # noqa: E731
        self.bc = rep(WF.bcast_matrix(B), SLOTS, STREAMS)  # [9, 4, 32, 32]: batch-matched to the ring
        self.up = [None] + [
            rep(WF.select_matrix(c, B), 1, STREAMS) for c in range(1, W) if xn_keep is None
        ]  # [1, 4, 32, 32]
        self.shift = {i: rep(WF.shift_back_matrix(SLOTS - WF.DIL * i, B), 1, STREAMS) for i in WF.same_round_taps(W)}
        self.live = {w: _dev(mesh, WF.live_col(w * B)) for w in range(1, W + 1) if w * B < ROWS}
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )  # a one-hot selection is exact: one 1.0 product per output element
        self.xn, self._rep, self._masks, self._tmp = None, None, None, []

    # ---- host feed (one small upload per round)
    def set_slots(self, pos, w):
        _upload(WF.slot9_carrier_host(pos, w, self.ring.slot_offset), self.slot9c)

    # ---- the lane_hook of ``PleDevice.step``
    def _mm(self, a, b, out=None):
        return ttnn.matmul(
            a, b, memory_config=DRAM, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc, optional_output_tensor=out
        )

    def _begin(self):
        self._rep = self._mm(
            self.bc, self.ring.ring
        )  # [9, 4, 32, 2048]: the lane rows of every slot on every compact group
        self._masks = [ttnn.eq(self.slot9c, k, memory_config=DRAM) for k in self.consts]

    def tap(self, j: int):
        if j == 0:
            self._begin()
        prod = ttnn.multiply(self._rep, self._masks[j], memory_config=self.ring.tap_mem)
        g = ttnn.sum(prod, dim=0, keepdim=True, memory_config=DRAM)
        ttnn.deallocate(prod)
        if j in WF.same_round_taps(
            self.get_w()
        ):  # the rows j >= 9 - 3 j' tap a row of this round (their ring mask is zero)
            sh = self._mm(self.shift[j], self.xn)
            g2 = ttnn.add(g, sh, memory_config=DRAM)
            ttnn.deallocate(g)
            ttnn.deallocate(sh)
            g = g2
        self._tmp.append(g)
        return g

    def stash(self, xn):
        if self.xn_keep is not None:  # D-734: the commit gathers from the compact xn itself
            ttnn.copy(xn, self.xn_keep)
        else:
            ttnn.copy(
                xn, self.ring.stash_buf[0]
            )  # call 0: the lanes 0 .. B - 1 are rows 0 .. B - 1 (the other rows are never written: the write mask is zero there)
            for c in range(1, self.get_w()):
                self._mm(
                    self.up[c], xn, out=self.ring.stash_buf[c]
                )  # rows c B .. c B + B - 1 -> lanes 0 .. B - 1, in place
        for t in self._tmp:
            ttnn.deallocate(t)
        self._tmp.clear()
        ttnn.deallocate(self._rep)
        for m in self._masks:
            ttnn.deallocate(m)
        self.xn = self._rep = self._masks = None

    def finish(self, h_new, w: int):
        """The dead compact rows (>= w B) are zero in the per-call path (``keep_x`` + the ``down`` sums): zero them here (no op at w B = 32)."""
        live = self.live.get(w)
        if live is None:
            return h_new
        out = ttnn.multiply(h_new, live, memory_config=h_new.memory_config())
        ttnn.deallocate(h_new)
        return out


def ple_batched(ple, hook: PleBatch, packed, h, w: int):
    """The PLE injection of all w rows per user in ONE pass: ``packed`` = the compact PLE rows [1, 1, 32, 2048] (persistent), ``h`` = the compact residual [1, 4, 32, 2048]."""
    h_new, delta = ple.step(packed, h)
    ttnn.deallocate(delta)
    return hook.finish(h_new, w)


class CommitBatch:
    """K-H (D-734) ``QWEN4_WIDE_COMMIT_BATCH=1`` (needs the batched PLE pass): the commit trace's PLE ring write as THREE ops instead of W ``where`` passes over the 4.7 MB ring (~39 us each, 580 us of the commit trace at W = 8).

    Call j of lane u writes the compact row ``j B + u`` of ``xn`` into the slot ``(pos[u] + j) % 9`` of lane u when ``j < adv[u]``; the slots of one lane are distinct (W <= 8 < 9), so the whole write is a one-hot GATHER:
        ``G[s, k, l, r] = BcT[l, r] * wrow[s, r]``     (one ``multiply``, [9, 4, 32, 32]: ``BcT[l, r] = (r % B == l)`` constant, ``wrow`` [9, 1, 1, 32] the host's per-round row: ``wrow[s, j B + u] = 1`` iff call j writes slot s of lane u)
        ``U = G @ xn``                                   (one matmul, [9, 4, 32, 32] @ [1, 4, 32, 2048], b broadcast over the slots: one 1.0 product per element, exact)
        ``ring = where(anyc, U, ring)``                  (one ``where`` in place; ``anyc`` [9, 1, 32, 1] = any call writes slot s of lane u)
    The ring layout, the write slots and the values are the where-chain's (host tests: ``wide_feed.batched_commit`` == the chain; ttsim gate ``tests/perf/wide/ple_batch_sim.py --commit-batch``: bit-equal); the other inputs of the commit trace (the GDN
    committer's advance table, ``vk.derive_masks``) and its outputs are untouched.  ``xn`` is the compact normalised PLE row tensor the PLE pass keeps (``PleBatch(xn_keep=...)``); the two per-round masks replace the W write masks
    (feed off / host) or the ``adv32`` + rotated masks (feed dev: ``derive_taps`` / ``derive_writes`` are not needed any more).
    """

    def __init__(self, mesh, ring, B: int, W: int):
        if W * B > ROWS:
            raise ValueError(f"{B} users x {W} rows exceed the {ROWS} compact rows")
        self.mesh, self.ring, self.B, self.W = mesh, ring, B, W
        self.xn = _dev(mesh, torch.zeros(1, STREAMS, ROWS, WF.HIDDEN))
        self.wrow = _dev(mesh, torch.zeros(SLOTS, 1, 1, ROWS))
        self.anyc = _dev(mesh, torch.zeros(SLOTS, 1, ROWS, 1))
        self.bct = _dev(mesh, WF.bcast_t_matrix(B).float().reshape(1, 1, ROWS, ROWS).expand(SLOTS, STREAMS, ROWS, ROWS))
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def set_masks(self, pos, adv, w: int):
        """Commit side, once per round (after the verdict): the two small masks of the advance."""
        wrow, anyc = WF.commit_masks_host(pos, adv, w)
        _upload(wrow, self.wrow)
        _upload(anyc, self.anyc)

    def commit(self, w=None):
        """Inside the commit trace.  ``w`` is accepted for the where-chain's signature: the masks are zero for the calls that do not write."""
        g = ttnn.multiply(self.bct, self.wrow, memory_config=DRAM)
        u = ttnn.matmul(
            g, self.xn, compute_kernel_config=self.ckc, memory_config=self.ring.tap_mem, dtype=ttnn.bfloat16
        )
        ttnn.deallocate(g)
        ttnn.where(self.anyc, u, self.ring.ring, output_tensor=self.ring.ring)
        ttnn.deallocate(u)


# ---- K-V (D-796): the multi-tile round (B = 8 K = 7: 64 compact rows = 2 tiles of 32) ----------------------------------------------------------------------------------------
# A row-wise op of ``PleDevice.step`` runs once per 32-row tile on that tile's residual / PLE-row tensors.  The row-MIXING parts (the ring repeat ``Bc``, the same-round shift ``S``, the commit gather ``BcT``) are the
# 32 x 32 blocks of the 64-row matrices (``WF.tile_blocks``): ``B | 32`` makes ``Bc`` / ``BcT`` the SAME block on every tile, only ``S`` has a block per (tile, earlier tile).  Needs the compact-xn commit
# (``CommitBatchTiles``, the default): the per-call stash buffers of the one-tile path are not written.
class PleBatchTiles(PleBatch):
    """``PleBatch`` over ``tiles`` 32-row tiles.  ``ple_batched_tiles`` calls ``begin_tile(t)`` before tile t's ``PleDevice.step``; ``xn_keep`` = the per-tile compact xn tensors of ``CommitBatchTiles``."""

    def __init__(self, mesh, ring, B: int, W: int, get_w, xn_keep):
        rows = B * W
        self.tiles = -(-rows // ROWS)
        if xn_keep is None or len(xn_keep) != self.tiles:
            raise ValueError("the multi-tile PLE pass needs CommitBatchTiles (QWEN4_WIDE_COMMIT_BATCH, default on)")
        if rows % ROWS or ROWS % B:
            raise ValueError(f"{B} x {W} rows: whole 32-row tiles of whole round groups needed (B | 32)")
        self.mesh, self.ring, self.B, self.W, self.get_w, self.xn_keep = mesh, ring, B, W, get_w, xn_keep
        self.rows = rows
        self.slot9c = [_dev(mesh, torch.full((SLOTS, 1, ROWS, 1), -1.0)) for _ in range(self.tiles)]
        sl = lambda m, t: m[..., ROWS * t : ROWS * (t + 1), :]  # noqa: E731
        self.consts = [[_dev(mesh, sl(WF.tap_const(i, B, rows), t)) for i in range(3)] for t in range(self.tiles)]
        rep = lambda m, *lead: _dev(mesh, m.float().reshape(1, 1, ROWS, ROWS).expand(*lead, ROWS, ROWS))  # noqa: E731
        self.bc = rep(
            WF.bcast_matrix(B, ROWS), SLOTS, STREAMS
        )  # [9, 4, 32, 32]: B | 32, the repeat block is the same on every tile
        self.shift = {  # same-round tap i: {(t, t'): [1, 4, 32, 32]} the non-zero blocks of S_i (t' <= t)
            i: {
                k: rep(b, 1, STREAMS)
                for k, b in WF.tile_blocks(WF.shift_back_matrix(SLOTS - WF.DIL * i, B, rows)).items()
            }
            for i in WF.same_round_taps(W)
        }
        self.live = {}  # no dead compact row at the compiled width (W B = 64); a narrower width is refused by the model
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )  # fmt: skip
        self.xn, self._rep, self._masks, self._tmp, self.t = None, None, None, [], 0

    def set_slots(self, pos, w):
        full = WF.slot9_carrier_host(pos, w, self.ring.slot_offset, rows=self.rows)
        for t, buf in enumerate(self.slot9c):
            _upload(full[:, :, ROWS * t : ROWS * (t + 1)].contiguous(), buf)

    def begin_tile(self, t: int):
        self.t = t

    def _begin(self):
        if self.t == 0:  # the ring repeat does not depend on the tile: once per round
            self._rep = self._mm(self.bc, self.ring.ring)
        self._masks = [ttnn.eq(self.slot9c[self.t], k, memory_config=DRAM) for k in self.consts[self.t]]

    def tap(self, j: int):
        if j == 0:
            self._begin()
        prod = ttnn.multiply(self._rep, self._masks[j], memory_config=self.ring.tap_mem)
        g = ttnn.sum(prod, dim=0, keepdim=True, memory_config=DRAM)
        ttnn.deallocate(prod)
        if j in WF.same_round_taps(self.get_w()):
            sh = None
            for (t, tp), blk in self.shift[j].items():
                if t != self.t:
                    continue
                src = self.xn if tp == t else self.xn_keep[tp]  # an earlier tile's xn was kept at its stash
                part = self._mm(blk, src)
                if sh is None:
                    sh = part
                else:
                    s2 = ttnn.add(sh, part, memory_config=DRAM)
                    ttnn.deallocate(sh)
                    ttnn.deallocate(part)
                    sh = s2
            if sh is not None:
                g2 = ttnn.add(g, sh, memory_config=DRAM)
                ttnn.deallocate(g)
                ttnn.deallocate(sh)
                g = g2
        self._tmp.append(g)
        return g

    def stash(self, xn):
        ttnn.copy(xn, self.xn_keep[self.t])
        for t in self._tmp:
            ttnn.deallocate(t)
        self._tmp.clear()
        for m in self._masks:
            ttnn.deallocate(m)
        self._masks = None
        if self.t == self.tiles - 1:
            ttnn.deallocate(self._rep)
            self._rep = None
        self.xn = None

    def finish(self, h_new, w: int):
        if w != self.W:
            raise ValueError(f"multi-tile PLE pass: width {w} != the compiled {self.W}")
        return h_new


def ple_batched_tiles(ple, hook: PleBatchTiles, packed, hs, w: int):
    """The PLE injection of all w rows per user, one ``PleDevice.step`` per 32-row tile: ``packed`` = the per-tile compact PLE row tensors, ``hs`` = the per-tile compact residuals; -> the new residual tiles."""
    out = []
    for t, (p, h) in enumerate(zip(packed, hs)):
        hook.begin_tile(t)
        h_new, delta = ple.step(p, h)
        ttnn.deallocate(delta)
        out.append(hook.finish(h_new, w))
    return out


class CommitBatchTiles(CommitBatch):
    """``CommitBatch`` over 32-row tiles: ``U = sum_t (BcT_t * wrow_t) @ xn_t`` (BcT is the same [32, 32] block on every tile since B | 32)."""

    def __init__(self, mesh, ring, B: int, W: int):
        rows = B * W
        if rows % ROWS or ROWS % B:
            raise ValueError(f"{B} x {W} rows: whole 32-row tiles of whole round groups needed (B | 32)")
        self.mesh, self.ring, self.B, self.W, self.rows = mesh, ring, B, W, rows
        self.tiles = rows // ROWS
        self.xn = [_dev(mesh, torch.zeros(1, STREAMS, ROWS, WF.HIDDEN)) for _ in range(self.tiles)]
        self.wrow = [_dev(mesh, torch.zeros(SLOTS, 1, 1, ROWS)) for _ in range(self.tiles)]
        self.anyc = _dev(mesh, torch.zeros(SLOTS, 1, ROWS, 1))
        self.bct = _dev(
            mesh, WF.bcast_t_matrix(B, ROWS).float().reshape(1, 1, ROWS, ROWS).expand(SLOTS, STREAMS, ROWS, ROWS)
        )
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )  # fmt: skip

    def set_masks(self, pos, adv, w: int):
        wrow, anyc = WF.commit_masks_host(pos, adv, w, rows=self.rows)
        for t, buf in enumerate(self.wrow):
            _upload(wrow[..., ROWS * t : ROWS * (t + 1)].contiguous(), buf)
        _upload(anyc, self.anyc)

    def commit(self, w=None):
        u = None
        for wrow, xn in zip(self.wrow, self.xn):
            g = ttnn.multiply(self.bct, wrow, memory_config=DRAM)
            part = ttnn.matmul(
                g, xn, compute_kernel_config=self.ckc, memory_config=self.ring.tap_mem, dtype=ttnn.bfloat16
            )
            ttnn.deallocate(g)
            if u is None:
                u = part
            else:
                u2 = ttnn.add(u, part, memory_config=self.ring.tap_mem)
                ttnn.deallocate(u)
                ttnn.deallocate(part)
                u = u2
        ttnn.where(self.anyc, u, self.ring.ring, output_tensor=self.ring.ring)
        ttnn.deallocate(u)
