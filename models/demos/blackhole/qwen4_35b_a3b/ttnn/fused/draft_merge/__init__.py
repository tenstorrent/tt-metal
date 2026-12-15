# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``draft_merge`` (K-E, D-749 R1): the device merge of the mesh drafter (``ttnn/draft/devmerge.py``: ~12 us per stock op, ~60 ops, ~0.7 ms of the 5.1 ms D on silicon, v5 window) as TWO single-core data-movement programs
around the one collective:

    ``MergePack``  one chip's top-16 (ttnn.topk: values bf16 TILE, local ids uint16 TILE) -> the all_gather payload, fp32-typed RM [1, 1, n, 32] = [value bits | local ids]   (kernels/pack.cpp)
    all_gather     (stock, dim 3, chip-major blocks)
    ``Merge``      gathered [1, 1, n, tp * 32] -> merged cand / vals / the codebook shard rows pidx / sidx, the production tie rule (value DESC, global id ASC) by insertion into a sorted 16-slot array (kernels/merge.cpp)

``reference_merge`` is the host model of ``merge.cpp`` (the same insertion, in numpy); ``tests/test_draft_merge_no_device.py`` pins it to ``lockstep.merge_candidates`` / ``pred_ids`` / ``local_ids``, ``tests/device_merge_sim.py --impl k`` pins the kernels to the
same oracle on ttsim (and chips)."""

from __future__ import annotations

import numpy as np

import ttnn

from .. import program as fp
from ..draft_walk import f32_key

NAME = "draft_merge"
TOPK = 16
UINT32, UINT16, FP32, BF16 = ttnn.uint32, ttnn.uint16, ttnn.float32, ttnn.bfloat16
RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
TILE_BYTES = 2048
ALIGN = 64


def _check(op, name, t, dtype, layout, shapes):
    if t.dtype != dtype or t.layout != layout or tuple(t.shape) not in shapes:
        raise ValueError(
            f"{op}: {name} must be {dtype} {layout} {shapes[0]}, got {t.dtype} {t.layout} {tuple(t.shape)}"
        )


def _launch(dev, kernel: str, scalars, tensors, scratch_bytes: int, define: tuple[str, int]):
    """One single-core program: ``tensors`` in the kernel's argument order (inputs first, outputs last), one L1 scratch circular buffer."""
    work = fp.split_work(1, dev)
    cores = fp.core_set(work)
    cta = list(scalars)
    for t in tensors:
        cta.extend(fp.accessor_args(t))
    rta = [(work[0].core, [t.buffer_address() for t in tensors])]
    src = fp.kernel_source(NAME, kernel)
    kernel_d = fp.reader_kernel(src, cores, cta, rta, defines=[(define[0], str(int(define[1])))])
    cbs = [fp.cb_descriptor(0, UINT32, scratch_bytes + ALIGN, 1, cores)]
    return fp.run_program(tensors, fp.program_descriptor([kernel_d], cbs))


class MergePack:
    """``vals`` bf16 TILE [1, 1, n, 16], ``ids`` uint16 TILE [1, 1, n, 16] (read), ``out`` fp32 RM [1, 1, n, 32] (written; the words are raw: bf16 << 16 and the local id)."""

    def __init__(self, dev, n, vals, ids, out, *, mutant: int = 0):
        if not 1 <= n <= 32:
            raise ValueError(f"draft_merge pack: n = B * k must be 1..32, got {n}")
        _check("draft_merge pack", "vals", vals, BF16, TILE, ((1, 1, n, TOPK),))
        _check("draft_merge pack", "ids", ids, UINT16, TILE, ((1, 1, n, TOPK),))
        _check("draft_merge pack", "out", out, FP32, RM, ((1, 1, n, 2 * TOPK),))
        self.dev, self.n, self.mutant, self._t = dev, n, int(mutant), [vals, ids, out]

    def run(self):
        return _launch(
            self.dev, "pack.cpp", [self.n], self._t, 2 * TILE_BYTES + self.n * 2 * TOPK * 4, ("DP_MUTANT", self.mutant)
        )


class Merge:
    """``gathered`` fp32 RM [1, 1, n, tp * 32], ``anc`` uint32 RM [B, 1, 16], ``chip_base`` uint32 RM [1, 1, 1, 16] (word 0 = this chip's first global id) are read; ``cand`` / ``pidx`` / ``sidx`` uint32 RM [n, 16] and
    ``vals`` bf16 TILE [1, 1, n, 16] are written (``cand`` / ``vals`` only when ``shared``: the view stand-in's other ranks share them).
    """

    def __init__(self, dev, B, k, tp, per, gathered, anc, chip_base, cand, vals, pidx, sidx, *, shared=True, mutant=0):
        n = B * k
        if not 1 <= n <= 32:
            raise ValueError(f"draft_merge: n = B * k must be 1..32, got B {B} k {k}")
        _check("draft_merge", "gathered", gathered, FP32, RM, ((1, 1, n, tp * 2 * TOPK),))
        _check("draft_merge", "anc", anc, UINT32, RM, ((B, 1, TOPK),))
        _check("draft_merge", "chip_base", chip_base, UINT32, RM, ((1, 1, 1, TOPK),))
        for name, t in (("cand", cand), ("pidx", pidx), ("sidx", sidx)):
            _check("draft_merge", name, t, UINT32, RM, ((n, TOPK),))
        _check("draft_merge", "vals", vals, BF16, TILE, ((1, 1, n, TOPK),))
        self.dev, self.n, self.B, self.k, self.tp, self.per = dev, n, B, k, tp, per
        self.shared, self.mutant = bool(shared), int(mutant)
        self._t = [gathered, anc, chip_base, cand, vals, pidx, sidx]

    def scratch_bytes(self):
        return self.n * self.tp * 2 * TOPK * 4 + (self.B + 1 + 3 * self.n) * TOPK * 4 + TILE_BYTES

    def run(self):
        sc = [self.n, self.B, self.k, self.tp, self.per, int(self.shared)]
        return _launch(self.dev, "merge.cpp", sc, self._t, self.scratch_bytes(), ("DM_MUTANT", self.mutant))


def reference_merge(words, anc, lo, B, k, tp, per, *, mutant: int = 0):
    """Host model of ``merge.cpp``: ``words`` uint32 [n, tp * 32] (chip-major [value bits | local ids]), ``anc`` uint32 [B, 16], ``lo`` = this chip's first global id -> dict(cand, vbits, pidx, sidx) uint32 [n, 16].
    The same per-candidate insertion into the sorted 16 slots (never relies on any order of the chips' lists)."""
    words = np.asarray(words, dtype=np.uint32)
    anc = np.asarray(anc, dtype=np.uint32)
    n = B * k
    assert words.shape == (n, tp * 2 * TOPK)

    def better(k1, g1, k2, g2):
        return k1 > k2 or (k1 == k2 and ((g1 > g2) if mutant == 1 else (g1 < g2)))

    cand = np.zeros((n, TOPK), np.uint32)
    vbits = np.zeros((n, TOPK), np.uint32)
    for r in range(n):
        tk, tg, tv = [0] * TOPK, [0] * TOPK, [0] * TOPK
        cnt = 0
        for c in range(tp):
            blk = words[r, c * 2 * TOPK : (c + 1) * 2 * TOPK]
            keys = f32_key(blk[:TOPK].view(np.float32))
            for j in range(TOPK):
                g = int(blk[TOPK + j]) if mutant == 2 else c * per + int(blk[TOPK + j])
                kk = int(keys[j])
                if cnt < TOPK:
                    pos = cnt
                    cnt += 1
                elif better(kk, g, tk[TOPK - 1], tg[TOPK - 1]):
                    pos = TOPK - 1
                else:
                    continue
                while pos > 0 and better(kk, g, tk[pos - 1], tg[pos - 1]):
                    tk[pos], tg[pos], tv[pos] = tk[pos - 1], tg[pos - 1], tv[pos - 1]
                    pos -= 1
                tk[pos], tg[pos], tv[pos] = kk, g, int(blk[j])
        cand[r], vbits[r] = tg, tv
    with np.errstate(over="ignore"):
        d = (cand.astype(np.uint32) - np.uint32(lo)).astype(np.uint32)
        sidx = np.where(((d + 1 < per) if mutant == 3 else (d < per)), d, per).astype(np.uint32)
        pred = np.zeros((n, TOPK), np.uint32)
        for r in range(n):
            pred[r] = cand[r] if mutant == 4 else (anc[r // k] if r % k == 0 else cand[r - 1])
        e = (pred - np.uint32(lo)).astype(np.uint32)
        pidx = np.where(e < per, e, per).astype(np.uint32)
    return dict(cand=cand, vbits=vbits, pidx=pidx, sidx=sidx)
