# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``draft_walk`` (K-E, DFLASH2_PLAN.md D6): the 7-step greedy walk of the Dflash2 selector as ONE single-core program over the tiny tables.

The batched stage before it computes, for all B * K proposal slots at once, the top-16 candidates and the 16 x 16 edge scores
``E[slot][pred][cand] = unary + <A[pred] * proj(h), B[cand]>``; ``walk`` is the only dependent part: slot 0 starts at pred slot 0 (the anchor), slot l reads
the row of the previous pick. ``reference_walk`` is the host oracle of the kernel's integer logic and equals ``g0/eval_al.Draft.walk`` (first maximal index).
"""

from __future__ import annotations

import numpy as np
import torch

import ttnn

from .. import program as fp

NAME = "draft_walk"
TOPK = 16
OUT_WORDS = 32
UINT32, FP32 = ttnn.uint32, ttnn.float32


def out_words(B: int, K: int) -> int:
    """Words of the compact proposal row (word l * B + u): 32 for B * K <= 32 (unchanged), else the next multiple of 32 (D-796: B 8 K 7 = 56 -> 64)."""
    return max(OUT_WORDS, -(-B * K // OUT_WORDS) * OUT_WORDS)


def l1_bytes(B: int, K: int, W: int | None = None) -> int:
    return B * K * 64 + B * 64 + (out_words(B, K) if W is None else W) * 4 + 64


def f32_key(x: np.ndarray) -> np.ndarray:
    """The kernel's order key of fp32 values (uint32): unsigned order == float order, +-0 equal."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    k = np.where(b & 0x80000000, (~b) & 0xFFFFFFFF, b | 0x80000000)
    return np.where((b << 1) & 0xFFFFFFFF == 0, 0x80000000, k).astype(np.uint64)


def reference_walk(edges, cand, B: int, K: int, W: int | None = None) -> np.ndarray:
    """Host model of the kernel: edges fp32 [B * K, 16, 16], cand [B * K, 16] -> uint32 [out_words(B, K)] (word l * B + u), the first maximal index per step."""
    edges, cand = np.asarray(edges, dtype=np.float32), np.asarray(cand)
    out = np.zeros(out_words(B, K) if W is None else W, dtype=np.uint32)
    for u in range(B):
        i = 0
        for l in range(K):
            keys = f32_key(edges[u * K + l, i])
            i = int(np.argmax(keys))  # np.argmax returns the first maximum
            out[l * B + u] = cand[u * K + l, i]
    return out


class DraftWalk:
    """The program on persistent tensors: ``edges`` fp32 RM [B * K, 16, 16], ``cand`` uint32 RM [B * K, 16] (read), ``out`` uint32 RM [1, 1, 1, out_words(B, K)] (32 up to B * K = 32, 64 above; written)."""

    def __init__(self, dev, B, K, edges, cand, out, *, mutant: int = 0):
        W = int(
            out.shape[-1]
        )  # a wider buffer (64 at B * R = 64) may serve a smaller K: the kernel writes the first B * K words
        if W not in (OUT_WORDS, 2 * OUT_WORDS) or B * K > W:
            raise ValueError(f"draft_walk: out width {W} must be 32 or 64 and hold B * K = {B * K} words")
        if not (1 <= B and 1 <= K):
            raise ValueError(f"draft_walk: B and K must be >= 1, got B {B} K {K}")
        for name, t, dt, shape in (
            ("edges", edges, FP32, (B * K, TOPK, TOPK)),
            ("cand", cand, UINT32, (B * K, TOPK)),
            ("out", out, UINT32, (1, 1, 1, W)),
        ):
            if (
                t.dtype != dt
                or t.layout != ttnn.ROW_MAJOR_LAYOUT
                or tuple(t.shape) not in (shape, (1,) + shape, (1, 1) + shape)
            ):
                raise ValueError(
                    f"draft_walk: {name} must be {dt} row-major {shape}, got {t.dtype} {t.layout} {tuple(t.shape)}"
                )
        self.dev, self.B, self.K, self.mutant, self.W = dev, B, K, int(mutant), W
        self._tensors = [edges, cand, out]
        self._program = None

    def _build_program(self):
        work = fp.split_work(1, self.dev)
        cores = fp.core_set(work)
        cta = [self.B, self.K]
        for t in self._tensors:
            cta.extend(fp.accessor_args(t))
        rta = [(work[0].core, [t.buffer_address() for t in self._tensors])]
        kernel = fp.reader_kernel(
            fp.kernel_source(NAME, "walk.cpp"),
            cores,
            cta,
            rta,
            defines=[("DW_MUTANT", str(self.mutant)), ("DW_OUT_WORDS", str(self.W))],
        )
        cbs = [fp.cb_descriptor(0, UINT32, l1_bytes(self.B, self.K, self.W), 1, cores)]
        return fp.program_descriptor([kernel], cbs)

    def run(self):
        if self._program is None:
            self._program = self._build_program()
        return fp.run_program(self._tensors, self._program)
