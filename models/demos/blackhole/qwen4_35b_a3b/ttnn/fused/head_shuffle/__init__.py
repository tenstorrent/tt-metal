# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``HeadShuffle``: the draft's projection layout [1, 1, 32, heads * hd] (row u * 8 + j = lane u, block row j) <-> the attention layout [B, 1, nh * 8, hd] (batch = lane, row h * 8 + j) as ONE
data-movement program each way (K-E phase 2). The stock chain is to_layout (RM), reshape, permute, reshape, to_layout (3 launches + 2 views each way, ~0.5 ms per round at 5 layers).
Both are pure gathers of 8-row slabs between tiles, so the result is bit-exact; ``reference_split`` / ``reference_merge`` are the host models, ``kernels/shuffle.cpp`` documents the units."""

from __future__ import annotations

import numpy as np

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp

NAME = "head_shuffle"
BF16 = ttnn.bfloat16
LANE_ROWS = 8


def reference_split(src: np.ndarray, B: int, nh: int, hd: int, col0: int = 0) -> np.ndarray:
    """src [32, W] (row u * 8 + j) -> [B, nh * 8, hd]: out[u, h * 8 + j] = src[u * 8 + j, col0 + h * hd : col0 + (h + 1) * hd]."""
    out = np.zeros((B, nh * LANE_ROWS, hd), src.dtype)
    for u in range(B):
        for h in range(nh):
            out[u, h * LANE_ROWS : (h + 1) * LANE_ROWS] = src[
                u * LANE_ROWS : (u + 1) * LANE_ROWS, col0 + h * hd : col0 + (h + 1) * hd
            ]
    return out


def reference_merge(src: np.ndarray, B: int, nh: int, hd: int) -> np.ndarray:
    """src [B, nh * 8, hd] -> [32, nh * hd] (rows >= B * 8 zero): the inverse of ``reference_split``."""
    out = np.zeros((32, nh * hd), src.dtype)
    for u in range(B):
        for h in range(nh):
            out[u * LANE_ROWS : (u + 1) * LANE_ROWS, h * hd : (h + 1) * hd] = src[
                u, h * LANE_ROWS : (h + 1) * LANE_ROWS
            ]
    return out


class HeadShuffle:
    def __init__(self, dev, B: int, nh: int, hd: int = 128, cores: int | None = None):
        if not 1 <= B <= 4 or nh % 4 or hd % 32:
            raise ValueError(f"head_shuffle: B {B} (1..4), nh {nh} (a multiple of 4), hd {hd} (a multiple of 32)")
        self.dev, self.B, self.nh, self.hd, self.HT, self.cores = dev, B, nh, hd, hd // 32, cores

    def _build(self, mode, src, dst, units, src_off):
        work = fp.split_work(units, self.dev, cores=self.cores)
        cores = fp.core_set(work)
        cta = [mode, self.B, self.nh, self.HT, src_off] + fp.accessor_args(src) + fp.accessor_args(dst)
        rta = [(w.core, [src.buffer_address(), dst.buffer_address(), w.start, w.count]) for w in work]
        kernel = fp.reader_kernel(fp.kernel_source(NAME, "shuffle.cpp"), cores, cta, rta)
        return fp.program_descriptor([kernel], [fp.cb_descriptor(0, ttnn.uint32, 5 * 2048 + 64, 1, cores)])

    def split(self, src, src_off: int = 0):
        """src bf16 TILE [1, 1, 32, W]: the nh * hd / 32 tile columns from ``src_off`` -> [B, 1, nh * 8, hd]."""
        w = src.shape[-1]
        if (
            src.dtype != BF16
            or src.layout != ttnn.TILE_LAYOUT
            or tuple(src.shape)[:3] != (1, 1, 32)
            or w % 32
            or src_off < 0
            or src_off + self.nh * self.HT > w // 32
        ):
            raise ValueError(
                f"head_shuffle.split: src must be bf16 TILE (1, 1, 32, W) holding {self.nh * self.HT} tile columns from {src_off}, got {src.dtype} {src.layout} {tuple(src.shape)}"
            )
        dst = fp.allocate((self.B, 1, self.nh * LANE_ROWS, self.hd), BF16, ttnn.TILE_LAYOUT, self.dev)
        fp.run_program([src, dst], self._build(0, src, dst, self.B * (self.nh // 4) * self.HT, src_off))
        return dst

    def merge(self, src):
        """src bf16 TILE [B, 1, nh * 8, hd] -> [1, 1, 32, nh * hd] (the inverse of split; rows >= B * 8 zero)."""
        if (
            src.dtype != BF16
            or src.layout != ttnn.TILE_LAYOUT
            or tuple(src.shape) != (self.B, 1, self.nh * LANE_ROWS, self.hd)
        ):
            raise ValueError(
                f"head_shuffle.merge: src must be bf16 TILE {(self.B, 1, self.nh * LANE_ROWS, self.hd)}, got {src.dtype} {src.layout} {tuple(src.shape)}"
            )
        dst = fp.allocate((1, 1, 32, self.nh * self.hd), BF16, ttnn.TILE_LAYOUT, self.dev)
        fp.run_program([src, dst], self._build(1, src, dst, self.nh * self.HT, 0))
        return dst
