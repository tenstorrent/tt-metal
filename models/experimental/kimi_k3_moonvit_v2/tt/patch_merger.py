# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Patch merger: `tpool_patch_merger` in the reference. No weights.

Each 2x2 window of patches becomes one token of the window's four patches concatenated, in
(row, column) order, averaged over the frames of a video chunk (t of them; with one still image, t = 1
and the mean is a no-op). The rows arrive in window order (`tests.host_prep.to_window_order`): a window is
4t consecutive rows, its four patches in frame 0, then frame 1, and so on. So the merge is a reshape
on each device to one row per window of its t merged tokens side by side, then the mean of those t
slices: no collective, and the output is in the reference's token order.

The reshape runs on row-major rows: the input is untilized into L1, reshaped there, and tilized
back, which gives the same output as a reshape of the tiled tensor.

The mean adds the t slices in fp32 and scales by 1/t into bf16, as the reference's bf16 `mean`
accumulates in fp32 and rounds once. The fp32 slices and sums sit in L1. t is a Python int, part of the
op sequence: each t runs its own programs, so a trace serves one t.

Each device's share of a bucket must be a whole number of 32-row tiles of merged rows for every t the
bucket serves (`bucket_config.bucket_length_multiple`; `resolve_parallel` checks the buckets, `forward` its input).
"""

from __future__ import annotations

import ttnn

from .bucket_config import TILE_SIZE
from .model_config import MoonViTConfig
from .module import Module


class TT_Patch_Merger(Module):
    def __init__(self, config: MoonViTConfig) -> None:
        super().__init__()
        self.config = config

    def forward(self, x: ttnn.Tensor, frames: int) -> ttnn.Tensor:
        """[1, 1, S/sp, hidden] in window order, `frames` frames per window -> [1, 1, S/(4*frames*sp), 4*hidden],
        bf16. `x` is left allocated: the caller owns it."""
        *batch, rows, _ = x.shape
        group = self.config.merge_area * frames
        if not 1 <= frames <= self.config.pos_emb_time:
            raise ValueError(f"frames={frames}: a grid has 1 to {self.config.pos_emb_time}")
        if rows % (group * TILE_SIZE):
            raise ValueError(
                f"{rows} rows per device do not merge into {TILE_SIZE}-row tiles of {frames}-frame windows"
            )
        width = self.config.merged_dim
        merged_rows = rows // group
        row_major = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        # The reshape changes the last dimension, so it is a copy in L1, not a view: both are freed here.
        reshaped = ttnn.reshape(row_major, (*batch, merged_rows, frames * width))
        merged = ttnn.to_layout(reshaped, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(reshaped)
        ttnn.deallocate(row_major)
        if frames == 1:
            return merged
        # Frame f's merged tokens are columns [f*width, (f+1)*width): whole tiles. Each is cast to fp32 before the
        # add, so the sum is an fp32 add of fp32 values.
        total = None
        for f in range(frames):
            part = ttnn.slice(merged, (*[0] * len(batch), 0, f * width), (*batch, merged_rows, (f + 1) * width))
            frame = ttnn.typecast(part, ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(part)
            if total is None:
                total = frame
                continue
            summed = ttnn.add(total, frame, dtype=ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(total)
            ttnn.deallocate(frame)
            total = summed
        ttnn.deallocate(merged)
        out = ttnn.multiply(total, 1.0 / frames, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(total)
        return out
