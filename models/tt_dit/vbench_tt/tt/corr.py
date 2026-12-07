# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RAFT-style correlation pyramid and windowed bilinear lookup (RAFT CorrBlock, AMT BidirCorrBlock).

``build(fmap1, fmap2)`` forms each level as ``fmap1 @ avgpool^l(fmap2)^T / sqrt(dim)``. Average pooling
commutes with the dot product, so this equals pooling the full all-pairs volume as RAFT does
(``F.avg_pool2d(corr, 2, 2)``, floor mode).

The lookup samples, per pixel and level, a (2r+1)^2 window centred on the pixel's coordinates / 2^l.
Bilinear weights are separable, so the window is ``Wx @ C_p^T @ Wy^T`` with ``C_p`` the pixel's
(w_l, h_l) correlation map and ``Wx`` / ``Wy`` tent weights ``max(0, 1 - |grid - coord|)`` built on the
device in fp32. Tent weights are zero outside the map, which is ``grid_sample(align_corners=True,
padding_mode="zeros")``: the output matches RAFT's ``bilinear_sampler`` exactly, without a gather.

The output for one level is (2r+1) rows of 32 per pixel: row i is window x-offset i - r, column j is
y-offset j - r (columns past 2r+1 are zero). Torch channel ``l*(2r+1)^2 + i*(2r+1) + j``, as RAFT's
``corr.view(batch, h1, w1, -1)``; ``layout`` describes this for the consuming conv.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import ttnn

from .common import compute_config
from .conv import Act

FAR = 1.0e4  # grid value for padded window rows / columns: its tent weight is 0


def _round32(n):
    return (n + 31) // 32 * 32


class CorrLookup:
    def __init__(self, mesh, h, w, *, levels=4, radius=4, dim=None):
        self.mesh = mesh
        self.compute = compute_config(mesh)
        self.h, self.w = h, w
        self.levels, self.radius = levels, radius
        self.window = 2 * radius + 1
        if self.window > 32:
            raise ValueError("Correlation window must fit in one tile")
        self.dim = dim
        self.sizes = []
        hl, wl = h, w
        for _ in range(levels):
            self.sizes.append((hl, wl, _round32(hl), _round32(wl)))
            hl, wl = hl // 2, wl // 2
        rep = ttnn.ReplicateTensorToMesh(mesh)
        win, r = self.window, radius
        # Per-level grids: Gx[i, x] = x - (i - r), Gy[y, j] = y - (j - r); padded rows / columns are FAR.
        self.gx, self.gy = [], []
        for hl, wl, hp, wp in self.sizes:
            gx = torch.full((32, wp), FAR)
            gx[:win, :wl] = torch.arange(wl)[None, :] - (torch.arange(win)[:, None] - r)
            gy = torch.full((hp, 32), FAR)
            gy[:hl, :win] = torch.arange(hl)[:, None] - (torch.arange(win)[None, :] - r)
            self.gx.append(
                ttnn.from_torch(gx[None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
            )
            self.gy.append(
                ttnn.from_torch(gy[None], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
            )
        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        self.coords0 = torch.stack([xs, ys], -1).reshape(-1, 2).float()  # (h*w, 2), x then y
        self._coords0_dev = {}

    def layout(self, base=0):
        """Torch channels of the lookup output blocks (see the module docstring)."""
        win = self.window
        return tuple(
            tuple(base + l * win * win + i * win + j for j in range(win))
            for l in range(self.levels)
            for i in range(win)
        )

    def build(self, fmap1: Act, fmap2: Act):
        """Correlation pyramid for n pairs; fmap1 / fmap2 are (1, 1, n*h*w, c) on each chip."""
        n, h, w = fmap1.b, fmap1.h, fmap1.w
        c = fmap1.c
        scale = 1.0 / (self.dim or c) ** 0.5
        f1 = ttnn.reshape(fmap1.t, (n, h * w, c))
        f2 = ttnn.to_layout(ttnn.reshape(fmap2.t, (n, h, w, c)), ttnn.ROW_MAJOR_LAYOUT)
        f2 = ttnn.typecast(f2, ttnn.float32) if f2.dtype != ttnn.float32 else f2
        self.pyramid = []
        for level, (hl, wl, hp, wp) in enumerate(self.sizes):
            if level:
                # 2x2 average, floor mode: drop an odd last row / column first.
                f2 = ttnn.slice(f2, [0, 0, 0, 0], [n, 2 * hl, 2 * wl, c])
                f2 = ttnn.reshape(f2, (n * hl, 2, 2 * wl, c))
                f2 = ttnn.add(
                    ttnn.slice(f2, [0, 0, 0, 0], [n * hl, 1, 2 * wl, c]),
                    ttnn.slice(f2, [0, 1, 0, 0], [n * hl, 2, 2 * wl, c]),
                )
                f2 = ttnn.reshape(f2, (n * hl, wl, 2, c))
                f2 = ttnn.add(
                    ttnn.slice(f2, [0, 0, 0, 0], [n * hl, wl, 1, c]), ttnn.slice(f2, [0, 0, 1, 0], [n * hl, wl, 2, c])
                )
                f2 = ttnn.multiply(ttnn.reshape(f2, (n, hl, wl, c)), 0.25)
            # keys in x-major order, padded to (wp, hp) with zero features
            keys = ttnn.permute(f2, (0, 2, 1, 3))  # (n, wl, hl, c)
            keys = ttnn.pad(keys, [(0, 0), (0, wp - wl), (0, hp - hl), (0, 0)], 0.0)
            keys = ttnn.to_layout(ttnn.reshape(keys, (n, wp * hp, c)), ttnn.TILE_LAYOUT)
            keys = ttnn.typecast(keys, ttnn.bfloat16)
            corr = ttnn.matmul(f1, keys, transpose_b=True, compute_kernel_config=self.compute)  # (n, hw, wp*hp)
            corr = ttnn.multiply(corr, scale)
            self.pyramid.append(ttnn.reshape(corr, (n * h * w, wp, hp)))
            ttnn.deallocate(keys)
        self.n = n

    def coords0_device(self):
        """(1, 1, n*h*w, 32) fp32 pixel grid, x and y in channels 0 and 1."""
        if self.n not in self._coords0_dev:
            c0 = F.pad(self.coords0, (0, 30)).repeat(self.n, 1)[None, None]
            self._coords0_dev[self.n] = ttnn.from_torch(
                c0, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )  # fmt: skip
        return self._coords0_dev[self.n]

    def __call__(self, coords):
        """coords (1, 1, P, 32) fp32 (x, y in channels 0, 1) -> (1, 1, P, levels*window*32) bf16."""
        p = coords.shape[2]
        win = self.window
        cx = ttnn.reshape(ttnn.slice(coords, [0, 0, 0, 0], [1, 1, p, 1]), (p, 1, 1))
        cy = ttnn.reshape(ttnn.slice(coords, [0, 0, 0, 1], [1, 1, p, 2]), (p, 1, 1))
        outs = []
        for level in range(self.levels):
            scale = 1.0 / 2**level
            wx = ttnn.relu(ttnn.rsub(ttnn.abs(ttnn.subtract(self.gx[level], ttnn.multiply(cx, scale))), 1.0))
            wy = ttnn.relu(ttnn.rsub(ttnn.abs(ttnn.subtract(self.gy[level], ttnn.multiply(cy, scale))), 1.0))
            wx = ttnn.typecast(wx, ttnn.bfloat16)
            wy = ttnn.typecast(wy, ttnn.bfloat16)
            t1 = ttnn.matmul(wx, self.pyramid[level], compute_kernel_config=self.compute)  # (P, 32, hp)
            ttnn.deallocate(wx)
            out = ttnn.matmul(t1, wy, compute_kernel_config=self.compute)  # (P, 32, 32): [x-offset, y-offset]
            ttnn.deallocate(t1)
            ttnn.deallocate(wy)
            out = ttnn.slice(out, [0, 0, 0], [p, win, 32])
            outs.append(ttnn.reshape(out, (1, 1, p, win * 32)))
        return ttnn.concat(outs, dim=-1)

    def release(self):
        for t in getattr(self, "pyramid", []):
            ttnn.deallocate(t)
        self.pyramid = []
