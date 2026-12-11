# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RAFT-style correlation pyramid and windowed bilinear lookup (RAFT CorrBlock, AMT BidirCorrBlock).

``build(fmap1, fmap2)`` forms each level as ``fmap1 @ avgpool^l(fmap2)^T / sqrt(dim)``. Average pooling
commutes with the dot product, so this equals pooling the full all-pairs volume as RAFT does
(``F.avg_pool2d(corr, 2, 2)``, floor mode). Each pixel's map is stored as one row of ``(h_l + 2G) * (w_l + 2G)``
values with a zero border of ``G = 2r + 2`` (the keys are zero-padded, so the matmul writes the border).

The lookup samples, per pixel and level, a (2r+1)^2 window centred on the pixel's coordinates / 2^l, as
RAFT's ``bilinear_sampler`` (``grid_sample``, ``align_corners=True``, zeros padding). With ``x0 = floor(c) - r``
and ``f = c - floor(c)``, every output reads the G x G integer block starting at ``x0``:

1. ``ttnn.gather`` copies that block out of the pixel's map row (indices ``(y0 + j) * W_pad + x0 + i``).
   Origins are clamped into the zero border, so a window off the map reads zeros, which is the zeros padding.
2. One matmul by a fixed 0/1 (and -1) matrix forms ``s00``, ``s10 - s00``, ``s01 - s00`` and
   ``s11 - s10 - s01 + s00`` for every output, already in the output layout (exact: each is a small integer
   combination of bf16 values, accumulated in fp32).
3. ``(s00 + fx (s10 - s00)) + fy ((s01 - s00) + fx (s11 - s10 - s01 + s00))`` in fp32: three ``addcmul`` with
   the per-pixel fractions broadcast along the row.

Everything is dense with pixels on rows: no per-pixel tiles.

The output for one level is its (2r+1)^2 window values packed, padded to a multiple of 32: device column
``i*(2r+1) + j`` is window x-offset i - r, y-offset j - r. Torch channel ``l*(2r+1)^2 + i*(2r+1) + j``, as
RAFT's ``corr.view(batch, h1, w1, -1)``; ``layout`` describes this for the consuming conv.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import ttnn

from .common import compute_config
from .conv import Act

SLOTS = 128  # gathered block per pixel: G*G values, padded


class CorrLookup:
    def __init__(self, mesh, h, w, *, levels=4, radius=4, dim=None):
        self.mesh = mesh
        self.compute = compute_config(mesh)
        self.h, self.w = h, w
        self.levels, self.radius = levels, radius
        self.window = win = 2 * radius + 1
        self.block = g = win + 1  # integer block that covers the window's bilinear taps
        if g * g > SLOTS or win > 32:
            raise ValueError("Correlation window too large")
        self.dim = dim
        rep = ttnn.ReplicateTensorToMesh(mesh)
        dev = lambda t, dt=ttnn.float32: ttnn.from_torch(  # noqa: E731
            t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
        )
        self.sizes = []  # (h_l, w_l, padded row width)
        self.offsets = []
        hl, wl = h, w
        i, j = torch.arange(SLOTS) // g, torch.arange(SLOTS) % g  # slot -> block (x = i, y = j)
        used = torch.arange(SLOTS) < g * g
        for _ in range(levels):
            wpad = wl + 2 * g
            self.sizes.append((hl, wl, wpad))
            # index = (y0 + g + j) * wpad + x0 + g + i = (x0 + y0 * wpad) + offset; unused slots read the block origin
            off = torch.where(used, (j + g) * wpad + i + g, torch.full_like(i, g * wpad + g)).float()
            self.offsets.append(dev(off.view(1, 1, 1, SLOTS)))
            hl, wl = hl // 2, wl // 2
        # four (SLOTS, k) matrices: s00, s10 - s00, s01 - s00, s11 - s10 - s01 + s00 for output (a, b) at a*win + b
        self.k = k = (win * win + 31) // 32 * 32
        terms = (
            {(0, 0): 1},
            {(1, 0): 1, (0, 0): -1},
            {(0, 1): 1, (0, 0): -1},
            {(1, 1): 1, (1, 0): -1, (0, 1): -1, (0, 0): 1},
        )
        self.shift = []
        for term in terms:
            m = torch.zeros(SLOTS, k)
            for a in range(win):
                for b in range(win):
                    for (dx, dy), sign in term.items():
                        m[(a + dx) * g + (b + dy), a * win + b] += sign
            self.shift.append(dev(m, ttnn.bfloat16))
        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        self.coords0 = torch.stack([xs, ys], -1).reshape(-1, 2).float()  # (h*w, 2), x then y
        self._coords0_dev = {}

    def layout(self, base=0):
        """Torch channels of the lookup output blocks (see the module docstring)."""
        return lookup_layout(self.levels, self.radius, base)

    def build(self, fmap1: Act, fmap2: Act):
        """Correlation pyramid for n pairs; fmap1 / fmap2 are (1, 1, n*h*w, c) on each chip."""
        n, h, w = fmap1.b, fmap1.h, fmap1.w
        c = fmap1.c
        g = self.block
        scale = 1.0 / (self.dim or c) ** 0.5
        f1 = ttnn.reshape(fmap1.t, (n, h * w, c))
        f2 = ttnn.to_layout(ttnn.reshape(fmap2.t, (n, h, w, c)), ttnn.ROW_MAJOR_LAYOUT)
        f2 = ttnn.typecast(f2, ttnn.float32) if f2.dtype != ttnn.float32 else f2
        self.pyramid = []
        for level, (hl, wl, wpad) in enumerate(self.sizes):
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
            # keys in (y, x) order with a zero border of g on every side: the matmul writes the border as zeros
            keys = ttnn.pad(f2, [(0, 0), (g, g), (g, g), (0, 0)], 0.0)
            keys = ttnn.to_layout(ttnn.reshape(keys, (n, (hl + 2 * g) * wpad, c)), ttnn.TILE_LAYOUT)
            keys = ttnn.typecast(keys, ttnn.bfloat16)
            corr = ttnn.matmul(f1, keys, transpose_b=True, compute_kernel_config=self.compute)  # (n, hw, M)
            ttnn.deallocate(keys)
            self.pyramid.append(ttnn.multiply(corr, scale))
            ttnn.deallocate(corr)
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
        """coords (1, 1, P, 32) fp32 (x, y in channels 0, 1) -> (1, 1, P, levels * k) bf16."""
        p = coords.shape[2]
        n, hw = self.n, self.h * self.w
        g, r = self.block, float(self.radius)
        cx, cy = (ttnn.slice(coords, [0, 0, 0, ch], [1, 1, p, ch + 1]) for ch in (0, 1))  # (P, 1) each

        def split(c, level, size):
            """Block origin (clamped to [-g, size]: inside the zero border, and all zero once clamped) and fraction."""
            c = c if level == 0 else ttnn.multiply(c, 2.0**-level)
            fl = ttnn.floor(c)
            return ttnn.clamp(ttnn.subtract(fl, r), float(-g), float(size)), ttnn.subtract(c, fl)

        outs = []
        for level, (hl, wl, wpad) in enumerate(self.sizes):
            ox, fx = split(cx, level, wl)
            oy, fy = split(cy, level, hl)
            base = ttnn.add(ox, ttnn.multiply(oy, float(wpad)))  # (P, 1)
            idx = ttnn.typecast(ttnn.add(base, self.offsets[level]), ttnn.uint32)  # (P, SLOTS)
            block = ttnn.gather(self.pyramid[level], -1, index=ttnn.reshape(idx, (n, hw, SLOTS)))
            block = ttnn.reshape(block, (1, 1, p, SLOTS))
            s00, s10, s01, s11 = (
                ttnn.matmul(block, m, dtype=ttnn.float32, compute_kernel_config=self.compute) for m in self.shift
            )
            outs.append(ttnn.addcmul(ttnn.addcmul(s00, s10, fx), ttnn.addcmul(s01, s11, fx), fy))
        return ttnn.typecast(ttnn.concat(outs, dim=-1), ttnn.bfloat16)

    def release(self):
        for t in getattr(self, "pyramid", []):
            ttnn.deallocate(t)
        self.pyramid = []


def lookup_layout(levels, radius, base=0):
    """Torch channels of the lookup output: one block of (2r+1)^2 packed window values per level."""
    win2 = (2 * radius + 1) ** 2
    return tuple(tuple(range(base + l * win2, base + (l + 1) * win2)) for l in range(levels))
