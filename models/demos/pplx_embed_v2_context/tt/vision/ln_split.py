# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LayerNorm without scale and shift, optionally fused with the residual add before it, one ttnn.generic_op.

    r = residual_buffer(device, rows, K)
    n = layer_norm(e, eps, add=p, out=r)    # r = e + p, n = norm(r); e and p are ordinary tensors
    n = layer_norm(r, eps)                  # norm(r)
    n = layer_norm(r, eps, add=a)           # r += a, n = norm(r); a: an ordinary tensor or, with local=True, laid out like r

The tiles are split evenly over the cores; a tile row shared by two cores gets its statistics from both (each sends its partial
sums to the other). ttnn.layer_norm gives every core whole rows.
The residual r is core-local: every core keeps the tiles it normalizes in its own L1 (kernels/ln_split/residual.hpp), so
they do not cross the NOC; the kernels work on it in place. attention_ring puts its output into such a buffer too. Its shape says nothing about its contents; only this module and mlp_ring read it. Kernels: tt/vision/kernels/ln_split/."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import TILE
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor, _cb

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "ln_split"
FIDELITY = ttnn.MathFidelity.HiFi3  # HiFi4: same error, HiFi2: twice the error
HELP = 1  # 1: the writer reads half of the added branch
UNIT = 4  # tiles; ranges start and end at multiples


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _split(device, rows, wt):
    """Cores (rectangles) and [(core, t0, t1)], at least one tile row per core"""
    g = device.compute_with_storage_grid_size()
    nc = min(g.x * g.y, rows)
    base, extra = divmod(rows * wt // UNIT, nc)
    work, u = [], 0
    for k in range(nc):
        n = base + (k >= nc - extra)
        work.append((ttnn.CoreCoord(k % g.x, k // g.x), u * UNIT, (u + n) * UNIT))
        u += n
    full, rem = divmod(nc, g.x)
    r = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, full - 1))] if full else []
    if rem:
        r.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
    return ttnn.CoreRangeSet(r), work


def residual_buffer(device, rows, wt):
    """L1 for the core-local residual of `rows` x `wt` tiles"""
    cores, work = _split(device, rows, wt)
    most = max(t1 - t0 for _, t0, t1 in work)
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, most * len(work) * TILE, TILE]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, [most * TILE, TILE], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )


def residual_to_torch(r, rows, wt):
    """[rows * 32, wt * 32], for tests"""
    work = _split(r.device(), rows, wt)[1]
    t = ttnn.to_torch(r).view(len(work), -1, TILE, TILE)
    tiles = torch.cat([t[i, : t1 - t0] for i, (_, t0, t1) in enumerate(work)])
    return tiles.view(rows, wt, TILE, TILE).transpose(1, 2).reshape(rows * TILE, wt * TILE)


def residual_map(device, rows, wt):
    """Compile-time args of kernels/ln_split/residual.hpp"""
    g = device.compute_with_storage_grid_size()
    work = _split(device, rows, wt)[1]
    a = work[0][2] - work[0][1]
    at = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    return [
        g.x,
        g.y,
        sum(t1 - t0 == a for _, t0, t1 in work),
        a,
        *(at(x, 0).x for x in range(g.x)),
        *(at(0, y).y for y in range(g.y)),
    ]


@dataclass
class Target:
    """L1 of the cores that need the normalized tiles in the next op, see kernels/ln_split/units.hpp"""

    tensor: ttnn.Tensor
    kind: int
    args: list


def target(device, rows, wt, tiles, dtype, kind, more=()):
    """A Target with room for `tiles` tiles on every core of the grid"""
    g = device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    t = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, tiles * g.x * g.y * TILE, TILE]),
        dtype,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, [tiles * TILE, TILE], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )
    at = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    return Target(
        t, kind, [g.x, g.y, rows, wt, *(at(x, 0).x for x in range(g.x)), *(at(0, y).y for y in range(g.y)), *more]
    )


def layer_norm(
    x,
    eps,
    shape,
    add=None,
    out=None,
    memory_config=None,
    preload=None,
    dtype=ttnn.bfloat16,
    local=False,
    into=None,
    zones=0,
):
    """shape: (rows, K) of the data; x: the core-local residual, or with `out` an ordinary bf16 tensor -> [1, 1, rows, K] in dtype.
    local: add has the layout of a residual_buffer. preload: a mlp_ring.Preload, loaded along the way (needs every core of the grid, see mlp_ring.preload);
    n is then laid out for that mlp_ring. into: a Target that n goes to"""
    device = x.device()
    rows, k = shape
    wt = k // TILE
    if wt % UNIT or x.dtype != ttnn.bfloat16 or (out is not None and add is None):
        raise ValueError(f"layer_norm: {tuple(x.shape)} {x.dtype}")
    into = into or (preload.target(dtype) if preload else None)
    n = (
        into.tensor
        if into
        else ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, rows, k]), dtype, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG
        )
    )
    y = x if out is None else out
    cores, work = _split(device, rows // TILE, wt)
    b = x if add is None else add
    fused = int(add is not None)
    xy = [device.worker_core_from_logical_core(c) for c, _, _ in work]

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=config,
            defines=[("ZONES", "1")] if zones else [],
        )

    wr = []
    for i, (c, t0, t1) in enumerate(work):
        p, q = xy[max(i - 1, 0)], xy[min(i + 1, len(xy) - 1)]
        wr.append(
            (
                c,
                [
                    0,
                    n.buffer_address(),
                    t0,
                    t1,
                    p.x,
                    p.y,
                    q.x,
                    q.y,
                    b.buffer_address(),
                    *(preload.runtime_args(i)[1:] if preload else []),
                ],
            )
        )
    own_a, own_b = int(out is None), int(fused and local)
    help_ = HELP * int(fused and out is None and not local)
    pre_ct = preload.compile_args() if preload else [0, 1, 1, 1, *_accessor(n)]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=FIDELITY, math_approx_mode=False, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (28, 29, 30):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    kernels = [
        kernel(
            "reader.cpp",
            [wt, int(fused and not own_b), own_a + help_, *_accessor(x), *_accessor(b), *pre_ct],
            [
                (c, [x.buffer_address(), b.buffer_address(), t0, t1, *(preload.runtime_args(i) if preload else [])])
                for i, (c, t0, t1) in enumerate(work)
            ],
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            "writer.cpp",
            [
                wt,
                int(fused and not own_b),
                *_accessor(n),
                *pre_ct,
                help_,
                *_accessor(b),
                *([into.kind, *into.args] if into else [0]),
            ],
            wr,
            ttnn.WriterConfigDescriptor(),
        ),
        kernel(
            "compute.cpp",
            [wt, fused, _bits(-1.0 / k), _bits(eps), own_a, own_b],
            [(c, [t0, t1]) for c, t0, t1 in work],
            cfg,
        ),
    ]
    f16, f32 = ttnn.bfloat16, ttnn.float32
    most = max(t1 - t0 for _, t0, t1 in work)
    cbs = [
        _cb(i, k, d, cores)
        for i, k, d in (
            *([] if own_a else [(0, most, f16)]),
            *([] if own_b else [(1, most if fused else 1, f16)]),
            (2, 1, f16),
            (3, 1, f16),
            (17, 16, dtype),
            (25, 2, f32),
            (26, 1, f32),
            (27, 2, f32),
            (28, 4, f32),
            (29, 2, f32),
            (30, 2, f32),
            (31, 1, f32),
        )
    ]
    cbs += [
        ttnn.cb_descriptor_from_sharded_tensor(i, t)
        for i, t in ((24, y), *([(0, x)] if own_a else []), *([(1, b)] if own_b else []))
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(6)]
    ttnn.generic_op(
        [
            x,
            *([b] if fused else []),
            *([out] if out is not None else []),
            *([preload.w1, preload.buffer] if preload else []),
            n,
        ],
        ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems),
    )
    return n
