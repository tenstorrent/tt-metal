# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Assign the remaining 36 workers two WO stripes each in the TP4 sum."""

import ttnn

from ..fabric import fp32_cb
from ..layer import buffer, kernel


def all_cores():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])


def producers(mesh, workers, blocks, weights, high, low, *, block=False, share=False):
    if blocks % 4 or tuple(weights.shape)[-2:] != (768, 32):
        raise ValueError("Projection requires complete 128-token waves and 768 input channels")
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT for t in (weights, high, low)):
        raise ValueError("Expected tiled BF16 projection inputs")
    if not tuple(high.shape) == tuple(low.shape) == (32 * blocks, 768):
        raise ValueError("Expected [rows,768] high and low planes")
    coords = [ttnn.CoreCoord(x, y) for y in range(8) for x in (9, 10)]
    coords.extend(ttnn.CoreCoord(x, 8) for x in range(11))
    coords.extend(ttnn.CoreCoord(x, 9) for x in range(2, 11))
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(coords[i], coords[j]) for i, j in ((0, 15), (16, 26), (27, 35))])
    flags = []
    if block:
        flags.append(("INK_WO_BLOCK", "1"))
    if share:
        if not block:
            raise ValueError("Shared gathers require the blocked projection layout")
        flags.append(("INK_WO_SHARE", "1"))
    xy = [p.x | (p.y << 8) for p in (mesh.worker_core_from_logical_core(c) for c in coords)]
    readers, writers, compute = [], [], []
    for i, c in enumerate(coords):
        peers = xy[i // 12 * 12 : i // 12 * 12 + 12] if share else []
        readers.append((c, [blocks, i, weights.buffer_address(), high.buffer_address(), low.buffer_address(), *peers]))
        writers.append((c, [blocks, *[p.x | (p.y << 8) for p in workers[i * 2 : i * 2 + 2]]]))
        compute.append((c, [blocks]))
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    config.enable_trisc2_rvv = True
    name = "../wide_reduce/projection.cpp"
    kernels = [
        kernel(name, cores, [weights], ttnn.ReaderConfigDescriptor(), readers, flags),
        kernel(name, cores, [], ttnn.WriterConfigDescriptor(), writers),
        kernel(name, cores, [], config, compute, flags),
    ]
    cbs = [
        buffer(cores, 22, ttnn.bfloat16, 384),
        buffer(cores, 23, ttnn.bfloat16, 48),
        fp32_cb(24, 8, cores),
        fp32_cb(25, 8, cores),
    ]
    return kernels, cbs
