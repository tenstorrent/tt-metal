# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Expert down matmul [64, K] x [K, N] as a split-K ttnn.generic_op on the whole 12 x 10 grid.

The stock 1D multicast matmul (40 cores along N) is bound by its in0 multicast, which every core receives whole
(time ~ K). Here the grid is three K groups of 40 cores (group 0 = the 8 x 5 output grid, 1 = columns 8-11, 2 = rows
5-9 of columns 0-7); core j of a group computes output column j over its third of K, so it receives a third of h.
h arrives width-sharded (from fused_upgate_geglu); one sender per group gathers the group's shards and multicasts
them in chunks. Each core's weight tiles sit contiguously in one DRAM bank (shard_down). Weights stay in DRAM (each core reads its column's k tiles); groups 1 and 2 send fp32
partials to group 0, which adds them and packs into the width-sharded output (see kernels/down_*.cpp)."""

from __future__ import annotations

from pathlib import Path

import torch
import ttnn

_K = Path(__file__).resolve().parent / "kernels"
NG = 3


def _groups(gx, gy):
    """logical (x, y) -> (group, column) for the 12 x 10 grid; group 0 is the 8 x 5 output grid (column = y * 8 + x)"""
    assert (gx, gy) == (12, 10), (gx, gy)
    m = {}
    for y in range(gy):
        for x in range(gx):
            if x < 8 and y < 5:
                m[(x, y)] = (0, y * 8 + x)
            elif x >= 8:
                m[(x, y)] = (1, y * 4 + x - 8)
            else:
                m[(x, y)] = (2, (y - 5) * 8 + x)
    return m


_RECTS = {0: (0, 0, 7, 4), 1: (8, 0, 11, 9), 2: (0, 5, 7, 9)}


def _banks(dev):
    """logical (x, y) -> (dram bank, slot in the bank): core index y * 12 + x round-robin over the banks, 15 per bank.
    (Measured, 120 cores x 52 KB: round-robin 365 GB/s on NOC0, 223 on NOC1, 397 split over both; giving each core
    a bank next to it was slower, 257 / 194.)"""
    g = dev.compute_with_storage_grid_size()
    nb = dev.dram_grid_size().x
    return {(x, y): ((y * g.x + x) % nb, (y * g.x + x) // nb) for y in range(g.y) for x in range(g.x)}


def shard_down(w, dev, dtype=ttnn.bfloat8_b):
    """w [K, N] torch -> DRAM width-sharded [per_bank * KG * 32, banks * 32]: each core's KG x 1 weight tiles (its
    column j, its group's k range) contiguous in one bank, so the core reads them with one request."""
    K, N = w.shape[-2], w.shape[-1]
    g, nb = dev.compute_with_storage_grid_size(), dev.dram_grid_size().x
    KG = K // 32 // NG
    gm, bm = _groups(g.x, g.y), _banks(dev)
    per = g.x * g.y // nb
    out = torch.zeros(per * KG * 32, nb * 32, dtype=w.dtype)
    w = w.reshape(K, N)
    for xy, (grp, j) in gm.items():
        b, s = bm[xy]
        out[s * KG * 32 : (s + 1) * KG * 32, b * 32 : (b + 1) * 32] = w[
            grp * KG * 32 : (grp + 1) * KG * 32, j * 32 : (j + 1) * 32
        ]
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))]),
            [per * KG * 32, 32],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    return ttnn.from_torch(out[None, None], dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


def _all_cores(g):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])


def _w_cb(dev, w, idx):
    """the weight CB, listed first by fused_down and (as the landing CB) by the program that prefetches into it"""
    g = dev.compute_with_storage_grid_size()
    KG = int(w.memory_config().shard_spec.shape[0]) // 32 // (g.x * g.y // dev.dram_grid_size().x)
    tb = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}[w.dtype]
    return (
        KG,
        tb,
        ttnn.CBDescriptor(
            total_size=KG * tb,
            core_ranges=_all_cores(g),
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=w.dtype, page_size=tb)],
        ),
    )


def prefetch_plan(dev, w):
    """for a program that prefetches w (from shard_down) for the fused_down right after it: tiles per core, per-core
    runtime args [addr, bank, offset] (every core of the grid), and its landing CB (index 7) to list first"""
    KG, tb, cbd = _w_cb(dev, w, 7)
    return KG, {xy: [w.buffer_address(), b, s * KG * tb] for xy, (b, s) in _banks(dev).items()}, [cbd]


def fused_down(
    h,
    w,
    memory_config,
    *,
    n=1280,
    spc=4,
    prefetched=False,
    prefetch=None,
    prefetch_frac=1.0,
    fidelity=ttnn.MathFidelity.LoFi,
):
    """h [1,1,M,K] width-sharded row-major from core (0, 0) (shard [M, 32*SC]); w from shard_down (N = n);
    memory_config: width-sharded [M, 32] on the 8 x 5 grid -> [1,1,M,N] there. prefetched: the program right before
    this one already read w into the weight CB (fused_upgate_geglu(..., prefetch=w)), so it is not read again.
    prefetch: the next fused_mm64 weight (fused_mm64.shard_cols): its 64 cores also read their tiles of it into a landing
    CB listed right after this program's weight CB; only the first prefetch_frac of each core's tiles (the program
    in between, fused_res_norm(..., prefetch=...), reads the rest)."""
    dev = h.device()
    M, K, N = int(h.shape[-2]), int(h.shape[-1]), n
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    hs = h.memory_config().shard_spec
    SC = int(hs.shape[1]) // 32
    n_src = Kt // SC
    KG = Kt // NG
    assert Kt % NG == 0 and KG % SC == 0 and Nt == 40 and int(hs.shape[0]) == M and hs.grid.num_cores() == n_src
    g = dev.compute_with_storage_grid_size()
    gm = _groups(g.x, g.y)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, memory_config)
    noc = lambda lx, ly: dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))  # noqa: E731

    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    bm = _banks(dev)
    tw = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}[w.dtype]

    def rects(grp):
        """the group's logical rectangle split where the NoC columns jump"""
        x0, y0, x1, y1 = _RECTS[grp]
        r, a = [], x0
        for lx in range(x0 + 1, x1 + 2):
            if lx == x1 + 1 or noc(lx, y0).x != noc(lx - 1, y0).x + 1:
                r.append((a, y0, lx - 1, y1))
                a = lx
        return r

    senders = {grp: _RECTS[grp][:2] for grp in range(NG)}  # each group's top-left core
    pf_tiles, pf_args, pf_cb = 0, {}, []
    if prefetch is not None:
        from models.experimental.pi0_7.tt import fused_mm64

        pf_all, pf_args, cbd = fused_mm64.prefetch_plan(dev, prefetch, 6)
        pf_tiles, pf_cb = int(pf_all * prefetch_frac), [cbd]
    h1 = pf_tiles // 2
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (x, y), (grp, j) in gm.items():
        if (x, y) == senders[grp]:
            rs = []
            for lx0, ly0, lx1, ly1 in rects(grp):
                a0, a1 = noc(lx0, ly0), noc(lx1, ly1)
                rs += [
                    a0.x,
                    a0.y,
                    a1.x,
                    a1.y,
                    (lx1 - lx0 + 1) * (ly1 - ly0 + 1),
                    int(lx0 <= x <= lx1 and ly0 <= y <= ly1),
                ]
            srcs = [noc(si % g.x, si // g.x) for si in range(grp * KG // SC, (grp + 1) * KG // SC)]
            rd[x][y] = [1, h.buffer_address(), len(rs) // 6, *rs, *[v for c in srcs for v in (c.x, c.y)]]
        else:
            rd[x][y] = [0, int((x, y) in pf_args), *pf_args.get((x, y), [0, 0, 0])]
        is_sender = (x, y) == senders[grp]
        pf_from = (0 if is_sender else h1) if (x, y) in pf_args else pf_tiles
        f = noc(j % 8, j // 8)
        b, sl = bm[(x, y)]
        wr[x][y] = [
            w.buffer_address(),
            b,
            sl * KG * tw,
            int(grp == 0),
            f.x,
            f.y,
            max(grp - 1, 0),
            *pf_args.get((x, y), [0, 0, 0]),
            pf_from,
        ]
        cp[x][y] = [int(grp == 0)]

    def cb(idx, tiles, dt):
        tb = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.float32: 4096}[dt]
        return ttnn.CBDescriptor(
            total_size=tiles * tb,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=tb)],
        )

    desc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "down_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=all_cores,
                compile_time_args=[Mt, KG, SC, KG // SC, spc, h1],
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "down_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=all_cores,
                compile_time_args=[Mt, KG, NG, int(prefetched), pf_tiles],
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "down_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=all_cores,
                compile_time_args=[Mt, KG, NG, SC],
                runtime_args=cp,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False
                ),
            ),
        ],
        cbs=[
            _w_cb(dev, w, 1)[2],  # first: the same L1 address as a prefetching program's landing CB
            *pf_cb,  # second: the next fused_mm64 finds it after a placeholder of the weight CB's size
            cb(0, Mt * KG, h.dtype),
            cb(3, (NG - 1) * Mt, ttnn.float32),
            cb(4, Mt, ttnn.float32),
            ttnn.cb_descriptor_from_sharded_tensor(16, out),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in (0, 1)],
    )
    ttnn.generic_op([h, w, out] + ([prefetch] if pf_tiles else []), desc)
    return out
