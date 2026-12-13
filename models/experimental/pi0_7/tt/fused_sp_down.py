# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel prefix down matmul [160, K] x [K, N] (K = 10240, N = 2560) split over K, as a ttnn.generic_op on
the whole 12 x 10 grid, writing the width-sharded residual stream ([M, 32] per core on 10 x 8) directly.

The stock 1D multicast matmul (80 cores, one output column each) is bound by its in0 multicast: every core receives
all of h (160 x 10240, 1.7 MB in bf8). Here the grid is three K groups of 40 cores (logical columns 0-3, 4-7, 8-11);
core i of a group computes output columns 2i, 2i + 1 over its group's K range, so a group needs only its third of h,
which its top-left core gathers from interleaved L1 and multicasts in chunks; it stays in L1 (~590 KB). Each core's
weight tiles ([column 2i: k range][column 2i + 1: k range]) are contiguous in one DRAM bank (shard_sp_down) and
stream through a ring. Groups 1 and 2 send their fp32 partials to group 0's core, which adds them and writes each
column (bf16) into the output shard of the core that owns it (see kernels/sp_down_*.cpp)."""

from __future__ import annotations

from pathlib import Path

import torch
import ttnn

from models.experimental.pi0_7.tt.fused_down import _banks

_K = Path(__file__).resolve().parent / "kernels"
NG = 3
GW = 4  # grid columns per K group
_TB = {ttnn.bfloat4_b: 576, ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048, ttnn.float32: 4096}


def _kranges(Kt):
    """[(k0, kg)] per group: multiples of 4 tiles, as even as possible (320 -> 108, 108, 104)"""
    base = Kt // NG // 4 * 4
    kg = [base] * NG
    for i in range((Kt - base * NG) // 4):
        kg[i] += 4
    assert sum(kg) == Kt, (Kt, kg)
    return [(sum(kg[:g]), kg[g]) for g in range(NG)]


def _cores(g):
    """logical (x, y) -> (group, index in group); index = y * GW + x % GW"""
    assert (g.x, g.y) == (12, 10), (g.x, g.y)
    return {(x, y): (x // GW, y * GW + x % GW) for y in range(g.y) for x in range(g.x)}


def shard_sp_down(w, dev, dtype=ttnn.bfloat8_b):
    """w [K, N] torch -> DRAM width-sharded: each core's 2 x kg weight tiles (column 2i over its k range, then column
    2i + 1) contiguous in one bank (fused_down._banks: round-robin, 15 cores per bank)"""
    K, N = w.shape[-2], w.shape[-1]
    g, nb = dev.compute_with_storage_grid_size(), dev.dram_grid_size().x
    kr = _kranges(K // 32)
    slot = 2 * max(kg for _, kg in kr)
    per = g.x * g.y // nb
    assert N // 32 == 2 * g.y * GW
    # round to dtype the way an interleaved tensor is (converting the sharded layout below directly rounds worse:
    # 7.6e-3 vs 7.0e-3 relative error for bf8); the rounded values then convert exactly
    w = ttnn.to_torch(ttnn.from_torch(w.reshape(K, N), dtype, layout=ttnn.TILE_LAYOUT)).to(w.dtype)
    out = torch.zeros(per * slot * 32, nb * 32, dtype=w.dtype)
    for xy, (grp, i) in _cores(g).items():
        b, s = _banks(dev)[xy]
        k0, kg = kr[grp]
        for c in range(2):
            j = 2 * i + c
            r0 = (s * slot + c * kg) * 32
            out[r0 : r0 + kg * 32, b * 32 : (b + 1) * 32] = w[k0 * 32 : (k0 + kg) * 32, j * 32 : (j + 1) * 32]
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))]),
            [per * slot * 32, 32],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    return ttnn.from_torch(out[None, None], dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


def fused_sp_down(
    h, w, memory_config, *, kx=4, unit=8, sx=3, sy=9, ring=4, depth=2, fidelity=ttnn.MathFidelity.HiFi2, split=None
):
    """h [1, 1, M, K] interleaved L1, w from shard_sp_down, memory_config: width-sharded [M, 32] per core on the
    10 x 8 grid (row major) -> [1, 1, M, N] bf16 there. kx: K tiles per h multicast chunk; unit: weight tiles per read;
    ring: reads the weight ring holds; depth: reads in flight. split (default: above 160 rows): one h sender per
    multicast rectangle (its bottom-right core), a group in one NoC rectangle split into top / bottom halves; else one
    sender per group at (sx, sy) of the group multicasting to all its rectangles."""
    if split is None:
        split = 2 if int(h.shape[-2]) > 160 else 0
    dev = h.device()
    M, K = int(h.shape[-2]), int(h.shape[-1])
    Mt, Kt = M // 32, K // 32
    g = dev.compute_with_storage_grid_size()
    cm, kr = _cores(g), _kranges(Kt)
    N = 2 * g.y * GW * 32
    kmax = max(kg for _, kg in kr)
    assert all(kg % kx == 0 and (2 * kg) % unit == 0 for _, kg in kr)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, memory_config)
    ss = memory_config.shard_spec
    assert tuple(ss.shape) == (M, 32) and ss.grid.num_cores() == N // 32
    ox = ss.grid.bounding_box().end.x + 1  # owner of column j: logical (j % ox, j // ox)
    noc = lambda lx, ly: dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))  # noqa: E731
    bm = _banks(dev)
    tw = _TB[w.dtype]
    slot = 2 * kmax

    def rects(grp):
        """the group's logical rectangle split where the NoC columns jump"""
        x0, x1, y0, y1 = grp * GW, grp * GW + GW - 1, 0, g.y - 1
        r, a = [], x0
        for lx in range(x0 + 1, x1 + 2):
            if lx == x1 + 1 or noc(lx, y0).x != noc(lx - 1, y0).x + 1:
                r.append((a, y0, lx - 1, y1))
                a = lx
        return r

    def senders(grp):
        """{sender (x, y): its rectangles}"""
        rs = rects(grp)
        if not split:
            return {(grp * GW + sx, sy): rs}
        rs = list(rs)
        for _ in range(split - len(rs)):  # halve the tallest rectangle by rows
            x0, y0, x1, y1 = max(rs, key=lambda r: (r[3] - r[1]) * 100 + (r[2] - r[0]))
            rs.remove((x0, y0, x1, y1))
            m = (y0 + y1) // 2
            rs += [(x0, y0, x1, m), (x0, m + 1, x1, y1)]
        return {(r[2], r[3]): [r] for r in rs}

    snd = {xy: rs for grp in range(NG) for xy, rs in senders(grp).items()}
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (x, y), (grp, i) in cm.items():
        k0, kg = kr[grp]
        b, s = bm[(x, y)]
        rd[x][y] = [w.buffer_address(), b, s * slot * tw, 2 * kg // unit]
        sender = (x, y) in snd
        fin = noc(i % GW, i // GW)  # the group-0 core with the same index
        owners = [noc(j % ox, j // ox) for j in (2 * i, 2 * i + 1)]
        args = [h.buffer_address(), out.buffer_address(), k0, kg // kx, int(grp == 0), fin.x, fin.y, max(grp - 1, 0)]
        args += [v for o in owners for v in (o.x, o.y)]
        args.append(int(sender))
        if sender:
            rs = []
            for lx0, ly0, lx1, ly1 in snd[(x, y)]:
                a0, a1 = noc(lx0, ly0), noc(lx1, ly1)
                inside = lx0 <= x <= lx1 and ly0 <= y <= ly1
                rs.append([a0.x, a0.y, a1.x, a1.y, (lx1 - lx0 + 1) * (ly1 - ly0 + 1), int(inside)])
            args += [len(rs), *[v for r in rs for v in r]]
        wr[x][y] = args
        cp[x][y] = [kg, int(grp == 0)]

    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])

    def cb(idx, tiles, dt):
        return ttnn.CBDescriptor(
            total_size=tiles * _TB[dt],
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=_TB[dt])],
        )

    ta = list(ttnn.TensorAccessorArgs(h).get_compile_time_args())
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    u2d = [ttnn.UnpackToDestMode.Default] * 64  # NUM_CIRCULAR_BUFFERS on Blackhole
    u2d[3] = ttnn.UnpackToDestMode.UnpackToDestFp32  # the fp32 partials, added exactly on the SFPU
    u2d[4] = ttnn.UnpackToDestMode.UnpackToDestFp32  # group 0's spilled sums (Mt > 7), reloaded exactly
    cfg.unpack_to_dest_mode = u2d
    desc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "sp_down_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=all_cores,
                compile_time_args=[unit, ring, depth],
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "sp_down_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=all_cores,
                compile_time_args=[Mt, Kt, kx, *ta],
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "sp_down_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=all_cores,
                compile_time_args=[Mt, kx, unit, NG],
                runtime_args=cp,
                config=cfg,
            ),
        ],
        cbs=[
            cb(0, Mt * kmax, h.dtype),
            cb(1, ring * unit, w.dtype),
            cb(3, 2 * (NG - 1) * Mt, ttnn.float32),  # partials in (group 0): column-major, then group
            cb(4, Mt, ttnn.float32),  # partial out (groups 1, 2)
            cb(16, Mt, ttnn.bfloat16),  # result column (group 0), written to its owner's shard
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in (0, 1, 2)],
    )
    ttnn.generic_op([h, w, out], desc)
    return out
