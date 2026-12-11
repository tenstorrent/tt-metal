# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel prefix MLP, first half: h = gelu_tanh(x Wg) * (x Wu) in one generic_op, weights streamed from DRAM.

x [1, 1, M, K] (bf16, interleaved L1; M = 160 on the 16-chip pipeline's row 0) is small and is multicast once to
every core, where it stays (row-0 chips have ~1.3 MB of free L1 per core). The weights are what costs: 2 x K x N bf8
(56 MB for Gemma3-4B), read once. Each core owns a few output column pairs (gate column j, up column j); a pair's
weights are one contiguous [K, 2 tiles] block in DRAM (shard_gate_up: pairs round-robin over the banks), streamed in
K chunks into a two-pair ring on the reader RISC (NOC0) with two chunks in flight. Per pair and 2-row block, the math
thread accumulates the full K in one fp32 DST half; the pack thread applies gelu_tanh(gate) * up on the SFPU and packs
h while the math thread runs the next block (kernels/pmlp_compute.cpp).

Replaces matmul(gate, fused GELU) + matmul(up) + multiply: 193 -> 181 us per layer on one row-0 chip."""

from __future__ import annotations

from pathlib import Path

import torch
import ttnn

from models.experimental.pi0_7.tt.fused_mm64 import _rects, core_set

_K = Path(__file__).resolve().parent / "kernels"
_TB = {ttnn.bfloat4_b: 576, ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}


def _cores(dev):
    g = dev.compute_with_storage_grid_size()
    return [(x, y) for y in range(g.y) for x in range(g.x)]


def _plan(dev, n_pairs):
    """[(core, first pair, n pairs)]: pairs spread as evenly as possible over all cores"""
    cores = _cores(dev)
    base, rem = divmod(n_pairs, len(cores))
    out, j = [], 0
    for i, c in enumerate(cores):
        n = base + (i < rem)
        if n:
            out.append((c, j, n))
        j += n
    return out


def shard_gate_up(wg, wu, dev, dtype=ttnn.bfloat8_b):
    """wg, wu [K, N] torch -> DRAM width-sharded [slots * K, banks * 64]: pair j (gate column tile j, up column tile j) is
    a contiguous [K, 2 tiles] block (k-major: tile (k, c) at 2k + c) in bank j % banks, slot j // banks."""
    K, N = wg.shape
    nb = dev.dram_grid_size().x
    np_ = N // 32
    slots = -(-np_ // nb)
    out = torch.zeros(slots * K, nb * 64, dtype=wg.dtype)
    for j in range(np_):
        b, s = j % nb, j // nb
        out[s * K : (s + 1) * K, b * 64 : b * 64 + 32] = wg[:, j * 32 : (j + 1) * 32]
        out[s * K : (s + 1) * K, b * 64 + 32 : (b + 1) * 64] = wu[:, j * 32 : (j + 1) * 32]
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))]),
            [slots * K, 64],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    return ttnn.from_torch(out[None, None], dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


def prefetch_spec(w, dev, M, K, n_out, x_dtype=ttnn.bfloat16, chunks=10, kw=8):
    """What a program right before fused_gate_up_geglu needs to prefetch the first `chunks` K chunks (of Kt / kw) of
    every core's first weight pair into the ring CB: (w, bytes of a dummy CB to list first (x's CB), landing CB bytes,
    {logical (x, y): (dram bank, byte offset)}). The landing CB is listed right after the dummy one."""
    Kt, nb, tbw = K // 32, dev.dram_grid_size().x, _TB[w.dtype]
    assert chunks <= Kt // kw
    where = {c: (j0 % nb, (j0 // nb) * Kt * 2 * tbw) for c, j0, _ in _plan(dev, n_out // 32)}
    return w, (M // 32) * Kt * _TB[x_dtype], chunks * kw * 2 * tbw, where


def fused_gate_up_geglu(
    x, w, *, n_out, out_dtype=ttnn.bfloat8_b, kx=8, kw=8, fidelity=ttnn.MathFidelity.HiFi2, pf_chunks=0
):
    """x [1, 1, M, K] bf16 interleaved L1, w from shard_gate_up, n_out = N (columns of each of gate / up) ->
    h = gelu_tanh(x Wg) * (x Wu) [1, 1, M, N] interleaved L1. kx / kw: K tiles per x multicast chunk / weight read.
    pf_chunks: chunks of each core's first pair already in the ring (prefetch_spec)."""
    dev = x.device()
    M, K = int(x.shape[-2]), int(x.shape[-1])
    Mt, Kt, Np = M // 32, K // 32, n_out // 32
    assert Kt % kx == 0 and Kt % kw == 0
    nb = dev.dram_grid_size().x
    tbw = _TB[w.dtype]
    plan = _plan(dev, Np)
    cores = [c for c, _, _ in plan]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, M, n_out]), out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
    )
    noc = lambda lx, ly: dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))  # noqa: E731
    sender = cores[0]
    rects = []
    for x0, y0, x1, y1 in _rects(dev, cores, noc):
        a0, a1 = noc(x0, y0), noc(x1, y1)
        n = (x1 - x0 + 1) * (y1 - y0 + 1)
        rects.append([a0.x, a0.y, a1.x, a1.y, n, int(x0 <= sender[0] <= x1 and y0 <= sender[1] <= y1)])
    assert sum(r[4] for r in rects) == len(cores)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), j0, n in plan:
        rd[cx][cy] = [
            w.buffer_address(),
            n,
            pf_chunks,
            *[v for j in range(j0, j0 + n) for v in (j % nb, (j // nb) * Kt * 2 * tbw)],
        ]
        s = (cx, cy) == sender
        wr[cx][cy] = [x.buffer_address(), out.buffer_address(), j0, n, int(s)] + (
            [len(rects), *[v for r in rects for v in r]] if s else []
        )
        cp[cx][cy] = [n]
    cset = core_set(cores)

    def cb(idx, tiles, dt):
        return ttnn.CBDescriptor(
            total_size=tiles * _TB[dt],
            core_ranges=cset,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=_TB[dt])],
        )

    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    desc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "pmlp_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Kt, kw],
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "pmlp_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, Kt, kx, Np, *ta(x), *ta(out)],
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "pmlp_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, Kt, kx, kw],
                runtime_args=cp,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=fidelity, fp32_dest_acc_en=True, dst_full_sync_en=False, math_approx_mode=False
                ),
            ),
        ],
        cbs=[cb(0, Mt * Kt, x.dtype), cb(1, 2 * Kt * 2, w.dtype), cb(16, 2 * Mt, out_dtype)],
        semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=cset, initial_value=0)],
    )
    ttnn.generic_op([x, w, out], desc)
    return out
