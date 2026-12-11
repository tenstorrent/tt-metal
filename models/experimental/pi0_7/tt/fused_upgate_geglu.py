# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Expert MLP front in one ttnn.generic_op: up * gelu_tanh(gate) = geglu(h @ [W_up | W_gate]).

The stock 1D multicast matmul for a 64-row h is bound by its per-block in0 multicast handshakes, not by math, and
reading weights scattered over interleaved L1 from 72 cores at once is slow too. Here each core's weight columns
(up j, gate j for its NCOL output columns) are its own L1 shard (shard_upgate), h is multicast once in K chunks, and
the core accumulates its up and gate tiles in one fp32 DST block and applies the geglu there, so the [64, 2F]
intermediate never exists (see kernels/ugg_*.cpp)."""

from __future__ import annotations

from pathlib import Path

import torch
import ttnn

_K = Path(__file__).resolve().parent / "kernels"


def shard_upgate(w, device, ncol=2, dtype=ttnn.bfloat8_b, home=False):
    """w [K, 2F] torch ([up | gate] columns) -> width-sharded L1 tensor: core i holds up columns i*ncol .. and the
    matching gate columns as one [K, 2 * ncol * 32] shard (first n = F / (32 * ncol) cores, row-major).
    home=True: (the same tensor DRAM interleaved, the L1 memory config): ttnn.to_memory_config makes the L1 one."""
    K, F2 = w.shape[-2], w.shape[-1]
    F = F2 // 2
    n = F // (32 * ncol)
    up, gate = w[..., :F].reshape(K, n, ncol * 32), w[..., F:].reshape(K, n, ncol * 32)
    ws = torch.cat([up, gate], -1).reshape(1, 1, K, F2)
    g = device.compute_with_storage_grid_size()
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(n, g, True), [K, 2 * ncol * 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    if home:
        return ttnn.from_torch(ws, dtype, layout=ttnn.TILE_LAYOUT, device=device), mc
    return ttnn.from_torch(ws, dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


def upgate_out_config(M, F, w):
    """width-sharded output on the kernel's own cores: core i's [M, 32 * ncol] result stays where it is computed"""
    spec = w.memory_config().shard_spec
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(spec.grid, [M, int(spec.shape[1]) // 2], ttnn.ShardOrientation.ROW_MAJOR),
    )


def fused_upgate_geglu(
    h, w, *, kc=8, fidelity=ttnn.MathFidelity.LoFi, memory_config=None, sharded_out=False, out_dtype=None, prefetch=None
):
    """h [1,1,M,K] bf16 tile interleaved, w from shard_upgate -> [1,1,M,F] (bf16 interleaved by default).
    sharded_out: width-sharded on the kernel's cores instead (upgate_out_config), as fused_down takes it.
    prefetch: a fused_down weight (shard_down): every core also reads its tiles of it into the landing CB that the
    fused_down call right after this one finds at the same address (fused_down(..., prefetched=True))."""
    dev = h.device()
    M, K = int(h.shape[-2]), int(h.shape[-1])
    spec = w.memory_config().shard_spec
    F = int(w.shape[-1]) // 2
    ncol = int(spec.shape[1]) // 64
    Mt, Kt, Ft = M // 32, K // 32, F // 32
    n = Ft // ncol
    assert int(w.shape[-2]) == K and Kt % kc == 0 and Mt * 2 * ncol <= 8 and spec.grid.num_cores() == n
    out_dtype = out_dtype or ttnn.bfloat16
    omc = upgate_out_config(M, F, w) if sharded_out else memory_config or ttnn.L1_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, F]), out_dtype, ttnn.TILE_LAYOUT, dev, omc)
    pf_tiles, pf_args, pf_cb = 0, {}, []
    if prefetch is not None:
        from models.experimental.pi0_7.tt.fused_down import prefetch_plan

        pf_tiles, pf_args, pf_cb = prefetch_plan(dev, prefetch)
        pf_tb = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}[prefetch.dtype]
    g = dev.compute_with_storage_grid_size()
    core_set = spec.grid
    # h multicast rectangles over the cores' rows, split where Blackhole's NoC columns jump (logical 6 -> 7); core 0
    # sends to all of them (one sender per rectangle is 2 us faster alone but hung inside the 16-chip pipeline)
    noc = lambda lx, ly: dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))  # noqa: E731
    widths = [min(g.x, n - y * g.x) for y in range(-(-n // g.x))]
    rects, y0 = [], 0
    while y0 < len(widths):
        y1 = y0
        while y1 + 1 < len(widths) and widths[y1 + 1] == widths[y0]:
            y1 += 1
        x0 = 0
        for lx in range(1, widths[y0] + 1):
            if lx == widths[y0] or noc(lx, y0).x != noc(lx - 1, y0).x + 1:
                a0, a1 = noc(x0, y0), noc(lx - 1, y1)
                rects.append([a0.x, a0.y, a1.x, a1.y, (lx - x0) * (y1 - y0 + 1), int(x0 == 0 and y0 == 0)])
                x0 = lx
        y0 = y1 + 1
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i in range(n):
        x, y = i % g.x, i // g.x
        rd[x][y] = (
            [int(i == 0), len(rects), *[v for r in rects for v in r]] if i == 0 else [0, *pf_args.get((x, y), [])]
        )
        wr[x][y] = [out.buffer_address(), i * ncol, int(i == 0), h.buffer_address(), *pf_args.get((x, y), [0, 0, 0])]

    def cb(idx, tiles, dt):
        tb = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}[dt]
        return ttnn.CBDescriptor(
            total_size=tiles * tb,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=tb)],
        )

    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(_K / "ugg_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[Mt, Kt, kc, pf_tiles // 2],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(_K / "ugg_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[
                Mt,
                Kt,
                Ft,
                ncol,
                kc,
                int(sharded_out),
                pf_tiles,
                pf_tiles // 2,
                2 * ncol,
                *ta(out),
                *ta(h),
            ],
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(_K / "ugg_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[Mt, Kt, ncol, kc, 1],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fidelity, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
            ),
        ),
    ]
    if pf_tiles:
        own = {(i % g.x, i // g.x) for i in range(n)}
        rest = [xy for xy in pf_args if xy not in own]
        prt = ttnn.RuntimeArgs()
        for x, y in rest:
            prt[x][y] = pf_args[(x, y)]
        from models.experimental.pi0_7.tt.fused_mm64 import core_set as as_ranges

        rcores = as_ranges(rest)
        h1 = pf_tiles // 2
        prt1 = ttnn.RuntimeArgs()
        for x, y in rest:
            a, b_, o = pf_args[(x, y)]
            prt1[x][y] = [a, b_, o + h1 * pf_tb]
        for cta, rta, cfg in (
            ([h1, 0, 7], prt, ttnn.ReaderConfigDescriptor()),
            ([pf_tiles - h1, h1, 7], prt1, ttnn.WriterConfigDescriptor()),
        ):
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(_K / "dram_prefetch.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=rcores,
                    compile_time_args=cta,
                    runtime_args=rta,
                    config=cfg,
                )
            )
    desc = ttnn.ProgramDescriptor(
        kernels=kernels,
        cbs=[
            *pf_cb,  # first, so it lands where fused_down's weight CB will be
            cb(0, Mt * Kt, h.dtype),
            ttnn.cb_descriptor_from_sharded_tensor(1, w),
            ttnn.cb_descriptor_from_sharded_tensor(16, out) if sharded_out else cb(16, Mt * ncol, out_dtype),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in (0, 1)],
    )
    ttnn.generic_op([h, w, out] + ([prefetch] if pf_tiles else []), desc)
    return out
