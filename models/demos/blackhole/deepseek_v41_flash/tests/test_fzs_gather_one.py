# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""fz_sdpa one-chip DRAM read microbenchmark (1x1 mesh, no compute; tt/sdpa2_kernels/fzs_gather_bench.cpp).

The sparse SDPA cores of T query rows x G=5 key splits (sdpa2 layout: rectangle of width 10 from core (0, 0)) each read their keys:
  gather  every core gathers its 128 index-row keys (512 B rows of a fp8 pool), the stock sdpa2 access;
  cache   split 0 gathers its 128 (ring) keys, splits 1..4 read their chunk as ONE interleaved DRAM page of 69,632 B (64 bfp8_b tiles);
  ctiles  as cache, but splits 1..4 read 64 tile pages of 1,088 B each.
Index patterns (gather / the split-0 part of cache): rand (independent random rows), olap (rows of a user: the ring shifted by one per row,
compressed picks sharing 76 % with the user's base set), same (every row of a user equal), seq (consecutive pool rows).
Time: the traced wall of KFZ_N calls with REPS = 1 and REPS = 1 + KFZ_R in the kernel; (t_hi - t_lo) / KFZ_R = device us per gather.
Prints FZS_GATHER lines; json to KFA_OUT/fzs_gather.json.
"""

import json
import os
import time

import torch

import ttnn

OUT = os.environ.get("KFA_OUT", "/tmp")
Ts = [int(v) for v in os.environ.get("KFZ_T", "4,8,12,16,24").split(",") if v]
MODES = os.environ.get("KFZ_MODES", "gather,cache,ctiles").split(",")
PATS = os.environ.get("KFZ_PATS", "rand,olap,same,seq").split(",")
N = int(os.environ.get("KFZ_N", "10"))
R = int(os.environ.get("KFZ_R", "10"))
NQ = {4: 4, 6: 6, 8: 4, 12: 6, 16: 4, 24: 6}
POOL = 1 << 20
TOPK, G, KROWS, PB, NT = 640, 5, 128, 69632, 64
KDIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt", "sdpa2_kernels", "fzs_gather_bench.cpp"
)


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def make_idx(T, nq, pat, g):
    rows = []
    for u in range(T // nq):
        ring0 = 900_000 + u * 160
        comp = torch.randperm(800_000, generator=g)[:512]
        for j in range(nq):
            if pat == "seq":
                rows.append(list(range(u * 4096 + j * TOPK, u * 4096 + (j + 1) * TOPK)))
                continue
            if pat == "rand":
                rows.append(torch.randint(0, POOL, (TOPK,), generator=g).tolist())
                continue
            ring = [ring0 + ((8000 + j - 127 + o) % 160) for o in range(128)]
            c = comp.clone()
            if pat == "olap" and j > 0:
                k = int(512 * 0.24)
                pos = torch.randperm(512, generator=g)[:k]
                c[pos] = torch.randint(0, 800_000, (k,), generator=g)
            rows.append(ring + c.sort().values.tolist())
    return rows


def test_fzs_gather_one():
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384, trace_region_size=50_000_000)
    res = {"cases": []}
    try:
        grid = md.compute_with_storage_grid_size()
        kv = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, POOL, 512]), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )
        npg = 24 * 4
        big = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, npg, PB]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )
        til = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, 32 * npg * NT]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )
        g = torch.Generator().manual_seed(5)
        for T in Ts:
            nq = NQ[T]
            n = T * G
            from models.demos.blackhole.deepseek_v41_flash.tt.sdpa2 import _rect_width

            w = _rect_width(n, G, grid)
            cs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(w - 1, n // w - 1))])
            cores = [(i % w, i // w) for i in range(n)]
            for pat in PATS:
                rows = make_idx(T, nq, pat, g)
                idx = ttnn.from_torch(
                    torch.tensor(rows, dtype=torch.int32).reshape(1, 1, T, TOPK),
                    device=md,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for mode in MODES:
                    if pat != PATS[0] and mode != "gather" and pat not in ("olap",):
                        continue

                    def prog(reps):
                        rt = ttnn.RuntimeArgs()
                        for i, (x, y) in enumerate(cores):
                            t, s = i // G, i % G
                            m = 0 if (mode == "gather" or s == 0) else (1 if mode == "cache" else 2)
                            pg = (t * 4 + s - 1) * (1 if m == 1 else NT) if m else 0
                            rt[x][y] = [m, t, s * KROWS, pg]
                        cbs = [
                            ttnn.CBDescriptor(
                                total_size=PB,
                                core_ranges=cs,
                                format_descriptors=[
                                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PB)
                                ],
                            ),
                            ttnn.CBDescriptor(
                                total_size=TOPK * 4,
                                core_ranges=cs,
                                format_descriptors=[
                                    ttnn.CBFormatDescriptor(
                                        buffer_index=1, data_format=ttnn.bfloat16, page_size=TOPK * 4
                                    )
                                ],
                            ),
                        ]

                        def kd(sel, cfg):
                            return ttnn.KernelDescriptor(
                                kernel_source=KDIR,
                                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                core_ranges=cs,
                                compile_time_args=[TOPK, reps, sel, 0, 1, PB, NT]
                                + _acc(kv)
                                + _acc(idx)
                                + _acc(big)
                                + _acc(til),
                                runtime_args=rt,
                                common_runtime_args=[
                                    kv.buffer_address(),
                                    idx.buffer_address(),
                                    big.buffer_address(),
                                    til.buffer_address(),
                                ],
                                config=cfg,
                            )

                        p = ttnn.ProgramDescriptor(
                            kernels=[kd(0, ttnn.ReaderConfigDescriptor()), kd(1, ttnn.WriterConfigDescriptor())],
                            semaphores=[],
                            cbs=cbs,
                        )
                        p.custom_program_hash = (0xF25 << 40) | (hash((T, pat, mode, reps)) & ((1 << 40) - 1))
                        return lambda: ttnn.generic_op([kv, idx, big, til], p)

                    walls = []
                    for reps in (1, 1 + R):
                        fn = prog(reps)
                        fn()
                        ttnn.synchronize_device(md)
                        tid = ttnn.begin_trace_capture(md, cq_id=0)
                        for _ in range(N):
                            fn()
                        ttnn.end_trace_capture(md, tid, cq_id=0)
                        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
                        ts = []
                        for _ in range(5):
                            t0 = time.perf_counter()
                            ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
                            ts.append((time.perf_counter() - t0) / N * 1e6)
                        ttnn.release_trace(md, tid)
                        walls.append(sorted(ts)[2])
                    us = (walls[1] - walls[0]) / R
                    case = dict(T=T, pat=pat, mode=mode, cores=n, call1_us=walls[0], per_gather_us=us)
                    res["cases"].append(case)
                    print(
                        f"FZS_GATHER T={T} pat={pat} mode={mode} cores={n} call_us={walls[0]:.2f} per_gather_us={us:.2f}",
                        flush=True,
                    )
                ttnn.deallocate(idx)
        print("FZS_GATHER_DONE", flush=True)
    finally:
        json.dump(res, open(os.path.join(OUT, "fzs_gather.json"), "w"), indent=1)
        ttnn.close_mesh_device(md)
