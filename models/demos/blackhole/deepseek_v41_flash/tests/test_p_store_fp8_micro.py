# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone store, the latent write's fp8 conversion (micro, device): can the bf16 -> fp8 e4m3 conversion leave the scalar cores?

Today PagedPStore.write_latents = rel7's paged_scatter_rows: each core converts its rows on its RISC (row_scatter.cpp bf16_to_e4m3:
round to nearest even, saturating at 448 = 0x7E, inf -> +-0x7E, NaN -> +-0x7F, bf16 subnormals -> +-0, e4m3 subnormals by shift) and
writes them through the page table. audit-p G4 [M]: a converting gather costs 0.149 us/row on 64 cores, a raw DMA one 0.0094.
Candidate: ttnn.typecast to fp8_e4m3 on the compute cores (ROW_MAJOR directly, or TILE -> typecast -> ROW_MAJOR), then rel7's DMA-only
kx_raw_copy.row_copy_raw (512 B rows) through the same ids. The gate is BIT-EXACTNESS with rel7's conversion.

  1. every bf16 bit pattern (65,536, as [128, 512]) through each candidate path -> bytes vs pf_two_node/zc_emit.bf16_to_e4m3_np (a
     copy of rel7's kernel conversion, equal to it on all patterns [M pfdec]); mismatches split by class (finite in range, |x| > 448,
     e4m3 subnormal range, bf16 subnormal, inf, NaN)
  2. chunk-sized rows (5120 x 512, ratio-1 source; normal data and a heavy-tailed mix): paged_scatter_rows (64 / max cores) vs the
     candidate + row_copy_raw: pool bytes equal, device time (median of PFP8_REPS, synced around each)
Out: PSTORE_OUT/pstore_fp8_micro.json + PFP8_RESULT lines.
"""
import json
import os
import time

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn

OUT = os.environ.get("PSTORE_OUT", "/tmp")
REPS = int(os.environ.get("PFP8_REPS", "10"))
N = int(os.environ.get("PFP8_ROWS", "5120"))


def _lut():
    from pf_two_node.zc_emit import bf16_to_e4m3_np

    return torch.from_numpy(bf16_to_e4m3_np(np.arange(65536, dtype=np.uint32)).astype(np.uint8))


def _classes():
    b = torch.arange(65536, dtype=torch.int64)
    e, m = (b >> 7) & 0xFF, b & 0x7F
    x = b.to(torch.int16).view(torch.bfloat16).float()
    cls = {
        "nan": (e == 0xFF) & (m != 0),
        "inf": (e == 0xFF) & (m == 0),
        "bf16_subnormal": (e == 0) & (m != 0),
        "over_448": (e != 0xFF) & (x.abs() > 448),
        "e4m3_subnormal": (e != 0) & (x.abs() < 2.0**-6) & (x.abs() > 0),
    }
    cls["finite_in_range"] = (e != 0xFF) & ~cls["over_448"] & ~cls["e4m3_subnormal"] & ~cls["bf16_subnormal"]
    return cls


def _rep(md, x, dtype, layout):
    return ttnn.from_torch(x, device=md, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(md))


def _bytes(t):
    """the fp8 bytes of device 0's shard. ttnn cannot to_torch an FP8_E4M3 tensor ([M .32]: 'FP8_E4M3 single-device to_torch
    is not supported'): the rows are copied byte for byte (rel7's DMA-only row_copy_raw, 512 B rows) into a uint8 tensor first."""
    from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

    md = t.device()
    n = 1
    for v in list(t.shape)[:-1]:
        n *= int(v)
    w = int(t.shape[-1])
    u8 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, n, w]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
    ids = _rep(md, torch.arange(n, dtype=torch.int32).reshape(1, n), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    row_copy_raw(u8, ttnn.reshape(t, [1, 1, n, w]), ids, n)
    h = ttnn.to_torch(ttnn.get_device_tensors(u8)[0]).contiguous().reshape(-1).to(torch.uint8)
    ttnn.deallocate(u8)
    ttnn.deallocate(ids)
    return h


def _to_fp8(md, x_rm, path):
    """bf16 ROW_MAJOR [1, 1, n, 512] -> fp8_e4m3 ROW_MAJOR, by ``path``; -> (tensor, temporaries)"""
    if path == "rm":
        return ttnn.typecast(x_rm, ttnn.fp8_e4m3), []
    t = ttnn.to_layout(x_rm, ttnn.TILE_LAYOUT)
    f = ttnn.typecast(t, ttnn.fp8_e4m3)
    r = ttnn.to_layout(f, ttnn.ROW_MAJOR_LAYOUT)
    return r, [t, f]


@pytest.mark.parametrize("mesh_device", [pytest.param((4, 8), id="4x8")], indirect=True)
@pytest.mark.timeout(3600)
def test_p_store_fp8_micro(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw
    from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import paged_scatter_rows

    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    res = {"rows": N, "reps": REPS, "exact": {}, "time_ms": {}, "pool_equal": {}}
    lut, cls = _lut(), _classes()
    # ---- 1. every bf16 pattern
    pat = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(1, 1, 128, 512)
    x = _rep(md, pat, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    ok_paths = []
    for path in ("rm",):  # (tile: [M .32] 'Only ROW_MAJOR layout is supported for FP8_E4M3 dtype')
        try:
            y, tmp = _to_fp8(md, x, path)
            got = _bytes(y)
        except Exception as e:  # noqa: BLE001 - a path the op does not support is a result, not an error
            res["exact"][path] = f"unsupported: {type(e).__name__}: {str(e)[:300]}"
            logger.info(f"PFP8 path {path}: unsupported ({type(e).__name__})")
            continue
        bad = got != lut
        res["exact"][path] = dict(
            mismatches=int(bad.sum()),
            by_class={k: int((bad & v).sum()) for k, v in cls.items()},
            examples=[(hex(int(i)), hex(int(got[i])), hex(int(lut[i]))) for i in torch.nonzero(bad).reshape(-1)[:12]],
        )
        if int((bad & cls["finite_in_range"]).sum()) == 0:
            ok_paths.append(path)
        for t in [y, *tmp]:
            if t.is_allocated():
                ttnn.deallocate(t)
        logger.info(f"PFP8 path {path}: {res['exact'][path]['mismatches']} mismatches {res['exact'][path]['by_class']}")
    # ---- 2. chunk-sized rows: today's converting scatter vs candidate + raw copy
    g = torch.Generator().manual_seed(11)
    data = {
        "normal": torch.randn(N, 512, generator=g),
        "heavy": torch.randn(N, 512, generator=g) * torch.exp(torch.randn(N, 1, generator=g) * 3),
    }
    M = 4 * N + 640
    perm = torch.randperm(M, generator=g)[:N].to(torch.int32)  # scattered destination rows
    ids = _rep(md, perm.reshape(1, N), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    grid = md.compute_with_storage_grid_size()
    from models.demos.blackhole.deepseek_v41_flash.tt.p_store import fp8_lut15, scatter_lut

    lut_t = _rep(md, fp8_lut15().reshape(1, -1), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT)
    # (the LUT kernel on every bf16 pattern: 128 rows of the pattern table, ids 0..127 -> bytes vs rel7's conversion)
    pool_p = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 128, 512]), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
    ids_p = _rep(md, torch.arange(128, dtype=torch.int32).reshape(1, 128), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    scatter_lut(pool_p, x, ids_p, lut_t, n_cores=64)
    got = _bytes(pool_p)
    res["exact"]["lut_kernel"] = dict(mismatches=int((got != lut).sum()), by_class={k: int(((got != lut) & v).sum()) for k, v in cls.items()})
    logger.info(f"PFP8 lut kernel: {res['exact']['lut_kernel']}")
    for t_ in (pool_p, ids_p):
        ttnn.deallocate(t_)
    for dname, xs in data.items():
        src = _rep(md, xs.to(torch.bfloat16).reshape(1, 1, N, 512), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        pools = {}
        variants = [("scatter64", 64), ("scatter_max", int(grid.x) * int(grid.y)), ("lut64", 64), ("lut_max", int(grid.x) * int(grid.y))]
        variants += [(f"cast_{p}+raw", p) for p in ok_paths]
        for name, arg in variants:
            pool = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, 512]), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)

            def once():
                if name.startswith("scatter"):
                    paged_scatter_rows(pool, src, ids, n_cores=arg)
                    return
                if name.startswith("lut"):
                    scatter_lut(pool, src, ids, lut_t, n_cores=arg)
                    return
                y, tmp = _to_fp8(md, src, arg)
                row_copy_raw(pool, y, ids, N)
                for t in [y, *tmp]:
                    ttnn.deallocate(t)

            once()  # (compile)
            ttnn.synchronize_device(md)
            ts = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                once()
                ttnn.synchronize_device(md)
                ts.append(1e3 * (time.perf_counter() - t0))
            res["time_ms"][f"{dname}:{name}"] = dict(median=round(sorted(ts)[len(ts) // 2], 3), min=round(min(ts), 3))
            pools[name] = _bytes(pool).reshape(M, 512)[perm.long()]
            ttnn.deallocate(pool)
        ref = pools["scatter64"]
        res["pool_equal"][dname] = {k: bool(torch.equal(v, ref)) for k, v in pools.items()}
        ttnn.deallocate(src)
        logger.info(f"PFP8 {dname}: times {res['time_ms']} equal {res['pool_equal'][dname]}")
    json.dump(res, open(os.path.join(OUT, "pstore_fp8_micro.json"), "w"), indent=1)
    logger.info(f"PFP8_RESULT {json.dumps(res)[:3000]}")
