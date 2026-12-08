"""Bench for perf experiment B (self-contained per-RISC copy). Derived from
generated/meta/g6_split/bench/bench_cases.py (test_bench_extra), with every impl in one process.

BENCH_CASES=<id>[,<id>]  BENCH_IMPLS=stock,g6,sc:<variant>,...  BENCH_LAUNCHES (default 12)
Each impl: launch 1 outside its signposts BENCH_B_<impl> .. BENCH_E_<impl>, launches 2..N inside.
Every impl is checked bit-exactly against torch.split on launch 1.
Run:  scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k <case>
Read: python3 <dir>/bench_sc_report.py <ops_perf_results csv>
"""

from __future__ import annotations

import importlib
import os
import sys
import zlib
from pathlib import Path

import pytest
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
from sc_split import sc_split  # noqa: E402

g6_split = importlib.import_module("ttnn.operations.g6_split.g6_split").g6_split

LAUNCHES = int(os.environ.get("BENCH_LAUNCHES", "12"))
IMPLS = [s.strip() for s in os.environ.get("BENCH_IMPLS", "stock,g6,sc:r2_m1_b16_p1_row").split(",") if s.strip()]

CASES = {
    # id: (shape, dtype, layout, input memory, split_size, dim, kwargs)
    "tile_small": ([64, 64], "bfloat16", "TILE", "L1", 32, -1, {}),
    "tile_hs_in": ([128, 64], "bfloat16", "TILE", "HS4x32x64", 32, -1, {}),
    "tile_l1_to_dram": ([1, 1, 256, 512], "bfloat16", "TILE", "L1", 128, -1, {"memory_config": "DRAM"}),
    "tile_batch": ([8, 4, 64, 256], "bfloat16", "TILE", "DRAM", 2, 0, {}),
    "prod": ([1, 1, 32, 248320], "bfloat16", "TILE", "DRAM", 62080, 3, {}),
    "hs_big": ([1024, 256], "bfloat16", "TILE", "HS8x128x256", 128, -1, {}),
    "hs_to_dram": ([128, 64], "bfloat16", "TILE", "HS4x32x64", 32, -1, {"memory_config": "DRAM"}),
    "hs_ragged": ([96, 64], "bfloat16", "TILE", "HS2x64x64", 32, -1, {}),
    "tile_mid": ([1, 1, 512, 1024], "bfloat16", "TILE", "DRAM", 256, -1, {}),
}


def _memory_config(name):
    if name == "DRAM":
        return ttnn.DRAM_MEMORY_CONFIG
    if name == "L1":
        return ttnn.L1_MEMORY_CONFIG
    if name == "HS4x32x64":
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [32, 64], ttnn.ShardOrientation.ROW_MAJOR),
        )
    if name == "HS8x128x256":  # height-sharded on cores (0,0)..(0,7), shard [128, 256]
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 7))})
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [128, 256], ttnn.ShardOrientation.ROW_MAJOR),
        )
    if name == "HS2x64x64":  # height-sharded on cores (0,0)..(0,1), shard [64, 64] (last shard partial)
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))})
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [64, 64], ttnn.ShardOrientation.ROW_MAJOR),
        )
    raise ValueError(name)


def _signpost(name):
    try:
        from tracy import signpost

        signpost(name)
    except Exception:
        pass


def _op(impl):
    if impl == "stock":
        return lambda x, s, d, **kw: ttnn.split(x, s, d, **kw)
    if impl == "g6":
        return lambda x, s, d, **kw: g6_split(x, s, d, **kw)
    assert impl.startswith("sc:"), impl
    v = impl[3:]
    return lambda x, s, d, **kw: sc_split(x, s, d, variant=v, **kw)


def _selected():
    wanted = [c.strip() for c in os.environ.get("BENCH_CASES", "").split(",") if c.strip()]
    return [pytest.param(c, id=c) for c in (wanted or list(CASES))]


@pytest.mark.parametrize("case_id", _selected())
def test_sc_bench(case_id, device):
    import torch  # local: no global torch import under ttnn/ttnn

    shape, dtype, layout, mem, split_size, dim, kwargs = CASES[case_id]
    kwargs = {k: (_memory_config(v) if k == "memory_config" else v) for k, v in kwargs.items()}
    seed = zlib.crc32(case_id.encode()) & 0x7FFFFFFF
    grid = device.compute_with_storage_grid_size()
    print(f"\nBENCH_DEVICE arch={device.arch()} worker_grid={grid.x}x{grid.y}", flush=True)
    torch.manual_seed(seed)
    torch_x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(
        torch_x,
        dtype=getattr(ttnn, dtype),
        layout=ttnn.TILE_LAYOUT if layout == "TILE" else ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_memory_config(mem),
    )
    ttnn.synchronize_device(device)
    expected = torch.split(torch_x, split_size, dim)
    failures = []
    for impl in IMPLS:
        op = _op(impl)
        kept = op(x, split_size, dim, **kwargs)
        ttnn.synchronize_device(device)
        _signpost(f"BENCH_B_{impl}")
        for _ in range(2, LAUNCHES + 1):
            res = op(x, split_size, dim, **kwargs)
            ttnn.synchronize_device(device)
            for t in res:
                ttnn.deallocate(t)
        _signpost(f"BENCH_E_{impl}")
        ok = len(kept) == len(expected)
        for piece, ref in zip(kept, expected):
            got = ttnn.to_torch(piece).to(torch.bfloat16)
            ok = (
                ok
                and list(got.shape) == list(ref.shape)
                and torch.equal(got.view(torch.int16), ref.contiguous().view(torch.int16))
            )
        for t in kept:
            ttnn.deallocate(t)
        print(f"BENCH_OK case={case_id} impl={impl} bitexact={ok}", flush=True)
        if not ok:
            failures.append(impl)
    assert not failures, f"not bit-exact: {failures}"
