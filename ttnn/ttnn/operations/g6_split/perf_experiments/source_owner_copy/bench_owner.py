"""Same-process A/B bench: stock ttnn.split vs g6_split (real op) vs source-owner copy variants.

Reduced copy of generated/meta/g6_split/bench/bench_cases.py::test_bench_extra (same launch /
signpost / bit-exact-check protocol). Run from the tt-metal root:
    BENCH_CASES=tile_small BENCH_IMPL=stock,g6,owner:nc1 \
        scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k tile_small
    python3 <dir>/bench_report.py <ops_perf_results csv>
BENCH_IMPL: comma list of stock | g6 | owner:<variant> (owner_copy.VARIANTS), run in that order.
"""

import os
import sys
import zlib
from pathlib import Path

import pytest
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
from owner_copy import g6_split_owner, STATS  # noqa: E402
import importlib  # noqa: E402

_g6 = importlib.import_module("ttnn.operations.g6_split.g6_split")

LAUNCHES = int(os.environ.get("BENCH_LAUNCHES", "12"))
IMPLS = [s.strip() for s in os.environ.get("BENCH_IMPL", "stock,g6,owner:nc1").split(",") if s.strip()]

CASES = {
    # id: (shape, layout, input memory, split_size, dim, kwargs)
    "tile_small": ([64, 64], "TILE", "L1", 32, -1, {}),
    "tile_hs_in": ([128, 64], "TILE", "HS4x32x64", 32, -1, {}),
    "tile_l1_to_dram": ([1, 1, 256, 512], "TILE", "L1", 128, -1, {"memory_config": "DRAM"}),
    "rm_small": ([64, 64], "ROW_MAJOR", "L1", 32, -1, {}),
    "rm_hs_in": ([128, 64], "ROW_MAJOR", "HS4x32x64", 32, -1, {}),
    # domain cells (> 32 tiles)
    "big_l1_w": ([1, 1, 512, 1024], "TILE", "L1", 256, -1, {}),
    "big_l1_h": ([1, 1, 1024, 512], "TILE", "L1", 256, -2, {}),
    "big_hs4": ([4096, 64], "TILE", "HS4x1024x64", 32, -1, {}),
    "big_hs32": ([1, 1, 4096, 256], "TILE", "HS32x128x256", 128, -1, {}),
    "rm_l1_h": ([1, 1, 1024, 256], "ROW_MAJOR", "L1", 512, -2, {}),
}


def _signpost(name):
    try:
        from tracy import signpost

        signpost(name)
    except Exception:
        pass


GRID = [None]


def _memory_config(name):
    if name == "DRAM":
        return ttnn.DRAM_MEMORY_CONFIG
    if name == "L1":
        return ttnn.L1_MEMORY_CONFIG
    if name.startswith("HS"):  # HS<ncores>x<h>x<w>: height-sharded on the first ncores (row-wise) cores
        n, h, w = (int(v) for v in name[2:].split("x"))
        if n == 4:
            crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
        else:
            crs = ttnn.num_cores_to_corerangeset(n, GRID[0], True)
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [h, w], ttnn.ShardOrientation.ROW_MAJOR),
        )
    raise ValueError(name)


def _tensors(v):
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _impl(name):
    if name == "stock":
        return lambda x, s, d, **kw: ttnn.split(x, s, d, **kw)
    if name == "g6":
        return lambda x, s, d, **kw: _g6.g6_split(x, s, d, **kw)
    if name.startswith("owner:"):
        v = name.split(":", 1)[1]
        return lambda x, s, d, **kw: g6_split_owner(x, s, d, variant=v, **kw)
    raise ValueError(name)


wanted = [c.strip() for c in os.environ.get("BENCH_CASES", "").split(",") if c.strip()] or list(CASES)


@pytest.mark.parametrize("case_id", [c for c in wanted if c in CASES])
def test_owner_bench(case_id, device):
    import torch  # local: no global torch import under ttnn/ttnn

    shape, layout, mem, split_size, dim, kwargs = CASES[case_id]
    GRID[0] = device.compute_with_storage_grid_size()
    kwargs = {k: (_memory_config(v) if k == "memory_config" else v) for k, v in kwargs.items()}
    seed = zlib.crc32(case_id.encode()) & 0x7FFFFFFF
    torch.manual_seed(seed)
    torch_x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(
        torch_x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT if layout == "TILE" else ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_memory_config(mem),
    )
    ttnn.synchronize_device(device)
    expected = torch.split(torch_x, split_size, dim)
    for impl in IMPLS:
        fn = _impl(impl)
        kept = fn(x, split_size, dim, **kwargs)
        ttnn.synchronize_device(device)
        info = STATS.pop("last", None) if impl.startswith("owner") else None
        _signpost(f"BENCH_B_{impl}")
        for _ in range(2, LAUNCHES + 1):
            res = fn(x, split_size, dim, **kwargs)
            ttnn.synchronize_device(device)
            for t in _tensors(res):
                ttnn.deallocate(t)
        _signpost(f"BENCH_E_{impl}")
        assert len(kept) == len(expected)
        for i, (piece, ref) in enumerate(zip(kept, expected)):
            got = ttnn.to_torch(piece).to(torch.bfloat16)
            assert list(got.shape) == list(ref.shape), f"{impl} piece {i} shape"
            assert torch.equal(got.view(torch.int16), ref.contiguous().view(torch.int16)), f"{impl} piece {i} differs"
        for t in kept:
            ttnn.deallocate(t)
        print(f"\nBENCH_OK case={case_id} impl={impl} bit-exact info={info}", flush=True)
