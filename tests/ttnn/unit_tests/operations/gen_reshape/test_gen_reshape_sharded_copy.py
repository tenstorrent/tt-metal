"""Refinement 6b: copies of L1 height / width / block sharded TILE inputs.

- test_native_output_config_sweep: >= 50 random non-view reshapes per sharded layout (grids 1..12 cores, ragged
  shards, ranks 2..4). native_sharded_output_config(input config, native output padded shape) must `==` native's
  output MemoryConfig on every case it derives (rank 3: once a tensor is allocated with it, see below) (it derives every TILE ROW_MAJOR-orientation case sampled).
- test_sharded_copy_matches_native: gen_reshape vs native on representative copies — one generic_op, the same bits,
  shape, padded shape and MemoryConfig.
"""
import math
import random

import pytest
import torch
import ttnn

from ttnn.operations.gen_reshape import gen_reshape
from ttnn.operations.gen_reshape.gen_reshape import native_sharded_output_config

KINDS = {
    "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
}
GRIDS = [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (7, 1), (8, 1), (2, 2), (3, 2), (4, 3), (1, 3), (1, 5), (2, 5), (3, 3)]
SWEEP_CASES = 60


def _mc(kind, grid, shard, start=(0, 0)):
    end = ttnn.CoreCoord(start[0] + grid[0] - 1, start[1] + grid[1] - 1)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*start), end)])
    return ttnn.MemoryConfig(
        KINDS[kind], ttnn.BufferType.L1, ttnn.ShardSpec(cores, shard, ttnn.ShardOrientation.ROW_MAJOR)
    )


def _input_rows_width(kind, grid, shard):
    n = grid[0] * grid[1]
    if kind == "h":
        return n * shard[0], shard[1]
    if kind == "w":
        return shard[0], n * shard[1]
    return grid[1] * shard[0], grid[0] * shard[1]


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def _sweep_cases(kind):
    rng = random.Random(f"g6-6b-{kind}")
    cases = []
    while len(cases) < SWEEP_CASES:
        grid = rng.choice(GRIDS)
        shard = [32 * rng.choice([1, 2, 3]), 32 * rng.choice([1, 2, 3, 4, 5])]
        rows, width = _input_rows_width(kind, grid, shard)
        rank = rng.choice([2, 3, 4, 4])
        rest, dims = rows * width, []
        for _ in range(rank - 1):
            d = rng.choice(_divisors(rest))
            dims.append(d)
            rest //= d
        dims.append(rest)
        rng.shuffle(dims)
        out = tuple(dims)
        if out[-1] == width or out[-1] > 8192:
            continue  # a view (last dim kept) or a very wide row
        out_h = out[-2]
        padded_volume = math.prod(out[:-2]) * (-(-out_h // 32) * 32) * (-(-out[-1] // 32) * 32)
        if padded_volume > min(8 * rows * width, 1 << 20):
            continue  # heavy tile padding: native's L1 allocation fails
        cases.append((grid, shard, (1, 1, rows, width), out))
    return cases


@pytest.mark.parametrize("kind", list(KINDS))
def test_native_output_config_sweep(device, kind):
    derived = mismatched = 0
    for grid, shard, in_shape, out_shape in _sweep_cases(kind):
        x = ttnn.from_torch(
            torch.randn(in_shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=_mc(kind, grid, shard),
        )
        try:
            ref = ttnn.reshape(x, list(out_shape))
        except RuntimeError:
            ttnn.deallocate(x)
            continue  # native cannot allocate its output either
        ttnn.deallocate(x)
        want, ref_shape = ref.memory_config(), ref.shape
        got = native_sharded_output_config(_mc(kind, grid, shard), ref.padded_shape)
        ttnn.deallocate(ref)
        if got is None:
            continue
        derived += 1
        if len(out_shape) == 3:
            # Rank 3: the derived config is an ND spec, which TTNN resolves to native's legacy-plus-ND form only when
            # a tensor is allocated with it (no Python constructor builds the resolved form directly).
            probe = ttnn.allocate_tensor_on_device(ref_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, got)
            got = probe.memory_config()
            ttnn.deallocate(probe)
        if got != want:
            mismatched += 1
            print(f"MISMATCH {kind} {grid} {shard} {in_shape}->{out_shape}: {got} vs native {want}")
    assert mismatched == 0
    assert derived >= 50, f"only {derived} cases derived"


# (id, kind, grid, shard, input shape, output shape, dtype)
COPIES = [
    ("hs-8", "h", (8, 1), [32, 64], (1, 1, 256, 64), (1, 1, 128, 128), ttnn.bfloat16),
    ("hs-ragged", "h", (3, 1), [32, 64], (1, 1, 96, 64), (8, 1, 256, 3), ttnn.bfloat16),
    ("hs-single-shard-to-ws", "h", (2, 1), [32, 64], (1, 1, 64, 64), (1, 1, 32, 128), ttnn.bfloat16),
    ("hs-2d-grid", "h", (4, 2), [32, 64], (1, 1, 256, 64), (1, 1, 128, 128), ttnn.float32),
    ("hs-rank3", "h", (4, 1), [64, 64], (1, 1, 256, 64), (2, 64, 128), ttnn.bfloat16),
    ("ws-8", "w", (8, 1), [32, 640], (1, 1, 16, 5120), (1, 1, 32, 2560), ttnn.bfloat16),
    ("ws-batched-hpad-nd", "w", (4, 1), [32, 256], (1, 8, 1024), (8, 1, 1024), ttnn.bfloat16),
    ("ws-ragged", "w", (3, 1), [32, 64], (1, 1, 32, 192), (1, 1, 16, 384), ttnn.bfloat16),
    ("ws-bf8", "w", (4, 1), [32, 128], (1, 1, 32, 512), (1, 1, 64, 256), ttnn.bfloat8_b),
    ("ws-int32", "w", (4, 1), [32, 64], (1, 1, 32, 256), (1, 2, 32, 128), ttnn.int32),
    ("bs-2x2", "b", (2, 2), [32, 128], (1, 1, 64, 256), (1, 1, 128, 128), ttnn.bfloat16),
    ("bs-trimmed", "b", (5, 1), [32, 128], (1, 1, 32, 640), (1, 1, 5, 4096), ttnn.bfloat16),
    ("bs-4x2", "b", (4, 2), [64, 64], (1, 1, 128, 256), (1, 1, 256, 128), ttnn.bfloat16),
    ("bs-col-trim", "b", (2, 5), [32, 32], (1, 1, 160, 64), (1, 8, 16, 80), ttnn.bfloat16),
    ("bs-rank2", "b", (3, 3), [64, 64], (1, 1, 192, 192), (48, 768), ttnn.bfloat16),
    ("bs-rank3-grid2d", "b", (2, 5), [64, 128], (1, 1, 320, 256), (10, 64, 128), ttnn.bfloat16),
]


def _bits(t):
    t = ttnn.to_torch(t)
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    return t.view(torch.int32) if t.is_floating_point() else t


def _programs(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = fn()
    finally:
        graph = ttnn.graph.end_graph_capture()
    progs = [
        n["params"].get("name", "?")
        for n in graph
        if n.get("node_type") == "function_start" and "program_factory_type" in n.get("params", {})
    ]
    return out, progs


@pytest.mark.parametrize("case", COPIES, ids=[c[0] for c in COPIES])
def test_sharded_copy_matches_native(device, case):
    _, kind, grid, shard, in_shape, out_shape, dtype = case
    torch.manual_seed(0)
    t = (
        torch.randint(-(2**31), 2**31 - 1, in_shape, dtype=torch.int32)
        if dtype == ttnn.int32
        else torch.randn(in_shape)
    )
    x = ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_mc(kind, grid, shard))
    ref = ttnn.reshape(x, list(out_shape))
    got, progs = _programs(lambda: gen_reshape(x, list(out_shape)))
    assert progs == ["GenericOpDeviceOperation"]
    assert list(got.shape) == list(ref.shape)
    assert list(got.padded_shape) == list(ref.padded_shape)
    assert got.memory_config() == ref.memory_config()
    g, r = _bits(got), _bits(ref)
    assert g.shape == r.shape and torch.equal(g, r), "values differ from native"
    # The descriptor cache rebinds addresses on a second call.
    again = gen_reshape(x, list(out_shape))
    assert torch.equal(_bits(again), r)
