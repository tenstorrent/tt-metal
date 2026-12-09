# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Refinement 10: the three call forms of ttnn's test_reshape_codegen_routing.py that failed with gen_reshape swapped
in (ttnn_pinned_test_failures.md), replayed against ttnn.reshape on the same inputs.

(a) test_reshape_codegen_unsupported_output_memory_config_falls_back: a TILE copy asked into a sharded memory_config
    whose shard ([120, 10] for [12, 10, 10]) is not tile sized. Native answers it in its own placement; gen_reshape
    must return the same MemoryConfig and values (it raised !shard_align_error before).
(b) test_reshape_codegen_demoted_case_runs_native: in gen_reshape's own terms, the call is answered with one
    program, the cache grows by at most that program, and a repeat call adds nothing.
(c) test_reshape_routes_tile_rows_case_under_trace: a call captured in a trace after a warm-up call of the same form
    compiles nothing, and the trace replays new data.
"""
import pytest
import torch

import ttnn
from ttnn.operations.gen_reshape import gen_reshape

pytestmark = pytest.mark.use_module_device({"trace_region_size": 32768})

_H, _W, _B = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


def _mc(kind, end, shard):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*end))])
    return ttnn.MemoryConfig(kind, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR))


def _to_device(device, t, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mc)


def _bits_equal(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_unaligned_sharded_request_matches_native(device):
    """(a), the exact test form: create_sharded_memory_config of the output shape on one core."""
    torch.manual_seed(0)
    src = torch.rand([12, 100], dtype=torch.bfloat16)
    xt = _to_device(device, src, mc=ttnn.L1_MEMORY_CONFIG)
    for strategy in (ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK):
        sharded = ttnn.create_sharded_memory_config([12, 10, 10], core_grid=ttnn.CoreGrid(x=1, y=1), strategy=strategy)
        golden = ttnn.reshape(xt, [12, 10, 10], memory_config=sharded)
        out = gen_reshape(xt, [12, 10, 10], memory_config=sharded)
        assert out.memory_config() == golden.memory_config(), strategy
        assert _bits_equal(ttnn.to_torch(golden), ttnn.to_torch(out))
        assert _bits_equal(src.reshape(12, 10, 10), ttnn.to_torch(out))


# (in shape, out shape, requested MemoryConfig): native's placement of a requested shard (probe_041): HEIGHT / WIDTH
# re-derived, BLOCK kept when it is a valid tile placement, re-derived otherwise.
_REQUESTED = [
    ([12, 100], [12, 10, 10], _mc(_H, (1, 0), [60, 10])),
    ([12, 100], [3, 4, 100], _mc(_H, (0, 0), [12, 100])),
    ([12, 100], [1, 1, 12, 10, 10], _mc(_H, (0, 0), [120, 10])),
    ([1, 1, 40, 96], [1, 1, 96, 40], _mc(_H, (0, 0), [96, 40])),
    ([1, 1, 64, 96], [1, 1, 32, 192], _mc(_H, (0, 0), [32, 192])),
    ([1, 1, 64, 128], [1, 1, 128, 64], _mc(_H, (3, 0), [64, 64])),
    ([1, 1, 64, 128], [1, 1, 128, 64], _mc(_H, (1, 0), [60, 64])),
    ([1, 1, 64, 128], [1, 1, 128, 64], _mc(_W, (1, 0), [128, 64])),
    ([1, 1, 64, 128], [1, 1, 128, 64], _mc(_B, (3, 3), [32, 16])),
    ([1, 1, 32, 1024], [1, 1, 64, 512], _mc(_B, (7, 0), [32, 64])),
    ([1, 1, 1024, 1], [1, 1024], _mc(_B, (7, 0), [32, 1024])),
    ([1, 1, 128, 64], [1, 1, 64, 128], _mc(_B, (1, 1), [64, 64])),
    ([1, 1, 128, 64], [1, 1, 64, 128], _mc(_B, (3, 3), [32, 32])),
]


@pytest.mark.parametrize("in_shape,out_shape,mc", _REQUESTED, ids=[f"{i}" for i in range(len(_REQUESTED))])
def test_requested_shard_placement_matches_native(device, in_shape, out_shape, mc):
    torch.manual_seed(1)
    src = torch.rand(in_shape, dtype=torch.bfloat16)
    xt = _to_device(device, src, mc=ttnn.L1_MEMORY_CONFIG)
    golden = ttnn.reshape(xt, out_shape, memory_config=mc)
    out = gen_reshape(xt, out_shape, memory_config=mc)
    assert out.memory_config() == golden.memory_config()
    assert _bits_equal(src.reshape(out_shape), ttnn.to_torch(out))


def test_demoted_case_one_program(device):
    """(b): [1, 1, 64, 96] -> [1, 1, 32, 192] TILE. Native compiles its own program first (as the ttnn test does);
    gen_reshape answers with one program of its own (the cache grows by at most one) and a repeat call, on the same
    or on new data, hits it."""
    torch.manual_seed(2)
    src = torch.rand([1, 1, 64, 96], dtype=torch.bfloat16)
    xt = _to_device(device, src)
    golden = ttnn.to_torch(ttnn.reshape(xt, [1, 1, 32, 192]))
    entries = device.num_program_cache_entries()
    assert _bits_equal(golden, ttnn.to_torch(gen_reshape(xt, [1, 1, 32, 192])))
    assert device.num_program_cache_entries() <= entries + 1
    entries = device.num_program_cache_entries()
    other = torch.rand([1, 1, 64, 96], dtype=torch.bfloat16)
    yt = _to_device(device, other)
    assert _bits_equal(other.reshape(1, 1, 32, 192), ttnn.to_torch(gen_reshape(yt, [1, 1, 32, 192])))
    assert _bits_equal(golden, ttnn.to_torch(gen_reshape(xt, [1, 1, 32, 192])))
    assert device.num_program_cache_entries() == entries


@pytest.mark.parametrize(
    "shape,out_shape,placement",
    [
        ([1, 64, 1024], [1, 64, 8, 128], ttnn.DRAM_MEMORY_CONFIG),
        ([1, 64, 1024], [1, 64, 8, 128], ttnn.L1_MEMORY_CONFIG),
        ([1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.DRAM_MEMORY_CONFIG),
    ],
    ids=["tile_rows_dram", "tile_rows_l1", "lcm_dram"],
)
def test_warm_call_traces(device, shape, out_shape, placement):
    """(c): warm up once (output kept alive, as a caller may), then capture the same call form: no compile inside the
    capture, and the trace replays fresh input data."""
    torch.manual_seed(3)
    xt = _to_device(device, torch.rand(shape, dtype=torch.bfloat16), mc=placement)
    warm = gen_reshape(xt, out_shape)
    entries = device.num_program_cache_entries()
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        out = gen_reshape(xt, out_shape)
    finally:
        ttnn.end_trace_capture(device, tid, cq_id=0)
    assert device.num_program_cache_entries() == entries
    fresh = torch.rand(shape, dtype=torch.bfloat16)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(fresh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), xt)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    ttnn.release_trace(device, tid)
    assert _bits_equal(fresh.reshape(out_shape), ttnn.to_torch(out))
    assert _bits_equal(ttnn.to_torch(ttnn.reshape(xt, out_shape)), ttnn.to_torch(out))
    ttnn.deallocate(warm)
