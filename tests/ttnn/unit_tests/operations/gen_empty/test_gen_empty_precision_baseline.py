# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Baseline for gen_empty.

gen_empty defines no element value (torch.empty semantics), so PCC, abs error,
relative RMS, ULP and the got/true ratio are all undefined: comparing two
unspecified buffers measures noise. helpers.TOLERANCES is ("metadata", None).
The baseline therefore records what the op DOES define, per shape:
  - metadata conformance (logical shape, dtype, layout, memory config, device storage),
  - zero device programs (program-cache entry count unchanged),
  - host-visible cost per call vs. the bare allocation API (the hardware bound
    of this op) and stock ttnn.empty (the incumbent). Timing is printed, not gated.
Shapes: c2 (40 tiles, smallest), c1 (160 tiles, perf-flagged), c8 (2560 tiles,
largest), c3 (640 tiles, L1 width-sharded, perf-flagged) — all production cases (BB-22).
"""

import time

import pytest
import torch

import ttnn
from ttnn.operations.gen_empty import gen_empty


def _width_sharded_l1():
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 3))}),
            [32, 512],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


CASES = {
    "c2": ((1, 1, 1, 1280), ttnn.DRAM_MEMORY_CONFIG),
    "c1": ((1, 1, 1, 5120), ttnn.DRAM_MEMORY_CONFIG),
    "c8": ((1, 16, 1, 5120), ttnn.DRAM_MEMORY_CONFIG),
    "c3": ((1, 1, 32, 20480), _width_sharded_l1()),
}


def _device_tensors(t):
    try:
        parts = ttnn.get_device_tensors(t)
    except Exception:  # noqa: BLE001
        return [t]
    return list(parts) if parts else [t]


def _us_per_call(fn, n=500, reps=3):
    for _ in range(50):
        ttnn.deallocate(fn())
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(n):
            ttnn.deallocate(fn())
        best = min(best, (time.perf_counter() - t0) / n * 1e6)
    return best


@pytest.mark.parametrize("case_id", list(CASES))
def test_gen_empty_baseline(device, case_id):
    shape, mc = CASES[case_id]
    n_prog = device.num_program_cache_entries()
    out = gen_empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    ref = torch.empty(shape, dtype=torch.bfloat16)
    for part in [out] + _device_tensors(out):
        assert tuple(part.shape) == tuple(ref.shape)
        assert part.dtype == ttnn.bfloat16 and part.layout == ttnn.TILE_LAYOUT
        assert ttnn.is_tensor_storage_on_device(part)
        got = part.memory_config()
        assert got.buffer_type == mc.buffer_type and got.memory_layout == mc.memory_layout
        if mc.shard_spec is not None:
            assert got.shard_spec.grid == mc.shard_spec.grid
            assert list(got.shard_spec.shape) == list(mc.shard_spec.shape)
            assert got.shard_spec.orientation == mc.shard_spec.orientation
    ttnn.deallocate(out)
    assert device.num_program_cache_entries() == n_prog, "gen_empty launched a device program"

    op = _us_per_call(
        lambda: gen_empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    )
    bound = _us_per_call(
        lambda: ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)
    )
    stock = _us_per_call(
        lambda: ttnn.empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    )
    print(
        f"\nBASELINE {case_id} shape={shape}: gen_empty {op:.2f} us/call | bare alloc (bound) {bound:.2f} | "
        f"ttnn.empty (stock) {stock:.2f} | op/bound {op / bound:.2f}x | op/stock {op / stock:.2f}x | programs 0"
    )
    assert device.num_program_cache_entries() == n_prog
