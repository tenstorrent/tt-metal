# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for gen_move (immutable spec; the implementer must not edit it).

gen_move(x) releases x's L1 BLOCK_SHARDED storage, allocates the output with x's
spec where the allocator then puts it (possibly over x's former storage), and
moves every shard's stored bytes into it. Values == torch.clone(x), bit for bit.

BB-22: only the production case c1 (1, 1, 2048, 256) bfloat8_b TILE, L1
BLOCK_SHARDED grid (0,0)-(7,7), shard (256, 32), ROW_MAJOR, in the storage
setups the spec's rules require (d = 0, disjoint above, overlapping above,
input lowest in L1, d varying across calls). No shape sweep: the storage
setups stand in for the usual shape parametrization.

Grading: helpers.TOLERANCES is ("exact", None) -> bit equality of the values.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_move import gen_move

C1 = (1, 1, 2048, 256)
SHARD = (256, 32)
HALF_SHAPE = (1, 1, 1024, 256)
HALF_SHARD = (128, 32)
SHARD_BYTES = 8 * 1088  # 8 bfloat8_b tiles per core


def pytorch_gen_move(x):
    return x.clone()


def _mc(shard):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, list(shard), ttnn.ShardOrientation.ROW_MAJOR),
    )


def _to_device(t, shard, device):
    return ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_mc(shard))


def _helper(shape, shard, device):
    return _to_device(torch.zeros(shape, dtype=torch.bfloat16), shard, device)


def _build(hole, torch_x, device):
    """Allocate x and its neighbours (top-down best-fit allocator: first allocated lies above).
    Returns (x, keep)."""
    h = None
    if hole in ("above_full", "lowest"):
        h = _helper(C1, SHARD, device)
    elif hole == "above_half":
        h = _helper(HALF_SHAPE, HALF_SHARD, device)
    x = _to_device(torch_x, SHARD, device)
    keep = []
    if hole in ("above_full", "above_half"):
        keep.append(_helper(HALF_SHAPE, HALF_SHARD, device))  # guard below x
    if h is not None:
        ttnn.deallocate(h)
    return x, keep


def _expected_addresses(hole, device):
    """Replay the setup without the op: (x address, address the allocator gives x's spec after release)."""
    x_r, keep = _build(hole, torch.zeros(C1, dtype=torch.bfloat16), device)
    spec, x_addr = x_r.spec, x_r.buffer_address()
    ttnn.deallocate(x_r)
    o = ttnn.allocate_tensor_on_device(spec, device)
    out_addr = o.buffer_address()
    ttnn.deallocate(o)
    for t in keep:
        ttnn.deallocate(t)
    return x_addr, out_addr


def _bits(t):
    return t.to(torch.float32).contiguous().view(torch.int32)


def _move_and_check(hole, device, seed=42):
    x_addr_exp, out_addr = _expected_addresses(hole, device)
    d = out_addr - x_addr_exp
    if hole == "none":
        assert d == 0, f"harness precondition: setup 'none' gives d = {d}"
    else:
        assert d > 0, f"harness precondition: setup {hole!r} gives d = {d}, expected > 0"
    if hole == "above_half":
        assert d < SHARD_BYTES, f"harness precondition: 'above_half' must overlap, d = {d}"

    torch.manual_seed(seed)
    torch_x = torch.randn(C1, dtype=torch.float32).to(torch.bfloat16)
    x, keep = _build(hole, torch_x, device)
    x_mc = x.memory_config()
    assert x.buffer_address() == x_addr_exp, "harness precondition: replay does not reproduce x's address"
    expected = pytorch_gen_move(ttnn.to_torch(x))  # host rendering of the stored input

    out = gen_move(x)
    try:
        assert isinstance(out, ttnn.Tensor)
        assert not x.is_allocated(), "input_tensor must be released by the call"
        assert out.dtype == ttnn.bfloat8_b
        assert out.layout == ttnn.TILE_LAYOUT
        assert out.memory_config() == x_mc
        assert list(out.shape) == list(C1)
        assert (
            out.buffer_address() == out_addr
        ), f"out at {out.buffer_address()}, the allocator gives {out_addr} after releasing x"
        got = ttnn.to_torch(out)
        mismatch = _bits(got) != _bits(expected)
        assert not bool(mismatch.any()), f"{int(mismatch.sum())} of {mismatch.numel()} elements differ (bit-exact)"
    finally:
        if out.is_allocated():
            ttnn.deallocate(out)
        for t in keep:
            ttnn.deallocate(t)


@pytest.mark.parametrize(
    "hole",
    [
        "none",  # d = 0: no program, out on x's own storage
        "above_full",  # d = +8704: disjoint
        "above_half",  # d = +4352: overlapping from above (production perf case)
        "lowest",  # x lowest in L1: nothing the op places may cover the released source
    ],
)
def test_gen_move(device, hole):
    _move_and_check(hole, device)


def test_gen_move_d_changes_between_calls(device):
    """Program cache on: d = 0, +8704, +4352 (another base), 0 — each call right for its own d."""
    if hasattr(device, "enable_program_cache"):
        device.enable_program_cache()
    for i, hole in enumerate(("none", "above_full", "above_half", "none")):
        _move_and_check(hole, device, seed=42 + i)


def test_gen_move_rejects_released_input(device, expect_error):
    x = _to_device(torch.zeros(C1, dtype=torch.bfloat16), SHARD, device)
    ttnn.deallocate(x)
    with expect_error((ValueError, RuntimeError), ".*"):
        gen_move(x)


@pytest.mark.parametrize("placement", ["l1_interleaved", "dram_interleaved"])
def test_gen_move_answers_non_block_sharded(device, placement):
    """Refinement 2 widened the op to every ttnn.move call: interleaved placements are moved,
    not refused (this case was `test_gen_move_rejects_non_block_sharded` before)."""
    mc = ttnn.L1_MEMORY_CONFIG if placement == "l1_interleaved" else ttnn.DRAM_MEMORY_CONFIG
    torch.manual_seed(0)
    x = ttnn.from_torch(
        torch.randn(C1, dtype=torch.bfloat16),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
    )
    expected = ttnn.to_torch(x)
    out = gen_move(x)
    try:
        assert not x.is_allocated(), "input_tensor must be released by the call"
        assert out.memory_config() == mc
        assert not bool((_bits(ttnn.to_torch(out)) != _bits(expected)).any())
    finally:
        ttnn.deallocate(out)
