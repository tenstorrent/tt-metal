# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5: the call forms behind ttnn_pinned_test_failures.md and the device hang in ttnn's
test_clone.py (tests of tt-metal 110f5ad9536), replayed on gen_clone and on ttnn.clone with the same
input, outputs compared bit for bit (shape, padded shape, dtype, layout, memory config, values).

- DRAM sharded (test_clone_dram_sharded): input and output with the same shard spec in DRAM took the
  local_shard regime, which reads a core's own L1 at the shard address. A DRAM shard's address is a bank
  offset, so every shard-grid core copied garbage over its own L1 (firmware included): wrong values,
  then l1_ecc_halt / firmware init errors and timeouts on the next tests. Now L1 shards only; DRAM
  shards take the page copy through sharded TensorAccessors.
- ROW_MAJOR width / block sharded with the same shard spec on both sides (the buffer type may differ):
  refused before (pages are partial rows); page p of x is page p of out, so the page copy takes them.
- bfloat4_b (test_moe_fused_swiglu.py clones bfloat4_b weights): refused before; a same-dtype clone is a
  byte copy, a conversion to or from it goes through the compute kernel.
- TILE conversions to and from the integer dtypes, which ttnn.clone answers (a bit reinterpretation by
  the unpacker and packer), matched bit for bit; with a 32-bit integer side always in a 32-bit DEST.
- DRAM-sharded forms are checked against the input's values: ttnn.clone of this build cannot compile
  its DRAM-sharded program.
- A conversion with a non-32x32 tile is refused as ttnn.clone refuses it (test_clone_rejects_non_default_tile).
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_clone import gen_clone

FP32_DEST = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)


def _bits(t):
    return t.view(torch.int32) if t.dtype == torch.float32 else t


def _compare(got, want):
    assert list(got.shape) == list(want.shape), (got.shape, want.shape)
    assert list(got.padded_shape) == list(want.padded_shape), (got.padded_shape, want.padded_shape)
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    assert got.layout == want.layout, (got.layout, want.layout)
    assert got.memory_config() == want.memory_config(), (got.memory_config(), want.memory_config())
    got_t, want_t = ttnn.to_torch(got), ttnn.to_torch(want)
    # Bit patterns: a float <-> int reinterpretation yields NaNs, which compare unequal as values.
    mismatches = (_bits(got_t) != _bits(want_t)).sum().item()
    assert mismatches == 0, f"{mismatches} elements differ from ttnn.clone"


def _replay(ttnn_input, reference_kwargs=None, **kwargs):
    want = ttnn.clone(ttnn_input, **(kwargs if reference_kwargs is None else reference_kwargs))
    got = gen_clone(ttnn_input, **kwargs)
    _compare(got, want)


def _check_against_input(got, ttnn_input, memory_config, dtype=None):
    """ttnn.clone of this build cannot compile its DRAM-sharded program (LocalTensorAccessor static
    assert on a DRAM tensor), so these forms are checked against the input's own values."""
    assert list(got.shape) == list(ttnn_input.shape)
    assert list(got.padded_shape) == list(ttnn_input.padded_shape)
    assert got.dtype == (ttnn_input.dtype if dtype is None else dtype)
    assert got.layout == ttnn_input.layout
    assert got.memory_config() == memory_config, (got.memory_config(), memory_config)
    got_t, want_t = ttnn.to_torch(got), ttnn.to_torch(ttnn_input)
    if got_t.dtype != want_t.dtype:
        want_t = want_t.to(got_t.dtype)
    mismatches = (_bits(got_t) != _bits(want_t)).sum().item()
    assert mismatches == 0, f"{mismatches} elements differ from the input"


def _torch_input(shape, dtype):
    if dtype == ttnn.int32:
        return torch.randint(-3000000, 3000000, shape, dtype=torch.int32)
    if dtype == ttnn.uint32:
        return torch.randint(0, 3000000, shape, dtype=torch.int32)
    if dtype == ttnn.uint16:
        return torch.randint(0, 60000, shape, dtype=torch.int32)
    if dtype == ttnn.uint8:
        return torch.randint(0, 255, shape, dtype=torch.int32)
    return torch.randn(shape) * 300


# --- DRAM sharded: test_clone_dram_sharded ----------------------------------------------------------


def _two_shard_memory_config(shard_layout, buffer_type, shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    return ttnn.MemoryConfig(
        shard_layout, buffer_type, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


@pytest.mark.parametrize(
    "layout, dtype",
    [
        (ttnn.TILE_LAYOUT, ttnn.bfloat16),
        (ttnn.TILE_LAYOUT, ttnn.bfloat4_b),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.float32),
    ],
    ids=["tile_bf16", "tile_bf4", "rm_f32"],
)
@pytest.mark.parametrize(
    "shape, shard_layout, shard_shape",
    [
        ([1, 1, 256, 512], ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [128, 512]),
        ([1, 1, 128, 256], ttnn.TensorMemoryLayout.WIDTH_SHARDED, [128, 128]),
        ([1, 1, 128, 256], ttnn.TensorMemoryLayout.BLOCK_SHARDED, [128, 128]),
        ([1, 1, 64, 96], ttnn.TensorMemoryLayout.WIDTH_SHARDED, [64, 64]),
    ],
    ids=["height", "width", "block", "width_uneven"],
)
@pytest.mark.parametrize(
    "in_buffer, out_buffer",
    [
        (ttnn.BufferType.DRAM, ttnn.BufferType.DRAM),
        (ttnn.BufferType.DRAM, ttnn.BufferType.L1),
        (ttnn.BufferType.L1, ttnn.BufferType.DRAM),
    ],
    ids=["dram_dram", "dram_l1", "l1_dram"],
)
def test_dram_sharded(device, in_buffer, out_buffer, shape, shard_layout, shard_shape, layout, dtype):
    torch.manual_seed(0)
    ttnn_input = ttnn.from_torch(
        torch.randn(shape),
        device=device,
        dtype=dtype,
        layout=layout,
        memory_config=_two_shard_memory_config(shard_layout, in_buffer, shard_shape),
    )
    out_mc = _two_shard_memory_config(shard_layout, out_buffer, shard_shape)
    _check_against_input(gen_clone(ttnn_input, memory_config=out_mc), ttnn_input, out_mc)


def test_dram_sharded_conversion(device):
    """DRAM height-sharded bfloat16 -> float32 (and the shard spec on both sides) through the page copy."""
    torch.manual_seed(0)
    mc = _two_shard_memory_config(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, [128, 512])
    ttnn_input = ttnn.from_torch(
        torch.randn([1, 1, 256, 512]), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=mc
    )
    _check_against_input(gen_clone(ttnn_input, dtype=ttnn.float32, memory_config=mc), ttnn_input, mc, ttnn.float32)


# --- bfloat4_b: test_moe_fused_swiglu.py clones bfloat4_b weights ------------------------------------

ALL_TILE_DTYPES = [
    ttnn.float32,
    ttnn.bfloat16,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.int32,
    ttnn.uint32,
    ttnn.uint16,
    ttnn.uint8,
]


@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
@pytest.mark.parametrize("shape", [[2, 7168, 256], [1, 1, 1, 30], [3, 97, 160]], ids=lambda s: "x".join(map(str, s)))
def test_bfloat4_b_same_dtype(device, shape, memory_config):
    torch.manual_seed(0)
    ttnn_input = ttnn.from_torch(
        torch.randn(shape), device=device, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=memory_config
    )
    _replay(ttnn_input)


def test_bfloat4_b_height_sharded_l1(device):
    """Same L1 shard spec on both sides: the local_shard regime."""
    torch.manual_seed(0)
    mc = ttnn.create_sharded_memory_config(
        shape=[1, 1, 512, 256], core_grid=ttnn.CoreGrid(y=2, x=4), strategy=ttnn.ShardStrategy.HEIGHT
    )
    ttnn_input = ttnn.from_torch(
        torch.randn([1, 1, 512, 256]), device=device, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, memory_config=mc
    )
    _replay(ttnn_input)


@pytest.mark.parametrize("compute_kernel_config", [None, FP32_DEST], ids=["dest16", "dest32"])
@pytest.mark.parametrize("out_dtype", ALL_TILE_DTYPES, ids=str)
@pytest.mark.parametrize("in_dtype", ALL_TILE_DTYPES, ids=str)
def test_tile_conversion(device, in_dtype, out_dtype, compute_kernel_config):
    if in_dtype == out_dtype:
        pytest.skip("same dtype: no conversion")
    torch.manual_seed(0)
    ttnn_input = ttnn.from_torch(
        _torch_input([2, 64, 96], in_dtype), device=device, dtype=in_dtype, layout=ttnn.TILE_LAYOUT
    )
    kwargs = dict(dtype=out_dtype, compute_kernel_config=compute_kernel_config)
    # With a 32-bit integer side gen_clone always converts in a 32-bit DEST: ttnn.clone's 16-bit DEST
    # answer there is not a function of the input (its low 16 bits change between processes).
    int32_side = in_dtype in (ttnn.int32, ttnn.uint32) or out_dtype in (ttnn.int32, ttnn.uint32)
    reference_kwargs = dict(dtype=out_dtype, compute_kernel_config=FP32_DEST) if int32_side else None
    _replay(ttnn_input, reference_kwargs=reference_kwargs, **kwargs)


# --- test_clone_rejects_non_default_tile ------------------------------------------------------------


@pytest.mark.parametrize("tile_shape", [(16, 32), (8, 32), (4, 32)], ids=lambda s: f"tile_{s[0]}x{s[1]}")
def test_conversion_rejects_non_default_tile(device, expect_error, tile_shape):
    tensor = ttnn.from_torch(
        torch.rand((1, 1, 64, 64), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile(tile_shape),
        device=device,
    )
    with expect_error(RuntimeError, "supports only 32x32 tiles"):
        gen_clone(tensor, dtype=ttnn.bfloat8_b)
