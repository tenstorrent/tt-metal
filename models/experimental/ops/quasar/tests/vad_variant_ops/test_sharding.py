# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Per-op test: interleaved <-> sharded conversions and reshard (``ttnn.to_memory_config``).

Shape source (kernel cache):
  * interleaved_to_sharded (``reader_unary_sharded_blocks_interleaved_start_id`` ct
    [cb, num_shard_cores=20, TA]) from bf16 DRAM, bf16 L1 and bfp8 L1  [H cores / dtype]
  * sharded_to_interleaved (``writer_unary_sharded_blocks_interleaved_start_id``) to bf16
    DRAM, bf16 L1 and bfp8 L1  [H dtype]
  * generic reshard (``reshard_reader`` ct [16, grid.x=5, grid.y=4, page, unit]) on bfp8  [H grid]
Shapes are runtime args [L]: BLOCK sharding of (1, 1, 640, 256) on the 5x4 grid. The BEV
height-sharded layout (1, 1, 10000, 256) / 512-row shards is covered as the model's main
sharded tensor. Value-preserving: checked bit-exact against the (quantized) source.

The ``*_2cores`` tests run the same conversions on a 2x1 core grid with the model's shard shapes,
small enough for the Quasar emulator (2 compute cores). On a 2x1 grid a COL_MAJOR block shard
splits only the height, which lays the tensor out exactly like a height shard, so the small
block cases use ROW_MAJOR orientation to split the width over the two cores instead.
"""

import pytest

import ttnn
from models.experimental.ops.quasar.tests.vad_variant_ops import op_utils as U

Q, E = U.NUM_QUERY, U.EMBED

BLOCK_SHAPE = (1, 1, 640, E)
BLOCK_SPEC = ("bs", (128, 64))  # 5 x 4 grid, COL_MAJOR: height over x (5), width over y (4)

# fmt: off
# (shape, dtype, interleaved_mem, sharded_spec)
CASES = [
    pytest.param(BLOCK_SHAPE, "bf16", "dram", BLOCK_SPEC, id="SH1-bf16-dram"),
    pytest.param(BLOCK_SHAPE, "bf16", "l1", BLOCK_SPEC, id="SH2-bf16-l1"),
    pytest.param(BLOCK_SHAPE, "bfp8", "l1", BLOCK_SPEC, id="SH3-bfp8-l1"),
    pytest.param((1, 1, Q, E), "bf16", "dram", ("hs", (512, E)), id="SH-bev-hs20-dram"),
    pytest.param((1, 1, Q, E), "bf16", "l1", ("hs", (512, E)), id="SH-bev-hs20-l1"),
]
# fmt: on


@pytest.mark.blackhole_scale
@U.with_default_mesh()
@pytest.mark.parametrize("shape, dt, mem, shard_spec", CASES)
def test_interleaved_sharded_roundtrip(ttnn_mesh_device, reset_seeds, shape, dt, mem, shard_spec):
    mesh = ttnn_mesh_device
    U.xfail_bf8_on_quasar(dt)
    x_torch = U.torch_rand(shape)
    x = U.to_tt_mem(x_torch, mesh, mem, dtype=U.bf8_dtype(dt))
    ref = U.seen(x, x_torch, mesh)

    sharded = U.op("to_memory_config")(x, U.resolve_memcfg(shard_spec, mesh))  # interleaved_to_sharded
    assert sharded.is_sharded()
    U.assert_lossless(ref, sharded, mesh_device=mesh)

    back = U.op("to_memory_config")(sharded, U.resolve_memcfg(mem, mesh))  # sharded_to_interleaved
    assert not back.is_sharded()
    U.assert_lossless(ref, back, mesh_device=mesh)


@pytest.mark.blackhole_scale
@U.with_default_mesh()
@pytest.mark.parametrize("shape", [pytest.param(BLOCK_SHAPE, id="SH7-bfp8-block-to-height")])
def test_reshard(ttnn_mesh_device, reset_seeds, shape):
    mesh = ttnn_mesh_device
    U.xfail_bf8_on_quasar("bfp8")
    x_torch = U.torch_rand(shape)
    x = U.to_tt_mem(x_torch, mesh, BLOCK_SPEC, dtype=U.bf8_dtype("bfp8"))
    ref = U.seen(x, x_torch, mesh)
    out = U.op("to_memory_config")(x, U.resolve_memcfg(("hs", (32, E)), mesh))
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    U.assert_lossless(ref, out, mesh_device=mesh)


# =============================================================================
# 2-core versions (Quasar emulator sized)
# =============================================================================

SMALL_GRID_X, SMALL_GRID_Y = 2, 1


def _small_memcfg(mesh, layout, shard_shape):
    """``layout`` sharding over the first 2x1 cores, ROW_MAJOR orientation; skip when the device can't provide them."""
    cores = U.model_grid(mesh, SMALL_GRID_X, SMALL_GRID_Y)
    shard_spec = ttnn.ShardSpec(cores, list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, shard_spec)


BS = ttnn.TensorMemoryLayout.BLOCK_SHARDED
HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED

# (128, 64) block shards (the model's BLOCK_SPEC shard) side by side: 128 x 128 over 2 cores.
SMALL_BLOCK_SHAPE = (1, 1, 128, 128)
SMALL_BLOCK = (BS, (128, 64))

# fmt: off
# (shape, dtype, interleaved_mem, (layout, shard_shape))
SMALL_CASES = [
    pytest.param(SMALL_BLOCK_SHAPE, "bf16", "dram", SMALL_BLOCK, id="SH1-bf16-dram-2cores"),
    pytest.param(SMALL_BLOCK_SHAPE, "bf16", "l1", SMALL_BLOCK, id="SH2-bf16-l1-2cores"),
    pytest.param(SMALL_BLOCK_SHAPE, "bfp8", "l1", SMALL_BLOCK, id="SH3-bfp8-l1-2cores"),
    pytest.param((1, 1, 1024, E), "bf16", "dram", (HS, (512, E)), id="SH-bev-hs2-dram"),
    pytest.param((1, 1, 1024, E), "bf16", "l1", (HS, (512, E)), id="SH-bev-hs2-l1"),
]
# fmt: on


@U.with_default_mesh()
@pytest.mark.parametrize("shape, dt, mem, shard", SMALL_CASES)
def test_interleaved_sharded_roundtrip_2cores(ttnn_mesh_device, reset_seeds, shape, dt, mem, shard):
    mesh = ttnn_mesh_device
    U.xfail_bf8_on_quasar(dt)
    x_torch = U.torch_rand(shape)
    x = U.to_tt_mem(x_torch, mesh, mem, dtype=U.bf8_dtype(dt))
    ref = U.seen(x, x_torch, mesh)

    sharded = U.op("to_memory_config")(x, _small_memcfg(mesh, *shard))  # interleaved_to_sharded
    assert sharded.is_sharded()
    U.assert_lossless(ref, sharded, mesh_device=mesh)

    back = U.op("to_memory_config")(sharded, U.resolve_memcfg(mem, mesh))  # sharded_to_interleaved
    assert not back.is_sharded()
    U.assert_lossless(ref, back, mesh_device=mesh)


@U.with_default_mesh()
@pytest.mark.parametrize("shape", [pytest.param(SMALL_BLOCK_SHAPE, id="SH7-bfp8-block-to-height-2cores")])
def test_reshard_2cores(ttnn_mesh_device, reset_seeds, shape):
    """Each height shard takes half of every row from each block shard, so data moves between the two cores."""
    mesh = ttnn_mesh_device
    U.xfail_bf8_on_quasar("bfp8")
    x_torch = U.torch_rand(shape)
    x = U.to_tt_mem(x_torch, mesh, "dram", dtype=U.bf8_dtype("bfp8"))
    x = U.op("to_memory_config")(x, _small_memcfg(mesh, *SMALL_BLOCK))
    ref = U.seen(x, x_torch, mesh)
    out = U.op("to_memory_config")(x, _small_memcfg(mesh, HS, (shape[-2] // SMALL_GRID_X, shape[-1])))
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    U.assert_lossless(ref, out, mesh_device=mesh)
