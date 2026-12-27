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

The ``*-2cores`` / ``*-hs2-*`` cases run the same conversions on a 2x1 core grid with the model's
shard shapes, small enough for the Quasar emulator (2 compute cores).
"""

import pytest

import ttnn
from models.experimental.ops.quasar.tests.vad_variant_ops import op_utils as U

Q, E = U.NUM_QUERY, U.EMBED

# Cases pinned to the model's 5x4 grid; excluded from -m emulator.
BH_SCALE = pytest.mark.blackhole_scale

BLOCK_SHAPE = (1, 1, 640, E)
BLOCK_SPEC = ("bs", (128, 64))  # 5 x 4 grid, COL_MAJOR: height over x (5), width over y (4)

# 2-core versions: (128, 64) block shards (the model's BLOCK_SPEC shard) side by side, 128 x 128 over 2 cores.
SMALL_BLOCK_SHAPE = (1, 1, 128, 128)
SMALL_BLOCK_SPEC = ("bs2", (128, 64))
SMALL_GRID_X, SMALL_GRID_Y = 2, 1
_SMALL_LAYOUTS = {"hs2": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "bs2": ttnn.TensorMemoryLayout.BLOCK_SHARDED}


def _memcfg(spec, mesh):
    """``U.resolve_memcfg`` spec, or ``("hs2" | "bs2", shard)``: height / block sharding over the first 2x1 cores.

    The 2-core specs use ROW_MAJOR orientation: on a 2x1 grid a COL_MAJOR block shard splits only the height,
    which is the same layout as a height shard.
    """
    if isinstance(spec, tuple) and spec[0] in _SMALL_LAYOUTS:
        kind, shard = spec
        cores = U.model_grid(mesh, SMALL_GRID_X, SMALL_GRID_Y)
        shard_spec = ttnn.ShardSpec(cores, list(shard), ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(_SMALL_LAYOUTS[kind], ttnn.BufferType.L1, shard_spec)
    return U.resolve_memcfg(spec, mesh)


# fmt: off
# (shape, dtype, interleaved_mem, sharded_spec)
CASES = [
    pytest.param(BLOCK_SHAPE, "bf16", "dram", BLOCK_SPEC, id="SH1-bf16-dram", marks=BH_SCALE),
    pytest.param(BLOCK_SHAPE, "bf16", "l1", BLOCK_SPEC, id="SH2-bf16-l1", marks=BH_SCALE),
    pytest.param(BLOCK_SHAPE, "bfp8", "l1", BLOCK_SPEC, id="SH3-bfp8-l1", marks=BH_SCALE),
    pytest.param((1, 1, Q, E), "bf16", "dram", ("hs", (512, E)), id="SH-bev-hs20-dram", marks=BH_SCALE),
    pytest.param((1, 1, Q, E), "bf16", "l1", ("hs", (512, E)), id="SH-bev-hs20-l1", marks=BH_SCALE),
    pytest.param(SMALL_BLOCK_SHAPE, "bf16", "dram", SMALL_BLOCK_SPEC, id="SH1-bf16-dram-2cores"),
    pytest.param(SMALL_BLOCK_SHAPE, "bf16", "l1", SMALL_BLOCK_SPEC, id="SH2-bf16-l1-2cores"),
    pytest.param(SMALL_BLOCK_SHAPE, "bfp8", "l1", SMALL_BLOCK_SPEC, id="SH3-bfp8-l1-2cores"),
    pytest.param((1, 1, 1024, E), "bf16", "dram", ("hs2", (512, E)), id="SH-bev-hs2-dram"),
    pytest.param((1, 1, 1024, E), "bf16", "l1", ("hs2", (512, E)), id="SH-bev-hs2-l1"),
]

# (shape, src sharded_spec, dst sharded_spec)
RESHARD_CASES = [
    pytest.param(BLOCK_SHAPE, BLOCK_SPEC, ("hs", (32, E)), id="SH7-bfp8-block-to-height", marks=BH_SCALE),
    # Each height shard takes half of every row from each block shard, so data moves between the two cores.
    pytest.param(SMALL_BLOCK_SHAPE, SMALL_BLOCK_SPEC, ("hs2", (64, 128)), id="SH7-bfp8-block-to-height-2cores"),
]
# fmt: on


@U.with_default_mesh()
@pytest.mark.parametrize("shape, dt, mem, shard_spec", CASES)
def test_interleaved_sharded_roundtrip(ttnn_mesh_device, reset_seeds, shape, dt, mem, shard_spec):
    mesh = ttnn_mesh_device
    U.xfail_bf8_on_quasar(dt)
    x_torch = U.torch_rand(shape)
    x = U.to_tt_mem(x_torch, mesh, mem, dtype=U.bf8_dtype(dt))
    ref = U.seen(x, x_torch, mesh)

    sharded = U.op("to_memory_config")(x, _memcfg(shard_spec, mesh))  # interleaved_to_sharded
    assert sharded.is_sharded()
    U.assert_lossless(ref, sharded, mesh_device=mesh)

    back = U.op("to_memory_config")(sharded, U.resolve_memcfg(mem, mesh))  # sharded_to_interleaved
    assert not back.is_sharded()
    U.assert_lossless(ref, back, mesh_device=mesh)


@U.with_default_mesh()
@pytest.mark.parametrize("shape, src_spec, dst_spec", RESHARD_CASES)
def test_reshard(ttnn_mesh_device, reset_seeds, shape, src_spec, dst_spec):
    """bfp8 block shard -> height shard."""
    mesh = ttnn_mesh_device
    U.xfail_bf8_on_quasar("bfp8")
    x_torch = U.torch_rand(shape)
    x = U.to_tt_mem(x_torch, mesh, "dram", dtype=U.bf8_dtype("bfp8"))
    x = U.op("to_memory_config")(x, _memcfg(src_spec, mesh))
    ref = U.seen(x, x_torch, mesh)
    out = U.op("to_memory_config")(x, _memcfg(dst_spec, mesh))
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    U.assert_lossless(ref, out, mesh_device=mesh)
