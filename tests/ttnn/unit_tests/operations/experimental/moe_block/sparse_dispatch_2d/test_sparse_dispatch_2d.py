# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.moe_block.sparse_dispatch_2d on device.

- test_dispatch: random rows and uniform routing on the system mesh (LoudBox 2x4 on FABRIC_2D, Galaxy 8x4 on
  FABRIC_2D_TORUS_XY), bit-exact against the torch model of the result (sparse_dispatch_2d_inputs.assert_dispatched: the
  destinations' rows; pass-through chips may keep the home's row);
  a second call on new buffers must hit the program cache and patch the addresses.
"""

import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

import ttnn
from tt_py_test_utils_common.moe_block_op_checks import check_dispatch_landing

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sparse_dispatch_2d_inputs as inputs  # noqa: E402

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

CHUNK = 5120  # tokens of the mesh a call (S = CHUNK / N a chip)
TOP_K = 8


def _system_mesh():
    n = ttnn.get_num_devices()
    return {8: (2, 4), 32: (8, 4)}.get(n, (2, 4))


def _device_params(mesh_shape, payload):
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = payload
    fabric = ttnn.FabricConfig.FABRIC_2D_TORUS_XY if tuple(mesh_shape) == (8, 4) else ttnn.FabricConfig.FABRIC_2D
    return {
        "fabric_config": fabric,
        "fabric_router_config": router,
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }


def _resources(mesh_device, width, chunk):
    R, C = tuple(mesh_device.shape)
    # (only the experts a chip matters to the dispatch)
    dims = moe_block_utils.MoEModelDims(
        num_experts=8 * R * C, top_k=TOP_K, emb_dim=width, routed_expert_hidden_dim=2048
    )
    return moe_block_utils.MoEBlockResources(mesh_device, dims, moe_block_utils.MoEBlockConfig(chunk_tokens=chunk))


def _inputs(mesh_device, resources, width, seed, *, single_link=False):
    R, C = tuple(mesh_device.shape)
    S = resources.config.chunk_tokens // (R * C)
    topo = resources.topology
    gen = torch.Generator().manual_seed(seed)
    route = inputs.route_words(
        R,
        C,
        S,
        8 * R * C,
        TOP_K,
        1 if single_link else resources.config.num_links,
        topo["wrap_x"],
        topo["wrap_y"],
        moe_block_utils.span_entry,
        gen,
    )
    return S, inputs.xbuf_inputs(R, C, S, width, gen), route


def _to_mesh(stacked, mesh_device, dtype):
    t = ttnn.from_torch(
        stacked,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.shard_tensor_to_mesh_mapper(mesh_device, dim=0),
    )
    return ttnn.reshape(t, list(t.shape)[1:])


def _from_mesh(tensor, mesh_shape):
    """Read the mesh once and view the unpadded row-major BF16 shards without copying."""
    R, C = mesh_shape
    buf = ttnn.from_device(tensor).host_buffer()
    return [
        torch.from_dlpack(buf.get_shard(ttnn.MeshCoordinate(r, c))).view(torch.bfloat16).reshape(tuple(tensor.shape))
        for r in range(R)
        for c in range(C)
    ]


def _arena(mesh_device, tiles_per_core):
    grid = mesh_device.compute_with_storage_grid_size()
    shape = (grid.x * grid.y * tiles_per_core * 32, 32)
    mem = ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(x=grid.x, y=grid.y), ttnn.ShardStrategy.HEIGHT)
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, mem)


def _dispatch_and_check(mesh_device, resources, arena, width, *, cache_hit=False):
    # The arena cache hit uses only link 0, with both physical links still configured.
    rows, x, words = _inputs(
        mesh_device, resources, width, seed=99 if cache_hit else 1234, single_link=cache_hit and arena is not None
    )
    if cache_hit:
        # A stride of five changes which workers fall back on successive 64-row waves.
        bits = x.view(torch.int16)
        bits[..., ::5, 0] = 0x3200  # Collides with the code for +0.
        bits[..., 1::5, -1] = -1  # NaN payload must survive bit for bit.

    # Make worker 0 of every potential owner wave send a known encoded row
    # from chip 0 to chip 1. A row of positive zeros must arrive encoded.
    probe = arena is not None and ttnn.device.is_blackhole() and tuple(mesh_device.shape) == (8, 4)
    if probe:
        # At 10K the three waves must start at row 128, even in 1280 KiB.
        selected = 128 if rows == 320 else slice(rows % 64, rows, 64)
        x[0, 0, 0, selected, :] = 0
        probe_route = words[0].reshape(rows, 2)
        probe_route[selected, 0] = 1 << 1
        probe_route[selected, 1] = 0

    xbuf = _to_mesh(x, mesh_device, ttnn.bfloat16)
    route = _to_mesh(words, mesh_device, ttnn.uint32)
    with check_dispatch_landing(mesh_device, arena, expected_word=0) if probe else nullcontext():
        out = ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources, arena=arena)
    inputs.assert_dispatched(_from_mesh(out, tuple(mesh_device.shape)), x, words, rows)
    return xbuf, route


_MESH = _system_mesh()


def _case(name, payload, *, raw=None, arena=(), chunk=CHUNK):
    return pytest.param(_MESH, _device_params(_MESH, payload), raw, arena, chunk, id=name)


def _cases():
    # Reuse each fabric setup where the payload preserves packing and packet counts.
    yield _case("raw-one-piece", 7232, raw=3584, arena=(3584,))
    if not ttnn.device.is_blackhole():
        yield _case("paired", 8256, raw=2048)
        yield _case("wide", 12352, raw=6144)
        return

    # Two 2048-wide rows fit in a packet. A range failure at width 6144 restores two raw packets.
    yield _case("paired-scatter-5k-scatter-fallback", 10304, raw=2048, arena=(5120, 6144))
    yield _case("wide-scatter-7k", 14400, raw=6144, arena=(7168,))
    # Two packets even when encoded. On Galaxy this also requires compact FIFOs.
    yield _case("split", 6208, arena=(6144,), chunk=10240 if _MESH == (8, 4) else CHUNK)


@pytest.mark.parametrize(
    "mesh_device, device_params, raw_width, arena_widths, chunk",
    list(_cases()),
    indirect=["mesh_device", "device_params"],
)
def test_dispatch(mesh_device, raw_width, arena_widths, chunk):
    if raw_width is not None:
        _check_case(mesh_device, raw_width, chunk, use_arena=False)
    for width in arena_widths:
        _check_case(mesh_device, width, chunk, use_arena=True)


def _check_case(mesh_device, width, chunk, *, use_arena):
    # Allocate the spacer first so the persistent port semaphores sit below both
    # allocations. Removing it shifts the cache-hit arena by one tile per core.
    spacer = _arena(mesh_device, 1) if use_arena else None
    arena = _arena(mesh_device, 640) if use_arena else None
    resources = _resources(mesh_device, width, chunk)
    # Keep the old DRAM buffers alive so the cache hit must patch their addresses.
    first_buffers = _dispatch_and_check(mesh_device, resources, arena, width)
    entries = mesh_device.num_program_cache_entries()

    if use_arena:
        old_address = arena.buffer_address()
        ttnn.deallocate(arena)
        ttnn.deallocate(spacer)
        arena = _arena(mesh_device, 640)
        assert arena.buffer_address() != old_address
    _dispatch_and_check(mesh_device, resources, arena, width, cache_hit=True)
    assert mesh_device.num_program_cache_entries() == entries, "the second call missed the program cache"
    del first_buffers
    resources.release()
