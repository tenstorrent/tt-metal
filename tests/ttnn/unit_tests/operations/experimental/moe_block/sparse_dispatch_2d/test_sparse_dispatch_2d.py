# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.moe_block.sparse_dispatch_2d on device.

Check packed rows on Blackhole, then move the inputs and arena and check cache reuse.
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import skip_by_num_devices

from tt_py_test_utils_common import sparse_dispatch_2d_inputs as inputs

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

CHUNK = 5120  # tokens of the mesh a call (S = CHUNK / N a chip)
TOP_K = 8


# The system mesh: 8x4 on a Galaxy (32 chips), 2x4 on anything else.
MESHES = [
    ((2, 4), skip_by_num_devices(lambda n: n == 32, "a Galaxy runs the 8x4 case")),
    ((8, 4), skip_by_num_devices(lambda n: n != 32, "needs an 8x4 Galaxy")),
]


def _device_params(mesh_shape, payload):
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = payload
    fabric = ttnn.FabricConfig.FABRIC_2D_TORUS_XY if tuple(mesh_shape) == (8, 4) else ttnn.FabricConfig.FABRIC_2D
    return {
        "fabric_config": fabric,
        "fabric_router_config": router,
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }


def _resources(mesh_device, width, chunk, sp_traffic_only=False):
    R, C = tuple(mesh_device.shape)
    # (only the experts a chip matters to the dispatch)
    dims = moe_block_utils.MoEModelDims(
        num_experts=8 * R * C, top_k=TOP_K, emb_dim=width, routed_expert_hidden_dim=2048
    )
    config = moe_block_utils.MoEBlockConfig(chunk_tokens=chunk)
    config.sp_traffic_only = sp_traffic_only
    return moe_block_utils.MoEBlockResources(mesh_device, dims, config)


def _inputs(mesh_device, resources, width, seed, *, single_link=False, column_only=False):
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
        column_only=column_only,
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
    """Read the mesh once and view the packed word shards without copying."""
    R, C = mesh_shape
    buf = ttnn.from_device(tensor).host_buffer()
    return [
        torch.from_dlpack(buf.get_shard(ttnn.MeshCoordinate(r, c))).view(torch.int32).reshape(tuple(tensor.shape))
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
    rows, x, words = _inputs(mesh_device, resources, width, seed=99 if cache_hit else 1234, single_link=cache_hit)
    xbuf = _to_mesh(x, mesh_device, ttnn.bfloat16)
    route = _to_mesh(words, mesh_device, ttnn.uint32)
    packed = ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources, arena=arena)
    inputs.assert_dispatched(_from_mesh(packed.storage, tuple(mesh_device.shape)), x, words, rows)
    return xbuf, route


def _cases(name, payload, widths, chunk=CHUNK, galaxy_chunk=None):
    return [
        pytest.param(
            mesh,
            _device_params(mesh, payload),
            widths,
            galaxy_chunk if galaxy_chunk is not None and mesh == (8, 4) else chunk,
            id=f"{mesh[0]}x{mesh[1]}-{name}",
            marks=skip,
        )
        for mesh, skip in MESHES
    ]


@pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="Packed dispatch requires Blackhole")
@pytest.mark.parametrize(
    "mesh_device, device_params, widths, chunk",
    [
        *_cases("one-piece", 7232, (3584,)),
        *_cases("wide-single-packet", 10304, (5120, 6144)),
        *_cases("seven-tiles", 14400, (7168,)),
        *_cases("split", 6208, (6144,), galaxy_chunk=10240),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_dispatch(mesh_device, widths, chunk):
    for width in widths:
        _check_case(mesh_device, width, chunk)


def _check_case(mesh_device, width, chunk):
    # Allocate the spacer first so the persistent port semaphores sit below both
    # allocations. Removing it shifts the cache-hit arena by one tile per core.
    spacer = _arena(mesh_device, 1)
    arena = _arena(mesh_device, 640)
    resources = _resources(mesh_device, width, chunk)
    # Keep the old DRAM buffers alive so the cache hit must patch their addresses.
    first_buffers = _dispatch_and_check(mesh_device, resources, arena, width)
    entries = mesh_device.num_program_cache_entries()

    old_address = arena.buffer_address()
    ttnn.deallocate(arena)
    ttnn.deallocate(spacer)
    arena = _arena(mesh_device, 640)
    assert arena.buffer_address() != old_address
    _dispatch_and_check(mesh_device, resources, arena, width, cache_hit=True)
    assert mesh_device.num_program_cache_entries() == entries, "the second call missed the program cache"
    del first_buffers
    resources.release()


def _host_us(mesh_device, fn, calls=20):
    fn()
    ttnn.synchronize_device(mesh_device)
    t0 = time.time()
    for _ in range(calls):
        fn()
    ttnn.synchronize_device(mesh_device)
    return (time.time() - t0) * 1e6 / calls


@pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="Packed dispatch requires Blackhole")
@pytest.mark.parametrize(
    "mesh_device, device_params, width",
    [
        pytest.param(mesh, _device_params(mesh, 7232), 512, id=f"{mesh[0]}x{mesh[1]}-W512", marks=skip)
        for mesh, skip in MESHES
    ],
    indirect=["mesh_device", "device_params"],
)
def test_dispatch_sp_traffic_only(mesh_device, width):
    us, y_ports = {}, None
    for only in (False, True):
        arena = _arena(mesh_device, 640)
        resources = _resources(mesh_device, width, CHUNK, sp_traffic_only=only)
        S, x, words = _inputs(mesh_device, resources, width, seed=7, column_only=True)
        xbuf = _to_mesh(x, mesh_device, ttnn.bfloat16)
        route = _to_mesh(words, mesh_device, ttnn.uint32)
        out = ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources, arena=arena)
        ttnn.synchronize_device(mesh_device)
        inputs.assert_dispatched(_from_mesh(out.storage, tuple(mesh_device.shape)), x, words, S)
        plan = [(d, len(p["links"])) for chip in resources.mesh_plan.values() for d, p in chip.items()]
        ports = sum(n for _, n in plan)
        if only:
            assert ports == y_ports, (ports, y_ports)  # the full plan's Y (SP axis) ports
        else:
            y_ports = sum(n for d, n in plan if d.startswith("Y"))
        us[only] = _host_us(
            mesh_device, lambda: ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources, arena=arena)
        )
        logger.info(f"SP TRAFFIC ONLY {only}: {us[only]:.1f} us a dispatch (host-timed), {ports} ports on the mesh")
        resources.release()
        ttnn.deallocate(arena)
