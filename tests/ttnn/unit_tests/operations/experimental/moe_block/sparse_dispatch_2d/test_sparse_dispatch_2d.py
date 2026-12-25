# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.moe_block.sparse_dispatch_2d on device.

Check packed rows on Blackhole, then move the inputs and arena and check cache reuse.
"""

import pytest
import torch

import ttnn

from tt_py_test_utils_common import sparse_dispatch_2d_inputs as inputs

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


def _resources(mesh_device, width, chunk, *, dispatch_bf16=False):
    R, C = tuple(mesh_device.shape)
    # (only the experts a chip matters to the dispatch)
    dims = moe_block_utils.MoEModelDims(
        num_experts=8 * R * C, top_k=TOP_K, emb_dim=width, routed_expert_hidden_dim=2048
    )
    config = moe_block_utils.MoEBlockConfig(chunk_tokens=chunk)
    if dispatch_bf16:
        config.dispatch_bf16 = True
    return moe_block_utils.MoEBlockResources(mesh_device, dims, config)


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


def _from_mesh(tensor, mesh_shape, *, word_dtype=torch.int32):
    """Read the mesh once and view the packed word shards without copying."""
    R, C = mesh_shape
    buf = ttnn.from_device(tensor).host_buffer()
    return [
        torch.from_dlpack(buf.get_shard(ttnn.MeshCoordinate(r, c))).view(word_dtype).reshape(tuple(tensor.shape))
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


_MESH = _system_mesh()


def _case(name, payload, widths, chunk=CHUNK):
    return pytest.param(_MESH, _device_params(_MESH, payload), widths, chunk, id=name)


@pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="Packed dispatch requires Blackhole")
@pytest.mark.parametrize(
    "mesh_device, device_params, widths, chunk",
    [
        _case("one-piece", 7232, (3584,)),
        _case("wide-single-packet", 10304, (5120, 6144)),
        _case("seven-tiles", 14400, (7168,)),
        _case("split", 6208, (6144,), chunk=10240 if _MESH == (8, 4) else CHUNK),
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


@pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="BF16 dispatch requires Blackhole")
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(_MESH, dict(_device_params(_MESH, 6208), trace_region_size=2 << 20), id="bf16-split")],
    indirect=True,
)
def test_bf16_dispatch_replay(mesh_device):
    width = 5120
    chips = _MESH[0] * _MESH[1]
    resources = _resources(mesh_device, width, 32 * chips, dispatch_bf16=True)
    trace = None
    try:
        arena = _arena(mesh_device, 640)
        rows, first, words = _inputs(mesh_device, resources, width, seed=7423)
        second = -first
        for x in (first, second):
            # Two 5120-byte data pieces. Make the last four 16-byte streams of
            # each piece entirely 0x80, including every old sentinel word.
            x.view(torch.int16).reshape(-1, 2, width // 2)[:, :, -32:] = -32640  # BF16 bits 0x8080
        route = _to_mesh(words, mesh_device, ttnn.uint32)
        before, after = (_to_mesh(x, mesh_device, ttnn.bfloat16) for x in (first, second))

        def dispatch(x):
            return ttnn.experimental.moe_block.sparse_dispatch_2d(x, route, resources, arena=arena).storage

        def check(storage, expected):
            assert storage.dtype == ttnn.bfloat16
            expected = expected.view(torch.int16).reshape(chips * rows, width)
            masks = words.reshape(chips * rows, -1)[:, 0]
            for chip, shard in enumerate(_from_mesh(storage, _MESH, word_dtype=torch.int16)):
                actual = shard.reshape(chips * rows, width)
                own = slice(chip * rows, (chip + 1) * rows)
                assert torch.equal(actual[own], expected[own]), f"owner {chip}"
                remote = ((masks >> chip) & 1).bool()
                remote[own] = False
                assert remote.any() and torch.equal(actual[remote], expected[remote]), f"destination {chip}"

        initial = dispatch(before)
        check(initial, first)
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        captured = dispatch(after)
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        assert captured.buffer_address() == initial.buffer_address()
        # Overwrite the same persistent destination before every replay, so
        # a skipped remote write cannot pass by retaining the capture result.
        for _ in range(2):
            check(dispatch(before), first)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            check(captured, second)
    finally:
        if trace is not None:
            ttnn.release_trace(mesh_device, trace)
        resources.release()
