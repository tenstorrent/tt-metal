# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.moe_block.sparse_dispatch_2d on device.

- test_dispatch: random rows and uniform routing on the system mesh (LoudBox 2x4 on FABRIC_2D, Galaxy 8x4 on
  FABRIC_2D_TORUS_XY), bit-exact against the torch model of the result (sparse_dispatch_2d_inputs.assert_dispatched: the
  destinations' rows; pass-through chips may keep the home's row);
  a second call on new buffers must hit the program cache and patch the addresses.
"""

import sys
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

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


def _resources(mesh_device, width, sp_traffic_only=False):
    R, C = tuple(mesh_device.shape)
    # (only the experts a chip matters to the dispatch)
    dims = moe_block_utils.MoEModelDims(
        num_experts=8 * R * C, top_k=TOP_K, emb_dim=width, routed_expert_hidden_dim=2048
    )
    config = moe_block_utils.MoEBlockConfig(chunk_tokens=CHUNK)
    config.sp_traffic_only = sp_traffic_only
    return moe_block_utils.MoEBlockResources(mesh_device, dims, config)


def _inputs(mesh_device, resources, width, seed, column_only=False):
    R, C = tuple(mesh_device.shape)
    S = CHUNK // (R * C)
    topo = resources.topology
    gen = torch.Generator().manual_seed(seed)
    route = inputs.route_words(
        R,
        C,
        S,
        8 * R * C,
        TOP_K,
        resources.config.num_links,
        topo["wrap_x"],
        topo["wrap_y"],
        moe_block_utils.span_entry,
        gen,
        column_only=column_only,
    )
    xbuf_in = inputs.xbuf_inputs(R, C, S, width, gen)
    per_chip = {ch: {"xbuf_in": xbuf_in[ch], "route": route[ch]} for ch in route}
    return S, per_chip, (xbuf_in, route)


def _to_mesh(per_chip, name, mesh_device, dtype):
    """A mesh tensor whose chip (r, c) holds per_chip[(r, c)][name], row-major DRAM."""
    R, C = tuple(mesh_device.shape)
    stacked = torch.cat([per_chip[(i // C, i % C)][name].unsqueeze(0) for i in range(R * C)], dim=0)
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
    """Per-chip host copies of a mesh tensor, keyed (r, c)."""
    R, C = mesh_shape
    return {(i // C, i % C): ttnn.to_torch(s) for i, s in enumerate(ttnn.get_device_tensors(tensor))}


def _to_device(per_chip, mesh_device):
    xbuf = _to_mesh(per_chip, "xbuf_in", mesh_device, ttnn.bfloat16)
    route = _to_mesh(per_chip, "route", mesh_device, ttnn.uint32)
    return xbuf, route


def _check(mesh_device, xbuf, model):
    R, C = tuple(mesh_device.shape)
    xbuf_in, route = model
    inputs.assert_dispatched(_from_mesh(xbuf, (R, C)), xbuf_in, route, R, C, CHUNK // (R * C))


_MESH = _system_mesh()
WIDTHS = [3584, 6144]  # K3's latent, GLM-5.3's emb_dim


@pytest.mark.parametrize(
    "mesh_device, device_params, width",
    [
        pytest.param(_MESH, _device_params(_MESH, inputs.fabric_payload(w)), w, id=f"{_MESH[0]}x{_MESH[1]}-W{w}")
        for w in WIDTHS
    ],
    indirect=["mesh_device", "device_params"],
)
def test_dispatch(mesh_device, width):
    resources = _resources(mesh_device, width)
    S, per_chip, model = _inputs(mesh_device, resources, width, seed=1234)
    xbuf, route = _to_device(per_chip, mesh_device)
    out = ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources)
    ttnn.synchronize_device(mesh_device)
    _check(mesh_device, out, model)
    entries = mesh_device.num_program_cache_entries()

    # (new buffers at other addresses (the first ones stay alive), other contents: a cache hit patching every address)
    S, per_chip, model = _inputs(mesh_device, resources, width, seed=99)
    xbuf2, route2 = _to_device(per_chip, mesh_device)
    out = ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf2, route2, resources)
    ttnn.synchronize_device(mesh_device)
    _check(mesh_device, out, model)
    assert mesh_device.num_program_cache_entries() == entries, "the second call missed the program cache"
    resources.release()


def _host_us(mesh_device, fn, calls=20):
    fn()
    ttnn.synchronize_device(mesh_device)
    t0 = time.time()
    for _ in range(calls):
        fn()
    ttnn.synchronize_device(mesh_device)
    return (time.time() - t0) * 1e6 / calls


@pytest.mark.parametrize(
    "mesh_device, device_params, width",
    [pytest.param(_MESH, _device_params(_MESH, inputs.fabric_payload(512)), 512, id=f"{_MESH[0]}x{_MESH[1]}-W512")],
    indirect=["mesh_device", "device_params"],
)
def test_dispatch_sp_traffic_only(mesh_device, width):
    """MoEBlockConfig.sp_traffic_only: rows routed only within their TP column go over the SP axis's ports alone - the
    same result as with every port (bit-exact against the model), half the port cores (the ports of the TP axis
    dropped); both timed."""
    R, C = tuple(mesh_device.shape)
    if (R, C) != (8, 4):
        pytest.skip("a Galaxy 8x4 torus (every chip a neighbour in every direction)")
    us = {}
    for only in (False, True):
        resources = _resources(mesh_device, width, sp_traffic_only=only)
        S, per_chip, model = _inputs(mesh_device, resources, width, seed=7, column_only=True)
        xbuf, route = _to_device(per_chip, mesh_device)
        out = ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources)
        ttnn.synchronize_device(mesh_device)
        _check(mesh_device, out, model)
        ports = sum(len(p["links"]) for chip in resources.mesh_plan.values() for p in chip.values())
        expected = R * C * resources.config.num_links * (2 if only else 4)  # (a torus: every direction has a neighbour)
        assert ports == expected, (only, ports, expected)
        us[only] = _host_us(mesh_device, lambda: ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, route, resources))
        logger.info(f"SP TRAFFIC ONLY {only}: {us[only]:.1f} us a dispatch (host-timed), {ports} ports on the mesh")
        resources.release()
