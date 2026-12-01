# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.moe_block.sparse_dispatch_2d on device.

- test_dispatch: random rows and uniform routing on the system mesh (LoudBox 2x4 on FABRIC_2D, Galaxy 8x4 on
  FABRIC_2D_TORUS_XY), bit-exact against the torch model of the result (sparse_dispatch_2d_inputs.assert_dispatched: the
  destinations' rows; pass-through chips may keep the home's row);
  a second call on new buffers must hit the program cache and patch the addresses.
"""

import sys
from pathlib import Path

import pytest
import torch

import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sparse_dispatch_2d_inputs as inputs  # noqa: E402

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

CHUNK = 5120  # tokens of the mesh a call (S = CHUNK / N a chip)
TOP_K = 8


def _system_mesh():
    n = ttnn.get_num_devices()
    return {4: (1, 4), 8: (2, 4), 32: (8, 4)}.get(n, (2, 4))  # (4: QuietBox, a 1x4 ring)


def _device_params(mesh_shape, payload):
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = payload
    fabric = {(8, 4): ttnn.FabricConfig.FABRIC_2D_TORUS_XY, (1, 4): ttnn.FabricConfig.FABRIC_2D_TORUS_X}.get(
        tuple(mesh_shape), ttnn.FabricConfig.FABRIC_2D
    )
    return {
        "fabric_config": fabric,
        "fabric_router_config": router,
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }


def _resources(mesh_device, width):
    R, C = tuple(mesh_device.shape)
    # (only the experts a chip matters to the dispatch)
    dims = moe_block_utils.MoEModelDims(
        num_experts=8 * R * C, top_k=TOP_K, emb_dim=width, routed_expert_hidden_dim=2048
    )
    return moe_block_utils.MoEBlockResources(mesh_device, dims, moe_block_utils.MoEBlockConfig(chunk_tokens=CHUNK))


def _inputs(mesh_device, resources, width, seed):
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
