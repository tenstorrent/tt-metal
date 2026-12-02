# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1D step D (relpf/P1D_PLAN.md ladder L2): P's fork sparse_dispatch_2d (ttnn.bringup.moe_block) alone, on a chosen
fabric, bit-exact against the torch model of the dispatch (tests/ttnn/.../sparse_dispatch_2d/sparse_dispatch_2d_inputs:
random rows, uniform routing, route words as the head writes them), two calls (the second a program-cache hit).

    P1D_FAB = torus_xy (control) | 1d_ring | 1d       P1D_W = 5120 (DSV4.1 emb_dim; the upstream test's 3584 / 6144 too)
    PFAB_MODE = device | mock (mock: build + enqueue only, no result check)
"""

import os
import sys
from pathlib import Path

import pytest
import torch

import ttnn

TT = Path(os.environ.get("TT_METAL_HOME", Path(__file__).resolve().parents[5]))
sys.path.insert(0, str(TT / "tests/ttnn/unit_tests/operations/experimental/moe_block/sparse_dispatch_2d"))
import sparse_dispatch_2d_inputs as inputs  # noqa: E402

FAB = os.environ.get("P1D_FAB", "1d_ring")
W = int(os.environ.get("P1D_W", "5120"))
MODE = os.environ.get("PFAB_MODE", "device")
CHUNK = 5120
TOP_K = 8
MESH = tuple(int(v) for v in os.environ.get("P1D_MESH", "8x4").split("x"))


def _device_params():
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = inputs.fabric_payload(W)
    fc = {
        "torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "1d_ring": ttnn.FabricConfig.FABRIC_1D_RING,
        "1d": ttnn.FabricConfig.FABRIC_1D,
        "2d": ttnn.FabricConfig.FABRIC_2D,
    }[FAB]
    return {
        "fabric_config": fc,
        "fabric_router_config": router,
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    }


def _to_mesh(per_chip, name, mesh_device, dtype):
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


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param(MESH, _device_params(), id=f"{MESH[0]}x{MESH[1]}-{FAB}-W{W}")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(1800)
def test_p1d_dispatch(mesh_device, device_params):
    mb = ttnn.bringup.moe_block
    R, C = tuple(mesh_device.shape)
    S = CHUNK // (R * C)
    dims = mb.MoEModelDims(num_experts=8 * R * C, top_k=TOP_K, emb_dim=W, routed_expert_hidden_dim=2048)
    res = mb.MoEBlockResources(mesh_device, dims, mb.MoEBlockConfig(chunk_tokens=CHUNK))
    topo = res.topology
    print(f"P1D_DISPATCH fabric {ttnn.get_fabric_config()} topo {topo}", flush=True)
    for call, seed in enumerate((1234, 99)):
        gen = torch.Generator().manual_seed(seed)
        route = inputs.route_words(
            R, C, S, 8 * R * C, TOP_K, res.config.num_links, topo["wrap_x"], topo["wrap_y"], mb.span_entry, gen
        )
        xbuf_in = inputs.xbuf_inputs(R, C, S, W, gen)
        per_chip = {ch: {"xbuf_in": xbuf_in[ch], "route": route[ch]} for ch in route}
        xbuf = _to_mesh(per_chip, "xbuf_in", mesh_device, ttnn.bfloat16)
        rt = _to_mesh(per_chip, "route", mesh_device, ttnn.uint32)
        if call == 1:
            entries = mesh_device.num_program_cache_entries()
        out = mb.sparse_dispatch_2d(xbuf, rt, res)
        ttnn.synchronize_device(mesh_device)
        if MODE == "mock":
            print(f"P1D_DISPATCH_RESULT {FAB} W{W}: BUILD_OK (mock)", flush=True)
            break
        got = {(i // C, i % C): ttnn.to_torch(s) for i, s in enumerate(ttnn.get_device_tensors(out))}
        inputs.assert_dispatched(got, xbuf_in, route, R, C, S)
        if call == 1:
            assert mesh_device.num_program_cache_entries() == entries, "the second call missed the program cache"
        print(f"P1D_DISPATCH_RESULT {FAB} W{W} call {call}: BIT-EXACT vs the torch model", flush=True)
    if MODE != "mock":  # wall per call (eager, host-synced; the same buffers again: a cache hit), median of 10
        import time

        ts = []
        for _ in range(12):
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            mb.sparse_dispatch_2d(xbuf, rt, res)
            ttnn.synchronize_device(mesh_device)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts = sorted(ts[2:])
        print(f"P1D_DISPATCH_TIME {FAB} W{W}: wall med {ts[len(ts) // 2]:.3f} ms min {ts[0]:.3f} ms", flush=True)
    res.release()
