# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Blackhole Galaxy test helpers: (8, 4) mesh, TP along axis 1 (columns), DP along axis 0 (rows).

Runs on hardware or on the 32-chip simulator (sim/run_sim.sh). Layout used by every Galaxy test:
- activations: row r holds its own users/sequence; the 4 columns of a row hold identical copies,
- outputs: read back per device as [rows, cols, ...] and compared chip by chip against the row's reference.
"""
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.model_config import GDN_CONV1D_L1_SMALL_SIZE
from models.demos.qwen38_flash_next.tt.run_config import RunConfig, command_queues
from models.demos.qwen38_flash_next.tt.sparse_moe import fabric2d_router_config

GALAXY_MESH = (8, 4)


def _num_devices():
    try:
        return ttnn.get_num_devices()
    except Exception:  # no device / driver on this host
        return 0


def parametrize_galaxy(**device_params):
    """mesh_device (8, 4) + FABRIC_2D_TORUS_XY; skipped on systems with fewer than 32 chips. With the fabric-2D sparse
    MoE on (QWEN38_SPARSE_FABRIC2D) the fabric opens with its router config (larger packets), as demo.open_galaxy and
    the vLLM wrapper's fabric_router_config do, unless the test passes its own. Two command queues when a speculative
    step reads on the second (run_config.command_queues)."""
    params = {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "l1_small_size": GDN_CONV1D_L1_SMALL_SIZE,
        # A second queue when a speculative step reads on it (run_config.SPEC_READ_CQ_ENV), as demo.open_galaxy.
        "num_command_queues": command_queues(),
    }
    if RunConfig.from_env().sparse_fabric2d:
        params["fabric_router_config"] = fabric2d_router_config()
    params.update(device_params)

    def deco(fn):
        fn = pytest.mark.parametrize(
            "mesh_device, device_params", [pytest.param(GALAXY_MESH, params, id="8x4")], indirect=True
        )(fn)
        return pytest.mark.skipif(_num_devices() < 32, reason="needs a 32-chip Blackhole Galaxy")(fn)

    return deco


def to_rows(mesh_device, x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """Upload x [rows, ...]: slice r to mesh row r, replicated across the columns of that row."""
    assert x.shape[0] == mesh_device.shape[0]
    return ttnn.from_torch(
        x,
        device=mesh_device,
        dtype=dtype,
        layout=layout,
        memory_config=memory_config,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None)),
    )


def per_device(mesh_device, t):
    """Read t back as [rows, cols, *per_device_shape] (each device's own copy)."""
    rows, cols = mesh_device.shape
    out = ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, 1))
    )
    # Composer stacks device tensors on dims 0 (rows) and 1 (cols); per-device dims 0/1 must be size 1.
    return out.reshape(rows, cols, *out.shape[2:]).float()


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    denom = a.norm() * b.norm()
    return float((a @ b) / denom) if denom > 0 else float(torch.equal(a, b))


def assert_rows_match(actual, reference, min_pcc, what):
    """actual [rows, cols, ...] vs reference [rows, ...]: every chip must match its row's reference."""
    assert torch.isfinite(actual).all(), f"{what}: non-finite output"
    worst = min((pcc(actual[r, c], reference[r]), r, c) for r in range(actual.shape[0]) for c in range(actual.shape[1]))
    assert worst[0] >= min_pcc, f"{what}: PCC {worst[0]:.6f} < {min_pcc} on chip (row {worst[1]}, col {worst[2]})"
    return worst[0]
