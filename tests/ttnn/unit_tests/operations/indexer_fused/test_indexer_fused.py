# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for indexer_fused (Phase 0: NoPE, bfloat8_b weights, bfloat16 activations, TILE).

Every case runs the production three-chunk schedule (aligned full, partial, rotated continuation) on one cache and
checks q, the head weights and every cache element of every device against the PyTorch reference in
eval/golden_tests/indexer_fused/helpers.py, gated on PCC and relative RMS (helpers.TOLERANCES).
"""

import pytest
import torch
import ttnn

from ttnn.operations.indexer_fused import indexer_fused
from eval.golden_tests.indexer_fused.helpers import IndexerCase, cell_feasible
from eval.golden_tests.indexer_fused.topology import FABRIC_CONFIG, ring_mock_meshes, system_mesh_shape


def _fabric_device_params():
    router = ttnn._ttnn.fabric.FabricRouterConfig()
    router.max_packet_payload_size_bytes = (14 if "blackhole" in ttnn.get_arch_name() else 7) * 1024 + 64
    return {
        "fabric_config": FABRIC_CONFIG,
        "fabric_router_config": router,
        "reliability_mode": ttnn.FabricReliabilityMode.STRICT_INIT,
    }


FABRIC_PARAMS = _fabric_device_params()

KIMI = (1792, 1536, 4096)
GLM = (1536, 2048, 4096)
DEEPSEEK = (1792, 1536, 8192)


def _inputs(S, model):
    hs, q, n = model
    return ((1, 1, S, hs), (q, n))


SHAPES = [
    pytest.param(_inputs(128, KIMI), id="kimi_S128_one_tile_per_rank"),
    pytest.param(_inputs(256, KIMI), id="kimi_S256"),
    pytest.param(_inputs(640, KIMI), id="kimi_S640_production"),
    pytest.param(_inputs(640, GLM), id="glm_dims_S640"),
    pytest.param(_inputs(640, DEEPSEEK), id="deepseek_dims_S640_H64"),
]


def _axes(sp_axis, topology, num_links, fp32_dest_acc_en, variant="nope"):
    return {
        "dtype": ttnn.bfloat16,
        "weight_dtype": ttnn.bfloat8_b,
        "layout": ttnn.TILE_LAYOUT,
        "variant": variant,
        "fp32_dest_acc_en": fp32_dest_acc_en,
        "sp_axis": sp_axis,
        "topology": topology,
        "num_links": num_links,
    }


def _run_schedule(mesh_device, inputs, axes):
    why = cell_feasible(inputs, axes, tuple(mesh_device.shape))
    if why is not None:
        pytest.skip(why)
    torch.manual_seed(42)
    case = IndexerCase(inputs, mesh_device=mesh_device, extras={"seed": 42}, op=indexer_fused, **axes)
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        case.check(case.call(), chunk, before)


@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric_2d_torus_xy"])
@pytest.mark.parametrize("mesh_device", [system_mesh_shape()], indirect=True, ids=["system_mesh"])
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_dest", "fp32_dest"])
@pytest.mark.parametrize("sp_axis", [0, 1], ids=["sp0", "sp1"])
@pytest.mark.parametrize("inputs", SHAPES)
def test_indexer_fused_linear(inputs, sp_axis, fp32_dest_acc_en, mesh_device):
    _run_schedule(mesh_device, inputs, _axes(sp_axis, ttnn.Topology.Linear, 1, fp32_dest_acc_en))


ROPE_SHAPES = [SHAPES[0], SHAPES[3], SHAPES[4], pytest.param(_inputs(2560, KIMI), id="kimi_S2560_rope_rows_chunked")]


@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric_2d_torus_xy"])
@pytest.mark.parametrize("mesh_device", [system_mesh_shape()], indirect=True, ids=["system_mesh"])
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["bf16_dest", "fp32_dest"])
@pytest.mark.parametrize("inputs", ROPE_SHAPES)
def test_indexer_fused_rope_hadamard(inputs, fp32_dest_acc_en, mesh_device):
    _run_schedule(mesh_device, inputs, _axes(0, ttnn.Topology.Linear, 1, fp32_dest_acc_en, "rope_hadamard"))


RING_MESHES = [
    pytest.param(shape, tp_axis, id=f"{shape[0]}x{shape[1]}_tp{tp_axis}") for shape, tp_axis in ring_mock_meshes()
]


@pytest.mark.skipif(
    not RING_MESHES, reason="no ring stand-in on this cluster (a torus cluster tests Ring in the golden suite)"
)
@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric_2d_torus_xy"])
@pytest.mark.parametrize("num_links", [1, 2], ids=["1link", "2links"])
@pytest.mark.parametrize("inputs", [SHAPES[0], SHAPES[2]])
@pytest.mark.parametrize(
    "mesh_device,tp_axis", RING_MESHES or [pytest.param((1, 1), 1, id="none")], indirect=["mesh_device"]
)
def test_indexer_fused_ring(mesh_device, tp_axis, inputs, num_links):
    _run_schedule(mesh_device, inputs, _axes(1 - tp_axis, ttnn.Topology.Ring, num_links, False))
