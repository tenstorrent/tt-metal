# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Refinement 1: the output and activation contract of matmul_reduce_scatter.

L1-interleaved output, the output split (two outputs written directly by the writer's store_block, each DRAM or L1
interleaved), bfloat8_b activations, and the split's caller errors (ValueError). Every value check goes through the
golden suite's own runner (helpers.prepare_matmul_reduce_scatter: per-device randn data, fp32 reference, placement
check, worst device gated at helpers.TOLERANCES) with the raw op, so these cases score exactly like the golden cells.

Meshes come from this directory's conftest.py: Ring on the 1x4 ring under FABRIC_2D_TORUS_XY (the perf placement),
Linear on the system mesh.
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor
from eval.golden_tests._ccl.topology import resolve_pinned_mesh
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from ttnn.operations.ccl import Topology
from ttnn.operations.matmul_reduce_scatter import PLAN_OVERRIDES, matmul_reduce_scatter

CLUSTER_AXIS = 1
RING_MESH = (1, 4)
RING_FABRIC = ttnn.FabricConfig.FABRIC_2D_TORUS_XY
DRAM, L1 = ttnn.BufferType.DRAM, ttnn.BufferType.L1
BF16, BF8 = ttnn.bfloat16, ttnn.bfloat8_b


def _ring_available():
    resolved, _ = resolve_pinned_mesh(RING_MESH, Topology.Ring, CLUSTER_AXIS, RING_FABRIC)
    return resolved is not None and tuple(resolved) == RING_MESH


ring = pytest.mark.skipif(not _ring_available(), reason="no 4-chip ring with a wrap link on this cluster")


@pytest.fixture
def plan_overrides():
    saved = dict(PLAN_OVERRIDES)
    yield PLAN_OVERRIDES
    PLAN_OVERRIDES.clear()
    PLAN_OVERRIDES.update(saved)


def _run(mesh_device, inputs, scatter_dim, topology, *, dtype=BF16, out=DRAM, split=None, fidelity=None):
    """One call through the golden runner; split = the second output's placement (None: no split)."""
    extras = {} if fidelity is None else {"math_fidelity": fidelity, "fp32_dest_acc_en": True}
    call, check = prepare_matmul_reduce_scatter(
        inputs,
        dtype=dtype,
        weight_dtype=BF8,
        layout=ttnn.TILE_LAYOUT,
        cluster_axis=CLUSTER_AXIS,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=2,
        mesh_device=mesh_device,
        output_split="none" if split is None else "split",
        output_buffer_type=out,
        split_buffer_type="none" if split is None else split,
        extras=extras,
        op=matmul_reduce_scatter,
    )
    check(call())


# ---------------------------------------------------------------- Ring (1x4, the perf placement)

# (id, inputs, scatter_dim, first output, second output or None, activation dtype, fidelity)
RING_CASES = [
    # L1 output, one tensor (glm53_q_a_proj_rows, kimi_k31_q_a_proj_rows)
    ("q_a_rows_glm53_l1", ((1, 1, 640, 1536), (1536, 2048)), -2, L1, None, BF16, None),
    ("q_a_rows_kimi_l1", ((1, 1, 640, 1792), (1792, 1536)), -2, L1, None, BF16, None),
    ("multi_tile_sd1_l1", ((1, 1, 256, 512), (512, 1024)), -1, L1, None, BF16, None),
    # production splits: L1 first output, DRAM second (glm53_qkv_a_rows, kimi_k31_qkv_a_rows)
    ("qkv_a_glm53_split", ((1, 1, 640, 1536), (1536, 2624), 2048), -2, L1, DRAM, BF16, None),
    ("qkv_a_kimi_split", ((1, 1, 640, 1792), (1792, 2112), 1536), -2, L1, DRAM, BF16, ttnn.MathFidelity.HiFi3),
    # every placement pair; split boundaries inside a core block (sd -2: 20 of 32 tile columns; sd -1: derived)
    ("split_sd2_dram_dram", ((1, 1, 256, 512), (512, 1024), 640), -2, DRAM, DRAM, BF16, None),
    ("split_sd2_dram_l1", ((1, 1, 256, 512), (512, 1024), 640), -2, DRAM, L1, BF16, None),
    ("split_sd2_l1_l1", ((1, 1, 256, 512), (512, 1024), 640), -2, L1, L1, BF16, None),
    ("split_sd1_l1_dram", ((1, 1, 256, 512), (512, 2048)), -1, L1, DRAM, BF16, None),
    ("split_sd1_dram_l1", ((1, 1, 640, 1792), (1792, 7168)), -1, DRAM, L1, BF16, None),
    # bfloat8_b activation: A shared (sd -1, resident) and A streamed (sd -2)
    ("bf8b_sd1", ((1, 1, 640, 4096), (4096, 7168)), -1, DRAM, None, BF8, None),
    ("bf8b_sd2", ((1, 1, 640, 2048), (2048, 4096)), -2, DRAM, None, BF8, ttnn.MathFidelity.HiFi4),
    ("bf8b_split_l1", ((1, 1, 640, 1536), (1536, 2624), 2048), -2, L1, DRAM, BF8, None),
]


@ring
@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config", [RING_FABRIC])
@pytest.mark.parametrize(
    "inputs,scatter_dim,out,split,dtype,fidelity", [pytest.param(*c[1:], id=c[0]) for c in RING_CASES]
)
def test_ring_outputs(inputs, scatter_dim, out, split, dtype, fidelity, mesh_shape, fabric_config, mesh_device):
    _run(mesh_device, inputs, scatter_dim, Topology.Ring, dtype=dtype, out=out, split=split, fidelity=fidelity)


@ring
@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config", [RING_FABRIC])
@pytest.mark.parametrize("scatter_dim", [-2, -1])
def test_ring_split_dram_landing(scatter_dim, mesh_shape, fabric_config, mesh_device, plan_overrides):
    """The split store under the DRAM-landing regime (a different finish / landing path, same store_block)."""
    plan_overrides["landing"] = "dram"
    _run(mesh_device, ((1, 1, 640, 1792), (1792, 1536)), scatter_dim, Topology.Ring, out=L1, split=DRAM)


# ---------------------------------------------------------------- Linear (system mesh, FABRIC_2D)


@pytest.mark.parametrize("topology", [Topology.Linear])
@pytest.mark.parametrize("cluster_axis", [CLUSTER_AXIS])
@pytest.mark.parametrize(
    "inputs,scatter_dim,out,split,dtype",
    [
        pytest.param(((1, 1, 256, 512), (512, 1024), 640), -2, L1, DRAM, BF16, id="split_sd2_l1_dram"),
        pytest.param(((1, 1, 256, 512), (512, 1024)), -1, DRAM, L1, BF8, id="split_sd1_dram_l1_bf8b"),
        pytest.param(((1, 1, 256, 512), (512, 1024)), -2, L1, None, BF8, id="l1_bf8b"),
    ],
)
def test_linear_outputs(inputs, scatter_dim, out, split, dtype, topology, cluster_axis, mesh_device):
    g = tuple(mesh_device.shape)[CLUSTER_AXIS]
    extent = inputs[0][-2] if scatter_dim == -2 else inputs[1][-1]
    if g < 2 or extent % (32 * g):
        pytest.skip("scattered dim does not split into G tile blocks on this mesh")
    _run(mesh_device, inputs, scatter_dim, Topology.Linear, dtype=dtype, out=out, split=split)


# ---------------------------------------------------------------- caller errors (ValueError, not a refusal)


def _small_inputs(mesh_device):
    rows, cols = tuple(mesh_device.shape)
    g = cols
    torch.manual_seed(0)
    a = torch.randn((rows, cols, 1, 1, 32 * g, 64)).to(torch.bfloat16)
    w = torch.randn((rows, cols, 64, 64 * g)).to(torch.bfloat16)
    tt_a = create_ttnn_input_tensor(a, mesh_device, dtype=BF16, layout=ttnn.TILE_LAYOUT)
    tt_w = create_ttnn_input_tensor(w, mesh_device, dtype=BF8, layout=ttnn.TILE_LAYOUT)
    return tt_a, tt_w, g


@pytest.mark.parametrize("topology", [Topology.Linear])
@pytest.mark.parametrize("cluster_axis", [CLUSTER_AXIS])
@pytest.mark.parametrize("bad", ["zero", "not_tile", "full_width", "beyond"])
def test_split_width_caller_error(bad, topology, cluster_axis, mesh_device, expect_error):
    tt_a, tt_w, g = _small_inputs(mesh_device)
    width = 64 * g  # scatter -2: each device's output width is N
    split_width = {"zero": 0, "not_tile": 48, "full_width": width, "beyond": width + 32}[bad]
    with expect_error(ValueError, r"(?i)split_width"):
        matmul_reduce_scatter(
            tt_a,
            tt_w,
            cluster_axis=CLUSTER_AXIS,
            scatter_dim=-2,
            topology=topology,
            num_links=2,
            split_width=split_width,
        )


@pytest.mark.parametrize("topology", [Topology.Linear])
@pytest.mark.parametrize("cluster_axis", [CLUSTER_AXIS])
def test_sharded_split_memory_config_caller_error(topology, cluster_axis, mesh_device, expect_error):
    tt_a, tt_w, g = _small_inputs(mesh_device)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, L1, ttnn.ShardSpec(grid, (32 * g, 32), ttnn.ShardOrientation.ROW_MAJOR)
    )
    with expect_error(ValueError, r"(?i)interleaved"):
        matmul_reduce_scatter(
            tt_a,
            tt_w,
            cluster_axis=CLUSTER_AXIS,
            scatter_dim=-2,
            topology=topology,
            num_links=2,
            split_width=32,
            split_memory_config=sharded,
        )
