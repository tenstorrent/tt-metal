# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Acceptance test for matmul_reduce_scatter (fused matmul + reduce-scatter SUM over one mesh axis).

The spec the implementation must meet; do not modify. Phase 0 cells only: bfloat16 activation, bfloat8_b weight,
TILE, DRAM interleaved output, no split, cluster_axis 1, both scatter dims, Linear and Ring, 2 links.

Meshes come from this directory's conftest.py (the golden suite's fabric-mesh fixtures): a test picks its mesh with
its `topology` / `cluster_axis` parameters (Linear: the system mesh under FABRIC_2D) or with `mesh_shape` /
`fabric_config` (Ring: the 1x4 ring under FABRIC_2D_TORUS_XY, as the perf cases pin it).

Regime-pinned cases drive the planner through `PLAN_OVERRIDES` (op_design.md, Parameters): DRAM landing, a
partially resident shared operand, forced chunk counts.
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests._ccl.topology import resolve_pinned_mesh, system_mesh_shape
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations.ccl import Topology
from ttnn.operations.matmul_reduce_scatter import PLAN_OVERRIDES, matmul_reduce_scatter

CLUSTER_AXIS = 1
WEIGHT_DTYPE = ttnn.bfloat8_b
RING_MESH = (1, 4)
RING_FABRIC = ttnn.FabricConfig.FABRIC_2D_TORUS_XY


# ---------------------------------------------------------------- reference


def torch_matmul_reduce_scatter(a_stacked, w_stacked, cluster_axis, scatter_dim):
    """Stacked A (R, C, ..., M, K), W (R, C, K, N) -> stacked per-device output, fp32.

    Each device's partial A @ W in fp32, summed over its group (mesh rows for cluster_axis 0, columns for 1); the
    device at group position p keeps block p of the scattered dim.
    """
    w = w_stacked.to(torch.float32).reshape(*w_stacked.shape[:2], *([1] * (a_stacked.dim() - 4)), *w_stacked.shape[2:])
    partial = torch.matmul(a_stacked.to(torch.float32), w)
    total = partial.sum(dim=cluster_axis, keepdim=True).expand_as(partial)
    rows, cols = a_stacked.shape[0], a_stacked.shape[1]
    g = (rows, cols)[cluster_axis]
    blocks = []
    for r in range(rows):
        row = []
        for c in range(cols):
            p = (r, c)[cluster_axis]
            row.append(torch.chunk(total[r, c], g, dim=scatter_dim)[p])
        blocks.append(torch.stack(row))
    return torch.stack(blocks)


def pcc_and_rel_rms(actual, expected):
    a, e = actual.flatten().to(torch.float64), expected.flatten().to(torch.float64)
    ac, ec = a - a.mean(), e - e.mean()
    den = ac.norm() * ec.norm()
    pcc = ((ac * ec).sum() / den).item() if den > 1e-30 else 1.0
    rel_rms = ((a - e) ** 2).mean().sqrt().item() / max((e**2).mean().sqrt().item(), 1e-30)
    return pcc, rel_rms


def per_device(ttnn_tensor):
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(ttnn_tensor)]


def expected_out_shape(a_shape, w_shape, scatter_dim, g):
    shape = [*a_shape[:-1], w_shape[-1]]
    shape[scatter_dim] //= g
    return shape


def check_contract(out, a_shape, w_shape, scatter_dim, g):
    assert list(out.shape) == expected_out_shape(a_shape, w_shape, scatter_dim, g)
    assert out.dtype == ttnn.bfloat16, "the reduced sum is stored bfloat16 whatever the activation dtype"
    assert out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def run_and_check(mesh_device, a_shape, w_shape, scatter_dim, topology, compute_kernel_config=None):
    """Random per-device inputs (seed 42), one call, every device checked; returns the output."""
    rows, cols = tuple(mesh_device.shape)
    g = (rows, cols)[CLUSTER_AXIS]
    torch.manual_seed(42)
    a = torch.randn((rows, cols, *a_shape), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, *w_shape), dtype=torch.float32) * w_shape[0] ** -0.5).to(torch.bfloat16)
    w = quantize_like_device(w, WEIGHT_DTYPE)
    expected = torch_matmul_reduce_scatter(a, w, CLUSTER_AXIS, scatter_dim)

    tt_a = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tt_w = create_ttnn_input_tensor(w, mesh_device, dtype=WEIGHT_DTYPE, layout=ttnn.TILE_LAYOUT)
    kwargs = {} if compute_kernel_config is None else {"compute_kernel_config": compute_kernel_config}
    out = matmul_reduce_scatter(
        tt_a, tt_w, cluster_axis=CLUSTER_AXIS, scatter_dim=scatter_dim, topology=topology, num_links=2, **kwargs
    )
    check_contract(out, a_shape, w_shape, scatter_dim, g)

    pcc_target, rms_target = TOLERANCES[WEIGHT_DTYPE]
    for idx, actual in enumerate(per_device(out)):
        r, c = divmod(idx, cols)
        pcc, rel_rms = pcc_and_rel_rms(actual, expected[r, c])
        assert (
            pcc >= pcc_target and rel_rms <= rms_target
        ), f"device ({r},{c}): pcc {pcc:.5f} (>= {pcc_target}), rel_rms {rel_rms:.5f} (<= {rms_target})"
    return out


# ---------------------------------------------------------------- cases

# (A shape, W shape); every scattered extent splits into 4 tile blocks (G = 4) and into 2 (G = 2).
SHAPES = {
    "one_tile_block_m": ((128, 32), (32, 32)),  # rank-2 A; scatter -2 -> one 32x32 tile per device
    "one_tile_block_n": ((32, 32), (32, 128)),  # scatter -1 -> one 32x32 tile per device
    "multi_tile": ((1, 1, 256, 512), (512, 1024)),
    "non_square_q_a": ((1, 1, 640, 1792), (1792, 1536)),  # a production per-chip shape (q_a_proj)
    "rank3_leading_one": ((1, 128, 1024), (1024, 512)),
    "long_k": ((1, 1, 128, 4096), (4096, 512)),  # many K-blocks per piece
}
# which scatter dims each shape exercises (a single-tile block exists only along the scattered dim)
SCATTER = {
    "one_tile_block_m": (-2,),
    "one_tile_block_n": (-1,),
    "multi_tile": (-2, -1),
    "non_square_q_a": (-2, -1),
    "rank3_leading_one": (-2, -1),
    "long_k": (-2, -1),
}


def _group_size(mesh_shape):
    return mesh_shape[CLUSTER_AXIS]


def _fits(shape_name, scatter_dim, g):
    a_shape, w_shape = SHAPES[shape_name]
    extent = a_shape[-2] if scatter_dim == -2 else w_shape[-1]
    return g >= 2 and extent % (32 * g) == 0


def _linear_cases():
    g = _group_size(system_mesh_shape())
    return [
        pytest.param(name, sd, id=f"{name}-sd{sd}")
        for name, dims in SCATTER.items()
        for sd in dims
        if _fits(name, sd, g)
    ]


def _ring_available():
    resolved, _ = resolve_pinned_mesh(RING_MESH, Topology.Ring, CLUSTER_AXIS, RING_FABRIC)
    return resolved is not None and tuple(resolved) == RING_MESH


ring = pytest.mark.skipif(not _ring_available(), reason="no 4-chip ring with a wrap link on this cluster")


@pytest.fixture
def plan_overrides():
    """Regime pinning: set PLAN_OVERRIDES for one test, always restore it."""
    saved = dict(PLAN_OVERRIDES)
    yield PLAN_OVERRIDES
    PLAN_OVERRIDES.clear()
    PLAN_OVERRIDES.update(saved)


# ---------------------------------------------------------------- Linear (system mesh, FABRIC_2D)


@pytest.mark.parametrize("topology", [Topology.Linear])
@pytest.mark.parametrize("cluster_axis", [CLUSTER_AXIS])
@pytest.mark.parametrize("shape_name,scatter_dim", _linear_cases())
def test_linear(shape_name, scatter_dim, topology, cluster_axis, mesh_device):
    a_shape, w_shape = SHAPES[shape_name]
    run_and_check(mesh_device, a_shape, w_shape, scatter_dim, topology)


@pytest.mark.parametrize("topology", [Topology.Linear])
@pytest.mark.parametrize("cluster_axis", [CLUSTER_AXIS])
@pytest.mark.parametrize("scatter_dim", [-2, -1])
def test_linear_hifi4(scatter_dim, topology, cluster_axis, mesh_device):
    """compute_kernel_config is honoured (maxed precision, the MiMo call)."""
    g = _group_size(tuple(mesh_device.shape))
    if not _fits("multi_tile", scatter_dim, g):
        pytest.skip("scattered dim does not split into G tile blocks on this mesh")
    a_shape, w_shape = SHAPES["multi_tile"]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    run_and_check(mesh_device, a_shape, w_shape, scatter_dim, topology, compute_kernel_config=cfg)


# ---------------------------------------------------------------- Ring (1x4, FABRIC_2D_TORUS_XY)


@ring
@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config", [RING_FABRIC])
@pytest.mark.parametrize(
    "shape_name,scatter_dim",
    [
        ("one_tile_block_m", -2),
        ("one_tile_block_n", -1),
        ("multi_tile", -2),
        ("multi_tile", -1),
        ("non_square_q_a", -2),
        ("non_square_q_a", -1),
        ("rank3_leading_one", -1),
        ("long_k", -2),
        ("long_k", -1),
    ],
)
def test_ring(shape_name, scatter_dim, mesh_shape, fabric_config, mesh_device):
    a_shape, w_shape = SHAPES[shape_name]
    run_and_check(mesh_device, a_shape, w_shape, scatter_dim, Topology.Ring)


# ---------------------------------------------------------------- regime-pinned (Ring)


@ring
@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config", [RING_FABRIC])
@pytest.mark.parametrize("scatter_dim", [-2, -1])
def test_ring_dram_landing(scatter_dim, mesh_shape, fabric_config, mesh_device, plan_overrides):
    """ring_relay_dram: arrivals land in the DRAM scratch instead of the consumers' L1."""
    plan_overrides["landing"] = "dram"
    a_shape, w_shape = SHAPES["non_square_q_a"]
    run_and_check(mesh_device, a_shape, w_shape, scatter_dim, Topology.Ring)


@ring
@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config", [RING_FABRIC])
def test_ring_partial_residency(mesh_shape, fabric_config, mesh_device, plan_overrides):
    """Shared operand (A, scatter_dim -1) only partly resident: K-prefix from L1, K-suffix re-streamed per piece."""
    plan_overrides["res_kt"] = 32  # of Kt = 128: prefix resident, 96 K tiles re-read every piece
    a_shape, w_shape = SHAPES["long_k"]
    run_and_check(mesh_device, a_shape, w_shape, -1, Topology.Ring)


@ring
@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config", [RING_FABRIC])
@pytest.mark.parametrize("chunks", [1, 3])
@pytest.mark.parametrize("scatter_dim", [-2, -1])
def test_ring_chunks(chunks, scatter_dim, mesh_shape, fabric_config, mesh_device, plan_overrides):
    """The chunk count is a knob of one kernel: forced values give the same result."""
    plan_overrides["chunks"] = chunks
    a_shape, w_shape = SHAPES["multi_tile"]
    run_and_check(mesh_device, a_shape, w_shape, scatter_dim, Topology.Ring)


# ---------------------------------------------------------------- every partial exactly once, deterministic


def _constant_inputs(mesh_device, m, k, n):
    """A[r, c] = (r + 1) * 2^c / K everywhere, W = 1: device (r, c)'s partial is (r + 1) 2^c exactly, the group sum
    (r + 1)(2^G - 1) exactly (bf16 and bf8b hold every value): a missing, doubled or foreign partial changes it."""
    rows, cols = tuple(mesh_device.shape)
    a = torch.empty((rows, cols, 1, 1, m, k), dtype=torch.float32)
    for r in range(rows):
        for c in range(cols):
            p = (r, c)[CLUSTER_AXIS]
            a[r, c] = (r + 1) * (2.0**p) / k
    w = torch.ones((rows, cols, k, n), dtype=torch.float32)
    return a.to(torch.bfloat16), w.to(torch.bfloat16)


def _exact_and_repeat(mesh_device, topology, scatter_dim):
    rows, cols = tuple(mesh_device.shape)
    g = (rows, cols)[CLUSTER_AXIS]
    m, k, n = 32 * g * 2, 64, 32 * g * 2
    a, w = _constant_inputs(mesh_device, m, k, n)
    tt_a = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tt_w = create_ttnn_input_tensor(w, mesh_device, dtype=WEIGHT_DTYPE, layout=ttnn.TILE_LAYOUT)

    def call():
        return matmul_reduce_scatter(
            tt_a, tt_w, cluster_axis=CLUSTER_AXIS, scatter_dim=scatter_dim, topology=topology, num_links=2
        )

    first = per_device(call())
    second = per_device(call())  # program cache hit: only addresses change
    for idx, (x, y) in enumerate(zip(first, second)):
        r, c = divmod(idx, cols)
        want = torch.full_like(x, float((r + 1) * (2**g - 1)))
        assert torch.equal(x, want), f"device ({r},{c}): partials summed wrongly ({x.flatten()[:4].tolist()})"
        assert torch.equal(x, y), f"device ({r},{c}): repeated call not bit-identical"


@pytest.mark.parametrize("topology", [Topology.Linear])
@pytest.mark.parametrize("cluster_axis", [CLUSTER_AXIS])
@pytest.mark.parametrize("scatter_dim", [-2, -1])
def test_linear_exact_contributions(scatter_dim, topology, cluster_axis, mesh_device):
    _exact_and_repeat(mesh_device, Topology.Linear, scatter_dim)


@ring
@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config", [RING_FABRIC])
@pytest.mark.parametrize("scatter_dim", [-2, -1])
def test_ring_exact_contributions(scatter_dim, mesh_shape, fabric_config, mesh_device):
    _exact_and_repeat(mesh_device, Topology.Ring, scatter_dim)


# ---------------------------------------------------------------- caller errors (ValueError, not a refusal)


@pytest.mark.parametrize("topology", [Topology.Linear])
@pytest.mark.parametrize("cluster_axis", [CLUSTER_AXIS])
def test_scattered_dim_not_divisible(topology, cluster_axis, mesh_device, expect_error):
    rows, cols = tuple(mesh_device.shape)
    g = (rows, cols)[CLUSTER_AXIS]
    m = 32 * (g + 1) if g > 1 else 64  # tile-aligned, but not G tile blocks
    torch.manual_seed(42)
    a = torch.randn((rows, cols, 1, 1, m, 64)).to(torch.bfloat16)
    w = torch.randn((rows, cols, 64, 32 * g)).to(torch.bfloat16)
    tt_a = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tt_w = create_ttnn_input_tensor(w, mesh_device, dtype=WEIGHT_DTYPE, layout=ttnn.TILE_LAYOUT)
    with expect_error(ValueError, r"(?i)scatter"):
        matmul_reduce_scatter(tt_a, tt_w, cluster_axis=CLUSTER_AXIS, scatter_dim=-2, topology=topology, num_links=2)


@pytest.mark.parametrize("topology", [Topology.Linear])
@pytest.mark.parametrize("cluster_axis", [CLUSTER_AXIS])
def test_ring_on_non_wrapping_fabric(topology, cluster_axis, mesh_device, expect_error):
    """The mesh is open under plain FABRIC_2D (no wrap on cluster_axis): asking for a Ring is a caller error."""
    rows, cols = tuple(mesh_device.shape)
    g = (rows, cols)[CLUSTER_AXIS]
    if g < 3:
        pytest.skip("a 2-device group has no distinct ring")
    torch.manual_seed(42)
    a = torch.randn((rows, cols, 1, 1, 32 * g, 64)).to(torch.bfloat16)
    w = torch.randn((rows, cols, 64, 32 * g)).to(torch.bfloat16)
    tt_a = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tt_w = create_ttnn_input_tensor(w, mesh_device, dtype=WEIGHT_DTYPE, layout=ttnn.TILE_LAYOUT)
    with expect_error(ValueError, r"(?i)ring"):
        matmul_reduce_scatter(
            tt_a, tt_w, cluster_axis=CLUSTER_AXIS, scatter_dim=-2, topology=Topology.Ring, num_links=2
        )
