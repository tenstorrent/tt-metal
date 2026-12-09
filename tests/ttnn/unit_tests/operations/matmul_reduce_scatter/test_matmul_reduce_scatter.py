# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Acceptance test for matmul_reduce_scatter (fused matmul + reduce-scatter SUM over one mesh axis).

IMMUTABLE SPEC: the implementer must not modify this file.

This is a multi-device op, so the single-device `device` fixture does not apply. The mesh is opened through the
same fused-CCL fixtures the golden suite uses (eval/golden_tests/_ccl/mesh_fixtures.py): the system mesh, opened
with the fabric config each test's (topology, cluster_axis) needs and the production router payload, cached across
tests. The `use_module_device` marker the directory conftest applies only affects the root `device` fixture, which
is not used here.

Every check compares against a pure-torch reference (fp32 partial products, summed over the group, scattered by
group position). It is gated on PCC and relative RMS with the golden suite's limits
(eval/golden_tests/matmul_reduce_scatter/helpers.TOLERANCES, keyed by weight dtype).
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, group_size, quantize_like_device
from eval.golden_tests._ccl.topology import system_mesh_shape, topology_feasible
from eval.golden_tests._ccl.topology import per_axis_fabric_config as fabric_config_for
from eval.golden_tests.matmul_reduce_scatter.helpers import (
    check_output,
    output_shape,
    pytorch_matmul_reduce_scatter,
    scatter_feasible,
)
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

# The fabric mesh fixtures (the module-level fixtures shadow the root ones for this file only).
_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)

LINE, RING = ttnn.Topology.Linear, ttnn.Topology.Ring


def _skip_if_infeasible(a_shape, w_shape, cluster_axis, scatter_dim, topology):
    why = topology_feasible(topology, cluster_axis)
    if why is None:
        why = scatter_feasible(a_shape, w_shape, cluster_axis, scatter_dim)
    if why is not None:
        pytest.skip(why)


def _stacked_randn(mesh_device, shape, seed, scale=1.0):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    return (torch.randn((rows, cols, *shape), dtype=torch.float32) * scale).to(torch.bfloat16)


def _run_and_check(
    mesh_device,
    a_shape,
    w_shape,
    *,
    cluster_axis,
    scatter_dim,
    topology=LINE,
    num_links=1,
    weight_dtype=ttnn.bfloat16,
    dtype=ttnn.bfloat16,
    compute_kernel_config=None,
    seed=42,
):
    a = _stacked_randn(mesh_device, a_shape, seed)
    # 1/sqrt(K) keeps each partial (and the group sum) at unit scale.
    w = _stacked_randn(mesh_device, w_shape, seed + 1, scale=w_shape[0] ** -0.5)
    w = quantize_like_device(w, weight_dtype)
    a = quantize_like_device(a, dtype)  # bfloat8_b activations: score the op, not the input format
    expected = pytorch_matmul_reduce_scatter(a, w, cluster_axis, scatter_dim)

    ta = create_ttnn_input_tensor(a, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT)
    kwargs = {}
    if compute_kernel_config is not None:
        kwargs["compute_kernel_config"] = compute_kernel_config
    out = matmul_reduce_scatter(
        ta, tw, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology, num_links=num_links, **kwargs
    )
    g = group_size(cluster_axis, tuple(mesh_device.shape))
    assert out.dtype == ttnn.bfloat16, f"output must be bfloat16, got {out.dtype}"
    assert out.layout == ttnn.TILE_LAYOUT
    check_output(
        out,
        expected,
        shape=output_shape(a_shape, w_shape, scatter_dim, g),
        dtype=ttnn.bfloat16,
        weight_dtype=weight_dtype,
        expected_layout=ttnn.TILE_LAYOUT,
    )
    return out


# Per-device (A, W) shapes. Every M and N is a multiple of 32*8, so both scatter dims split for G <= 8, except where
# scatter_feasible prunes.
SHAPES = [
    pytest.param((1, 1, 256, 32), (32, 256), id="single_k_tile"),  # Kt = 1, smallest blocks
    pytest.param((1, 1, 256, 512), (512, 512), id="multi_tile"),
    pytest.param((1, 1, 512, 1024), (1024, 2048), id="non_square"),
    pytest.param((256, 768), (768, 1024), id="rank2"),
    pytest.param((1, 512, 256), (256, 768), id="rank3"),
    pytest.param((1, 1, 640, 2048), (2048, 7168), id="perf_focus_shape"),
]


@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["w_bf16", "w_bf8b"])
@pytest.mark.parametrize("scatter_dim", [-1, -2])
@pytest.mark.parametrize("cluster_axis", [0, 1])
@pytest.mark.parametrize("topology", [LINE])
@pytest.mark.parametrize("a_shape,w_shape", SHAPES)
def test_shapes_linear(a_shape, w_shape, topology, cluster_axis, scatter_dim, weight_dtype, mesh_device):
    _skip_if_infeasible(a_shape, w_shape, cluster_axis, scatter_dim, topology)
    _run_and_check(
        mesh_device,
        a_shape,
        w_shape,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        weight_dtype=weight_dtype,
    )


@pytest.mark.parametrize("num_links", [1, 2])
@pytest.mark.parametrize("scatter_dim", [-1, -2])
@pytest.mark.parametrize("cluster_axis", [0, 1])
@pytest.mark.parametrize("topology", [LINE, RING], ids=["linear", "ring"])
def test_topology_and_links(topology, cluster_axis, scatter_dim, num_links, mesh_device):
    a_shape, w_shape = (1, 1, 512, 1024), (1024, 2048)
    _skip_if_infeasible(a_shape, w_shape, cluster_axis, scatter_dim, topology)
    _run_and_check(
        mesh_device,
        a_shape,
        w_shape,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=num_links,
        weight_dtype=ttnn.bfloat8_b,
    )


@pytest.mark.parametrize("topology", [LINE])
@pytest.mark.parametrize("cluster_axis", [1])
@pytest.mark.parametrize(
    "a_shape,w_shape,scatter_dim",
    [
        # Long K: the activation cannot stay resident, so the bounded-L1 STREAM regime is exercised.
        pytest.param((1, 1, 256, 32768), (32768, 512), -1, id="stream_long_k_cols"),
        pytest.param((1, 1, 256, 32768), (32768, 512), -2, id="stream_long_k_rows"),
        # Wide N: large per-core pieces force the L1 chunk clamp (C raised past the rule's value).
        pytest.param((1, 1, 256, 256), (256, 65536), -1, id="wide_n_chunk_clamp"),
        # Resident regimes: A resident (scatter -1), W resident (scatter -2).
        pytest.param((1, 1, 640, 1024), (1024, 2048), -1, id="resident_act"),
        pytest.param((1, 1, 1024, 1024), (1024, 1024), -2, id="resident_weight"),
    ],
)
def test_regime_pinned(a_shape, w_shape, scatter_dim, topology, cluster_axis, mesh_device):
    _skip_if_infeasible(a_shape, w_shape, cluster_axis, scatter_dim, topology)
    _run_and_check(
        mesh_device,
        a_shape,
        w_shape,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        weight_dtype=ttnn.bfloat8_b,
    )


@pytest.mark.parametrize("topology", [LINE])
@pytest.mark.parametrize("cluster_axis", [1])
@pytest.mark.parametrize(
    "fidelity,fp32",
    [
        (ttnn.MathFidelity.HiFi4, True),  # maxed precision call pattern
        (ttnn.MathFidelity.HiFi2, False),  # production floor of the perf-focus / GLM cases
    ],
    ids=["hifi4_fp32", "hifi2_bf16dest"],
)
def test_compute_kernel_config(fidelity, fp32, topology, cluster_axis, mesh_device):
    a_shape, w_shape = (1, 1, 512, 2048), (2048, 1024)
    _skip_if_infeasible(a_shape, w_shape, cluster_axis, -1, topology)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=fp32)
    _run_and_check(
        mesh_device,
        a_shape,
        w_shape,
        cluster_axis=cluster_axis,
        scatter_dim=-1,
        topology=topology,
        weight_dtype=ttnn.bfloat8_b,
        compute_kernel_config=cfg,
    )


@pytest.mark.parametrize("scatter_dim", [-1, -2])
@pytest.mark.parametrize("cluster_axis", [0, 1])
@pytest.mark.parametrize("topology", [LINE])
def test_every_partial_exactly_once(topology, cluster_axis, scatter_dim, mesh_device):
    """Per-device constant inputs: device (r, c) holds A = 1 and W = d(r, c) / K with small integers d, so every
    output element is exactly the group sum of d. A dropped or doubled partial, or a block on the wrong device,
    shows as an exact mismatch."""
    a_shape, w_shape = (1, 1, 256, 256), (256, 512)
    _skip_if_infeasible(a_shape, w_shape, cluster_axis, scatter_dim, topology)
    rows, cols = tuple(mesh_device.shape)
    K = w_shape[0]
    a = torch.ones((rows, cols, *a_shape), dtype=torch.bfloat16)
    d = torch.arange(1, rows * cols + 1, dtype=torch.float32).view(rows, cols)
    w = (d.view(rows, cols, 1, 1) / K).expand(rows, cols, *w_shape).to(torch.bfloat16)
    expected = pytorch_matmul_reduce_scatter(a, w, cluster_axis, scatter_dim)

    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta, tw, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology, num_links=1
    )
    got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 1), mesh_shape=(rows, cols)))
    g = group_size(cluster_axis, (rows, cols))
    per_dev = output_shape(a_shape, w_shape, scatter_dim, g)
    got = got.reshape(rows, per_dev[0], cols, *per_dev[1:]).transpose(1, 2).reshape(rows, cols, *per_dev)
    assert torch.equal(got.to(torch.float32), expected.to(torch.float32)), "a partial was dropped, doubled or misplaced"


@pytest.mark.parametrize("topology", [LINE, RING], ids=["linear", "ring"])
@pytest.mark.parametrize("cluster_axis", [1])
def test_deterministic(topology, cluster_axis, mesh_device):
    a_shape, w_shape = (1, 1, 512, 1024), (1024, 2048)
    _skip_if_infeasible(a_shape, w_shape, cluster_axis, -1, topology)
    a = _stacked_randn(mesh_device, a_shape, 42)
    w = _stacked_randn(mesh_device, w_shape, 43, scale=w_shape[0] ** -0.5)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 1), mesh_shape=tuple(mesh_device.shape))
    outs = [
        ttnn.to_torch(
            matmul_reduce_scatter(ta, tw, cluster_axis=cluster_axis, scatter_dim=-1, topology=topology, num_links=1),
            mesh_composer=composer,
        )
        for _ in range(2)
    ]
    assert torch.equal(outs[0], outs[1]), "repeated calls must be bit-identical"


def test_invalid_requests_raise_value_error(mesh_device, expect_error):
    """Requests the cluster cannot satisfy are caller errors (ValueError), not support refusals."""
    rows, cols = tuple(mesh_device.shape)
    axis = 1 if cols >= 2 else 0
    g = (rows, cols)[axis]
    if g < 2:
        pytest.skip("no mesh axis with >= 2 devices")
    a = _stacked_randn(mesh_device, (1, 1, 32 * g, 64), 1)
    w = _stacked_randn(mesh_device, (64, 32 * g), 2)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    with expect_error(ValueError, ""):
        matmul_reduce_scatter(ta, tw, cluster_axis=axis, num_links=64)
    # M = 32*G + 32 rows do not split into G tile-aligned blocks.
    a_bad = _stacked_randn(mesh_device, (1, 1, 32 * g + 32, 64), 3)
    ta_bad = create_ttnn_input_tensor(a_bad, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    with expect_error(ValueError, ""):
        matmul_reduce_scatter(ta_bad, tw, cluster_axis=axis, scatter_dim=-2)


# Refinement 1: bfloat8_b activations x {bf16, bf8b, bf4b} weights, on a multi-K-block shape (fp32 spill path) and the
# perf-focus shape, both scatter dims. Output stays bfloat16.
@pytest.mark.parametrize(
    "dtype,weight_dtype",
    [
        (ttnn.bfloat8_b, ttnn.bfloat16),
        (ttnn.bfloat8_b, ttnn.bfloat8_b),
        (ttnn.bfloat8_b, ttnn.bfloat4_b),
        (ttnn.bfloat16, ttnn.bfloat4_b),
    ],
    ids=["a_bf8b-w_bf16", "a_bf8b-w_bf8b", "a_bf8b-w_bf4b", "a_bf16-w_bf4b"],
)
@pytest.mark.parametrize("scatter_dim", [-1, -2])
@pytest.mark.parametrize(
    "a_shape,w_shape",
    [
        pytest.param((1, 1, 512, 1024), (1024, 2048), id="non_square"),
        pytest.param((1, 1, 640, 3072), (3072, 7168), id="kimi_k3_o_proj"),
    ],
)
def test_block_float_dtypes(a_shape, w_shape, scatter_dim, dtype, weight_dtype, mesh_device):
    _skip_if_infeasible(a_shape, w_shape, 1, scatter_dim, LINE)
    _run_and_check(
        mesh_device,
        a_shape,
        w_shape,
        cluster_axis=1,
        scatter_dim=scatter_dim,
        dtype=dtype,
        weight_dtype=weight_dtype,
    )
