# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance tests for native matmul_reduce_scatter: cache, refusals, trace, L1 output, boundaries."""

from __future__ import annotations

import pytest
import torch
import ttnn

from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, group_size, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import (
    check_output,
    output_shape,
    pytorch_matmul_reduce_scatter,
)
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter


@pytest.fixture(scope="module", name="_fabric_mesh_cache")
def _module_fabric_mesh_cache():
    cache = mesh_fixtures.FabricMeshCache()
    yield cache
    cache.close()


def _ring_fabric_cfg(*_args, **_kwargs):
    return ttnn.FabricConfig.FABRIC_2D_TORUS_XY


@pytest.fixture
def mesh_1x4(_fabric_mesh_cache):
    return _fabric_mesh_cache.get(
        ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        mesh_shape=(1, 4),
        trace_region_size=16 << 20,
    )


def _stacked_randn(mesh, shape, seed, scale=1.0):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh.shape)
    return (torch.randn((rows, cols, *shape), dtype=torch.float32) * scale).to(torch.bfloat16)


def _make_pair(mesh, a_shape, w_shape, *, dtype=ttnn.bfloat16, weight_dtype=ttnn.bfloat8_b, seed=0):
    a = quantize_like_device(_stacked_randn(mesh, a_shape, seed), dtype)
    w = quantize_like_device(_stacked_randn(mesh, w_shape, seed + 1, scale=w_shape[0] ** -0.5), weight_dtype)
    ta = create_ttnn_input_tensor(a, mesh, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT)
    return a, w, ta, tw


@pytest.mark.parametrize(
    "topology,scatter_dim,a_shape,w_shape",
    [
        pytest.param(ttnn.Topology.Ring, -1, (1, 1, 640, 2048), (2048, 7168), id="ring_cols"),
        pytest.param(ttnn.Topology.Ring, -2, (1, 1, 640, 1536), (1536, 2048), id="ring_rows_packed"),
        pytest.param(ttnn.Topology.Linear, -1, (1, 1, 640, 3072), (3072, 7168), id="line_cols"),
        pytest.param(ttnn.Topology.Linear, -2, (1, 1, 256, 512), (512, 512), id="line_rows"),
    ],
)
def test_cache_hit_and_fresh_addresses(mesh_1x4, topology, scatter_dim, a_shape, w_shape):
    """Cold miss -> same-address hit -> changed-address hit with distinct data -> A -> B -> A hit."""
    mesh = mesh_1x4
    g = group_size(1, tuple(mesh.shape))
    mesh.clear_program_cache()
    mesh.enable_program_cache()

    a1, w1, ta1, tw1 = _make_pair(mesh, a_shape, w_shape, seed=10)
    exp1 = pytorch_matmul_reduce_scatter(a1, w1, 1, scatter_dim)
    out1 = matmul_reduce_scatter(ta1, tw1, cluster_axis=1, scatter_dim=scatter_dim, topology=topology, num_links=2)
    check_output(
        out1,
        exp1,
        shape=output_shape(a_shape, w_shape, scatter_dim, g),
        dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        expected_layout=ttnn.TILE_LAYOUT,
    )
    entries = mesh.num_program_cache_entries()
    assert entries > 0

    # Same addresses: cache hit
    out1b = matmul_reduce_scatter(ta1, tw1, cluster_axis=1, scatter_dim=scatter_dim, topology=topology, num_links=2)
    assert mesh.num_program_cache_entries() == entries
    check_output(
        out1b,
        exp1,
        shape=output_shape(a_shape, w_shape, scatter_dim, g),
        dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        expected_layout=ttnn.TILE_LAYOUT,
    )

    # Fresh input buffers with different values (keep ta1/tw1 alive so addresses must differ): cache hit
    a2, w2, ta2, tw2 = _make_pair(mesh, a_shape, w_shape, seed=99)
    assert ta2.buffer_address() != ta1.buffer_address()
    assert tw2.buffer_address() != tw1.buffer_address()
    exp2 = pytorch_matmul_reduce_scatter(a2, w2, 1, scatter_dim)
    out2 = matmul_reduce_scatter(ta2, tw2, cluster_axis=1, scatter_dim=scatter_dim, topology=topology, num_links=2)
    assert mesh.num_program_cache_entries() == entries, "fresh input addresses must hit the program cache"
    check_output(
        out2,
        exp2,
        shape=output_shape(a_shape, w_shape, scatter_dim, g),
        dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        expected_layout=ttnn.TILE_LAYOUT,
    )


@pytest.mark.parametrize(
    "topology",
    [pytest.param(ttnn.Topology.Ring, id="ring"), pytest.param(ttnn.Topology.Linear, id="linear")],
)
def test_trace_replay_changing_inputs(mesh_1x4, topology):
    """Capture public call in trace, replay twice with updated input data, verify changing outputs."""
    mesh = mesh_1x4
    a_shape, w_shape = (1, 1, 256, 512), (512, 512)
    g = group_size(1, tuple(mesh.shape))
    a1, w1, ta, tw = _make_pair(mesh, a_shape, w_shape, seed=5)
    out_buf = ttnn.allocate_tensor_on_device(
        ttnn.Shape(output_shape(a_shape, w_shape, -1, g)),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    # Warm up before trace capture (creates persistent per-mesh resources + compiles program)
    matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-1, topology=topology, num_links=2, output_tensor=out_buf)
    ttnn.synchronize_device(mesh)

    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        try:
            traced_out = matmul_reduce_scatter(
                ta, tw, cluster_axis=1, scatter_dim=-1, topology=topology, num_links=2, output_tensor=out_buf
            )
        finally:
            ttnn.end_trace_capture(mesh, tid, cq_id=0)

        for seed in (101, 202):
            a_new = quantize_like_device(_stacked_randn(mesh, a_shape, seed), ttnn.bfloat16)
            w_new = quantize_like_device(
                _stacked_randn(mesh, w_shape, seed + 1, scale=w_shape[0] ** -0.5), ttnn.bfloat8_b
            )
            exp = pytorch_matmul_reduce_scatter(a_new, w_new, 1, -1)
            ta_host = create_ttnn_input_tensor(a_new, mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            tw_host = create_ttnn_input_tensor(w_new, mesh, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.copy(ta_host, ta)
            ttnn.copy(tw_host, tw)
            ttnn.synchronize_device(mesh)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            check_output(
                traced_out,
                exp,
                shape=output_shape(a_shape, w_shape, -1, g),
                dtype=ttnn.bfloat16,
                weight_dtype=ttnn.bfloat8_b,
                expected_layout=ttnn.TILE_LAYOUT,
            )
            ttnn.deallocate(ta_host)
            ttnn.deallocate(tw_host)
    finally:
        ttnn.release_trace(mesh, tid)


def test_refusals_and_support_contract(mesh_1x4, expect_error):
    """Verify ValueError caller refusals and UnsupportedAxisValue support refusals."""
    mesh = mesh_1x4
    _, _, ta, tw = _make_pair(
        mesh, (1, 1, 256, 256), (256, 512), dtype=ttnn.bfloat16, weight_dtype=ttnn.bfloat16, seed=7
    )

    # Caller errors -> ValueError
    with expect_error(ValueError, ""):
        matmul_reduce_scatter(ta, tw, cluster_axis=2)
    with expect_error(ValueError, ""):
        matmul_reduce_scatter(ta, tw, cluster_axis=0)  # G=1 on 1x4 mesh
    with expect_error(ValueError, ""):
        matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=0)
    with expect_error(ValueError, ""):
        matmul_reduce_scatter(ta, tw, cluster_axis=1, num_links=64)
    with expect_error(ValueError, ""):
        matmul_reduce_scatter(ta, tw, cluster_axis=1, num_links=0)
    ta_l1 = ttnn.to_memory_config(ta, ttnn.L1_MEMORY_CONFIG)
    with expect_error(ValueError, ""):
        matmul_reduce_scatter(ta_l1, tw, cluster_axis=1)
    ttnn.deallocate(ta_l1)

    # Support gate -> UnsupportedAxisValue (subclass of NotImplementedError)
    ta_f32 = create_ttnn_input_tensor(
        _stacked_randn(mesh, (1, 1, 256, 256), 11), mesh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT
    )
    with expect_error(UnsupportedAxisValue, ""):
        matmul_reduce_scatter(ta_f32, tw, cluster_axis=1)
    ttnn.deallocate(ta_f32)

    tw_f32 = create_ttnn_input_tensor(
        _stacked_randn(mesh, (256, 512), 12), mesh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT
    )
    with expect_error(UnsupportedAxisValue, ""):
        matmul_reduce_scatter(ta, tw_f32, cluster_axis=1)
    ttnn.deallocate(tw_f32)

    ta_rm = create_ttnn_input_tensor(
        _stacked_randn(mesh, (1, 1, 256, 256), 13), mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
    )
    with expect_error(UnsupportedAxisValue, ""):
        matmul_reduce_scatter(ta_rm, tw, cluster_axis=1)
    ttnn.deallocate(ta_rm)


def test_l1_output_and_full_sync(mesh_1x4):
    """Exercise L1 interleaved output memory_config and dst_full_sync_en=True."""
    mesh = mesh_1x4
    a_shape, w_shape = (1, 1, 256, 512), (512, 512)
    g = group_size(1, tuple(mesh.shape))
    a, w, ta, tw = _make_pair(mesh, a_shape, w_shape, seed=31)
    exp = pytorch_matmul_reduce_scatter(a, w, 1, -1)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        dst_full_sync_en=True,
    )
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=cfg,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    check_output(
        out,
        exp,
        shape=output_shape(a_shape, w_shape, -1, g),
        dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        expected_layout=ttnn.TILE_LAYOUT,
    )
