# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host performance benchmarks for native matmul_reduce_scatter (intree_host_comparison)."""

from __future__ import annotations

import importlib

import intree_host_comparison as hc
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


@pytest.fixture(scope="module", name="_fabric_mesh_cache")
def _module_fabric_mesh_cache():
    cache = mesh_fixtures.FabricMeshCache()
    yield cache
    cache.close()


@pytest.fixture
def mesh_1x4(_fabric_mesh_cache):
    return _fabric_mesh_cache.get(
        ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        mesh_shape=(1, 4),
        trace_region_size=16 << 20,
    )


CASES = {
    "ring_perf_focus": dict(
        a_shape=(1, 1, 640, 2048),
        w_shape=(2048, 7168),
        dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
    ),
    "line_kimi_o_proj": dict(
        a_shape=(1, 1, 640, 3072),
        w_shape=(3072, 7168),
        dtype=ttnn.bfloat8_b,
        weight_dtype=ttnn.bfloat8_b,
        scatter_dim=-1,
        topology=ttnn.Topology.Linear,
        num_links=2,
    ),
}


@pytest.mark.parametrize(
    "case_id",
    [
        pytest.param("ring_perf_focus", id="ring_perf_focus"),
        pytest.param("line_kimi_o_proj", id="line_kimi_o_proj"),
    ],
)
def test_host_perf(mesh_1x4, case_id):
    operation = getattr(importlib.import_module("ttnn.operations.matmul_reduce_scatter"), "matmul_reduce_scatter")
    cfg = CASES[case_id]
    rows, cols = tuple(mesh_1x4.shape)
    g = group_size(1, (rows, cols))
    a_shape, w_shape = cfg["a_shape"], cfg["w_shape"]
    out_shape = output_shape(a_shape, w_shape, cfg["scatter_dim"], g)

    # Precompute host reference tensors once (avoiding repeated 1-thread CPU matmul inside bind).
    host_data = {}
    for key, seed in (("primary", 42), ("alt", 99)):
        torch.manual_seed(seed)
        a = quantize_like_device(
            torch.randn((rows, cols, *a_shape), dtype=torch.float32).to(torch.bfloat16), cfg["dtype"]
        )
        w = quantize_like_device(
            (torch.randn((rows, cols, *w_shape), dtype=torch.float32) * (w_shape[0] ** -0.5)).to(torch.bfloat16),
            cfg["weight_dtype"],
        )
        expected = pytorch_matmul_reduce_scatter(a, w, 1, cfg["scatter_dim"])
        host_data[key] = (a, w, expected)

    def bind(case, phase, block):
        a, w, expected = host_data["alt" if phase == "address" else "primary"]
        ta = create_ttnn_input_tensor(a, mesh_1x4, dtype=cfg["dtype"], layout=ttnn.TILE_LAYOUT)
        tw = create_ttnn_input_tensor(w, mesh_1x4, dtype=cfg["weight_dtype"], layout=ttnn.TILE_LAYOUT)
        kwargs = {
            "cluster_axis": 1,
            "scatter_dim": cfg["scatter_dim"],
            "topology": cfg["topology"],
            "num_links": cfg["num_links"],
        }
        if phase == "held":
            kwargs["output_tensor"] = ttnn.allocate_tensor_on_device(
                ttnn.Shape(out_shape),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                mesh_1x4,
                ttnn.DRAM_MEMORY_CONFIG,
            )

        def validate(out):
            check_output(
                out,
                expected,
                shape=out_shape,
                dtype=ttnn.bfloat16,
                weight_dtype=cfg["weight_dtype"],
                expected_layout=ttnn.TILE_LAYOUT,
            )

        return hc.BoundCall(operation, validate, (ta, tw), kwargs)

    adapter = hc.RouteAdapter("native", bind)
    bench = hc.NativeBenchmark(adapter, hc.BenchmarkRuntime.from_ttnn(mesh_1x4))
    result = bench.run(case_id, case_id)
    result.write_json(hc.evidence_path(case_id))
