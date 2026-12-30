# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of matmul_reduce_scatter: native C++ op versus the frozen generic_op route.

A multi-device op: each case opens the mesh its acceptance case runs on (conftest.py: ``mrs_line_mesh`` for Linear,
``mrs_ring_mesh`` for Ring). Cases are taken from test_acceptance.py.
"""

import json
import os

import pytest
import ttnn
import intree_host_comparison as hc
import matmul_reduce_scatter_generic  # frozen generic route, provided by the driver
from ttnn.operations import matmul_reduce_scatter as op_pkg

import tests.ttnn.unit_tests.operations.matmul_reduce_scatter.pre_migration.mrs_pre_migration_helpers as h

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

CASES = [
    # smallest representative call: test_acceptance.py LINE_CASES rows_bf16_dram
    pytest.param("mrs_line_mesh", (1, 1, 256, 512), (512, 1024), -2, {}, id="rows_small_line"),
    # device time matters: LINE_CASES mlp_down_rows (deep K, HiFi4)
    pytest.param(
        "mrs_line_mesh",
        (1, 1, 640, 4096),
        (4096, 4096),
        -2,
        {"compute_kernel_config": "hifi4"},
        id="mlp_down_line",
    ),
    # optional arguments set: LINE_CASES split_rows_l1_dram (two outputs, L1 + DRAM)
    pytest.param(
        "mrs_line_mesh",
        (1, 1, 256, 512),
        (512, 1280),
        -2,
        {"split_width": 1024, "memory_config": "l1", "split_memory_config": "dram"},
        id="split_line",
    ),
    # Ring: RING_CASES strip_q_a_proj_cols (the low-latency strip design)
    pytest.param("mrs_ring_mesh", (1, 1, 640, 1792), (1792, 1536), -1, {}, id="ring_strip"),
]

_VALUES = {
    "hifi4": lambda: ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
    "l1": lambda: ttnn.L1_MEMORY_CONFIG,
    "dram": lambda: ttnn.DRAM_MEMORY_CONFIG,
}


@pytest.mark.parametrize(("mesh_fixture", "a_shape", "w_shape", "scatter_dim", "options"), CASES)
def test_host_perf(mesh_fixture, a_shape, w_shape, scatter_dim, options, request):
    device = request.getfixturevalue(mesh_fixture)
    topology = ttnn.Topology.Ring if mesh_fixture == "mrs_ring_mesh" else ttnn.Topology.Linear
    case = h.Case(device, a_shape, w_shape, dtype=ttnn.bfloat16, scatter_dim=scatter_dim, seed=0)
    extra = {k: (_VALUES[v]() if isinstance(v, str) and v in _VALUES else v) for k, v in options.items()}
    kwargs = {
        "cluster_axis": h.CLUSTER_AXIS,
        "scatter_dim": scatter_dim,
        "topology": topology,
        "num_links": h.NUM_LINKS,
        **extra,
    }

    def make_input():
        return case.device_inputs()

    def validate(out):
        case.check(
            out,
            buffer_type=h.buffer_type_of(kwargs.get("memory_config")),
            split_width=kwargs.get("split_width"),
            split_buffer_type=(
                h.buffer_type_of(kwargs["split_memory_config"])
                if kwargs.get("split_memory_config") is not None
                else None
            ),
        )

    def route(name, op):
        return hc.RouteAdapter(name, lambda case_, phase, block: hc.BoundCall(op, validate, make_input(), dict(kwargs)))

    native = lambda *a, **k: op_pkg.matmul_reduce_scatter(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", matmul_reduce_scatter_generic.matmul_reduce_scatter),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
