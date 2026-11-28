# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of a2a_wkv_b2: native C++ op versus the frozen generic_op route."""

import json
import os

import pytest
import ttnn
import intree_host_comparison as hc
import a2a_wkv_b2_generic  # frozen generic route, provided by the driver
from ttnn.operations import a2a_wkv_b2 as op_pkg

from tests.ttnn.unit_tests.operations.a2a_wkv_b2.pre_migration.a2a_pm_common import (
    CLUSTER_AXIS,
    FABRIC_CONFIG,
    MESH_SHAPE,
    NUM_LINKS,
    check_output,
    compute_config,
    host_attn,
    host_weight,
    to_mesh_per_chip,
    to_mesh_replicated,
    Case,
)

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# The op has one legal shape; the cases are the acceptance suite's defaults call and its all-keywords call.
CASES = [
    pytest.param("defaults", {}, id="defaults"),
    pytest.param(
        "all_kwargs",
        {"cluster_axis": CLUSTER_AXIS, "num_links": NUM_LINKS, "compute_kernel_config": compute_config()},
        id="all_kwargs",
    ),
]


@pytest.mark.parametrize("device_params", [{"fabric_config": FABRIC_CONFIG}], ids=["fabric"], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], ids=["ring"], indirect=True)
@pytest.mark.parametrize(("case_id", "kwargs"), CASES)
def test_host_perf(mesh_device, case_id, kwargs):
    chips = host_attn(mesh_device, 0)
    w = host_weight(0)

    def make_attn():
        return to_mesh_per_chip(
            chips, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def make_w():
        return to_mesh_replicated(
            w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    w0 = make_w()
    reference = Case(chips, w, None, w0, ttnn.to_torch(ttnn.get_device_tensors(w0)[0]))
    reference.expected(mesh_device)
    ttnn.deallocate(w0)

    def validate(out):
        check_output(out, reference, mesh_device)

    def route(name, op):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(op, validate, (make_attn(), make_w()), dict(kwargs))
        )

    native = lambda *a, **k: op_pkg.a2a_wkv_b2(*a, **k)  # noqa: E731
    result = hc.HostComparison(
        route("generic", a2a_wkv_b2_generic.a2a_wkv_b2),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(mesh_device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
