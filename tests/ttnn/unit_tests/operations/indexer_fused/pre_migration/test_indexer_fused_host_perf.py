# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of indexer_fused: native C++ op versus the frozen generic_op route."""

import json
import os

import indexer_fused_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from ttnn.operations import indexer_fused as op_pkg

from tests.ttnn.unit_tests.operations.indexer_fused.pre_migration.helpers import (
    GLM,
    K31,
    RING_1X4,
    RING_4X1,
    check_fresh,
    fresh_device_args,
    inputs_of,
    make_case,
)

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# Cases of the acceptance suite's test_branch: the smallest supported input on the system mesh, the production chunk
# on the 4-device ring (device time matters), and the RoPE + Hadamard variant (the optional rope_tensors / rotation
# pair set) with bfloat16 weights on the 4 x 1 ring along sp_axis 1.
CASES = [
    pytest.param(None, inputs_of(128, K31), {}, id="k31_128_system_linear_l1"),
    pytest.param(
        RING_1X4, inputs_of(640, K31), dict(topology=ttnn.Topology.Ring, num_links=2), id="k31_640_1x4_ring_l2"
    ),
    pytest.param(
        RING_4X1,
        inputs_of(640, GLM),
        dict(sp_axis=1, num_links=2, variant="rope_hadamard"),
        id="glm_640_4x1_linear_l2_rope",
    ),
]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(("mesh_shape", "inputs", "axes"), CASES)
def test_host_perf(indexer_mesh, mesh_shape, inputs, axes, request):
    case = make_case(indexer_mesh, inputs, None, **axes)
    cache_before = case.read_cache()

    def route(name, op):
        def bind(_case, _phase, _block):
            # Every bound call gets new device tensors (and a new cache holding the same initial rows), built from
            # the case's host data: each cache hit runs on new buffers.
            args, kwargs, cache = fresh_device_args(case)
            return hc.BoundCall(op, lambda out: check_fresh(case, out, cache, cache_before), tuple(args), kwargs)

        return hc.RouteAdapter(name, bind)

    native = lambda *a, **k: op_pkg.indexer_fused(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", indexer_fused_generic.indexer_fused),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(indexer_mesh),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
