# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_pool: native C++ op versus the frozen generic_op route."""
import json
import os

import aten_pool_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from ttnn.operations import aten_pool as op_pkg

from tests.ttnn.unit_tests.operations.aten_pool.pre_migration.pool_reference import (
    Case,
    check_result,
    make_x,
    to_device,
)

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG

# Cases of test_acceptance.py / the golden cut: the smallest supported call (one output tile on one core), one where
# device time matters (ResNet-50's stem max pool), the global average pool (another regime), and one with the
# optional arguments set (indices, ceil_mode, x and outputs in L1). aten_pool takes interleaved tensors only.
CASES = [
    pytest.param((1, 1, 64, 64), DRAM, {"mode": "max", "kernel_size": [2, 2]}, id="one_tile_max"),
    pytest.param(
        (1, 64, 112, 112),
        DRAM,
        {"mode": "max", "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]},
        id="resnet50_stem_max",
    ),
    pytest.param((1, 2048, 7, 7), DRAM, {"mode": "adaptive_avg", "output_size": [1, 1]}, id="global_avg"),
    pytest.param(
        (1, 8, 30, 30),
        L1,
        {
            "mode": "max",
            "kernel_size": [3, 3],
            "stride": [2, 2],
            "padding": [1, 1],
            "ceil_mode": True,
            "return_indices": True,
            "memory_config": L1,
        },
        id="options_set",
    ),
]


@pytest.mark.parametrize(("shape", "mem", "kwargs"), CASES)
def test_host_perf(device, shape, mem, kwargs, request):
    ref_case = Case(request.node.callspec.id, shape, ttnn.bfloat16, kwargs, x_memory_config=mem)
    x = make_x(shape, ttnn.bfloat16, seed=0)

    def make_input():
        return to_device(x, device, ttnn.bfloat16, mem)

    def validate(out):
        check_result(out, x, ref_case, memory_config=kwargs.get("memory_config"))

    def route(name, op):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(op, validate, (make_input(),), dict(kwargs))
        )

    native = lambda *a, **k: op_pkg.aten_pool(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_pool_generic.aten_pool), route("native", native), hc.BenchmarkRuntime.from_ttnn(device)
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
