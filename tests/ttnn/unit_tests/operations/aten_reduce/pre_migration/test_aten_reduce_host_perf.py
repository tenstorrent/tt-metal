# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_reduce: native C++ op versus the frozen generic_op route."""
import json
import os

import aten_reduce_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn

from tests.ttnn.unit_tests.operations.aten_reduce.pre_migration.reduce_cases import Case, check, upload
from ttnn.operations import aten_reduce as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

CASES = [
    # the smallest: one tile row of 2 tiles on one core (acceptance lastdim_sum_min_one_tile_row)
    pytest.param(Case((32, 64), (-1,), "sum", "float32", True), None, id="small_sum"),
    # large enough that device time matters: the golden big sum, 384 tiles, W split (golden)
    pytest.param(Case((1, 128, 3072), (-1,), "sum", "float32", True, "randn"), None, id="big_sum"),
    # optional arguments set: two outputs in L1 (acceptance test_memory_configs)
    pytest.param(Case((2, 50, 70), (1,), "max", "float32", False, "ties"), ttnn.L1_MEMORY_CONFIG, id="max_pair_l1"),
    # src set: a uint8 x in its int32 holder, a uint8 result (golden)
    pytest.param(Case((8, 1000), (-1,), "all", "uint8", True, "nonzero"), None, id="uint8_all"),
]


@pytest.mark.parametrize(("case", "mem"), CASES)
def test_host_perf(device, case, mem, request):
    x = case.make_x(0)
    kwargs = case.kwargs() if mem is None else case.kwargs(memory_config=mem)

    def make_input():
        return upload(x, device, case)

    def validate(out):
        check(out, x, case, memory_config=mem)

    def route(name, op):
        return hc.RouteAdapter(
            name, lambda c, phase, block: hc.BoundCall(op, validate, (make_input(), case.dims_arg), dict(kwargs))
        )

    native = lambda *a, **k: op_pkg.aten_reduce(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_reduce_generic.aten_reduce),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
