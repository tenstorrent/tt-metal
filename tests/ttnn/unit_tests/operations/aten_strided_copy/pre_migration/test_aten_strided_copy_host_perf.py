# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_strided_copy: native C++ op versus the frozen generic_op route."""
import json
import os

import aten_strided_copy_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn

from tests.ttnn.unit_tests.operations.aten_strided_copy.pre_migration.strided_copy_helpers import (
    VIEWS,
    assert_view_output,
    make_storage,
    reference,
    to_device,
)
from ttnn.operations import aten_strided_copy as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# (view name from the acceptance suite, dtype, kwargs)
CASES = [
    # the smallest supported input: one tile, the whole-tile copy on one core
    pytest.param("tiny_identity", ttnn.bfloat16, {}, id="tiny_identity"),
    # the largest golden loose case, 512 output tiles through the head merge row shuffle: device time matters
    pytest.param("head_merge", ttnn.bfloat16, {}, id="head_merge"),
    # the optional argument set: K^T (the transpose stage, a compute kernel) into an L1 output
    pytest.param("k_transpose", ttnn.float32, {"memory_config": ttnn.L1_MEMORY_CONFIG}, id="k_transpose_l1"),
]


@pytest.mark.parametrize(("name", "dtype", "kwargs"), CASES)
def test_host_perf(device, name, dtype, kwargs, request):
    src_shape, size, stride, offset = VIEWS[name]
    storage = make_storage(src_shape, dtype, seed=0)
    expected = reference(storage, size, stride, offset)

    def make_input():
        return to_device(storage, device, dtype)

    def validate(out):
        assert_view_output(out, expected, dtype=dtype, device=device, memory_config=kwargs.get("memory_config"))

    def route(route_name, op):
        return hc.RouteAdapter(
            route_name,
            lambda case, phase, block: hc.BoundCall(
                op, validate, (make_input(), list(size), list(stride), offset), dict(kwargs)
            ),
        )

    native = lambda *a, **k: op_pkg.aten_strided_copy(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_strided_copy_generic.aten_strided_copy),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
