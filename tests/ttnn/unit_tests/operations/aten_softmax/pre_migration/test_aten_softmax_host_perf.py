# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_softmax: native C++ op versus the frozen generic_op route."""

import json
import os

import aten_softmax_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from aten_softmax_pm_helpers import BF16, DRAM, F32, L1, build_input, check_output, to_device

from ttnn.operations import aten_softmax as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# (shape, dim, dtype, input memory config, kwargs), each a case of the acceptance suite
CASES = [
    # the smallest golden input: decode over 46 cached tokens (test_golden_cut inputs_smallest)
    pytest.param((1, 16, 1, 46), -1, BF16, DRAM, {}, id="decode_1x16x1x46_bf16"),
    # the static-cache prefill, where device time matters (test_golden_cut loose-1x16x128x1024-safe-f32)
    pytest.param((1, 16, 128, 1024), -1, F32, DRAM, {"mode": "safe_softmax"}, id="prefill_1x16x128x1024_safe_f32"),
    # optional arguments set: log_softmax, input and output in L1 (test_acceptance l1_in_l1_out)
    pytest.param((1, 16, 128, 128), -1, F32, L1, {"mode": "log_softmax", "memory_config": L1}, id="log_l1_in_out_f32"),
    # a long row split over core groups (test_golden_cut loose-1x151936-softmax-f32)
    pytest.param((1, 151936), -1, F32, DRAM, {}, id="vocab_1x151936_f32"),
]


@pytest.mark.parametrize(("shape", "dim", "dtype", "mem", "kwargs"), CASES)
def test_host_perf(device, shape, dim, dtype, mem, kwargs, request):
    mode = kwargs.get("mode", "softmax")
    x = build_input(shape, dtype, dim, mode, seed=0)

    def make_input():
        return to_device(x, device, dtype, mem)

    def validate(out):
        check_output(out, x, dim, mode, dtype, memory_config=kwargs.get("memory_config"))

    def route(name, op):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(op, validate, (make_input(), dim), dict(kwargs))
        )

    native = lambda *a, **k: op_pkg.aten_softmax(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_softmax_generic.aten_softmax),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
