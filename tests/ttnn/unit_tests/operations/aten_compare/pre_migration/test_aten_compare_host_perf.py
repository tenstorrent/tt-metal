# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_compare: native C++ op versus the frozen generic_op route."""
import json
import os

import aten_compare_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from ttnn.operations import aten_compare as op_pkg

from tests.ttnn.unit_tests.operations.aten_compare.pre_migration.compare_support import (
    T,
    check_output,
    device_operands,
    make_operands,
    reference,
)

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# Cases from test_acceptance.py / test_golden_cut.py: (a spec, op, b spec or Python number, kwargs, seed).
CASES = [
    # the smallest supported input: one tile, one core (test_acceptance one_tile_bf16_eq)
    pytest.param(T((32, 32)), "eq", T((32, 32)), {}, 1, id="one_tile_bf16_eq"),
    # large enough that device time matters: the top-k warper, 4748 output tiles, row-0 regime (golden cut)
    pytest.param(T((1, 151936), "f32"), "lt", T((1, 1), "f32", value=0.5), {}, 2, id="topk_warper_f32_lt"),
    # broadcast outer output: the causal mask at prefill, int32 row x col (golden cut)
    pytest.param(
        T((1, 1, 1, 1024), "i32", "arange"),
        "le",
        T((1, 1, 128, 1), "i32", "arange"),
        {},
        3,
        id="causal_mask_i32_le",
    ),
    # the optional arguments set: a Python number b and an L1 output memory config (384 tiles)
    pytest.param(T((1, 128, 3072)), "gt", 0.0, {"memory_config": ttnn.L1_MEMORY_CONFIG}, 4, id="number_l1_out_bf16_gt"),
]


@pytest.mark.parametrize(("a_spec", "op", "b_spec", "kwargs", "seed"), CASES)
def test_host_perf(device, a_spec, op, b_spec, kwargs, seed, request):
    a, b = make_operands(a_spec, b_spec, seed)
    expected = reference(a, b, op)
    call_kwargs = {"op": op, **kwargs}

    def make_input():
        return device_operands(a, b, op, device)

    def validate(out):
        check_output(out, expected, memory_config=kwargs.get("memory_config"), a=a, b=b, op=op)

    def route(name, fn):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(fn, validate, make_input(), dict(call_kwargs))
        )

    native = lambda *x, **k: op_pkg.aten_compare(*x, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_compare_generic.aten_compare),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
