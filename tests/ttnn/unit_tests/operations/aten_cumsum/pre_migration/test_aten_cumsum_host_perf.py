# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_cumsum: native C++ op versus the frozen generic_op route."""

import json
import os

import aten_cumsum_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn

from eval.golden_tests.aten_cumsum import helpers as golden
from ttnn.operations import aten_cumsum as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
_HOLDER_NAME = {ttnn.float32: "float32", ttnn.bfloat16: "bfloat16", ttnn.int32: "int32"}

# (x shape, dim, x's torch dtype, input distribution), x's memory config, the call's options. Taken from the
# acceptance suite: test_values[rows_one_tile_f32] (the smallest), the golden cut's perf-flagged top-p rows (row
# split; row-0 compaction), and test_values[x_l1_out_l1_split_bf16_prod_f32] (every option set, L1).
CASES = [
    pytest.param(((32, 32), -1, "float32", None), DRAM, {}, id="one_tile_f32"),
    pytest.param(((32, 32768), -1, "float32", "probs"), DRAM, {}, id="topp_b32_split_f32"),
    pytest.param(((1, 151936), -1, "float32", "probs"), DRAM, {}, id="qwen_row0_f32"),
    pytest.param(
        ((40, 3000), -1, "bfloat16", "alphas"),
        L1,
        {"op": "prod", "dtype": "float32", "memory_config": L1},
        id="split_bf16_prod_f32_l1",
    ),
]


@pytest.mark.parametrize(("shape", "mem", "kwargs"), CASES)
def test_host_perf(device, shape, mem, kwargs, request):
    shape, dim, src, values = shape
    op = kwargs.get("op", "sum")
    result = golden.result_dtype(src, kwargs.get("dtype"))
    x = golden.make_input(shape, dim, op, src, values=values, seed=0)
    expected = golden.pytorch_aten_cumsum(x, dim, op, result)
    call_kwargs = dict(kwargs)
    if src != _HOLDER_NAME[golden.HOLDER[src]]:
        call_kwargs["src"] = src

    def make_input():
        return golden.create_ttnn_input_tensor(
            golden.to_holder(x),
            device,
            dtype=golden.HOLDER[src],
            layout=ttnn.TILE_LAYOUT,
            pad_value=golden.poison(golden.DTYPE_CLASS[src]),
            memory_config=mem,
        )

    def validate(out):
        golden.check_cumsum(out, expected, x=x, dim=dim, op=op, result=result, expected_layout=ttnn.TILE_LAYOUT)
        want = kwargs.get("memory_config", DRAM)
        assert out.memory_config().buffer_type == want.buffer_type

    def route(name, fn):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(fn, validate, (make_input(), dim), dict(call_kwargs))
        )

    native = lambda *a, **k: op_pkg.aten_cumsum(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result_ = hc.HostComparison(
        route("generic", aten_cumsum_generic.aten_cumsum),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result_.as_dict(), indent=1, sort_keys=True))
