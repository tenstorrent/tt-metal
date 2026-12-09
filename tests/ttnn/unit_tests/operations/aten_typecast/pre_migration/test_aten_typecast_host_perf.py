# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_typecast: native C++ op versus the frozen generic_op route."""

import json
import os

import aten_typecast_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from ttnn.operations import aten_typecast as op_pkg

from tests.ttnn.unit_tests.operations.aten_typecast.pre_migration.aten_typecast_cases import (
    assert_converted,
    make_input,
    to_device,
)

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# Taken from the acceptance suite: the golden suite's smallest input (one element, one tile, one core); a decode-sized
# call with the optional output placement set (memory_config=L1); and the golden suite's largest input, a prefill cast
# of 384 tiles whose device time matters.
CASES = [
    pytest.param((1,), "int64", "float32", None, id="smallest_rank1_int64_f32"),
    pytest.param((1, 1, 16, 128), "bfloat16", "float32", ttnn.L1_MEMORY_CONFIG, id="decode_heads_bf16_f32_l1_out"),
    pytest.param((1, 128, 3072), "bfloat16", "float32", None, id="prefill_1x128x3072_bf16_f32"),
]


@pytest.mark.parametrize(("shape", "src", "dst", "memory_config"), CASES)
def test_host_perf(device, shape, src, dst, memory_config, request):
    x = make_input(shape, src, dst, seed=0)
    kwargs = {"src": src, "dst": dst}
    if memory_config is not None:
        kwargs["memory_config"] = memory_config

    def make_input_tensor():
        return to_device(x, src, device)

    def validate(out):
        assert_converted(out, x, dst, memory_config)

    def route(name, op):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(op, validate, (make_input_tensor(),), dict(kwargs))
        )

    native = lambda *a, **k: op_pkg.aten_typecast(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_typecast_generic.aten_typecast),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
