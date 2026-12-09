# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_unary: native C++ op versus the frozen generic_op route."""

import importlib
import json
import os

import aten_unary_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn

from tests.ttnn.unit_tests.operations.aten_unary.pre_migration import aten_unary_checks as chk

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# From the acceptance suite: the smallest call (one tile), Qwen3's MLP gate (384 tiles, the golden cut's largest shape
# in elements) and q_norm's float32 pow(2) (512 non_aligned tiles) with the optional memory_config set (an L1 output).
CASES = [
    pytest.param((32, 32), "relu", ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}, id="one_tile-bf16-relu"),
    pytest.param((1, 128, 3072), "silu", ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}, id="mlp_gate-bf16-silu"),
    pytest.param(
        (1, 128, 16, 128),
        "square",
        ttnn.float32,
        ttnn.DRAM_MEMORY_CONFIG,
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        id="q_norm_l1_out-f32-square",
    ),
]


@pytest.mark.parametrize(("shape", "op", "dtype", "mem", "kwargs"), CASES)
def test_host_perf(device, shape, op, dtype, mem, kwargs, request):
    x = chk.make_x(shape, op, dtype)
    call_kwargs = {"op": op, **kwargs}

    def make_input():
        return chk.upload(x, device, dtype, mem)

    def validate(out):
        chk.check(out, x, op=op, dtype=dtype, memory_config=kwargs.get("memory_config"))

    def route(name, fn):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(fn, validate, (make_input(),), dict(call_kwargs))
        )

    op_pkg = importlib.import_module("ttnn.operations.aten_unary")
    native = lambda *a, **k: op_pkg.aten_unary(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_unary_generic.aten_unary), route("native", native), hc.BenchmarkRuntime.from_ttnn(device)
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
