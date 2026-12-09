# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_mm: native C++ op versus the frozen generic_op route."""

import json
import os

import pytest
import torch
import ttnn  # noqa: F401
import intree_host_comparison as hc
import aten_mm_generic  # frozen generic route, provided by the driver
from ttnn.operations import aten_mm as op_pkg

from tests.ttnn.unit_tests.operations.aten_mm.pre_migration.aten_mm_cases import (
    Case,
    check_result,
    make_operands,
    upload,
)

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

CASES = [
    # the smallest supported input: one tile, the host path dominates (test_acceptance.py::test_branch[bf16_one_tile])
    pytest.param(Case("tiny", (32, 32), (32, 32)), id="tiny"),
    # optional arguments set: bias and a HiFi2 compute config on the split-K decode projection
    pytest.param(
        Case("decode_tb_bias_hifi2", (1, 1024), (1024, 1024), tb=True, bias="n", fidelity="HiFi2"),
        id="decode_tb_bias_hifi2",
    ),
    # the golden prefill projection on the 1-D map (test_branch[bf16_prefill_1d])
    pytest.param(Case("prefill", (128, 1024), (1024, 3072)), id="prefill"),
    # large enough that device time matters: the 2-D map with a bias (test_branch[bf16_2d_resident_tb_bias])
    pytest.param(Case("sdxl_proj_tb_bias", (4096, 640), (640, 640), tb=True, bias="n"), id="sdxl_proj_tb_bias"),
]


@pytest.mark.parametrize("case", CASES)
def test_host_perf(device, case, request):
    torch.manual_seed(0)
    ops = make_operands(case)
    expected = ops.expected()

    def make_input():
        # fresh device tensors from the same torch tensors for every bound call
        call = upload(case, ops, device)
        return call.args, call.kwargs

    def validate(out):
        check_result(out, case, expected)

    def route(name, op):
        return hc.RouteAdapter(name, lambda case_, phase, block: hc.BoundCall(op, validate, *make_input()))

    native = lambda *a, **k: op_pkg.aten_mm(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_mm_generic.aten_mm), route("native", native), hc.BenchmarkRuntime.from_ttnn(device)
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
