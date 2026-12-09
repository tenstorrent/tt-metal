# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_mm: native C++ op versus the frozen generic_op route."""

import json
import os

import aten_mm_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import torch
import ttnn
from eval.golden_tests.aten_mm.helpers import pytorch_aten_mm, tolerance_for
from eval.metrics import check_output

from ttnn.operations import aten_mm as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# (logical A, logical B, transpose_a, transpose_b, bias): cases of the acceptance suite.
CASES = [
    # bf16_one_tile_idle_cores: the smallest supported call, host time dominates
    pytest.param((32, 32), (32, 32), False, False, False, id="one_tile"),
    # bf16_decode_m1_a_multicast: a decode projection x @ w(3072, 1024)^T
    pytest.param((1, 1024), (1024, 3072), False, True, False, id="decode_tb"),
    # bf16_batched_b_attention_tb: 16-head q @ k^T, batched B
    pytest.param((16, 128, 64), (16, 64, 128), False, True, False, id="attention_batched_tb"),
    # bf16_mcast2d_tb_bias: an SDXL linear with its bias, device time matters
    pytest.param((4096, 640), (640, 640), False, True, True, id="sdxl_linear_tb_bias"),
]


def _stored(t, transpose):
    return t.transpose(-2, -1).contiguous() if transpose else t


@pytest.mark.parametrize(("a_shape", "b_shape", "transpose_a", "transpose_b", "bias"), CASES)
def test_host_perf(device, a_shape, b_shape, transpose_a, transpose_b, bias, request):
    torch.manual_seed(0)
    A = torch.randn(a_shape, dtype=torch.float32).to(torch.bfloat16)
    B = torch.randn(b_shape, dtype=torch.float32).to(torch.bfloat16)
    bias_values = (torch.randn(b_shape[-1], dtype=torch.float32) * 4).to(torch.bfloat16) if bias else None
    expected = pytorch_aten_mm(A, B, bias_values)
    tolerance = tolerance_for(ttnn.bfloat16, expected)

    def make_input(t):
        return ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def make_kwargs():
        kwargs = {"transpose_a": transpose_a, "transpose_b": transpose_b}
        if bias_values is not None:
            kwargs["bias"] = make_input(bias_values)
        return kwargs

    def validate(out):
        assert out.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        check_output(
            out,
            expected,
            shape=list(expected.shape),
            dtype=ttnn.bfloat16,
            expected_layout=ttnn.TILE_LAYOUT,
            tolerance=tolerance,
        )

    def route(name, op):
        return hc.RouteAdapter(
            name,
            lambda case, phase, block: hc.BoundCall(
                op,
                validate,
                (make_input(_stored(A, transpose_a)), make_input(_stored(B, transpose_b))),
                make_kwargs(),
            ),
        )

    native = lambda *a, **k: op_pkg.aten_mm(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_mm_generic.aten_mm), route("native", native), hc.BenchmarkRuntime.from_ttnn(device)
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
