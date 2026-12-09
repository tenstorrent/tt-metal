# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_sort: native C++ op versus the frozen generic_op route."""

import json
import os

import aten_sort_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import torch
import ttnn
from eval.golden_tests.aten_sort import helpers as golden  # type: ignore
from ttnn.operations import aten_sort as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# From the acceptance suite: the smallest input (rank 1), the MoE routing top-8 (topk_select), the vocabulary row's
# top-20 (long_line_topk: device time matters), and a topk with its options set (the k smallest, outputs in L1).
CASES = [
    pytest.param((100,), ttnn.DRAM_MEMORY_CONFIG, {"mode": "sort", "dim": 0}, id="sort_rank1_small"),
    pytest.param((1024, 128), ttnn.DRAM_MEMORY_CONFIG, {"mode": "topk", "k": 8}, id="moe_topk8"),
    pytest.param((1, 151936), ttnn.DRAM_MEMORY_CONFIG, {"mode": "topk", "k": 20}, id="vocab_topk20"),
    pytest.param(
        (256, 256),
        ttnn.DRAM_MEMORY_CONFIG,
        {"mode": "topk", "k": 16, "largest": False, "memory_config": ttnn.L1_MEMORY_CONFIG},
        id="topk16_smallest_l1",
    ),
]


@pytest.mark.parametrize(("shape", "mem", "kwargs"), CASES)
def test_host_perf(device, shape, mem, kwargs, request):
    torch.manual_seed(0)
    x = 3 * torch.randn(shape, dtype=torch.float32)  # float32 logits: no ties, one right answer
    mode = kwargs["mode"]
    inputs = (mode, tuple(shape), kwargs.get("dim", -1), kwargs.get("k"))
    descending = kwargs.get("descending", False) if mode == "sort" else kwargs.get("largest", True)
    order = "descending" if descending else "ascending"
    sorted_ = kwargs.get("sorted", True)
    expected = golden.pytorch_aten_sort(x, inputs, order)
    out_buffer_type = kwargs.get("memory_config", ttnn.DRAM_MEMORY_CONFIG).buffer_type

    def make_input():
        return ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)

    def validate(out):
        golden.check_sort(
            out,
            expected,
            x=x,
            inputs=inputs,
            order=order,
            sorted_=sorted_,
            dtype=ttnn.float32,
            expected_layout=ttnn.TILE_LAYOUT,
        )
        assert all(t.memory_config().buffer_type == out_buffer_type for t in out)

    def route(name, op):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(op, validate, (make_input(),), dict(kwargs))
        )

    native = lambda *a, **k: op_pkg.aten_sort(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_sort_generic.aten_sort), route("native", native), hc.BenchmarkRuntime.from_ttnn(device)
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
