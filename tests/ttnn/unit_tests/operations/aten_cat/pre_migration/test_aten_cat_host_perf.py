# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_cat: native C++ op versus the frozen generic_op route."""

import json
import os

import pytest
import torch
import ttnn
import intree_host_comparison as hc
import aten_cat_generic  # frozen generic route, provided by the driver
from ttnn.operations import aten_cat as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

CASES = [
    # the smallest: the decode KV append, the new row mid-tile (test_acceptance test_branch[asm_h_decode_even], 64 tiles)
    pytest.param([(1, 8, 46, 128), (1, 8, 1, 128)], -2, {}, id="kv_decode_bf16"),
    # large enough that device time matters: a 128-token chunk after 1024 (test_branch[runs_h_multi_block], 1152 tiles)
    pytest.param([(1, 8, 1024, 128), (1, 8, 128, 128)], -2, {}, id="kv_chunk_bf16_1152t"),
    # the optional argument set: rotate_half's cat into an L1 output (test_branch[runs_w_two_page_runs], L1 output)
    pytest.param(
        [(1, 16, 128, 64), (1, 16, 128, 64)], -1, {"memory_config": ttnn.L1_MEMORY_CONFIG}, id="rotary_q_l1_out"
    ),
]


@pytest.mark.parametrize(("shapes", "dim", "kwargs"), CASES)
def test_host_perf(device, shapes, dim, kwargs, request):
    torch.manual_seed(0)
    xs = [torch.randn(s, dtype=torch.float32).to(torch.bfloat16) for s in shapes]
    expected = torch.cat(xs, dim)
    buffer_type = kwargs.get("memory_config", ttnn.DRAM_MEMORY_CONFIG).buffer_type

    def make_input():
        return [
            ttnn.from_torch(
                x,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                pad_value=float("nan"),
            )
            for x in xs
        ]

    def validate(out):
        # As test_acceptance's _check_output: spec, placement, bits of every element, zeros in the tile padding.
        assert list(out.shape) == list(expected.shape) and out.dtype == ttnn.bfloat16
        assert out.layout == ttnn.TILE_LAYOUT and out.memory_config().buffer_type == buffer_type
        got = ttnn.to_torch(out).reshape(expected.shape)
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
        padded = out.cpu().to_torch_with_padded_shape()
        inside = torch.zeros(padded.shape, dtype=torch.bool)
        inside[tuple(slice(0, d) for d in expected.shape)] = True
        assert not bool((padded[~inside] != 0).any()), "the output's tile padding must be zeros"

    def route(name, op):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(op, validate, (make_input(), dim), dict(kwargs))
        )

    native = lambda *a, **k: op_pkg.aten_cat(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_cat_generic.aten_cat), route("native", native), hc.BenchmarkRuntime.from_ttnn(device)
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
