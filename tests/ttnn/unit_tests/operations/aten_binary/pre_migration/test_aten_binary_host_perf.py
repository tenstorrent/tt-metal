# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_binary: native C++ op versus the frozen generic_op route."""
import json
import os

import pytest
import torch
import ttnn
import intree_host_comparison as hc
import aten_binary_generic  # frozen generic route, provided by the driver
from ttnn.operations import aten_binary as op_pkg

from eval.golden_tests.aten_binary.helpers import DIV_TOLERANCES, TOLERANCES
from eval.metrics import check_output

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# (a_shape, b: a tuple is b's shape, anything else a Python-number b, dtype, kwargs), from test_acceptance.py.
CASES = [
    # python-int32-add-1tile: the smallest supported input (one tile, one core, no b buffer).
    pytest.param((1, 32), 1, ttnn.int32, {"op": "add"}, id="small_int32_add_python"),
    # none-bf16-add-1056t-multiblock: large enough that device time matters.
    pytest.param((1, 1, 1024, 1056), (1, 1, 1024, 1056), ttnn.bfloat16, {"op": "add"}, id="large_bf16_add_1056t"),
    # alpha-bf16-add-col with an L1 output: the optional arguments set.
    pytest.param(
        (2, 8, 64, 128),
        (1, 8, 64, 1),
        ttnn.bfloat16,
        {"op": "add", "alpha": 2, "memory_config": ttnn.L1_MEMORY_CONFIG},
        id="col_bf16_add_alpha_l1",
    ),
]


def _data(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype == ttnn.int32:
        return torch.randint(-1000, 1000, shape, generator=g, dtype=torch.int32)
    return torch.randn(shape, generator=g).to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)


@pytest.mark.parametrize(("a_shape", "b_spec", "dtype", "kwargs"), CASES)
def test_host_perf(device, a_shape, b_spec, dtype, kwargs, request):
    a = _data(a_shape, dtype, 0)
    b = _data(b_spec, dtype, 1) if isinstance(b_spec, tuple) else b_spec
    op, alpha = kwargs["op"], kwargs.get("alpha", 1)
    expected = torch.add(a, b, alpha=alpha) if op == "add" else torch.sub(a, b, alpha=alpha)
    out_buffer_type = kwargs.get("memory_config", ttnn.DRAM_MEMORY_CONFIG).buffer_type

    def make_input():
        ta = ttnn.from_torch(a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        if not isinstance(b, torch.Tensor):
            return (ta, b)
        return (ta, ttnn.from_torch(b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device))

    def validate(out):
        assert out.memory_config().buffer_type == out_buffer_type
        if dtype == ttnn.int32:
            assert list(out.shape) == list(a_shape) and out.dtype == dtype
            assert torch.equal(ttnn.to_torch(out), expected)
            return
        tol = (DIV_TOLERANCES if op == "div" else TOLERANCES)[dtype]
        check_output(out, expected, shape=list(a_shape), dtype=dtype, expected_layout=ttnn.TILE_LAYOUT, tolerance=tol)

    def route(name, fn):
        return hc.RouteAdapter(name, lambda case, phase, block: hc.BoundCall(fn, validate, make_input(), dict(kwargs)))

    native = lambda *args, **kw: op_pkg.aten_binary(*args, **kw)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_binary_generic.aten_binary),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
