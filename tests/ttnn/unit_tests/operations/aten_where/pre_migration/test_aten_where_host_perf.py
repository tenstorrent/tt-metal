# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_where: native C++ op versus the frozen generic_op route."""

import json
import os

import pytest
import torch
import ttnn
import intree_host_comparison as hc
import aten_where_generic  # frozen generic route, provided by the driver
from ttnn.operations import aten_where as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

INF = float("inf")
BF16_MIN = -3.3895313892515355e38  # torch.finfo(torch.bfloat16).min
HOLDER = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16}
TORCH_DTYPE = {"float32": torch.float32, "bfloat16": torch.bfloat16}
BITS_VIEW = {torch.float32: torch.int32, torch.bfloat16: torch.int16}

# (cond shape, a, b): a / b a shape or a Python number; the result dtype; the call's kwargs. Each case is one of
# test_acceptance.py's (ids there in the comments).
CASES = [
    # single-tile: the smallest call, one tile on one core
    pytest.param(((32, 32), (32, 32), (32, 32)), "float32", {}, id="one_tile-f32"),
    # bank-affine-masked-fill: the Qwen3 prefill masked_fill of the scores, a broadcast mask and a number
    pytest.param(((1, 1, 128, 128), -INF, (1, 16, 128, 128)), "bfloat16", {}, id="masked_fill-bf16"),
    # the golden cut's large where: 384 float32 tiles of three streamed operands, where device time matters
    pytest.param(((1, 128, 3072), (1, 128, 3072), (1, 128, 3072)), "float32", {}, id="large_where-f32"),
    # eager-mask-bf16-l1-out: a one-element tensor and a number, with the optional memory_config set
    pytest.param(
        ((1, 1, 128, 128), (1, 1, 1, 1), BF16_MIN),
        "bfloat16",
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
        id="eager_mask_l1-bf16",
    ),
]


def _is_number(v):
    return type(v) in (bool, int, float)


@pytest.mark.parametrize(("spec", "dtype", "kwargs"), CASES)
def test_host_perf(device, spec, dtype, kwargs, request):
    torch.manual_seed(0)
    cond_shape, a_spec, b_spec = spec
    td = TORCH_DTYPE[dtype]
    cond = (torch.rand(cond_shape) < 0.5).to(torch.bfloat16)
    a, b = (v if _is_number(v) else (torch.randn(v) * 64).to(td) for v in (a_spec, b_spec))
    true = torch.ones(1, dtype=torch.bool)
    va, vb = (torch.where(true, v, torch.zeros(1, dtype=td))[0] if _is_number(v) else v for v in (a, b))
    expected = torch.where(cond != 0, va, vb)
    out_memory = kwargs.get("memory_config", ttnn.DRAM_MEMORY_CONFIG)

    def upload(t, holder, pad):
        return ttnn.from_torch(
            t,
            dtype=holder,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            pad_value=pad,
            preserve_nan_values=True,
        )

    def make_input():
        return (upload(cond, ttnn.bfloat16, 0.0),) + tuple(
            v if _is_number(v) else upload(v, HOLDER[dtype], float("nan")) for v in (a, b)
        )

    def validate(out):
        assert list(out.shape) == list(expected.shape)
        assert out.dtype == HOLDER[dtype] and out.layout == ttnn.TILE_LAYOUT
        assert out.memory_config() == out_memory
        got = ttnn.to_torch(out)
        assert got.dtype == expected.dtype
        same = got.contiguous().view(BITS_VIEW[td]) == expected.contiguous().view(BITS_VIEW[td])
        assert bool((same | (torch.isnan(got) & torch.isnan(expected))).all()), "output bits differ from torch's"

    def route(name, op):
        return hc.RouteAdapter(name, lambda case, phase, block: hc.BoundCall(op, validate, make_input(), dict(kwargs)))

    native = lambda *a, **k: op_pkg.aten_where(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_where_generic.aten_where), route("native", native), hc.BenchmarkRuntime.from_ttnn(device)
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
