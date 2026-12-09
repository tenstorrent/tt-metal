# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_scatter: native C++ op versus the frozen generic_op route."""

import json
import os

import pytest
import torch
import ttnn
import intree_host_comparison as hc
import aten_scatter_generic  # frozen generic route, provided by the driver
from ttnn.operations import aten_scatter as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

_G = torch.Generator().manual_seed(0)
_TOPP_PERM = torch.argsort(torch.rand((1, 151936), generator=_G), dim=-1).to(torch.int32)
_EVICT = torch.randperm(256, generator=_G)[:32].to(torch.int32)
_PATCH_IDS = torch.randint(0, 16, (2, 64), generator=_G).sort(dim=-1).values[:, :, None].expand(2, 64, 256)

# Every call is idempotent (distinct plain-write entries; amax), so the harness's repeated calls on one x keep the
# result. (name, x shape, dim, index, src: a shape or a number, src data kind, kwargs, torch reference)
CASES = [
    # the smallest supported work: torch-tt's KV-cache write at one decode position (acceptance ic_rows_one_position)
    pytest.param(
        ((1, 8, 1024, 128), 2, torch.tensor([517], dtype=torch.int32), (1, 8, 1, 128), "normal"),
        {"mode": "index_copy"},
        lambda x, i, s: x.index_copy_(2, i, s),
        id="decode",
    ),
    # device time matters: top-p's mask, a permutation scatter over Qwen3's vocabulary (golden topp_mask)
    pytest.param(
        ((1, 151936), 1, _TOPP_PERM, (1, 151936), "bool"),
        {"mode": "scatter"},
        lambda x, i, s: x.scatter_(1, i, s),
        id="topp",
    ),
    # a number src: a KV-cache slot reset of 32 slots (acceptance ic_value_rows, golden kv_evict_fill)
    pytest.param(
        ((1, 8, 256, 128), 2, _EVICT, 0.0, "normal"),
        {"mode": "index_copy"},
        lambda x, i, s: x.index_fill_(2, i, s),
        id="evict_fill",
    ),
    # the optional arguments set: reduce amax, include_self False (acceptance sc_amax_rows_excl, golden blt_patch_amax)
    pytest.param(
        ((2, 16, 256), 1, _PATCH_IDS.contiguous().to(torch.int32), (2, 64, 256), "normal"),
        {"mode": "scatter", "reduce": "amax", "include_self": False},
        lambda x, i, s: x.scatter_reduce_(1, i, s, "amax", include_self=False),
        id="amax_excl",
    ),
]


def _data(shape, kind, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "bool":
        return (torch.rand(shape, generator=g) < 0.5).to(torch.bfloat16)
    return (3 * torch.randn(shape, generator=g)).to(torch.bfloat16)


@pytest.mark.parametrize(("case", "kwargs", "reference"), CASES)
def test_host_perf(device, case, kwargs, reference, request):
    x_shape, dim, index, src_spec, kind = case
    x = _data(x_shape, kind, 1)
    src = _data(src_spec, kind, 2) if isinstance(src_spec, tuple) else src_spec
    expected = reference(x.clone(), index.to(torch.int64), src)

    def to_device(t, dtype):
        return ttnn.from_torch(
            t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def make_input():
        s = to_device(src, ttnn.bfloat16) if isinstance(src, torch.Tensor) else src
        return to_device(x, ttnn.bfloat16), dim, to_device(index, ttnn.int32), s

    def validate(out):
        assert torch.equal(ttnn.to_torch(out).reshape(x_shape), expected)

    def route(name, op):
        return hc.RouteAdapter(name, lambda case, phase, block: hc.BoundCall(op, validate, make_input(), dict(kwargs)))

    native = lambda *a, **k: op_pkg.aten_scatter(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_scatter_generic.aten_scatter),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
