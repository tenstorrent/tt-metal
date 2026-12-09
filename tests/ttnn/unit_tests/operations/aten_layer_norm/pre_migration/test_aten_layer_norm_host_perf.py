# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_layer_norm: native C++ op versus the frozen generic_op route."""
import json
import os

import aten_layer_norm_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from ttnn.operations import aten_layer_norm as op_pkg

from tests.ttnn.unit_tests.operations.aten_layer_norm.pre_migration.ln_reference import (
    check_layer_norm,
    device_inputs,
    make_inputs,
    reference,
)

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# (x shape, k, dtype, affine, kwargs), each a case of the acceptance suite.
CASES = [
    # smallest: test_acceptance.py one_tile
    pytest.param((1, 32, 32), 1, ttnn.bfloat16, "none", {"stats": True}, id="one_tile"),
    # device time matters: test_golden_cut.py sdxl_2x4096x640_bf16 (the largest call)
    pytest.param((2, 4096, 640), 1, ttnn.bfloat16, "weight_bias", {"stats": False}, id="sdxl_2x4096x640"),
    # the core-group width split: test_acceptance.py clip77_width_split, here with the optional arguments set
    pytest.param(
        (2, 77, 768),
        1,
        ttnn.bfloat16,
        "weight_bias",
        {"eps": 1e-6, "stats": True, "memory_config": ttnn.L1_MEMORY_CONFIG},
        id="clip77_l1_eps",
    ),
    # a k = 2 group: test_acceptance.py k2_rank4
    pytest.param((2, 2, 64, 96), 2, ttnn.bfloat16, "weight_bias", {"stats": True}, id="k2_rank4"),
]


@pytest.mark.parametrize(("shape", "k", "dtype", "affine", "kwargs"), CASES)
def test_host_perf(device, shape, k, dtype, affine, kwargs, request):
    x, w, b = make_inputs(shape, k, dtype, affine, seed=sum(shape))
    norm = list(shape[len(shape) - k :])
    eps = kwargs.get("eps", 1e-5)
    expected = reference(x, norm, w, b, eps)

    def make_input():
        tx, tw, tb = device_inputs(x, w, b, dtype, device)
        return (tx, norm, tw, tb)

    def validate(out):
        check_layer_norm(
            out,
            expected,
            x_shape=shape,
            normalized_shape=norm,
            dtype=dtype,
            stats=kwargs.get("stats", True),
            placement=kwargs.get("memory_config"),
        )

    def route(name, op):
        return hc.RouteAdapter(name, lambda case, phase, block: hc.BoundCall(op, validate, make_input(), dict(kwargs)))

    native = lambda *a, **kw: op_pkg.aten_layer_norm(*a, **kw)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_layer_norm_generic.aten_layer_norm),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
