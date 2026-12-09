# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_conv2d: native C++ op versus the frozen generic_op route.

Each route prepares its weights with its own package's aten_conv2d_prepare_weight (a route's aten_conv2d takes only
the Conv2dWeight its own preparation makes). Every bound call builds its inputs again from the torch tensors: x, the
prepared weight and the bias are fresh buffers each time.
"""

import json
import os

import pytest
import ttnn
import intree_host_comparison as hc
import aten_conv2d_generic  # frozen generic route, provided by the driver
from ttnn.operations import aten_conv2d as op_pkg

from tests.ttnn.unit_tests.operations.aten_conv2d.pre_migration import conv2d_support as cs

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

CASES = [
    # x_shape, w_shape, bias, kwargs, dtype, values; taken from the acceptance suite
    # test_golden_cut[opinfo_s2_p2_f32]: the smallest call, host-bound.
    pytest.param(
        (1, 3, 4, 4), (3, 3, 3, 3), True, {"stride": 2, "padding": 2}, ttnn.float32, "opinfo", id="opinfo_s2_p2_f32"
    ),
    # test_golden_cut[unet_l0_3x3]: SDXL's 128x128 3x3, ~1 ms of device time.
    pytest.param((2, 320, 128, 128), (320, 320, 3, 3), True, {"padding": 1}, ttnn.bfloat16, "randn", id="unet_l0_3x3"),
    # test_planner_branch[grouped2_asymmetric] with every optional argument set (no bias).
    pytest.param(
        (2, 64, 33, 47),
        (64, 32, 3, 5),
        False,
        {
            "stride": (1, 2),
            "padding": (1, 2),
            "dilation": (2, 1),
            "groups": 2,
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
        },
        ttnn.bfloat16,
        "randn",
        id="grouped2_all_options",
    ),
]


@pytest.mark.parametrize(("x_shape", "w_shape", "bias", "kwargs", "dtype", "kind"), CASES)
def test_host_perf(device, x_shape, w_shape, bias, kwargs, dtype, kind, request):
    x = cs.make(x_shape, 0, dtype, kind)
    w = cs.make_weight(w_shape, 1, dtype, kind)
    b = cs.make((w_shape[0],), 2, dtype, kind) if bias else None
    conv_kwargs = {k: v for k, v in kwargs.items() if k != "memory_config"}
    expected = cs.reference(x, w, b, **conv_kwargs)
    groups = kwargs.get("groups", 1)

    def make_input(prepare):
        src = cs.to_device(w, device)
        weight = prepare(src, groups=groups)
        ttnn.deallocate(src)
        return (cs.to_device(x, device), weight, None if b is None else cs.to_device(b, device))

    def validate(out):
        cs.check_output(out, expected, dtype, device=device)

    def route(name, op, prepare):
        return hc.RouteAdapter(
            name, lambda case, phase, block: hc.BoundCall(op, validate, make_input(prepare), dict(kwargs))
        )

    native = lambda *a, **k: op_pkg.aten_conv2d(*a, **k)  # noqa: E731
    native_prepare = lambda *a, **k: op_pkg.aten_conv2d_prepare_weight(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_conv2d_generic.aten_conv2d, aten_conv2d_generic.aten_conv2d_prepare_weight),
        route("native", native, native_prepare),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
