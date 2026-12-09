# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_conv2d: native C++ op versus the frozen generic_op route.

Each route prepares its weight once (the contract: once per weight, cached by torch-tt) with its own
``aten_conv2d_prepare_weight``; every bound call builds x and the bias again from their torch tensors."""

import json
import os

import aten_conv2d_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from ttnn.operations import aten_conv2d as op_pkg

from tests.ttnn.unit_tests.operations.aten_conv2d.pre_migration.conv2d_cases import (
    check_conv,
    conv,
    make_data,
    reference,
    to_device,
)

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

CASES = [
    # the smallest supported call (the acceptance suite's one_tile_s2_p2)
    pytest.param(conv((1, 3, 4, 4), 3, 3, s=2, p=2, dist="opinfo"), {}, id="one_tile_s2_p2"),
    # SDXL UNet level 0 (the golden cut's unet_l0_3x3): device time matters
    pytest.param(conv((2, 320, 128, 128), 320, 3, p=1), {}, id="unet_l0_3x3"),
    # every option set: bias, stride, padding, dilation, groups, memory_config, a plane off the tile grid
    pytest.param(
        conv((2, 64, 45, 77), 64, 3, s=2, p=2, d=2, g=4),
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
        id="options_set",
    ),
]


@pytest.mark.parametrize(("case", "extra"), CASES)
def test_host_perf(device, case, extra, request):
    data = make_data(case, 0)
    expected = reference(case, data)
    kwargs = {**case.kwargs(), **extra}

    def make_input():
        x = to_device(data.x, case.dtype, device, poison=False)
        bias = to_device(data.b, case.dtype, device, poison=False) if data.b is not None else None
        return x, bias

    def validate(out):
        check_conv(out, expected, case.dtype)

    def route(name, op, prepare):
        w_src = to_device(data.w, case.dtype, device, poison=False)
        weight = prepare(w_src, groups=case.groups)

        def bind(_case, _phase, _block):
            x, bias = make_input()
            return hc.BoundCall(op, validate, (x, weight, bias), dict(kwargs))

        return hc.RouteAdapter(name, bind)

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
