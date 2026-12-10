# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_group_norm: native C++ op versus the frozen generic_op route."""

import importlib.util
import json
import os
import sys

import aten_group_norm_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
from ttnn.operations import aten_group_norm as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))


def _load_common():
    name = "aten_group_norm_pre_migration_gn_common"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gn_common.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


gn = _load_common()
Case = gn.Case

# Cases of the acceptance suite: the smallest input (rank 2, lanes GRID), the SDXL UNet call where device time
# matters (NCHW), the channels_last engine with every optional argument set (weight, bias, statistics, L1 outputs),
# and a rank-3 out-only call (lanes ROWS).
CASES = [
    pytest.param(Case((1, 3), 1), id="rank2_1x3"),
    pytest.param(Case((2, 320, 128, 128), 32), id="nchw_unet_2x320x128x128"),
    pytest.param(Case((2, 320, 32, 32), 32, memory_format="channels_last", out_memory="l1"), id="cl_2x320x32x32_l1"),
    pytest.param(Case((2, 64, 1000), 8, affine="none", return_stats=False), id="rank3_2x64x1000_out_only"),
]


@pytest.mark.parametrize("case", CASES)
def test_host_perf(device, case, request):
    x_nchw = gn.make_x_nchw(case, 0)
    x = gn.nchw_to_op_layout(case, x_nchw)
    w, b = gn.make_affine(case, 0)
    expected = gn.reference(case, x_nchw, w, b)

    def make_input():
        # Fresh device buffers for every bound call (tile padding NaN, as in the acceptance suite).
        x_t = gn.to_device(x, case.ttnn_dtype, device, case.x_memory_config())
        w_t = gn.to_device(w, case.ttnn_dtype, device) if w is not None else None
        b_t = gn.to_device(b, case.ttnn_dtype, device) if b is not None else None
        return (x_t, w_t, b_t, case.N, case.C, case.HxW, case.group, case.eps)

    kwargs = {"return_stats": case.return_stats, "memory_format": case.memory_format}
    if case.out_memory is not None:
        kwargs["memory_config"] = case.out_memory_config()

    def validate(out):
        gn.verify(case, None, out, ref=expected)

    def route(name, op):
        return hc.RouteAdapter(name, lambda c, phase, block: hc.BoundCall(op, validate, make_input(), dict(kwargs)))

    native = lambda *a, **k: op_pkg.aten_group_norm(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_group_norm_generic.aten_group_norm),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
