# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_batch_norm: native C++ op versus the frozen generic_op route."""

import json
import os

import aten_batch_norm_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from aten_batch_norm_pm_support import BF16, Case, upload

from eval.golden_tests.aten_batch_norm.helpers import (
    POISON,
    STATS_FILL,
    check_batch_norm,
    make_input,
    pytorch_aten_batch_norm,
)
from ttnn.operations import aten_batch_norm as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# From test_acceptance.py / test_golden_cut.py: the smallest call (one core), a call where device time matters (the
# ResNet-50 batch-16 perf shape layer3: 16384 tiles, 3.2 M elements, so each sample's validation stays short), and a
# training call with its optional memory_config set (L1 outputs).
CASES = [
    pytest.param(Case((2, 3, 5, 7), "eval", BF16, BF16), id="eval_1core_tiny"),
    pytest.param(Case((16, 1024, 14, 14), "eval", BF16, BF16), id="eval_resnet50_layer3_b16"),
    pytest.param(Case((4, 16, 40, 40), "train", BF16, BF16, memory_config=ttnn.L1_MEMORY_CONFIG), id="train_l1_out"),
]


@pytest.mark.parametrize("case", CASES)
def test_host_perf(device, case, request):
    data = make_input(case.x_shape, case.dtype, case.param_dtype, mode=case.mode, affine=case.affine, seed=0)
    expected = pytorch_aten_batch_norm(*data, case.training, case.momentum, case.eps)
    kwargs = {} if case.memory_config is None else {"memory_config": case.memory_config}

    def make_input_args():
        x, weight, bias, rm, rv = data
        pd = case.param_dtype
        return (
            upload(x, device, case.dtype, POISON),
            upload(weight, device, pd, POISON),
            upload(bias, device, pd, POISON),
            upload(rm, device, pd, STATS_FILL),
            upload(rv, device, pd, STATS_FILL),
            case.training,
            case.momentum,
            case.eps,
        )

    def validate(out):
        # out, save_mean and save_invstd as the acceptance suite checks them. The running stats are left out: a
        # repeated bound call (the steady state) updates them in place again, while out and the saves depend on x,
        # weight and bias only.
        check_batch_norm(
            out, expected, x=data[0], mode=case.mode, tensors={}, stats_before={}, expected_layout=ttnn.TILE_LAYOUT
        )
        want = case.memory_config or ttnn.DRAM_MEMORY_CONFIG
        assert all(t.memory_config() == want for t in out)

    def route(name, op):
        return hc.RouteAdapter(
            name, lambda c, phase, block: hc.BoundCall(op, validate, make_input_args(), dict(kwargs))
        )

    native = lambda *a, **k: op_pkg.aten_batch_norm(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_batch_norm_generic.aten_batch_norm),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
