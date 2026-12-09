# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_strided_copy: native C++ op versus the frozen generic_op route."""
import json
import os

import aten_strided_copy_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from aten_strided_copy_pm_cases import BF16, I32, VIEWS, assert_exact, make_storage, reference, to_src
from ttnn.operations import aten_strided_copy as op_pkg

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# From the acceptance suite: the smallest supported input class (a decode head split, one row per output tile), a
# prefill head split large enough that device time matters (262144 elements, the row shuffle), a K^T into L1 (the
# optional memory_config set), and a 4-byte general view.
CASES = [
    pytest.param("qwen3_head_split_decode", BF16, {}, id="decode_head_split"),
    pytest.param("qwen3_head_split", BF16, {}, id="prefill_head_split"),
    pytest.param("k_transpose", BF16, {"memory_config": ttnn.L1_MEMORY_CONFIG}, id="k_transpose_l1_out"),
    pytest.param("nhwc_to_nchw", I32, {}, id="nhwc_to_nchw_i32"),
]


@pytest.mark.parametrize(("view", "dtype", "kwargs"), CASES)
def test_host_perf(device, view, dtype, kwargs, request):
    src_shape, size, stride, storage_offset = VIEWS[view]
    storage = make_storage(src_shape, dtype)
    expected = reference(storage, size, stride, storage_offset)
    buffer_type = kwargs.get("memory_config", ttnn.DRAM_MEMORY_CONFIG).buffer_type

    def make_input():
        return to_src(storage, dtype, device)

    def validate(out):
        assert_exact(out, expected, dtype, buffer_type)

    def route(name, op):
        return hc.RouteAdapter(
            name,
            lambda case, phase, block: hc.BoundCall(
                op, validate, (make_input(), list(size), list(stride), storage_offset), dict(kwargs)
            ),
        )

    native = lambda *a, **k: op_pkg.aten_strided_copy(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_strided_copy_generic.aten_strided_copy),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
