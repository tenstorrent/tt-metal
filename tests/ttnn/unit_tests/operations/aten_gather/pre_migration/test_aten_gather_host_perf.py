# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of aten_gather: native C++ op versus the frozen generic_op route."""

import importlib
import json
import os

import aten_gather_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn

from tests.ttnn.unit_tests.operations.aten_gather.pre_migration.gather_pm_utils import (
    L1,
    check_exact,
    index_size,
    make_index,
    random_values,
    reference,
    upload_index,
    upload_x,
)

op_pkg = importlib.import_module("ttnn.operations.aten_gather")

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# (mode, x shape, dim, index shape), x dtype, index pattern, output memory config (None: the default)
CASES = [
    # the smallest supported work: one id into a table (decode), <= 1 valid row per output tile
    pytest.param(("embedding", (4096, 512), 0, (1, 1)), ttnn.bfloat16, "random", None, id="decode_embedding"),
    # device time matters: 128 ids into an (8192, 1024) table, 128 output tiles over the grid
    pytest.param(("embedding", (8192, 1024), 0, (1, 128)), ttnn.bfloat16, "random", None, id="prefill_embedding"),
    # device time dominates: gather of a 65536-wide float32 row by a permutation (one row shared by the rectangle)
    pytest.param(("gather", (1, 65536), -1, (1, 65536)), ttnn.float32, "perm", None, id="row_gather_f32_64k"),
    # the optional memory_config set: whole-tile index_select (beam reorder) into L1
    pytest.param(("index_select", (4, 8, 64, 128), 0, (4,)), ttnn.bfloat16, "random", L1, id="beam_reorder_l1"),
]


@pytest.mark.parametrize(("inputs", "dtype", "pattern", "mem"), CASES)
def test_host_perf(device, inputs, dtype, pattern, mem, request):
    mode, x_shape, dim, index_shape = inputs
    x = random_values(x_shape, dtype, seed=0)
    index = make_index(mode, x_shape, dim, index_shape, pattern, seed=1)
    size = index_size(mode, x_shape, dim)
    expected = reference(x, dim, index, mode)
    kwargs = {"mode": mode, **({} if mem is None else {"memory_config": mem})}

    def make_x():
        return upload_x(x, device, dtype)

    def make_index_tensor():
        return upload_index(index, device, size)

    def validate(out):
        check_exact(out, expected, dtype, memory_config=mem)

    def route(name, op):
        return hc.RouteAdapter(
            name,
            lambda case, phase, block: hc.BoundCall(op, validate, (make_x(), dim, make_index_tensor()), dict(kwargs)),
        )

    native = lambda *a, **k: op_pkg.aten_gather(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", aten_gather_generic.aten_gather),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
