# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B of gen_repeat against stock ttnn.repeat for the device profiler (no assertion on time).

Each case runs once per variant ("stock" = ttnn.repeat, "g6" = gen_repeat) on the same input, the call
bracketed by eval.metrics_plugin.op_window(). Device kernel time comes from the real-time profiler:

    EVAL_CAPTURE_PERF=1 scripts/run_safe_pytest.sh --run-all <this file> -p eval.metrics_plugin --junitxml=<xml>

and the junit property device_kernel_ns of each test id. Without the env var the test only checks values.
"""

import pytest
import torch
import ttnn

from eval import metrics_plugin
from ttnn.operations.gen_repeat import gen_repeat

CASES = [
    # (shape, reps, dtype, layout)
    ((1, 1, 1, 256), [1, 1, 16, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT),  # p1, FLUX.2-dev scenario 75
    ((1, 1, 1, 9600), [1, 1, 16, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT),  # p1 regime, 300 tiles
    ((1, 1, 256, 384), [64, 1, 1, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT),  # ttnn's program-cache test
    ((1, 1, 256, 512), [1, 16, 1, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT),  # MLA prefill
    ((1, 1, 1024, 512), [1, 16, 1, 1], ttnn.bfloat8_b, ttnn.TILE_LAYOUT),  # MLA prefill, bfp8
    ((1, 1, 256, 384), [64, 1, 1, 1], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 1, 256, 384), [1, 1, 1, 4], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),  # stick widening
    ((1, 1, 256, 30), [1, 1, 1, 8], ttnn.bfloat16, ttnn.TILE_LAYOUT),  # tile gather, 64 out tiles
    ((1, 1, 30, 30), [1, 2, 1, 2], ttnn.bfloat16, ttnn.TILE_LAYOUT),  # docstring, gather
    ((4, 16, 3, 1), [4, 3, 2, 1], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),  # test_repeat
]


@pytest.mark.parametrize("variant", ["stock", "g6"])
@pytest.mark.parametrize("shape, reps, dtype, layout", CASES, ids=[f"c{i}" for i in range(len(CASES))])
def test_perf_ab(device, shape, reps, dtype, layout, variant):
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=layout, device=device)
    op = ttnn.repeat if variant == "stock" else gen_repeat
    with metrics_plugin.op_window():
        out = op(x, reps)
    torch_reps = [1] * (len(shape) - len(reps)) + list(reps)
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(x).repeat(*torch_reps))
