# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Refinement 10b: a trace capture reached through a helper (the golden runner's BB-16 shape).

The precompile collect pass (tests/plugins/up_front_collect.py) used to detect capture only in the
test function's own source; a capture inside a helper ran under NO_DISPATCH and wedged the board,
erroring every golden cell. This test drives the capture through a helper on purpose, so a
`run_safe_pytest.sh --precompile` run of this directory pins the plugin's runtime guard, and the
real pass pins that a warmed gen_reshape call replays bit-exactly from a trace.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_reshape import gen_reshape

pytestmark = pytest.mark.use_module_device({"trace_region_size": 1024 * 1024})


def _eager_then_traced(device, in_shape, out_shape):
    x_host = torch.randn(in_shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(x_host, layout=ttnn.TILE_LAYOUT, device=device)
    eager = ttnn.to_torch(gen_reshape(x, list(out_shape)))
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    traced = gen_reshape(x, list(out_shape))
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    replay = ttnn.to_torch(traced)
    ttnn.release_trace(device, tid)
    return x_host.reshape(out_shape), eager, replay


def test_trace_capture_via_helper(device):
    expected, eager, replay = _eager_then_traced(device, (1, 16, 6, 256), (1, 1, 16, 1536))
    assert torch.equal(eager, expected)
    assert torch.equal(replay, eager)
