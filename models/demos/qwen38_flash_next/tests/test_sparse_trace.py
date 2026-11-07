# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
""": sparse MoE capture/replay on Galaxy."""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, per_device, to_rows
from models.demos.qwen38_flash_next.tests.test_galaxy_moe import _setup


def _close(a, b):
    torch.testing.assert_close(a.float(), b.float(), rtol=0.03, atol=0.03)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", [1024])
def test_sparse_moe_trace_replay(mesh_device, tokens):
    cfg, hf_moe, moe, x, x_tt = _setup(
        mesh_device,
        n_experts=64,
        tokens=tokens,
        sparse_prefill=True,
    )

    assert moe.sparse is not None
    assert moe.sparse.supports(tokens)

    # Keep the input address stable across replays.
    persistent = ttnn.clone(x_tt)

    trace_id = None
    captured_output = None

    try:
        # Warm up all programs before capture.
        warm = moe.forward(persistent)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(warm)

        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)

        try:
            captured_output = moe.forward(persistent)
        finally:
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)

        # Replay the captured graph with the original input.
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)

        traced_a = per_device(mesh_device, captured_output)

        # Different input should produce different routing decisions
        # and corresponding outputs.
        x_new = (-x).contiguous()
        replacement = to_rows(mesh_device, x_new[:, None])

        try:
            ttnn.copy(replacement, persistent)
        finally:
            ttnn.deallocate(replacement)

        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)

        traced_b = per_device(mesh_device, captured_output)

        # Release trace before running eager operations.
        ttnn.release_trace(mesh_device, trace_id)
        trace_id = None

        eager_b = moe.forward(persistent)
        try:
            reference_b = per_device(mesh_device, eager_b)
        finally:
            ttnn.deallocate(eager_b)

        _close(traced_b, reference_b)

        assert not torch.allclose(
            traced_a.float(),
            traced_b.float(),
            rtol=1e-4,
            atol=1e-4,
        ), "Replay did not respond to changed inputs"

    finally:
        if trace_id is not None:
            ttnn.release_trace(mesh_device, trace_id)

        if captured_output is not None:
            ttnn.deallocate(captured_output)

        ttnn.deallocate(persistent)
        ttnn.deallocate(x_tt)
