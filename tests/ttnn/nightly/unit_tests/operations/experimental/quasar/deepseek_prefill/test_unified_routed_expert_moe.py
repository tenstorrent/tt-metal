# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# The Quasar unified_routed_expert_moe copy no longer takes the original's arguments, so it is tested directly here:
# two local experts with ragged token counts in a shared dispatched buffer, checked per expert region against torch.

import pytest
import torch
import torch.nn.functional as F

import ttnn
from ttnn._ttnn.operations.experimental.quasar import RoutedExpertActivation as Activation
from ttnn._ttnn.operations.experimental.quasar import UNIFIED_ROUTED_EXPERT_CORE_GRID
from tests.ttnn.utils_for_testing import assert_with_pcc
from tt_py_test_utils_common.utility_functions import is_blackhole

EMB = 512
HIDDEN = 320
ROWS_PER_EXPERT = 96
GLOBAL_EXPERTS = 4
LOCAL_TO_GLOBAL = [1, 3]
# activation -> (enum, fused biases, Blackhole only)
ACTIVATIONS = {
    "silu": (Activation.Silu, False, False),
    "swiglu_oai_bias": (Activation.SwiGluOai, True, False),
    "situ_glu_bias": (Activation.SituGlu, True, True),
    "clamped_silu_glu": (Activation.ClampedSiluGlu, False, True),
}


def _skip_if_unsupported(device, blackhole_only):
    needed = UNIFIED_ROUTED_EXPERT_CORE_GRID
    grid = device.compute_with_storage_grid_size()
    if grid.x < needed.x or grid.y < needed.y:
        pytest.skip(f"needs a {needed.x}x{needed.y} worker grid, device has {grid.x}x{grid.y}")
    if blackhole_only and not is_blackhole():
        pytest.skip("activation is Blackhole-only")


def _uint32(device, values):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )


def _tile(device, t, dtype):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _reference(x, w, b, activation):
    gate = x @ w["gate"] + (b["gate"] if b else 0)
    up = x @ w["up"] + (b["up"] if b else 0)
    if activation == "swiglu_oai_bias":
        gate = gate.clamp(max=7.0)
        act = (up.clamp(min=-7.0, max=7.0) + 1.0) * gate * torch.sigmoid(1.702 * gate)
    elif activation == "situ_glu_bias":
        act = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * 25.0 * torch.tanh(up / 25.0)
    elif activation == "clamped_silu_glu":
        act = F.silu(gate.clamp(max=10.0)) * up.clamp(min=-10.0, max=10.0)
    else:
        act = F.silu(gate) * up
    return act @ w["down"] + (b["down"] if b else 0)


def _run(device, counts, x_row_major, activation):
    enum, fuse_bias, _ = ACTIVATIONS[activation]
    num_local = len(LOCAL_TO_GLOBAL)
    offsets = [0] * GLOBAL_EXPERTS
    expert_counts = [0] * GLOBAL_EXPERTS
    for e, g in enumerate(LOCAL_TO_GLOBAL):
        offsets[g] = e * ROWS_PER_EXPERT
        expert_counts[g] = counts[e]
    x = torch.randn(1, 1, num_local * ROWS_PER_EXPERT, EMB)
    w = [
        {
            "gate": torch.randn(EMB, HIDDEN) * 0.05,
            "up": torch.randn(EMB, HIDDEN) * 0.05,
            "down": torch.randn(HIDDEN, EMB) * 0.05,
        }
        for _ in range(num_local)
    ]
    b = None
    bias_kwargs = {}
    if fuse_bias:
        b = [
            {"gate": torch.randn(HIDDEN) * 0.5, "up": torch.randn(HIDDEN) * 0.5, "down": torch.randn(EMB) * 0.5}
            for _ in range(num_local)
        ]
        bias_kwargs = {
            f"{p}_biases": [_tile(device, b[e][p].reshape(1, -1), ttnn.bfloat16) for e in range(num_local)]
            for p in ("gate", "up", "down")
        }
    tt_x = (
        ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        if x_row_major
        else _tile(device, x, ttnn.bfloat8_b)
    )
    out = ttnn.experimental.quasar.deepseek_prefill.unified_routed_expert_moe(
        tt_x,
        _uint32(device, offsets),
        _uint32(device, expert_counts),
        _uint32(device, LOCAL_TO_GLOBAL),
        [_tile(device, w[e]["gate"], ttnn.bfloat8_b) for e in range(num_local)],
        [_tile(device, w[e]["up"], ttnn.bfloat8_b) for e in range(num_local)],
        [_tile(device, w[e]["down"], ttnn.bfloat8_b) for e in range(num_local)],
        ROWS_PER_EXPERT,
        activation=enum,
        **bias_kwargs,
    )
    out = ttnn.to_torch(out)
    for e, count in enumerate(counts):
        rows = slice(e * ROWS_PER_EXPERT, e * ROWS_PER_EXPERT + count)
        expected = _reference(x[0, 0, rows], w[e], b[e] if b else None, activation)
        assert_with_pcc(expected, out[0, 0, rows].float(), 0.97)


@pytest.mark.parametrize("x_row_major", [False, True], ids=["tile_x", "row_major_x"])
@pytest.mark.parametrize("activation", list(ACTIVATIONS))
def test_unified_routed_expert_moe(device, x_row_major, activation):
    _skip_if_unsupported(device, ACTIVATIONS[activation][2])
    torch.manual_seed(0)
    _run(device, [70, 33], x_row_major, activation)


def test_unified_routed_expert_moe_cache_hit(device):
    """The second call reuses the program with new tensors and token counts."""
    _skip_if_unsupported(device, False)
    torch.manual_seed(0)
    _run(device, [70, 33], False, "silu")
    entries = device.num_program_cache_entries()
    _run(device, [96, 5], False, "silu")
    assert device.num_program_cache_entries() == entries
