# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The Python binding of the MoE expert op.

`ttml.ops.moe.moe_ffn_swiglu_fw` runs every local expert on its own slot of the grouped buffer:
    y[slot e] = act(x @ w_gate[e].T, x @ w_up[e].T) @ w_down[e].T,   x = grouped[slot e]
with act(gate, up) = silu(gate) * up, or swigluoai: (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g),
g = min(gate, limit).

tests/ops/moe_ffn_swiglu_op_test.cpp compares the op with a float64 reference over shapes, empty experts and clamped
values. This file checks what the binding decides: `activation`, `alpha` and `limit` reach the op by keyword, a call
without them runs SiLU, swigluoai without constants runs with 1.702 and 7, and an unknown activation is rejected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch

import ttnn
import ttml
from bf16_ulp import assert_within_bf16_ulp
from tensor_helpers import NATIVE, to_device

pytestmark = pytest.mark.requires_device

# Two experts with 48 and 16 real rows; a slot is its expert's rows rounded up to a tile of 32.
HIDDEN, INTER = 64, 128
COUNTS = (48, 16)
OFFSETS = [0, 64, 96]  # start row of every slot, plus the end of the last one

# Every real row is a single 1.0, so gate and up are a column of the weights, exact on the device, and their side
# of a clamp limit does not depend on bf16 rounding. The weights have a standard deviation of 4: about 4% of the
# gate and up values lie beyond 7 on each side, and 16% beyond 4.
WEIGHT_STD = 4.0

# The bounds of tests/ops/moe_ffn_swiglu_op_test.cpp: the relative L2 error, and the largest error in bf16 ULP at
# the largest expected value.
MAX_REL_L2 = 7.0e-3
MAX_ULP = 3.0

RESULTS = ("y", "d_grouped", "d_w_gate", "d_w_up", "d_w_down")


@dataclass
class Tensors:
    """One run's output and gradients, in float64: `y` and `d_grouped` are [rows, hidden], each weight gradient is
    [experts, out, in]."""

    y: np.ndarray
    d_grouped: np.ndarray
    d_w_gate: np.ndarray
    d_w_up: np.ndarray
    d_w_down: np.ndarray


@dataclass
class Stored:
    """The op's inputs as the device holds them, in float64."""

    grouped: np.ndarray  # [rows, hidden]
    w_gate: np.ndarray  # [experts, inter, hidden]
    w_up: np.ndarray  # [experts, inter, hidden]
    w_down: np.ndarray  # [experts, hidden, inter]
    d_y: np.ndarray  # [rows, hidden], the gradient the op receives


def run_on_device(seed: int, **activation) -> tuple[Tensors, Stored]:
    """Run the op forward and backward on random inputs drawn from `seed`, with `activation` as the binding's
    keyword arguments. `grouped` is zero outside the real rows and the gradient that arrives is zero in the padding
    rows of a slot, as moe_group and moe_ungroup's backward leave them. Returns the results and the inputs as
    stored."""
    rng = np.random.default_rng(seed)
    experts = len(COUNTS)

    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    grouped_np = np.zeros((OFFSETS[-1], HIDDEN), np.float32)
    d_y_np = normal(OFFSETS[-1], HIDDEN)
    for e, count in enumerate(COUNTS):
        rows = np.arange(OFFSETS[e], OFFSETS[e] + count)
        grouped_np[rows, rng.integers(0, HIDDEN, size=count)] = 1.0
        d_y_np[OFFSETS[e] + count : OFFSETS[e + 1]] = 0.0
    w_gate_np = normal(experts, INTER, HIDDEN) * np.float32(WEIGHT_STD)
    w_up_np = normal(experts, INTER, HIDDEN) * np.float32(WEIGHT_STD)
    w_down_np = normal(experts, HIDDEN, INTER) * np.float32(1.0 / np.sqrt(INTER))

    def host(tensor):
        array = tensor.to_numpy().astype(np.float64)
        return array.reshape(array.shape[-2:])

    grouped = to_device(grouped_np[None, None], requires_grad=True)
    offsets = ttml.autograd.Tensor.from_numpy(
        np.asarray(OFFSETS, np.uint32), layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
    )
    assert offsets.to_numpy().reshape(-1).tolist() == OFFSETS, "the offsets did not reach the device intact"
    w_gate, w_up, w_down = (
        [to_device(w[None, None], requires_grad=True) for w in stack] for stack in (w_gate_np, w_up_np, w_down_np)
    )
    d_y = to_device(d_y_np[None, None])

    out = ttml.ops.moe.moe_ffn_swiglu_fw(grouped, offsets.get_value(NATIVE), w_gate, w_up, w_down, **activation)
    y = host(out)
    out.set_grad_from_tensor(d_y)
    out.backward(retain_graph=False)

    def grad(tensor, what):
        assert tensor.is_grad_initialized(), f"backward did not reach {what}"
        return host(tensor.get_grad_tensor())

    got = Tensors(
        y=y,
        d_grouped=grad(grouped, "grouped"),
        d_w_gate=np.stack([grad(w, f"w_gate[{e}]") for e, w in enumerate(w_gate)]),
        d_w_up=np.stack([grad(w, f"w_up[{e}]") for e, w in enumerate(w_up)]),
        d_w_down=np.stack([grad(w, f"w_down[{e}]") for e, w in enumerate(w_down)]),
    )
    stored = Stored(
        grouped=host(grouped),
        w_gate=np.stack([host(w) for w in w_gate]),
        w_up=np.stack([host(w) for w in w_up]),
        w_down=np.stack([host(w) for w in w_down]),
        d_y=host(d_y),
    )
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return got, stored


def swigluoai_reference(stored: Stored, alpha: float, limit: float) -> Tensors:
    """The op with swigluoai in PyTorch float64: every expert on its real rows, gradients by autograd for the
    gradient `d_y` that arrives."""
    grouped, w_gate, w_up, w_down = (
        torch.from_numpy(array).requires_grad_(True)
        for array in (stored.grouped, stored.w_gate, stored.w_up, stored.w_down)
    )
    y = torch.zeros(stored.grouped.shape, dtype=torch.float64)
    for e, count in enumerate(COUNTS):
        rows = slice(OFFSETS[e], OFFSETS[e] + count)
        x = grouped[rows]
        gate = (x @ w_gate[e].T).clamp(max=limit)
        up = (x @ w_up[e].T).clamp(min=-limit, max=limit)
        y[rows] = ((up + 1.0) * (gate * torch.sigmoid(alpha * gate))) @ w_down[e].T
    (y * torch.from_numpy(stored.d_y)).sum().backward()
    return Tensors(
        y=y.detach().numpy(),
        d_grouped=grouped.grad.numpy(),
        d_w_gate=w_gate.grad.numpy(),
        d_w_up=w_up.grad.numpy(),
        d_w_down=w_down.grad.numpy(),
    )


def gate_and_up(stored: Stored) -> tuple[np.ndarray, np.ndarray]:
    """gate and up of every real row, both experts together."""
    gates, ups = [], []
    for e, count in enumerate(COUNTS):
        x = stored.grouped[OFFSETS[e] : OFFSETS[e] + count]
        gates.append(x @ stored.w_gate[e].T)
        ups.append(x @ stored.w_up[e].T)
    return np.concatenate(gates), np.concatenate(ups)


def assert_same_results(got: Tensors, expected: Tensors, what: str):
    for name in RESULTS:
        assert np.array_equal(getattr(got, name), getattr(expected, name)), f"{what}: {name} differs"


def test_keyword_constants_reach_the_op():
    alpha, limit = 1.0, 4.0
    got, stored = run_on_device(seed=2000, activation="swigluoai", alpha=alpha, limit=limit)
    expected = swigluoai_reference(stored, alpha, limit)

    gate, up = gate_and_up(stored)
    for name, share in (
        ("gate above the limit", (gate > limit).mean()),
        ("up above the limit", (up > limit).mean()),
        ("up below minus the limit", (up < -limit).mean()),
    ):
        assert share > 0.01, f"{name} in only {share:.2%} of the elements"
    with_defaults = swigluoai_reference(stored, alpha=1.702, limit=7.0)
    difference = np.linalg.norm(with_defaults.y - expected.y) / np.linalg.norm(expected.y)
    assert difference > 10.0 * MAX_REL_L2, "the inputs cannot tell these constants from the default ones"

    for name in RESULTS:
        result, reference = getattr(got, name), getattr(expected, name)
        rel_l2 = np.linalg.norm(result - reference) / np.linalg.norm(reference)
        assert rel_l2 <= MAX_REL_L2, f"{name}: relative L2 error {rel_l2:.2e} (limit {MAX_REL_L2:.1e})"
        assert_within_bf16_ulp(result, reference, name, MAX_ULP)


def test_default_activation_is_silu():
    default, _ = run_on_device(seed=2100)
    silu, _ = run_on_device(seed=2100, activation="silu")
    swigluoai, _ = run_on_device(seed=2100, activation="swigluoai")
    assert_same_results(default, silu, "a call without an activation against activation='silu'")
    assert not np.array_equal(silu.y, swigluoai.y), "the inputs cannot tell SiLU from swigluoai"


def test_default_swigluoai_constants_are_1_702_and_7():
    default, stored = run_on_device(seed=2200, activation="swigluoai")
    explicit, _ = run_on_device(seed=2200, activation="swigluoai", alpha=1.702, limit=7.0)
    other_alpha, _ = run_on_device(seed=2200, activation="swigluoai", alpha=1.5, limit=7.0)
    other_limit, _ = run_on_device(seed=2200, activation="swigluoai", alpha=1.702, limit=6.0)
    assert_same_results(default, explicit, "swigluoai without constants against alpha=1.702, limit=7.0")
    assert not np.array_equal(explicit.y, other_alpha.y), "the inputs cannot tell alpha 1.702 from 1.5"
    assert not np.array_equal(explicit.y, other_limit.y), "the inputs cannot tell limit 7 from 6"


def test_rejects_an_unknown_activation(expect_error):
    with expect_error(ValueError, "Unknown activation 'gelu'"):
        run_on_device(seed=1, activation="gelu")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
