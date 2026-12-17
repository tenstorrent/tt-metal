# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The MoE expert op against PyTorch autograd in float64.

`ttml.ops.moe.moe_ffn_swiglu_fw` runs every local expert on its own slot of the grouped buffer:
    y[slot e] = act(x @ w_gate[e].T, x @ w_up[e].T) @ w_down[e].T,   x = grouped[slot e]
with act(gate, up) = silu(gate) * up, or swigluoai: (clamp(up, -7, 7) + 1) * g * sigmoid(1.702 * g), g = min(gate, 7).
Its output, the gradient it sends to `grouped` and the gradients of the three weights of every expert are compared
with the same computation in PyTorch, run on the values the device holds.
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

TILE = 32

# gate, up and the activation are rounded to bf16 before the next matmul reads them, so a result differs from the
# float64 one by a few tenths of a percent of the tensor's size, whatever the element's own size. Two bounds per
# result: the relative L2 error, and the largest error in bf16 ULP at the largest expected value. Observed worst
# cases over the cases below, for both activations, are 4.3e-3 and 1.76 ULP.
MAX_REL_L2 = 7.0e-3
MAX_ULP = 3.0

# swigluoai's gradients jump at its clamp limits: a gate or up that bf16 rounding puts on the other side of a limit
# than float64 changes that element's gradient entirely, and PyTorch in bf16 differs from float64 in the same way.
# So no case leaves the side of a limit to rounding:
#   - a dense case draws gate and up with a standard deviation of 1, at least DENSE_MARGIN inside the limits;
#   - an exact case gives every real row a single 1.0, so its gate and up are a column of the weights, exact on
#     the device, with a standard deviation of 4: about 4% of the values lie beyond the limit on each side.
CLAMP_LIMIT = 7.0
ALPHA = 1.702
DENSE_STD = 1.0
DENSE_MARGIN = 1.0
EXACT_STD = 4.0

ACTIVATIONS = ("silu", "swigluoai")


@dataclass(frozen=True)
class Case:
    name: str
    hidden: int
    inter: int
    counts: tuple[int, ...]  # real rows per expert; 0 is an expert no token was routed to
    tail_tiles: int = 0  # unused tile-rows after the last slot, as in moe_group's worst-case buffer
    exact: bool = False  # every real row is a single 1.0: gate and up are exact and go beyond the clamp limits
    clamp_edges: bool = False  # give expert 0 gate and up values of exactly 7 and -7

    @property
    def offsets(self) -> list[int]:
        """Start row of every slot, plus the end of the last one. A slot is its expert's rows rounded up to a tile."""
        offsets = [0]
        for count in self.counts:
            offsets.append(offsets[-1] + -(-count // TILE) * TILE)
        return offsets

    @property
    def rows(self) -> int:
        return self.offsets[-1] + self.tail_tiles * TILE


CASES = [
    Case("small", hidden=64, inter=128, counts=(48, 16)),
    Case("uneven_with_empty_expert", hidden=64, inter=128, counts=(1, 0, 100, 33)),
    Case("unused_tail", hidden=64, inter=128, counts=(32, 16, 48), tail_tiles=5),
    Case("m31_expert", hidden=6144, inter=3072, counts=(128, 256)),
    Case("clamped_small", hidden=64, inter=128, counts=(48, 16), exact=True),
    Case("clamped_uneven_with_tail", hidden=64, inter=128, counts=(1, 0, 100, 33), tail_tiles=2, exact=True),
    Case("clamp_edges", hidden=64, inter=128, counts=(40, 24), exact=True, clamp_edges=True),
    Case("m31_expert_clamped", hidden=6144, inter=3072, counts=(128, 256), exact=True),
]


@dataclass
class Tensors:
    """One run's output and gradients: `y` and `d_grouped` are [rows, hidden], each weight gradient is a list with
    one [out, in] array per expert."""

    y: np.ndarray
    d_grouped: np.ndarray
    d_w_gate: list[np.ndarray]
    d_w_up: list[np.ndarray]
    d_w_down: list[np.ndarray]


@dataclass
class Stored:
    """The op's inputs as the device holds them, in float64."""

    grouped: np.ndarray  # [rows, hidden]
    w_gate: list[np.ndarray]  # per expert [inter, hidden]
    w_up: list[np.ndarray]  # per expert [inter, hidden]
    w_down: list[np.ndarray]  # per expert [hidden, inter]
    d_y: np.ndarray  # [rows, hidden], the gradient the op receives


def make_inputs(case: Case, seed: int):
    """Random inputs for `case`, laid out as moe_group and moe_ungroup's backward leave them: `grouped` is zero
    outside the real rows; `d_y` is zero in the padding rows of a slot and random elsewhere, the unused tail
    included. A real row is dense, or in an exact case a single 1.0 in a random column."""
    rng = np.random.default_rng(seed)
    experts, offsets = len(case.counts), case.offsets

    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    grouped = np.zeros((case.rows, case.hidden), np.float32)
    for e, count in enumerate(case.counts):
        rows = np.arange(offsets[e], offsets[e] + count)
        if case.exact:
            grouped[rows, rng.integers(0, case.hidden, size=count)] = 1.0
        else:
            grouped[rows] = normal(count, case.hidden)
    weight_std = np.float32(EXACT_STD if case.exact else DENSE_STD / np.sqrt(case.hidden))
    w_gate = normal(experts, case.inter, case.hidden) * weight_std
    w_up = normal(experts, case.inter, case.hidden) * weight_std
    w_down = normal(experts, case.hidden, case.inter) * np.float32(1.0 / np.sqrt(case.inter))
    d_y = normal(case.rows, case.hidden)
    for e, count in enumerate(case.counts):
        d_y[offsets[e] + count : offsets[e + 1]] = 0.0

    if case.clamp_edges:
        # Expert 0's first row is 7 in column 0 and zero elsewhere, and column 0 of its gate and up weights holds
        # 1, -1 and 0.5: that row's gate and up are exactly 7, -7 or 3.5, in every pair of signs.
        grouped[0] = 0.0
        grouped[0, 0] = CLAMP_LIMIT
        w_gate[0, :, 0] = np.resize(np.array([1.0, 1.0, -1.0, -1.0, 0.5], np.float32), case.inter)
        w_up[0, :, 0] = np.resize(np.array([1.0, -1.0, 1.0, -1.0, 0.5], np.float32), case.inter)
    return grouped, w_gate, w_up, w_down, d_y


def run_on_device(
    case: Case, seed: int, activation: str = "silu", alpha: float = ALPHA, limit: float = CLAMP_LIMIT
) -> tuple[Tensors, Stored]:
    """Run the op forward and backward on `case`; returns its results and the inputs as stored."""
    grouped_np, w_gate_np, w_up_np, w_down_np, d_y_np = make_inputs(case, seed)

    def host(tensor):
        array = tensor.to_numpy().astype(np.float64)
        return array.reshape(array.shape[-2:])

    grouped = to_device(grouped_np[None, None], requires_grad=True)
    offsets = ttml.autograd.Tensor.from_numpy(
        np.asarray(case.offsets, np.uint32), layout=ttnn.Layout.ROW_MAJOR, new_type=ttnn.DataType.UINT32
    )
    assert offsets.to_numpy().reshape(-1).tolist() == case.offsets, "the offsets did not reach the device intact"
    w_gate, w_up, w_down = (
        [to_device(w[None, None], requires_grad=True) for w in stack] for stack in (w_gate_np, w_up_np, w_down_np)
    )
    d_y = to_device(d_y_np[None, None])

    out = ttml.ops.moe.moe_ffn_swiglu_fw(
        grouped, offsets.get_value(NATIVE), w_gate, w_up, w_down, activation, alpha, limit
    )
    y = host(out)
    out.set_grad_from_tensor(d_y)
    out.backward(retain_graph=False)

    def grad(tensor, what):
        assert tensor.is_grad_initialized(), f"backward did not reach {what}"
        return host(tensor.get_grad_tensor())

    got = Tensors(
        y=y,
        d_grouped=grad(grouped, "grouped"),
        d_w_gate=[grad(w, f"w_gate[{e}]") for e, w in enumerate(w_gate)],
        d_w_up=[grad(w, f"w_up[{e}]") for e, w in enumerate(w_up)],
        d_w_down=[grad(w, f"w_down[{e}]") for e, w in enumerate(w_down)],
    )
    stored = Stored(
        grouped=host(grouped),
        w_gate=[host(w) for w in w_gate],
        w_up=[host(w) for w in w_up],
        w_down=[host(w) for w in w_down],
        d_y=host(d_y),
    )
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return got, stored


def glu(gate: torch.Tensor, up: torch.Tensor, activation: str, alpha: float, limit: float) -> torch.Tensor:
    if activation == "silu":
        return torch.nn.functional.silu(gate) * up
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1.0) * (gate * torch.sigmoid(alpha * gate))


def reference(
    case: Case, stored: Stored, activation: str = "silu", alpha: float = ALPHA, limit: float = CLAMP_LIMIT
) -> Tensors:
    """The op in PyTorch float64: every expert on its real rows, gradients by autograd for the upstream `d_y`."""
    grouped = torch.from_numpy(stored.grouped).requires_grad_(True)
    w_gate, w_up, w_down = (
        [torch.from_numpy(w).requires_grad_(True) for w in stack]
        for stack in (stored.w_gate, stored.w_up, stored.w_down)
    )
    y = torch.zeros(stored.grouped.shape, dtype=torch.float64)
    for e, count in enumerate(case.counts):
        if count == 0:
            continue
        rows = slice(case.offsets[e], case.offsets[e] + count)
        x = grouped[rows]
        y[rows] = glu(x @ w_gate[e].T, x @ w_up[e].T, activation, alpha, limit) @ w_down[e].T
    (y * torch.from_numpy(stored.d_y)).sum().backward()

    def grad(tensor):
        return np.zeros(tensor.shape) if tensor.grad is None else tensor.grad.numpy()

    return Tensors(
        y=y.detach().numpy(),
        d_grouped=grad(grouped),
        d_w_gate=[grad(w) for w in w_gate],
        d_w_up=[grad(w) for w in w_up],
        d_w_down=[grad(w) for w in w_down],
    )


def gate_and_up(case: Case, stored: Stored) -> tuple[np.ndarray, np.ndarray]:
    """gate and up of every real row, all experts together."""
    gates, ups = [], []
    for e, count in enumerate(case.counts):
        x = stored.grouped[case.offsets[e] : case.offsets[e] + count]
        gates.append(x @ stored.w_gate[e].T)
        ups.append(x @ stored.w_up[e].T)
    return np.concatenate(gates), np.concatenate(ups)


def outside_real_rows(case: Case) -> np.ndarray:
    """Mask over the buffer's rows: True for the padding inside a slot and for the unused tail."""
    mask = np.ones(case.rows, bool)
    for e, count in enumerate(case.counts):
        mask[case.offsets[e] : case.offsets[e] + count] = False
    return mask


@pytest.fixture(
    scope="module",
    params=[(case, activation) for activation in ACTIVATIONS for case in CASES],
    ids=lambda param: f"{param[0].name}-{param[1]}",
)
def run(request):
    """One forward and backward of the op per case and activation, with the PyTorch result for the same stored
    inputs."""
    case, activation = request.param
    got, stored = run_on_device(case, seed=1000 + CASES.index(case), activation=activation)
    return case, got, reference(case, stored, activation), stored


def assert_close(got, expected, label):
    rel_l2 = np.linalg.norm(got - expected) / np.linalg.norm(expected)
    assert rel_l2 <= MAX_REL_L2, f"{label}: relative L2 error {rel_l2:.2e} (limit {MAX_REL_L2:.1e})"
    assert_within_bf16_ulp(got, expected, label, MAX_ULP)


class TestAgainstPyTorch:
    def test_output(self, run):
        case, got, expected, _ = run
        assert_close(got.y, expected.y, f"{case.name} y")

    def test_gradient_of_grouped(self, run):
        case, got, expected, _ = run
        assert_close(got.d_grouped, expected.d_grouped, f"{case.name} d_grouped")

    @pytest.mark.parametrize("weight", ["d_w_gate", "d_w_up", "d_w_down"])
    def test_weight_gradients(self, run, weight):
        case, got, expected, _ = run
        for e, count in enumerate(case.counts):
            if count:
                assert_close(getattr(got, weight)[e], getattr(expected, weight)[e], f"{case.name} {weight}[{e}]")

    @pytest.mark.parametrize("weight", ["d_w_gate", "d_w_up", "d_w_down"])
    def test_expert_without_tokens_gets_zero_gradients(self, run, weight):
        case, got, _, _ = run
        if 0 not in case.counts:
            pytest.skip("every expert of this case has tokens")
        for e, count in enumerate(case.counts):
            if count == 0:
                assert not getattr(got, weight)[e].any(), f"{case.name} {weight}[{e}] is not zero"

    def test_rows_without_a_token_stay_zero(self, run):
        case, got, _, _ = run
        unused = outside_real_rows(case)
        if not unused.any():
            pytest.skip("every row of this case holds a token")
        assert not got.y[unused].any(), f"{case.name}: y is not zero in padding or tail rows"
        assert not got.d_grouped[unused].any(), f"{case.name}: d_grouped is not zero in padding or tail rows"


class TestInputs:
    """The inputs have to exercise both clamps of swigluoai, or a missing clamp would pass unnoticed, without
    leaving the side of a limit to bf16 rounding."""

    def test_dense_cases_stay_inside_the_clamp(self, run):
        case, _, _, stored = run
        if case.exact:
            pytest.skip("only dense cases keep away from the limits")
        gate, up = gate_and_up(case, stored)
        largest = max(np.abs(gate).max(), np.abs(up).max())
        assert largest <= CLAMP_LIMIT - DENSE_MARGIN, f"{case.name}: a gate or up of {largest:.3f} is near a limit"

    def test_exact_cases_go_beyond_the_clamp(self, run):
        case, _, _, stored = run
        if not case.exact:
            pytest.skip("only exact cases go beyond the limits")
        gate, up = gate_and_up(case, stored)
        for name, share in (
            ("gate above the limit", (gate > CLAMP_LIMIT).mean()),
            ("up above the limit", (up > CLAMP_LIMIT).mean()),
            ("up below minus the limit", (up < -CLAMP_LIMIT).mean()),
        ):
            assert share > 0.01, f"{case.name}: {name} in only {share:.2%} of the elements"

    def test_clamp_edges_case_hits_the_limit_exactly(self, run):
        case, _, _, stored = run
        if not case.clamp_edges:
            pytest.skip("only the clamp_edges case sets exact values")
        gate, up = gate_and_up(case, stored)
        for name, array, value in (
            ("gate", gate, CLAMP_LIMIT),
            ("up", up, CLAMP_LIMIT),
            ("up", up, -CLAMP_LIMIT),
        ):
            assert (array[0] == value).any(), f"{case.name}: no {name} element is exactly {value}"


class TestConstants:
    """alpha and limit reach both kernels through the op."""

    def test_other_constants_match_pytorch(self):
        alpha, limit = 1.0, 4.0
        case = Case("other_constants", hidden=64, inter=128, counts=(48, 16), exact=True)
        got, stored = run_on_device(case, seed=2000, activation="swigluoai", alpha=alpha, limit=limit)
        expected = reference(case, stored, "swigluoai", alpha, limit)

        gate, up = gate_and_up(case, stored)
        assert (gate > limit).mean() > 0.01 and (np.abs(up) > limit).mean() > 0.01, "no value beyond the limit"
        with_defaults = reference(case, stored, "swigluoai")
        difference = np.linalg.norm(with_defaults.y - expected.y) / np.linalg.norm(expected.y)
        assert difference > 10.0 * MAX_REL_L2, "the case cannot tell these constants from the default ones"

        assert_close(got.y, expected.y, "y")
        assert_close(got.d_grouped, expected.d_grouped, "d_grouped")
        for weight in ("d_w_gate", "d_w_up", "d_w_down"):
            for e in range(len(case.counts)):
                assert_close(getattr(got, weight)[e], getattr(expected, weight)[e], f"{weight}[{e}]")

    def test_rejects_an_unknown_activation(self, expect_error):
        with expect_error(ValueError, "Unknown activation 'gelu'"):
            run_on_device(CASES[0], seed=1, activation="gelu")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
