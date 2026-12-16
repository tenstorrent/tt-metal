# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the swigluoai activation: its elementwise forward op and its gradients.

`ttml.ops.metal.swigluoai_elemwise_fw(gate, up, alpha, limit)` computes, element by element:
    h = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g),   g = min(gate, limit)
`ttml.ops.metal.swiglu_elemwise_bw(gate, up, dL_dh, "swigluoai", alpha, limit)` returns, with u = clamp(up) and
a(x) = x * sigmoid(alpha * x):
    dL/dgate = dL/dh * (u + 1) * a'(g)   where gate <= limit, else 0
    dL/dup   = dL/dh * a(g)              where -limit <= up <= limit, else 0
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

import ttnn
import ttml
from bf16_ulp import assert_each_within_bf16_ulp, bf16_spacing
from tensor_helpers import as_stored, sigmoid, to_device, to_host

pytestmark = pytest.mark.requires_device

# MiniMax-M3's constants.
ALPHA = 1.702
LIMIT = 7.0

# The result is rounded to bf16 once from fp32, so every element is within 1 ULP; a correctly rounded one is
# within 0.5.
MAX_ULP = 1.0

BF16_MAX = 3.3895313892515355e38
BF16_MIN_NORMAL = 2.0**-126

# (batch, S, I). A row goes through the kernels in blocks of four tiles: I/32 of 1..3 is a short block alone, 4 a
# full one, I=512 many full ones, and (1, 40, 150) a full block followed by a short one in a shape that is not whole
# tiles; (2, 2048, 128) is the only case with batch > 1; 131 tile-rows of I=32 are split unevenly over the cores of
# an 11x10 and a 13x10 grid, so both compute groups run.
SHAPES = [
    (1, 32, 32),
    (1, 64, 64),
    (1, 32, 96),
    (1, 128, 128),
    (1, 64, 512),
    (1, 40, 150),
    (2, 2048, 128),
    (1, 4192, 32),
]


def reference(gate, up, alpha=ALPHA, limit=LIMIT):
    g = np.minimum(gate, limit)
    with np.errstate(over="ignore"):
        return (np.clip(up, -limit, limit) + 1.0) * g * sigmoid(alpha * g)


def reference_backward(gate, up, dh, alpha=ALPHA, limit=LIMIT):
    """(dL/dgate, dL/dup) in float64. Both are zero where alpha * gate is below -131.75, the routine's convention
    for a sigmoid too small to hold; gate = -inf gives NaN, as -inf * 0."""
    g = np.minimum(gate, limit)
    with np.errstate(over="ignore", invalid="ignore"):
        s, t = sigmoid(alpha * g), sigmoid(-alpha * g)
        dgate = np.where(gate <= limit, dh * (np.clip(up, -limit, limit) + 1.0) * (s * (1.0 + alpha * g * t)), 0.0)
        dup = np.where((up >= -limit) & (up <= limit), dh * g * s, 0.0)
    vanished = np.isfinite(gate) & (alpha * gate < -131.75)
    return np.where(vanished, 0.0, dgate), np.where(vanished, 0.0, dup)


def inputs(batch, seq, inner, seed, span=12.0):
    """gate and up uniform in [-span, span]: with span above the limit, both clamps are hit on both sides."""
    rng = np.random.default_rng(seed)
    shape = (batch, 1, seq, inner)
    return rng.uniform(-span, span, shape), rng.uniform(-span, span, shape)


def run(gate, up, alpha=ALPHA, limit=LIMIT, preallocated=None):
    args = [to_device(gate).get_value(), to_device(up).get_value(), alpha, limit]
    if preallocated is not None:
        args.append(preallocated)
    return ttml.ops.metal.swigluoai_elemwise_fw(*args)


def assert_forward(got, gate, up, label, alpha=ALPHA, limit=LIMIT):
    assert_each_within_bf16_ulp(got, reference(as_stored(gate), as_stored(up), alpha, limit), label, MAX_ULP)


class TestForward:
    @pytest.mark.parametrize("batch,seq,inner", SHAPES)
    def test_matches_reference(self, batch, seq, inner):
        gate, up = inputs(batch, seq, inner, seed=100 + inner)
        h = run(gate, up)
        assert list(h.shape) == [batch, 1, seq, inner]
        assert_forward(to_host(h), gate, up, f"fw {batch}x{seq}x{inner}")

    # Each pair builds its own program: alpha and limit are constants of the compute kernel.
    @pytest.mark.parametrize("alpha,limit", [(1.0, 10.0), (0.5, 3.0), (4.0, 1.5)])
    def test_other_constants(self, alpha, limit):
        gate, up = inputs(1, 128, 128, seed=7, span=2.0 * limit)
        h = run(gate, up, alpha, limit)
        assert_forward(to_host(h), gate, up, f"fw alpha={alpha} limit={limit}", alpha, limit)

    def test_values_at_the_limit(self):
        """gate and up exactly at the limit and one bf16 step to either side of it."""
        edge = np.array([LIMIT, 6.96875, 7.03125, -LIMIT, -6.96875, -7.03125, 0.0, -1.0], np.float64)
        gate = np.tile(np.repeat(edge, len(edge)), 16).reshape(1, 1, 32, 32)
        up = np.tile(np.tile(edge, len(edge)), 16).reshape(1, 1, 32, 32)
        assert_forward(to_host(run(gate, up)), gate, up, "fw at the limit")

    def test_writes_into_preallocated_output(self):
        gate, up = inputs(1, 64, 64, seed=3)
        preallocated = to_device(np.zeros((1, 1, 64, 64))).get_value()
        returned = run(gate, up, preallocated=preallocated)
        assert_forward(to_host(returned), gate, up, "fw preallocated returned")
        assert_forward(to_host(preallocated), gate, up, "fw preallocated in place")

    @pytest.mark.parametrize("target", ["gate", "up"])
    def test_result_can_replace_an_input(self, target):
        gate, up = inputs(1, 64, 96, seed=5)
        gate_dev, up_dev = to_device(gate).get_value(), to_device(up).get_value()
        destination = gate_dev if target == "gate" else up_dev
        ttml.ops.metal.swigluoai_elemwise_fw(gate_dev, up_dev, ALPHA, LIMIT, destination)
        assert_forward(to_host(destination), gate, up, f"fw over {target}")


def run_backward(gate, up, dh, activation="swigluoai"):
    dgate, dup = ttml.ops.metal.swiglu_elemwise_bw(
        to_device(gate).get_value(), to_device(up).get_value(), to_device(dh).get_value(), activation, ALPHA, LIMIT
    )
    return to_host(dgate), to_host(dup)


class TestBackward:
    @pytest.mark.parametrize("batch,seq,inner", SHAPES)
    def test_matches_reference(self, batch, seq, inner):
        gate, up = inputs(batch, seq, inner, seed=200 + inner)
        dh = np.random.default_rng(300 + inner).uniform(-1.0, 1.0, gate.shape)
        dgate, dup = run_backward(gate, up, dh)
        expected_dgate, expected_dup = reference_backward(as_stored(gate), as_stored(up), as_stored(dh))
        assert_each_within_bf16_ulp(dgate, expected_dgate, f"bw {batch}x{seq}x{inner} dgate", MAX_ULP)
        assert_each_within_bf16_ulp(dup, expected_dup, f"bw {batch}x{seq}x{inner} dup", MAX_ULP)

    def test_no_gradient_through_a_clamped_value(self):
        """gate and up at the limit, where the gradient still passes, and one bf16 step past it, where it is
        zero."""
        edge = np.array([LIMIT, 6.96875, 7.03125, -LIMIT, -6.96875, -7.03125, 0.0, -1.0], np.float64)
        gate = np.tile(np.repeat(edge, len(edge)), 16).reshape(1, 1, 32, 32)
        up = np.tile(np.tile(edge, len(edge)), 16).reshape(1, 1, 32, 32)
        dh = np.full(gate.shape, 0.75)
        dgate, dup = run_backward(gate, up, dh)
        expected_dgate, expected_dup = reference_backward(gate, up, dh)
        assert_each_within_bf16_ulp(dgate, expected_dgate, "bw at the limit dgate", MAX_ULP)
        assert_each_within_bf16_ulp(dup, expected_dup, "bw at the limit dup", MAX_ULP)
        assert not dgate[gate > LIMIT].any() and dgate[(gate == LIMIT) & (up != -1.0)].all()
        assert not dup[np.abs(up) > LIMIT].any() and dup[(np.abs(up) == LIMIT) & (gate != 0.0)].all()

    def test_silu_through_the_same_op(self):
        """The op's default activation is still SiLU gating."""
        gate, up = inputs(1, 64, 96, seed=9, span=4.0)
        dh = np.random.default_rng(10).uniform(-1.0, 1.0, gate.shape)
        dgate, dup = run_backward(gate, up, dh, activation="silu")
        g, u, d = as_stored(gate), as_stored(up), as_stored(dh)
        s = sigmoid(g)
        assert_each_within_bf16_ulp(dgate, d * u * (s * (1.0 + g * (1.0 - s))), "silu dgate", MAX_ULP)
        assert_each_within_bf16_ulp(dup, d * g * s, "silu dup", MAX_ULP)


class TestEveryBf16Gate:
    """Every one of the 65536 bf16 bit patterns as the gate, against one up value at a time. This reaches what
    random gates do not: the clamp of the exponent, the underflow of exp(-alpha * |gate|), the 2^64-scaled products
    for very negative gates, results below the smallest normal, and infinite and NaN gates."""

    UPS = [1.0, -0.5, 3.0, LIMIT, -LIMIT, 300.0, -1.0, BF16_MAX, -BF16_MAX, BF16_MIN_NORMAL, np.inf, -np.inf, np.nan]

    @pytest.mark.parametrize("up_value", UPS, ids=lambda v: f"up={v:g}")
    def test_every_gate(self, up_value):
        bits = np.arange(1 << 16, dtype=np.uint16).reshape(1, 1, 256, 256)
        gate_dev = ttml.autograd.Tensor.from_numpy(
            bits.view(ml_dtypes.bfloat16), layout=ttnn.Layout.TILE, new_type=ttnn.DataType.BFLOAT16
        )
        up_dev = ttml.autograd.Tensor.from_numpy(
            np.full(bits.shape, up_value, np.float32).astype(ml_dtypes.bfloat16),
            layout=ttnn.Layout.TILE,
            new_type=ttnn.DataType.BFLOAT16,
        )
        # What the device holds decides the expected value: a NaN may have been stored as an infinity.
        gate = to_host(gate_dev.get_value())
        up = to_host(up_dev.get_value())
        got = to_host(ttml.ops.metal.swigluoai_elemwise_fw(gate_dev.get_value(), up_dev.get_value(), ALPHA, LIMIT))

        # NaN for a NaN input and for gate = -inf (as -inf * 0); a bf16 DEST stores a NaN as +inf, so both count.
        expect_nan = np.isnan(gate) | np.isnan(up) | (gate == -np.inf)
        got_nan = np.isnan(got) | (got == np.inf)
        assert (got_nan == expect_nan).all(), (
            f"up={up_value}: NaN expected at {int(expect_nan.sum())} gates, got at {int(got_nan.sum())}; "
            f"first difference at gate {gate[got_nan != expect_nan][:4]}"
        )

        ok = ~expect_nan
        finite_gate = np.where(ok, gate, 0.0)
        finite_up = np.where(ok, up, 0.0)
        expected = reference(finite_gate, finite_up)
        with np.errstate(invalid="ignore"):
            ulp = np.abs(got - expected) / bf16_spacing(expected)
        within = ulp <= MAX_ULP
        # A result below the smallest normal is flushed to zero, and a subnormal gate may be read as zero.
        within |= (got == 0.0) & (np.abs(expected) < BF16_MIN_NORMAL)
        subnormal_gate = (finite_gate != 0.0) & (np.abs(finite_gate) < BF16_MIN_NORMAL)
        within |= subnormal_gate & (got == 0.0)
        bad = ok & ~within
        assert not bad.any(), (
            f"up={up_value}: {int(bad.sum())} gates off by more than {MAX_ULP} ULP; worst {np.nanmax(ulp[bad]):.2f} "
            f"at gate {gate[bad][np.nanargmax(ulp[bad])]} (got {got[bad][np.nanargmax(ulp[bad])]}, "
            f"expected {expected[bad][np.nanargmax(ulp[bad])]})"
        )

    # (dL/dh, up): ordinary values, up at and past the limit, up + 1 = 0, the largest dL/dh against the smallest
    # up + 1, and the smallest and largest bf16 on either operand.
    PAIRS = [
        (1.0, 1.0),
        (-0.5, 3.0),
        (1.0, LIMIT),
        (1.0, -LIMIT),
        (1.0, 7.03125),
        (1.0, -7.03125),
        (1.0, -1.0),
        (BF16_MAX, -0.99609375),
        (BF16_MAX, 1.0),
        (BF16_MIN_NORMAL, 1.0),
        (4.0, BF16_MIN_NORMAL),
    ]

    @pytest.mark.parametrize("dh_value,up_value", PAIRS, ids=lambda v: f"{v:g}")
    def test_every_gate_backward(self, dh_value, up_value):
        bits = np.arange(1 << 16, dtype=np.uint16).reshape(1, 1, 256, 256)
        gate_dev = ttml.autograd.Tensor.from_numpy(
            bits.view(ml_dtypes.bfloat16), layout=ttnn.Layout.TILE, new_type=ttnn.DataType.BFLOAT16
        )
        up_dev, dh_dev = to_device(np.full(bits.shape, up_value)), to_device(np.full(bits.shape, dh_value))
        gate, up, dh = (to_host(t.get_value()) for t in (gate_dev, up_dev, dh_dev))
        results = ttml.ops.metal.swiglu_elemwise_bw(
            gate_dev.get_value(), up_dev.get_value(), dh_dev.get_value(), "swigluoai", ALPHA, LIMIT
        )
        # A subnormal gate may be read as zero: either reading is accepted.
        flushed_gate = np.where(np.abs(gate) < BF16_MIN_NORMAL, 0.0, gate)
        for name, got, expected, flushed in zip(
            ("dgate", "dup"),
            (to_host(r) for r in results),
            reference_backward(gate, up, dh),
            reference_backward(flushed_gate, up, dh),
        ):
            ok = matches_bf16(got, expected) | matches_bf16(got, flushed)
            assert ok.all(), (
                f"dL/dh={dh_value}, up={up_value}: {name} off at {int((~ok).sum())} gates, first at gate "
                f"{gate[~ok][:4]} (got {got[~ok][:4]}, expected {expected[~ok][:4]})"
            )


def matches_bf16(got, expected):
    """Per element: whether `got` is `expected` rounded to bf16 within MAX_ULP, as a bf16 DEST stores it: NaN as
    +inf, the infinity of an overflow, zero for a result below the smallest normal."""
    expect_nan = np.isnan(expected)
    finite = np.where(np.isfinite(expected), expected, 0.0)
    same_sign_inf = np.isinf(got) & (np.sign(got) == np.sign(finite))
    with np.errstate(invalid="ignore"):
        ok = np.abs(got - finite) / bf16_spacing(finite) <= MAX_ULP
    ok |= (got == 0.0) & (np.abs(finite) < BF16_MIN_NORMAL)
    ok |= same_sign_inf & (np.abs(finite) >= BF16_MAX * (1.0 - 2.0**-9))
    ok = np.where(np.abs(finite) >= BF16_MAX * (1.0 + 2.0**-9), same_sign_inf, ok)
    return np.where(expect_nan, np.isnan(got) | (got == np.inf), ok)


class TestProgramCache:
    """A second launch of a shape hits the cached program, so only override_runtime_arguments hands the kernels the
    new buffer addresses. Every launch's tensors stay alive until the end so a later one cannot land at an earlier
    one's address."""

    def test_reads_the_new_buffers(self):
        alive = []
        for seed in (1, 2):
            gate, up = inputs(1, 64, 64, seed=seed)
            gate_dev, up_dev = to_device(gate), to_device(up)
            h = ttml.ops.metal.swigluoai_elemwise_fw(gate_dev.get_value(), up_dev.get_value(), ALPHA, LIMIT)
            alive.append((gate_dev, up_dev, h))
            assert_forward(to_host(h), gate, up, f"fw relaunch seed={seed}")


class TestValidation:
    def test_rejects_an_up_of_another_shape(self, expect_error):
        gate = to_device(np.zeros((1, 1, 32, 64))).get_value()
        up = to_device(np.zeros((1, 1, 32, 32))).get_value()
        with expect_error(RuntimeError, "up shape"):
            ttml.ops.metal.swigluoai_elemwise_fw(gate, up, ALPHA, LIMIT)

    @pytest.mark.parametrize(
        "alpha,limit,message",
        [
            (0.0, LIMIT, "alpha must be in"),
            (65.0, LIMIT, "alpha must be in"),
            (ALPHA, -1.0, "limit must be positive"),
            (ALPHA, 8192.0, "limit must be positive and at most"),
        ],
    )
    def test_rejects_constants_outside_their_range(self, alpha, limit, message, expect_error):
        tensor = to_device(np.zeros((1, 1, 32, 32))).get_value()
        with expect_error(RuntimeError, message):
            ttml.ops.metal.swigluoai_elemwise_fw(tensor, tensor, alpha, limit)
        with expect_error(RuntimeError, message):
            ttml.ops.metal.swiglu_elemwise_bw(tensor, tensor, tensor, "swigluoai", alpha, limit)

    def test_rejects_an_unknown_activation(self, expect_error):
        tensor = to_device(np.zeros((1, 1, 32, 32))).get_value()
        with expect_error(ValueError, "Unknown activation 'gelu'"):
            ttml.ops.metal.swiglu_elemwise_bw(tensor, tensor, tensor, "gelu")

    def test_the_constants_default_to_the_models(self):
        gate, up = inputs(1, 32, 64, seed=9)
        h = ttml.ops.metal.swigluoai_elemwise_fw(to_device(gate).get_value(), to_device(up).get_value())
        assert_forward(to_host(h), gate, up, "fw default constants")

    def test_rejects_fp32_inputs(self, expect_error):
        gate = to_device(np.zeros((1, 1, 32, 32)), dtype="fp32").get_value(ttml.autograd.PreferredPrecision.NATIVE)
        with expect_error(RuntimeError, "unsupported dtype"):
            ttml.ops.metal.swigluoai_elemwise_fw(gate, gate, ALPHA, LIMIT)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
