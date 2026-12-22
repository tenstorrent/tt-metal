# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of the Python bindings of the swigluoai activation: its elementwise forward op and its gradients. The
accuracy sweeps, the program-cache checks and the in-place outputs are in tests/ops/swigluoai_op_test.cpp.

`ttml.ops.metal.swigluoai_elemwise_fw(gate, up, alpha, limit)` computes, element by element:
    h = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g),   g = min(gate, limit)
`ttml.ops.metal.swiglu_elemwise_bw(gate, up, dL_dh, "swigluoai", alpha, limit)` returns, with u = clamp(up) and
a(x) = x * sigmoid(alpha * x):
    dL/dgate = dL/dh * (u + 1) * a'(g)   where gate <= limit, else 0
    dL/dup   = dL/dh * a(g)              where -limit <= up <= limit, else 0
"""

from __future__ import annotations

import numpy as np
import pytest

import ttml
from bf16_ulp import assert_each_within_bf16_ulp
from tensor_helpers import as_stored, sigmoid, to_device, to_host

pytestmark = pytest.mark.requires_device

# The bindings' defaults, which are MiniMax-M3's constants.
DEFAULT_ALPHA = 1.702
DEFAULT_LIMIT = 7.0
# Other constants, so that a binding that dropped its arguments would fail.
ALPHA = 1.0
LIMIT = 10.0

# The result is rounded to bf16 once from fp32, so every element is within 1 ULP; a correctly rounded one is
# within 0.5.
MAX_ULP = 1.0

# (batch, S, I): a shape that is not whole tiles.
SHAPE = (1, 40, 150)


def reference(gate, up, alpha=ALPHA, limit=LIMIT):
    g = np.minimum(gate, limit)
    return (np.clip(up, -limit, limit) + 1.0) * g * sigmoid(alpha * g)


def reference_backward(gate, up, dh, alpha=ALPHA, limit=LIMIT):
    """(dL/dgate, dL/dup) in float64."""
    g = np.minimum(gate, limit)
    s, t = sigmoid(alpha * g), sigmoid(-alpha * g)
    dgate = np.where(gate <= limit, dh * (np.clip(up, -limit, limit) + 1.0) * (s * (1.0 + alpha * g * t)), 0.0)
    dup = np.where((up >= -limit) & (up <= limit), dh * g * s, 0.0)
    return dgate, dup


def inputs(seed, shape=SHAPE, span=12.0):
    """gate, up and dL/dh. gate and up are uniform in [-span, span]: with span above the limit, both clamps are hit
    on both sides."""
    rng = np.random.default_rng(seed)
    batch, seq, inner = shape
    shape = (batch, 1, seq, inner)
    return rng.uniform(-span, span, shape), rng.uniform(-span, span, shape), rng.uniform(-1.0, 1.0, shape)


def assert_forward(got, gate, up, label, alpha=ALPHA, limit=LIMIT):
    assert_each_within_bf16_ulp(got, reference(as_stored(gate), as_stored(up), alpha, limit), label, MAX_ULP)


def assert_backward(got, gate, up, dh, label, alpha=ALPHA, limit=LIMIT):
    expected = reference_backward(as_stored(gate), as_stored(up), as_stored(dh), alpha, limit)
    for name, got_one, expected_one in zip(("dgate", "dup"), got, expected):
        assert_each_within_bf16_ulp(to_host(got_one), expected_one, f"{label} {name}", MAX_ULP)


class TestForward:
    def test_matches_reference(self):
        gate, up, _ = inputs(seed=100)
        h = ttml.ops.metal.swigluoai_elemwise_fw(to_device(gate).get_value(), to_device(up).get_value(), ALPHA, LIMIT)
        assert list(h.shape) == list(gate.shape)
        assert_forward(to_host(h), gate, up, "fw")

    def test_writes_into_preallocated_output(self):
        gate, up, _ = inputs(seed=3)
        preallocated = to_device(np.zeros(gate.shape)).get_value()
        returned = ttml.ops.metal.swigluoai_elemwise_fw(
            to_device(gate).get_value(), to_device(up).get_value(), ALPHA, LIMIT, preallocated
        )
        assert_forward(to_host(returned), gate, up, "fw preallocated returned")
        assert_forward(to_host(preallocated), gate, up, "fw preallocated in place")


class TestBackward:
    def test_matches_reference(self):
        gate, up, dh = inputs(seed=200)
        got = ttml.ops.metal.swiglu_elemwise_bw(
            to_device(gate).get_value(), to_device(up).get_value(), to_device(dh).get_value(), "swigluoai", ALPHA, LIMIT
        )
        assert_backward(got, gate, up, dh, "bw")

    def test_silu_is_the_default_activation(self):
        """Without an activation, and with "silu" next to constants it must not read, the op is SiLU gating."""
        gate, up, dh = inputs(seed=9, span=4.0)
        devices = [to_device(a).get_value() for a in (gate, up, dh)]
        g, u, d = as_stored(gate), as_stored(up), as_stored(dh)
        s = sigmoid(g)
        for label, got in (
            ("silu default", ttml.ops.metal.swiglu_elemwise_bw(*devices)),
            ("silu named", ttml.ops.metal.swiglu_elemwise_bw(*devices, "silu", ALPHA, LIMIT)),
        ):
            dgate, dup = (to_host(t) for t in got)
            assert_each_within_bf16_ulp(dgate, d * u * (s * (1.0 + g * (1.0 - s))), f"{label} dgate", MAX_ULP)
            assert_each_within_bf16_ulp(dup, d * g * s, f"{label} dup", MAX_ULP)


class TestDefaults:
    def test_the_constants_default_to_the_models(self):
        gate, up, dh = inputs(seed=9)
        devices = [to_device(a).get_value() for a in (gate, up, dh)]
        h = ttml.ops.metal.swigluoai_elemwise_fw(devices[0], devices[1])
        assert_forward(to_host(h), gate, up, "fw default constants", DEFAULT_ALPHA, DEFAULT_LIMIT)
        got = ttml.ops.metal.swiglu_elemwise_bw(*devices, "swigluoai")
        assert_backward(got, gate, up, dh, "bw default constants", DEFAULT_ALPHA, DEFAULT_LIMIT)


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

    def test_rejects_fp32_inputs(self, expect_error):
        gate = to_device(np.zeros((1, 1, 32, 32)), dtype="fp32").get_value(ttml.autograd.PreferredPrecision.NATIVE)
        with expect_error(RuntimeError, "unsupported dtype"):
            ttml.ops.metal.swigluoai_elemwise_fw(gate, gate, ALPHA, LIMIT)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
