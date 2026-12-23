# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Binding checks for the packed-SwiGLU ops: one call through each Python entry point.

`packed` is [.., R, 2*I] = [gate | up]; the ops read the two column halves in place:
    h        = silu(gate) * up
    dL/dgate = dL/dh * up * silu'(gate),   silu'(x) = s * (1 + x * (1 - s)),  s = sigmoid(x)
    dL/dup   = dL/dh * silu(gate)
Accuracy over shapes and every bf16 gate, program-cache hits, preallocated outputs and validation are tested in
tests/ops/swiglu_packed_op_test.cpp, which runs in the merge gate.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttml
from bf16_ulp import assert_each_within_bf16_ulp, assert_within_bf16_ulp
from tensor_helpers import as_stored, sigmoid, to_device, to_host

pytestmark = pytest.mark.requires_device

# The C++ suite's bounds: the forward's observed worst case is 1.24 ULP; both gradients are rounded to bf16 once.
MAX_ULP = 2.5
MAX_ULP_BACKWARD = 1.0
BATCH, SEQ, INNER = 1, 64, 64


def inputs(seed):
    rng = np.random.default_rng(seed)
    shape = (BATCH, 1, SEQ, INNER)
    return rng.uniform(-4.0, 4.0, shape), rng.uniform(-2.0, 2.0, shape), rng.uniform(-1.0, 1.0, shape)


def pack(gate, up):
    return np.concatenate([gate, up], axis=-1)


def assert_forward(got, gate, up, label):
    g, u = as_stored(gate), as_stored(up)
    assert_within_bf16_ulp(got, g * sigmoid(g) * u, label, MAX_ULP, MAX_ULP)


def assert_backward(got, gate, up, dh, label):
    g, u, d = as_stored(gate), as_stored(up), as_stored(dh)
    s = sigmoid(g)
    assert_each_within_bf16_ulp(
        got[..., :INNER], d * u * (s * (1.0 + g * (1.0 - s))), f"{label} dgate", MAX_ULP_BACKWARD
    )
    assert_each_within_bf16_ulp(got[..., INNER:], d * g * s, f"{label} dup", MAX_ULP_BACKWARD)


def test_forward_returns_and_fills_the_preallocated_output():
    gate, up, _ = inputs(seed=1)
    h = ttml.ops.metal.swiglu_packed_fw(to_device(pack(gate, up)).get_value())
    assert list(h.shape) == [BATCH, 1, SEQ, INNER]
    assert_forward(to_host(h), gate, up, "fw")

    preallocated = to_device(np.zeros((BATCH, 1, SEQ, INNER))).get_value()
    returned = ttml.ops.metal.swiglu_packed_fw(to_device(pack(gate, up)).get_value(), preallocated)
    assert_forward(to_host(returned), gate, up, "fw preallocated returned")
    assert_forward(to_host(preallocated), gate, up, "fw preallocated in place")


def test_backward_returns_and_fills_the_preallocated_grad():
    gate, up, dh = inputs(seed=2)
    dpacked = ttml.ops.metal.swiglu_packed_bw(to_device(pack(gate, up)).get_value(), to_device(dh).get_value())
    assert list(dpacked.shape) == [BATCH, 1, SEQ, 2 * INNER]
    assert_backward(to_host(dpacked), gate, up, dh, "bw")

    preallocated = to_device(np.zeros((BATCH, 1, SEQ, 2 * INNER))).get_value()
    returned = ttml.ops.metal.swiglu_packed_bw(
        to_device(pack(gate, up)).get_value(), to_device(dh).get_value(), preallocated
    )
    assert_backward(to_host(returned), gate, up, dh, "bw preallocated returned")
    assert_backward(to_host(preallocated), gate, up, dh, "bw preallocated in place")


def test_autograd_wrapper():
    """`ttml.ops.swiglu_packed.swiglu_packed` is the path LlamaMLP takes."""
    gate, up, _ = inputs(seed=3)
    packed = to_device(pack(gate, up))
    packed.set_requires_grad(True)

    out = ttml.ops.swiglu_packed.swiglu_packed(packed)
    assert_forward(out.to_numpy().astype(np.float64), gate, up, "autograd fw")
    out.backward(retain_graph=False)

    assert packed.is_grad_initialized(), "backward did not reach the packed input"
    ones = np.ones((BATCH, 1, SEQ, INNER))  # backward() seeds dL/dh with ones
    assert_backward(packed.get_grad_tensor().to_numpy().astype(np.float64), gate, up, ones, "autograd bw")


def test_errors_reach_python_as_runtime_error(expect_error):
    packed = to_device(np.zeros((1, 1, 32, 96)))  # halves of 1.5 tiles
    with expect_error(RuntimeError, "multiple of"):
        ttml.ops.metal.swiglu_packed_fw(packed.get_value())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
