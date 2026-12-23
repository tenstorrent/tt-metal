# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The Python binding of the SwiGLU MLP op, ``ttml.ops.swiglu.swiglu(tensor, w1, w2, w3, dropout_prob, activation,
alpha, limit)``. The op's numerics for both activations are in tests/ops/swiglu_op_test.cpp; this file checks that the
binding's arguments and defaults reach the op.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttml
from tensor_helpers import as_stored, relative_l2, swigluoai, to_device

pytestmark = pytest.mark.requires_device

# x [1, 1, S, D]; w1 and w3 [H, D], w2 [D, H], the LinearLayer convention.
S, D, H = 32, 64, 64


@pytest.fixture(scope="module")
def inputs():
    """Host arrays and their device tensors. x @ w1.T and x @ w3.T have a standard deviation of about 4, so they cross
    the limit of 4 used below and, more rarely, the default limit of 7."""
    rng = np.random.default_rng(0)
    host = (
        rng.uniform(-1.0, 1.0, (1, 1, S, D)),
        rng.uniform(-1.5, 1.5, (H, D)),
        rng.uniform(-0.1, 0.1, (D, H)),
        rng.uniform(-1.5, 1.5, (H, D)),
    )
    return host, [to_device(array) for array in host]


def _swiglu(device_tensors, **kwargs):
    return ttml.ops.swiglu.swiglu(*device_tensors, **kwargs).to_numpy().astype(np.float64)


def _swigluoai_reference(host, alpha, limit):
    x, w1, w2, w3 = (as_stored(array) for array in host)
    return swigluoai(x @ w1.T, x @ w3.T, alpha, limit) @ w2.T


def test_silu_is_the_default(inputs):
    _, device_tensors = inputs
    silu = _swiglu(device_tensors, activation="silu")
    np.testing.assert_array_equal(_swiglu(device_tensors), silu)
    # The case tells the activations apart: swigluoai gives a different result.
    assert relative_l2(_swiglu(device_tensors, activation="swigluoai"), silu) > 0.1


def test_swigluoai_constants_default_to_1_702_and_7(inputs):
    _, device_tensors = inputs
    np.testing.assert_array_equal(
        _swiglu(device_tensors, activation="swigluoai"),
        _swiglu(device_tensors, activation="swigluoai", alpha=1.702, limit=7.0),
    )


def test_keyword_constants_reach_the_op(inputs):
    host, device_tensors = inputs
    expected = _swigluoai_reference(host, alpha=1.0, limit=4.0)
    # The case tells the constants apart: the default ones give a different result.
    assert relative_l2(_swigluoai_reference(host, alpha=1.702, limit=7.0), expected) > 0.1
    got = _swiglu(device_tensors, activation="swigluoai", alpha=1.0, limit=4.0)
    assert relative_l2(got, expected) <= 1e-2


def test_rejects_an_unknown_activation(inputs, expect_error):
    _, device_tensors = inputs
    with expect_error(ValueError, "Unknown activation 'gelu'"):
        ttml.ops.swiglu.swiglu(*device_tensors, activation="gelu")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
