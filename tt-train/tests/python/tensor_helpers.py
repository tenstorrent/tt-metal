# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host <-> device tensor helpers for the tt-train op tests."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest
import torch

import ttnn
import ttml
from tests.ttnn.utils_for_testing import assert_numeric_metrics

NATIVE = ttml.autograd.PreferredPrecision.NATIVE
TORCH_DTYPE = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16}


@pytest.fixture(scope="module")
def device():
    """The autograd context's device; a test module imports this fixture to use it."""
    return ttml.autograd.AutoContext.get_instance().get_device()


def to_device(array, dtype="bf16", requires_grad=False):
    """``array`` as a TILE autograd tensor stored in bf16, or in fp32 with ``dtype="fp32"``."""
    new_type = ttnn.DataType.FLOAT32 if dtype == "fp32" else ttnn.DataType.BFLOAT16
    tensor = ttml.autograd.Tensor.from_numpy(array.astype(np.float32), layout=ttnn.Layout.TILE, new_type=new_type)
    tensor.set_requires_grad(requires_grad)
    return tensor


def from_torch(t, device, dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The torch tensor ``t`` on ``device`` in ``dtype`` (None stays None)."""
    if t is None:
        return None
    return ttnn.from_torch(
        t.to(TORCH_DTYPE[dtype]), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )


def check_close(name, expected, actual, pcc_min, rms_max):
    """``actual`` reaches PCC >= ``pcc_min`` and a relative RMS error <= ``rms_max`` against ``expected``."""
    passed, message = assert_numeric_metrics(
        expected,
        actual,
        pcc_threshold=pcc_min,
        frobenius_threshold=rms_max,
        check_allclose=False,
        assert_on_fail=False,
    )
    assert passed, f"{name}: {message}"


def value(tensor):
    """The device tensor as stored, so an fp32 input reaches the op as fp32."""
    return tensor.get_value(NATIVE)


def to_host(ttnn_tensor):
    return ttml.autograd.create_tensor(ttnn_tensor).to_numpy().astype(np.float64)


def as_stored(array, dtype="bf16"):
    """``array`` as held on device, so the oracle sees what the kernel received."""
    return to_host(value(to_device(array, dtype)))


def stored_dtypes(model) -> set:
    """The dtypes ``model``'s parameters are stored in."""
    return {t.get_value(NATIVE).dtype for t in model.parameters().values()}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def swigluoai(gate, up, alpha, limit):
    """h = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g), g = min(gate, limit), element by element."""
    g = np.minimum(gate, limit)
    return (np.clip(up, -limit, limit) + 1.0) * g * sigmoid(alpha * g)


def relative_l2(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def to_bf16(values) -> np.ndarray:
    """Round to the nearest bf16 (ties to even), returned as float32."""
    return np.asarray(values, dtype=np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def assert_relative_error(actual, expected, max_error: float, what: str) -> None:
    """``||actual - expected|| / ||expected||`` must be at most ``max_error``; NaN or Inf fails, and so does an all-zero
    ``expected``, which any wrong result would match in direction. Prints the error, so a run shows the margin."""
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape, f"{what}: shape {actual.shape}, expected {expected.shape}"
    scale = np.linalg.norm(expected)
    assert np.isfinite(scale) and scale > 0, f"{what}: expected norm {scale}, so agreement would prove nothing"
    error = relative_l2(actual, expected)
    print(f"{what}: relative error {error:.3g}")
    assert error <= max_error, f"{what}: relative error {error:.3g} above {max_error:g}"
