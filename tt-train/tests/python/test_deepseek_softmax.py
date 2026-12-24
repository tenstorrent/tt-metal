# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The backward of the DeepSeek router's ``Softmax`` autograd op against a float64 reference."""

from __future__ import annotations

import numpy as np
import pytest

import ttml
from ttml.models.deepseek.autograd_ops import autograd_softmax
from tensor_helpers import as_stored, relative_l2, to_device, value

pytestmark = pytest.mark.requires_device

# The backward measured 3.3e-3 to 3.6e-3 at these shapes on Blackhole. Its two arguments swapped give 5 to 9 in float64.
MAX_RELATIVE_L2 = 1e-2

# [B, 1, S, E]: the DeepSeek-16B router's scores per chip, whole tiles, and a last dim that ends in a partial tile.
SHAPES = [(2, 1, 4096, 64), (2, 1, 64, 64), (1, 1, 32, 40)]


@pytest.fixture(autouse=True)
def reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


@pytest.mark.parametrize("shape", SHAPES, ids=["router", "whole_tiles", "partial_tile"])
def test_backward_matches_float64(shape):
    x, dy = np.random.default_rng(7).standard_normal((2, *shape))
    x_dev = to_device(x, requires_grad=True)
    y_dev = autograd_softmax(x_dev)
    y = y_dev.to_numpy().astype(np.float64)
    y_dev.set_grad(value(to_device(dy)))
    y_dev.backward(False)

    # The reference takes the bf16 softmax the forward saved and the bf16 upstream gradient.
    dy = as_stored(dy)
    expected = y * (dy - (y * dy).sum(axis=-1, keepdims=True))
    assert relative_l2(x_dev.get_grad_tensor().to_numpy().astype(np.float64), expected) < MAX_RELATIVE_L2
