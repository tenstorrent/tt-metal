# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

import ttnn
import ttml

pytestmark = pytest.mark.requires_device

QUERIES, KEYS = 64, 128


def _spans():
    """Each query row sees a window of the first 64 keys and the 32 keys of its own block after them."""
    spans = np.zeros((QUERIES, 4), dtype=np.uint32)
    for row in range(QUERIES):
        block = 64 + row // 32 * 32
        spans[row] = (row // 4, row // 4 + 20, block, block + 32)
    return spans


def _dense(spans):
    mask = np.zeros((1, 1, QUERIES, KEYS), dtype=np.float32)
    for row, (start0, end0, start1, end1) in enumerate(spans):
        mask[0, 0, row, start0:end0] = 1.0
        mask[0, 0, row, start1:end1] = 1.0
    return mask


def _attention(mask):
    """The output and the query, key and value gradients of a sum-like loss, from fixed inputs."""
    rng = np.random.default_rng(3)
    shapes = ((1, 4, QUERIES, 64), (1, 2, KEYS, 64), (1, 2, KEYS, 64))
    inputs = [
        ttml.autograd.Tensor.from_numpy(rng.uniform(-1, 1, shape).astype(np.float32), ttnn.Layout.TILE)
        for shape in shapes
    ]
    for tensor in inputs:
        tensor.set_requires_grad(True)
    out = ttml.ops.attention.scaled_dot_product_attention(*inputs, mask)
    ttml.ops.unary.mean(out).backward(False)
    result = [out.to_numpy(ttnn.DataType.FLOAT32)]
    result += [t.get_grad_tensor().to_numpy(ttnn.DataType.FLOAT32) for t in inputs]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return result


def test_matches_the_dense_mask():
    spans = _spans()
    span_mask = ttml.ops.attention.SpanMask(spans, KEYS)
    np.testing.assert_array_equal(ttnn.to_torch(span_mask.mask).float().numpy(), _dense(spans))
    dense = ttml.autograd.Tensor.from_numpy(_dense(spans), ttnn.Layout.TILE)
    for name, got, expected in zip(("out", "dQ", "dK", "dV"), _attention(span_mask), _attention(dense)):
        assert np.abs(expected).max() > 0, name
        assert np.linalg.norm(got - expected) <= 1e-2 * np.linalg.norm(expected), name


def test_rejects_malformed_spans(expect_error):
    reversed_span = _spans()
    reversed_span[5] = (4, 3, 4, 4)
    with expect_error(RuntimeError, "SpanMask: row 5: key spans"):
        ttml.ops.attention.SpanMask(reversed_span, KEYS)
    with expect_error(RuntimeError, r"key_spans must have shape \(queries, 4\)"):
        ttml.ops.attention.SpanMask(_spans()[:, :3].copy(), KEYS)
    with expect_error(RuntimeError, "must be positive multiples of 32"):
        ttml.ops.attention.SpanMask(_spans(), KEYS + 1)
