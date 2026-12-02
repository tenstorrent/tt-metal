# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttml.ops.reshape.concat and ttml.ops.reshape.slice against numpy, forward and backward.

Both ops only move data, so with bfloat16-representable inputs the results must match numpy exactly.
"""

import ml_dtypes
import numpy as np
import pytest

import ttnn
import ttml


def _bf16(shape, seed):
    """Random values that bfloat16 represents exactly, as float32."""
    return np.random.default_rng(seed).uniform(-1.0, 1.0, shape).astype(ml_dtypes.bfloat16).astype(np.float32)


def _tensor(data, requires_grad, layout=ttnn.Layout.TILE):
    t = ttml.autograd.Tensor.from_numpy(data, layout=layout, new_type=ttnn.DataType.BFLOAT16)
    t.set_requires_grad(requires_grad)
    return t


def _backward_with(out, upstream, layout=ttnn.Layout.TILE):
    out.set_grad(ttml.autograd.Tensor.from_numpy(upstream, layout=layout, new_type=ttnn.DataType.BFLOAT16).get_value())
    out.backward(False)


def _grad(t):
    return t.get_grad_tensor().to_numpy(ttnn.DataType.FLOAT32)


@pytest.fixture(autouse=True)
def _reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "dim, base, sizes",
    [
        (1, (2, 1, 32, 64), (1, 3)),
        (2, (1, 2, 1, 64), (32, 64)),
        (-1, (2, 1, 32, 1), (64, 32)),
        (3, (2, 1, 32, 1), (16, 48)),  # not tile-aligned
    ],
)
def test_concat_forward_backward(dim, base, sizes):
    d = dim % 4
    datas = []
    for i, n in enumerate(sizes):
        shape = list(base)
        shape[d] = n
        datas.append(_bf16(shape, seed=i))
    # The second input does not require a gradient and must not receive one.
    tensors = [_tensor(x, requires_grad=(i == 0)) for i, x in enumerate(datas)]

    out = ttml.ops.reshape.concat(tensors, dim)
    expected = np.concatenate(datas, axis=d)
    np.testing.assert_array_equal(out.to_numpy(ttnn.DataType.FLOAT32), expected)

    upstream = _bf16(expected.shape, seed=99)
    _backward_with(out, upstream)
    np.testing.assert_array_equal(_grad(tensors[0]), np.split(upstream, [sizes[0]], axis=d)[0])
    assert not tensors[1].is_grad_initialized()


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "dim, shape, start, end",
    [
        (1, (2, 4, 32, 64), 1, 3),
        (2, (1, 1, 128, 32), 32, 96),
        (-1, (1, 1, 32, 96), 32, 96),
        (2, (1, 2, 64, 64), 5, 37),  # not tile-aligned
        (3, (1, 1, 32, 64), 0, 17),  # not tile-aligned
    ],
)
@pytest.mark.parametrize("layout", [ttnn.Layout.TILE, ttnn.Layout.ROW_MAJOR], ids=["tile", "row_major"])
def test_slice_forward_backward(dim, shape, start, end, layout):
    d = dim % 4
    data = _bf16(shape, seed=7)
    x = _tensor(data, requires_grad=True, layout=layout)

    out = ttml.ops.reshape.slice(x, dim, start, end)
    expected = np.take(data, np.arange(start, end), axis=d)
    np.testing.assert_array_equal(out.to_numpy(ttnn.DataType.FLOAT32), expected)

    upstream = _bf16(expected.shape, seed=8)
    _backward_with(out, upstream, layout)
    want = np.zeros(shape, dtype=np.float32)
    index = [slice(None)] * 4
    index[d] = slice(start, end)
    want[tuple(index)] = upstream
    # The zero padding keeps the upstream gradient's layout.
    assert x.get_grad().layout == layout
    np.testing.assert_array_equal(_grad(x), want)


@pytest.mark.requires_device
def test_slice_rejects_empty_range(expect_error):
    x = _tensor(_bf16((1, 1, 32, 32), seed=0), requires_grad=True)
    with expect_error(ValueError, "empty or out of range"):
        ttml.ops.reshape.slice(x, 2, 16, 16)
