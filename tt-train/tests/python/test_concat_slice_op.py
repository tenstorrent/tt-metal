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
    "dim, base, sizes, no_grad_idx",
    [
        (1, (2, 1, 32, 64), (1, 3), 1),
        (2, (1, 2, 1, 64), (32, 64), 1),
        (-1, (2, 1, 32, 1), (64, 32), 1),
        # Input 0 frozen so backward slices at unaligned width offset 16.
        (3, (2, 1, 32, 1), (16, 48), 0),
        # Rank 3.
        (2, (2, 32, 1), (16, 48), 0),
    ],
)
def test_concat_forward_backward(dim, base, sizes, no_grad_idx):
    rank = len(base)
    d = dim % rank
    datas = []
    for i, n in enumerate(sizes):
        shape = list(base)
        shape[d] = n
        datas.append(_bf16(shape, seed=i))
    tensors = [_tensor(x, requires_grad=(i != no_grad_idx)) for i, x in enumerate(datas)]

    out = ttml.ops.reshape.concat(tensors, dim)
    expected = np.concatenate(datas, axis=d)
    np.testing.assert_array_equal(out.to_numpy(ttnn.DataType.FLOAT32), expected)

    upstream = _bf16(expected.shape, seed=99)
    _backward_with(out, upstream)
    splits = np.split(upstream, np.cumsum(sizes)[:-1], axis=d)
    for i, (t, want) in enumerate(zip(tensors, splits)):
        if i == no_grad_idx:
            assert not t.is_grad_initialized()
        else:
            np.testing.assert_array_equal(_grad(t), want)


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "dim, shape, start, end",
    [
        (0, (4, 2, 32, 64), 1, 3),
        (1, (2, 4, 32, 64), 1, 3),
        (2, (1, 1, 128, 32), 32, 96),
        (-1, (1, 1, 32, 96), 32, 96),
        (2, (1, 2, 64, 64), 5, 37),  # not tile-aligned
        (3, (1, 1, 32, 64), 0, 17),  # start == 0, crosses tile boundary
        (3, (1, 1, 32, 64), 0, 48),  # start == 0, stays within last tile
        (3, (1, 1, 32, 64), 0, 64),  # whole-dim pass-through
        (2, (2, 32, 64), 5, 37),  # rank 3
    ],
)
@pytest.mark.parametrize("layout", [ttnn.Layout.TILE, ttnn.Layout.ROW_MAJOR], ids=["tile", "row_major"])
def test_slice_forward_backward(dim, shape, start, end, layout):
    rank = len(shape)
    d = dim % rank
    data = _bf16(shape, seed=7)
    x = _tensor(data, requires_grad=True, layout=layout)

    out = ttml.ops.reshape.slice(x, dim, start, end)
    expected = np.take(data, np.arange(start, end), axis=d)
    np.testing.assert_array_equal(out.to_numpy(ttnn.DataType.FLOAT32), expected)

    upstream = _bf16(expected.shape, seed=8)
    _backward_with(out, upstream, layout)
    want = np.zeros(shape, dtype=np.float32)
    index = [slice(None)] * rank
    index[d] = slice(start, end)
    want[tuple(index)] = upstream
    # The zero padding keeps the upstream gradient's layout.
    assert x.get_grad().layout == layout
    np.testing.assert_array_equal(_grad(x), want)


@pytest.mark.requires_device
def test_slice_rejects_bad_ranges(expect_error):
    x = _tensor(_bf16((1, 1, 32, 32), seed=0), requires_grad=True)
    with expect_error(ValueError, "empty or out of range"):
        ttml.ops.reshape.slice(x, 2, 16, 16)
    with expect_error(ValueError, "empty or out of range"):
        ttml.ops.reshape.slice(x, 2, 24, 16)
    with expect_error(ValueError, "negative start/end"):
        ttml.ops.reshape.slice(x, 2, -1, 16)
    with expect_error(ValueError, "negative start/end"):
        ttml.ops.reshape.slice(x, 2, 0, -1)
