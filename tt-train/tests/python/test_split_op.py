# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttml.ops.reshape.split against numpy, forward and backward.

Split only moves data, so with bfloat16-representable inputs the results must match numpy exactly.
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


def _raw(data, layout=ttnn.Layout.TILE):
    return ttml.autograd.Tensor.from_numpy(data, layout=layout, new_type=ttnn.DataType.BFLOAT16).get_value()


def _grad(t):
    return t.get_grad_tensor().to_numpy(ttnn.DataType.FLOAT32)


@pytest.fixture(autouse=True)
def _reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "dim, shape, sizes",
    [
        (0, (4, 2, 32, 64), [1, 2, 1]),
        (1, (2, 4, 32, 64), [1, 3]),
        (2, (1, 2, 64, 64), [5, 32, 27]),  # not tile-aligned
        (-1, (2, 1, 32, 64), [16, 48]),  # not tile-aligned
        (3, (1, 1, 32, 64), [64]),  # single chunk
        (2, (2, 32, 64), [16, 48]),  # rank 3
    ],
)
@pytest.mark.parametrize("layout", [ttnn.Layout.TILE, ttnn.Layout.ROW_MAJOR], ids=["tile", "row_major"])
def test_split_forward_backward(dim, shape, sizes, layout):
    rank = len(shape)
    d = dim % rank
    data = _bf16(shape, seed=7)
    x = _tensor(data, requires_grad=True, layout=layout)

    outs = ttml.ops.reshape.split(x, sizes, dim)
    assert len(outs) == len(sizes)
    expected_chunks = np.split(data, np.cumsum(sizes)[:-1], axis=d)
    for out, want in zip(outs, expected_chunks):
        np.testing.assert_array_equal(out.to_numpy(ttnn.DataType.FLOAT32), want)

    upstreams = [_bf16(want.shape, seed=20 + i) for i, want in enumerate(expected_chunks)]
    for out, up in zip(outs, upstreams):
        out.set_grad(_raw(up, layout))
    outs[-1].backward(False)

    assert x.get_grad().layout == layout
    np.testing.assert_array_equal(_grad(x), np.concatenate(upstreams, axis=d))


@pytest.mark.requires_device
def test_split_partial_output_backward():
    data = _bf16((1, 1, 32, 96), seed=3)
    x = _tensor(data, requires_grad=True)
    outs = ttml.ops.reshape.split(x, [32, 32, 32], 3)

    up = _bf16((1, 1, 32, 32), seed=4)
    outs[2].set_grad(_raw(up))
    outs[2].backward(False)

    want = np.zeros_like(data)
    want[:, :, :, 64:96] = up
    np.testing.assert_array_equal(_grad(x), want)


@pytest.mark.requires_device
def test_split_rejects_bad_arguments(expect_error):
    x = _tensor(_bf16((1, 1, 32, 64), seed=0), requires_grad=True)
    with expect_error(ValueError, "must not be empty"):
        ttml.ops.reshape.split(x, [], 3)
    with expect_error(ValueError, "positive"):
        ttml.ops.reshape.split(x, [-16, 80], 3)
    with expect_error(ValueError, "positive"):
        ttml.ops.reshape.split(x, [0, 64], 3)
    with expect_error(ValueError, "exceed extent"):
        ttml.ops.reshape.split(x, [32, 64], 3)
    with expect_error(ValueError, "must sum to"):
        ttml.ops.reshape.split(x, [16, 16], 3)
    with expect_error(ValueError, "out of range"):
        ttml.ops.reshape.split(x, [64], 4)


# (shape, chunk sizes along dim, dim) -- chunks tile the whole axis.
SLICE_PARITY_CASES = [
    ((2, 1, 256, 160), [128, 32], 3),  # DeepSeek MLA kv_down split (kv_lora=128, qk_rope=32)
    ((1, 1, 128, 160), [96, 32, 32], 3),  # 3-way, uneven
    ((1, 1, 64, 192), [64, 64, 64], 3),  # 3-way, even
    ((1, 4, 64, 32), [1, 3], 1),  # split on a non-last dim
    ((1, 1, 64, 96), [32, 64], 3),  # asymmetric 2-way
]


@pytest.mark.requires_device
@pytest.mark.parametrize("shape,sizes,dim", SLICE_PARITY_CASES)
def test_split_matches_slices(shape, sizes, dim):
    """split equals one ttml.ops.reshape.slice per chunk, forward and backward (distinct per-chunk loss weights, so an
    ordering or placement bug in backward changes the input gradient)."""
    ctx = ttml.autograd.AutoContext.get_instance()
    x = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)

    def run(split_fn):
        ctx.reset_graph()
        leaf = _tensor(x, True)
        chunks = split_fn(leaf)
        loss = None
        for i, chunk in enumerate(chunks):
            term = ttml.ops.unary.mean(chunk) * float(i + 1)
            loss = term if loss is None else loss + term
        loss.backward(False)
        return [c.to_numpy() for c in chunks], _grad(leaf)

    def via_slices(leaf):
        bounds = np.cumsum([0] + sizes)
        return [ttml.ops.reshape.slice(leaf, dim, int(b), int(e)) for b, e in zip(bounds[:-1], bounds[1:])]

    split_chunks, split_grad = run(lambda leaf: list(ttml.ops.reshape.split(leaf, sizes, dim)))
    slice_chunks, slice_grad = run(via_slices)
    for sc, lc in zip(split_chunks, slice_chunks):
        np.testing.assert_array_equal(sc, lc)  # pure copy -> bit-exact
    # Both backwards move the same chunk gradients (slice adds zeros, x + 0), so they must match bit for bit.
    np.testing.assert_array_equal(split_grad, slice_grad)
    # Chunk i's gradient is (i + 1) / numel(chunk i): catches a bug both paths would share, such as a zero gradient.
    want = np.concatenate(
        [np.full(c.shape, (i + 1) / c.size, dtype=np.float32) for i, c in enumerate(split_chunks)], axis=dim
    )
    np.testing.assert_allclose(split_grad, want, rtol=1e-2, atol=0)
