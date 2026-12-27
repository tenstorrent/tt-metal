# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

import ttnn
import ttml

HEAD_COUNTS = (4, 2)  # Q heads, then K heads under GQA
MAX_SEQ_LEN = 256
STARTS = np.array([0, 5, 17, 100])


def _tensor(arr: np.ndarray, requires_grad: bool = False) -> ttml.autograd.Tensor:
    t = ttml.autograd.Tensor.from_numpy(arr.astype(np.float32), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    t.set_requires_grad(requires_grad)
    return t


def _to_np(t: ttml.autograd.Tensor) -> np.ndarray:
    return np.asarray(t.to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32)


def _rope_and_grad(x_np, w_np, rope_fn):
    x = _tensor(x_np, requires_grad=True)
    out = rope_fn(x)
    loss = ttml.ops.unary.mean(ttml.ops.binary.mul(out, _tensor(w_np)))
    loss.backward(False)
    result = _to_np(out), _to_np(x.get_grad_tensor()) * x_np.size
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return result


def _ids(starts: np.ndarray, seq_len: int) -> ttml.autograd.Tensor:
    ids_np = (starts[:, None] + np.arange(seq_len)[None, :]).astype(np.uint32)
    return ttml.autograd.Tensor.from_numpy(ids_np, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)


def _assert_matches_scalar_rope(params, ids, starts, num_heads, seq_len, head_dim, rng):
    x_np = rng.standard_normal((len(starts), num_heads, seq_len, head_dim)).astype(np.float32)
    w_np = rng.standard_normal((len(starts), num_heads, seq_len, head_dim)).astype(np.float32)
    out, grad = _rope_and_grad(x_np, w_np, lambda x: ttml.ops.rope.rope(x, params, ids))

    for b, start in enumerate(starts):
        ref_out, ref_grad = _rope_and_grad(
            x_np[b : b + 1], w_np[b : b + 1], lambda x: ttml.ops.rope.rope(x, params, int(start))
        )
        np.testing.assert_allclose(out[b : b + 1], ref_out, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(grad[b : b + 1], ref_grad, atol=5e-2, rtol=5e-2)


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "head_dim, seq_len, rotary_dim", [(64, 1, None), (64, 32, None), (128, 1, None), (128, 5, None), (128, 5, 64)]
)
def test_rope_positions_matches_per_row_scalar_rope(head_dim, seq_len, rotary_dim):
    rng = np.random.default_rng(0)
    params = ttml.ops.rope.build_rope_params(MAX_SEQ_LEN, head_dim, rotary_dim=rotary_dim)
    assert params.rotary_dim == (rotary_dim or head_dim)
    shifted = STARTS + 1

    ids_tensor = _ids(STARTS, seq_len)
    ids = ttml.ops.rope.RotaryEmbeddingPositions(ids_tensor)
    # The second pass reads the cached rows.
    for num_heads in HEAD_COUNTS + HEAD_COUNTS:
        _assert_matches_scalar_rope(params, ids, STARTS, num_heads, seq_len, head_dim, rng)

    ids_tensor.set_value(_ids(shifted, seq_len).get_value())
    ids.update(ids_tensor)
    for num_heads in HEAD_COUNTS:
        _assert_matches_scalar_rope(params, ids, shifted, num_heads, seq_len, head_dim, rng)

    new_ids = ttml.ops.rope.RotaryEmbeddingPositions(_ids(shifted, seq_len))
    for num_heads in HEAD_COUNTS:
        _assert_matches_scalar_rope(params, new_ids, shifted, num_heads, seq_len, head_dim, rng)


@pytest.mark.requires_device
def test_build_rope_params_custom_inv_freq():
    seq_len = 32
    head_dim = 64
    theta = 10000.0
    default_freqs = (1.0 / (theta ** (2.0 * np.arange(head_dim // 2, dtype=np.float32) / head_dim))).tolist()

    default_params = ttml.ops.rope.build_rope_params(seq_len, head_dim, theta)
    explicit_params = ttml.ops.rope.build_rope_params(seq_len, head_dim, theta, inv_freq=default_freqs)

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((2, 4, seq_len, head_dim)).astype(np.float32)
    w_np = rng.standard_normal((2, 4, seq_len, head_dim)).astype(np.float32)
    out_def, grad_def = _rope_and_grad(x_np, w_np, lambda x: ttml.ops.rope.rope(x, default_params, 0))
    out_exp, grad_exp = _rope_and_grad(x_np, w_np, lambda x: ttml.ops.rope.rope(x, explicit_params, 0))
    np.testing.assert_array_equal(out_exp, out_def)
    np.testing.assert_array_equal(grad_exp, grad_def)

    custom_freqs = (0.25 / (np.arange(head_dim // 2, dtype=np.float32) + 1.0)).tolist()
    custom_params = ttml.ops.rope.build_rope_params(seq_len, head_dim, theta, inv_freq=custom_freqs)
    out_custom, grad_custom = _rope_and_grad(x_np, w_np, lambda x: ttml.ops.rope.rope(x, custom_params, 0))
    assert not np.allclose(out_custom, out_def, atol=1e-2)

    # Verify custom_params forward output against host numpy rotation.
    angles = np.arange(seq_len, dtype=np.float32)[:, None] * np.asarray(custom_freqs, dtype=np.float32)[None, :]
    cos = np.cos(angles)
    sin = np.sin(angles)
    x_even = x_np[..., 0::2]
    x_odd = x_np[..., 1::2]
    want = np.empty_like(x_np)
    want[..., 0::2] = x_even * cos - x_odd * sin
    want[..., 1::2] = x_even * sin + x_odd * cos
    np.testing.assert_allclose(out_custom, want, atol=3e-2, rtol=3e-2)

    # The gradient is the upstream gradient rotated back by the same angles.
    w_even = w_np[..., 0::2]
    w_odd = w_np[..., 1::2]
    want_grad = np.empty_like(w_np)
    want_grad[..., 0::2] = w_even * cos + w_odd * sin
    want_grad[..., 1::2] = -w_even * sin + w_odd * cos
    np.testing.assert_allclose(grad_custom, want_grad, atol=3e-2, rtol=3e-2)


@pytest.mark.requires_device
def test_build_rope_params_custom_inv_freq_validation(expect_error):
    # The C++ test covers every rejected argument; this one checks they surface as ValueError.
    with expect_error(ValueError, "rotary_dim / 2"):
        ttml.ops.rope.build_rope_params(32, 64, inv_freq=[0.1] * 31)
