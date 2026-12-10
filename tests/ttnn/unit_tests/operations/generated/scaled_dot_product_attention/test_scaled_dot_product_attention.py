# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""scaled_dot_product_attention against torch on the calls Qwen3-VL and Llama make, and the calls the op refuses."""

import math

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.generated.scaled_dot_product_attention import scaled_dot_product_attention

# (shape of q, shape of k and v, is_causal, scale). q is [B, Hq, S, D], k and v are [B, Hkv, S, D]; the models pass
# bfloat16 tensors in tile layout, interleaved in DRAM, and a scale of 1 / sqrt(D).
MODEL_CALLS = [
    # The prefill attention of the models, at 1,024 tokens.
    ((1, 16, 1024, 64), (1, 16, 1024, 64), False, 0.125),  # Qwen3-VL's vision tower: 16 heads, no mask
    ((1, 32, 1024, 128), (1, 8, 1024, 128), True, 1 / math.sqrt(128)),  # Qwen3-VL's text prefill: 32 heads on 8
    ((1, 32, 1024, 64), (1, 8, 1024, 64), True, 0.125),  # Llama 3.2 1B's prefill: 32 heads on 8
    # The two calls of Qwen3-VL's test of the op.
    ((1, 1, 128, 64), (1, 1, 128, 64), False, 0.125),  # the vision form
    ((1, 2, 64, 128), (1, 1, 64, 128), True, 0.08838834764831845),  # the text form: two query heads on one
]

# Small calls: one tile in every dimension, and a mask with a key/value head for every query head or without one for
# a group of them (the model calls above have the other two combinations).
SMALL_CALLS = [
    ((1, 1, 32, 32), (1, 1, 32, 32), False, None),
    ((1, 4, 64, 64), (1, 4, 64, 64), True, None),
    ((1, 8, 96, 64), (1, 2, 96, 64), False, 0.25),
]


def _call_id(call):
    q_shape, kv_shape, is_causal, _ = call
    return f"{'x'.join(map(str, q_shape))}+{'x'.join(map(str, kv_shape))}-{'causal' if is_causal else 'full'}"


def _tensor(shape, device=None, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=None):
    """A random tensor as torch holds it after rounding to bfloat16, and the same tensor on the device."""
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    return x, ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _reference(q, k, v, is_causal, scale):
    """softmax(scale * Q Kᵀ + mask) V in float64. Query head h uses key/value head h // (Hq // Hkv)."""
    q, k, v = q.double(), k.double(), v.double()
    tokens, head_dim = q.shape[2], q.shape[3]
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
    scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(head_dim) if scale is None else scale)
    if is_causal:  # token i attends tokens 0 to i
        scores = scores.masked_fill(torch.ones(tokens, tokens, dtype=torch.bool).triu(1), float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def _check(out, q, k, v, is_causal, scale):
    assert tuple(out.shape) == tuple(q.shape)
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.TILE_LAYOUT
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    expected = _reference(q, k, v, is_causal, scale)
    got = ttnn.to_torch(out).double()
    assert_with_pcc(expected, got, 0.999)
    # A PCC does not see a factor common to the whole result: the RMS error, relative to the result's spread.
    relative_rms = ((got - expected).pow(2).mean().sqrt() / expected.std()).item()
    assert relative_rms <= 0.05, relative_rms


@pytest.mark.parametrize("call", MODEL_CALLS + SMALL_CALLS, ids=_call_id)
def test_scaled_dot_product_attention_matches_torch(device, call):
    q_shape, kv_shape, is_causal, scale = call
    torch.manual_seed(42)
    (q, tq), (k, tk), (v, tv) = (_tensor(shape, device) for shape in (q_shape, kv_shape, kv_shape))

    out = scaled_dot_product_attention(tq, tk, tv, is_causal=is_causal, scale=scale)

    _check(out, q, k, v, is_causal, scale)


def test_scaled_dot_product_attention_default_call(device):
    """Every argument left to its default: a causal mask and a scale of 1 / sqrt(D)."""
    torch.manual_seed(42)
    (q, tq), (k, tk), (v, tv) = (_tensor((1, 2, 64, 64), device) for _ in range(3))

    out = scaled_dot_product_attention(tq, tk, tv)

    _check(out, q, k, v, True, None)


# (what the message says, shape of q, shape of k, shape of v)
MALFORMED_CALLS = [
    ("input_tensor_q must have four dimensions", (1, 32, 64), (1, 32, 64), (1, 32, 64)),
    ("3 query heads are not a multiple of 2 key/value heads", (1, 3, 32, 32), (1, 2, 32, 32), (1, 2, 32, 32)),
    ("differ in shape", (1, 2, 32, 32), (1, 2, 32, 32), (1, 1, 32, 32)),
    ("the keys and values have 64 tokens, the queries 32", (1, 1, 32, 32), (1, 1, 64, 32), (1, 1, 64, 32)),
    ("the keys and values have a head dimension of 64, the queries 32", (1, 1, 32, 32), (1, 1, 32, 64), (1, 1, 32, 64)),
    ("the keys and values hold 2 sequences, the queries 1", (1, 1, 32, 32), (2, 1, 32, 32), (2, 1, 32, 32)),
]


@pytest.mark.parametrize(
    "message, q_shape, k_shape, v_shape",
    MALFORMED_CALLS,
    ids=["rank", "heads_not_a_multiple", "keys_values_differ", "tokens", "head_dim", "sequences"],
)
def test_scaled_dot_product_attention_refuses_malformed_calls(device, expect_error, message, q_shape, k_shape, v_shape):
    (_, tq), (_, tk), (_, tv) = (_tensor(shape, device) for shape in (q_shape, k_shape, v_shape))
    with expect_error(ValueError, message):
        scaled_dot_product_attention(tq, tk, tv, is_causal=False)


# (the property refused, the queries, the shape of the keys and values, the arguments): each call differs from a
# supported one in that property only.
UNSUPPORTED_CALLS = [
    ("dtype=", {"shape": (1, 1, 64, 64), "dtype": ttnn.float32}, (1, 1, 64, 64), {}),
    ("layout=", {"shape": (1, 1, 64, 64), "layout": ttnn.ROW_MAJOR_LAYOUT}, (1, 1, 64, 64), {}),
    ("memory_config='L1'", {"shape": (1, 1, 64, 64), "memory_config": ttnn.L1_MEMORY_CONFIG}, (1, 1, 64, 64), {}),
    (
        "fp32_dest_acc_en=False",
        {"shape": (1, 1, 64, 64)},
        (1, 1, 64, 64),
        {
            "compute_kernel_config": ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False
            )
        },
    ),
    ("batch='batched'", {"shape": (2, 1, 64, 64)}, (2, 1, 64, 64), {}),
    ("alignment='h_non_aligned'", {"shape": (1, 1, 50, 64)}, (1, 1, 50, 64), {}),
    ("alignment='w_non_aligned'", {"shape": (1, 1, 64, 48)}, (1, 1, 64, 48), {}),
]


@pytest.mark.parametrize(
    "refused, queries, kv_shape, arguments",
    UNSUPPORTED_CALLS,
    ids=["dtype", "layout", "memory_config", "fp32_dest_acc_en", "batch", "h_non_aligned", "w_non_aligned"],
)
def test_scaled_dot_product_attention_refuses_unsupported_calls(
    device, expect_error, refused, queries, kv_shape, arguments
):
    """A well-formed call outside what the op supports is refused by name, before anything runs on the device."""
    _, tq = _tensor(device=device, **queries)
    (_, tk), (_, tv) = (_tensor(kv_shape, device) for _ in range(2))
    with expect_error(UnsupportedAxisValue, f"scaled_dot_product_attention: {refused}"):
        scaled_dot_product_attention(tq, tk, tv, **arguments)


def test_scaled_dot_product_attention_refuses_keys_outside_dram(device, expect_error):
    """The keys and the values must be interleaved in DRAM, wherever the queries are."""
    (_, tq), (_, tv) = (_tensor((1, 1, 64, 64), device) for _ in range(2))
    _, tk = _tensor((1, 1, 64, 64), device, memory_config=ttnn.L1_MEMORY_CONFIG)
    with expect_error(NotImplementedError, "input_tensor_k must be interleaved in DRAM"):
        scaled_dot_product_attention(tq, tk, tv)
