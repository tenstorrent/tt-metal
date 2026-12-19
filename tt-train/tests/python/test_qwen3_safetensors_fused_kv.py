# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-side round-trip tests for the Qwen3 safetensors fused-KV path (``Qwen3.hf_spec``).

The public ``ttml.models.qwen3`` model fuses HF ``k_proj`` and ``v_proj`` into a
single ``kv_proj`` parameter of width ``2*kv_out`` (rows ``[all-K ; all-V]``, K
un-permuted for TTML RoPE, V as-is). ``Qwen3.hf_spec`` wires both directions through
``ttml.formats.{apply_to_ttml,apply_to_target}``.
"""

import pytest

np = pytest.importorskip("numpy")

from ttml.formats import apply_to_target, apply_to_ttml  # noqa: E402
from ttml.models.qwen3 import Qwen3, Qwen3Config  # noqa: E402

NUM_HEADS = 4
HEAD_DIM = 8  # even (RoPE splits each head into real/imag halves)
HIDDEN = 16


def _kv_rule(is_weight: bool, num_kv_heads: int):
    config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=HIDDEN * 2,
        num_hidden_layers=1,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        vocab_size=32,
        max_position_embeddings=32,
        attention_bias=not is_weight,
    )
    kind = "weight" if is_weight else "bias"
    ttml_key = f"Qwen3/blocks/0/self_attn/kv_proj/{kind}"
    rule = next(r for r in Qwen3.hf_spec(config).rules if r.ttml.tensors[0].name == ttml_key)
    return rule, ttml_key, kind


def _random_kv(is_weight: bool, num_kv_heads: int, seed: int):
    kv_out = num_kv_heads * HEAD_DIM
    rng = np.random.default_rng(seed)
    if is_weight:
        return (
            rng.standard_normal((kv_out, HIDDEN)).astype(np.float32),
            rng.standard_normal((kv_out, HIDDEN)).astype(np.float32),
        )
    return (
        rng.standard_normal((kv_out,)).astype(np.float32),
        rng.standard_normal((kv_out,)).astype(np.float32),
    )


@pytest.mark.parametrize("num_kv_heads", [4, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("is_weight", [True, False], ids=["weight", "bias"])
def test_fuse_then_split_roundtrip(is_weight, num_kv_heads):
    """HF k_proj/v_proj -> fused kv_proj -> split back reproduces the originals exactly."""
    kv_out = num_kv_heads * HEAD_DIM
    rule, ttml_key, kind = _kv_rule(is_weight, num_kv_heads)
    k_name = f"model.layers.0.self_attn.k_proj.{kind}"
    v_name = f"model.layers.0.self_attn.v_proj.{kind}"
    k_hf, v_hf = _random_kv(is_weight, num_kv_heads, seed=0)

    fused = apply_to_ttml({k_name: k_hf, v_name: v_hf}, rule)[ttml_key]
    if is_weight:
        assert fused.shape == (2 * kv_out, HIDDEN)
    else:
        assert fused.shape == (1, 2 * kv_out)

    split = apply_to_target({ttml_key: fused}, rule)
    np.testing.assert_array_equal(split[k_name], k_hf, err_msg="k_proj not recovered after fuse->split")
    np.testing.assert_array_equal(split[v_name], v_hf, err_msg="v_proj not recovered after fuse->split")


@pytest.mark.parametrize("num_kv_heads", [4, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("is_weight", [True, False], ids=["weight", "bias"])
def test_fused_layout_is_k_then_v_with_permuted_k(is_weight, num_kv_heads):
    """The fused tensor is [K ; V] with only K carrying the RoPE row-permute."""
    kv_out = num_kv_heads * HEAD_DIM
    rule, ttml_key, kind = _kv_rule(is_weight, num_kv_heads)
    k_name = f"model.layers.0.self_attn.k_proj.{kind}"
    v_name = f"model.layers.0.self_attn.v_proj.{kind}"
    k_hf, v_hf = _random_kv(is_weight, num_kv_heads, seed=1)

    fused = apply_to_ttml({k_name: k_hf, v_name: v_hf}, rule)[ttml_key]
    flat = fused if is_weight else fused.reshape(-1)

    expected_k = np.empty_like(k_hf)
    half = HEAD_DIM // 2
    for h in range(num_kv_heads):
        base = h * HEAD_DIM
        for i in range(half):
            expected_k[base + 2 * i] = k_hf[base + i]
            expected_k[base + 2 * i + 1] = k_hf[base + half + i]

    np.testing.assert_array_equal(flat[:kv_out], expected_k)
    np.testing.assert_array_equal(flat[kv_out : 2 * kv_out], v_hf)


@pytest.mark.parametrize("num_kv_heads", [4, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("is_weight", [True, False], ids=["weight", "bias"])
def test_split_k_differs_from_naive_crop(is_weight, num_kv_heads):
    """Guard against regressing to a naive crop: the correct K half must be re-permuted."""
    kv_out = num_kv_heads * HEAD_DIM
    rule, ttml_key, kind = _kv_rule(is_weight=is_weight, num_kv_heads=num_kv_heads)
    k_name = f"model.layers.0.self_attn.k_proj.{kind}"
    v_name = f"model.layers.0.self_attn.v_proj.{kind}"
    k_hf, v_hf = _random_kv(is_weight=is_weight, num_kv_heads=num_kv_heads, seed=7)

    fused = apply_to_ttml({k_name: k_hf, v_name: v_hf}, rule)[ttml_key]
    naive_crop_k = fused[:kv_out] if is_weight else fused.reshape(-1)[:kv_out]
    split = apply_to_target({ttml_key: fused}, rule)

    assert not np.array_equal(naive_crop_k, split[k_name]), "re-permute must change the K half vs a naive crop"
    np.testing.assert_array_equal(split[k_name], k_hf, err_msg="correct K must equal the original HF k_proj")
    np.testing.assert_array_equal(split[v_name], v_hf, err_msg="V must be recovered, not dropped")
