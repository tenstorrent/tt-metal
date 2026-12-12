# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-side round-trip tests for the Qwen3 safetensors fused-KV path (``hf_layout``).

The public ``ttml.models.qwen3`` model fuses HF ``k_proj`` and ``v_proj`` into a
single ``kv_proj`` parameter of width ``2*kv_out`` (rows ``[all-K ; all-V]``, K
un-permuted for TTML RoPE, V as-is). ``hf_layout`` wires both directions through
``ttml.models.hf_layout.{assemble_hf_tensors,split_hf_tensors}``.

These tests exercise the live ``hf_layout`` table + ``assemble_hf_tensors`` /
``split_hf_tensors`` on pure numpy arrays, so no Tenstorrent device is required
(the file is intentionally NOT marked ``requires_device``).
"""

import pytest

np = pytest.importorskip("numpy")

from ttml.common.utils import unpermute_proj_rows  # noqa: E402
from ttml.models.hf_layout import assemble_hf_tensors, split_hf_tensors  # noqa: E402
from ttml.models.qwen3 import Qwen3Config, hf_layout  # noqa: E402

NUM_HEADS = 4
NUM_KV_HEADS = 4
HEAD_DIM = 8  # even (RoPE splits each head into real/imag halves)
HIDDEN = 16
KV_OUT = NUM_KV_HEADS * HEAD_DIM


def _kv_held(is_weight: bool):
    config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=HIDDEN * 2,
        num_hidden_layers=1,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=32,
        max_position_embeddings=32,
        attention_bias=not is_weight,
    )
    kind = "weight" if is_weight else "bias"
    return hf_layout(config)[f"Qwen3/blocks/0/self_attn/kv_proj/{kind}"], kind


def _random_kv(is_weight: bool, seed: int):
    rng = np.random.default_rng(seed)
    if is_weight:
        return (
            rng.standard_normal((KV_OUT, HIDDEN)).astype(np.float32),
            rng.standard_normal((KV_OUT, HIDDEN)).astype(np.float32),
        )
    return (
        rng.standard_normal((KV_OUT,)).astype(np.float32),
        rng.standard_normal((KV_OUT,)).astype(np.float32),
    )


@pytest.mark.parametrize("is_weight", [True, False], ids=["weight", "bias"])
def test_fuse_then_split_roundtrip(is_weight):
    """HF k_proj/v_proj -> fused kv_proj -> split back reproduces the originals exactly."""
    held, kind = _kv_held(is_weight)
    k_name = f"model.layers.0.self_attn.k_proj.{kind}"
    v_name = f"model.layers.0.self_attn.v_proj.{kind}"
    k_hf, v_hf = _random_kv(is_weight, seed=0)

    fused = assemble_hf_tensors({k_name: k_hf, v_name: v_hf}, held)
    if is_weight:
        assert fused.shape == (2 * KV_OUT, HIDDEN)
    else:
        assert fused.shape == (1, 2 * KV_OUT)

    split = split_hf_tensors(fused, held)
    np.testing.assert_array_equal(split[k_name], k_hf, err_msg="k_proj not recovered after fuse->split")
    np.testing.assert_array_equal(split[v_name], v_hf, err_msg="v_proj not recovered after fuse->split")


@pytest.mark.parametrize("is_weight", [True, False], ids=["weight", "bias"])
def test_fused_layout_is_k_then_v_with_permuted_k(is_weight):
    """The fused tensor is [K ; V] with only K carrying the RoPE row-permute."""
    held, kind = _kv_held(is_weight)
    k_name = f"model.layers.0.self_attn.k_proj.{kind}"
    v_name = f"model.layers.0.self_attn.v_proj.{kind}"
    k_hf, v_hf = _random_kv(is_weight, seed=1)

    fused = assemble_hf_tensors({k_name: k_hf, v_name: v_hf}, held)
    flat = fused if is_weight else fused.reshape(-1)

    # First half is the *permuted* K (unpermute_proj_rows applied), second half is V verbatim.
    np.testing.assert_array_equal(flat[:KV_OUT], unpermute_proj_rows(k_hf, NUM_KV_HEADS))
    np.testing.assert_array_equal(flat[KV_OUT : 2 * KV_OUT], v_hf)


def test_split_k_differs_from_naive_crop():
    """Guard against regressing to a naive crop: the correct K half must be re-permuted,
    i.e. differ from the raw first-kv_out-rows slice, and equal the original HF k_proj."""
    held, kind = _kv_held(is_weight=True)
    k_name = f"model.layers.0.self_attn.k_proj.{kind}"
    v_name = f"model.layers.0.self_attn.v_proj.{kind}"
    k_hf, v_hf = _random_kv(is_weight=True, seed=7)

    fused = assemble_hf_tensors({k_name: k_hf, v_name: v_hf}, held)
    naive_crop_k = fused[:KV_OUT]  # the buggy behaviour: crop, no re-permute
    split = split_hf_tensors(fused, held)

    assert not np.array_equal(naive_crop_k, split[k_name]), "re-permute must change the K half vs a naive crop"
    np.testing.assert_array_equal(split[k_name], k_hf, err_msg="correct K must equal the original HF k_proj")
    np.testing.assert_array_equal(split[v_name], v_hf, err_msg="V must be recovered, not dropped")
