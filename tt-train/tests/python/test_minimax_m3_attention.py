# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1 attention in ttml against a torch reference.

The reference takes M3.1's own pieces from ``models/demos/minimax_m3/reference/model.py`` (the QK-norm with
``1 + w``, the partial RoPE tables and rotation) and runs them with plain causal attention: up to 2,048 tokens M3.1's
sparse attention keeps every key block, so the two are the same. Random weights in the HF layout go through
``weights_from_hf`` into ttml, so a wrong row order or norm fold shows up as a mismatch. Inputs and weights are bf16
values on both sides, and the norm weights are chosen so that ``1 + w`` is a bf16 value too, so the comparison
measures the device math only.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest
import torch

import ttml
from tensor_helpers import to_device
from ttml.common.utils import build_causal_mask, unpermute_proj_rows
from ttml.models.minimax_m3 import MiniMaxM3Attention, MiniMaxM3Config, weights_from_hf

from models.demos.minimax_m3.reference.model import build_rope, partial_rope, rms_norm
from models.demos.minimax_m3.utils.model_variant import load_config, with_layer_schedule
from tests.ttnn.utils_for_testing import assert_with_pcc

SEED = 2026
M31 = "MiniMax-M3.1"
# Issue bar for layer outputs; used for the gradients too.
PCC = 0.99


@pytest.fixture(autouse=True)
def reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


def _bf16(array: np.ndarray) -> np.ndarray:
    """``array`` rounded to bf16, as fp32."""
    return np.asarray(array, dtype=np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def _hf_config(hidden_size: int) -> dict:
    """The in-tree M3.1 text config with ``hidden_size`` and one layer of causal attention."""
    return with_layer_schedule(load_config(M31, hidden_size=hidden_size), moe_layer_freq=[0], sparse_attention_freq=[0])


def _ttml_config(hf: dict, max_position_embeddings: int) -> MiniMaxM3Config:
    sparse = hf["sparse_attention_config"]
    return MiniMaxM3Config(
        hidden_size=hf["hidden_size"],
        num_attention_heads=hf["num_attention_heads"],
        num_key_value_heads=hf["num_key_value_heads"],
        head_dim=hf["head_dim"],
        rotary_dim=hf["rotary_dim"],
        rope_theta=float(hf["rope_theta"]),
        rms_norm_eps=hf["rms_norm_eps"],
        max_position_embeddings=max_position_embeddings,
        sparse_block_size=sparse["sparse_block_size"],
        sparse_topk_blocks=sparse["sparse_topk_blocks"],
    )


def _hf_weights(cfg: MiniMaxM3Config, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Random weights of one layer's ``self_attn`` under their HF names."""
    q_out, kv_out = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim

    def normal(shape, std):
        return _bf16(rng.standard_normal(shape, dtype=np.float32) * std)

    def norm_weight():
        # w such that 1 + w is a bf16 value, the value the folded device weight holds.
        return _bf16(1.0 + normal((cfg.head_dim,), 0.3)) - 1.0

    return {
        "q_proj.weight": normal((q_out, cfg.hidden_size), 0.02),
        "k_proj.weight": normal((kv_out, cfg.hidden_size), 0.02),
        "v_proj.weight": normal((kv_out, cfg.hidden_size), 0.02),
        "o_proj.weight": normal((cfg.hidden_size, q_out), 0.02),
        "q_norm.weight": norm_weight(),
        "k_norm.weight": norm_weight(),
    }


def _rope_params(cfg: MiniMaxM3Config) -> ttml.ops.rope.RotaryEmbeddingParams:
    return ttml.ops.rope.build_rope_params(
        cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta, rotary_dim=cfg.rotary_dim
    )


def _reference(hf: dict, weights: dict, x: np.ndarray, upstream: np.ndarray):
    """Reference output, input gradient and HF weight gradients of ``mean(attention(x) * upstream)``, in fp32."""
    w = {name: torch.from_numpy(array).requires_grad_() for name, array in weights.items()}
    x_t = torch.from_numpy(x).requires_grad_()
    batch, seq_len, _ = x.shape
    n_q, n_kv = hf["num_attention_heads"], hf["num_key_value_heads"]
    head_dim, rotary_dim, eps = hf["head_dim"], hf["rotary_dim"], hf["rms_norm_eps"]
    cos, sin = build_rope(seq_len, rotary_dim, float(hf["rope_theta"]))

    def heads(name: str, n_heads: int) -> torch.Tensor:
        """[B, S, hidden] projected to [B, n_heads, S, head_dim]."""
        return (x_t @ w[name].T).view(batch, seq_len, n_heads, head_dim).transpose(1, 2)

    def normed_and_turned(prefix: str, n_heads: int) -> torch.Tensor:
        projected = heads(f"{prefix}_proj.weight", n_heads)
        return partial_rope(rms_norm(projected, w[f"{prefix}_norm.weight"], eps, gemma=True), cos, sin, rotary_dim)

    q, k, v = normed_and_turned("q", n_q), normed_and_turned("k", n_kv), heads("v_proj.weight", n_kv)
    # Query head h reads KV head h // (n_q // n_kv).
    k, v = k.repeat_interleave(n_q // n_kv, dim=1), v.repeat_interleave(n_q // n_kv, dim=1)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2).reshape(batch, seq_len, n_q * head_dim) @ w["o_proj.weight"].T
    (out * torch.from_numpy(upstream)).mean().backward()
    return out.detach().numpy(), x_t.grad.numpy(), {name: tensor.grad.numpy() for name, tensor in w.items()}


def _assert_pcc(what: str, expected: np.ndarray, actual: np.ndarray) -> None:
    """PCC check, printed so a device run shows the margins."""
    expected = torch.from_numpy(np.ascontiguousarray(expected, dtype=np.float32))
    actual = torch.from_numpy(np.ascontiguousarray(actual, dtype=np.float32))
    _, message = assert_with_pcc(expected, actual, PCC)
    print(f"{what}: PCC {message}")


def _grad(tensor) -> np.ndarray:
    grad = tensor.get_grad_tensor()
    assert grad is not None, "no gradient"
    return grad.to_numpy()


def test_unpermute_proj_rows_reorders_only_the_rotary_rows():
    """out[2i] = w[i], out[2i + 1] = w[half + i] for 2i < rotary_dim, the other rows in place, per head."""
    n_heads, per_head, rotary_dim, cols = 3, 8, 4, 2
    w = np.arange(n_heads * per_head * cols, dtype=np.float32).reshape(n_heads * per_head, cols)
    got, half = unpermute_proj_rows(w, n_heads, rotary_dim), rotary_dim // 2
    for head in range(n_heads):
        base = head * per_head
        for i in range(half):
            assert np.array_equal(got[base + 2 * i], w[base + i])
            assert np.array_equal(got[base + 2 * i + 1], w[base + half + i])
        assert np.array_equal(got[base + rotary_dim : base + per_head], w[base + rotary_dim : base + per_head])
    assert np.array_equal(unpermute_proj_rows(w[:, 0], n_heads, rotary_dim), got[:, 0]), "1-D rows move like 2-D"
    assert np.array_equal(unpermute_proj_rows(w, n_heads, per_head), unpermute_proj_rows(w, n_heads))
    with pytest.raises(RuntimeError, match="rotary_dim 3"):
        unpermute_proj_rows(w, n_heads, 3)


def test_config_defaults_are_m31():
    assert _ttml_config(load_config(M31), max_position_embeddings=2048) == MiniMaxM3Config()


def test_context_above_2048_tokens_is_refused():
    with pytest.raises(NotImplementedError, match="sparse attention"):
        MiniMaxM3Attention(MiniMaxM3Config(max_position_embeddings=4096), layer_idx=0, rope_params=None)


@pytest.mark.requires_device
@pytest.mark.parametrize("seq_len, offset", [(32, 0), (2048, 0), (64, 1984)])
def test_partial_rope_matches_reference(seq_len, offset):
    """RoPE with the partial tables equals the reference's partial_rope, in ttml's channel order, forward and back."""
    cfg = MiniMaxM3Config()
    rng = np.random.default_rng(SEED)
    x = _bf16(rng.standard_normal((1, 4, seq_len, cfg.head_dim)))
    upstream = _bf16(rng.standard_normal(x.shape))
    # order[i] is the HF channel at ttml channel i.
    order = unpermute_proj_rows(np.arange(cfg.head_dim), 1, cfg.rotary_dim)

    x_ref = torch.from_numpy(x).requires_grad_()
    cos, sin = build_rope(offset + seq_len, cfg.rotary_dim, cfg.rope_theta)
    ref = partial_rope(x_ref, cos[:, :, offset:], sin[:, :, offset:], cfg.rotary_dim)
    (ref * torch.from_numpy(upstream)).mean().backward()

    x_tt = to_device(x[..., order], requires_grad=True)
    out = ttml.ops.rope.rope(x_tt, _rope_params(cfg), offset)
    ttml.ops.unary.mean(ttml.ops.binary.mul(out, to_device(upstream[..., order]))).backward(False)
    out_np = out.to_numpy()

    _assert_pcc("rope output", ref.detach().numpy()[..., order], out_np)
    _assert_pcc("rope input grad", x_ref.grad.numpy()[..., order], _grad(x_tt))
    # cos 1 and sin 0 leave the channels past rotary_dim bit for bit.
    np.testing.assert_array_equal(out_np[..., cfg.rotary_dim :], x[..., order][..., cfg.rotary_dim :])


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "hidden_size, batch, seq_len, explicit_mask",
    [
        pytest.param(512, 2, 32, False, id="m31-heads-hidden512-s32"),
        pytest.param(512, 2, 256, True, id="m31-heads-hidden512-s256-mask"),
        pytest.param(512, 1, 2048, False, id="m31-heads-hidden512-s2048"),
    ],
)
def test_attention_matches_reference(hidden_size, batch, seq_len, explicit_mask):
    """Output, input gradient and every weight gradient match the reference's causal attention.

    M3.1's heads (64 query, 4 KV, head_dim 128, RoPE on 64) with a small hidden size, which keeps the test short; the
    hidden size only changes the projections' widths. ``explicit_mask`` passes a [1, 1, S, S] causal mask, as the
    trainers do, instead of the kernel's own causal mask.
    """
    hf = _hf_config(hidden_size)
    cfg = _ttml_config(hf, max_position_embeddings=seq_len)
    rng = np.random.default_rng(SEED)
    weights = _hf_weights(cfg, rng)
    x = _bf16(rng.standard_normal((batch, seq_len, hidden_size)))
    upstream = _bf16(rng.standard_normal(x.shape))

    ref_out, ref_dx, ref_grads = _reference(hf, weights, x, upstream)

    attn = MiniMaxM3Attention(cfg, layer_idx=0, rope_params=_rope_params(cfg))
    params = dict(attn.named_parameters())
    assert set(params) == {"q_proj.weight", "kv_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight"}
    for name, array in weights_from_hf(cfg, weights).items():
        ttml.autograd.assign_numpy(params[name], array)

    x_tt = to_device(x.reshape(batch, 1, seq_len, hidden_size), requires_grad=True)
    mask = build_causal_mask(seq_len, device=True) if explicit_mask else None
    out = attn(x_tt, mask)
    upstream_tt = to_device(upstream.reshape(batch, 1, seq_len, hidden_size))
    ttml.ops.unary.mean(ttml.ops.binary.mul(out, upstream_tt)).backward(False)

    _assert_pcc("output", ref_out, out.to_numpy().reshape(ref_out.shape))
    _assert_pcc("input grad", ref_dx, _grad(x_tt).reshape(ref_dx.shape))

    # The reference's gradients in ttml's layout; adding 1 to the norm weights does not change their gradient.
    r, kv_out = cfg.rotary_dim, cfg.num_key_value_heads * cfg.head_dim
    kv_grad = _grad(params["kv_proj.weight"]).reshape(2 * kv_out, hidden_size)
    expected = {
        "q_proj.weight": unpermute_proj_rows(ref_grads["q_proj.weight"], cfg.num_attention_heads, r),
        "kv_proj.weight (K rows)": unpermute_proj_rows(ref_grads["k_proj.weight"], cfg.num_key_value_heads, r),
        "kv_proj.weight (V rows)": ref_grads["v_proj.weight"],
        "o_proj.weight": ref_grads["o_proj.weight"],
        "q_norm.weight": unpermute_proj_rows(ref_grads["q_norm.weight"], 1, r),
        "k_norm.weight": unpermute_proj_rows(ref_grads["k_norm.weight"], 1, r),
    }
    actual = {
        "q_proj.weight": _grad(params["q_proj.weight"]),
        "kv_proj.weight (K rows)": kv_grad[:kv_out],
        "kv_proj.weight (V rows)": kv_grad[kv_out:],
        "o_proj.weight": _grad(params["o_proj.weight"]),
        "q_norm.weight": _grad(params["q_norm.weight"]),
        "k_norm.weight": _grad(params["k_norm.weight"]),
    }
    for name, want in expected.items():
        _assert_pcc(f"{name} grad", want, actual[name].reshape(want.shape))


@pytest.mark.requires_device
def test_rope_params_must_rotate_rotary_dim_channels():
    cfg = MiniMaxM3Config(max_position_embeddings=32)
    full_head = ttml.ops.rope.build_rope_params(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta)
    with pytest.raises(ValueError, match="rotary_dim=config.rotary_dim"):
        MiniMaxM3Attention(cfg, layer_idx=0, rope_params=full_head)
