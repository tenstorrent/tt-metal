# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Random MiniMax-M3.1 attention weights in the HF layout, and M3.1's attention as a torch reference, for the M3.1
tests."""

from __future__ import annotations

import numpy as np
import torch

import ttnn
from tensor_helpers import to_bf16
from ttml.models.minimax_m3 import MiniMaxM3Config

from models.demos.minimax_m3.reference.model import build_rope, partial_rope, rms_norm


def hf_attention_weights(cfg: MiniMaxM3Config, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Random bf16 weights of one layer's ``self_attn`` under their HF names."""
    q_out, kv_out = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim

    def normal(shape, std):
        return to_bf16(rng.standard_normal(shape, dtype=np.float32) * std)

    def norm_weight():
        # w such that 1 + w is a bf16 value, the value the folded device weight holds.
        return to_bf16(1.0 + normal((cfg.head_dim,), 0.3)) - 1.0

    return {
        "q_proj.weight": normal((q_out, cfg.hidden_size), 0.02),
        "k_proj.weight": normal((kv_out, cfg.hidden_size), 0.02),
        "v_proj.weight": normal((kv_out, cfg.hidden_size), 0.02),
        "o_proj.weight": normal((cfg.hidden_size, q_out), 0.02),
        "q_norm.weight": norm_weight(),
        "k_norm.weight": norm_weight(),
    }


def reference_attention(hf: dict, w: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """M3.1's attention of ``x`` [B, S, hidden], from the reference's own pieces (the QK-norm with ``1 + w``, the partial
    RoPE tables and rotation) and plain causal attention: up to 2,048 tokens M3.1's sparse attention keeps every key
    block, so the two are the same. ``w`` holds one layer's ``self_attn`` weights under their HF names, as torch
    tensors, so the result differentiates and composes into a larger reference."""
    batch, seq_len, _ = x.shape
    n_q, n_kv = hf["num_attention_heads"], hf["num_key_value_heads"]
    head_dim, rotary_dim, eps = hf["head_dim"], hf["rotary_dim"], hf["rms_norm_eps"]
    cos, sin = build_rope(seq_len, rotary_dim, float(hf["rope_theta"]), dtype=x.dtype)

    def heads(name: str, n_heads: int) -> torch.Tensor:
        """[B, S, hidden] projected to [B, n_heads, S, head_dim]."""
        return (x @ w[name].T).view(batch, seq_len, n_heads, head_dim).transpose(1, 2)

    def normed_and_turned(prefix: str, n_heads: int) -> torch.Tensor:
        projected = heads(f"{prefix}_proj.weight", n_heads)
        return partial_rope(rms_norm(projected, w[f"{prefix}_norm.weight"], eps, gemma=True), cos, sin, rotary_dim)

    q, k, v = normed_and_turned("q", n_q), normed_and_turned("k", n_kv), heads("v_proj.weight", n_kv)
    # Query head h reads KV head h // (n_q // n_kv).
    k, v = k.repeat_interleave(n_q // n_kv, dim=1), v.repeat_interleave(n_q // n_kv, dim=1)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    return out.transpose(1, 2).reshape(batch, seq_len, n_q * head_dim) @ w["o_proj.weight"].T


def device_grad(tensor) -> np.ndarray:
    """The gradient a device tensor holds, in fp32; it must have one."""
    grad = tensor.get_grad_tensor()
    assert grad is not None, "no gradient"
    return grad.to_numpy(ttnn.DataType.FLOAT32)
