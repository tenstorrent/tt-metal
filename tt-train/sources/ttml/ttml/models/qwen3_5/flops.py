# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Training FLOPs calculation for the Qwen3.5 architecture.

Same convention as the other ttml models (PaLM): 6 * N for the parameters, plus the sequence-mixing work that is
not a parameter matmul:
  - gated full-attention layers: the usual 12 * H * Q * T per layer (scores and weighted sum, forward + backward);
  - Gated DeltaNet layers: the chunked delta rule, per value head and token, reads and updates a K x V state
    (2 * K * V each) and mixes within a chunk of C tokens (2 * C * (K + V)); x 3 for forward + backward.
"""

from __future__ import annotations

DELTANET_CHUNK = 64  # chunk size used by ttml.ops.chunk_gated_delta_rule in Qwen3_5GatedDeltaNet


def calculate_flops_per_token(config, seq_len: int) -> int:
    """Training FLOPs per token for a ``Qwen3_5Config`` at sequence length ``seq_len``."""
    h = config.hidden_size
    head_dim = config.head_dim
    q_out = config.num_attention_heads * head_dim
    kv_out = config.num_key_value_heads * head_dim

    # Gated attention: q_proj is twice q_out wide (queries and their output gate), plus q_norm / k_norm.
    attention_params = h * 2 * q_out + 2 * h * kv_out + q_out * h + 2 * head_dim

    # Gated DeltaNet: in_proj_qkv / z / b / a, out_proj, 4 conv taps, A_log, dt_bias, gated-norm weight.
    k_dim = config.linear_num_key_heads * config.linear_key_head_dim
    v_dim = config.linear_num_value_heads * config.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim
    hv = config.linear_num_value_heads
    deltanet_params = (
        h * conv_dim
        + h * v_dim
        + 2 * h * hv
        + v_dim * h
        + config.linear_conv_kernel_dim * conv_dim
        + 2 * hv
        + config.linear_value_head_dim
    )

    # Every layer: SwiGLU MLP and two RMSNorms.
    mlp_params = 3 * h * config.intermediate_size + 2 * h

    n_full = sum(t == "full_attention" for t in config.layer_types)
    n_linear = len(config.layer_types) - n_full
    transformer_params = n_full * attention_params + n_linear * deltanet_params + len(config.layer_types) * mlp_params

    # LM head and final norm (the embedding is a lookup: no FLOPs).
    N = transformer_params + config.vocab_size * h + h

    attention_flops = 12 * n_full * config.num_attention_heads * head_dim * seq_len
    k, v = config.linear_key_head_dim, config.linear_value_head_dim
    deltanet_flops = 3 * n_linear * hv * (4 * k * v + 2 * DELTANET_CHUNK * (k + v))

    return int(6 * N + attention_flops + deltanet_flops)
