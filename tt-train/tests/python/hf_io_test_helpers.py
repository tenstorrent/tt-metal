# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared synthetic HuggingFace checkpoint fixtures for Qwen3 and DeepSeek HF I/O tests."""

from __future__ import annotations

import numpy as np
import pytest

from ttml.models import WeightTyingType
from ttml.models.deepseek import DeepSeekConfig
from ttml.models.qwen3 import Qwen3Config

# ---------------------------------------------------------------------------
# Qwen3 test dimensions & fixtures
# ---------------------------------------------------------------------------

QWEN3_HIDDEN = 64
QWEN3_HEADS = 4
QWEN3_KV_HEADS = 2
QWEN3_HEAD_DIM = 32
QWEN3_LAYERS = 2
QWEN3_INTERMEDIATE = 128
QWEN3_VOCAB = 120  # not a multiple of 32: the untied embedding is padded to 128 rows
QWEN3_SEQ = 32
QWEN3_ROPE_THETA = 1_000_000.0

# BF16 logit parity bounds against transformers float32 reference (a broken RoPE/QK-norm/KV mapping exceeds hundreds of ULP).
QWEN3_LOGITS_MAX_ULP = 32.0
QWEN3_LOGITS_P99_ULP = 8.0


def hf_qwen3(directory, tied: bool, bias: bool = False):
    """Save a small random ``Qwen3ForCausalLM`` into *directory* in bf16; return a prompt and HF's float32 logits."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    config = transformers.Qwen3Config(
        hidden_size=QWEN3_HIDDEN,
        intermediate_size=QWEN3_INTERMEDIATE,
        num_hidden_layers=QWEN3_LAYERS,
        num_attention_heads=QWEN3_HEADS,
        num_key_value_heads=QWEN3_KV_HEADS,
        head_dim=QWEN3_HEAD_DIM,
        vocab_size=QWEN3_VOCAB,
        max_position_embeddings=QWEN3_SEQ,
        attention_bias=bias,
        tie_word_embeddings=tied,
        rope_theta=QWEN3_ROPE_THETA,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)  # distinct gains, so a misordered norm shows
            else:
                param.copy_(torch.randn_like(param) * QWEN3_HIDDEN**-0.5)
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, QWEN3_VOCAB, (1, QWEN3_SEQ))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def ttml_qwen3_config(tied: bool, bias: bool = False) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=QWEN3_HIDDEN,
        intermediate_size=QWEN3_INTERMEDIATE,
        num_hidden_layers=QWEN3_LAYERS,
        num_attention_heads=QWEN3_HEADS,
        num_key_value_heads=QWEN3_KV_HEADS,
        head_dim=QWEN3_HEAD_DIM,
        vocab_size=QWEN3_VOCAB,
        max_position_embeddings=QWEN3_SEQ,
        attention_bias=bias,
        rope_theta=QWEN3_ROPE_THETA,
        weight_tying=WeightTyingType.Enabled if tied else WeightTyingType.Disabled,
    )


# ---------------------------------------------------------------------------
# DeepSeek-V3 test dimensions & fixtures
# ---------------------------------------------------------------------------

DEEPSEEK_DIM = 64
DEEPSEEK_INTER_DIM = 128
DEEPSEEK_MOE_INTER_DIM = 64
DEEPSEEK_LAYERS = 2
DEEPSEEK_DENSE_LAYERS = 1
DEEPSEEK_HEADS = 4
DEEPSEEK_ROUTED_EXPERTS = 4
DEEPSEEK_SHARED_EXPERTS = 1
DEEPSEEK_ACTIVATED_EXPERTS = 2
DEEPSEEK_EXPERT_GROUPS = 2
DEEPSEEK_LIMITED_GROUPS = 1
DEEPSEEK_KV_LORA_RANK = 32
DEEPSEEK_QK_NOPE_DIM = 32
DEEPSEEK_QK_ROPE_DIM = 32
DEEPSEEK_V_HEAD_DIM = 32
DEEPSEEK_VOCAB = 120  # not a multiple of 32: tok_emb and head are tile-padded to 128 rows
DEEPSEEK_SEQ = 32
DEEPSEEK_ROPE_THETA = 10000.0
DEEPSEEK_ROUTE_SCALE = 2.5

# BF16 logit parity bounds against transformers float32 reference. Set to 2x the dense-model bound (32/8) for MLA +
# sigmoid top-k MoE routing sensitivity; zeroing e_score_correction_bias shifts logits by ~118 peak / ~59 p99 ULP.
DEEPSEEK_LOGITS_MAX_ULP = 64.0
DEEPSEEK_LOGITS_P99_ULP = 16.0


def hf_deepseek(directory, *, q_lora_rank: int = 32):
    """Save a small random ``DeepseekV3ForCausalLM`` into *directory* in bf16; return a prompt and HF's fp32 logits."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    config = transformers.DeepseekV3Config(
        vocab_size=DEEPSEEK_VOCAB,
        hidden_size=DEEPSEEK_DIM,
        intermediate_size=DEEPSEEK_INTER_DIM,
        moe_intermediate_size=DEEPSEEK_MOE_INTER_DIM,
        num_hidden_layers=DEEPSEEK_LAYERS,
        first_k_dense_replace=DEEPSEEK_DENSE_LAYERS,
        num_attention_heads=DEEPSEEK_HEADS,
        num_key_value_heads=DEEPSEEK_HEADS,
        n_routed_experts=DEEPSEEK_ROUTED_EXPERTS,
        n_shared_experts=DEEPSEEK_SHARED_EXPERTS,
        num_experts_per_tok=DEEPSEEK_ACTIVATED_EXPERTS,
        n_group=DEEPSEEK_EXPERT_GROUPS,
        topk_group=DEEPSEEK_LIMITED_GROUPS,
        routed_scaling_factor=DEEPSEEK_ROUTE_SCALE,
        norm_topk_prob=True,
        q_lora_rank=q_lora_rank if q_lora_rank > 0 else None,
        kv_lora_rank=DEEPSEEK_KV_LORA_RANK,
        qk_nope_head_dim=DEEPSEEK_QK_NOPE_DIM,
        qk_rope_head_dim=DEEPSEEK_QK_ROPE_DIM,
        v_head_dim=DEEPSEEK_V_HEAD_DIM,
        max_position_embeddings=4096,
        rope_theta=DEEPSEEK_ROPE_THETA,
        rope_interleave=True,
        rope_scaling=None,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = transformers.DeepseekV3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)
            else:
                param.copy_(torch.randn_like(param) * DEEPSEEK_DIM**-0.5)
        for name, buf in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                # Non-zero distinct biases large enough to flip top-k routing if omitted or misordered.
                buf.copy_(torch.linspace(0.15, -0.15, buf.numel()))
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, DEEPSEEK_VOCAB, (1, DEEPSEEK_SEQ))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def ttml_deepseek_config(
    *,
    moe_type: str = "sparse_ep",
    q_lora_rank: int = 32,
    use_tp: bool = False,
    n_shared_experts: int = DEEPSEEK_SHARED_EXPERTS,
    moe_axis_name: str | None = None,
) -> DeepSeekConfig:
    return DeepSeekConfig(
        vocab_size=DEEPSEEK_VOCAB,
        dim=DEEPSEEK_DIM,
        inter_dim=DEEPSEEK_INTER_DIM,
        moe_inter_dim=DEEPSEEK_MOE_INTER_DIM,
        n_layers=DEEPSEEK_LAYERS,
        n_dense_layers=DEEPSEEK_DENSE_LAYERS,
        n_heads=DEEPSEEK_HEADS,
        n_routed_experts=DEEPSEEK_ROUTED_EXPERTS,
        n_shared_experts=n_shared_experts,
        n_activated_experts=DEEPSEEK_ACTIVATED_EXPERTS,
        n_expert_groups=DEEPSEEK_EXPERT_GROUPS,
        n_limited_groups=DEEPSEEK_LIMITED_GROUPS,
        score_func="sigmoid",
        route_scale=DEEPSEEK_ROUTE_SCALE,
        moe_type=moe_type,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=DEEPSEEK_KV_LORA_RANK,
        qk_nope_head_dim=DEEPSEEK_QK_NOPE_DIM,
        qk_rope_head_dim=DEEPSEEK_QK_ROPE_DIM,
        v_head_dim=DEEPSEEK_V_HEAD_DIM,
        max_seq_len=DEEPSEEK_SEQ,
        rope_theta=DEEPSEEK_ROPE_THETA,
        rms_norm_eps=1e-6,
        use_tp=use_tp,
        moe_axis_name=moe_axis_name,
    )
