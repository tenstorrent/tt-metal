# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Reference CPU implementation of DeepSeek V3 Multi-Latent Attention (MLA) module.
This module can run with both downloaded weights from HuggingFace or random weights for testing.
"""

import copy
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.demos.deepseek_v3.reference.configuration_deepseek import DeepseekV3Config
from models.demos.deepseek_v3.reference.modeling_deepseek import (
    DeepseekV3Attention,
    DeepseekV3RMSNorm,
    apply_rotary_pos_emb,
)


class SoftmaxScaling(nn.Module):
    """SSMax parameters of one attention layer, under HF's names (``softmax_scaling.scale`` / ``.bias``, one value
    per head). Identity until loaded."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(num_heads))
        self.bias = nn.Parameter(torch.ones(num_heads))

    def forward(self, query_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """SSMax: head h's query at position p times ``scale_h * ln(p + 1) + bias_h``. query_states is
        [bsz, heads, seq, width]. The steps and their dtypes are HF's MistralLarge4TextSoftmaxScaling.forward:
        ln in float32, then everything in the query dtype."""
        log_pos = (position_ids + 1).float().log()
        log_pos, scale, bias = (x.to(query_states.dtype) for x in (log_pos, self.scale, self.bias))
        factor = scale[None, :, None] * log_pos[:, None, :] + bias[None, :, None]
        return query_states * factor.unsqueeze(-1)


class MLAReference(nn.Module):
    """
    Reference CPU implementation of Multi-Latent Attention (MLA) for DeepSeek V3.

    This is a wrapper around the DeepseekV3Attention module that provides:
    - Easy initialization with random or pretrained weights
    - Simplified interface for testing
    - Support for both prefill and decode modes

    Args:
        config: DeepseekV3Config with model configuration
        layer_idx: Index of the layer (used for caching)
    """

    def __init__(self, config: DeepseekV3Config, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        # Per-layer NoPE (Mistral Large 4: config.no_rope_layers, one entry per layer, 1 = RoPE). As HF's
        # MistralLarge4TextAttention builds such a layer: no rope columns at all, so q is nope only
        # (qk_nope + qk_rope wide), kv_a_proj_with_mqa gives the kv_lora_rank latent alone and kv_b_proj maps it
        # to heads * (qk_nope + qk_rope + v). The softmax scale's width is unchanged.
        uses_rope = getattr(config, "no_rope_layers", None)
        nope_layer = uses_rope is not None and not uses_rope[layer_idx]
        attention_config = config
        if nope_layer:
            attention_config = copy.copy(config)
            attention_config.qk_nope_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
            attention_config.qk_rope_head_dim = 0

        # Initialize the attention module for its weights and sub-modules (projections, rope, layernorms).
        # forward() is overridden below to use memory-efficient F.scaled_dot_product_attention.
        self.attention = DeepseekV3Attention(attention_config, layer_idx=layer_idx)

        if uses_rope is not None:
            # ML4 normalizes the KV latent with its checkpoint epsilon (1e-5). The vendored
            # DeepseekV3Attention constructs this norm with DeepSeek's default (1e-6).
            self.attention.kv_a_layernorm.variance_epsilon = config.rms_norm_eps

        # Mistral Small 4 carries a full YaRN block but applies NO mscale to the softmax scale --
        # `Mistral4Attention` sets `self.scaling = qk_head_dim ** -0.5` unconditionally and its
        # rotary reports attention_scaling = 1.0. DeepseekV3Attention.__init__ folds mscale^2 in
        # whenever `rope_scaling["mscale_all_dim"]` is truthy, which would make this reference
        # disagree with the model it is standing in for (and with tt/mla/mla.py, which honours the
        # same flag). Absent (-> False) on every other variant, so their scale is unchanged.
        if bool(getattr(config, "mla_disable_yarn_mscale", False)):
            self.attention.softmax_scale = (config.qk_nope_head_dim + config.qk_rope_head_dim) ** -0.5

        # Mistral's query temperature. Present only in Mistral's rope_scaling, so absent (-> None)
        # leaves every other variant unchanged. Re-derived rather than imported from
        # transformers.models.mistral4: this class is the vendored half of the reference head-to-head,
        # and sharing Mistral's helper would put the code under test on both sides.
        rope_scaling = getattr(config, "rope_scaling", None) or {}
        self.llama4_beta = rope_scaling.get("llama_4_scaling_beta")
        self.llama4_orig_max = rope_scaling.get("original_max_position_embeddings")
        if self.llama4_beta is not None and not self.llama4_orig_max:
            raise ValueError("llama_4_scaling_beta is set but rope_scaling has no original_max_position_embeddings")

        # Mistral Large 4's SSMax and LeRoPE, as HF's MistralLarge4TextAttention / MistralLarge4TextRotaryEmbedding
        # compute them; both absent (-> off) on every other variant. Written here from the HF source, not shared
        # with tt/mla: this class is the reference side of the device comparison.
        self.use_ssmax = bool(getattr(config, "ssmax_scaling", False))
        if self.use_ssmax:
            # On self.attention so the "model.layers.N.self_attn.*" state dict reaches it.
            self.attention.softmax_scaling = SoftmaxScaling(config.num_attention_heads)
        # LeRoPE's alpha is one tensor for the model, so it comes with the config; float32, outside the module's
        # parameters, so that .to(bfloat16) leaves it alone.
        self.lerope_alpha = None
        if getattr(config, "lerope", False):
            if getattr(config, "lerope_alpha", None) is None:
                raise ValueError("config.lerope is set but config.lerope_alpha is missing")
            self.lerope_alpha = torch.as_tensor(config.lerope_alpha).to(torch.float32)

        # Kimi-K3 deltas; both absent (-> False) on every other variant. A per-layer NoPE layer has no rotation
        # either (and, unlike Kimi-K3's, no rope columns: q_pe / k_pe below are zero wide).
        self.use_nope = bool(getattr(config, "mla_use_nope", False)) or nope_layer
        self.use_output_gate = bool(getattr(config, "mla_use_output_gate", False))
        if self.use_output_gate:
            # On self.attention so the "model.layers.N.self_attn.*" state dict reaches it.
            self.attention.g_proj = nn.Linear(
                config.hidden_size, config.num_attention_heads * config.v_head_dim, bias=False
            )

    def _llama4_attn_scale(self, position_ids: torch.Tensor) -> torch.Tensor:
        """``1 + beta*ln(1 + floor(pos/orig_max))``, shaped [bsz, 1, seq, 1] to broadcast over q.

        fp32 regardless of module dtype: the term sits just above 1.0 and adjacent windows are ~0.01
        apart by 50k, which bf16 cannot resolve.
        """
        pos = position_ids.to(torch.float32)
        scale = 1.0 + self.llama4_beta * torch.log(1.0 + torch.floor(pos / self.llama4_orig_max))
        return scale[:, None, :, None]

    def lerope_cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype, *, meta_style: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """LeRoPE's cos / sin rows [len(positions), qk_rope_head_dim] in apply_rotary_pos_emb's layout:
        YaRN's inverse frequencies times
        ``exp(alpha)``, the angle formed in float32 and cos / sin cast to ``dtype``, as HF's
        MistralLarge4TextRotaryEmbedding.forward does."""
        rotary = self.attention.rotary_emb
        # Recompute the YaRN frequencies in float32: the module's buffer follows .to(dtype).
        rotary._set_cos_sin_cache(seq_len=1, device=self.lerope_alpha.device, dtype=torch.float32)
        scaled_inv_freq = rotary.inv_freq.float() * self.lerope_alpha.exp()
        freqs = positions[:, None].float() * scaled_inv_freq
        emb = torch.stack((freqs, freqs), dim=-1).flatten(-2) if meta_style else torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[any] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[any]]:
        """
        Memory-efficient forward pass using F.scaled_dot_product_attention.

        Uses flash attention under the hood to avoid materializing the full [seq, seq]
        attention matrix, enabling runs at full 128k sequence length on CPU.

        Args:
            hidden_states: Input tensor of shape [batch_size, seq_len, hidden_size]
            attention_mask: Optional boolean selection [batch_size, 1, seq_len, seq_len] for full prefill.
                Each query attends to the selected causal keys.
            position_ids: Position IDs of shape [batch_size, seq_len]
            past_key_value: Cache for past key/value states
            output_attentions: Whether to output attention weights
            use_cache: Whether to use caching

        Returns:
            Tuple of (output_tensor, attention_weights, updated_cache)
        """
        attn = self.attention
        bsz, q_len, _ = hidden_states.size()

        if attention_mask is not None and (
            attention_mask.dtype != torch.bool or attention_mask.shape != (bsz, 1, q_len, q_len)
        ):
            raise ValueError("attention_mask must be a boolean [batch, 1, seq, seq] selection")

        if attention_mask is not None and past_key_value is not None and past_key_value.get_seq_length(attn.layer_idx):
            raise ValueError("attention_mask is supported for a full prefill only")

        # Q projection
        if attn.q_lora_rank is None:
            q = attn.q_proj(hidden_states)
        else:
            q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, attn.num_heads, attn.q_head_dim).transpose(1, 2)

        # Before the split; Mistral4Attention scales query_states after RoPE, which is equivalent --
        # wkv_b1 is a matmul and RoPE a rotation, so a per-row scale commutes with both.
        if self.llama4_beta is not None:
            if position_ids is None:
                raise ValueError("llama4 query scale needs position_ids for the absolute positions")
            q = q * self._llama4_attn_scale(position_ids).to(q.dtype)

        q_nope, q_pe = torch.split(q, [attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)

        # Absorbed Q: q_nope projected into latent space
        kv_b1_proj = attn.kv_b_proj.weight.view(attn.num_heads, -1, attn.kv_lora_rank)[:, : attn.qk_nope_head_dim]
        q_nope = torch.matmul(q_nope, kv_b1_proj)

        # KV projection
        compressed_kv = attn.kv_a_proj_with_mqa(hidden_states)
        compressed_kv, k_pe = torch.split(compressed_kv, [attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1)
        k_pe = k_pe.view(bsz, 1, q_len, attn.qk_rope_head_dim)
        k_nope = attn.kv_a_layernorm(compressed_kv).view(bsz, 1, q_len, attn.kv_lora_rank)

        # RoPE; NoPE (Kimi-K3) skips it -- q_pe / k_pe stay unrotated but are still concatenated below.
        sin = cos = None
        if not self.use_nope:
            kv_seq_len = k_nope.shape[-2]
            if past_key_value is not None:
                kv_seq_len += past_key_value.get_seq_length(attn.layer_idx)
            if self.lerope_alpha is None:
                cos, sin = attn.rotary_emb(k_nope, seq_len=kv_seq_len, meta_style=True)
                q_pe, k_pe = apply_rotary_pos_emb(q_pe, k_pe, cos, sin, position_ids, meta_style=True)
            else:
                if position_ids is None or not (position_ids == position_ids[:1]).all():
                    raise ValueError("LeRoPE needs position_ids, the same for every sequence of the batch")
                # One table row per token, at the token's own position, so any positions can be given.
                cos, sin = self.lerope_cos_sin(position_ids[0], k_nope.dtype, meta_style=True)
                rows = torch.arange(q_len, device=position_ids.device).expand(bsz, -1)
                q_pe, k_pe = apply_rotary_pos_emb(q_pe, k_pe, cos, sin, rows, meta_style=True)

        # Assemble query_states and key_states (KVPE)
        query_states = k_pe.new_empty(bsz, attn.num_heads, q_len, attn.kv_lora_rank + attn.qk_rope_head_dim)
        query_states[:, :, :, : attn.kv_lora_rank] = q_nope
        query_states[:, :, :, attn.kv_lora_rank :] = q_pe
        # SSMax scales the assembled query, after RoPE, as HF does.
        if self.use_ssmax:
            if position_ids is None:
                raise ValueError("SSMax needs position_ids for the absolute positions")
            query_states = attn.softmax_scaling(query_states, position_ids)

        key_states = k_pe.new_empty(bsz, 1, q_len, attn.kv_lora_rank + attn.qk_rope_head_dim)
        key_states[:, :, :, : attn.kv_lora_rank] = k_nope
        key_states[:, :, :, attn.kv_lora_rank :] = k_pe

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, _ = past_key_value.update(
                key_states, torch.empty((*key_states.shape[:-1], 0)), attn.layer_idx, cache_kwargs
            )

        # V is just the latent part of K
        value_states = key_states[:, :, :, : attn.kv_lora_rank]

        # Memory-efficient chunked attention for CPU
        # On CPU, F.scaled_dot_product_attention uses the math kernel which materializes
        # the full [heads, seq, seq] attention matrix. To avoid OOM at long sequence lengths,
        # we chunk along both the query sequence and head dimensions.
        SEQ_CHUNK = 4096
        HEAD_CHUNK = 16

        if attention_mask is None and q_len <= SEQ_CHUNK and attn.num_heads <= HEAD_CHUNK:
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states.expand(bsz, attn.num_heads, -1, -1),
                value_states.expand(bsz, attn.num_heads, -1, -1),
                is_causal=True,
                scale=attn.softmax_scale,
            )
        else:
            attn_output = torch.empty_like(query_states[:, :, :, : attn.kv_lora_rank])
            for h_start in range(0, attn.num_heads, HEAD_CHUNK):
                h_end = min(h_start + HEAD_CHUNK, attn.num_heads)
                q_heads = query_states[:, h_start:h_end, :, :]
                k_heads = key_states.expand(bsz, h_end - h_start, -1, -1)
                v_heads = value_states.expand(bsz, h_end - h_start, -1, -1)
                for seq_start in range(0, q_len, SEQ_CHUNK):
                    seq_end = min(seq_start + SEQ_CHUNK, q_len)
                    q_chunk = q_heads[:, :, seq_start:seq_end, :]
                    k_chunk = k_heads[:, :, :seq_end, :]
                    v_chunk = v_heads[:, :, :seq_end, :]
                    # Causal mask: Q at absolute position (seq_start + i) attends to K positions 0..(seq_start + i)
                    q_pos = torch.arange(seq_start, seq_end, device=q_chunk.device).unsqueeze(1)
                    k_pos = torch.arange(0, seq_end, device=q_chunk.device).unsqueeze(0)
                    causal_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                    if attention_mask is not None:
                        causal_mask = causal_mask & attention_mask[:, :, seq_start:seq_end, :seq_end]
                    attn_output[:, h_start:h_end, seq_start:seq_end, :] = F.scaled_dot_product_attention(
                        q_chunk,
                        k_chunk,
                        v_chunk,
                        attn_mask=causal_mask,
                        scale=attn.softmax_scale,
                    )

        # KV b2 projection (V head expansion)
        kv_b2_proj = attn.kv_b_proj.weight.view(attn.num_heads, -1, attn.kv_lora_rank)[:, -attn.v_head_dim :].transpose(
            1, 2
        )
        attn_output = torch.matmul(attn_output, kv_b2_proj)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, attn.num_heads * attn.v_head_dim)

        # Kimi-K3 output gate; head-major over the last dim, as the device path applies it after
        # nlp_concat_heads. Cannot move before wkv_b2: g * (attn @ W_b2) != (g * attn) @ W_b2.
        if self.use_output_gate:
            attn_output = attn_output * attn.g_proj(hidden_states).sigmoid()

        attn_output = attn.o_proj(attn_output)

        return attn_output, None, past_key_value

    @classmethod
    def from_pretrained(
        cls,
        config: DeepseekV3Config,
        state_dict: dict[str, torch.Tensor],
        layer_idx: int = 0,
        module_path: str = "model.layers.0.self_attn",
    ) -> "MLAReference":
        """
        Create MLA module from pretrained weights.

        Args:
            config: Model configuration
            state_dict: State dict containing pretrained weights
            layer_idx: Layer index (default: 0)
            module_path: Path prefix in state dict (default: "model.layers.0.self_attn")

        Returns:
            MLAReference module with loaded weights
        """
        module = cls(config, layer_idx=layer_idx)

        # Extract module-specific state dict
        if module_path:
            prefix = module_path + "."
            module_state_dict = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
        else:
            module_state_dict = state_dict

        # Load weights
        module.attention.load_state_dict(module_state_dict)
        return module

    @classmethod
    def from_random(
        cls,
        config: DeepseekV3Config,
        layer_idx: int = 0,
        seed: int = 42,
    ) -> "MLAReference":
        """
        Create MLA module with random weights for testing.

        Args:
            config: Model configuration
            layer_idx: Layer index (default: 0)
            seed: Random seed for reproducibility (default: 42)

        Returns:
            MLAReference module with random weights
        """
        # Set seed for reproducibility
        torch.manual_seed(seed)

        # Create module (weights are randomly initialized)
        module = cls(config, layer_idx=layer_idx)

        # Initialize weights using standard initialization
        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=config.initializer_range)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, DeepseekV3RMSNorm):
                if hasattr(m, "weight"):
                    nn.init.ones_(m.weight)

        module.apply(init_weights)
        return module


def create_mla_reference(
    config: DeepseekV3Config,
    state_dict: Optional[dict[str, torch.Tensor]] = None,
    layer_idx: int = 0,
    module_path: str = "model.layers.0.self_attn",
) -> MLAReference:
    """
    Convenient factory function to create MLA reference module.

    Args:
        config: Model configuration
        state_dict: State dict with weights (passed in, either pretrained weights or random weights)
        layer_idx: Layer index (default: 0)
        module_path: Path to module in state dict (default: "model.layers.0.self_attn")

    Returns:
        MLAReference module
    """

    if state_dict is None:
        raise ValueError("state_dict must be provided")
    return MLAReference.from_pretrained(config, state_dict, layer_idx, module_path)
