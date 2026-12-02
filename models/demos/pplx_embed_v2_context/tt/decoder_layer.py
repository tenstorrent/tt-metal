# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Text decoder layer, both kinds (HF `Qwen3_5DecoderLayer`).

  h = h + mixer(input_layernorm(h))     mixer = GatedDeltaNet ("linear_attention") or GatedAttention
  h = h + mlp(post_attention_layernorm(h))

Contract
  forward(h, inputs)
  h     : [1, 1, N, hidden] TILE, residual dtype (float32 by default), packed rows N = B * S_pad.
  inputs: `TextInputs` (tt/text_model.py) with the per-call device tensors: batch_size,
          cos/sin (full-attention layers), cu_window_seqlens (full-attention layers),
          gdn_token_mask (GDN layers, None unless B > 1 with padding).
  output: [1, 1, N, hidden] TILE, residual dtype. `h` is consumed (deallocated) when
          `free_input=True`.
"""

from __future__ import annotations

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.attention import GatedAttention
from models.demos.pplx_embed_v2_context.tt.chunking import map_row_blocks
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig, TextConfig
from models.demos.pplx_embed_v2_context.tt.gated_deltanet import GatedDeltaNet
from models.demos.pplx_embed_v2_context.tt.mlp import MLP
from models.demos.pplx_embed_v2_context.tt.rms_norm import RMSNorm
from models.demos.pplx_embed_v2_context.tt.weights import require, substate


class DecoderLayer(LightweightModule):
    def __init__(self, layer_type: str, input_norm, mixer, post_norm, mlp, precision: PrecisionConfig, layer_idx: int):
        super().__init__()
        self.layer_type = layer_type
        self.input_norm = input_norm
        self.mixer = mixer
        self.post_norm = post_norm
        self.mlp = mlp
        self.precision = precision
        self.layer_idx = layer_idx

    @classmethod
    def from_state_dict(
        cls,
        layer_state: dict[str, torch.Tensor],
        cfg: TextConfig,
        layer_idx: int,
        device,
        precision: PrecisionConfig,
        cache_dir=None,
    ) -> "DecoderLayer":
        """layer_state: the `layers.{layer_idx}.` substate of the text state dict."""
        prefix = f"layers.{layer_idx}."
        layer_type = cfg.layer_types[layer_idx]
        if layer_type == "linear_attention":
            mixer = GatedDeltaNet.from_state_dict(
                substate(layer_state, "linear_attn"), cfg, device, precision, cache_dir, prefix + "linear_attn."
            )
        else:
            mixer = GatedAttention.from_state_dict(
                substate(layer_state, "self_attn"), cfg, device, precision, cache_dir, prefix + "self_attn."
            )

        def norm(name):
            return RMSNorm.from_weight(
                require(layer_state, f"{name}.weight", prefix),
                eps=cfg.rms_norm_eps,
                zero_centered=True,
                device=device,
                precision=precision,
                cache_dir=cache_dir,
                name=prefix + name,
            )

        mlp = MLP.from_state_dict(substate(layer_state, "mlp"), cfg, device, precision, cache_dir, prefix + "mlp.")
        return cls(
            layer_type, norm("input_layernorm"), mixer, norm("post_attention_layernorm"), mlp, precision, layer_idx
        )

    def load_device_weights(self) -> None:
        self.input_norm.load_device_weights()
        self.mixer.load_device_weights()
        self.post_norm.load_device_weights()
        self.mlp.load_device_weights()

    def mix(self, x: ttnn.Tensor, inputs) -> ttnn.Tensor:
        """Token mixer on the normed input x (bfloat16) -> residual dtype."""
        if self.layer_type == "linear_attention":
            return self.mixer(x, inputs.batch_size, token_mask=inputs.gdn_token_mask, token_chunk=inputs.token_chunk)
        return self.mixer(x, inputs.cos, inputs.sin, inputs.cu_window_seqlens, inputs=inputs)

    def _ffn_block(self, h2: ttnn.Tensor) -> ttnn.Tensor:
        """h2 + mlp(post_norm(h2)) on a block of rows (token-wise)."""
        p = self.precision
        x = self.post_norm(h2, out_dtype=p.activation_dtype)
        f = self.mlp(x)
        ttnn.deallocate(x)
        out = ttnn.add(h2, f, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=p.residual_dtype)
        ttnn.deallocate(f)
        return out

    def forward(self, h: ttnn.Tensor, inputs, free_input: bool = False) -> ttnn.Tensor:
        p = self.precision
        dram = ttnn.DRAM_MEMORY_CONFIG
        x = self.input_norm(h, out_dtype=p.activation_dtype)
        m = self.mix(x, inputs)
        ttnn.deallocate(x)
        h2 = ttnn.add(h, m, memory_config=dram, dtype=p.residual_dtype)
        ttnn.deallocate(m)
        if free_input:
            ttnn.deallocate(h)
        out = map_row_blocks(self._ffn_block, h2, inputs.token_chunk)
        ttnn.deallocate(h2)
        return out
