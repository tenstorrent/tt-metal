# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image connector path, run once per image.

    MLLM final states at the 256 query tokens [1, 256, 2048]
      -> proj_in (Linear + bias, 2048 -> 1536)
      -> connector Qwen2 (28 decoder layers, hidden 1536, 12 q / 2 kv heads of 128 with QKV bias, 1D RoPE
         theta 1e6, SwiGLU 1536 -> 8960, RMSNorm eps 1e-6, bidirectional attention), final norm
      -> proj_out (Linear + bias, 1536 -> 2560)                 = the DiT's cap_embedder input

Reference: `BailingMM2NativeForConditionalGeneration.get_condition_embeds_for_image_gen` (Ming-Image
modeling_bailingmm2.py). `connector_norm` is false for 0.2-Design (no L2 normalize) and the
ConditionedTransformer mlp is Identity, so proj_out's output goes to the DiT as is.

The connector is small (1.3B parameters, 256 tokens), so every device of the mesh holds the whole model and
runs it redundantly: no collectives, and the output is replicated, ready for any DiT layout. The decoder layers are
those of the other tt_dit text encoders (`encoders/transformer.py`), at their precision but with bf16 weights. The
attention logits are large here (|logit| ~ 7400, no qk-norm), so this path is the first to check if image quality drops.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn

from ...layers.linear import Linear
from ...layers.module import Module, ModuleList
from ..transformer import TransformerRmsNorm
from . import ops


@dataclass(frozen=True, kw_only=True)
class MingConnectorConfig:
    llm_hidden_size: int = 2048
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_layers: int = 28
    num_heads: int = 12
    num_kv_heads: int = 2
    head_dim: int = 128
    rope_theta: float = 1e6
    norm_eps: float = 1e-6
    out_size: int = 2560

    @classmethod
    def from_checkpoint(cls, weights_dir: str | Path) -> MingConnectorConfig:
        weights_dir = Path(weights_dir)
        c = json.loads((weights_dir / "connector" / "config.json").read_text())
        m = json.loads((weights_dir / "mlp" / "config.json").read_text())
        top = json.loads((weights_dir / "config.json").read_text())
        if m.get("connector_norm", True):
            msg = "connector_norm (L2 normalize after proj_out) is not implemented"
            raise NotImplementedError(msg)
        if m.get("img_gen_scales") != [16]:
            msg = f"only img_gen_scales [16] is supported, got {m.get('img_gen_scales')}"
            raise NotImplementedError(msg)
        return cls(
            llm_hidden_size=top["llm_config"]["hidden_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=c["num_key_value_heads"],
            head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
            rope_theta=c["rope_theta"],
            norm_eps=c["rms_norm_eps"],
            out_size=m["diffusion_c_input_dim"],
        )


class MingConnector(Module):
    """proj_in -> connector Qwen2 (bidirectional layers, final norm) -> proj_out, replicated on every device."""

    def __init__(self, config: MingConnectorConfig, *, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__()
        self.config = config
        self._device = mesh_device
        self.proj_in = Linear(config.llm_hidden_size, config.hidden_size, mesh_device=mesh_device)
        self.layers = ModuleList(
            ops.MingEncoderLayer(config, qkv_bias=True, qk_norm=False, mesh_device=mesh_device)
            for _ in range(config.num_layers)
        )
        self.norm = TransformerRmsNorm(config.hidden_size, eps=config.norm_eps, ctx=ops.replicated_context(mesh_device))
        self.proj_out = Linear(config.hidden_size, config.out_size, mesh_device=mesh_device)
        self._layer_inputs: dict[int, dict] = {}

    def _inputs(self, seq_len: int) -> dict:
        """The rotary tables and attention bias of every layer, for a sequence length that is a multiple of 32."""
        if seq_len not in self._layer_inputs:
            inv_freq = ops.inverse_frequencies(self.config.head_dim, self.config.rope_theta)
            angles = torch.outer(torch.arange(seq_len).float(), inv_freq)
            self._layer_inputs[seq_len] = {
                "pos_embeds": ops.rope_tables(angles, device=self._device),
                # The shared attention is causal unless it gets a bias, so a zero bias makes it bidirectional.
                "attn_bias": ttnn.zeros(
                    [1, 1, seq_len, seq_len], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self._device
                ),
            }
        return self._layer_inputs[seq_len]

    def forward(self, query_states: ttnn.Tensor) -> ttnn.Tensor:
        """query_states [1, 256, llm_hidden] bf16 replicated -> [1, 256, out_size] bf16 replicated."""
        x = self.proj_in.forward(query_states)
        for layer in self.layers:
            x = layer.forward(x, **self._inputs(x.shape[1]))
        return self.proj_out.forward(self.norm.forward(x))


def load_connector_state_dict(weights_dir: str | Path) -> dict[str, torch.Tensor]:
    """The MingConnector state dict from the checkpoint: connector/ (Qwen2, minus embed_tokens / lm_head, which
    the connector path never uses: it is fed inputs_embeds and returns hidden states) and proj_in / proj_out from
    mlp/model.safetensors."""
    weights_dir = Path(weights_dir)
    return {
        **ops.read_safetensors(weights_dir / "connector", "model.layers.", "model.norm.", strip="model."),
        **ops.read_safetensors(weights_dir / "mlp", "proj_in.", "proj_out."),
    }
