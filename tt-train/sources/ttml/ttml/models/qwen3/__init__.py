# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3 model package.

Implements the Qwen3 architecture:
  - Separate Q, K, V projections with QK-Norm (RMSNorm per head)
  - SwiGLU MLP
  - RoPE positional encoding
  - Grouped-query attention (GQA)
  - Explicit head_dim (can differ from hidden_size / num_heads)
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ttml.formats.hf import HfSpec

import ttnn
import ttml
from ttml.common.utils import build_rope_params_from_config
from ttml.modules import AbstractModuleBase, Embedding, ModuleList, LinearLayer

from .. import RunnerType, WeightTyingType, memory_efficient_runner
from .transformer import Qwen3Block, Qwen3RMSNorm
from .hf_format import _build_hf_spec, load_from_safetensors, patch_hf_config


@dataclass(frozen=True)
class Qwen3RopeScalingConfig:
    scaling_factor: float = 0.0
    high_freq_factor: float = 4.0
    low_freq_factor: float = 1.0
    original_context_length: int = 0


@dataclass(frozen=True)
class Qwen3Config:
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 256
    max_position_embeddings: int = 512
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    attention_dropout: float = 0.0
    rope_theta: float = 1000000.0
    runner_type: RunnerType = RunnerType.Default
    weight_tying: WeightTyingType = WeightTyingType.Disabled
    rope_scaling: Qwen3RopeScalingConfig = field(default_factory=Qwen3RopeScalingConfig)


def _is_positive_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def create_qwen3_config_from_hf(
    hf_config,
    max_sequence_length: int,
    runner_type: RunnerType = RunnerType.Default,
) -> Qwen3Config:
    """Create a Qwen3Config from a HuggingFace config object."""
    if (hidden_act := getattr(hf_config, "hidden_act", "silu")) != "silu":
        raise ValueError(f"hidden_act {hidden_act!r} is not supported, only 'silu'")
    raw_layer_types = getattr(hf_config, "layer_types", None)
    if getattr(hf_config, "use_sliding_window", False) or (
        isinstance(raw_layer_types, Iterable)
        and not isinstance(raw_layer_types, (str, bytes))
        and "sliding_attention" in raw_layer_types
    ):
        raise ValueError("sliding-window attention is not supported by TTML Qwen3")

    raw_rope_scaling = getattr(hf_config, "rope_scaling", None)
    raw_rope_params = getattr(hf_config, "rope_parameters", None)
    for field_name, val in (("rope_scaling", raw_rope_scaling), ("rope_parameters", raw_rope_params)):
        if val is not None and not isinstance(val, Mapping):
            raise TypeError(f"{field_name} must be a mapping or None, got {type(val).__name__}")
    # transformers v5 prefers a non-empty rope_scaling dict over rope_parameters when both are present.
    rope_params: Mapping = raw_rope_scaling or raw_rope_params or {}
    raw_rope_type = rope_params.get("rope_type")
    if raw_rope_type is None:
        raw_rope_type = rope_params.get("type")
    if raw_rope_type is None and any(k not in ("rope_theta", "rope_type", "type") for k in rope_params):
        raise ValueError(f"unrecognized rope scaling config {dict(rope_params)!r} is not supported")
    rope_type = "default" if raw_rope_type is None else raw_rope_type
    if rope_type == "llama3":
        factor = rope_params.get("factor")
        orig_len = rope_params.get("original_max_position_embeddings")
        if (
            not _is_positive_finite_number(factor)
            or isinstance(orig_len, bool)
            or not isinstance(orig_len, int)
            or orig_len <= 0
        ):
            raise ValueError(
                "llama3 rope scaling requires positive 'factor' and positive int 'original_max_position_embeddings' "
                f"(got factor={factor!r}, original_max_position_embeddings={orig_len!r})"
            )
        raw_high = rope_params.get("high_freq_factor")
        raw_low = rope_params.get("low_freq_factor")
        high_freq = 4.0 if raw_high is None else raw_high
        low_freq = 1.0 if raw_low is None else raw_low
        if (
            not (_is_positive_finite_number(high_freq) and _is_positive_finite_number(low_freq))
            or low_freq >= high_freq
        ):
            raise ValueError(
                "llama3 rope scaling requires positive finite low_freq_factor < high_freq_factor "
                f"(got low_freq_factor={low_freq!r}, high_freq_factor={high_freq!r})"
            )
        rope_scaling = Qwen3RopeScalingConfig(
            scaling_factor=float(factor),
            original_context_length=orig_len,
            high_freq_factor=float(high_freq),
            low_freq_factor=float(low_freq),
        )
    elif rope_type == "default":
        rope_scaling = Qwen3RopeScalingConfig()
    else:
        raise ValueError(f"rope type {rope_type!r} is not supported, only 'llama3' and 'default'")
    raw_theta = rope_params.get("rope_theta")
    if raw_theta is None:
        raw_theta = getattr(hf_config, "rope_theta", None)
    rope_theta = 1000000.0 if raw_theta is None else raw_theta

    raw_head_dim = getattr(hf_config, "head_dim", None)
    head_dim = hf_config.hidden_size // hf_config.num_attention_heads if raw_head_dim is None else raw_head_dim

    return Qwen3Config(
        vocab_size=hf_config.vocab_size,
        hidden_size=hf_config.hidden_size,
        intermediate_size=hf_config.intermediate_size,
        num_hidden_layers=hf_config.num_hidden_layers,
        num_attention_heads=hf_config.num_attention_heads,
        num_key_value_heads=hf_config.num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=max_sequence_length,
        rms_norm_eps=hf_config.rms_norm_eps,
        attention_bias=bool(getattr(hf_config, "attention_bias", False)),
        rope_theta=rope_theta,
        runner_type=runner_type,
        weight_tying=(
            WeightTyingType.Enabled if getattr(hf_config, "tie_word_embeddings", False) else WeightTyingType.Disabled
        ),
        rope_scaling=rope_scaling,
    )


class Qwen3(AbstractModuleBase):
    """Qwen3 transformer model.

    Architecture: token_embed -> N decoder blocks -> final_norm -> lm_head

    Args:
        config: Model configuration.
        track_memory: When > 0, insert memory snapshots every N layers
            (and after embedding / norm / LM-head).  Default 0 = disabled.
            Snapshots are recorded only when ``TTML_TRACK_MEMORY=1`` is set
            (see ``docs/MEMORY_TRACKING.md``).
    """

    def __init__(self, config: Qwen3Config, track_memory: int = 0) -> None:
        super().__init__()

        self.config = config
        self.track_memory = track_memory

        self.fc = LinearLayer(
            config.hidden_size,
            config.vocab_size,
            False,
            weight_init=ttml.init.normal(0.0, 0.02),
        )

        vocab_size_divisible_by_32 = (config.vocab_size + 31) // 32 * 32
        self.tok_emb = Embedding(
            vocab_size_divisible_by_32,
            config.hidden_size,
            weight_init=ttml.init.normal(0.0, 0.02),
        )

        if config.weight_tying == ttml.models.WeightTyingType.Enabled:
            self.tok_emb.weight = self.fc.weight
        else:
            # Rows past the vocab round it up to a tile; checkpoints and exports leave them out.
            self.tok_emb.weight.checkpoint_layout = {"logical_extent": (2, config.vocab_size)}

        rope_params = build_rope_params_from_config(config, config.head_dim)

        self.blocks = ModuleList(
            [Qwen3Block(config, layer_idx, rope_params) for layer_idx in range(config.num_hidden_layers)]
        )

        self.ln_fc = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _snapshot(self, x, fwd_label: str, bwd_label: str):
        if not self.track_memory:
            return x
        from ttml.common.memory_utils import memory_snapshot

        return memory_snapshot(x, fwd_label, bwd_label)

    def forward(
        self,
        input: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        past_key_values=None,
        new_tokens: Optional[int] = None,
        unpadded_token_positions: Optional[ttml.autograd.Tensor] = None,
    ) -> ttml.autograd.Tensor:
        """``unpadded_token_positions``: [B, S] UINT32 ROW_MAJOR, sharded like input, ids < max_position_embeddings."""
        TILE_SIZE = 32
        input_shape = input.shape()
        actual_seq_len = input_shape[-1]
        padded_seq_len = ((actual_seq_len + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE

        input_padded = input
        if padded_seq_len != actual_seq_len:
            padding = [(0, 0), (0, 0), (0, 0), (0, padded_seq_len - actual_seq_len)]
            input_val_padded = ttnn.pad(input.get_value(), padding=padding, value=0.0)
            input_padded = ttml.autograd.create_tensor(input_val_padded)

        tok_emb_out = self.tok_emb(input_padded)

        out = tok_emb_out
        if padded_seq_len != actual_seq_len:
            slice_start = [0, 0, 0, 0]
            slice_end = [
                tok_emb_out.shape()[0],
                tok_emb_out.shape()[1],
                actual_seq_len,
                tok_emb_out.shape()[3],
            ]
            step = [1, 1, 1, 1]
            out_val = ttnn.slice(tok_emb_out.get_value(), slice_start, slice_end, step)
            out = ttml.autograd.create_tensor(out_val)

        out = self._snapshot(out, "AFTER_EMBEDDING_FWD", "AFTER_EMBEDDING_BWD")

        position_offset = 0
        if past_key_values is not None:
            position_offset = past_key_values.get_seq_length()

        rope_positions = None
        if unpadded_token_positions is not None:
            rope_positions = ttml.ops.rope.RotaryEmbeddingPositions(unpadded_token_positions)
        for i, block in enumerate(self.blocks):
            if self.config.runner_type == ttml.models.RunnerType.MemoryEfficient:
                out = memory_efficient_runner(block, out, mask, past_key_values, position_offset, rope_positions)
            elif self.config.runner_type == ttml.models.RunnerType.Default:
                out = block(out, mask, past_key_values, position_offset, rope_positions)
            else:
                raise ValueError("Unknown runner type. Supported runner types ['default', 'memory_efficient']")
            if self.track_memory and (i + 1) % self.track_memory == 0:
                out = self._snapshot(out, f"AFTER_LAYER_{i}_FWD", f"AFTER_LAYER_{i}_BWD")

        out = self.ln_fc(out)
        out = self._snapshot(out, "AFTER_NORM_FWD", "AFTER_NORM_BWD")
        logits = self.fc(out)
        logits = self._snapshot(logits, "AFTER_LM_HEAD_FWD", "AFTER_LM_HEAD_BWD")
        return logits

    @classmethod
    def hf_spec(
        cls,
        config: Qwen3Config,
        parameter_names: Optional[Iterable[str]] = None,
        root: Optional[str] = None,
    ) -> HfSpec:
        """The HuggingFace conversion spec for a Qwen3 built from *config*."""
        return _build_hf_spec(config, parameter_names, root=root)


from .flops import calculate_flops_per_token

__all__ = [
    "Qwen3",
    "Qwen3Block",
    "Qwen3Config",
    "Qwen3RMSNorm",
    "Qwen3RopeScalingConfig",
    "calculate_flops_per_token",
    "create_qwen3_config_from_hf",
    "load_from_safetensors",
    "patch_hf_config",
]
