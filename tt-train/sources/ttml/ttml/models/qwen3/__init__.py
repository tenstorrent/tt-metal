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

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from ttml.formats.hf import HfSpec

import ttnn
import ttml
from ttml.common.utils import (
    NON_SEQ_ITERABLES,
    build_rope_params_from_config,
    is_positive_finite,
    validate_positive_int,
)
from ttml.modules import AbstractModuleBase, Embedding, ModuleList, LinearLayer

from .. import RunnerType, WeightTyingType, memory_efficient_runner
from .transformer import Qwen3Block, Qwen3RMSNorm


@dataclass(frozen=True)
class Qwen3RopeScalingConfig:
    scaling_factor: float = 0.0
    high_freq_factor: float = 4.0
    low_freq_factor: float = 1.0
    original_context_length: int = 0


def _optional_bool(value: Any, *, field_name: str) -> bool:
    if value is None:
        return False
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be bool or None, got {type(value).__name__}")
    return value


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

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
        ):
            object.__setattr__(self, name, validate_positive_int(getattr(self, name), what=name))
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {self.head_dim}")
        if not is_positive_finite(self.rms_norm_eps):
            raise ValueError(f"rms_norm_eps must be a finite positive number, got {self.rms_norm_eps!r}")
        object.__setattr__(self, "rms_norm_eps", float(self.rms_norm_eps))
        if not is_positive_finite(self.rope_theta):
            raise ValueError(f"rope_theta must be a finite positive number, got {self.rope_theta!r}")
        object.__setattr__(self, "rope_theta", float(self.rope_theta))
        if not isinstance(self.attention_bias, bool):
            raise TypeError(f"attention_bias must be bool, got {type(self.attention_bias).__name__}")

    @classmethod
    def from_hf(
        cls,
        hf_config: str | os.PathLike | Mapping[str, Any] | Any,
        max_position_embeddings: int,
        **overrides: Any,
    ) -> Qwen3Config:
        """The architecture of a HuggingFace Qwen3 checkpoint (directory, ``config.json``, mapping, or ``AutoConfig``)."""
        from ttml.formats.hf import parse_rope_config, read_hf_config

        if isinstance(hf_config, (str, os.PathLike)):
            hf_config = read_hf_config(hf_config)
        is_mapping = isinstance(hf_config, Mapping)

        def get(key: str, default: Any = None) -> Any:
            return hf_config.get(key, default) if is_mapping else getattr(hf_config, key, default)

        def req(key: str) -> Any:
            return hf_config[key] if is_mapping else getattr(hf_config, key)

        if (model_type := get("model_type", "qwen3")) != "qwen3":
            raise ValueError(f"model_type {model_type!r} is not a Qwen3 checkpoint")
        if (quantization := get("quantization_config", None)) is not None:
            method = (
                quantization.get("quant_method", "unknown")
                if isinstance(quantization, Mapping)
                else getattr(quantization, "quant_method", "unknown")
            )
            raise ValueError(f"quantized checkpoints ({method}) are not supported")
        if (hidden_act := get("hidden_act", "silu")) != "silu":
            raise ValueError(f"hidden_act {hidden_act!r} is not supported, only 'silu'")
        if _optional_bool(get("use_sliding_window", False), field_name="use_sliding_window"):
            raise ValueError("sliding-window attention is not supported by TTML Qwen3")
        num_hidden_layers = validate_positive_int(req("num_hidden_layers"), what="num_hidden_layers")
        raw_layer_types = get("layer_types", None)
        if raw_layer_types is not None:
            if isinstance(raw_layer_types, NON_SEQ_ITERABLES) or not isinstance(raw_layer_types, Sequence):
                raise TypeError(
                    f"layer_types must be a sequence of strings or None, got {type(raw_layer_types).__name__}"
                )
            layer_types = list(raw_layer_types)
            if "sliding_attention" in layer_types:
                raise ValueError("sliding-window attention is not supported by TTML Qwen3")
            if bad := [lt for lt in layer_types if lt != "full_attention"]:
                raise ValueError(f"unsupported layer_types {bad!r} in Qwen3 config; only 'full_attention' is supported")
            if len(layer_types) != num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(layer_types)}) must match num_hidden_layers ({num_hidden_layers})"
                )

        rope_theta, llama3 = parse_rope_config(hf_config, default_theta=1000000.0)
        rope_scaling = Qwen3RopeScalingConfig(**llama3) if llama3 is not None else Qwen3RopeScalingConfig()

        hidden_size = validate_positive_int(req("hidden_size"), what="hidden_size")
        num_heads = validate_positive_int(req("num_attention_heads"), what="num_attention_heads")
        raw_kv_heads = get("num_key_value_heads", None)
        num_kv_heads = num_heads if raw_kv_heads is None else raw_kv_heads
        raw_head_dim = get("head_dim", None)
        if raw_head_dim is None:
            if hidden_size % num_heads != 0:
                raise ValueError(
                    f"hidden_size {hidden_size} must be divisible by num_attention_heads {num_heads} when head_dim is omitted"
                )
            head_dim = hidden_size // num_heads
        else:
            head_dim = raw_head_dim

        raw_eps = get("rms_norm_eps", None)
        rms_norm_eps = 1e-6 if raw_eps is None else raw_eps
        if not is_positive_finite(rms_norm_eps):
            raise ValueError(f"rms_norm_eps must be a finite positive number, got {rms_norm_eps!r}")

        attention_bias = _optional_bool(get("attention_bias", False), field_name="attention_bias")
        tie_word_embeddings = _optional_bool(get("tie_word_embeddings", False), field_name="tie_word_embeddings")

        architecture = dict(
            vocab_size=req("vocab_size"),
            hidden_size=hidden_size,
            intermediate_size=req("intermediate_size"),
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=float(rms_norm_eps),
            attention_bias=attention_bias,
            rope_theta=rope_theta,
            weight_tying=WeightTyingType.Enabled if tie_word_embeddings else WeightTyingType.Disabled,
            rope_scaling=rope_scaling,
        )
        return cls(**{**architecture, **overrides})


def create_qwen3_config_from_hf(
    hf_config,
    max_sequence_length: int,
    runner_type: RunnerType = RunnerType.Default,
) -> Qwen3Config:
    """Create a Qwen3Config from a HuggingFace config object (delegates to :meth:`Qwen3Config.from_hf`)."""
    return Qwen3Config.from_hf(hf_config, max_sequence_length, runner_type=runner_type)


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
from .hf_format import _build_hf_spec, load_from_safetensors, patch_hf_config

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
