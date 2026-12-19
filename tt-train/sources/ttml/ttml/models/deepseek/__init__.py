# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Nano DeepSeek-V3 model package.

Implements the DeepSeek-V3 architecture:
  - Multi-head Latent Attention (MLA) with low-rank Q/KV compression
  - DeepSeek-style Mixture of Experts (MoE) with group routing
  - SwiGLU activation in all feed-forward layers
  - RoPE applied only to a subspace of Q/K heads
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

if TYPE_CHECKING:
    from ttml.formats.hf import HfSpec

import numpy as np
import ttml
import ttnn
from ttml.common.utils import round_up_to_tile
from ttml.modules import AbstractModuleBase, ColumnParallelLinear, Embedding, LinearLayer, ModuleList

from .. import RunnerType, memory_efficient_runner
from .hf_format import _build_hf_spec, load_from_safetensors, patch_hf_config
from .transformer import RMSNormLayer, DeepSeekBlock


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"config.json contains non-standard JSON constant {token!r}")


def _positive_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


@dataclass
class DeepSeekConfig:
    """Configuration for nano DeepSeek-V3 model.

    All dimension fields must be divisible by 32 (tile alignment).
    """

    vocab_size: int = 32000
    dim: int = 512
    inter_dim: int = 1536
    moe_inter_dim: int = 256
    n_layers: int = 8
    n_dense_layers: int = 2
    n_heads: int = 8
    # MoE
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    n_expert_groups: int = 2
    n_limited_groups: int = 1
    score_func: str = "sigmoid"
    route_scale: float = 2.5
    # Activation of the routed experts under sparse_ep: "silu" (h = silu(gate) * up) or "swigluoai"
    # (h = (clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g), g = min(gate, limit)). The shared expert and
    # the dense layers run SiLU either way.
    routed_expert_activation: Literal["silu", "swigluoai"] = "silu"
    swiglu_alpha: float = 1.702
    swiglu_limit: float = 7.0
    # MoE FFN variant:
    #   dense     — on-device masked experts, reference/debug path (no grouping)
    #   sparse_ep — moe_group/ungroup sparse dispatch with expert-parallel experts
    # sparse_ep partitions the expert list across the "tp" axis (use_tp) or
    # moe_axis_name; with no such axis (single chip) it degenerates to
    # single-device sparse (EP size 1) via SparseMoEEP.
    moe_type: Literal["dense", "sparse_ep"] = "sparse_ep"
    # MLA (q_lora_rank=0 means direct Q projection without LoRA bottleneck)
    q_lora_rank: int = 256
    kv_lora_rank: int = 128
    qk_nope_head_dim: int = 64
    qk_rope_head_dim: int = 32
    v_head_dim: int = 64
    # RoPE & norms
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    # Execution
    runner_type: RunnerType = RunnerType.Default
    # MoE axis. If set and the active mesh has an axis with this name
    # (size > 1), sparse_ep MoE blocks use SparseMoEEP — the routed expert
    # list is partitioned across that axis. Set to None to disable.
    moe_axis_name: str | None = None
    # Full-model TP on the named mesh axis ``"tp"`` (attention, dense MLP,
    # LM head, and sparse MoE). When True, ``SparseMoEEP`` uses ``"tp"``
    # directly; ``moe_axis_name`` is only for MoE-only EP experiments
    # when this flag is False.
    use_tp: bool = False

    @classmethod
    def from_hf(
        cls,
        hf_config: str | os.PathLike[str] | Mapping[str, Any] | Any,
        max_seq_len: int | None = None,
        **overrides,
    ) -> DeepSeekConfig:
        """Build a :class:`DeepSeekConfig` from a HuggingFace DeepSeek-V3 checkpoint directory, ``config.json``,
        mapping, or ``PreTrainedConfig``, refusing architecture options TTML DeepSeek does not implement."""
        if isinstance(hf_config, (str, os.PathLike)):
            path = Path(hf_config)
            cfg_path = path / "config.json" if path.is_dir() else path
            raw_cfg: Mapping[str, Any] = json.loads(
                cfg_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
            )
        elif isinstance(hf_config, Mapping):
            raw_cfg = hf_config
        elif hasattr(hf_config, "to_dict") and callable(hf_config.to_dict):
            raw_cfg = hf_config.to_dict()
        else:
            raise TypeError(f"hf_config must be a path, mapping, or PreTrainedConfig, got {type(hf_config).__name__}")
        if not isinstance(raw_cfg, Mapping):
            raise ValueError(f"config.json must contain a JSON object, got {type(raw_cfg).__name__}")

        def _opt(key: str, default: Any) -> Any:
            val = raw_cfg.get(key)
            return default if val is None else val

        model_type = raw_cfg.get("model_type", "deepseek_v3")
        if model_type != "deepseek_v3":
            raise ValueError(f"model_type {model_type!r} is not a DeepSeek-V3 checkpoint")
        if (quantization := raw_cfg.get("quantization_config")) is not None:
            method = quantization.get("quant_method", "unknown") if isinstance(quantization, Mapping) else "unknown"
            raise ValueError(f"quantized checkpoints ({method}) are not supported")
        if not raw_cfg.get("rope_interleave", True):
            raise ValueError("TTML DeepSeek requires rope_interleave=True and does not permute half-split RoPE weights")
        if raw_cfg.get("attention_bias", False):
            raise ValueError("attention_bias=true is not supported by TTML DeepSeek")
        if (hidden_act := raw_cfg.get("hidden_act", "silu")) != "silu":
            raise ValueError(f"hidden_act {hidden_act!r} is not supported, only 'silu'")
        if (scoring_func := raw_cfg.get("scoring_func", "sigmoid")) != "sigmoid":
            raise ValueError(f"scoring_func {scoring_func!r} is not supported, only 'sigmoid'")
        if (topk_method := raw_cfg.get("topk_method", "noaux_tc")) != "noaux_tc":
            raise ValueError(f"topk_method {topk_method!r} is not supported, only 'noaux_tc'")
        moe_layer_freq = raw_cfg.get("moe_layer_freq", 1)
        if isinstance(moe_layer_freq, bool) or moe_layer_freq != 1:
            raise ValueError(f"moe_layer_freq={moe_layer_freq!r} is not supported, only 1")
        if not raw_cfg.get("norm_topk_prob", True):
            raise ValueError("norm_topk_prob=false is not supported by TTML DeepSeek")
        if raw_cfg.get("tie_word_embeddings", False):
            raise ValueError("tie_word_embeddings=true is not supported by TTML DeepSeek")

        n_heads = raw_cfg["num_attention_heads"]
        if (n_kv_heads := _opt("num_key_value_heads", n_heads)) != n_heads:
            raise ValueError(f"num_key_value_heads ({n_kv_heads}) must equal num_attention_heads ({n_heads}) for MLA")

        raw_rope_scaling = raw_cfg.get("rope_scaling")
        raw_rope_params = raw_cfg.get("rope_parameters")
        for field_name, val in (("rope_scaling", raw_rope_scaling), ("rope_parameters", raw_rope_params)):
            if val is not None and not isinstance(val, Mapping):
                raise TypeError(f"{field_name} must be a mapping or None, got {type(val).__name__}")
        # transformers v5 prefers a non-empty rope_scaling dict over rope_parameters.
        rope_dict: Mapping[str, Any] = raw_rope_scaling or raw_rope_params or {}
        raw_rope_type = rope_dict.get("rope_type")
        if raw_rope_type is None:
            raw_rope_type = rope_dict.get("type")
        if raw_rope_type not in (None, "default"):
            raise ValueError(
                f"rope scaling {raw_rope_type!r} is not supported by TTML DeepSeek (only unscaled 'default' RoPE)"
            )
        if raw_rope_type is None and any(k not in ("rope_theta", "rope_type", "type") for k in rope_dict):
            raise ValueError(f"unrecognized rope scaling config {dict(rope_dict)!r} is not supported by TTML DeepSeek")

        raw_theta = rope_dict.get("rope_theta")
        if raw_theta is None:
            raw_theta = _opt("rope_theta", 10000.0)

        # Match HF DeepseekV3Config defaults when optional keys are omitted, while mapping explicit null to 0.
        raw_q_lora = raw_cfg.get("q_lora_rank", 1536)
        raw_shared = raw_cfg.get("n_shared_experts", 1)
        raw_dense = raw_cfg.get("first_k_dense_replace", 3)
        architecture: dict[str, Any] = dict(
            vocab_size=raw_cfg["vocab_size"],
            dim=raw_cfg["hidden_size"],
            inter_dim=raw_cfg["intermediate_size"],
            moe_inter_dim=raw_cfg["moe_intermediate_size"],
            n_layers=raw_cfg["num_hidden_layers"],
            n_dense_layers=0 if raw_dense is None else raw_dense,
            n_heads=n_heads,
            n_routed_experts=_opt("n_routed_experts", 256),
            n_shared_experts=0 if raw_shared is None else raw_shared,
            n_activated_experts=_opt("num_experts_per_tok", 8),
            n_expert_groups=_opt("n_group", 8),
            n_limited_groups=_opt("topk_group", 4),
            score_func="sigmoid",
            route_scale=_positive_finite_float(_opt("routed_scaling_factor", 2.5), "routed_scaling_factor"),
            q_lora_rank=0 if raw_q_lora is None else raw_q_lora,
            kv_lora_rank=raw_cfg["kv_lora_rank"],
            qk_nope_head_dim=raw_cfg["qk_nope_head_dim"],
            qk_rope_head_dim=raw_cfg["qk_rope_head_dim"],
            v_head_dim=raw_cfg["v_head_dim"],
            max_seq_len=_opt("max_position_embeddings", 4096) if max_seq_len is None else max_seq_len,
            rope_theta=_positive_finite_float(raw_theta, "rope_theta"),
            rms_norm_eps=_positive_finite_float(_opt("rms_norm_eps", 1e-6), "rms_norm_eps"),
        )
        return cls(**{**architecture, **overrides})


class DeepSeek(AbstractModuleBase):
    """Nano DeepSeek-V3 transformer model.

    Architecture: token_embed -> N decoder blocks -> final_norm -> lm_head
    First n_dense_layers use dense SwiGLU MLP; remaining layers use MoE.
    """

    def __init__(self, config: DeepSeekConfig) -> None:
        super().__init__()
        self.config = config

        if config.use_tp:
            tp_size = ttml.mesh().axis_size("tp")
            self._validate_tp(config, tp_size)
            # The head splits the vocab across TP, so each rank's share must be whole tiles: a multiple of 32 * tp_size.
            self.padded_vocab_size = round_up_to_tile(config.vocab_size, 32 * tp_size)
            # Not gathered: under TP, train.py and SFTTrainer use the vocab-parallel cross-entropy.
            self.head = ColumnParallelLinear(
                config.dim,
                self.padded_vocab_size,
                has_bias=False,
                gather_output=False,
                axis_name="tp",
            )
        else:
            self.padded_vocab_size = round_up_to_tile(config.vocab_size)
            self.head = LinearLayer(config.dim, self.padded_vocab_size, has_bias=False)

        self.tok_emb = Embedding(self.padded_vocab_size, config.dim)
        # Canonical arrays and HF exports omit tile-padding rows beyond vocab_size.
        self.head.weight.checkpoint_layout = {"logical_extent": (2, config.vocab_size)}
        self.tok_emb.weight.checkpoint_layout = {"logical_extent": (2, config.vocab_size)}

        rope_params = ttml.ops.rope.build_rope_params(config.max_seq_len, config.qk_rope_head_dim, config.rope_theta)

        self.blocks = ModuleList([DeepSeekBlock(layer_id, config, rope_params) for layer_id in range(config.n_layers)])

        self.norm = RMSNormLayer(config.dim, epsilon=config.rms_norm_eps)
        self._tp_vocab_pad_bias: Optional[ttnn.Tensor] = None

    @staticmethod
    def _validate_tp(config: DeepSeekConfig, tp_size: int) -> None:
        """Fail fast if the full-model TP size can't evenly shard the model.

        Runs at model build (mesh in scope), not in the config dataclass.
        The MoE routed-expert count is validated in MoE.__init__ where the
        experts are actually EP-sharded.
        """
        # Attention shards heads; dense MLP shards its intermediate dim.
        if config.n_heads % tp_size != 0:
            raise ValueError(f"DeepSeek TP: n_heads ({config.n_heads}) must be divisible by TP size ({tp_size})")
        if config.inter_dim % tp_size != 0:
            raise ValueError(f"DeepSeek TP: inter_dim ({config.inter_dim}) must be divisible by TP size ({tp_size})")
        # MLA parallel linears shard the head-merged feature dims.
        widths = {
            "n_heads * qk_head_dim": config.n_heads * (config.qk_nope_head_dim + config.qk_rope_head_dim),
            "n_heads * (qk_nope_head_dim + v_head_dim)": config.n_heads * (config.qk_nope_head_dim + config.v_head_dim),
            "n_heads * v_head_dim": config.n_heads * config.v_head_dim,
        }
        for name, width in widths.items():
            if width % tp_size != 0:
                raise ValueError(f"DeepSeek TP: {name}={width} must be divisible by TP size ({tp_size})")

    def forward(
        self,
        tokens: ttml.autograd.Tensor,
        mask: Optional[ttml.autograd.Tensor] = None,
    ) -> ttml.autograd.Tensor:
        """Forward pass.

        Args:
            tokens: Token IDs [B, 1, 1, S]
            mask: Unused. DeepSeek attention is causal-only; the fused SDPA
                generates the causal mask on chip. Kept for the shared
                forward(input, mask) model interface.

        Returns:
            Logits [B, 1, S, vocab_size]. With ``use_tp``, vocab-sharded logits
            [B, 1, S, padded_vocab_size / tp] per device, padded columns set to -1e4.
        """

        # `mask` is unused: MLA is causal-only and generates its causal mask on chip
        # (see mla.py). It is still threaded to blocks to keep the shared
        # block(input, mask) / memory_efficient_runner call form intact.
        x = self.tok_emb(tokens)

        for block in self.blocks:
            if self.config.runner_type == RunnerType.MemoryEfficient:
                x = memory_efficient_runner(block, x, mask)
            else:
                x = block(x, mask)

        x = self.norm(x)
        logits = self.head(x)
        if self.padded_vocab_size != self.config.vocab_size:
            if self.config.use_tp:
                # Sharded logits can't be sliced: push the padded columns to -1e4 so the
                # vocab-parallel loss gives them zero probability and zero gradient.
                logits = ttml.ops.binary.add(
                    logits, self._vocab_pad_bias(logits.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype)
                )
            else:
                logits = ttml.ops.reshape.slice(logits, -1, 0, self.config.vocab_size)
        return logits

    def _vocab_pad_bias(self, dtype: ttnn.DataType) -> ttml.autograd.Tensor:
        """Additive [1, 1, 1, padded_vocab_size] bias in ``dtype``, vocab-sharded on "tp": -1e4 on padded columns."""
        if self._tp_vocab_pad_bias is None or self._tp_vocab_pad_bias.dtype != dtype:
            bias = np.zeros((1, 1, 1, self.padded_vocab_size), dtype=np.float32)
            bias[..., self.config.vocab_size :] = -1e4
            mapper = ttml.mesh().axis_mapper("tp", tdim=3)
            self._tp_vocab_pad_bias = ttml.autograd.Tensor.from_numpy(bias, ttnn.Layout.TILE, dtype, mapper).get_value(
                ttml.autograd.PreferredPrecision.NATIVE
            )
        return ttml.autograd.create_tensor(self._tp_vocab_pad_bias, requires_grad=False)

    def get_moe_layers(self):
        """Get all MoE layers for external load balance updates."""
        from .moe import MoE

        return [b.ffn for b in self.blocks if isinstance(b.ffn, MoE)]

    @classmethod
    def hf_spec(
        cls,
        config: DeepSeekConfig,
        parameter_names: Optional[Iterable[str]] = None,
        root: Optional[str] = None,
    ) -> HfSpec:
        """The HuggingFace conversion spec for a DeepSeek built from *config*."""
        return _build_hf_spec(config, parameter_names, root=root)


from .flops import calculate_flops_per_token

__all__ = [
    "DeepSeek",
    "DeepSeekConfig",
    "calculate_flops_per_token",
    "load_from_safetensors",
    "patch_hf_config",
]
