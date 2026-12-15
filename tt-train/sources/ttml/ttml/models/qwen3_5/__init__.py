# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 dense text model for training in ttml (sizes with at most 32 DeltaNet value heads: 0.8B to 9B).

Architecture: token_embed -> N decoder blocks (3 Gated DeltaNet : 1 gated attention) -> final_norm -> lm_head.
The vision tower and the multi-token-prediction head of the HF checkpoint are not modelled: they are left out on
load and copied through unchanged by ``export_hf_model``.

    model, cfg = from_pretrained("Qwen/Qwen3.5-9B", max_sequence_length=2048, fsdp=True,
                                 precision={"master_dtype": "float32", "reduce_dtype": "float32"})
    ...train...
    export_hf_model(model, cfg, "out/hf", hf_source_dir=<HF snapshot dir>)

Packed SFT (several examples per sequence, isolated from each other) is in ``packing.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import ttml
import ttnn
from ttml.common.utils import build_rope_params_from_config
from ttml.models import RunnerType, WeightTyingType, memory_efficient_runner
from ttml.models.qwen3 import Qwen3RopeScalingConfig
from ttml.models.qwen3.transformer import Qwen3RMSNorm
from ttml.modules import AbstractModuleBase, Embedding, LinearLayer, ModuleList

from .flops import calculate_flops_per_token
from .gated_deltanet import Qwen3_5GatedDeltaNet
from .transformer import Qwen3_5Block
from .safetensors_loader import export_hf_model, load_from_safetensors, resolve_checkpoint_dir


MAX_DELTANET_VALUE_HEADS = 32  # chunk_gated_delta_rule backward: one tile of value heads


@dataclass(frozen=True)
class Qwen3_5Config:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    rotary_dim: int = 64
    attention_bias: bool = False
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    full_attention_interval: int = 4
    layer_types: tuple[str, ...] = ()  # empty: a full-attention layer every full_attention_interval layers
    vocab_size: int = 248320
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    runner_type: RunnerType = RunnerType.Default
    weight_tying: WeightTyingType = WeightTyingType.Disabled
    rope_scaling: Qwen3RopeScalingConfig = field(default_factory=Qwen3RopeScalingConfig)

    def __post_init__(self) -> None:
        if not self.layer_types:
            interval = self.full_attention_interval
            layout = tuple(
                "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            )
            object.__setattr__(self, "layer_types", layout)
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(f"{len(self.layer_types)} layer_types for {self.num_hidden_layers} layers")
        unknown = set(self.layer_types) - {"linear_attention", "full_attention"}
        if unknown:
            raise ValueError(f"unknown layer_types {sorted(unknown)}")


def create_qwen3_5_config_from_hf(
    hf_config, max_sequence_length: int, runner_type: RunnerType = RunnerType.Default
) -> Qwen3_5Config:
    """Build a Qwen3_5Config from an HF ``Qwen3_5Config`` (or its ``text_config``) or a plain dict."""
    get = (
        (lambda k, d=None: hf_config.get(k, d))
        if isinstance(hf_config, dict)
        else (lambda k, d=None: getattr(hf_config, k, d))
    )
    tie = get("tie_word_embeddings", False)
    text = get("text_config")
    if text is not None:
        hf_config = text
        get = (
            (lambda k, d=None: hf_config.get(k, d))
            if isinstance(hf_config, dict)
            else (lambda k, d=None: getattr(hf_config, k, d))
        )
        tie = get("tie_word_embeddings", tie)
    # Newer configs nest the RoPE settings in rope_parameters; older ones keep them at the top level.
    rope = {
        "rope_type": get("rope_type", "default"),
        "rope_theta": get("rope_theta", 10_000_000.0),
        "partial_rotary_factor": get("partial_rotary_factor", 0.25),  # HF Qwen3.5 default
        **(get("rope_parameters") or {}),
    }
    head_dim = get("head_dim") or get("hidden_size") // get("num_attention_heads")
    rotary_dim = int(head_dim * rope["partial_rotary_factor"])
    if rope["rope_type"] != "default":
        raise ValueError(f"rope_type {rope['rope_type']!r} is not supported")
    return Qwen3_5Config(
        hidden_size=get("hidden_size"),
        intermediate_size=get("intermediate_size"),
        num_hidden_layers=get("num_hidden_layers"),
        num_attention_heads=get("num_attention_heads"),
        num_key_value_heads=get("num_key_value_heads"),
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        attention_bias=get("attention_bias", False),
        linear_num_key_heads=get("linear_num_key_heads"),
        linear_num_value_heads=get("linear_num_value_heads"),
        linear_key_head_dim=get("linear_key_head_dim"),
        linear_value_head_dim=get("linear_value_head_dim"),
        linear_conv_kernel_dim=get("linear_conv_kernel_dim", 4),
        full_attention_interval=get("full_attention_interval", 4),
        layer_types=tuple(get("layer_types") or ()),
        vocab_size=get("vocab_size"),
        max_position_embeddings=max_sequence_length,
        rms_norm_eps=get("rms_norm_eps", 1e-6),
        rope_theta=float(rope["rope_theta"]),
        runner_type=runner_type,
        weight_tying=WeightTyingType.Enabled if tie else WeightTyingType.Disabled,
    )


class Qwen3_5(AbstractModuleBase):
    """Qwen3.5 dense text model. Same forward signature as ``ttml.models.qwen3.Qwen3``."""

    def __init__(self, config: Qwen3_5Config) -> None:
        if config.linear_num_value_heads > MAX_DELTANET_VALUE_HEADS:
            # Checked before allocating weights (e.g. Qwen3.5-27B, 48 heads): the chunk_gated_delta_rule backward
            # handles at most 32 value heads.
            raise ValueError(
                f"linear_num_value_heads={config.linear_num_value_heads}: training supports at most "
                f"{MAX_DELTANET_VALUE_HEADS} DeltaNet value heads (chunk_gated_delta_rule backward)"
            )
        super().__init__()
        self.config = config
        self.fc = LinearLayer(config.hidden_size, config.vocab_size, False, weight_init=ttml.init.normal(0.0, 0.02))
        vocab_padded = (config.vocab_size + 31) // 32 * 32
        self.tok_emb = Embedding(vocab_padded, config.hidden_size, weight_init=ttml.init.normal(0.0, 0.02))
        if config.weight_tying == WeightTyingType.Enabled:
            self.tok_emb.weight = self.fc.weight

        rope_params = build_rope_params_from_config(
            config, config.head_dim
        )  # RoPE on the first config.rotary_dim channels
        self.blocks = ModuleList([Qwen3_5Block(config, i, rope_params) for i in range(config.num_hidden_layers)])
        self.ln_fc = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        past_key_values=None,
        new_tokens: int | None = None,
        unpadded_token_positions: ttml.autograd.Tensor | None = None,
        deltanet_reset: ttml.autograd.Tensor | None = None,
        conv_keep: ttml.autograd.Tensor | None = None,
    ) -> ttml.autograd.Tensor:
        """``deltanet_reset`` / ``conv_keep``: packed-sequence isolation for the DeltaNet layers (see ``packing``)."""
        seq_len = input.shape()[-1]
        if seq_len % 64 != 0:  # chunk_gated_delta_rule works on 64-token chunks
            raise ValueError(f"sequence length {seq_len} must be a multiple of 64 (pad the batch)")
        if seq_len > self.config.max_position_embeddings:  # the RoPE tables are built for this many positions
            raise ValueError(
                f"sequence length {seq_len} exceeds max_position_embeddings={self.config.max_position_embeddings}"
            )
        out = self.tok_emb(input)

        rope_positions = None
        if unpadded_token_positions is not None:
            rope_positions = ttml.ops.rope.RotaryEmbeddingPositions(unpadded_token_positions)
        args = (past_key_values, 0, rope_positions, deltanet_reset, conv_keep)
        for block in self.blocks:
            if self.config.runner_type == RunnerType.MemoryEfficient:
                # The runner keeps the arguments and re-runs the block with them during backward.
                out = memory_efficient_runner(block, out, mask, *args)
            else:
                out = block(out, mask, *args)
        return self.fc(self.ln_fc(out))


# Per-head DeltaNet parameters too small to shard into whole tiles over a mesh axis ([1, 1, 1, HV] gates, the
# [1, 1, 1, head_v_dim] gated-norm weight): FSDP keeps them replicated. The conv taps ([1, 1, 1, conv_dim], conv_dim a
# multiple of 1024 in every size) shard. Patterns match the parameter's own attribute name (as fully_shard's
# ``replicate`` does).
FSDP_REPLICATE = ["A_log", "dt_bias", "norm_weight"]


def fully_shard_model(
    net: Qwen3_5,
    *,
    replicate: list[str] | None = None,
    block_reduce_dtype: ttnn.DataType | None = None,
    head_reduce_dtype: ttnn.DataType | None = ttnn.DataType.BFLOAT16,
) -> None:
    """Wrap a Qwen3.5 model with ``ttml.fsdp.fully_shard`` on the mesh's ``fsdp`` axis (``from_pretrained`` and
    ``train.py``): every decoder block, then, when untied, the embedding and the LM head, then the root.

    The untied embedding and head are about 1B parameters each at a 248k vocabulary: as their own units their full
    gradients are built one at a time, and ``head_reduce_dtype`` (bf16 by default) keeps each at 2 GB. The head stays
    gathered from its forward to its backward. A tied weight stays in the root unit: the embedding and the LM head both
    read it, and a unit around only one of them would leave the other reading its local shard. ``replicate`` defaults
    to ``FSDP_REPLICATE``.
    """
    replicate = FSDP_REPLICATE if replicate is None else replicate
    for block in net.blocks:
        ttml.fsdp.fully_shard(block, reshard_after_forward=True, replicate=replicate, reduce_dtype=block_reduce_dtype)
    if net.config.weight_tying == WeightTyingType.Disabled:
        ttml.fsdp.fully_shard(net.tok_emb, reshard_after_forward=True, reduce_dtype=head_reduce_dtype)
        # The LM head runs last in forward and first in backward: kept gathered in between, it skips one all-gather a
        # step (9B, 8 x p150: same peak memory, 1.5% faster).
        ttml.fsdp.fully_shard(net.fc, reshard_after_forward=False, reduce_dtype=head_reduce_dtype)
    ttml.fsdp.fully_shard(net, reshard_after_forward=True, replicate=replicate)


def from_pretrained(
    model: str | Path,
    max_sequence_length: int,
    *,
    runner_type: RunnerType = RunnerType.MemoryEfficient,
    precision: dict | None = None,
    fsdp: bool = False,
    block_reduce_dtype: ttnn.DataType | None = None,
    head_reduce_dtype: ttnn.DataType | None = ttnn.DataType.BFLOAT16,
    num_hidden_layers: int = 0,
) -> tuple[Qwen3_5, Qwen3_5Config]:
    """Build a Qwen3.5 model from an HF checkpoint (hub id or local directory) on the open device mesh.

    With ``fsdp`` the model is built lazily, sharded with ``fully_shard_model`` and materialised already sharded.
    ``precision`` (a ``training_config.precision`` block, e.g. fp32 master weights) is applied before the weights
    are loaded, so fp32 master weights receive the exact checkpoint values. ``block_reduce_dtype`` /
    ``head_reduce_dtype``: see ``fully_shard_model``. ``num_hidden_layers`` > 0 truncates the model (bring-up, tests).
    Returns ``(model, config)``.
    """
    import json

    from ttml.common.utils import apply_precision

    ckpt = resolve_checkpoint_dir(model)
    cfg = create_qwen3_5_config_from_hf(
        json.loads((ckpt / "config.json").read_text()), max_sequence_length, runner_type=runner_type
    )
    if num_hidden_layers:
        cfg = Qwen3_5Config(
            **{
                **cfg.__dict__,
                "num_hidden_layers": num_hidden_layers,
                "layer_types": cfg.layer_types[:num_hidden_layers],
            }
        )
    if fsdp:
        with ttml.lazy_init():
            net = Qwen3_5(cfg)
        fully_shard_model(net, block_reduce_dtype=block_reduce_dtype, head_reduce_dtype=head_reduce_dtype)
        ttml.materialize_module(net)
    else:
        net = Qwen3_5(cfg)
    apply_precision(net, precision)
    load_from_safetensors(net, ckpt, cfg)
    return net, cfg


__all__ = [
    "FSDP_REPLICATE",
    "Qwen3_5",
    "Qwen3_5Block",
    "Qwen3_5Config",
    "Qwen3_5GatedDeltaNet",
    "calculate_flops_per_token",
    "create_qwen3_5_config_from_hf",
    "export_hf_model",
    "from_pretrained",
    "fully_shard_model",
    "load_from_safetensors",
    "resolve_checkpoint_dir",
]
