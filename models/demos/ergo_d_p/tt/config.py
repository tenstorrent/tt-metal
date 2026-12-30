# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Amazon Ergo configuration, read from the checkpoint's ``config.json``.

Ergo is not in the transformers version the prefill environment ships, so the fields the prefill model
needs are read directly. Layer ``i`` is global (full causal attention, no position embedding) iff
``(i + 1) % global_attention_every_n_layers == 0``; every other layer attends to the last ``sliding_window``
tokens with interleaved RoPE. The first ``num_dense_blocks`` layers have a dense ReLU^2 MLP, the rest a MoE.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class DsparkConfig:
    hidden_size: int
    num_hidden_layers: int
    num_key_value_heads: int
    head_dim: int
    target_layer_ids: tuple[int, ...]
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    fingerprint: str
    model_dir: str

    @classmethod
    def from_model_dir(cls, model_dir) -> "DsparkConfig":
        """Read ``config.json``; the fingerprint hashes it with the weights file's header to key the weight cache."""
        model_dir = Path(model_dir)
        raw = (model_dir / "config.json").read_bytes()
        cfg = json.loads(raw)
        assert cfg["model_type"] == "qwen3" and not cfg.get("attention_bias"), "Ergo-dspark is a bias-free qwen3"
        assert cfg.get("rope_scaling") is None, "RoPE scaling is not supported"
        assert cfg["use_sliding_window"] and set(cfg["layer_types"]) == {"sliding_attention"}, "every layer slides"
        with open(model_dir / "model.safetensors", "rb") as fh:
            header = fh.read(8)
            header += fh.read(int.from_bytes(header, "little"))
        return cls(
            hidden_size=cfg["hidden_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_key_value_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            target_layer_ids=tuple(cfg["dflash_config"]["target_layer_ids"]),
            rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=cfg["rope_theta"],
            sliding_window=cfg["sliding_window"],
            fingerprint=hashlib.sha256(raw + header).hexdigest()[:12],
            model_dir=str(model_dir),
        )


@dataclass
class ErgoConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    first_dense_intermediate_size: int
    num_dense_blocks: int
    moe_intermediate_size: int
    shared_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    moe_routed_scaling_factor: float
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    global_attention_every_n_layers: int
    fingerprint: str
    model_dir: str
    drafter: Optional[DsparkConfig] = None

    @classmethod
    def from_model_dir(cls, model_dir) -> "ErgoConfig":
        """Read ``config.json``; the fingerprint hashes it with the shard index to key the weight cache."""
        model_dir = Path(model_dir)
        raw = (model_dir / "config.json").read_bytes()
        cfg = json.loads(raw)
        assert cfg.get("global_attention_scale") is None, "global_attention_scale is not supported"
        assert cfg.get("moe_latent_size", 0) == 0, "latent MoE is not supported"
        digest = hashlib.sha256(raw + (model_dir / "model.safetensors.index.json").read_bytes()).hexdigest()
        return cls(
            hidden_size=cfg["hidden_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            vocab_size=cfg["vocab_size"],
            first_dense_intermediate_size=cfg["first_dense_intermediate_size"],
            num_dense_blocks=cfg["num_dense_blocks"],
            moe_intermediate_size=cfg["moe_intermediate_size"],
            shared_intermediate_size=cfg["shared_intermediate_size"],
            num_experts=cfg["num_experts"],
            num_experts_per_tok=cfg["num_experts_per_tok"],
            moe_routed_scaling_factor=cfg["moe_routed_scaling_factor"],
            rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=cfg["rope_theta"],
            sliding_window=cfg["local_attention_window"],
            global_attention_every_n_layers=cfg["global_attention_every_n_layers"],
            fingerprint=digest[:12],
            model_dir=str(model_dir),
        )

    def is_global(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.global_attention_every_n_layers == 0

    def is_dense(self, layer_idx: int) -> bool:
        return layer_idx < self.num_dense_blocks

    @property
    def layer_types(self) -> list[str]:
        return ["full_attention" if self.is_global(i) else "sliding_attention" for i in range(self.num_hidden_layers)]
