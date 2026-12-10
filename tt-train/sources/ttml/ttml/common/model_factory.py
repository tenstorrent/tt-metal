# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Factory for creating transformer models from configuration."""
import ttml
from ttml.common.config import (
    load_config,
    DeviceConfig,
    TransformerConfig,
)
from ttml.common.utils import round_up_to_tile
from ttml.models.nanogpt import NanoGPT, NanoGPTConfig


def map_runner_type(rt: str):
    """Map runner type string to enum.

    Args:
        rt: Runner type as string

    Returns:
        RunnerType enum value
    """
    name = str(rt).strip().lower()
    if name == "memory_efficient":
        return ttml.models.RunnerType.MemoryEfficient
    return ttml.models.RunnerType.Default


class TransformerModelFactory:
    """Factory class for creating transformer models from configuration."""

    def __init__(self, yaml_config: dict):
        """Initialize model factory from YAML config.

        Args:
            yaml_config: Training config whose training_config.model_config points to the model config,
                or the model config itself (e.g. model_configs/gpt2s.yaml)
        """
        self.device_config = DeviceConfig(yaml_config)

        tc = yaml_config.get("training_config", {})

        if "transformer_config" in yaml_config and "model_config" not in tc:
            self.transformer_config = TransformerConfig(yaml_config)
        else:
            self.transformer_config = TransformerConfig(load_config(tc["model_config"]))

        self.model_type = self.transformer_config.model_type

    def _create_gpt2(self):
        """Create GPT-2 (the Python NanoGPT) from configuration.

        Returns:
            NanoGPT model instance

        Raises:
            ValueError: If tensor parallelism is enabled
        """
        if self.device_config.enable_tp:
            raise ValueError(
                "model_type=gpt2 has no TP path; for TP, train the Llama (ttml.models.llama) with train.py"
            )

        weight_tying = ttml.models.WeightTyingType.Disabled
        if self.transformer_config.weight_tying and "enabled" in self.transformer_config.weight_tying:
            weight_tying = ttml.models.WeightTyingType.Enabled

        return NanoGPT(
            NanoGPTConfig(
                vocab_size=round_up_to_tile(self.transformer_config.vocab_size, 32),
                block_size=self.transformer_config.max_sequence_length,
                n_embd=self.transformer_config.embedding_dim,
                n_layer=self.transformer_config.num_blocks,
                n_head=self.transformer_config.num_heads,
                dropout=self.transformer_config.dropout_prob,
                runner_type=map_runner_type(self.transformer_config.runner_type),
                weight_tying=weight_tying,
            )
        )

    def create_model(self):
        """Create model based on model_type configuration.

        Returns:
            Model instance

        Raises:
            ValueError: If model type is not supported
        """
        if self.model_type == "gpt2":
            return self._create_gpt2()
        if self.model_type == "llama":
            raise ValueError(
                "TransformerModelFactory doesn't build model_type=llama: use ttml.models.llama.Llama, which "
                "tt-train/sources/examples/train/train.py builds from the same model config"
            )
        raise ValueError(f"Model type {self.model_type} not supported")
