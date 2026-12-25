# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Text-only vLLM config of Hy4.1-flash.

transformers 5.16.1 has no `hy_v4_flash`, and the checkpoint's own architecture leads vLLM into its multimodal path.
The server passes HF_OVERRIDES; vLLM then builds this class from the snapshot's unchanged config.json. No ttnn here.
"""

import json
from pathlib import Path

from transformers import PreTrainedConfig

ARCH = "TTHYV4FlashTextForCausalLM"  # with the plugin's prefix: vLLM looks the name up before the plugin adds it
MODEL_TYPE = "hy_v4_flash_text"
HF_OVERRIDES = {"model_type": MODEL_TYPE, "architectures": [ARCH]}

# Fields vLLM would act on, with a meaning that does not fit how this port stores its state. Kept in `checkpoint_text`.
#   sliding_window: the window is served from per-slot rings, not from vLLM blocks.
#   rope_parameters: per layer type and with mrope sections; text positions have one coordinate, so mrope is plain rope.
_HIDDEN_FROM_VLLM = ("sliding_window", "window_size", "rope_parameters", "architectures", "model_type")


class HYV4FlashTextConfig(PreTrainedConfig):
    model_type = MODEL_TYPE

    def __init__(self, text_config=None, checkpoint_text=None, **kwargs):
        if text_config is not None:  # the checkpoint's nested config.json
            for key in ("vision_config", "processor_class"):
                kwargs.pop(key, None)
            checkpoint_text = dict(text_config)
            kwargs = {k: v for k, v in kwargs.items() if not k.endswith("_token_id")}
            kwargs.update({k: v for k, v in checkpoint_text.items() if k not in _HIDDEN_FROM_VLLM})
        self.checkpoint_text = checkpoint_text
        super().__init__(**kwargs)


class HYV4FlashCheckpointConfig(HYV4FlashTextConfig):
    """The same under the checkpoint's own model_type, for the places where vLLM reads config.json without overrides."""

    model_type = "hy_v4_flash"


def register():
    """Make the classes known to vLLM and transformers in this process (idempotent)."""
    from vllm.transformers_utils import config as vllm_config

    for cls in (HYV4FlashTextConfig, HYV4FlashCheckpointConfig):
        vllm_config._CONFIG_REGISTRY[cls.model_type] = cls


def load_text_config(model_path) -> dict:
    """The checkpoint's text_config, as shipped."""
    return json.loads((Path(model_path) / "config.json").read_text())["text_config"]
