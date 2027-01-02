# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The ``glm_loop`` config for a vLLM and a Transformers that do not know this model type."""

from transformers import PretrainedConfig


class GlmLoopConfig(PretrainedConfig):
    """The text model only: the numbers and names of ``text_config`` are fields of this config. The lists with a value for each
    layer stay out, because Transformers checks their values. The TT model reads ``config.json`` itself."""

    model_type = "glm_loop"

    def __init__(self, text_config: dict | None = None, vision_config: dict | None = None, **kwargs):
        text = {k: v for k, v in (text_config or {}).items() if k != "model_type" and not isinstance(v, (dict, list))}
        super().__init__(**{**text, **kwargs})
