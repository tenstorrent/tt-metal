# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision-language model in PyTorch, up to the chain of thought.

The vision tower's tokens replace the prompt's image tokens, the language model prefills
the prompt into its KV cache, then decodes one token at a time.
"""

import torch
import torch.nn as nn

from models.experimental.alpamayo2_edge.config import TextConfig, VisionConfig
from models.experimental.alpamayo2_edge.reference.prompt import Prompt, merge_image_tokens
from models.experimental.alpamayo2_edge.reference.text import KVCache, LanguageModel
from models.experimental.alpamayo2_edge.reference.vision import VisionTower


class VisionLanguageModel(nn.Module):
    def __init__(self, vision_config: VisionConfig, text_config: TextConfig):
        super().__init__()
        self.vision = VisionTower(vision_config)
        self.language_model = LanguageModel(text_config)

    def prompt_embeddings(self, prompt: Prompt) -> torch.Tensor:
        """``[S, hidden]`` language model inputs of the prompt."""
        embeddings = self.language_model.model.embed_tokens(prompt.input_ids)
        return merge_image_tokens(embeddings, prompt.image_mask, self.vision(prompt.pixel_values, prompt.grid_thw))

    def prefill(self, prompt: Prompt, cache: KVCache) -> torch.Tensor:
        """Fills an empty ``cache`` with the prompt; returns the next token's logits ``[vocab]``."""
        hidden = self.language_model.model(self.prompt_embeddings(prompt), prompt.position_ids, cache)
        return self.language_model.lm_head(hidden[-1])

    def decode(self, token: int, cache: KVCache, rope_delta: int) -> torch.Tensor:
        """Appends a generated token to ``cache``; returns the next token's logits ``[vocab]``."""
        position = cache.length() + rope_delta
        embedding = self.language_model.model.embed_tokens(torch.tensor([token]))
        return self.language_model(embedding, torch.full((3, 1), position), cache)[0]
