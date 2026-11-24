# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision-language model in PyTorch, up to the chain of thought.

The vision tower's tokens replace the prompt's image tokens, the language model prefills
the prompt into its KV cache, then decodes one token at a time.
"""

import torch
import torch.nn as nn

from models.experimental.alpamayo2_edge.config import TextConfig, VisionConfig
from models.experimental.alpamayo2_edge.host.mrope import decode_position
from models.experimental.alpamayo2_edge.host.prompt import Prompt
from models.experimental.alpamayo2_edge.reference.text import KVCache, LanguageModel
from models.experimental.alpamayo2_edge.reference.vision import VisionTower


def merge_image_tokens(embeddings: torch.Tensor, image_mask: torch.Tensor, image_tokens: torch.Tensor) -> torch.Tensor:
    """Text embeddings ``[S, hidden]`` with the image rows replaced by the vision tokens, in order."""
    assert (
        int(image_mask.sum()) == image_tokens.shape[0]
    ), f"{int(image_mask.sum())} image rows, {image_tokens.shape[0]} tokens"
    return embeddings.masked_scatter(image_mask[:, None], image_tokens.to(embeddings.dtype))


class VisionLanguageModel(nn.Module):
    """``prefill`` a prompt, then ``decode`` its generated tokens one by one; the next ``prefill``
    starts a new KV cache."""

    def __init__(self, vision: VisionTower, language_model: LanguageModel):
        super().__init__()
        self.vision = vision
        self.language_model = language_model
        self.cache = None
        self.rope_delta = None

    @classmethod
    def from_checkpoint(cls, vision_config: VisionConfig, text_config: TextConfig) -> "VisionLanguageModel":
        """The model in float32 on the checkpoint's weights, down to the configs' layer counts."""
        return cls(VisionTower.from_checkpoint(vision_config), LanguageModel.from_checkpoint(text_config))

    def prompt_embeddings(self, prompt: Prompt) -> torch.Tensor:
        """``[S, hidden]`` language model inputs of the prompt."""
        embeddings = self.language_model.model.embed_tokens(prompt.input_ids)
        return merge_image_tokens(embeddings, prompt.image_mask, self.vision(prompt.pixel_values, prompt.grid_thw))

    def prefill(self, prompt: Prompt) -> torch.Tensor:
        """Fills a new KV cache with the prompt; returns the next token's logits ``[vocab]``."""
        self.cache = KVCache(len(self.language_model.model.layers))
        self.rope_delta = prompt.rope_delta
        hidden = self.language_model.model(self.prompt_embeddings(prompt), prompt.position_ids, self.cache)
        return self.language_model.lm_head(hidden[-1])

    def decode(self, token: int) -> torch.Tensor:
        """Appends a generated token to the KV cache; returns the next token's logits ``[vocab]``."""
        position = decode_position(self.cache.length(), self.rope_delta)
        embedding = self.language_model.model.embed_tokens(torch.tensor([token]))
        return self.language_model(embedding, torch.full((3, 1), position), self.cache)[0]
