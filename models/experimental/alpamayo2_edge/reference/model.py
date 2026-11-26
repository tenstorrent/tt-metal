# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge in PyTorch: the vision-language model up to the chain of thought, and the whole
model, which plans a trajectory from it with the action expert.

The vision tower's tokens replace the prompt's image tokens, the language model prefills
the prompt into its KV cache, then decodes one token at a time. The action expert's flow reads
that cache once the chain of thought ends, and its actions decode into a trajectory.
"""

import torch
import torch.nn as nn

from models.experimental.alpamayo2_edge.config import (
    ActionConfig,
    ActionSpaceConfig,
    PromptConfig,
    TextConfig,
    VisionConfig,
)
from models.experimental.alpamayo2_edge.host.expert_inputs import flow_noise
from models.experimental.alpamayo2_edge.host.generation import MAX_NEW_TOKENS, TEMPERATURE, TOP_P, generate
from models.experimental.alpamayo2_edge.host.mrope import decode_position
from models.experimental.alpamayo2_edge.host.prompt import Prompt
from models.experimental.alpamayo2_edge.host.trajectory import Plan, action_to_trajectory
from models.experimental.alpamayo2_edge.reference.expert import ActionExpert
from models.experimental.alpamayo2_edge.reference.text import KVCache, LanguageModel
from models.experimental.alpamayo2_edge.reference.vision import VisionTower
from models.experimental.alpamayo2_edge.weights import load_hf_config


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


class Alpamayo2Edge:
    """The whole model: ``plan`` generates a prompt's chain of thought, runs the action expert's flow over
    the cache of it, and decodes the actions into a trajectory. Follows ``Alpamayo2Edge.sample_trajectories_from_data``
    in NVlabs ``alpamayo2-edge``."""

    def __init__(
        self,
        vlm: VisionLanguageModel,
        expert: ActionExpert,
        prompt_config: PromptConfig,
        action_space_config: ActionSpaceConfig,
    ):
        self.vlm = vlm
        self.expert = expert
        self.prompt_config = prompt_config
        self.action_space_config = action_space_config

    @classmethod
    def from_checkpoint(cls, vision_config: VisionConfig, text_config: TextConfig) -> "Alpamayo2Edge":
        """The model in float32 on the checkpoint's weights and configs, down to ``text_config``'s layer count
        for both the language model and the expert."""
        hf_config = load_hf_config()
        expert_config = TextConfig.expert_from_hf_config(hf_config, text_config.num_hidden_layers)
        return cls(
            VisionLanguageModel.from_checkpoint(vision_config, text_config),
            ActionExpert.from_checkpoint(expert_config, ActionConfig.from_hf_config(hf_config)),
            PromptConfig.from_hf_config(hf_config),
            ActionSpaceConfig.from_hf_config(hf_config),
        )

    def plan(
        self,
        prompt: Prompt,
        history_xyz: torch.Tensor,
        history_rot: torch.Tensor,
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        seed: int = 0,
    ) -> Plan:
        """The trajectory after ``prompt``, whose ego history ``[T, 3]``, ``[T, 3, 3]`` is in the t0 frame,
        ``action_space_config.dt`` apart. The chain of thought must reach ``<|traj_future_start|>``, the
        expert's anchor, as upstream requires. ``seed`` seeds the chain of thought and, separately, the flow's
        noise."""
        chain = generate(
            self.vlm.prefill(prompt),
            self.vlm.decode,
            self.prompt_config,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        if not chain.finished:
            raise ValueError(f"the chain of thought did not reach the expert's anchor in {max_new_tokens} tokens")
        noise = flow_noise(self.expert.action_config, seed)
        actions = self.expert.sample(noise, self.vlm.cache, self.vlm.cache.length(), self.vlm.rope_delta)
        xyz, rotations = action_to_trajectory(actions, history_xyz, history_rot, self.action_space_config)
        return Plan(chain_of_thought=chain, actions=actions, xyz=xyz, rotations=rotations)
