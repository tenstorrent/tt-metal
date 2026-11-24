# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Shared inputs, reference activations and checks for the language model tests.

The prompt is the driving prompt of the shared observation, its image rows holding the
reference vision tower's tokens. Decode tests decode ``<|traj_future_start|>`` after it, the
token every chain of thought ends with. The reference runs in float32 on the checkpoint's
bf16 weights; each module test feeds the TTNN module the reference's own input to that
module. Prefill tests run the whole prompt; decode tests run the token that follows it.

``ALPAMAYO_TEXT_NUM_LAYERS`` shortens the decoder, and ``ALPAMAYO_VISION_NUM_LAYERS`` the
vision encoder that fills the image rows, for quick runs.
"""

import os
from functools import lru_cache

import torch

import ttnn
from models.experimental.alpamayo2_edge.config import PromptConfig, TextConfig
from models.experimental.alpamayo2_edge.reference.model import VisionLanguageModel
from models.experimental.alpamayo2_edge.reference.prompt import Prompt, build_prompt
from models.experimental.alpamayo2_edge.reference.text import LanguageModel
from models.experimental.alpamayo2_edge.tests.common import driving_observation
from models.experimental.alpamayo2_edge.tests.vision_common import (
    projector_state_dict,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.model_config import TILE
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_ROWS, SDPA_PREFILL_CHUNK, prefill_rows
from models.experimental.alpamayo2_edge.weights import (
    LM_HEAD_PREFIX,
    TEXT_PREFIX,
    checkpoint_state_dict,
    load_hf_config,
    load_tokenizer,
)

MODES = ["prefill", "decode"]
# The logits compound every layer.
MODEL_PCC = 0.99


@lru_cache
def text_config() -> TextConfig:
    num_layers = os.environ.get("ALPAMAYO_TEXT_NUM_LAYERS")
    return TextConfig.from_hf_config(load_hf_config(), num_hidden_layers=int(num_layers) if num_layers else None)


@lru_cache
def prompt_config() -> PromptConfig:
    return PromptConfig.from_hf_config(load_hf_config())


@lru_cache
def text_state_dict() -> dict:
    num_layers = text_config().num_hidden_layers
    return {
        k: v
        for k, v in checkpoint_state_dict(TEXT_PREFIX).items()
        if not k.startswith("layers.") or int(k.split(".")[1]) < num_layers
    }


@lru_cache
def lm_head_state_dict() -> dict:
    return checkpoint_state_dict(LM_HEAD_PREFIX)


@lru_cache
def reference_model() -> VisionLanguageModel:
    model = VisionLanguageModel(vision_config(), text_config())
    model.vision.visual.load_state_dict(visual_state_dict())
    model.vision.projector.load_state_dict(projector_state_dict())
    model.language_model.model.load_state_dict(text_state_dict())
    model.language_model.lm_head.load_state_dict(lm_head_state_dict())
    return model.float().eval()


def reference_lm() -> LanguageModel:
    return reference_model().language_model


@lru_cache
def driving_prompt() -> Prompt:
    return build_prompt(driving_observation(), prompt_config(), load_tokenizer())


@lru_cache
def prompt() -> tuple[torch.Tensor, torch.Tensor, int]:
    """Token ids ``[S + 1]`` (the prompt and the decoded token), positions ``[3, S + 1]`` and S."""
    p = driving_prompt()
    prompt_len = len(p)
    ids = torch.cat([p.input_ids, torch.tensor([prompt_config().future_start_id])])
    positions = torch.cat([p.position_ids, torch.full((3, 1), prompt_len + p.rope_delta)], dim=1)
    return ids, positions, prompt_len


@lru_cache
@torch.no_grad()
def reference_embeddings() -> torch.Tensor:
    """Language model inputs ``[S + 1, hidden]`` of the prompt and the decoded token."""
    decoded = reference_lm().model.embed_tokens(prompt()[0][-1:])
    return torch.cat([reference_model().prompt_embeddings(driving_prompt()), decoded])


def mode_rows(x: torch.Tensor, mode: str) -> torch.Tensor:
    """The prompt rows of ``x`` in prefill, the decoded token's row in decode."""
    prompt_len = prompt()[2]
    return x[:prompt_len] if mode == "prefill" else x[prompt_len:]


def to_device(x: torch.Tensor, device, memory_config) -> ttnn.Tensor:
    """``[n, d]`` -> ``[1, 1, rows, d]`` bf16 tiles; decode pads one token to a tile row,
    prefill pads the prompt to the rows it runs."""
    rows = DECODE_ROWS if x.shape[0] == 1 else prefill_rows(x.shape[0])
    x = torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))
    return ttnn.from_torch(
        x[None, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )


def to_host(x: ttnn.Tensor, rows: int) -> torch.Tensor:
    return ttnn.to_torch(x).reshape(-1, x.shape[-1])[:rows].float()


@lru_cache
@torch.no_grad()
def reference_layer_inputs(layer: int = 0) -> dict[str, torch.Tensor]:
    """Inputs of ``layer``'s modules over the prompt and the decoded token, keyed by module name.

    One causal pass over all of them gives the decoded token the activations it gets after
    prefilling the prompt.
    """
    model = reference_lm().model
    decoder = model.layers[layer]
    captured = {}

    def capture(name):
        def hook(_module, args):
            captured[name] = args[0]

        return hook

    hooks = [
        getattr(decoder, name).register_forward_pre_hook(capture(name))
        for name in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")
    ]
    try:
        model(reference_embeddings(), prompt()[1])
    finally:
        for hook in hooks:
            hook.remove()
    return captured


def cache_len(prompt_len: int) -> int:
    """Cache length for the prompt and the decoded tokens of a test."""
    return prefill_rows(prompt_len) + SDPA_PREFILL_CHUNK


def cache_index(index: int, device) -> ttnn.Tensor:
    return ttnn.from_torch(torch.tensor([index], dtype=torch.int32), dtype=ttnn.int32, device=device)


def rope_position(position: int, device) -> ttnn.Tensor:
    """A decoded token's rotary position, repeated over its tile row, as ``DecodeRope.cos_sin`` takes it."""
    return ttnn.from_torch(torch.full((1, TILE), position, dtype=torch.int32), dtype=ttnn.uint32, device=device)
