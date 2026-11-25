# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision-language model on device, up to the chain of thought.

The host builds the prompt (``host/prompt.py``) and draws the tokens (``host/generation.py``).
The device runs the vision tower, puts its tokens in the prompt's image rows, prefills the
language model and decodes one token per step, prefill and decode each from a trace. Every
input is written to the device before the device work it feeds starts, so neither the prefill
nor a decode step waits on the host.
"""

import torch

from models.experimental.alpamayo2_edge.config import TextConfig, VisionConfig
from models.experimental.alpamayo2_edge.host.mrope import decode_position
from models.experimental.alpamayo2_edge.host.prompt import Prompt
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.text.traced_decode import TtTracedDecode
from models.experimental.alpamayo2_edge.tt.traced_prefill import TtTracedPrefill
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower
from models.experimental.alpamayo2_edge.weights import text_state_dicts, vision_state_dicts


class TtVisionLanguageModel:
    """``prefill`` a prompt, then ``decode`` its generated tokens one by one; the next ``prefill``
    starts a new prompt in the same KV cache. Used as a context manager, it frees its traces and
    prefill inputs on exit.

    The prefill (``TtTracedPrefill``) and the decode step (``TtTracedDecode``) each own their device
    inputs and replay a trace; this class keeps the KV cache position between them::

        model.prefill(prompt) -> first logits; generate(first_logits, model.decode, prompt_config)
    """

    def __init__(
        self,
        device,
        vision_config: VisionConfig,
        text_config: TextConfig,
        visual_state_dict: dict,
        projector_state_dict: dict,
        text_state_dict: dict,
        lm_head_state_dict: dict,
        max_cache_len: int = MAX_CACHE_LEN,
    ):
        self.device = device
        self.vision_config = vision_config
        self.text_config = text_config
        self.max_cache_len = max_cache_len
        self.vision = TtVisionTower(device, vision_config, visual_state_dict, projector_state_dict)
        self.language_model = TtLanguageModel(device, text_config, text_state_dict, lm_head_state_dict, max_cache_len)
        # A prompt's rope delta is at most zero (an image advances the position by max(h, w), no more
        # than its h * w tokens), so a table of max_cache_len positions covers every cache index.
        rope = TtDecodeRope(device, text_config, max_cache_len)
        self.decode_step = TtTracedDecode(device, self.language_model, rope)
        self.prefill_step = TtTracedPrefill(device, self.vision, self.language_model, text_config)
        self.next_index = None
        self.rope_delta = None

    @classmethod
    def from_checkpoint(cls, device, vision_config: VisionConfig, text_config: TextConfig, **kwargs):
        """The model on the checkpoint's weights, down to the configs' layer counts."""
        return cls(
            device,
            vision_config,
            text_config,
            *vision_state_dicts(vision_config),
            *text_state_dicts(text_config),
            **kwargs,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    def prefill(self, prompt: Prompt) -> torch.Tensor:
        """Fills the KV cache with ``prompt`` and makes ``decode`` continue it; returns the next
        token's logits ``[vocab]``."""
        assert (
            prefill_rows(len(prompt)) <= self.max_cache_len
        ), f"a {len(prompt)}-token prompt does not fit {self.max_cache_len} cache rows"
        if self.prefill_step.needs_new_inputs(prompt):
            # Its replays would overwrite the prefill's new inputs.
            self.decode_step.release()
        self.next_index = self.rope_delta = None
        logits = self.prefill_step(prompt)
        self.next_index = len(prompt)
        self.rope_delta = prompt.rope_delta
        return logits

    def decode(self, token: int) -> torch.Tensor:
        """Appends a generated token to the KV cache; returns the next token's logits ``[vocab]``."""
        assert self.next_index is not None, "prefill a prompt first"
        assert self.next_index < self.max_cache_len, f"the {self.max_cache_len}-row KV cache is full"
        logits = self.decode_step(token, self.next_index, decode_position(self.next_index, self.rope_delta))
        self.next_index += 1
        return logits

    def release(self):
        """Frees both traces and the prefill inputs."""
        self.prefill_step.release()
        self.decode_step.release()
