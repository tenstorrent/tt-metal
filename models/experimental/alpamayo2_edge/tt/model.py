# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision-language model on device, up to the chain of thought.

The host builds the prompt (``host/prompt.py``). ``generate`` draws the chain of thought on device
(``tt/text/sampling.py``); ``decode`` takes a token from the host and returns the next token's
logits, as the reference's ``decode`` does, for ``host/generation.py`` to draw from.
The device runs the vision tower, puts its tokens in the prompt's image rows, prefills the
language model and decodes one token per step, prefill and decode each from a trace. Every
input is written to the device before the device work it feeds starts, so neither the prefill
nor a decode step waits on the host.
"""

import torch

from models.experimental.alpamayo2_edge.config import PromptConfig, TextConfig, VisionConfig
from models.experimental.alpamayo2_edge.host.generation import (
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P,
    Generation,
    sample,
)
from models.experimental.alpamayo2_edge.host.mrope import decode_position
from models.experimental.alpamayo2_edge.host.prompt import Prompt
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.text.traced_decode import TtTracedDecode
from models.experimental.alpamayo2_edge.tt.traced_prefill import TtTracedPrefill
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower
from models.experimental.alpamayo2_edge.weights import load_hf_config, text_state_dicts, vision_state_dicts


class TtVisionLanguageModel:
    """``generate`` a prompt's chain of thought on device, or ``prefill`` it and ``decode`` the host's
    tokens one by one; the next prompt starts over in the same KV cache. Used as a context manager, it
    frees its traces and prefill inputs on exit.

    The prefill (``TtTracedPrefill``) and the decode step (``TtTracedDecode``) each own their device
    inputs and replay a trace; this class keeps the KV cache position between them::

        model.generate(prompt) -> the chain of thought, drawn on device
        model.prefill(prompt) -> first logits; model.decode(token) -> next logits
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
        prompt_config: PromptConfig,
        max_cache_len: int = MAX_CACHE_LEN,
    ):
        """``prompt_config`` gives the ids ``generate`` masks out and stops at."""
        self.device = device
        self.vision_config = vision_config
        self.text_config = text_config
        self.max_cache_len = max_cache_len
        self.vision = TtVisionTower(device, vision_config, visual_state_dict, projector_state_dict)
        self.language_model = TtLanguageModel(device, text_config, text_state_dict, lm_head_state_dict, max_cache_len)
        # A prompt's rope delta is at most zero (an image advances the position by max(h, w), no more
        # than its h * w tokens), so a table of max_cache_len positions covers every cache index.
        self.rope = TtDecodeRope(device, text_config, max_cache_len)
        self.prompt_config = prompt_config
        sampler = TtTokenSampler(device, prompt_config, self.language_model.vocab)
        self.decode_step = TtTracedDecode(device, self.language_model, self.rope, sampler)
        self.prefill_step = TtTracedPrefill(device, self.vision, self.language_model, text_config)
        self.next_index = None
        self.rope_delta = None

    @classmethod
    def from_checkpoint(cls, device, vision_config: VisionConfig, text_config: TextConfig, **kwargs):
        """The model on the checkpoint's weights and prompt config, down to the configs' layer counts."""
        return cls(
            device,
            vision_config,
            text_config,
            *vision_state_dicts(vision_config),
            *text_state_dicts(text_config),
            PromptConfig.from_hf_config(load_hf_config()),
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
        """Appends ``token`` to the KV cache; returns the next token's logits ``[vocab]``."""
        return self.decode_and_draw(token)[0]

    def decode_and_draw(self, token: int) -> tuple[torch.Tensor, int]:
        """``decode``, also returning the most likely allowed token, drawn on device from the logits as
        ``generate`` draws at temperature 0."""
        return self._decode_step(seed=0, temperature=0, top_p=1.0, token=token, read_logits=True)

    def generate(
        self,
        prompt: Prompt,
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        seed: int = 0,
    ) -> Generation:
        """Prefills ``prompt`` and draws its chain of thought as ``host/generation.generate`` does, until
        ``<|traj_future_start|>`` or ``max_new_tokens``; every drawn token is decoded, so the cache holds
        the prompt and all of them. The first token is drawn on the host from the prefill's logits, the
        rest on device, where each step leaves its token for the next (``TtTokenSampler``); the logits
        stay there, so the returned ``Generation`` has none."""
        assert max_new_tokens >= 1, "generate draws at least one token"
        config = self.prompt_config
        generator = torch.Generator().manual_seed(seed)
        tokens = [sample(self.prefill(prompt), config, generator, temperature, top_p)]
        # Only the first step takes its token from the host; later steps read the one the step before
        # drew on device.
        host_token = tokens[0]
        while True:
            step_seed = int(torch.randint(0, 2**31, (1,), generator=generator))
            _, drawn = self._decode_step(seed=step_seed, temperature=temperature, top_p=top_p, token=host_token)
            host_token = None
            if tokens[-1] == config.future_start_id or len(tokens) == max_new_tokens:
                return Generation(tokens=tokens, logits=[], finished=tokens[-1] == config.future_start_id)
            tokens.append(drawn)

    def _decode_step(self, **kwargs) -> tuple[torch.Tensor | None, int]:
        assert self.next_index is not None, "prefill a prompt first"
        assert self.next_index < self.max_cache_len, f"the {self.max_cache_len}-row KV cache is full"
        out = self.decode_step(self.next_index, decode_position(self.next_index, self.rope_delta), **kwargs)
        self.next_index += 1
        return out

    def release(self):
        """Frees both traces and the prefill inputs."""
        self.prefill_step.release()
        self.decode_step.release()
