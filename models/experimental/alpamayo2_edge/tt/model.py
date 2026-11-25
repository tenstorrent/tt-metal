# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision-language model on device, up to the chain of thought.

The host builds the prompt (``host/prompt.py``) and draws the tokens (``host/generation.py``).
The device runs the vision tower, puts its tokens in the prompt's image rows, prefills the
language model and decodes one token per step from a trace. Every input is uploaded before
the device work it feeds starts, so neither the prefill nor a decode step waits on the host.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

import ttnn
from models.experimental.alpamayo2_edge.config import TextConfig, VisionConfig
from models.experimental.alpamayo2_edge.host.mrope import decode_position
from models.experimental.alpamayo2_edge.host.prompt import Prompt
from models.experimental.alpamayo2_edge.tt.text.traced_decode import TtTracedDecode
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    MAX_CACHE_LEN,
    PREFILL_INPUT_MEMORY_CONFIG,
    prefill_rows,
)
from models.experimental.alpamayo2_edge.tt.text.rope import PrefillChunk, TtDecodeRope, prefill_chunks
from models.experimental.alpamayo2_edge.tt.vision.model import GroupInputs, TtVisionTower
from models.experimental.alpamayo2_edge.weights import text_state_dicts, vision_state_dicts


@dataclass
class PrefillInputs:
    """A prompt's device inputs; the prefill reads them without consuming them."""

    groups: list[GroupInputs]  # the frames, grouped as the vision tower runs them
    token_ids: ttnn.Tensor  # uint32 [1, prefill rows], token id 0 past the prompt
    # uint32 [1, prefill rows]: where each row's input comes from in one table, the token embeddings of
    # every row followed by the tower's token tensors. A text row takes its token embedding, an image
    # row its image token, so the gather copies the image tokens exactly.
    source_rows: ttnn.Tensor
    chunks: list[PrefillChunk]
    prompt_len: int
    rope_delta: int

    def deallocate(self):
        """Frees what was uploaded for this prompt; the groups' cached tensors stay with the tower."""
        for t in [*(group.patches for group in self.groups), self.token_ids, self.source_rows]:
            ttnn.deallocate(t)
        for chunk in self.chunks:
            chunk.deallocate()


class TtVisionLanguageModel:
    """``prefill`` a prompt, then ``decode`` its generated tokens one by one; the next ``prefill``
    starts a new prompt in the same KV cache. Used as a context manager, it frees the decode
    trace on exit.

    ``prefill`` is ``prepare_prefill``, which uploads the inputs and ends the current prompt's
    decoding, then ``prefill_on_device``, which runs on device only and makes ``decode`` continue
    the new prompt::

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

    def _upload_indices(self, indices: torch.Tensor) -> ttnn.Tensor:
        """``[n]`` token ids or row indices as uint32 ``[1, n]``, as the embedding lookups read them."""
        return ttnn.from_torch(indices[None].to(torch.int32), dtype=ttnn.uint32, device=self.device)

    def prepare_prefill(self, prompt: Prompt) -> PrefillInputs:
        """Uploads the prompt's inputs and ends the current prompt's decoding: it frees the decode
        trace, because the vision tower keeps the position embeddings and masks of new frame grids
        on device and a live trace's replays could overwrite buffers allocated after its capture."""
        padded_len = prefill_rows(len(prompt))
        assert (
            padded_len <= self.max_cache_len
        ), f"a {len(prompt)}-token prompt does not fit {self.max_cache_len} cache rows"
        self.decode_step.release()
        self.next_index = self.rope_delta = None
        # The image tokens follow the padded prompt's token embeddings in the gather table.
        source_rows = torch.arange(padded_len)
        source_rows[: len(prompt)][prompt.image_mask] = padded_len + self.vision.token_rows(prompt.grid_thw)
        return PrefillInputs(
            groups=self.vision.prepare_inputs(prompt.pixel_values, prompt.grid_thw),
            token_ids=self._upload_indices(F.pad(prompt.input_ids, (0, padded_len - len(prompt)))),
            source_rows=self._upload_indices(source_rows),
            chunks=prefill_chunks(self.device, self.text_config, prompt.position_ids, padded_len),
            prompt_len=len(prompt),
            rope_delta=prompt.rope_delta,
        )

    def encode_images(self, inputs: PrefillInputs) -> list[ttnn.Tensor]:
        """The vision tower's token tensors of the prompt's frames, one per frame group."""
        return self.vision(inputs.groups)

    def prompt_embeddings(self, inputs: PrefillInputs) -> ttnn.Tensor:
        """The prompt's language model inputs ``[1, 1, prefill rows, hidden]``, gathered by ``source_rows``."""
        image_tokens = self.encode_images(inputs)
        text = self.language_model.embed(inputs.token_ids, PREFILL_INPUT_MEMORY_CONFIG)
        stacked = ttnn.concat([text, *image_tokens], dim=2, memory_config=PREFILL_INPUT_MEMORY_CONFIG)
        for t in [text, *image_tokens]:
            ttnn.deallocate(t)
        # The gather reads its table row-major.
        table = ttnn.to_layout(stacked, ttnn.ROW_MAJOR_LAYOUT, memory_config=PREFILL_INPUT_MEMORY_CONFIG)
        ttnn.deallocate(stacked)
        table = ttnn.reshape(table, (table.shape[-2], table.shape[-1]))
        x = ttnn.embedding(
            inputs.source_rows, table, layout=ttnn.TILE_LAYOUT, memory_config=PREFILL_INPUT_MEMORY_CONFIG
        )
        ttnn.deallocate(table)
        return ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))

    def prefill_on_device(self, inputs: PrefillInputs) -> ttnn.Tensor:
        """Fills the KV cache with the prompt from index 0 and makes ``decode`` continue it. Runs on
        device only; returns the next token's logits ``[1, 1, 1, vocab]``."""
        x = self.prompt_embeddings(inputs)
        logits = self.language_model.prefill(x, inputs.chunks, inputs.prompt_len)
        self.next_index = inputs.prompt_len
        self.rope_delta = inputs.rope_delta
        return logits

    def prefill(self, prompt: Prompt) -> torch.Tensor:
        """Fills the KV cache with ``prompt``; returns the next token's logits ``[vocab]``."""
        inputs = self.prepare_prefill(prompt)
        logits = self.prefill_on_device(inputs)
        inputs.deallocate()
        out = TtLanguageModel.logits_to_torch(logits)
        ttnn.deallocate(logits)
        return out

    def decode(self, token: int) -> torch.Tensor:
        """Appends a generated token to the KV cache; returns the next token's logits ``[vocab]``."""
        assert self.next_index is not None, "prefill a prompt first"
        assert self.next_index < self.max_cache_len, f"the {self.max_cache_len}-row KV cache is full"
        logits = self.decode_step(token, self.next_index, decode_position(self.next_index, self.rope_delta))
        self.next_index += 1
        return logits

    def release(self):
        self.decode_step.release()
