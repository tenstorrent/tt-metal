# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision-language model on device, up to the chain of thought.

The host builds the prompt (``host/prompt.py``) and draws the tokens (``host/generation.py``).
The device runs the vision tower, puts its tokens in the prompt's image rows, prefills the
language model and decodes one token per step, prefill and decode each from a trace. Every
input is written to the device before the device work it feeds starts, so neither the prefill
nor a decode step waits on the host.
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
    PREFILL_CHUNK,
    PREFILL_INPUT_MEMORY_CONFIG,
    prefill_chunk_starts,
    prefill_rows,
)
from models.experimental.alpamayo2_edge.tt.text.rope import PrefillChunk, TtDecodeRope, host_prefill_tables
from models.experimental.alpamayo2_edge.tt.trace import TtTrace
from models.experimental.alpamayo2_edge.tt.vision.frames import plan_groups
from models.experimental.alpamayo2_edge.tt.vision.model import GroupInputs, TtVisionTower
from models.experimental.alpamayo2_edge.weights import text_state_dicts, vision_state_dicts


@dataclass
class PrefillInputs:
    """The prefill's device inputs for prompts of one layout: ``rows`` prefill rows and the frame
    grids ``grids``. Each prompt of that layout overwrites them; the prefill reads them without
    consuming them."""

    rows: int
    grids: tuple
    groups: list[GroupInputs]  # the frames, grouped as the vision tower runs them
    token_ids: ttnn.Tensor  # uint32 [1, rows], token id 0 past the prompt
    # uint32 [1, rows]: where each row's input comes from in one table, the token embeddings of
    # every row followed by the tower's token tensors. A text row takes its token embedding, an image
    # row its image token, so the gather copies the image tokens exactly.
    source_rows: ttnn.Tensor
    chunks: list[PrefillChunk]
    last_token: ttnn.Tensor  # TtLanguageModel.host_last_token's selector

    def device_tensors(self) -> list[ttnn.Tensor]:
        """Every tensor a prompt writes, in ``TtVisionLanguageModel.host_prefill_inputs``'s order; the
        groups' position embeddings and layouts are the tower's, shared by every prompt of the grids."""
        tables = [t for chunk in self.chunks for t in (chunk.cos, chunk.sin)]
        return [*(group.patches for group in self.groups), self.token_ids, self.source_rows, *tables, self.last_token]

    def deallocate(self):
        for t in self.device_tensors():
            ttnn.deallocate(t)


class TtVisionLanguageModel:
    """``prefill`` a prompt, then ``decode`` its generated tokens one by one; the next ``prefill``
    starts a new prompt in the same KV cache. Used as a context manager, it frees its traces and
    prefill inputs on exit.

    ``prefill`` is ``prepare_prefill``, which writes the inputs to the device, then
    ``prefill_on_device``, which runs on device only, replayed from a trace like the decode step::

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
        self.prefill_inputs = None
        self.prefill_step = TtTrace(
            device, lambda: self.prefill_on_device(self.prefill_inputs), TtLanguageModel.logits_to_torch
        )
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

    @staticmethod
    def host_indices(indices: torch.Tensor) -> ttnn.Tensor:
        """``[n]`` token ids or row indices as uint32 ``[1, n]`` on host, as the embedding lookups read them."""
        return ttnn.from_torch(indices[None].to(torch.int32), dtype=ttnn.uint32)

    def host_prefill_inputs(self, prompt: Prompt, rows: int) -> list[ttnn.Tensor]:
        """The prompt's prefill inputs on host, in ``PrefillInputs.device_tensors``'s order."""
        # The image tokens follow the padded prompt's token embeddings in the gather table.
        source_rows = torch.arange(rows)
        source_rows[: len(prompt)][prompt.image_mask] = rows + self.vision.token_rows(prompt.grid_thw)
        tables = host_prefill_tables(self.text_config, prompt.position_ids, rows)
        return [
            *self.vision.host_patches(prompt.pixel_values, prompt.grid_thw),
            self.host_indices(F.pad(prompt.input_ids, (0, rows - len(prompt)))),
            self.host_indices(source_rows),
            *(t for pair in tables for t in pair),
            TtLanguageModel.host_last_token(len(prompt), rows),
        ]

    def prepare_prefill(self, prompt: Prompt) -> PrefillInputs:
        """Writes the prompt's inputs to the device and ends the current prompt's decoding.

        A prompt of the previous prompt's layout overwrites its buffers, so both traces stay valid.
        Another layout gets new buffers after both traces are freed: a live trace's replays could
        overwrite buffers allocated after its capture, as the new inputs and the tower's position
        embeddings and masks of new frame grids would be. The prefill is recompiled for it.
        """
        rows = prefill_rows(len(prompt))
        assert rows <= self.max_cache_len, f"a {len(prompt)}-token prompt does not fit {self.max_cache_len} cache rows"
        grids = tuple(map(tuple, prompt.grid_thw.tolist()))
        host = self.host_prefill_inputs(prompt, rows)
        self.next_index = self.rope_delta = None
        inputs = self.prefill_inputs
        if inputs is not None and (inputs.rows, inputs.grids) == (rows, grids):
            for host_tensor, device_tensor in zip(host, inputs.device_tensors(), strict=True):
                ttnn.copy_host_to_device_tensor(host_tensor, device_tensor)
            return inputs
        self.prefill_step.reset()
        self.decode_step.release()
        if inputs is not None:
            inputs.deallocate()
        device = iter(ttnn.to_device(t, self.device, memory_config=PREFILL_INPUT_MEMORY_CONFIG) for t in host)
        patches = [next(device) for _ in plan_groups(prompt.grid_thw)]
        token_ids, source_rows = next(device), next(device)
        chunks = [
            PrefillChunk(start, min(PREFILL_CHUNK, rows - start), next(device), next(device))
            for start in prefill_chunk_starts(rows)
        ]
        self.prefill_inputs = PrefillInputs(
            rows=rows,
            grids=grids,
            groups=self.vision.group_inputs(patches, prompt.grid_thw),
            token_ids=token_ids,
            source_rows=source_rows,
            chunks=chunks,
            last_token=next(device),
        )
        return self.prefill_inputs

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
        """Fills the KV cache with the prompt from index 0. Runs on device only; returns the next
        token's logits ``[1, 1, 1, vocab]``."""
        x = self.prompt_embeddings(inputs)
        return self.language_model.prefill(x, inputs.chunks, inputs.last_token)

    def prefill(self, prompt: Prompt) -> torch.Tensor:
        """Fills the KV cache with ``prompt`` and makes ``decode`` continue it; returns the next
        token's logits ``[vocab]``."""
        self.prepare_prefill(prompt)
        logits = self.prefill_step()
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
        if self.prefill_inputs is not None:
            self.prefill_inputs.deallocate()
            self.prefill_inputs = None
