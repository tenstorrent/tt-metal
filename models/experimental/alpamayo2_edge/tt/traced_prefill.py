# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, fields
from typing import Callable

import torch
import torch.nn.functional as F

import ttnn
from models.experimental.alpamayo2_edge.host.prompt import Prompt
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    PREFILL_INPUT_MEMORY_CONFIG,
    prefill_chunk_spans,
    prefill_rows,
)
from models.experimental.alpamayo2_edge.tt.text.prefill import PrefillChunk
from models.experimental.alpamayo2_edge.tt.text.rope import host_prefill_tables
from models.experimental.alpamayo2_edge.tt.trace import TtTrace
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower


def prompt_shape(prompt: Prompt) -> tuple:
    """What the prefill's ops depend on besides the prompt's values: its prefill rows and frame grids."""
    return prefill_rows(len(prompt)), tuple(map(tuple, prompt.grid_thw.tolist()))


def host_indices(indices: torch.Tensor) -> ttnn.Tensor:
    """``[n]`` token ids or row indices as uint32 ``[1, n]`` on host, as the embedding lookups read them."""
    return ttnn.from_torch(indices[None].to(torch.int32), dtype=ttnn.uint32)


@dataclass
class PrefillInputs:
    """Everything a prefill reads that the prompt writes, on host or on device alike."""

    patches: list[ttnn.Tensor]  # one per frame group, as the vision tower runs them
    token_ids: ttnn.Tensor  # uint32 [1, rows], token id 0 past the prompt
    # uint32 [1, rows]: where each row's input comes from in one table, the token embeddings of every
    # row followed by the tower's token tensors. A text row takes its token embedding, an image row its
    # image token, so the gather copies the image tokens exactly.
    source_rows: ttnn.Tensor
    cos: list[ttnn.Tensor]  # one per prefill chunk
    sin: list[ttnn.Tensor]
    last_token_selector: ttnn.Tensor  # TtLanguageModel.host_last_token_selector

    def tensors(self) -> list[ttnn.Tensor]:
        """Every tensor, in field order."""
        return [t for f in fields(self) for t in _as_list(getattr(self, f.name))]

    def map(self, fn: Callable[[ttnn.Tensor], ttnn.Tensor]) -> "PrefillInputs":
        """The same inputs with ``fn`` applied to every tensor."""
        return PrefillInputs(**{f.name: _apply(fn, getattr(self, f.name)) for f in fields(self)})


def _as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def _apply(fn, value):
    return [fn(t) for t in value] if isinstance(value, list) else fn(value)


class TtTracedPrefill:
    """The prefill, from a prompt's frames to its next token's logits, replayed from a trace
    (``TtTrace``) over device inputs it owns.

    A prompt of the shape (``prompt_shape``) the inputs were allocated for overwrites them, so the
    trace stays valid. A prompt of another shape gets new inputs, and the prefill runs op by op
    before it is captured again. New inputs, like the tower's position embeddings and masks of new
    frame grids, would be overwritten by the replays of any trace captured before them, so the
    owner releases its other traces when ``needs_new_inputs``.
    """

    def __init__(self, device, vision: TtVisionTower, language_model: TtLanguageModel, text_config):
        self.device = device
        self.vision = vision
        self.language_model = language_model
        self.text_config = text_config
        self.shape = None
        self.inputs = None
        self.groups = None
        self.chunks = None
        self.trace = TtTrace(device, self.forward, TtLanguageModel.logits_to_torch)

    def host_inputs(self, prompt: Prompt) -> PrefillInputs:
        rows = prefill_rows(len(prompt))
        # The image tokens follow the padded prompt's token embeddings in the gather table.
        source_rows = torch.arange(rows)
        source_rows[: len(prompt)][prompt.image_mask] = rows + self.vision.token_rows(prompt.grid_thw)
        cos, sin = host_prefill_tables(self.text_config, prompt.position_ids, rows)
        return PrefillInputs(
            patches=self.vision.host_patches(prompt.pixel_values, prompt.grid_thw),
            token_ids=host_indices(F.pad(prompt.input_ids, (0, rows - len(prompt)))),
            source_rows=host_indices(source_rows),
            cos=cos,
            sin=sin,
            last_token_selector=TtLanguageModel.host_last_token_selector(len(prompt), rows),
        )

    def needs_new_inputs(self, prompt: Prompt) -> bool:
        return prompt_shape(prompt) != self.shape

    def write(self, prompt: Prompt):
        """Writes ``prompt``'s inputs to the device: over the current ones if it has their shape, else to
        new ones."""
        host = self.host_inputs(prompt)
        if not self.needs_new_inputs(prompt):
            for host_tensor, device_tensor in zip(host.tensors(), self.inputs.tensors(), strict=True):
                ttnn.copy_host_to_device_tensor(host_tensor, device_tensor)
            return
        self.release()
        self.trace.reset()
        self.inputs = host.map(lambda t: ttnn.to_device(t, self.device, memory_config=PREFILL_INPUT_MEMORY_CONFIG))
        self.shape = prompt_shape(prompt)
        self.groups = self.vision.group_inputs(self.inputs.patches, prompt.grid_thw)
        self.chunks = [
            PrefillChunk(start, rows, cos, sin)
            for (start, rows), cos, sin in zip(
                prefill_chunk_spans(self.shape[0]), self.inputs.cos, self.inputs.sin, strict=True
            )
        ]

    def encode_images(self) -> list[ttnn.Tensor]:
        """The vision tower's token tensors of the written prompt's frames, one per frame group."""
        return self.vision(self.groups)

    def prompt_embeddings(self) -> ttnn.Tensor:
        """The written prompt's language model inputs ``[1, 1, prefill rows, hidden]``, gathered by
        ``source_rows``."""
        image_tokens = self.encode_images()
        text = self.language_model.embed(self.inputs.token_ids, PREFILL_INPUT_MEMORY_CONFIG)
        stacked = ttnn.concat([text, *image_tokens], dim=2, memory_config=PREFILL_INPUT_MEMORY_CONFIG)
        for t in [text, *image_tokens]:
            ttnn.deallocate(t)
        # The gather reads its table row-major.
        table = ttnn.to_layout(stacked, ttnn.ROW_MAJOR_LAYOUT, memory_config=PREFILL_INPUT_MEMORY_CONFIG)
        ttnn.deallocate(stacked)
        table = ttnn.reshape(table, (table.shape[-2], table.shape[-1]))
        x = ttnn.embedding(
            self.inputs.source_rows, table, layout=ttnn.TILE_LAYOUT, memory_config=PREFILL_INPUT_MEMORY_CONFIG
        )
        ttnn.deallocate(table)
        return ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))

    def forward(self) -> ttnn.Tensor:
        """Fills the KV cache with the written prompt from index 0. Runs on device only; returns the next
        token's logits ``[1, 1, 1, vocab]``."""
        return self.language_model.prefill(self.prompt_embeddings(), self.chunks, self.inputs.last_token_selector)

    def __call__(self, prompt: Prompt) -> torch.Tensor:
        """Writes ``prompt`` and prefills it; returns the next token's logits ``[vocab]``."""
        self.write(prompt)
        return self.trace()

    def release(self):
        """Frees the trace and the inputs; the tower keeps its position embeddings and masks."""
        self.trace.release()
        if self.inputs is not None:
            for t in self.inputs.tensors():
                ttnn.deallocate(t)
        self.shape = self.inputs = self.groups = self.chunks = None
