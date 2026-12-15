# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, fields
from typing import Callable

import torch
import torch.nn.functional as F

import ttnn
from models.experimental.alpamayo2_edge.common.inputs import ModelInputs
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import PREFILL_INPUT_MEMORY_CONFIG, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.prefill import prefill_chunks
from models.experimental.alpamayo2_edge.tt.text.rope import host_prefill_tables
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.trace import PendingToken, TtTrace, copy_to_device
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower


def prompt_len(inputs: ModelInputs) -> int:
    if inputs.input_ids.shape[0] != 1:
        raise ValueError(f"the model prefills one prompt, got a batch of {inputs.input_ids.shape[0]}")
    return inputs.input_ids.shape[1]


def prompt_shape(inputs: ModelInputs) -> tuple:
    """What the prefill's ops depend on besides the prompt's values: its prefill rows and frame grids."""
    return prefill_rows(prompt_len(inputs)), tuple(map(tuple, inputs.image_grid_thw.tolist()))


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
    """The prefill, from a prompt's frames to its next token, replayed from a trace
    (``TtTrace``) over device inputs it owns.

    A prompt of the shape (``prompt_shape``) the inputs were allocated for overwrites them, so the
    trace stays valid. A prompt of another shape gets new inputs, and the prefill runs op by op
    before it is captured again. New inputs, like the tower's position embeddings and masks of new
    frame grids, would be overwritten by the replays of any trace captured before them, so the
    owner releases its other traces when ``needs_new_inputs``.
    """

    def __init__(
        self, device, vision: TtVisionTower, language_model: TtLanguageModel, text_config, sampler: TtTokenSampler
    ):
        self.device = device
        self.vision = vision
        self.language_model = language_model
        self.text_config = text_config
        self.sampler = sampler
        self.shape = None
        self.inputs = None
        self.groups = None
        self.chunks = None
        self.trace = TtTrace(device, self.forward, TtLanguageModel.step_to_host)

    def host_inputs(self, inputs: ModelInputs) -> PrefillInputs:
        n = prompt_len(inputs)
        rows = prefill_rows(n)
        grid_thw = inputs.image_grid_thw
        # The image tokens follow the padded prompt's token embeddings in the gather table.
        source_rows = torch.arange(rows)
        source_rows[:n][inputs.mm_token_type_ids[0] == 1] = rows + self.vision.token_rows(grid_thw)
        cos, sin = host_prefill_tables(self.text_config, inputs.position_ids[:, 0], rows)
        return PrefillInputs(
            patches=self.vision.host_patches(inputs.patches, grid_thw),
            token_ids=host_indices(F.pad(inputs.input_ids[0], (0, rows - n))),
            source_rows=host_indices(source_rows),
            cos=cos,
            sin=sin,
            last_token_selector=TtLanguageModel.host_last_token_selector(n, rows),
        )

    def needs_new_inputs(self, inputs: ModelInputs) -> bool:
        return prompt_shape(inputs) != self.shape

    def write(self, inputs: ModelInputs):
        """Writes a prompt's inputs to the device: over the current ones if it has their shape, else to
        new ones."""
        host = self.host_inputs(inputs)
        if not self.needs_new_inputs(inputs):
            copy_to_device(host.tensors(), self.inputs.tensors())
            return
        self.trace.reset()
        self._free_inputs()
        self.inputs = host.map(lambda t: ttnn.to_device(t, self.device, memory_config=PREFILL_INPUT_MEMORY_CONFIG))
        self.shape = prompt_shape(inputs)
        self.groups = self.vision.group_inputs(self.inputs.patches, inputs.image_grid_thw)
        self.chunks = prefill_chunks(self.shape[0], self.inputs.cos, self.inputs.sin)

    def prompt_embeddings(self) -> ttnn.Tensor:
        """The written prompt's language model inputs ``[1, 1, prefill rows, hidden]``, gathered by
        ``source_rows``."""
        image_tokens = self.vision(self.groups)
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

    def forward(self) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Fills the KV cache with the written prompt from index 0. Runs on device only; returns the next
        token's logits ``[1, 1, 1, vocab]`` and the token the sampler draws from them into its ``token``."""
        return self.language_model.prefill(
            self.prompt_embeddings(), self.chunks, self.inputs.last_token_selector, self.sampler
        )

    def _write(self, inputs: ModelInputs, seed: int):
        self.write(inputs)
        self.sampler.set_seed(seed)

    def __call__(self, inputs: ModelInputs, *, seed: int, read_logits: bool = False) -> tuple[torch.Tensor | None, int]:
        """Writes the prompt and prefills it, and waits for it. Returns the next token's logits ``[vocab]`` if
        ``read_logits``, and the token drawn from them with ``seed``, which the next decode step reads."""
        self._write(inputs, seed)
        return self.trace(read_logits=read_logits)

    def launch(self, inputs: ModelInputs, *, seed: int) -> PendingToken:
        """Writes the prompt and prefills it without waiting for it; returns the drawn token on the way."""
        self._write(inputs, seed)
        return self.trace(wait=False)[1]

    def queue(self, inputs: ModelInputs, *, seed: int):
        """Writes the prompt and prefills it, reading nothing back."""
        self._write(inputs, seed)
        self.trace.execute()

    def release(self):
        """Frees the trace and the inputs; the tower keeps its position embeddings and masks."""
        self.trace.release()
        self._free_inputs()

    def _free_inputs(self):
        if self.inputs is not None:
            for t in self.inputs.tensors():
                ttnn.deallocate(t)
        self.shape = self.inputs = self.groups = self.chunks = None
