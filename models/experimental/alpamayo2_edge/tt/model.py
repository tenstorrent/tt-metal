# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision-language model on device, up to the chain of thought.

The host builds the prompt (``host/prompt.py``) and draws the tokens (``host/generation.py``).
The device runs the vision tower, puts its tokens in the prompt's image rows, prefills the
language model and decodes one token per step from a trace.
"""

import torch
import torch.nn.functional as F

import ttnn
from models.experimental.alpamayo2_edge.config import TextConfig, VisionConfig
from models.experimental.alpamayo2_edge.host.prompt import Prompt
from models.experimental.alpamayo2_edge.tt.text.decode_trace import TtTracedDecode
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel, logits_to_torch
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN, PREFILL_MEMORY_CONFIG, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope, prefill_cos_sin
from models.experimental.alpamayo2_edge.tt.vision.frames import token_rows
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower
from models.experimental.alpamayo2_edge.weights import text_state_dicts, vision_state_dicts


class TtVisionLanguageModel:
    """``prefill`` a prompt, then ``decode`` its generated tokens one by one; the next ``prefill``
    starts a new prompt in the same KV cache. Used as a context manager, it frees the decode
    trace on exit."""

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
        # A prompt's rope delta is at most zero (an image advances the position by max(h, w), fewer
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

    def encode_images(self, prompt: Prompt) -> list[ttnn.Tensor]:
        """The vision tower's token tensors of the prompt's frames, one per frame group."""
        groups = self.vision.prepare_inputs(prompt.pixel_values, prompt.grid_thw)
        image_tokens = self.vision(groups)
        for group in groups:
            ttnn.deallocate(group.patches)
        return image_tokens

    def _upload_rows(self, rows: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(rows[None].to(torch.int32), dtype=ttnn.uint32, device=self.device)

    def prompt_embeddings(self, prompt: Prompt, image_tokens: list[ttnn.Tensor]) -> ttnn.Tensor:
        """The prompt's language model inputs ``[1, 1, prefill rows, hidden]``. Consumes ``image_tokens``.

        The token embeddings of every prompt row (token id 0 past the prompt), followed by the
        tower's token tensors, form one table of rows; each prompt row gathers its own row from
        it, a text row its token embedding, an image row its image token. The gather copies the
        image tokens exactly.
        """
        rows = prefill_rows(len(prompt))
        source_rows = torch.arange(rows)
        source_rows[: len(prompt)][prompt.image_mask] = rows + token_rows(
            prompt.grid_thw, self.vision_config.patches_per_token
        )
        token_ids = self._upload_rows(F.pad(prompt.input_ids, (0, rows - len(prompt))))
        text = self.language_model.embed(token_ids, PREFILL_MEMORY_CONFIG)
        ttnn.deallocate(token_ids)
        stacked = ttnn.concat([text, *image_tokens], dim=2, memory_config=PREFILL_MEMORY_CONFIG)
        for t in [text, *image_tokens]:
            ttnn.deallocate(t)
        # The gather reads its table row-major.
        table = ttnn.to_layout(stacked, ttnn.ROW_MAJOR_LAYOUT, memory_config=PREFILL_MEMORY_CONFIG)
        ttnn.deallocate(stacked)
        table = ttnn.reshape(table, (table.shape[-2], table.shape[-1]))
        source_rows = self._upload_rows(source_rows)
        x = ttnn.embedding(source_rows, table, layout=ttnn.TILE_LAYOUT, memory_config=PREFILL_MEMORY_CONFIG)
        ttnn.deallocate(table)
        ttnn.deallocate(source_rows)
        return ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))

    def prefill(self, prompt: Prompt) -> torch.Tensor:
        """Fills the KV cache with ``prompt`` from index 0; returns the next token's logits ``[vocab]``."""
        rows = prefill_rows(len(prompt))
        assert rows <= self.max_cache_len, f"a {len(prompt)}-token prompt does not fit {self.max_cache_len} cache rows"
        # Prefill allocates buffers that outlive it (the tower's cached position embeddings and
        # masks of new frame grids), which a live trace's replays could overwrite.
        self.decode_step.release()
        x = self.prompt_embeddings(prompt, self.encode_images(prompt))
        cos, sin = prefill_cos_sin(self.device, self.text_config, prompt.position_ids, rows)
        logits, row = self.language_model.prefill(x, cos, sin, len(prompt))
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        self.next_index = len(prompt)
        self.rope_delta = prompt.rope_delta
        out = logits_to_torch(logits, row)
        ttnn.deallocate(logits)
        return out

    def decode(self, token: int) -> torch.Tensor:
        """Appends a generated token to the KV cache; returns the next token's logits ``[vocab]``."""
        assert self.next_index is not None, "prefill a prompt first"
        assert self.next_index < self.max_cache_len, f"the {self.max_cache_len}-row KV cache is full"
        logits = self.decode_step(token, self.next_index, self.next_index + self.rope_delta)
        self.next_index += 1
        return logits

    def release(self):
        self.decode_step.release()
