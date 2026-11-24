# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge vision-language model on device, up to the chain of thought.

The host builds the prompt (``reference/prompt.py``) and draws the tokens
(``reference/generation.py``). The device runs the vision tower, puts its tokens in the
prompt's image rows, prefills the language model and decodes one token per step from a trace.
"""

import torch
import torch.nn.functional as F

import ttnn
from models.experimental.alpamayo2_edge.reference.prompt import Prompt
from models.experimental.alpamayo2_edge.tt.text.decode_trace import TracedDecode
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel, logits_row
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.rope import DecodeRope, prefill_cos_sin
from models.experimental.alpamayo2_edge.tt.vision.frames import token_rows
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower


class TtVisionLanguageModel:
    """``prefill`` a prompt, then ``decode`` its generated tokens one by one; the next ``prefill``
    starts a new prompt in the same KV cache. ``release`` frees the decode trace."""

    def __init__(
        self,
        device,
        vision_config,
        text_config,
        visual_state_dict,
        projector_state_dict,
        text_state_dict,
        lm_head_state_dict,
        max_cache_len: int = MAX_CACHE_LEN,
    ):
        self.device = device
        self.text_config = text_config
        self.max_cache_len = max_cache_len
        self.merge = vision_config.spatial_merge_size**2
        self.vision = TtVisionTower(device, vision_config, visual_state_dict, projector_state_dict)
        self.language_model = TtLanguageModel(device, text_config, text_state_dict, lm_head_state_dict, max_cache_len)
        # Generated tokens' rotary positions are their cache indices shifted by a prompt's delta, at most zero.
        rope = DecodeRope(text_config, max_cache_len, device)
        self.decode_step = TracedDecode(self.language_model, rope, device)
        self.rope_delta = None

    def _upload_rows(self, rows: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(rows[None].to(torch.int32), dtype=ttnn.uint32, device=self.device)

    def encode_images(self, prompt: Prompt) -> list[ttnn.Tensor]:
        """The vision tower's token tensors of the prompt's frames, one per frame group."""
        groups = self.vision.prepare_inputs(prompt.pixel_values, prompt.grid_thw)
        image_tokens = self.vision(groups)
        for group in groups:
            ttnn.deallocate(group.patches)
        return image_tokens

    def prompt_embeddings(self, prompt: Prompt, image_tokens: list[ttnn.Tensor]) -> ttnn.Tensor:
        """The prompt's language model inputs ``[1, 1, prefill rows, hidden]``, token id 0 past its end.
        Consumes ``image_tokens``."""
        rows = prefill_rows(len(prompt))
        # Each row's source in the token embeddings followed by the tower's token tensors.
        source_rows = torch.arange(rows)
        source_rows[: len(prompt)][prompt.image_mask] = rows + token_rows(prompt.grid_thw, self.merge)
        token_ids = self._upload_rows(F.pad(prompt.input_ids, (0, rows - len(prompt))))
        source_rows = self._upload_rows(source_rows)
        x = self.language_model.prompt_embeddings(token_ids, image_tokens, source_rows)
        for t in [token_ids, source_rows, *image_tokens]:
            ttnn.deallocate(t)
        return x

    def prefill(self, prompt: Prompt) -> torch.Tensor:
        """Fills the KV cache with ``prompt`` from index 0; returns the next token's logits ``[vocab]``."""
        rows = prefill_rows(len(prompt))
        assert rows <= self.max_cache_len, f"a {len(prompt)}-token prompt does not fit {self.max_cache_len} cache rows"
        x = self.prompt_embeddings(prompt, self.encode_images(prompt))
        cos, sin = prefill_cos_sin(self.text_config, prompt.position_ids, rows, self.device)
        logits = self.language_model.prefill(x, cos, sin, len(prompt) - 1)
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        self.rope_delta = prompt.rope_delta
        out = logits_row(logits, len(prompt) - 1)
        ttnn.deallocate(logits)
        return out

    def decode(self, token: int, cache_index: int) -> torch.Tensor:
        """Writes a generated token at ``cache_index``; returns the next token's logits ``[vocab]``."""
        assert self.rope_delta is not None, "prefill a prompt first"
        assert cache_index < self.max_cache_len, f"cache index {cache_index} past {self.max_cache_len} rows"
        rope_position = cache_index + self.rope_delta
        assert 0 <= rope_position < self.max_cache_len, rope_position
        return self.decode_step(token, cache_index, rope_position)

    def release(self):
        self.decode_step.release()
