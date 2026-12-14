# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Test-side Mistral Large 4 image layout and references for the media splice. Host only (torch, numpy).

The checkpoint's ``params.json`` (``vision_encoder``) names the image tokens: [IMG] 10, [IMG_BREAK] 12, [IMG_END] 13,
with 14-pixel patches merged 2x2 (one token per 28x28 pixels) and images up to 1540 pixels a side. transformers'
PixtralProcessor (``replace_image_token``, which MistralLarge4 uses) lays an image of ``rows x cols`` tokens out as
each row's ``cols`` [IMG] tokens then [IMG_BREAK], the last [IMG_BREAK] replaced by [IMG_END]: ``rows * (cols + 1)``
positions, ``rows * cols`` of them [IMG]. The model (``MistralLarge4Model.get_placeholder_mask``) scatters the
projector's ``rows * cols`` rows over the [IMG] positions only; [IMG_BREAK] and [IMG_END] keep their token embedding.

The prefill splice takes contiguous spans, so an image is one MediaRef per line: line ``r`` is the run of ``cols``
[IMG] positions ``line_spans`` gives, and its stored value is the projector's ``cols`` rows of that line
(``line_rows``), under its own media key. [IMG_BREAK] and [IMG_END] sit between the spans, are in no ref and no
stored value, and keep their token embedding. A line that crosses a chunk boundary is named by both chunks' refs.
Splicing the lines is the model's [IMG]-only scatter, bit for bit.
"""

from __future__ import annotations

import numpy as np
import torch

from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.common.prefill.media.plan import plan_media_splice
from models.demos.common.prefill.prefill_chunk import MediaRef
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format

IMG, IMG_BREAK, IMG_END = 10, 12, 13
PIXELS_PER_TOKEN = 14 * 2  # patch_size * spatial_merge_size
MAX_IMAGE_PIXELS = 1540
MAX_IMAGE_TOKENS_A_SIDE = MAX_IMAGE_PIXELS // PIXELS_PER_TOKEN  # 55


def pixtral_image_tokens(rows: int, cols: int) -> list[int]:
    """An image's token ids, as PixtralProcessor.replace_image_token lays them out."""
    ids = ([IMG] * cols + [IMG_BREAK]) * rows
    ids[-1] = IMG_END
    return ids


def line_spans(start: int, rows: int, cols: int) -> list[tuple[int, int]]:
    """The [IMG] runs, one per line, of an image laid out from ``start``: [lo, hi) absolute positions."""
    return [(start + r * (cols + 1), start + r * (cols + 1) + cols) for r in range(rows)]


def line_rows(features: torch.Tensor, cols: int) -> list[torch.Tensor]:
    """``features`` (``rows * cols`` projector rows, row-major) split into each line's stored rows."""
    return list(features.split(cols))


def line_refs(chunks, spans_and_keys) -> list[MediaRef]:
    """One MediaRef per (chunk, line) the chunk overlaps, in chunk then position order, as the engine sends them.
    ``spans_and_keys`` lists each line's ``((lo, hi), media_key)``."""
    refs = [
        MediaRef(k, lo, hi, key)
        for k, c in enumerate(chunks)
        for (lo, hi), key in spans_and_keys
        if lo < c.actual_end and hi > c.actual_start
    ]
    return sorted(refs, key=lambda r: (r.chunk_index, r.start_pos))


def stored_value(rows: torch.Tensor) -> memoryview:
    """``rows`` (bf16 [n, hidden]) as the encoder services store them: a 16-byte "image" header, then the rows."""
    n, hidden = rows.shape
    buf = memoryview(bytearray(media_format.stored_nbytes(n, hidden)))
    media_format.Header("image").write(buf)
    media_format.embeddings(buf, hidden)[:] = rows.view(torch.int16).numpy()
    return buf


class DictReader:
    """An EmbeddingReader over fixed stored values, by key."""

    def __init__(self, values: dict):
        self.values = values

    def fetch_batch(self, requests):
        return [self.values[r.media_key] for r in requests]

    def fetch(self, key):
        return self.values[key]

    def close(self):
        pass


def hf_reference(table: torch.Tensor, ids: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    """MistralLarge4Model's input embeddings: embed every token, then masked_scatter the image features over the [IMG]
    positions only (get_placeholder_mask)."""
    emb = table[ids.long()].clone()
    mask = (ids == IMG).unsqueeze(-1).expand_as(emb)
    return emb.masked_scatter(mask, features)


def chip_major_positions(chunks, sp: int, chunk_local: int) -> torch.Tensor:
    """``[sp, n * chunk_local]``: the global position of each SP rank's local row, chunk after chunk."""
    return torch.cat([torch.tensor(rotated_chunk_positions(c.actual_start, sp, chunk_local)) for c in chunks], dim=1)


def emulate_splice(natural: torch.Tensor, refs, chunks, rows_of, sp: int, chunk_local: int) -> torch.Tensor:
    """What KimiMediaSplice (by position) does on device, on host: plan (by_position), per SP rank a table of the plan's runs
    with slot 0 zero, gather by lookup, where is_img. ``natural`` is the token embedding in natural order (one row per
    position of one slot, chunk after chunk); returns the spliced embedding in natural order."""
    plan = plan_media_splice(list(refs), list(chunks), rows_of, sp, chunk_local, by_position=True)
    hidden = natural.shape[-1]
    positions = chip_major_positions(chunks, sp, chunk_local)
    s_local = positions.shape[1]
    out = natural.clone()
    is_img = plan.is_img.reshape(sp, s_local)
    for r in range(sp):
        table = np.zeros((s_local + 1, hidden), np.uint16)  # row 0, then one slot per position the rank holds
        for sp_row, slot, rows in plan.runs:
            if sp_row == r:
                table[slot : slot + len(rows)] = rows
        gathered = torch.from_numpy(table.astype(np.int16)).view(torch.bfloat16)[plan.lookup[r].long()]
        for i in is_img[r].nonzero().flatten().tolist():
            out[positions[r, i]] = gathered[i]
    return out
