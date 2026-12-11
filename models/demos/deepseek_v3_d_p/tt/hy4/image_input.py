# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Image + text prompts in the Hy4 prefill stack (#68940, first version): host ViT, visual rows in place of embedding
rows, M-RoPE angles in the prefill MLA and indexer. Host side only (no ttnn here).

What an image prompt changes in the prefill stack, and nothing else:

* **Rows.** The backbone's layer-0 input of an image pad token (``<image_pad>``, id 120120) is the adapter's row for it,
  in order (transformers ``masked_scatter``); every other row is the token embedding. The engine builds a chunk's rows
  on the host (:meth:`ImagePrompt.chunk_rows`, text rows from the checkpoint's BF16 ``embed_tokens``, the very values
  the device's embedding gathers) and uploads them in place of the embedding's output
  (``TtPrefillRuntime.make_chunk_input_embedded`` + ``prefill_chunk(input_is_embedded=True)``). A chunk with no image
  row still goes through the device embedding, as a text prompt does.
* **Angles.** The prefill's RoPE (MLA q_pe / k_pe and the indexer's q / k) reads one whole-cache table, row ``i`` =
  the angles of sequence position ``i`` (``RotarySetup.get_rope_tensors_indexed``). With M-RoPE row ``i`` holds, per
  frequency ``j`` of 32, the angle of the position of axis ``axis(j)`` (T, H or W; ``mrope_section`` [12, 10, 10]
  interleaved). Since every such position is an integer ``p <= i``, that angle is the one-axis table's row ``p`` in
  column ``j``: the M-RoPE table is a gather from the one-axis table (:func:`mrope_gather`), so a text row's angles
  are the one-axis table's values bit for bit. Rows past the prompt get ``i + rope_delta`` on all three axes, the
  decode rule (official ``compute_3d_position_ids``), so a later continuation prefill of the same conversation ropes
  as decode does.
* **KV row** = sequence index, unchanged: the KV pool, the indexer's causal window and its top-k positions stay in
  sequence index; only the rotation differs.

A text-only prompt does not touch any of this: no rope table is rewritten and the ids go through the device
embedding, so it runs the old tensors bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch

from models.demos.deepseek_v3_d_p.reference.hy4 import vision as V

IMAGE_TOKEN_ID = 120120  # <｜hy_image▁pad:opensource｜>
MROPE_SECTION = V.MROPE_SECTION  # (12, 10, 10), text_config.rope_parameters.mrope_section, interleaved


def freq_axis(rope_dim: int = 64, section=MROPE_SECTION) -> torch.Tensor:
    """``[rope_dim / 2]``: the axis (0 T, 1 H, 2 W) whose position drives each frequency."""
    return V.mrope_axis_of_frequency(rope_dim // 2, section)


def table_positions(position_ids: torch.Tensor, rope_delta: int, length: int) -> torch.Tensor:
    """``[3, length]`` int64 positions of a whole rope table: the prompt's 3-axis positions for its rows, then
    ``i + rope_delta`` on every axis (the decode rule) for rows ``i >= S``."""
    position_ids = torch.as_tensor(position_ids, dtype=torch.int64)
    assert position_ids.dim() == 2 and position_ids.shape[0] == 3, tuple(position_ids.shape)
    S = position_ids.shape[1]
    assert S <= length, f"prompt of {S} rows does not fit a table of {length}"
    tail = (torch.arange(S, length, dtype=torch.int64) + int(rope_delta)).view(1, -1).expand(3, -1)
    return torch.cat([position_ids, tail], 1)


def mrope_gather(
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: Optional[torch.Tensor],
    interleave: bool = True,
    section=MROPE_SECTION,
):
    """One-axis tables ``[..., N, D]`` (row p = angles of position p, the device's layout: ``interleave`` duplicated
    pairs ``[t0, t0, t1, t1, ..]``, else halves ``[t0..t31, t0..t31]``) -> the M-RoPE tables: row ``i`` column ``c``
    = the one-axis row ``positions[axis(freq(c)), i]``. ``positions`` ``[3, N]`` (None or one-axis positions: the input
    itself, untouched)."""
    if positions is None:
        return cos, sin
    N, D = cos.shape[-2], cos.shape[-1]
    positions = torch.as_tensor(positions, dtype=torch.int64)
    assert positions.shape == (3, N), (tuple(positions.shape), N)
    assert int(positions.min()) >= 0 and int(positions.max()) < N, "a position outside the table"
    axis = freq_axis(D, section)
    freq = torch.arange(D) // 2 if interleave else torch.arange(D) % (D // 2)
    src = positions[axis[freq]].T  # [N, D]: the table row each element comes from
    idx = src.expand(*cos.shape[:-2], N, D)
    return torch.gather(cos, -2, idx), torch.gather(sin, -2, idx)


def text_positions(S: int) -> torch.Tensor:
    return torch.arange(S, dtype=torch.int64).view(1, -1).expand(3, -1).clone()


@dataclass
class ImagePrompt:
    """One prompt with images: its ids, where the visual rows go and the 3-axis positions.

    ``token_ids`` ``[S]``; ``image_mask`` ``[S]`` (ids == IMAGE_TOKEN_ID); ``image_rows`` ``[M, hidden]`` fp32, the
    adapter's rows of every image in prompt order (M = mask count); ``position_ids`` ``[3, S]`` (T, H, W);
    ``rope_delta`` = max position + 1 - S (<= 0)."""

    token_ids: torch.Tensor
    image_mask: torch.Tensor
    image_rows: torch.Tensor
    position_ids: torch.Tensor
    rope_delta: int

    @classmethod
    def from_rows(
        cls, token_ids, image_grids: Sequence, image_rows: torch.Tensor, image_token_id: int = IMAGE_TOKEN_ID
    ):
        """From the processor's ids (pads already expanded), one ``(t, gh, gw)`` patch grid per image and the
        adapter's rows of all images, concatenated in prompt order."""
        ids = torch.as_tensor(token_ids, dtype=torch.int64).flatten()
        mask = ids == image_token_id
        types = mask.to(torch.int32)  # mm_token_type_ids: image pads 1, text (incl. image start/end) 0
        grids = [tuple(int(v) for v in g) for g in image_grids]
        want = sum(V.num_image_tokens(g[1], g[2]) for g in grids)
        assert int(mask.sum()) == want == image_rows.shape[0], (int(mask.sum()), want, tuple(image_rows.shape))
        pos, delta = V.mrope_positions(types, grids)
        return cls(ids, mask, image_rows.to(torch.float32), pos, delta)

    @classmethod
    def from_pixels(cls, token_ids, pixel_values: Sequence, image_grids: Sequence, vit_w: dict, **kw):
        """Host ViT + adapter (reference/hy4/vision.py, fp32) per image, then :meth:`from_rows`. ``vit_w`` =
        ``vision.vit_weights(checkpoint)``."""
        rows = [V.perceive(vit_w, V.vit_forward(vit_w, pv, g)[0], g) for pv, g in zip(pixel_values, image_grids)]
        return cls.from_rows(token_ids, image_grids, torch.cat(rows), **kw)

    @property
    def num_tokens(self) -> int:
        return int(self.token_ids.numel())

    def has_image_rows(self, start: int, end: int) -> bool:
        return bool(self.image_mask[start:end].any())

    def rope_positions(self, table_len: int) -> torch.Tensor:
        """``[3, table_len]``: the positions of every row of the prefill's whole-cache rope table."""
        return table_positions(self.position_ids, self.rope_delta, table_len)

    def rope_windows(self, chunk: int) -> list:
        """The chunk windows of the rope table (window ``w`` = rows ``[w * chunk, (w + 1) * chunk)``) this prompt's
        passes read whose angles differ from the one-axis table's: from the first image row's window to the last
        window the prompt reaches (each later row has moved by ``rope_delta``). A prefill from position 0 needs
        only these written (``set_rope_positions(positions, windows=)``); a continuation of the conversation past
        the prompt needs its own windows (rows past the prompt take ``i + rope_delta``)."""
        rows = torch.nonzero(self.image_mask).flatten()
        if rows.numel() == 0:
            return []
        return list(range(int(rows[0]) // chunk, -(-self.num_tokens // chunk)))

    def chunk_rows(
        self,
        start: int,
        end: int,
        embed_rows: Callable[[torch.Tensor], torch.Tensor],
        pad_to: int,
        pad_id: Optional[int] = None,
    ):
        """The backbone's layer-0 input of sequence rows ``[start, end)``, padded to ``pad_to`` rows: ``embed_rows(ids)``
        (``[n, hidden]``, the checkpoint's embedding rows) with this chunk's image pad rows replaced by their visual
        rows. The padding is the embedding of ``pad_id`` (what the ids path feeds a padded chunk's tail), or zeros
        when None. fp32 (the device takes it as BF16, as it holds the embedding)."""
        ids = self.token_ids[start:end]
        if pad_to > ids.numel() and pad_id is not None:
            ids = torch.cat([ids, torch.full((pad_to - ids.numel(),), int(pad_id), dtype=ids.dtype)])
        rows = embed_rows(ids).to(torch.float32)
        mask = self.image_mask[start:end]
        if bool(mask.any()):
            first = int(self.image_mask[:start].sum())
            rows[: mask.numel()][mask] = self.image_rows[first : first + int(mask.sum())]
        if pad_to > rows.shape[0]:
            rows = torch.cat([rows, rows.new_zeros(pad_to - rows.shape[0], rows.shape[1])])
        return rows

    def layer0_input(self, embed_rows: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """``[S, hidden]`` fp32: the whole prompt's backbone input (= the golden's ``inputs_embeds``)."""
        return self.chunk_rows(0, self.num_tokens, embed_rows, 0)


class EmbeddingRows:
    """``ids -> [n, hidden]`` rows of the checkpoint's ``model.embed_tokens.weight`` in its own dtype (BF16 for
    tencent/Hy4), read once on first use."""

    def __init__(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir
        self._table = None

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        if self._table is None:
            from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint

            self._table = Hy4Checkpoint(self.checkpoint_dir).get("model.embed_tokens.weight")
        return self._table[torch.as_tensor(ids, dtype=torch.int64)]
