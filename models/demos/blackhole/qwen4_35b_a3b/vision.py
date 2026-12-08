# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host side of an image request (V2 prep, D-326 / D-329): 3-D (t, h, w) position ids, the rope shift, per-row rope tables and feature rows for the SP4 prefill.

Pure torch / numpy (no ttnn).  A text-only request never builds a ``VisionPrompt``: every consumer takes ``None`` and runs the code it ran before this module existed.

* positions: ``get_rope_index`` of Qwen3-VL / Qwen4 (text group = arange + cur, image group = (t, row, col) + cur then cur += max(h, w) // merge); the implementation is the Qwen3.8 port
  (``qwen38_flash_next/mrope.py``, same constants: rotary dim 64, theta 1e7, sections [11, 11, 10]), cross-checked against transformers' Qwen3VL ``get_rope_index`` in tests/test_vision_no_device.py.
* shift ``S = -delta = n - (max position + 1) >= 0``: a decode token at index ``P`` rotates at row ``P - S`` (all three axes), its compressed-key group start at ``(P & ~3) - S``; the KV row, masks, block
  index and ring slot stay on ``P``.  Exact only when the tokens of the last index block of the prompt are plain text (``tail_is_plain``; the chat template appends >= 8 text tokens).
* prefill rows: image tokens need their own 3-D row; every text token after an image is the plain table row at ``index - S``; rows past the prompt (chunk padding, block starts beyond the last
  token) continue plainly at ``index - S``.
* features: one bf16 row ``[2048]`` per ``<|image_pad|>``; the chunk body adds them to the embedding (``embed_rows``: ``emb * keep + feat``, bit-equal to ``masked_scatter``).  PLE ids stay the RAW ids,
  placeholders included (HF ``ple_input_ids``): nothing in this module touches them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from models.demos.blackhole.qwen38_flash_next.mrope import Qwen38ImageGrid, mrope_positions, mrope_rows

IMAGE_TOKEN_ID = 248_056
VIDEO_TOKEN_ID = 248_057
HID = 2048


@dataclass(frozen=True)
class VisionPrompt:
    """What an image request adds to its token ids: the 3-D positions of every prompt token and the ``[N, 2048]`` bf16 feature rows of its ``N`` image pads (prompt order)."""

    axes: np.ndarray  # int64 [3, n]
    features: torch.Tensor  # bf16 [N, HID]
    lanes: np.ndarray  # int64 [N]: prompt index of every image pad

    @property
    def n(self) -> int:
        return int(self.axes.shape[1])

    @property
    def delta(self) -> int:
        return int(self.axes.max()) + 1 - self.n

    @property
    def shift(self) -> int:
        """``S = -delta`` (>= 0): the decode rotary row of index ``P`` is ``P - S``."""
        return -self.delta


def build(
    token_ids: Sequence[int],
    image_grid_thw: Sequence[Sequence[int]],
    features: torch.Tensor,
    *,
    context: int | None = None,
) -> VisionPrompt:
    """``VisionPrompt`` of one request: ``token_ids`` carry the EXPANDED pads, ``image_grid_thw`` = the processor's grids in prompt order, ``features`` = the tower's ``[N, 2048]`` rows."""
    ids = np.asarray([int(t) for t in token_ids], dtype=np.int64)
    if (ids == VIDEO_TOKEN_ID).any():
        raise ValueError("video tokens are not supported (image requests only)")
    lanes = np.flatnonzero(ids == IMAGE_TOKEN_ID).astype(np.int64)
    feats = torch.as_tensor(features)
    if feats.dtype != torch.bfloat16 or feats.ndim != 2 or feats.shape[1] != HID or feats.shape[0] != lanes.size:
        raise ValueError(
            f"need bf16 features [{lanes.size}, {HID}] (one row per image pad), got {feats.dtype} {tuple(feats.shape)}"
        )
    pos = mrope_positions(ids.tolist(), [Qwen38ImageGrid(*(int(v) for v in g)) for g in image_grid_thw])
    if not pos.tail_is_plain(int(ids.size)):
        raise ValueError(
            "an image ends inside the last index block of the prompt: the prompt must end with text after its last image (the chat template's assistant header does)"
        )
    if context is not None and ids.size > context:
        raise ValueError(f"prompt of {ids.size} tokens exceeds the context {context}")
    return VisionPrompt(pos.axes.numpy().astype(np.int64), feats.contiguous(), lanes)


def rope_rows(
    cos_tab: torch.Tensor, sin_tab: torch.Tensor, idx: torch.Tensor, vp: VisionPrompt
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin rows ``[len(idx), 64]`` of the prompt token indices ``idx`` (int64, may run past the prompt): the 3-D row of a prompt token, the plain row at ``index - S`` beyond it."""
    idx = idx.to(torch.int64)
    n = vp.n
    inside = idx < n
    plain = (idx - vp.shift).clamp(min=0)
    axes = torch.from_numpy(vp.axes)[:, idx.clamp(max=n - 1)]
    axes = torch.where(inside.unsqueeze(0), axes, plain.unsqueeze(0).expand(3, -1))
    return mrope_rows(axes.contiguous(), cos_tab, sin_tab)


def chunk_features(vp: VisionPrompt, start: int, n_real: int, n_pad: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the chunk ``[start, start + n_real)`` padded to ``n_pad``: ``feat`` int16 ``[n_pad, HID]`` (bf16 bits, zero on text / pad rows) and ``img`` bool ``[n_pad]`` (an image pad)."""
    feat = np.zeros((n_pad, HID), dtype=np.int16)
    img = np.zeros(n_pad, dtype=bool)
    lo, hi = np.searchsorted(vp.lanes, [start, start + n_real])
    if hi > lo:
        local = vp.lanes[lo:hi] - start
        feat[local] = vp.features[lo:hi].view(torch.int16).numpy()
        img[local] = True
    return feat, img


def embed_rows(emb: torch.Tensor, feat_bits: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    """Host model of the device add: ``emb * keep + feat`` (``keep`` = 1 on text rows, 0 on image rows) == ``masked_scatter`` of the feature rows over ``emb`` (bf16 ``[rows, HID]``)."""
    keep = (~img).to(emb.dtype).unsqueeze(-1)
    return emb * keep + feat_bits.view(torch.bfloat16)
