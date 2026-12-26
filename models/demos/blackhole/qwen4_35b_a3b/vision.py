# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host side of a media request (V2 prep, D-326 / D-329): 3-D (t, h, w) position ids, the rope shift, per-row rope tables and feature rows for the SP4 prefill.

Pure torch / numpy (no ttnn).  A text-only request never builds a ``VisionPrompt``: every consumer takes ``None`` and runs the code it ran before this module existed.

* positions: ``get_rope_index`` of Qwen3-VL / Qwen4 (text group = arange + cur, image group = (t, row, col) + cur then cur += max(h, w) // merge); the implementation is the Qwen3.8 port
  (``qwen38_flash_next/mrope.py``, same constants: rotary dim 64, theta 1e7, sections [11, 11, 10]), cross-checked against transformers' Qwen3VL ``get_rope_index`` in tests/test_vision_no_device.py.
  A video is its frames: the processor wraps every frame in its own ``vision_start / pads / vision_end`` with a timestamp before it, and HF's ``get_rope_index`` splits the video grid ``(t, h, w)`` into ``t`` per-frame grids.
* shift ``S = -delta = n - (max position + 1) >= 0``: a decode token at index ``P`` rotates at row ``P - S`` (all three axes), its compressed-key group start at ``(P & ~3) - S``; the KV row, masks, block
  index and ring slot stay on ``P``.  Exact only when the tokens of the last index block of the prompt are plain text (``tail_is_plain``; the chat template appends >= 8 text tokens).
* prefill rows: vision tokens need their own 3-D row; every text token after an item is the plain table row at ``index - S``; rows past the prompt (chunk padding, block starts beyond the last
  token) continue plainly at ``index - S``.
* features: one bf16 row ``[2048]`` per ``<|image_pad|>`` / ``<|video_pad|>``; the chunk body adds them to the embedding (``embed_rows``: ``emb * keep + feat``, bit-equal to ``masked_scatter``).  PLE ids stay the RAW ids,
  placeholders included (HF ``ple_input_ids``): nothing in this module touches them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from models.demos.blackhole.qwen38_flash_next import mrope as mr
from models.demos.blackhole.qwen38_flash_next.mrope import Qwen38ImageGrid, mrope_positions, mrope_rows

IMAGE_TOKEN_ID = 248_056
VIDEO_TOKEN_ID = 248_057
HID = 2048


@dataclass(frozen=True)
class VisionPrompt:
    """What a media request adds to its token ids: the 3-D positions of every prompt token and the ``[N, 2048]`` bf16 feature rows of its ``N`` vision pads (prompt order)."""

    axes: np.ndarray  # int64 [3, n]
    features: torch.Tensor  # bf16 [N, HID]
    lanes: np.ndarray  # int64 [N]: prompt index of every image / video pad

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


@dataclass(frozen=True)
class MediaPlan:
    """The item-to-run mapping of one media prompt (``media_runs``): everything the adapter needs to place
    the items' features and check the plugin's per-item placeholder ranges."""

    run_grids: list  # per-run grid (an image's own grid; a video frame's (1, h, w))
    rows: list  # per-run feature rows, into the per-item features concatenated in ITEM order
    item_of_run: list  # per-run item index (into the ITEM-order items: images first, then videos)
    spans: list  # per-run (start, stop) pad span in the prompt


def media_runs(
    token_ids: Sequence[int],
    image_grids: Sequence[Sequence[int]],
    video_grids: Sequence[Sequence[int]],
    *,
    image_token_id: int = IMAGE_TOKEN_ID,
    video_token_id: int = VIDEO_TOKEN_ID,
) -> MediaPlan:
    """The per-run plan of a mixed media prompt: walks the pad runs of ``token_ids`` and maps every run to its
    item's grid and feature rows.

    Image runs consume the image items in order (one run per item); video runs consume the video items' frames
    in order (``t`` runs per item, the processor's per-frame placeholders).  The plan carries everything the
    adapter needs to place the items' features and check the plugin's per-item placeholder ranges: the
    per-run grids, the per-run feature rows (into the per-item features concatenated in ITEM order: images
    first, then videos), which item every run belongs to, and every run's pad span.
    """

    image_grids = [tuple(int(v) for v in g) for g in image_grids]
    video_grids = [tuple(int(v) for v in g) for g in video_grids]
    bases, row = [], 0  # per-item first feature row, in item order (images then videos)
    for grid in image_grids + video_grids:
        bases.append(row)
        row += int(grid[0]) * int(grid[1]) * int(grid[2]) // 4
    ig, vg = iter(image_grids), iter(video_grids)
    img_count, vid_count = 0, 0
    frame = None  # (base, h, w, frames_left) of the video item being consumed
    run_grids: list[tuple[int, int, int]] = []
    rows: list[int] = []
    item_of_run: list[int] = []
    spans: list[tuple[int, int]] = []
    for start, stop, is_video in mr.vision_pad_groups(
        token_ids, image_token_id=image_token_id, video_token_id=video_token_id
    ):
        if is_video:
            if frame is None or frame[3] == 0:
                try:
                    t, h, w = next(vg)
                except StopIteration as e:
                    raise ValueError(f"vision pad run at {start} has no video item left") from e
                if t < 1 or h < 2 or w < 2 or h % 2 or w % 2:
                    raise ValueError(f"video grid {(t, h, w)} is not a valid (t, h, w)")
                frame = [bases[len(image_grids) + vid_count], h, w, t]
                vid_count += 1
            base, h, w, _ = frame
            run_grids.append((1, h, w))
            rows.extend(range(base, base + h * w // 4))
            item_of_run.append(len(image_grids) + vid_count - 1)
            frame[0] += h * w // 4
            frame[3] -= 1
        else:
            try:
                grid = next(ig)
            except StopIteration as e:
                raise ValueError(f"vision pad run at {start} has no image item left") from e
            run_grids.append(tuple(int(v) for v in grid))
            rows.extend(range(bases[img_count], bases[img_count] + int(grid[0]) * int(grid[1]) * int(grid[2]) // 4))
            item_of_run.append(img_count)
            img_count += 1
        spans.append((start, stop))
    if img_count != len(image_grids) or vid_count != len(video_grids):
        raise ValueError(
            f"{img_count} image and {vid_count} video items consumed by the pad runs vs {len(image_grids)} and {len(video_grids)} given"
        )
    if len(rows) != row:  # every item's rows consumed: a video grid with more frames than runs is a mismatch
        raise ValueError(
            f"the pad runs consumed {len(rows)} feature rows of {row} (an item's grid does not match its runs)"
        )
    return MediaPlan(run_grids, rows, item_of_run, spans)


def build(
    token_ids: Sequence[int],
    image_grid_thw: Sequence[Sequence[int]],
    features: torch.Tensor,
    *,
    context: int | None = None,
) -> VisionPrompt:
    """``VisionPrompt`` of one request: ``token_ids`` carry the EXPANDED pads, ``image_grid_thw`` = the pad
    RUNS' grids in prompt order (an image's own grid; a video frame's ``(1, h, w)``), ``features`` = the
    tower's ``[N, 2048]`` rows in the same order."""
    ids = np.asarray([int(t) for t in token_ids], dtype=np.int64)
    lanes = np.flatnonzero((ids == IMAGE_TOKEN_ID) | (ids == VIDEO_TOKEN_ID)).astype(np.int64)
    feats = torch.as_tensor(features)
    if feats.dtype != torch.bfloat16 or feats.ndim != 2 or feats.shape[1] != HID or feats.shape[0] != lanes.size:
        raise ValueError(
            f"need bf16 features [{lanes.size}, {HID}] (one row per vision pad), got {feats.dtype} {tuple(feats.shape)}"
        )
    pos = mrope_positions(ids.tolist(), [Qwen38ImageGrid(*(int(v) for v in g)) for g in image_grid_thw])
    if not pos.tail_is_plain(int(ids.size)):
        raise ValueError(
            "a vision item ends inside the last index block of the prompt: the prompt must end with text after its last item (the chat template's assistant header does)"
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
