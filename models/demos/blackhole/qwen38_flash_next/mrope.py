# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Multi-axis rotary positions (MRoPE) for prompts with images: the host side of the Qwen4Exp position rule.

Pure torch; follows ``Qwen4ExpModel.get_rope_index`` / ``get_vision_position_ids`` and
``Qwen4ExpTextRotaryEmbedding.apply_interleaved_mrope`` of the pinned Transformers.

Every token has positions (t, h, w); text advances all three together. An image of grid (t, h, w) contributes
``t * (h // 2) * (w // 2)`` merged tokens, row-major, token (ti, hi, wi) at (p0 + ti, p0 + hi, p0 + wi); text then
continues at ``p0 + max(h, w) // 2``. The rope delta is ``max(position) + 1 - length``; a generated token at index i
sits at ``i + delta`` on every axis.

The rotary width is 64 = 32 frequency pairs; pair i reads axis ``i % 3`` (``mrope_section`` [11, 11, 10],
interleaved) and the row is ``cat(freqs, freqs)``. A token whose three positions agree reads the plain row of that
position, so text rows are exactly the resident device table's rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

IMAGE_TOKEN_ID = 248_056
VIDEO_TOKEN_ID = 248_057
VISION_START_TOKEN_ID = 248_053
VISION_END_TOKEN_ID = 248_054
SPATIAL_MERGE_SIZE = 2
ROPE_DIM = 64
ROPE_PAIRS = ROPE_DIM // 2
ROPE_THETA = 10_000_000.0
MROPE_SECTION = (11, 11, 10)
# Frequency pair i (columns i and i + 32 of a row) reads axis i % 3: t = 0, h = 1, w = 2.
MROPE_AXIS_OF_PAIR = tuple(pair % 3 for pair in range(ROPE_PAIRS))
MROPE_AXIS_OF_COLUMN = torch.tensor([MROPE_AXIS_OF_PAIR[column % ROPE_PAIRS] for column in range(ROPE_DIM)])
assert tuple(MROPE_AXIS_OF_PAIR.count(axis) for axis in range(3)) == MROPE_SECTION


def rope_inverse_frequency(theta: float = ROPE_THETA, dim: int = ROPE_DIM) -> torch.Tensor:
    """The 32 inverse frequencies ``1 / theta ** (2k / dim)``, fp32."""

    return 1.0 / (float(theta) ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))


def rope_row(position: int, inverse_frequency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The plain RoPE row of one position: BF16 ``[1,1,1,64]`` cos and sin.

    The device table is built from this per-position path; a batched ``torch.outer`` may differ in the last bit."""

    if isinstance(position, bool) or type(position) is not int or position < 0:
        raise ValueError(f"RoPE position must be a non-negative int, got {position!r}")
    frequencies = torch.outer(torch.tensor([position], dtype=torch.float32), inverse_frequency)
    embedding = torch.cat((frequencies, frequencies), dim=-1).reshape(1, 1, 1, ROPE_DIM)
    return embedding.cos().to(torch.bfloat16), embedding.sin().to(torch.bfloat16)


def rope_table(length: int, inverse_frequency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows 0 .. length - 1 of :func:`rope_row` as two BF16 ``[length, 64]`` tables (the device table's host image)."""

    if isinstance(length, bool) or type(length) is not int or length <= 0:
        raise ValueError(f"RoPE table length must be a positive int, got {length!r}")
    rows = [rope_row(position, inverse_frequency) for position in range(length)]
    cos = torch.cat([cos.reshape(1, ROPE_DIM) for cos, _ in rows], dim=0)
    sin = torch.cat([sin.reshape(1, ROPE_DIM) for _, sin in rows], dim=0)
    return cos, sin


@dataclass(frozen=True)
class Qwen38ImageGrid:
    """One image's patch grid (t, h, w) as the image processor reports it (``image_grid_thw``)."""

    t: int
    h: int
    w: int

    def __post_init__(self) -> None:
        for name, value in (("t", self.t), ("h", self.h), ("w", self.w)):
            if isinstance(value, bool) or type(value) is not int or value <= 0:
                raise ValueError(f"image grid {name} must be a positive int, got {value!r}")
        for name, value in (("h", self.h), ("w", self.w)):
            if value % SPATIAL_MERGE_SIZE:
                raise ValueError(f"image grid {name} must be a multiple of {SPATIAL_MERGE_SIZE}, got {value}")

    @property
    def merged_tokens(self) -> int:
        """The number of ``<|image_pad|>`` tokens the image occupies (``prod(grid) // merge ** 2``)."""

        return self.t * (self.h // SPATIAL_MERGE_SIZE) * (self.w // SPATIAL_MERGE_SIZE)

    @property
    def position_span(self) -> int:
        """How far the positions advance over the image (``max(h, w) // merge``)."""

        return max(self.h, self.w) // SPATIAL_MERGE_SIZE

    def token_positions(self, start: int) -> torch.Tensor:
        """The ``[3, merged_tokens]`` (t, h, w) positions of the image's merged tokens from ``start``, row-major."""

        t_axis = torch.arange(self.t, dtype=torch.int64) + start
        h_axis = torch.arange(self.h // SPATIAL_MERGE_SIZE, dtype=torch.int64) + start
        w_axis = torch.arange(self.w // SPATIAL_MERGE_SIZE, dtype=torch.int64) + start
        grids = torch.meshgrid(t_axis, h_axis, w_axis, indexing="ij")
        return torch.stack(grids, dim=0).reshape(3, -1)

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.t, self.h, self.w)


@dataclass(frozen=True)
class Qwen38MRoPEPositions:
    """The (t, h, w) positions of a token sequence and its rope delta.

    ``axes`` is int64 ``[3, length]`` (rows t, h, w); ``delta`` is ``max(axes) + 1 - length`` (0 for text, negative
    with images); ``shift`` is ``-delta``: the device rotary index of a generated token at index i is ``i - shift``.
    """

    axes: torch.Tensor
    delta: int

    def __post_init__(self) -> None:
        if self.axes.dtype != torch.int64 or self.axes.ndim != 2 or self.axes.shape[0] != 3:
            raise ValueError(f"MRoPE axes must be int64 [3, length], got {self.axes.dtype} {tuple(self.axes.shape)}")
        if isinstance(self.delta, bool) or type(self.delta) is not int or self.delta > 0:
            raise ValueError(f"MRoPE delta must be an int <= 0, got {self.delta!r}")

    @property
    def length(self) -> int:
        return int(self.axes.shape[1])

    @property
    def shift(self) -> int:
        return -self.delta

    @property
    def text_only(self) -> bool:
        """Every token has t == h == w == its index (the plain RoPE)."""

        return self.delta == 0 and bool(torch.equal(self.axes, self.axes[0:1].expand(3, -1)))

    def rows(self, start: int, stop: int) -> torch.Tensor:
        """The ``[3, stop - start]`` positions of tokens ``start .. stop - 1``."""

        if not 0 <= start <= stop <= self.length:
            raise ValueError(f"row range [{start}, {stop}) is outside the {self.length} positions")
        return self.axes[:, start:stop]

    def generated(self, index: int) -> int:
        """The (shared) position of a token generated at index ``index >= length``."""

        if index < self.length:
            raise ValueError(f"generated index {index} lies inside the {self.length} prompt positions")
        return index + self.delta

    def shift_at(self, length: int) -> int:
        """The rotary shift after ``length`` consumed tokens: ``length - (max position among them + 1)``, never
        negative; ``shift_at(self.length) == self.shift``."""

        if isinstance(length, bool) or type(length) is not int or not 0 <= length <= self.length:
            raise ValueError(f"length must be an int in [0, {self.length}], got {length!r}")
        if length == 0:
            return 0
        return length - (int(self.axes[:, :length].max().item()) + 1)

    def tail_is_plain(self, length: int) -> bool:
        """Whether tokens ``(length - 1) & ~3`` through ``length - 1`` all sit at ``index - shift_at(length)`` on every
        axis.

        The device's 1-row bodies rotate a block's pooled key at row ``(P & ~3) - S``, exact only then; a caller
        checks it before the decode."""

        if isinstance(length, bool) or type(length) is not int or not 1 <= length <= self.length:
            raise ValueError(f"length must be an int in [1, {self.length}], got {length!r}")
        shift = self.shift_at(length)
        start = (length - 1) & ~3
        expected = torch.arange(start, length, dtype=torch.int64) - shift
        return bool(torch.equal(self.axes[:, start:length], expected.reshape(1, -1).expand(3, -1)))


def image_groups(token_ids: Sequence[int], *, image_token_id: int = IMAGE_TOKEN_ID) -> list[tuple[int, int]]:
    """The ``(start, stop)`` spans of consecutive ``<|image_pad|>`` tokens, in order."""

    groups: list[tuple[int, int]] = []
    start = None
    for index, token in enumerate(token_ids):
        if token == image_token_id:
            if start is None:
                start = index
        elif start is not None:
            groups.append((start, index))
            start = None
    if start is not None:
        groups.append((start, len(token_ids)))
    return groups


def vision_pad_groups(
    token_ids: Sequence[int],
    *,
    image_token_id: int = IMAGE_TOKEN_ID,
    video_token_id: int = VIDEO_TOKEN_ID,
) -> list[tuple[int, int, bool]]:
    """The ``(start, stop, is_video)`` spans of consecutive vision pads, in prompt order.

    An image is one run of pads; a video is one run per frame (the processor wraps every frame in its own
    ``vision_start / pads / vision_end`` with a timestamp text before it), so the runs of a video are its
    frames in order.  A run never mixes the two pad ids: items are separated by at least the wrappers.
    """

    groups: list[tuple[int, int, bool]] = []
    start, is_video = None, False
    for index, token in enumerate(token_ids):
        if token == image_token_id or token == video_token_id:
            if start is None:
                start, is_video = index, token == video_token_id
            elif is_video != (token == video_token_id):
                raise ValueError(f"vision pad run at {start} mixes image and video pads")
        elif start is not None:
            groups.append((start, index, is_video))
            start = None
    if start is not None:
        groups.append((start, len(token_ids), is_video))
    return groups


def mrope_positions(
    token_ids: Sequence[int],
    image_grids: Sequence[Qwen38ImageGrid] = (),
    *,
    image_token_id: int = IMAGE_TOKEN_ID,
    video_token_id: int = VIDEO_TOKEN_ID,
) -> Qwen38MRoPEPositions:
    """``get_rope_index`` for one unpadded sequence: the (t, h, w) positions of every token and the rope delta.

    ``token_ids`` carries the expanded pads; ``image_grids`` are the pad RUNS' grids in prompt order: an
    image's grid is its own ``(1, h, w)``; a video's frames each contribute ``(1, h, w)`` (HF splits a video
    grid ``(t, h, w)`` into ``t`` per-frame grids — ``get_rope_index`` repeat-interleaves the video grid by
    its ``t`` and zeroes it — because the prompt separates the frames with timestamps and wrappers).
    """

    ids = [int(token) for token in token_ids]
    groups = vision_pad_groups(ids, image_token_id=image_token_id, video_token_id=video_token_id)
    grids = list(image_grids)
    if len(groups) != len(grids):
        raise ValueError(f"{len(groups)} vision pad runs in the prompt vs {len(grids)} grids")
    axes = torch.empty((3, len(ids)), dtype=torch.int64)
    position = 0
    cursor = 0
    for (start, stop, _), grid in zip(groups, grids):
        if stop - start != grid.merged_tokens:
            raise ValueError(
                f"vision pad run of {stop - start} tokens at {start} vs {grid.merged_tokens} merged tokens of grid "
                f"{grid.as_tuple()}"
            )
        if start > cursor:
            axes[:, cursor:start] = torch.arange(start - cursor, dtype=torch.int64) + position
            position += start - cursor
        axes[:, start:stop] = grid.token_positions(position)
        position += grid.position_span
        cursor = stop
    if cursor < len(ids):
        axes[:, cursor:] = torch.arange(len(ids) - cursor, dtype=torch.int64) + position
    delta = int(axes.max().item()) + 1 - len(ids) if ids else 0
    return Qwen38MRoPEPositions(axes, delta)


def expand_image_pads(
    token_ids: Sequence[int], image_grids: Sequence[Qwen38ImageGrid], *, image_token_id: int = IMAGE_TOKEN_ID
) -> list[int]:
    """The chat template's one ``<|image_pad|>`` per image expanded to ``merged_tokens`` pads (the processor's
    ``replace_image_token``); the pads must be exactly one per grid, in order."""

    ids = [int(token) for token in token_ids]
    pads = [index for index, token in enumerate(ids) if token == image_token_id]
    grids = list(image_grids)
    if len(pads) != len(grids):
        raise ValueError(f"{len(pads)} image pads in the rendered prompt vs {len(grids)} images")
    expanded: list[int] = []
    cursor = 0
    for index, grid in zip(pads, grids):
        expanded.extend(ids[cursor:index])
        expanded.extend([image_token_id] * grid.merged_tokens)
        cursor = index + 1
    expanded.extend(ids[cursor:])
    return expanded


def mrope_rows(
    axes: torch.Tensor, table_cos: torch.Tensor, table_sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The cos/sin rows ``[R, 64]`` of positions ``axes`` ``[3, R]`` from the plain tables: column c reads axis
    ``(c % 32) % 3``."""

    if axes.dtype != torch.int64 or axes.ndim != 2 or axes.shape[0] != 3:
        raise ValueError(f"MRoPE axes must be int64 [3, R], got {axes.dtype} {tuple(axes.shape)}")
    for name, table in (("cos", table_cos), ("sin", table_sin)):
        if table.ndim != 2 or table.shape[1] != ROPE_DIM:
            raise ValueError(f"RoPE {name} table must be [length, {ROPE_DIM}], got {tuple(table.shape)}")
    length = int(table_cos.shape[0])
    if axes.numel() and (int(axes.min().item()) < 0 or int(axes.max().item()) >= length):
        raise ValueError(f"MRoPE positions must lie in [0, {length}), got [{axes.min().item()}, {axes.max().item()}]")
    column_axis = MROPE_AXIS_OF_COLUMN.to(axes.device)
    outputs = []
    for table in (table_cos, table_sin):
        per_axis = torch.stack([table[axes[axis]] for axis in range(3)], dim=0)  # [3, R, 64]
        index = column_axis.reshape(1, 1, ROPE_DIM).expand(1, axes.shape[1], ROPE_DIM)
        outputs.append(torch.gather(per_axis, 0, index).squeeze(0))
    return outputs[0], outputs[1]
