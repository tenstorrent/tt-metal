# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""One denoise by two sets of transformer weights: a picture model's and a sound model's.

The transformer holds the picture model's weights on every SP column but the last, and the sound model's on the last.
The packed rows are laid out to match: the prompt and the clip's picture on the first columns, every sound row (a voice
sample's and the clip's) on the last. The given pictures are on the first columns too, as far as they fit. What the
sound model reads of the picture shows in the clip: with the prompt there, a clip with only a start picture changed its
room half way (4 of 24 seeds, 1 without), and with the given pictures there in a clip's first steps its greens got
stronger (6 of 6 seeds, 0 without). All rows meet in the attention, and the model, its programs and its memory stay
those of one set of weights.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch

import ttnn

from ...layers.module import Parameter
from ...utils import cache
from ...utils.tensor import from_torch
from .packing import MINIMAX_H3_AUDIO_TAG, MINIMAX_H3_TILE, MiniMaxH3PackedSequence


@dataclass(frozen=True)
class SoundColumnGeometry:
    """A packed sequence's rows in device order; read by `_denoise` in place of a `MiniMaxH3VSAGeometry`."""

    seq_len: int
    padded_len: int
    # One past the last sound row: the ring attention masks what follows.
    logical_n: int
    # Packed row of each device row.
    row_source: torch.Tensor
    # Device row of each packed row.
    untile_index: torch.Tensor

    def permute_metadata(self, x: torch.Tensor) -> torch.Tensor:
        return x[self.row_source]


def _row_kinds(layout: MiniMaxH3PackedSequence) -> tuple[torch.Tensor, ...]:
    """The packed rows of the prompt, of the given pictures, of the clip's picture and of all sound."""
    given, picture = layout.video_indices.tensor_split([layout.num_condition_video_rows])
    is_sound = layout.token_tags == MINIMAX_H3_AUDIO_TAG
    is_prompt = ~is_sound
    is_prompt[layout.video_indices] = False
    return torch.nonzero(is_prompt)[:, 0], given, picture, torch.nonzero(is_sound)[:, 0]


def row_counts(layout: MiniMaxH3PackedSequence) -> tuple[int, ...]:
    """How many rows the prompt, the given pictures, the clip's picture and all sound have."""
    return tuple(len(rows) for rows in _row_kinds(layout))


def sound_column_length(prompt: int, given: int, picture: int, sound: int, sp_factor: int, given_share: float) -> int:
    """For these counts of rows (`row_counts`), a padded length whose first `sp_factor - 1` columns hold the prompt, the
    clip's picture and the given pictures but for `given_share` of their rows, and whose last holds the sound and those.
    In steps of 4 tiles a column, 8 from 4096 rows on, not the ladder's: requests share their programs, and under a
    tenth of the picture is repeated (`build_sound_column_geometry`) in a clip of 4 s or more."""
    own = prompt + picture + given - int(given_share * given)
    rows = max(-(-(prompt + given + picture + sound) // sp_factor), -(-own // (sp_factor - 1)), sound)
    step = MINIMAX_H3_TILE * (4 if rows <= 4096 else 8)
    return sp_factor * step * -(-rows // step)


def build_sound_column_geometry(
    layout: MiniMaxH3PackedSequence, *, sp_factor: int, padded_len: int
) -> SoundColumnGeometry:
    """The packed order with its sound rows moved to the last column, and with them the rows of the given pictures that
    do not fit before it, taken evenly from all over the pictures. Rows left over before that column are inside
    `logical_n`, so the attention reads them: they repeat rows of the clip's picture, spread over the whole clip."""
    seq_len = layout.sequence_length
    prompt, given, picture, sound = _row_kinds(layout)
    column = padded_len // sp_factor
    start = padded_len - column
    over = max(len(prompt) + len(given) + len(picture) - start, 0)
    if over > len(given) or over + len(sound) > column or not len(sound):
        raise ValueError(
            f"{len(prompt)} prompt, {len(given)} given, {len(picture)} picture and {len(sound)} sound rows do not fit "
            f"{padded_len}"
        )
    moved = torch.zeros(len(given), dtype=torch.bool)
    moved[torch.linspace(0, len(given) - 1, over).long()] = True
    first, last = torch.cat([prompt, given[~moved], picture]), torch.cat([given[moved], sound])
    repeats = picture[torch.linspace(0, len(picture) - 1, start - len(first)).long()]
    untile_index = torch.empty(seq_len, dtype=torch.long)
    untile_index[first] = torch.arange(len(first))
    untile_index[last] = torch.arange(start, start + len(last))
    return SoundColumnGeometry(
        seq_len=seq_len,
        padded_len=padded_len,
        logical_n=start + len(last),
        row_source=torch.cat([first, repeats, last, last[-1:].expand(column - len(last))]),
        untile_index=untile_index,
    )


def _read_parameter(leaf: Path, name: str, param: Parameter) -> ttnn.Tensor:
    """The weight `name` of the cache `leaf`, beside the one `param` holds and keeps."""
    held, host = param.data, param._host_data
    param._host_data = None  # the picture model's host copy (TT_DIT_HOST_WEIGHT_CACHE) is not the leaf's
    param.load(leaf / f"{name}.tensorbin")
    read = param.data
    param.data, param._host_data = held, host
    return read


def load_sound_column(
    transformer, leaf: Path, *, sp_axis: int, ccl_manager, read: Callable[[str, Parameter], ttnn.Tensor] | None = None
) -> None:
    """Replace the last SP column of the loaded `transformer`'s weights by those of the cache `leaf`, in place: no
    buffer moves, and only one parameter's second copy is held at a time. No weight may be split over `sp_axis`.

    `read(name, param)` gives the leaf's weight for `param` in place of its file: a device tensor of the shape, type
    and layout of `param.data`, whole on every column, in buffers of its own, which are freed here."""
    read = read or partial(_read_parameter, leaf)
    mesh = transformer.mesh_device
    last = torch.zeros(1, mesh.shape[sp_axis])
    last[0, -1] = 1
    masks = {
        dtype: [from_torch(m, device=mesh, dtype=dtype, mesh_axes=[None, sp_axis]) for m in (1 - last, last)]
        for dtype in (ttnn.bfloat16, ttnn.float32)
    }
    with cache._split_loading(ccl_manager, None, f"sound column {leaf.parent.name}"):
        for name, param in cache._walk_parameters(transformer):
            picture, sound = param.data, read(name, param)
            keep, take = masks[param.dtype]
            ttnn.multiply_(picture, keep)
            ttnn.multiply_(sound, take)
            ttnn.add_(picture, sound)
            ttnn.deallocate(sound)
