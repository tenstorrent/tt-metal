# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-side pieces of the MiniMax-H3 C2S experiment pipeline (`pipeline_minimax_h3_c2s.py`): the request,
the stage plan, the noise of a progressive run and the latent re-grid helpers.

Pure torch and stdlib. Besides the C2S maths modules next to it (`c2s_schedule`: stdlib only, `c2s_spectral`:
torch only, `c2s_channel_handover`: torch and numpy) and the pipeline's host-side layout modules (`packing`,
`packing_ref2va`, `references`: torch, numpy, PIL) nothing here imports ttnn or another tt_dit module, so these
files can be loaded and tested on a machine without a device.

C2S = "Coarse-to-Sparse Diffusion" (arXiv 2612.10446): early denoise steps on a smaller latent grid, later
steps with windowed attention. This module holds the grid part and the request's attention-window fields
(which forwards attend through which window); the masks themselves are made in `c2s_mask` and bound by the
pipeline through `c2s_sparse_minimax_h3`.

Latents are the pipeline's normalised video latents, `(1, C, T, H, W)` float32. A "grid" is the latent
`(H, W)`; a "token grid" is `(H / 2, W / 2)` (2x2 patches). The frame count T never changes.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .c2s_channel_handover import ChannelHandoverSpec, RegridFn
from .c2s_schedule import (
    C2S_PRESET_LAWS,
    C2SConfig,
    C2SForward,
    C2SPlan,
    C2SStage,
    PowerLaw,
    aligned_sigma,
    build_plan,
    growth_ratio,
)
from .c2s_spectral import (
    HANDOVER_GAINS,
    band_catchup,
    dct2,
    handover_gain,
    idct2,
    spectral_expand,
    spectral_resize,
    token_band_catchup,
)
from .packing import build_packed_sequence, patchify_video_latents, unpatchify_video_tokens
from .packing_ref2va import MiniMaxH3PreparedReference, build_ref2va_packed_sequence
from .references import reference_condition_spec

# off: the base pipeline. fixed_grid: the whole request on one smaller grid. stages: a hand-written stage list.
# c2s: the paper's plan from `c2s_schedule.build_plan`, grown by SPEED's expansion `c2s_spectral.spectral_expand`.
C2S_MODES = ("off", "fixed_grid", "stages", "c2s")
# auto: decode at the final grid's own canvas, dct_up when that raises; native: no fall-back; dct_up: noise-free DCT
# zero-pad of the final latents to the full grid, decoded at full size; none: no video and no audio decode.
C2S_DECODES = ("auto", "native", "dct_up", "none")
# baseline: the audio noise of the full-grid request at this seed, whatever grid the video noise is drawn at.
# native: the base draw order at the first stage's grid (a smaller video draw shifts the audio draw behind it).
C2S_AUDIO_NOISE = ("baseline", "native")
# Video noise of mode `c2s`. coupled: the first grid's noise and every new coefficient are the DCT of the full-grid
# noise of this seed (same statistics as fresh noise). fresh: drawn per grid, expansion k seeded seed + 10000 * k.
C2S_NOISE = ("coupled", "fresh")
# Token grids of the 16:9 768p canvas with exactly its aspect (latent 24x42, 32x56, 40x70, 48x84).
C2S_DEFAULT_TOKEN_GRIDS = ((12, 21), (16, 28), (20, 35), (24, 42))
# `"grids": "continuous"`: every token row count from 12 to 24 with round(1.75 * rows) columns (half rounds up), so
# the plan can change the grid at nearly every forward, as the paper's own schedules do.
C2S_CONTINUOUS_TOKEN_GRIDS = tuple((rows, int(math.floor(1.75 * rows + 0.5))) for rows in range(12, 25))
# Hand-over of the carried low band at a grid change (`handover=`, keys on `C2SRequest`). The noise that keeps the
# level of a gained band comes from torch.Generator().manual_seed(seed + C2S_GAIN_SEED_STRIDE * stage index).
C2S_HANDOVER_GAINS = HANDOVER_GAINS
C2S_HANDOVER_MODES = ("standard", "clean")
# gain names of handover mode "clean" -> `ChannelHandoverSpec.kind`
C2S_CLEAN_GAINS = {
    "none": "none",
    "channel_power": "match",
    "channel_power_radial": "match_radial",
    "slope": "slope",
    "token": "token",
}
C2S_GAIN_SEED_STRIDE = 20000
# How a ref2va request's reference blocks ride through the coarse stages (`ref_pool`): pooled to the stage grid with
# the keyframe DCT-crop operator (stage), or kept at their own grid (none).
C2S_REF_POOLS = ("stage", "none")


def _preset_request_keys(laws: Mapping) -> dict:
    """The request keys of one `c2s_schedule.C2S_PRESET_LAWS` entry: its laws, delta, eta and the window floor (a
    temporal law or a floor given as None is left to the request's default, as the schedule command line does)."""
    keys = {"spatial": {"A": laws["spatial"][0], "beta": laws["spatial"][1]}}
    if laws["temporal"] is not None:
        keys["temporal"] = {"A": laws["temporal"][0], "beta": laws["temporal"][1]}
    keys["delta"] = laws["delta"]
    keys["eta"] = laws["eta"]
    if laws["window_floor"] is not None:
        keys["window"] = {"floor": list(laws["window_floor"])}
    return keys


# Mode `c2s` presets (the request key `preset`): the keys each one fills in before the request's own keys are read. A
# key the request gives wins, null included; `window` as a dict merges key by key. `h3` is the measured H3 setting
# and the one to use: its laws, delta, eta and window floor (`c2s_schedule.C2S_PRESET_LAWS`), a forward whose window
# would keep more than 0.75 of the blocks on 24x42 tokens (0.6 on 20x35) runs dense, coupled noise, re-timing on.
# `paper-wan` is the C2S paper's WAN 2.2 setting (its laws, delta and eta; no floor, no dense-above limit), for
# comparison: those constants are another model's.
C2S_PRESETS = {
    "h3": {
        **_preset_request_keys(C2S_PRESET_LAWS["h3"]),
        "attn_dense_above": {"24x42": 0.75, "20x35": 0.6},
        "noise": "coupled",
        "retime": True,
    },
    "paper-wan": {**_preset_request_keys(C2S_PRESET_LAWS["paper-wan"]), "noise": "coupled", "retime": True},
}


def apply_c2s_preset(value: Mapping) -> dict:
    """The request dict with its `preset` filled in: every key of `C2S_PRESETS[value["preset"]]` the request does not
    give (a key given as null stays null; `window` given as a dict merges key by key). The `preset` key stays, so the
    request records it; the given dict is not changed."""
    name = value.get("preset")
    if name not in C2S_PRESETS:
        raise ValueError(f"c2s preset must be one of {sorted(C2S_PRESETS)}, got {name!r}")
    filled = dict(value)
    for key, item in C2S_PRESETS[name].items():
        if key not in value:
            filled[key] = item
        elif key == "window" and isinstance(value[key], Mapping):
            filled[key] = {**item, **value[key]}
    return filled


# ---------------------------------------------------------------------------------------------- DCT re-grid


def dct_resize_latents(latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Noise-free re-grid of `(..., H, W)` latents to `(..., height, width)` per (channel, frame) slice:
    `c2s_spectral.spectral_resize` (orthonormal 2-D DCT, zero-pad or truncate, a constant keeps its value).
    The same grid returns a copy. Computed in float64, returned in the input dtype."""
    if (latents.shape[-2], latents.shape[-1]) == (height, width):
        return latents.clone()
    return spectral_resize(latents, (int(height), int(width)))


# ---------------------------------------------------------------------------------------------- keyframe anchors
#
# FL2VA on the base pipeline: each keyframe is encoded at the request's canvas into one latent frame of packed rows,
# noise-augmented once (`MINIMAX_H3_KEYFRAME_NOISE_AUG`, the first draw off the request generator) and packed as one
# anchor block between the text and the audio rows; the loop never writes those rows and the decode drops them. On a
# staged request the anchors exist at every stage grid with the grid's rows-per-frame, re-taken from the full-grid
# rows at every stage (never from a hand-over's expanded state); the keyframe's vision block in the text stream
# never changes.


def keyframe_rows_per_frame(grid: Sequence[int], patch_hw: tuple[int, int] = (2, 2)) -> int:
    """Packed rows of one latent frame at latent `grid` `(H, W)` with the spatial patch `patch_hw` (2x2: H/2 x W/2)."""
    return (int(grid[0]) // int(patch_hw[0])) * (int(grid[1]) // int(patch_hw[1]))


def condition_block_rows(
    rows: torch.Tensor,
    num_frames: int,
    src_grid: Sequence[int],
    dst_grid: Sequence[int],
    channels: int,
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    """One condition block (`num_frames` latent frames packed as rows at latent `src_grid`) re-taken at `dst_grid`:
    unpacked to `(1, C, T, H, W)`, resized with `dct_resize_latents` (the coupled noise's crop operator) and packed
    again. A copy at the same grid. Returned in `rows`'s dtype."""
    num_frames = int(num_frames)
    patch = tuple(int(v) for v in patch_size)
    src_h, src_w = int(src_grid[0]), int(src_grid[1])
    dst_h, dst_w = int(dst_grid[0]), int(dst_grid[1])
    if num_frames < 1 or src_h % patch[1] or src_w % patch[2]:
        raise ValueError(
            f"a condition block needs frames >= 1 on a grid of whole patches, got {num_frames} at {src_h}x{src_w}"
        )
    expected = num_frames * (src_h // patch[1]) * (src_w // patch[2])
    if rows.ndim != 2 or rows.shape[0] != expected:
        raise ValueError(
            f"condition rows {tuple(rows.shape)} are not {num_frames} frame(s) of "
            f"{(src_h // patch[1]) * (src_w // patch[2])} rows (grid {src_h}x{src_w})"
        )
    if dst_h < patch[1] or dst_w < patch[2] or dst_h % patch[1] or dst_w % patch[2]:
        raise ValueError(f"condition block grid {dst_h}x{dst_w} must be whole patches of {patch[1:]}")
    latent = unpatchify_video_tokens(rows, num_frames, src_h, src_w, int(channels), patch)
    return patchify_video_latents(dct_resize_latents(latent, dst_h, dst_w), patch).to(rows.dtype)


def keyframe_anchor_rows(
    rows_full: torch.Tensor,
    count: int,
    full_grid: Sequence[int],
    grid: Sequence[int],
    channels: int,
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    """The anchor rows of `count` keyframes at latent `grid`, from their rows at `full_grid` (one block of
    `rows_per_frame(full_grid)` rows per keyframe, in packed order; a copy at the full grid)."""
    count = int(count)
    patch_hw = (int(patch_size[1]), int(patch_size[2]))
    full_h, full_w = int(full_grid[0]), int(full_grid[1])
    height, width = int(grid[0]), int(grid[1])
    per_full = keyframe_rows_per_frame((full_h, full_w), patch_hw)
    if rows_full.ndim != 2 or rows_full.shape[0] != count * per_full:
        raise ValueError(
            f"keyframe rows {tuple(rows_full.shape)} are not {count} blocks of {per_full} rows (grid {full_h}x{full_w})"
        )
    if height > full_h or width > full_w or height % patch_hw[0] or width % patch_hw[1]:
        raise ValueError(
            f"anchor grid {height}x{width} must fit the full grid {full_h}x{full_w} and the patch {patch_hw}"
        )
    blocks = [
        condition_block_rows(
            rows_full[index * per_full : (index + 1) * per_full],
            1,
            (full_h, full_w),
            (height, width),
            channels,
            patch_size,
        )
        for index in range(count)
    ]
    return torch.cat(blocks).to(rows_full.dtype)


# The two kinds of condition blocks share one interface, so the pipeline's stage loop has one path for keyframes
# and references: per stage grid `layout_at` (the packed layout), `spec_at` (the `condition_spec` of the `_denoise`
# call, None where the base derives it), `rows_at` (the condition video rows packed in front of the target),
# `num_rows` (their count), and `num_audio_rows` (condition audio rows, grid-independent).


@dataclass(frozen=True)
class C2SKeyframeAnchors:
    """The keyframe anchors of one staged request: the plain full-grid request's rows (`rows_full`: encoded at the
    full canvas, noise-augmented once), re-taken at every stage grid by `keyframe_anchor_rows`. `anchors` is the
    packed order (`"first"`, `"last"`)."""

    anchors: tuple[str, ...]
    rows_full: torch.Tensor
    full_grid: tuple[int, int]
    channels: int
    patch_size: tuple[int, int, int]

    def __post_init__(self) -> None:
        if not self.anchors or any(anchor not in ("first", "last") for anchor in self.anchors):
            raise ValueError(f"keyframe anchors must be 'first' and/or 'last' in packed order, got {self.anchors!r}")
        expected = self.count * self.rows_per_frame(self.full_grid)
        if self.rows_full.ndim != 2 or self.rows_full.shape[0] != expected:
            raise ValueError(
                f"{self.count} keyframe(s) at grid {self.full_grid} make {expected} rows, "
                f"got {tuple(self.rows_full.shape)}"
            )

    @property
    def count(self) -> int:
        return len(self.anchors)

    @property
    def patch_hw(self) -> tuple[int, int]:
        return (int(self.patch_size[1]), int(self.patch_size[2]))

    def rows_per_frame(self, grid: Sequence[int]) -> int:
        return keyframe_rows_per_frame(grid, self.patch_hw)

    def num_rows(self, grid: Sequence[int]) -> int:
        """Anchor rows a layout on `grid` holds: the count the stage's `_denoise` and the decode drop."""
        return self.count * self.rows_per_frame(grid)

    @property
    def num_audio_rows(self) -> int:
        """Keyframes bring no condition audio rows."""
        return 0

    def rows_at(self, grid: Sequence[int]) -> torch.Tensor:
        """The anchor block for a stage on `grid` (a copy at the full grid), always from `rows_full`."""
        return keyframe_anchor_rows(self.rows_full, self.count, self.full_grid, grid, self.channels, self.patch_size)

    def layout_at(
        self, grid: Sequence[int], text_token_tags: torch.Tensor, num_latent_frames: int, num_audio_latents: int
    ):
        """The base's fl2va layout at `grid` (`build_packed_sequence`), anchor times as at the full grid."""
        return build_packed_sequence(
            text_token_tags,
            int(num_latent_frames),
            int(grid[0]),
            int(grid[1]),
            int(num_audio_latents),
            self.patch_size,
            self.anchors,
        )

    def spec_at(self, grid: Sequence[int]):
        """No `condition_spec`: the base `_denoise` derives one video block from the layout's anchor count."""
        return None

    def describe(self, stage_grids: Sequence[Sequence[int] | None] = ()) -> dict:
        """For the report: the anchors, the full-grid rows and the rows per stage grid."""
        return {
            "anchors": list(self.anchors),
            "count": self.count,
            "full_grid": [int(self.full_grid[0]), int(self.full_grid[1])],
            "rows_full": int(self.rows_full.shape[0]),
            "rows_per_stage": [
                None if grid is None else [[int(grid[0]), int(grid[1])], self.num_rows(grid)] for grid in stage_grids
            ],
        }


# ---------------------------------------------------------------------------------------------- reference blocks
#
# REF2VA on the base pipeline (`_call_ref2va`): the references are prepared at their own size, encoded, the visual
# rows noise-augmented once with the request's condition noise, the audio rows kept clean, and laid out as
# `[text | reference block 1 | ... | target audio | target video]` (`build_ref2va_packed_sequence`). On a staged
# request the blocks ride along: with `pool == "stage"` every image and video is pooled to the stage grid with the
# keyframe operator (re-taken from the plain request's rows at every stage; a copy at the full grid) and the stage
# layout and `condition_spec` come from copies of the prepared list with the pooled geometry, so the rotary (h, w)
# coordinates follow the grid as the target's do; with `pool == "none"` the references keep their own grid. The
# reference audio rows and the conditioner's text stream are the plain request's in both cases.


def pooled_reference_grid(
    reference_grid: Sequence[int], full_grid: Sequence[int], grid: Sequence[int], patch_hw: tuple[int, int] = (2, 2)
) -> tuple[int, int]:
    """The latent grid a reference block is pooled to for a stage on `grid`: the reference's own `(H, W)` scaled per
    axis by the stage's ratio to the full grid, rounded to whole patches (at least one); unchanged at the full grid."""
    if tuple(int(v) for v in grid) == tuple(int(v) for v in full_grid):
        return int(reference_grid[0]), int(reference_grid[1])
    out = []
    for own, full, stage, patch in zip(reference_grid, full_grid, grid, patch_hw):
        scaled = int(own) * int(stage) / int(full)
        out.append(max(int(patch), int(math.floor(scaled / int(patch) + 0.5)) * int(patch)))
    return out[0], out[1]


@dataclass(frozen=True)
class C2SReferenceBlocks:
    """The reference blocks of one staged ref2va request, with `C2SKeyframeAnchors`'s interface. `prepared` is the
    plain request's prepared list in packed order with its geometry resolved; `rows_full` the augmented visual
    condition rows the base call packed in front of the target at the full grid; `pool` one of `C2S_REF_POOLS`."""

    prepared: tuple
    rows_full: torch.Tensor
    full_grid: tuple[int, int]
    channels: int
    patch_size: tuple[int, int, int]
    pool: str = "stage"

    def __post_init__(self) -> None:
        if self.pool not in C2S_REF_POOLS:
            raise ValueError(f"ref_pool must be one of {C2S_REF_POOLS}, got {self.pool!r}")
        if not self.prepared or any(not isinstance(r, MiniMaxH3PreparedReference) for r in self.prepared):
            raise ValueError(
                "reference blocks need the prepared references of the request (MiniMaxH3PreparedReference)"
            )
        patch_h, patch_w = self.patch_hw
        for index, reference in enumerate(self.prepared):
            if reference.kind == "audio":
                continue
            if (
                reference.num_latent_frames < 1
                or reference.latent_height < patch_h
                or reference.latent_width < patch_w
                or reference.latent_height % patch_h
                or reference.latent_width % patch_w
            ):
                raise ValueError(
                    f"references[{index}] ({reference.kind}) has no resolved latent geometry: "
                    f"{reference.num_latent_frames} frames at {reference.latent_height}x{reference.latent_width} "
                    "(encode_references must run first)"
                )
        if not self.visual:
            raise ValueError("a ref2va request carries at least one image or video reference")
        expected = sum(reference.num_video_rows for reference in self.visual)
        width = int(self.channels) * int(self.patch_size[0]) * patch_h * patch_w
        if self.rows_full.ndim != 2 or tuple(self.rows_full.shape) != (expected, width):
            raise ValueError(
                f"the reference video rows must be [{expected}, {width}] ({len(self.visual)} visual block(s) at the "
                f"full grid), got {tuple(self.rows_full.shape)}"
            )

    @property
    def patch_hw(self) -> tuple[int, int]:
        return (int(self.patch_size[1]), int(self.patch_size[2]))

    @property
    def visual(self) -> list:
        """The image and video references, in packed order (the blocks `rows_full` holds)."""
        return [reference for reference in self.prepared if reference.kind != "audio"]

    @property
    def kinds(self) -> tuple[str, ...]:
        """`image`, `video`, `video+audio` (a video with its soundtrack) or `audio`, in packed order."""
        return tuple(
            reference.kind + ("+audio" if reference.kind == "video" and reference.has_audio else "")
            for reference in self.prepared
        )

    @property
    def num_audio_rows(self) -> int:
        """Condition audio rows (soundtracks and audio references): the plain request's at every grid."""
        return sum(reference.num_audio_rows for reference in self.prepared)

    def pooled(self, grid: Sequence[int]) -> bool:
        """Whether a stage on `grid` carries pooled blocks (never at the full grid, never with `pool == "none"`)."""
        return self.pool == "stage" and tuple(int(v) for v in grid) != tuple(int(v) for v in self.full_grid)

    def block_grid(self, reference: MiniMaxH3PreparedReference, grid: Sequence[int]) -> tuple[int, int]:
        """The latent grid of one visual reference's block for a stage on `grid`."""
        own = (int(reference.latent_height), int(reference.latent_width))
        if not self.pooled(grid):
            return own
        return pooled_reference_grid(own, self.full_grid, grid, self.patch_hw)

    def prepared_at(self, grid: Sequence[int]) -> list:
        """The prepared list a stage on `grid` builds its layout and spec from: the plain request's objects when
        nothing is pooled, else copies of the visual references with the pooled geometry (audio entries as they are)."""
        if not self.pooled(grid):
            return list(self.prepared)
        out = []
        for reference in self.prepared:
            if reference.kind == "audio":
                out.append(reference)
            else:
                height, width = self.block_grid(reference, grid)
                out.append(replace(reference, latent_height=height, latent_width=width))
        return out

    def num_rows(self, grid: Sequence[int]) -> int:
        """Reference video rows a layout on `grid` holds: the count the stage's `_denoise` and the decode drop."""
        return sum(reference.num_video_rows for reference in self.prepared_at(grid) if reference.kind != "audio")

    def rows_at(self, grid: Sequence[int]) -> torch.Tensor:
        """The reference video rows for a stage on `grid`, in packed order: a copy of the plain rows when nothing is
        pooled, else every visual block DCT-cropped from the plain rows to its pooled grid (`condition_block_rows`)."""
        if not self.pooled(grid):
            return self.rows_full.clone()
        blocks = []
        cursor = 0
        for reference in self.prepared:
            if reference.kind == "audio":
                continue
            rows = reference.num_video_rows
            block = self.rows_full[cursor : cursor + rows]
            cursor += rows
            blocks.append(
                condition_block_rows(
                    block,
                    reference.num_latent_frames,
                    (reference.latent_height, reference.latent_width),
                    self.block_grid(reference, grid),
                    self.channels,
                    self.patch_size,
                )
            )
        return torch.cat(blocks).to(self.rows_full.dtype)

    def layout_at(
        self, grid: Sequence[int], text_token_tags: torch.Tensor, num_latent_frames: int, num_audio_latents: int
    ):
        """The base's ref2va layout at `grid` (`build_ref2va_packed_sequence`), the blocks at `prepared_at(grid)`'s
        geometry."""
        return build_ref2va_packed_sequence(
            text_token_tags,
            self.prepared_at(grid),
            int(num_latent_frames),
            int(grid[0]),
            int(grid[1]),
            int(num_audio_latents),
            self.patch_size,
        )

    def spec_at(self, grid: Sequence[int]) -> list:
        """The `condition_spec` of a stage on `grid`: `reference_condition_spec` of `prepared_at(grid)`."""
        return reference_condition_spec(self.prepared_at(grid))

    def describe(self, stage_grids: Sequence[Sequence[int] | None] = ()) -> dict:
        """For the report: the blocks, their full-grid geometry, the rows per stage grid and the pooling."""
        blocks = []
        for reference in self.prepared:
            entry = {"kind": reference.kind, "has_audio": reference.has_audio, "audio_rows": reference.num_audio_rows}
            if reference.kind != "audio":
                entry.update(
                    {
                        "frames": int(reference.num_latent_frames),
                        "grid": [int(reference.latent_height), int(reference.latent_width)],
                        "video_rows": int(reference.num_video_rows),
                    }
                )
            blocks.append(entry)
        return {
            "ref_pool": self.pool,
            "kinds": list(self.kinds),
            "count": len(self.prepared),
            "full_grid": [int(self.full_grid[0]), int(self.full_grid[1])],
            "rows_full": int(self.rows_full.shape[0]),
            "audio_rows": self.num_audio_rows,
            "blocks": blocks,
            "rows_per_stage": [
                None
                if grid is None
                else [
                    [int(grid[0]), int(grid[1])],
                    self.num_rows(grid),
                    [list(self.block_grid(reference, grid)) for reference in self.visual],
                ]
                for grid in stage_grids
            ],
        }


# ---------------------------------------------------------------------------------------------- re-grid hook

# A re-grid function (`c2s_channel_handover.RegridFn`) moves the video latents (1, C, T, H, W) to the next stage's
# grid; it may return `(latents, sigma)`, the stage's start sigma.


def regrid_identity(latents: torch.Tensor, *, src_grid, dst_grid, **_unused) -> torch.Tensor:
    if tuple(src_grid) != tuple(dst_grid):
        raise ValueError(f"the identity re-grid cannot change the grid ({tuple(src_grid)} -> {tuple(dst_grid)})")
    return latents


def regrid_dct_zero_pad(latents: torch.Tensor, *, src_grid, dst_grid, **_unused) -> torch.Tensor:
    """Noise-free DCT resize. Not a sampler transition (the new band holds no noise); a control only."""
    return dct_resize_latents(latents, int(dst_grid[0]), int(dst_grid[1]))


def regrid_spectral_expand(latents: torch.Tensor, *, dst_grid, sigma_from, generator, **_unused):
    """SPEED's spectral noise expansion with fresh noise from `generator`; returns `(latents, aligned sigma)`."""
    return spectral_expand(latents, (int(dst_grid[0]), int(dst_grid[1])), float(sigma_from), generator)


def _gain_arguments(gains: "HandoverGains | None", seed: int | None, latents, dst_grid, stage_index, record: dict):
    """The `gain=` / `gain_generator=` arguments of `spectral_expand` for one grid change (empty without gains),
    and what was used in `record` (for the report)."""
    record.clear()
    if gains is None or gains.kind == "none":
        return {}
    if seed is None or stage_index is None:
        raise ValueError("an expansion with a gain needs the request's seed and the stage index")
    src_grid = (int(latents.shape[-2]), int(latents.shape[-1]))
    dst = (int(dst_grid[0]), int(dst_grid[1]))
    gain = gains.gain(src_grid, dst)
    gain_seed = int(seed) + C2S_GAIN_SEED_STRIDE * int(stage_index)
    record.update(gains.describe(src_grid, dst))
    record["gain_seed"] = gain_seed
    return {"gain": gain, "gain_generator": torch.Generator().manual_seed(gain_seed)}


def make_fresh_expand(gains: "HandoverGains | None" = None, seed: int | None = None) -> RegridFn:
    """`regrid_spectral_expand` with a hand-over gain (`HandoverGains`); without gains it is that function."""
    if gains is None or gains.kind == "none":
        return regrid_spectral_expand

    def regrid_spectral_expand_gain(
        latents: torch.Tensor, *, dst_grid, sigma_from, generator, stage_index=None, **_unused
    ):
        extra = _gain_arguments(gains, seed, latents, dst_grid, stage_index, regrid_spectral_expand_gain.last_gain)
        return spectral_expand(latents, (int(dst_grid[0]), int(dst_grid[1])), float(sigma_from), generator, **extra)

    regrid_spectral_expand_gain.last_gain = {}
    return regrid_spectral_expand_gain


def make_coupled_expand(
    noise_field: torch.Tensor, gains: "HandoverGains | None" = None, seed: int | None = None
) -> RegridFn:
    """The expansion whose new coefficients come from `noise_field` (`coupled_noise_field`), not from a
    generator: the grid `(H2, W2)` gets `sigma * noise_field[..., :H2, :W2]` outside the old low block.
    `spectral_expand` takes that unit-variance block as `noise=` and multiplies it by sigma itself.

    With `gains` (a `HandoverGains` whose kind is not `none`) the carried low block goes through
    `spectral_expand(gain=)`; its extra noise comes from `seed + 20000 * stage index`. Without, the call is the
    plain coupled expansion."""

    def regrid_spectral_expand_coupled(latents: torch.Tensor, *, dst_grid, sigma_from, stage_index=None, **_unused):
        height, width = int(dst_grid[0]), int(dst_grid[1])
        if height > noise_field.shape[-2] or width > noise_field.shape[-1]:
            raise ValueError(f"grid {height}x{width} is larger than the coupled noise field {tuple(noise_field.shape)}")
        if tuple(noise_field.shape[:-2]) != tuple(latents.shape[:-2]):
            raise ValueError(
                f"the coupled noise field {tuple(noise_field.shape)} does not match the latents {tuple(latents.shape)}"
            )
        extra = _gain_arguments(gains, seed, latents, dst_grid, stage_index, regrid_spectral_expand_coupled.last_gain)
        expanded, aligned = spectral_expand(
            latents, (height, width), float(sigma_from), noise=noise_field[..., :height, :width], **extra
        )
        # What a catch-up after the next forward needs (`make_catchup`): references, nothing is copied.
        regrid_spectral_expand_coupled.last_expand = {
            "x": expanded,
            "sigma": aligned,
            "grid": (height, width),
            "low_hw": (int(latents.shape[-2]), int(latents.shape[-1])),
            "noise": noise_field[..., :height, :width],
        }
        return expanded, aligned

    regrid_spectral_expand_coupled.last_gain = {}
    regrid_spectral_expand_coupled.last_expand = None
    return regrid_spectral_expand_coupled


def make_catchup(expand: RegridFn, strength: float = 1.0, round_bf16: bool = True, band: str = "new") -> RegridFn:
    """The correction that follows the first forward after `expand` (a `make_coupled_expand` or
    `c2s_channel_handover.make_coupled_expand_clean` function) grew the grid: `c2s_spectral.band_catchup` on the
    state that forward left, with the state, the aligned sigma, the carried coefficients and the noise of that
    expansion. It is a re-grid function on one grid (`src_grid == dst_grid`), so the staged loop runs it between
    the two halves of the stage (`split_for_catchup`).

    The carried coefficients are the expansion's `low_hw` rectangle, or its `carried` mask when a hand-over moved
    or cut some (a clean-part gain leaves the noise alone, so the bands `all` and `all_x0` are valid with any
    gain). For a token-lattice hand-over (`domain` "token") the same rule runs in the DCT domain of the token
    features (`c2s_spectral.token_band_catchup`).

    `round_bf16`: the device holds the latents as bfloat16, so the state the forward started from is the
    expansion's output rounded to bfloat16; the velocity is taken against that."""

    def handover_catchup(latents: torch.Tensor, *, src_grid, dst_grid, sigma_from, **_unused):
        info = getattr(expand, "last_expand", None)
        if info is None:
            raise RuntimeError("catch-up without an expansion before it")
        if tuple(src_grid) != tuple(dst_grid) or tuple(dst_grid) != tuple(info["grid"]):
            raise ValueError(
                f"catch-up on grid {tuple(src_grid)} -> {tuple(dst_grid)}, the expansion went to {info['grid']}"
            )
        before = info["x"].to(torch.float32)
        sigma_before = float(torch.tensor(info["sigma"], dtype=torch.float32))  # the value the stage ran at
        if round_bf16:
            before = before.to(torch.bfloat16).to(torch.float32)
        domain = info.get("domain", "dct")
        if domain == "token":
            out = token_band_catchup(
                before, latents, info["src_hw"], sigma_before, float(sigma_from), info["noise"], strength, band
            )
        else:
            out = band_catchup(
                before,
                latents,
                info["low_hw"],
                sigma_before,
                float(sigma_from),
                info["noise"],
                strength,
                band,
                carried=info.get("carried"),
            )
        handover_catchup.last_catchup = {
            "strength": float(strength),
            "band": band,
            "domain": domain,
            "sigma_before": sigma_before,
            "sigma_after": float(sigma_from),
            "low_hw": list(info["low_hw"]),
            "change_rms": float((out.double() - latents.double()).pow(2).mean().sqrt()),
        }
        return out

    handover_catchup.last_catchup = {}
    return handover_catchup


def split_for_catchup(
    stages: Sequence["C2SPlannedStage"], expand: RegridFn, catchup: RegridFn, first_grid: tuple[int, int]
) -> list["C2SPlannedStage"]:
    """`stages` with every stage that is entered through `expand` (and has at least two forwards) cut after its
    first forward: the first forward alone, then the rest with `catchup` as its re-grid (`part="catchup"`).
    `first_grid` is the grid the run starts on (the first stage is entered through `expand` only when a start
    state sits on another grid)."""
    out: list[C2SPlannedStage] = []
    previous = tuple(first_grid)
    for stage in stages:
        entered = stage.regrid is expand and tuple(stage.grid) != previous
        if entered and stage.num_forwards >= 2:
            out.append(
                replace(stage, video_sigmas=stage.video_sigmas[:2].clone(), audio_sigmas=stage.audio_sigmas[:2].clone())
            )
            out.append(
                replace(
                    stage,
                    first_forward=stage.first_forward + 1,
                    video_sigmas=stage.video_sigmas[1:].clone(),
                    audio_sigmas=stage.audio_sigmas[1:].clone(),
                    regrid=catchup,
                    part="catchup",
                    aligned_sigma=None,
                )
            )
        else:
            out.append(stage)
        previous = tuple(stage.grid)
    return out


def coupled_noise_field(full_noise: torch.Tensor) -> torch.Tensor:
    """Orthonormal 2-D DCT per (channel, frame) of the full-grid noise, float64, same shape. Unit white
    noise stays unit white noise, so every block of it is a valid noise draw in the coefficient domain."""
    return dct2(full_noise)


def coupled_initial_noise(noise_field: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Unit white noise on `grid` = the inverse DCT of the field's low `grid` block, float32."""
    height, width = int(grid[0]), int(grid[1])
    if height > noise_field.shape[-2] or width > noise_field.shape[-1]:
        raise ValueError(f"grid {height}x{width} is larger than the coupled noise field {tuple(noise_field.shape)}")
    return idct2(noise_field[..., :height, :width]).to(torch.float32)


# ---------------------------------------------------------------------------------------------- hand-over gains


def load_native_spectra(path: str | Path) -> dict[tuple[int, int], torch.Tensor]:
    """The native radial spectra per latent grid from a JSON file, `{(H, W): power}` (float64, bin i = frequency
    i + 1 cycles per short side, as `c2s_spectral.spatial_power_spectrum` returns them).

    File: `{"grids": {"24x42": {"power": [...]}, "32x56": {...}, ...}}` (other keys are ignored;
    `tests/models/minimax_h3/tools/c2s_native_spectra.py` writes it from final latents of fixed-grid runs)."""
    data = json.loads(Path(path).read_text())
    grids = data.get("grids") if isinstance(data, Mapping) else None
    if not isinstance(grids, Mapping) or not grids:
        raise ValueError(f"{path}: no 'grids' table")
    spectra: dict[tuple[int, int], torch.Tensor] = {}
    for key, entry in grids.items():
        try:
            height, width = (int(v) for v in str(key).lower().split("x"))
            power = torch.as_tensor([float(v) for v in entry["power"]], dtype=torch.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: bad spectrum entry {key!r} ({error})") from None
        if power.numel() != min(height, width) // 2 or not bool((power > 0).all()):
            raise ValueError(
                f"{path}: grid {key} needs {min(height, width) // 2} positive power values, got {power.numel()}"
            )
        spectra[(height, width)] = power
    return spectra


class HandoverGains:
    """The gain array of every grid change of a request (`c2s_spectral.handover_gain`), made once per
    (source grid, target grid) and kept.

    kind     one of `C2S_HANDOVER_GAINS`;
    rho      where the taper starts, as a fraction of the source grid's Nyquist limit;
    spectra  `{(H, W): power}` native spectra (`load_native_spectra`), needed by the `equal` kinds for both
             grids of every change.
    """

    def __init__(
        self, kind: str = "none", rho: float = 0.75, spectra: Mapping[tuple[int, int], torch.Tensor] | None = None
    ) -> None:
        if kind not in C2S_HANDOVER_GAINS:
            raise ValueError(f"handover gain must be one of {C2S_HANDOVER_GAINS}, got {kind!r}")
        if "equal" in kind and not spectra:
            raise ValueError(f"handover gain {kind!r} needs the native spectra")
        self.kind = kind
        self.rho = float(rho)
        self.spectra = dict(spectra or {})
        self._gains: dict[tuple[tuple[int, int], tuple[int, int]], torch.Tensor | None] = {}

    def gain(self, src_grid: tuple[int, int], dst_grid: tuple[int, int]) -> torch.Tensor | None:
        key = (tuple(int(v) for v in src_grid), tuple(int(v) for v in dst_grid))
        if key not in self._gains:
            source = target = None
            if "equal" in self.kind:
                missing = [f"{g[0]}x{g[1]}" for g in key if g not in self.spectra]
                if missing:
                    raise ValueError(
                        f"no native spectrum for grid(s) {missing} (have {sorted(f'{h}x{w}' for h, w in self.spectra)})"
                    )
                source, target = self.spectra[key[0]], self.spectra[key[1]]
            self._gains[key] = handover_gain(
                self.kind, key[0], key[1], rho=self.rho, source_power=source, target_power=target
            )
        return self._gains[key]

    def describe(self, src_grid: tuple[int, int], dst_grid: tuple[int, int]) -> dict:
        """Kind, rho and a few numbers of the gain of one change (for reports)."""
        gain = self.gain(src_grid, dst_grid)
        info: dict = {"gain_kind": self.kind}
        if "taper" in self.kind:
            info["gain_rho"] = self.rho
        if gain is not None:
            height = int(src_grid[0])
            info.update(
                {
                    "gain_min": round(float(gain.min()), 6),
                    "gain_mean": round(float(gain.mean()), 6),
                    "gain_share_below_1": round(float((gain < 1.0).double().mean()), 6),
                    # Along the vertical axis (column 0): DCT rows 0, 1/4, 1/2, 3/4 and the last one of the block.
                    "gain_column0": [
                        round(float(gain[index, 0]), 6)
                        for index in (0, height // 4, height // 2, (3 * height) // 4, height - 1)
                    ],
                }
            )
        return info


REGRID_FUNCTIONS: dict[str, RegridFn] = {
    "identity": regrid_identity,
    "dct_zero_pad": regrid_dct_zero_pad,
    "spectral_expand": regrid_spectral_expand,
}


def register_regrid(name: str, fn: RegridFn) -> None:
    """Make `fn` selectable by name in a stage's `regrid` field (a job file can only carry names)."""
    REGRID_FUNCTIONS[name] = fn


def resolve_regrid(spec: str | RegridFn | None, src_grid: tuple[int, int], dst_grid: tuple[int, int]):
    """The function for one stage change, or None for "pass the rows through untouched".

    No spec: nothing to do when the grid is the same; a real grid change raises (name one, for example
    `spectral_expand`, or pass a callable; mode `c2s` supplies its own)."""
    if callable(spec):
        return spec
    if spec is None:
        if tuple(src_grid) == tuple(dst_grid):
            return None
        raise NotImplementedError(
            f"no re-grid function for the grid change {tuple(src_grid)} -> {tuple(dst_grid)}: give the stage a "
            f"'regrid' (one of {sorted(REGRID_FUNCTIONS)} or a callable)"
        )
    if spec not in REGRID_FUNCTIONS:
        raise ValueError(f"unknown regrid {spec!r}; registered: {sorted(REGRID_FUNCTIONS)}")
    return REGRID_FUNCTIONS[spec]


# ---------------------------------------------------------------------------------------------- the request


def _grid(value, what: str) -> tuple[int, int]:
    try:
        height, width = (int(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a latent [height, width] pair, got {value!r}") from None
    if height < 2 or width < 2 or height % 2 or width % 2:
        raise ValueError(f"{what} must be even and at least 2 on both sides (2x2 patches), got {height}x{width}")
    return height, width


@dataclass(frozen=True)
class C2SStageSpec:
    """One denoise stage of a mode `stages` request: a latent grid and its video sigma list (n forwards = n + 1
    values).

    Give either `sigmas` (explicit, strictly decreasing) or `base_range` = `[first, last]`, inclusive indices
    into the request's own video sigma list (so `[0, 24]` is the first 24 forwards of a 50-point schedule).
    `regrid` says how the latents get onto this grid from the previous stage; it is ignored for stage 0.
    """

    grid: tuple[int, int]
    sigmas: tuple[float, ...] | None = None
    base_range: tuple[int, int] | None = None
    regrid: str | RegridFn | None = None

    @classmethod
    def from_any(cls, value: "C2SStageSpec | Mapping", index: int) -> "C2SStageSpec":
        if isinstance(value, C2SStageSpec):
            return value
        unknown = set(value) - {"grid", "sigmas", "base_range", "regrid"}
        if unknown:
            raise ValueError(f"stage {index}: unknown keys {sorted(unknown)}")
        sigmas = value.get("sigmas")
        base_range = value.get("base_range")
        if (sigmas is None) == (base_range is None):
            raise ValueError(f"stage {index}: give exactly one of 'sigmas' and 'base_range'")
        if sigmas is not None:
            sigmas = tuple(float(s) for s in sigmas)
            if len(sigmas) < 2:
                raise ValueError(f"stage {index}: 'sigmas' needs at least two values (one forward)")
        if base_range is not None:
            first, last = (int(v) for v in base_range)
            if first < 0 or last <= first:
                raise ValueError(f"stage {index}: 'base_range' must be [first, last] with 0 <= first < last")
            base_range = (first, last)
        return cls(
            grid=_grid(value.get("grid"), f"stage {index} grid"),
            sigmas=sigmas,
            base_range=base_range,
            regrid=value.get("regrid"),
        )


def _power_law(value, what: str) -> tuple[float, float] | None:
    """`(A, beta)` from `{"A": .., "beta": ..}` or an `[A, beta]` pair; None stays None."""
    if value is None:
        return None
    try:
        if isinstance(value, Mapping):
            unknown = set(value) - {"A", "beta"}
            if unknown:
                raise ValueError(f"unknown keys {sorted(unknown)}")
            a, beta = float(value["A"]), float(value["beta"])
        else:
            a, beta = (float(v) for v in value)
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"{what} must be {{'A': .., 'beta': ..}} or [A, beta], got {value!r} ({error})") from None
    if not (a > 0.0 and beta > 0.0):
        raise ValueError(f"{what}: A and beta must be positive, got A={a}, beta={beta}")
    return a, beta


def _unit_interval(value, what: str) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not 0.0 < number < 1.0:
        raise ValueError(f"{what} must be in (0, 1) or null, got {value!r}")
    return number


def _token_grids(value) -> tuple[tuple[int, int], ...]:
    if value is None:
        return C2S_DEFAULT_TOKEN_GRIDS
    if isinstance(value, str):
        if value != "continuous":
            raise ValueError(f"'grids' must be a list of token [height, width] pairs or \"continuous\", got {value!r}")
        return C2S_CONTINUOUS_TOKEN_GRIDS
    grids = []
    for entry in value:
        try:
            height, width = (int(v) for v in entry)
        except (TypeError, ValueError):
            raise ValueError(f"'grids' must be a list of token [height, width] pairs, got {value!r}") from None
        if height < 1 or width < 1:
            raise ValueError(f"'grids' entries must be positive, got {entry!r}")
        grids.append((height, width))
    if not grids:
        raise ValueError("'grids' must not be empty")
    return tuple(grids)


_REQUEST_KEYS = {
    "mode",
    "grid",
    "stages",
    "decode",
    "audio_noise",
    "return_latents",
    "dump_dir",
    # mode c2s ("preset" fills the keys of `C2S_PRESETS[preset]` the request leaves out)
    "preset",
    "spatial",
    "delta",
    "grids",
    "noise",
    "eta",
    "temporal",
    "window",
    "apply_windows",
    "max_masks",
    # attention windows, every mode but off ("window" as a [wt, wh, ww] list is "attn_window")
    "attn_window",
    "attn_windows",
    "windows",
    "attn_force_sparse",
    "attn_dense_above",
    # every mode but off: one window for the whole of every full-grid stage (its middle forward's), so a step cache's
    # block-0 change is not moved by the window changing between forwards
    "windows_fixed",
    # every mode but off: the per-chip DRAM budget of the cache of uploaded window masks, in MB (null = the
    # pipeline module's `C2S_MASK_CACHE_BUDGET_BYTES`)
    "mask_cache_mb",
    # mode c2s: how the low band is carried over a grid change; the forwards per grid given by hand
    "handover",
    "stage_forwards",
    # mode c2s: whether the first forward after an expansion runs at the aligned sigma (the paper) or at its
    # scheduled one (a distilled model's own grid time)
    "retime",
    # every mode but off: start from a given state in the middle of the schedule; keep the hand-over states
    "start",
    "dump_states",
    # every mode but off: how a ref2va request's reference blocks ride through the coarse stages (`C2S_REF_POOLS`);
    # whether a pipeline with VSA runs it on the coarse stages too (default: dense there, VSA on the full grid)
    "ref_pool",
    "vsa_coarse",
}
_C2S_ONLY_KEYS = (
    "preset",
    "spatial",
    "delta",
    "grids",
    "noise",
    "eta",
    "temporal",
    "window",
    "apply_windows",
    "max_masks",
    "handover",
    "stage_forwards",
    "retime",
)
_HANDOVER_KEYS = {
    "gain", "rho", "spectra", "catchup", "catchup_band", "channel", "mode", "top_rows", "tables", "restart_sigma", "respace",
}  # fmt: skip
_START_KEYS = {"video", "audio", "forward", "sigma"}
_ATTENTION_KEYS = ("attn_window", "attn_windows", "attn_force_sparse")
_WINDOW_KEYS = {"floor", "temporal_window"}


def _handover_fields(handover: Mapping) -> dict:
    """The `handover` dict with its short form resolved: `{"mode": "clean", "gain": .., "top_rows": .., "tables":
    ..}` becomes `{"channel": {"kind": .., "top": .., "tables": ..}}` (plus `catchup` / `catchup_band` as given).
    A dict without `mode` (or with `"standard"`) comes back without that key and is otherwise untouched."""
    mode = handover.get("mode", "standard")
    if mode not in C2S_HANDOVER_MODES:
        raise ValueError(f"handover mode must be one of {C2S_HANDOVER_MODES}, got {mode!r}")
    if mode == "standard":
        extra = [key for key in ("top_rows", "tables") if handover.get(key) is not None]
        if extra:
            raise ValueError(f"handover {extra} belong to mode 'clean' (or go inside 'channel')")
        return {key: item for key, item in handover.items() if key not in ("mode", "top_rows", "tables")}
    gain = handover.get("gain", "channel_power")
    if gain not in C2S_CLEAN_GAINS:
        raise ValueError(f"handover mode 'clean' takes gain from {sorted(C2S_CLEAN_GAINS)}, got {gain!r}")
    refused = [key for key in ("rho", "spectra") if handover.get(key) is not None]
    if refused:
        raise ValueError(f"handover mode 'clean' takes no {refused} (they belong to the gains of mode 'standard')")
    channel = handover.get("channel") or {}
    if not isinstance(channel, Mapping):
        raise ValueError(f"handover 'channel' next to mode 'clean' must be a dict, got {channel!r}")
    channel = dict(channel)
    for key, item in (
        ("kind", C2S_CLEAN_GAINS[gain]),
        ("top", handover.get("top_rows")),
        ("tables", handover.get("tables")),
    ):
        if item is None:
            continue
        if channel.get(key, item) != item:
            raise ValueError(
                f"handover mode 'clean': {key!r} is given twice and differs ({channel[key]!r} and {item!r})"
            )
        channel[key] = item
    out = {key: handover[key] for key in ("catchup", "catchup_band", "restart_sigma", "respace") if key in handover}
    out["channel"] = channel
    return out


def _attn_window(value, what: str) -> tuple[int, int, int]:
    """`(wt, wh, ww)` in tokens from a three-number list."""
    try:
        window = tuple(int(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be [wt, wh, ww] in tokens, got {value!r}") from None
    if len(window) != 3 or min(window) < 1:
        raise ValueError(f"{what} must be [wt, wh, ww] with positive numbers, got {value!r}")
    return window


def _dense_above_by_grid(value: Mapping) -> tuple[tuple[tuple[int, int], float], ...]:
    """`attn_dense_above` as a dict: `{"<h_tok>x<w_tok>": kept fraction in (0, 1]}` -> sorted pairs."""
    entries: dict[tuple[int, int], float] = {}
    for key, fraction in value.items():
        try:
            height, width = (int(v) for v in str(key).lower().split("x"))
            fraction = float(fraction)
        except (TypeError, ValueError):
            raise ValueError(
                f"'attn_dense_above' as a dict maps a token grid \"<h>x<w>\" to a kept fraction, got {key!r}: {fraction!r}"
            ) from None
        if height < 1 or width < 1 or not 0.0 < fraction <= 1.0:
            raise ValueError(f"'attn_dense_above': grid {key!r} needs a kept fraction in (0, 1], got {fraction}")
        entries[(height, width)] = fraction
    if not entries:
        raise ValueError("'attn_dense_above' as a dict must list at least one token grid")
    return tuple(sorted(entries.items()))


@dataclass(frozen=True)
class C2SStart:
    """A state to start from instead of the noise draw, so a request can enter its schedule in the middle.

    `forward` = index of the first forward that runs (0 = the whole request). The state is what the staged loop
    holds right before that forward: normalised video latents `(1, C, T, H, W)` at the request's scheduled
    video sigma of that forward (`sigma`, checked against the schedule), on the grid of the forward before it.
    So when `forward` is the first forward of a stage, the state is on the PREVIOUS stage's grid and the
    request's own re-grid into the stage runs first; inside a stage it is on that stage's grid.

    `video` / `audio` are .npy files: video `(1, C, T, H, W)`, audio `(2, C, T_audio)` at the request's audio
    sigma of the same forward (the layout of the pipeline's latent dumps). A start after forward 0 needs the
    audio state; at forward 0 the audio may be left out (the baseline's audio noise is used).
    """

    video: str
    forward: int
    sigma: float
    audio: str | None = None

    @classmethod
    def from_any(cls, value: "C2SStart | Mapping") -> "C2SStart":
        if isinstance(value, C2SStart):
            return value
        if not isinstance(value, Mapping) or set(value) - _START_KEYS:
            raise ValueError(f"'start' must be a dict with keys from {sorted(_START_KEYS)}, got {value!r}")
        if value.get("video") is None or value.get("sigma") is None:
            raise ValueError("'start' needs 'video' (a .npy file) and 'sigma' (the sigma the state is at)")
        forward = int(value.get("forward", 0))
        sigma = float(value["sigma"])
        if forward < 0:
            raise ValueError(f"'start' forward must be 0 or more, got {forward}")
        if not 0.0 < sigma <= 1.0:
            raise ValueError(f"'start' sigma must be in (0, 1], got {sigma}")
        audio = value.get("audio")
        if audio is None and forward > 0:
            raise ValueError("a 'start' after forward 0 needs the 'audio' state of that forward too")
        return cls(video=str(value["video"]), forward=forward, sigma=sigma, audio=None if audio is None else str(audio))


@dataclass(frozen=True)
class C2SRequest:
    """What `MiniMaxH3C2SPipeline.__call__` takes as `c2s=` (a dict with these keys works too).

    mode `off`: the base pipeline. `fixed_grid`: the whole request at `grid`. `stages`: the `stages` list.
    mode `c2s`: the progressive-resolution plan of `c2s_schedule.build_plan`:

    - `preset`: a named setting, `"h3"` or `"paper-wan"` (`C2S_PRESETS`): it fills every key it holds that the request
      leaves out (a given key wins, null included; `window` merges key by key). Without a preset the request must
      give `spatial` (only a plan by hand, `stage_forwards`, needs neither);
    - `spatial` = `{"A": .., "beta": ..}`: power law of the latents' spatial spectrum;
    - `delta`: the coarse schedule's tolerance; None = one full-grid stage (the base request);
    - `grids`: allowed TOKEN grids `[h_tok, w_tok]` (latent grid = 2x), the full grid is always allowed; the default
      is the 16:9 ladder `C2S_DEFAULT_TOKEN_GRIDS`, so a request on another canvas gives its own list;
    - `noise`: `coupled` (default) or `fresh`, see `C2S_NOISE`; the audio noise is always the baseline's;
    - `eta`, `temporal` (`{"A", "beta"}`), `window` (`{"floor": [wt, wh, ww], "temporal_window": bool}`): the
      sparse schedule's settings. With `eta` every forward attends through the plan's window
      (`apply_windows=False` plans and reports them and keeps attention dense); `max_masks` rounds the planned
      windows of each stage up until at most that many different ones remain (each is a mask on the device).

    Attention windows by hand, every mode but `off` (windows are `[wt, wh, ww]` in tokens of the forward's own
    grid; the prefix rows, text and audio, stay dense both ways):

    - `attn_window` (or `window` given as a list): one window for every forward of the request;
    - `attn_windows` (or `windows`): one entry per forward, None = dense;
    - `attn_force_sparse`: a window that covers the whole grid also runs through the sparse op (everything
      kept: the numerics and timing reference of that op); without it such a forward is dense.
    - `attn_dense_above`: a kept fraction in (0, 1]; a forward whose window mask would keep more than this runs
      dense (the sparse op is slower than the dense one when it keeps most blocks). None = never. It also
      applies to the plan's windows. Given as a dict it is one fraction per TOKEN grid, `{"24x42": 0.75, "20x35":
      0.6}` (where the sparse op meets the dense one depends on the rows per chip); a forward on a grid that the
      dict does not list runs dense, and no mask is built for it.
    - `windows_fixed`: every forward of a full-grid stage attends through one window, the stage's middle
      forward's (the plan's or the request's window at that forward; dense when that one is), so a step cache's
      block-0 change is not moved by the window changing between forwards. The coarse stages keep their windows.
    - `mask_cache_mb`: the per-chip DRAM budget of the cache of uploaded window masks, in MB (a number above 0);
      null = the pipeline module's `C2S_MASK_CACHE_BUDGET_BYTES` (960 MB). The cache holds as many masks of the
      pipeline's mask size as the budget fits (at most `C2S_MAX_CACHED_MASKS`, at least 1); a request whose budget
      gives another count than the cache was made with frees the resident masks and makes the cache anew.

    Mode `c2s` also takes `handover` = `{"gain": "none" | "equal" | "taper" | "equal+taper", "rho": 0.75,
    "spectra": "<json file>"}`: how the carried low band is treated when the grid grows (`C2S_HANDOVER_GAINS`;
    `spectra` = the native spectra file the `equal` kinds read). `handover["channel"]`, or the short form
    `{"mode": "clean", "gain": "channel_power" | "slope" | "token" | .., "top_rows": "keep" | "drop" | "move",
    "tables": "<npz>"}`, is the clean-part hand-over of `c2s_channel_handover` (coupled noise only).
    `catchup` (0 = off, 1 = full; coupled noise only) puts the coefficients an expansion filled with noise on the
    sampler's path after the first forward on the new grid (`c2s_spectral.band_catchup`; the stage is cut after
    that forward); `catchup_band` `"all"` / `"all_x0"` rebuilds the carried coefficients too (gain `none` only).
    `"grids": "continuous"` = token rows 12..24.
    `stage_forwards` = `[n1, n2, ..]` puts the plan in by hand instead of `delta`: that many forwards on each
    listed grid in order and then on the full grid (one number per listed grid plus one; 0 skips a grid). The
    expansions and the aligned sigmas are the plan's as usual.
    `retime` (default True, the paper): the first forward after an expansion runs at the aligned sigma. False: it
    runs at its scheduled sigma, so a distilled model with a fixed grid is only asked for its own grid times (the
    latents are then a little noisier than the model is told). Goes with gain `none` or a plain gain only.

    Every mode but `off`: `start` (`C2SStart`: a state file and its sigma instead of the noise draw; the request
    then begins at `start.forward`) and `dump_states` (keep the latents right before and right after every
    stage change, and the first state, on the output).

    Every mode but `off`, for a request with references (ref2va, mode `c2s`): `ref_pool` = `"stage"` (default:
    every reference image and video pooled to the stage grid; `C2SReferenceBlocks`) or `"none"` (their own grid at
    every stage). `vsa_coarse` (default false): on a pipeline built with VSA, run it on the coarse stages too.

    `return_latents` puts the final normalised latents on the output; `dump_dir` also writes them as .npy.
    """

    mode: str = "off"
    grid: tuple[int, int] | None = None
    stages: tuple[C2SStageSpec, ...] = ()
    decode: str = "auto"
    audio_noise: str = "baseline"
    return_latents: bool = False
    dump_dir: str | None = None
    # The preset the request named (its keys are filled in below; None = every setting given by hand).
    preset: str | None = None
    spatial: tuple[float, float] | None = None
    delta: float | None = None
    grids: tuple[tuple[int, int], ...] = C2S_DEFAULT_TOKEN_GRIDS
    noise: str = "coupled"
    eta: float | None = None
    temporal: tuple[float, float] | None = None
    window_floor: tuple[int, int, int] | None = None
    temporal_window: bool = True
    apply_windows: bool = True
    max_masks: int | None = None
    attn_window: tuple[int, int, int] | None = None
    attn_windows: tuple[tuple[int, int, int] | None, ...] | None = None
    attn_force_sparse: bool = False
    attn_dense_above: float | None = None
    # `attn_dense_above` given per token grid: ((h_tok, w_tok), fraction) pairs, sorted. None = the one number above.
    attn_dense_above_by_grid: tuple[tuple[tuple[int, int], float], ...] | None = None
    windows_fixed: bool = False
    # `mask_cache_mb` as given (int or float MB per chip); None = the pipeline module's constant.
    mask_cache_mb: int | float | None = None
    handover_gain: str = "none"
    handover_rho: float = 0.75
    handover_spectra: str | None = None
    handover_catchup: float = 0.0
    handover_catchup_band: str = "new"
    # `handover["channel"]`: the clean-part hand-over (`c2s_channel_handover.ChannelHandoverSpec`), None = not used.
    handover_channel: ChannelHandoverSpec | None = None
    # `handover["restart_sigma"]`: a grid change restarts the larger grid at this sigma when it is above the aligned
    # one (same clean estimate); `handover["respace"]`: equal steps of the unshifted time over the stage. Plans by hand.
    handover_restart_sigma: float | None = None
    handover_respace: bool = True
    stage_forwards: tuple[int, ...] | None = None
    retime: bool = True
    start: C2SStart | None = None
    dump_states: bool = False
    ref_pool: str = "stage"
    vsa_coarse: bool = False

    @classmethod
    def from_any(cls, value: "C2SRequest | Mapping | None") -> "C2SRequest":
        if value is None:
            return cls()
        if isinstance(value, C2SRequest):
            return value
        unknown = set(value) - _REQUEST_KEYS
        if unknown:
            raise ValueError(f"unknown c2s keys {sorted(unknown)}")
        mode = value.get("mode", "off")
        if mode not in C2S_MODES:
            raise ValueError(f"c2s mode must be one of {C2S_MODES}, got {mode!r}")
        preset = value.get("preset")
        if preset is not None and mode == "c2s":  # another mode refuses the key below
            value = apply_c2s_preset(value)
        decode = value.get("decode", "auto")
        if decode is True:
            decode = "auto"
        elif decode is False or decode is None:
            decode = "none"
        if decode not in C2S_DECODES:
            raise ValueError(f"c2s decode must be one of {C2S_DECODES}, got {decode!r}")
        audio_noise = value.get("audio_noise", "baseline")
        if audio_noise not in C2S_AUDIO_NOISE:
            raise ValueError(f"c2s audio_noise must be one of {C2S_AUDIO_NOISE}, got {audio_noise!r}")
        grid = value.get("grid")
        stages = value.get("stages") or ()
        # "window" has two forms: a dict = the sparse schedule's settings (mode c2s), a list = `attn_window`.
        window_settings = value.get("window")
        attn_window = value.get("attn_window")
        if window_settings is not None and not isinstance(window_settings, Mapping):
            if attn_window is not None:
                raise ValueError("give the attention window once: 'attn_window', or 'window' as a list")
            attn_window, window_settings = window_settings, None
        attn_windows = value.get("attn_windows")
        if value.get("windows") is not None:
            if attn_windows is not None:
                raise ValueError("give the per-forward windows once: 'attn_windows' or 'windows'")
            attn_windows = value.get("windows")
        attn_force_sparse = bool(value.get("attn_force_sparse", False))
        attn_dense_above = value.get("attn_dense_above")
        attn_dense_above_by_grid = None
        if attn_dense_above is not None:
            if isinstance(attn_dense_above, Mapping):
                attn_dense_above_by_grid = _dense_above_by_grid(attn_dense_above)
                attn_dense_above = None
            else:
                attn_dense_above = float(attn_dense_above)
                if not 0.0 < attn_dense_above <= 1.0:
                    raise ValueError(
                        f"'attn_dense_above' must be a kept fraction in (0, 1] or null, got {attn_dense_above}"
                    )
            if mode == "off":
                raise ValueError("c2s mode 'off' is the base pipeline: it takes no 'attn_dense_above'")
            if attn_force_sparse:
                raise ValueError("'attn_force_sparse' and 'attn_dense_above' contradict each other")
        if mode != "c2s":
            given = [key for key in _C2S_ONLY_KEYS if key != "window" and value.get(key) is not None]
            if window_settings is not None:
                given.append("window (as a dict)")
            if given:
                raise ValueError(f"c2s mode {mode!r} takes no {given} (they belong to mode 'c2s')")
        if mode == "off" and (attn_window is not None or attn_windows is not None or attn_force_sparse):
            raise ValueError("c2s mode 'off' is the base pipeline: it takes no attention window")
        windows_fixed = value.get("windows_fixed", False)
        if not isinstance(windows_fixed, bool):
            raise ValueError(f"'windows_fixed' must be true or false, got {windows_fixed!r}")
        if mode == "off" and windows_fixed:
            raise ValueError("c2s mode 'off' is the base pipeline: it takes no 'windows_fixed'")
        mask_cache_mb = value.get("mask_cache_mb")
        if mask_cache_mb is not None:
            if (
                isinstance(mask_cache_mb, bool)
                or not isinstance(mask_cache_mb, (int, float))
                or not math.isfinite(mask_cache_mb)
                or mask_cache_mb <= 0
            ):
                raise ValueError(
                    f"'mask_cache_mb' must be a number of MB per chip above 0 or null, got {mask_cache_mb!r}"
                )
            if mode == "off":
                raise ValueError("c2s mode 'off' is the base pipeline: it takes no 'mask_cache_mb'")
        if attn_window is not None and attn_windows is not None:
            raise ValueError("give 'attn_window' (every forward) or 'attn_windows' (one per forward), not both")
        if attn_window is not None:
            attn_window = _attn_window(attn_window, "attn_window")
        if attn_windows is not None:
            try:
                entries = list(attn_windows)
            except TypeError:
                raise ValueError(
                    f"'attn_windows' must be a list with one entry per forward, got {attn_windows!r}"
                ) from None
            if not entries:
                raise ValueError("'attn_windows' must not be empty")
            attn_windows = tuple(
                None if entry is None else _attn_window(entry, f"attn_windows[{index}]")
                for index, entry in enumerate(entries)
            )
        start = value.get("start")
        dump_states = bool(value.get("dump_states", False))
        if mode == "off" and (start is not None or dump_states):
            raise ValueError("c2s mode 'off' is the base pipeline: it takes no 'start' and no 'dump_states'")
        if start is not None:
            start = C2SStart.from_any(start)
        ref_pool = value.get("ref_pool")
        vsa_coarse = value.get("vsa_coarse")
        if mode == "off" and (ref_pool is not None or vsa_coarse is not None):
            raise ValueError("c2s mode 'off' is the base pipeline: it takes no 'ref_pool' and no 'vsa_coarse'")
        ref_pool = "stage" if ref_pool is None else ref_pool
        if ref_pool not in C2S_REF_POOLS:
            raise ValueError(f"'ref_pool' must be one of {C2S_REF_POOLS}, got {ref_pool!r}")
        vsa_coarse = False if vsa_coarse is None else vsa_coarse
        if not isinstance(vsa_coarse, bool):
            raise ValueError(f"'vsa_coarse' must be true or false, got {vsa_coarse!r}")
        attention = {
            "attn_window": attn_window,
            "attn_windows": attn_windows,
            "attn_force_sparse": attn_force_sparse,
            "attn_dense_above": attn_dense_above,
            "attn_dense_above_by_grid": attn_dense_above_by_grid,
            "windows_fixed": windows_fixed,
            "mask_cache_mb": mask_cache_mb,
            "start": start,
            "dump_states": dump_states,
            "ref_pool": ref_pool,
            "vsa_coarse": vsa_coarse,
        }
        extra: dict = {}
        if mode == "off":
            if grid is not None or stages:
                raise ValueError("c2s mode 'off' takes no 'grid' and no 'stages'")
            if decode != "auto":
                raise ValueError("c2s mode 'off' always decodes; leave 'decode' out")
        elif mode == "fixed_grid":
            if grid is None or stages:
                raise ValueError("c2s mode 'fixed_grid' needs 'grid' and takes no 'stages'")
            grid = _grid(grid, "grid")
        elif mode == "stages":
            if grid is not None or not stages:
                raise ValueError("c2s mode 'stages' needs a non-empty 'stages' list and takes no 'grid'")
            stages = tuple(C2SStageSpec.from_any(stage, index) for index, stage in enumerate(stages))
        else:
            if grid is not None or stages:
                raise ValueError("c2s mode 'c2s' takes no 'grid' and no 'stages' (the plan makes them)")
            if audio_noise != "baseline":
                raise ValueError("c2s mode 'c2s' always uses the baseline's audio noise")
            noise = value.get("noise", "coupled")
            if noise not in C2S_NOISE:
                raise ValueError(f"c2s noise must be one of {C2S_NOISE}, got {noise!r}")
            spatial = _power_law(value.get("spatial"), "spatial")
            if spatial is None and value.get("stage_forwards") is None:  # a plan by hand evaluates no law
                raise ValueError(
                    "c2s mode 'c2s' needs a 'preset' ('h3' or 'paper-wan', see C2S_PRESETS) or 'spatial' (A, beta); "
                    "only a plan by hand ('stage_forwards') needs neither"
                )
            delta = _unit_interval(value.get("delta"), "delta")
            eta = _unit_interval(value.get("eta"), "eta")
            window = window_settings or {}
            if not isinstance(window, Mapping) or set(window) - _WINDOW_KEYS:
                raise ValueError(f"'window' must be a dict with keys from {sorted(_WINDOW_KEYS)}, got {window!r}")
            floor = window.get("floor")
            if floor is not None:
                floor = tuple(int(v) for v in floor)
                if len(floor) != 3 or min(floor) < 1:
                    raise ValueError(f"window floor must be [wt, wh, ww] with positive numbers, got {floor!r}")
            if eta is not None and (attn_window is not None or attn_windows is not None):
                raise ValueError(
                    "the attention windows come from 'eta' (the plan) or from 'attn_window' / 'attn_windows', not both"
                )
            max_masks = value.get("max_masks")
            if max_masks is not None:
                max_masks = int(max_masks)
                if max_masks < 1:
                    raise ValueError(f"'max_masks' must be at least 1 or null, got {max_masks}")
            handover = value.get("handover") or {}
            if not isinstance(handover, Mapping) or set(handover) - _HANDOVER_KEYS:
                raise ValueError(f"'handover' must be a dict with keys from {sorted(_HANDOVER_KEYS)}, got {handover!r}")
            handover = _handover_fields(handover)
            handover_gain = handover.get("gain", "none")
            if handover_gain not in C2S_HANDOVER_GAINS:
                raise ValueError(f"handover gain must be one of {C2S_HANDOVER_GAINS}, got {handover_gain!r}")
            handover_rho = float(handover.get("rho", 0.75))
            if not 0.0 < handover_rho <= 1.0:
                raise ValueError(f"handover rho must be in (0, 1], got {handover_rho}")
            handover_spectra = handover.get("spectra")
            if "equal" in handover_gain and handover_spectra is None:
                raise ValueError(f"handover gain {handover_gain!r} needs 'spectra' (the native spectra file)")
            handover_catchup = handover.get("catchup")
            handover_catchup = 0.0 if handover_catchup is None or handover_catchup is False else float(handover_catchup)
            if not 0.0 <= handover_catchup <= 1.0:
                raise ValueError(f"handover catchup must be in [0, 1], got {handover_catchup}")
            if handover_catchup > 0.0 and noise != "coupled":
                raise ValueError(
                    "handover catchup needs noise 'coupled' (the noise of the new coefficients must be known)"
                )
            handover_catchup_band = handover.get("catchup_band", "new")
            if handover_catchup_band not in ("new", "all", "all_x0"):
                raise ValueError(
                    f"handover catchup_band must be 'new', 'all' or 'all_x0', got {handover_catchup_band!r}"
                )
            handover_channel = ChannelHandoverSpec.from_any(handover.get("channel"))
            if handover_channel is not None:
                if noise != "coupled":
                    raise ValueError(
                        "handover 'channel' needs noise 'coupled' (the clean part is the state minus the known noise)"
                    )
                if handover_gain != "none":
                    raise ValueError("handover 'channel' goes with gain 'none' (its own gain acts on the clean part)")
            if handover_catchup > 0.0 and handover_catchup_band != "new" and handover_gain != "none":
                raise ValueError(
                    "handover catchup_band 'all' / 'all_x0' needs gain 'none' (the carried noise must be the coupled field)"
                )
            stage_forwards = value.get("stage_forwards")
            if stage_forwards is not None:
                try:
                    stage_forwards = tuple(int(v) for v in stage_forwards)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"'stage_forwards' must be a list of forward counts, got {stage_forwards!r}"
                    ) from None
                if delta is not None or eta is not None:
                    raise ValueError("'stage_forwards' is the plan by hand: it goes with neither 'delta' nor 'eta'")
                if not stage_forwards or min(stage_forwards) < 0 or stage_forwards[-1] < 1:
                    raise ValueError(
                        f"'stage_forwards' needs counts of 0 or more and at least one forward on the full grid, got {stage_forwards!r}"
                    )
            handover_restart = handover.get("restart_sigma")
            handover_respace = bool(handover.get("respace", True))
            if handover_restart is not None:
                handover_restart = float(handover_restart)
                if not 0.0 < handover_restart < 1.0:
                    raise ValueError(f"handover restart_sigma must be in (0, 1), got {handover_restart}")
                if noise != "coupled":
                    raise ValueError(
                        "handover 'restart_sigma' needs noise 'coupled' (the clean part is the state minus the known noise)"
                    )
                if handover_gain != "none":
                    raise ValueError("handover 'restart_sigma' goes with gain 'none' (it acts on the clean part)")
                if stage_forwards is None:
                    raise ValueError("handover 'restart_sigma' goes with a plan by hand ('stage_forwards')")
                if handover_channel is None:
                    handover_channel = ChannelHandoverSpec.from_any({"kind": "none"})
            elif "respace" in handover:
                raise ValueError("handover 'respace' belongs to 'restart_sigma'")
            retime = value.get("retime", True)
            if retime is None:
                retime = True
            if not isinstance(retime, bool):
                raise ValueError(f"'retime' must be true or false, got {retime!r}")
            if not retime and (handover_catchup > 0.0 or handover_channel is not None or handover_restart is not None):
                raise ValueError(
                    "'retime' false goes with the plain expansion only: no handover catchup, channel or restart_sigma "
                    "(they put the model at the sigma the expansion leaves the latents at)"
                )
            extra = {
                "preset": None if preset is None else str(preset),
                "retime": retime,
                "stage_forwards": stage_forwards,
                "handover_restart_sigma": handover_restart,
                "handover_respace": handover_respace,
                "handover_gain": handover_gain,
                "handover_rho": handover_rho,
                "handover_spectra": None if handover_spectra is None else str(handover_spectra),
                "handover_catchup": handover_catchup,
                "handover_catchup_band": handover_catchup_band,
                "handover_channel": handover_channel,
                "spatial": spatial,
                "delta": delta,
                "grids": _token_grids(value.get("grids")),
                "noise": noise,
                "eta": eta,
                "temporal": _power_law(value.get("temporal"), "temporal"),
                "window_floor": floor,
                "temporal_window": bool(window.get("temporal_window", True)),
                "apply_windows": bool(value.get("apply_windows", True)),
                "max_masks": max_masks,
            }
        dump_dir = value.get("dump_dir")
        return cls(
            mode=mode,
            grid=grid,
            stages=tuple(stages),
            decode=decode,
            audio_noise=audio_noise,
            return_latents=bool(value.get("return_latents", False)),
            dump_dir=None if dump_dir is None else str(dump_dir),
            **attention,
            **extra,
        )

    @property
    def first_grid(self) -> tuple[int, int] | None:
        """The grid the request starts on (None: mode `off` = the full grid; mode `c2s` = ask its plan)."""
        if self.mode == "fixed_grid":
            return self.grid
        if self.mode == "stages":
            return self.stages[0].grid
        return None

    def c2s_settings(self) -> dict:
        """The mode `c2s` settings as plain JSON types (for reports)."""
        return {
            # only when the request named one, so a request given by hand reports what it reported before
            **({} if self.preset is None else {"preset": self.preset}),
            "spatial": None if self.spatial is None else {"A": self.spatial[0], "beta": self.spatial[1]},
            "delta": self.delta,
            "grids": [list(g) for g in self.grids],
            "noise": self.noise,
            "eta": self.eta,
            "temporal": None if self.temporal is None else {"A": self.temporal[0], "beta": self.temporal[1]},
            "window": {
                "floor": None if self.window_floor is None else list(self.window_floor),
                "temporal_window": self.temporal_window,
            },
            "apply_windows": self.apply_windows,
            "max_masks": self.max_masks,
            # only when the request gave one, so a request without it reports what it reported before
            **({} if self.mask_cache_mb is None else {"mask_cache_mb": self.mask_cache_mb}),
            "attention": self.attention_source,
            "handover": {
                "gain": self.handover_gain,
                "rho": self.handover_rho,
                "spectra": self.handover_spectra,
                "catchup": self.handover_catchup,
                "catchup_band": self.handover_catchup_band,
                # only when the request has one, so a request without it reports what it reported before
                **({} if self.handover_channel is None else {"channel": self.handover_channel.to_dict()}),
                **(
                    {}
                    if self.handover_restart_sigma is None
                    else {"restart_sigma": self.handover_restart_sigma, "respace": self.handover_respace}
                ),
            },
            "stage_forwards": None if self.stage_forwards is None else list(self.stage_forwards),
            "retime": self.retime,
        }

    def start_settings(self) -> dict | None:
        """The `start` field as plain JSON types (for reports), None without one."""
        if self.start is None:
            return None
        return {
            "video": self.start.video,
            "audio": self.start.audio,
            "forward": self.start.forward,
            "sigma": self.start.sigma,
        }

    def handover_gains(self) -> "HandoverGains | None":
        """The request's `HandoverGains` (the spectra file is read here), None for the plain expansion."""
        if self.handover_gain == "none":
            return None
        spectra = load_native_spectra(self.handover_spectra) if self.handover_spectra is not None else None
        return HandoverGains(self.handover_gain, self.handover_rho, spectra)

    def dense_above_for(self, tokens_hw: Sequence[int]) -> float | None:
        """The kept fraction above which a forward on the token grid `(h_tok, w_tok)` runs dense; None = no such
        limit on that grid (with limits per grid, `dense_grid` says whether the grid is left dense altogether)."""
        if self.attn_dense_above_by_grid is not None:
            return dict(self.attn_dense_above_by_grid).get((int(tokens_hw[0]), int(tokens_hw[1])))
        return self.attn_dense_above

    def dense_grid(self, tokens_hw: Sequence[int]) -> bool:
        """Whether every forward on the token grid runs dense: the request gives its limits per grid and does not
        list this one."""
        return self.attn_dense_above_by_grid is not None and self.dense_above_for(tokens_hw) is None

    @property
    def dense_above_setting(self):
        """`attn_dense_above` as the request gave it, in plain JSON types (for reports)."""
        if self.attn_dense_above_by_grid is not None:
            return {f"{grid[0]}x{grid[1]}": fraction for grid, fraction in self.attn_dense_above_by_grid}
        return self.attn_dense_above

    @property
    def attention_source(self) -> str:
        """Where the attention windows of the request come from, in words (for reports)."""
        if self.attn_window is not None:
            return f"window {list(self.attn_window)} on every forward"
        if self.attn_windows is not None:
            return "one window per forward from the request"
        if self.mode == "c2s" and self.eta is not None:
            return (
                "the plan's windows (eta)"
                if self.apply_windows
                else "dense (the plan's windows are reported, not applied)"
            )
        return "dense"

    @property
    def wants_windows(self) -> bool:
        """Whether any forward of the request may attend through a window mask."""
        if self.attn_window is not None or self.attn_windows is not None:
            return True
        return self.mode == "c2s" and self.eta is not None and self.apply_windows


# ---------------------------------------------------------------------------------------------- the stage plan


@dataclass
class C2SPlannedStage:
    index: int
    grid: tuple[int, int]
    first_forward: int  # index of the stage's first forward in the whole request
    video_sigmas: torch.Tensor  # float32, forwards + 1
    audio_sigmas: torch.Tensor  # float32, forwards + 1: the request's audio list at the same forward indices
    regrid: str | RegridFn | None = None
    part: str = ""  # "catchup": the rest of a stage after its first forward (`split_for_catchup`)
    # Without re-timing: the sigma the re-grid into this stage leaves the latents at (the model is told
    # `video_sigmas[0]`). None: a re-grid's returned sigma must be `video_sigmas[0]`.
    aligned_sigma: float | None = None

    @property
    def num_forwards(self) -> int:
        return int(self.video_sigmas.numel()) - 1

    @property
    def retimed(self) -> bool:
        """Whether the first forward runs at the sigma the expansion left the latents at (True without one)."""
        return self.aligned_sigma is None


def _as_sigmas(values, what: str) -> torch.Tensor:
    sigmas = torch.as_tensor(values, dtype=torch.float32).flatten().cpu().clone()
    if sigmas.numel() < 2 or not bool((sigmas[1:] < sigmas[:-1]).all()):
        raise ValueError(f"{what}: sigmas must hold at least two strictly decreasing values, got {sigmas.tolist()}")
    if float(sigmas[0]) > 1.0 or float(sigmas[-1]) < 0.0:
        raise ValueError(f"{what}: sigmas must stay inside [0, 1], got {float(sigmas[0])} .. {float(sigmas[-1])}")
    return sigmas


def plan_stages(
    request: C2SRequest,
    base_video_sigmas: torch.Tensor,
    base_audio_sigmas: torch.Tensor,
) -> list[C2SPlannedStage]:
    """The stages of a `fixed_grid` or `stages` request against the request's own (base) schedules.

    Video sigmas come from the stage. Audio is never re-timed: stage k gets the base audio sigmas at the
    forward indices it covers, so the stages together must make exactly the base number of forwards.
    """
    base_video = torch.as_tensor(base_video_sigmas, dtype=torch.float32).flatten().cpu()
    base_audio = torch.as_tensor(base_audio_sigmas, dtype=torch.float32).flatten().cpu()
    total = int(base_audio.numel()) - 1
    if request.mode == "fixed_grid":
        return [C2SPlannedStage(0, request.grid, 0, base_video.clone(), base_audio.clone())]
    if request.mode != "stages":
        raise ValueError(f"mode {request.mode!r} has no stage plan")
    planned: list[C2SPlannedStage] = []
    forward = 0
    for index, stage in enumerate(request.stages):
        if stage.base_range is not None:
            first, last = stage.base_range
            if last >= base_video.numel():
                raise ValueError(
                    f"stage {index}: base_range {list(stage.base_range)} reaches past the request's "
                    f"{base_video.numel()} video sigma points"
                )
            video = base_video[first : last + 1].clone()
        else:
            video = _as_sigmas(stage.sigmas, f"stage {index}")
        forwards = int(video.numel()) - 1
        if forward + forwards > total:
            raise ValueError(
                f"stage {index} ends at forward {forward + forwards}, but the request has {total} forwards "
                f"(the audio schedule is not re-timed)"
            )
        audio = base_audio[forward : forward + forwards + 1].clone()
        planned.append(C2SPlannedStage(index, stage.grid, forward, video, audio, stage.regrid))
        forward += forwards
    if forward != total:
        raise ValueError(f"the stages make {forward} forwards, the request has {total}; they must be equal")
    return planned


def request_stage_shape(
    request: "C2SRequest", plan: C2SPlan | None, forwards: int, patch_hw: tuple[int, int] = (2, 2)
) -> tuple[list[tuple[int, int]], list[int]]:
    """`(latent grids, forward counts)` of the request's stages, known before any schedule tensor exists:
    from the plan (mode `c2s`), the stage list (mode `stages`) or the one grid and `forwards` (`fixed_grid`)."""
    if request.mode == "c2s":
        if plan is None:
            raise ValueError("mode 'c2s' needs its plan")
        return (
            [(stage.grid[1] * patch_hw[0], stage.grid[2] * patch_hw[1]) for stage in plan.stages],
            [stage.count for stage in plan.stages],
        )
    if request.mode == "stages":
        return (
            [stage.grid for stage in request.stages],
            [
                (stage.base_range[1] - stage.base_range[0]) if stage.base_range is not None else len(stage.sigmas) - 1
                for stage in request.stages
            ],
        )
    if request.mode == "fixed_grid":
        return [request.grid], [int(forwards)]
    raise ValueError(f"mode {request.mode!r} has no stages")


def start_state_grid(grids: Sequence[tuple[int, int]], counts: Sequence[int], forward: int) -> tuple[int, int]:
    """The grid a `start` state for `forward` is on, from the stages' grids and forward counts: the stage's own
    grid, or the previous stage's when `forward` is the first forward of a later stage (see `C2SStart`)."""
    first = 0
    for position, (grid, count) in enumerate(zip(grids, counts)):
        if first <= forward < first + count:
            if forward == first and position > 0:
                return tuple(grids[position - 1])
            return tuple(grid)
        first += count
    raise ValueError(f"'start' forward {forward} is outside the request's {first} forwards")


def enter_stages_at(
    stages: Sequence[C2SPlannedStage], forward: int
) -> tuple[list[C2SPlannedStage], tuple[int, int], float]:
    """The stages that still run when the request starts at `forward`, the grid the start state is on and the
    video sigma it is at.

    Whole stages before `forward` are dropped. If `forward` is the first forward of a stage, that stage runs as
    planned (its re-grid from the previous stage's grid included; the state is at the sigma the previous stage
    ends on). Otherwise the stage that holds `forward` is cut: it keeps its sigma lists from that forward on and
    needs no re-grid."""
    total = sum(stage.num_forwards for stage in stages)
    if not 0 <= forward < total:
        raise ValueError(f"'start' forward {forward} is outside the request's {total} forwards")
    for position, stage in enumerate(stages):
        local = forward - stage.first_forward
        if 0 <= local < stage.num_forwards:
            break
    if local == 0:
        if position == 0:
            return list(stages), tuple(stage.grid), float(stage.video_sigmas[0])
        previous = stages[position - 1]
        return list(stages[position:]), tuple(previous.grid), float(previous.video_sigmas[-1])
    cut = replace(
        stage,
        first_forward=forward,
        video_sigmas=stage.video_sigmas[local:].clone(),
        audio_sigmas=stage.audio_sigmas[local:].clone(),
        regrid=None,
        aligned_sigma=None,
    )
    return [cut, *stages[position + 1 :]], tuple(stage.grid), float(stage.video_sigmas[local])


def audio_rows_from_latents(audio_latents: torch.Tensor) -> torch.Tensor:
    """`(2, C, T_audio)` audio latents (the layout of the pipeline's dumps) as channel-major transformer rows
    `(2 * T_audio, C)`: the inverse of `packing.unpack_audio_tokens`."""
    if audio_latents.ndim != 3:
        raise ValueError(f"audio latents must be (channels, C, T), got {tuple(audio_latents.shape)}")
    return audio_latents.permute(0, 2, 1).reshape(-1, audio_latents.shape[1]).contiguous()


def make_stage_scheduler(scheduler_cls, shift: float, sigmas):
    """A `scheduler_cls` (the pipeline's `MiniMaxH3Scheduler`) over exactly `sigmas`.

    `set_timesteps(sigmas=...)` refuses a list that stops above 0.0, which every stage but the last does, so
    the fields are set the way `set_timesteps` sets them. The denoise loop reads only `timesteps` and
    `step_coefficient`. The class is an argument so that this module needs no tt_dit import.
    """
    sigmas = _as_sigmas(sigmas, "stage scheduler")
    scheduler = scheduler_cls(shift=shift)
    scheduler.sigmas = sigmas
    scheduler.timesteps = 1.0 - sigmas[:-1]
    scheduler.num_inference_steps = int(scheduler.timesteps.numel())
    return scheduler


# ---------------------------------------------------------------------------------------------- the C2S plan


def build_c2s_plan(
    request: C2SRequest,
    base_video_sigmas,
    num_latent_frames: int,
    full_grid: tuple[int, int],
    patch_hw: tuple[int, int] = (2, 2),
    video_shift: float | None = None,
) -> C2SPlan:
    """`c2s_schedule.build_plan` for a mode `c2s` request on the request's own video sigmas.

    `full_grid` is the full latent `(H, W)`; the plan works on token grids `(frames, H / ph, W / pw)`.
    The sigmas go in as the float64 value of each float32 scheduler sigma, so with `delta=None` the single
    stage's sigma list is the scheduler's own list, value for value.
    """
    if request.mode != "c2s":
        raise ValueError(f"mode {request.mode!r} has no C2S plan")
    sigmas = [float(s) for s in torch.as_tensor(base_video_sigmas, dtype=torch.float32).flatten().cpu()]
    if full_grid[0] % patch_hw[0] or full_grid[1] % patch_hw[1]:
        raise ValueError(f"full grid {full_grid} is not a multiple of the patch {patch_hw}")
    full_tokens = (int(num_latent_frames), full_grid[0] // patch_hw[0], full_grid[1] // patch_hw[1])
    # Without delta and eta the law is never evaluated; C2SConfig still wants one.
    spatial = PowerLaw(*request.spatial) if request.spatial is not None else PowerLaw(1.0, 1.0)
    if request.stage_forwards is not None:
        return plan_from_stage_forwards(
            sigmas,
            full_tokens,
            request.grids,
            request.stage_forwards,
            spatial,
            restart_sigma=request.handover_restart_sigma,
            respace=request.handover_respace,
            shift=video_shift,
            retime=request.retime,
        )
    config = C2SConfig(
        spatial=spatial,
        delta=request.delta,
        eta=request.eta,
        temporal=None if request.temporal is None else PowerLaw(*request.temporal),
        grids=request.grids if request.delta is not None else None,
        window_floor=request.window_floor,
        temporal_window=request.temporal_window,
        retime=request.retime,
    )
    return build_plan(sigmas, full_tokens, config)


def plan_from_stage_forwards(
    sigmas: Sequence[float],
    full_tokens: tuple[int, int, int],
    grids: Sequence[tuple[int, int]],
    counts: Sequence[int],
    spatial: PowerLaw | None = None,
    restart_sigma: float | None = None,
    respace: bool = True,
    shift: float | None = None,
    retime: bool = True,
) -> C2SPlan:
    """A `C2SPlan` with the forwards per grid given by hand: `counts[i]` forwards on token grid `grids[i]`, the
    last count on the full grid. Everything else is what `c2s_schedule.build_plan` does for such a grid sequence:
    a forward that starts on a larger grid runs at the aligned sigma with `r = sqrt(N_new / N_old)` (at its
    scheduled sigma with `retime` off), and a stage is a run of forwards on one grid. A grid with count 0 is
    skipped. No windows (dense attention).

    `restart_sigma`: a stage that starts on a larger grid starts at this sigma when it is above the aligned one
    (`c2s_channel_handover.make_coupled_expand_clean(restart_sigma=)` makes that state). With `respace` the
    stage's forwards then cover the range from there to the stage's last sigma in equal steps of the unshifted
    time `t = sigma / (shift - (shift - 1) sigma)` (the base schedule is equal steps of `t`; `shift` is the
    video shift), so every forward of the stage runs at another sigma than its scheduled one; without it only
    the first forward does and its step is the long one. A restart re-times by definition: `retime` off is
    refused with it."""
    if restart_sigma is not None and not retime:
        raise ValueError("a restart puts the first forward at restart_sigma: it cannot go with retime off")
    sig = [float(s) for s in sigmas]
    frames = int(full_tokens[0])
    full = (int(full_tokens[1]), int(full_tokens[2]))
    listed = [(int(h), int(w)) for h, w in grids if (int(h), int(w)) != full] + [full]
    counts = [int(c) for c in counts]
    if len(counts) != len(listed):
        raise ValueError(
            f"'stage_forwards' needs {len(listed)} counts (grids {listed[:-1]} and the full grid), got {len(counts)}"
        )
    if sum(counts) != len(sig) - 1:
        raise ValueError(f"'stage_forwards' adds up to {sum(counts)} forwards, the schedule has {len(sig) - 1}")
    used = [(grid, count) for grid, count in zip(listed, counts) if count > 0]
    for (a, _), (b, _) in zip(used, used[1:]):
        if not (a[0] <= b[0] and a[1] <= b[1] and a != b):
            raise ValueError(f"grids must grow: {a} -> {b}")
    forwards: list[C2SForward] = []
    previous = None
    stage = -1
    for grid, count in used:
        current = (frames, grid[0], grid[1])
        for _ in range(count):
            index = len(forwards)
            grew = previous is not None and current != previous
            if previous is None or grew:
                stage += 1
            if grew:
                ratio = growth_ratio(previous[0] * previous[1] * previous[2], current[0] * current[1] * current[2])
                aligned = aligned_sigma(sig[index], ratio)
                model_sigma = aligned if retime else sig[index]
            else:
                ratio, model_sigma, aligned = 1.0, sig[index], None
            forwards.append(
                C2SForward(index, sig[index], current, model_sigma, grew, ratio, None, stage, None, None, aligned)
            )
            previous = current
    if restart_sigma is not None:
        if not 0.0 < float(restart_sigma) < 1.0:
            raise ValueError(f"restart_sigma must be in (0, 1), got {restart_sigma}")
        if respace and (shift is None or float(shift) <= 0.0):
            raise ValueError("a re-spaced restart needs the video shift")
    stages: list[C2SStage] = []
    start = 0
    while start < len(forwards):
        end = start
        while end + 1 < len(forwards) and forwards[end + 1].stage == forwards[start].stage:
            end += 1
        first = forwards[start]
        stage_sigmas = [first.model_sigma] + [f.sigma for f in forwards[start + 1 : end + 1]] + [sig[end + 1]]
        if restart_sigma is not None and first.grew and float(restart_sigma) > first.model_sigma:
            count = end - start + 1
            if respace:
                k = float(shift)
                t_first = float(restart_sigma) / (k - (k - 1.0) * float(restart_sigma))
                t_last = sig[end + 1] / (k - (k - 1.0) * sig[end + 1])
                times = [t_first + (t_last - t_first) * j / count for j in range(count)]
                stage_sigmas = [k * t / (1.0 + (k - 1.0) * t) for t in times] + [sig[end + 1]]
                stage_sigmas[0] = float(restart_sigma)
            else:
                stage_sigmas[0] = float(restart_sigma)
            for offset in range(count):
                forwards[start + offset] = replace(forwards[start + offset], model_sigma=stage_sigmas[offset])
            first = forwards[start]
        stages.append(
            C2SStage(
                index=len(stages),
                grid=first.grid,
                first=start,
                count=end - start + 1,
                sigmas=tuple(stage_sigmas),
                windows=tuple(None for _ in range(start, end + 1)),
                ratio=first.ratio,
                entry_sigma=first.sigma,
                # A restart moves the first forward to restart_sigma: that is then where the latents are too.
                aligned_sigma=first.model_sigma if restart_sigma is not None else first.aligned_sigma,
            )
        )
        start = end + 1
    config = C2SConfig(
        spatial=spatial if spatial is not None else PowerLaw(1.0, 1.0), grids=tuple(listed), retime=retime
    )
    return C2SPlan(tuple(sig), (frames, full[0], full[1]), config, tuple(forwards), tuple(stages))


def plan_c2s_stages(
    plan: C2SPlan,
    base_audio_sigmas,
    regrid: RegridFn,
    patch_hw: tuple[int, int] = (2, 2),
) -> list["C2SPlannedStage"]:
    """The plan's stages as the pipeline runs them: latent grid, the stage's video sigma list (the aligned
    sigma first when the stage starts with an expansion and the plan re-times; else the scheduled sigma, with
    the aligned one on `aligned_sigma`), the base audio sigmas at the same forward indices, and `regrid` as
    the way onto every grid after the first."""
    base_audio = torch.as_tensor(base_audio_sigmas, dtype=torch.float32).flatten().cpu()
    total = int(base_audio.numel()) - 1
    if len(plan.forwards) != total:
        raise ValueError(f"the plan has {len(plan.forwards)} forwards, the audio schedule {total}")
    planned: list[C2SPlannedStage] = []
    for stage in plan.stages:
        grid = (stage.grid[1] * patch_hw[0], stage.grid[2] * patch_hw[1])
        video = _as_sigmas(stage.sigmas, f"plan stage {stage.index}")
        audio = base_audio[stage.first : stage.first + stage.count + 1].clone()
        aligned = None
        if stage.index > 0 and stage.aligned_sigma is not None and stage.aligned_sigma != stage.sigmas[0]:
            aligned = float(stage.aligned_sigma)
        planned.append(
            C2SPlannedStage(
                stage.index, grid, stage.first, video, audio, regrid if stage.index > 0 else None, aligned_sigma=aligned
            )
        )
    return planned


def plan_table(plan: C2SPlan, patch_hw: tuple[int, int] = (2, 2)) -> list[dict]:
    """One dict per forward: stage, token grid, latent grid, scheduled sigma, the sigma the model is called
    at, the growth ratio when the grid grew, the cutoff frequency and the planned (not applied) window."""
    rows = []
    for forward in plan.forwards:
        cutoff = forward.cutoff
        rows.append(
            {
                "index": forward.index,
                "stage": forward.stage,
                "tokens": [forward.grid[1], forward.grid[2]],
                "grid": [forward.grid[1] * patch_hw[0], forward.grid[2] * patch_hw[1]],
                "sigma": forward.sigma,
                "model_sigma": forward.model_sigma,
                "aligned_sigma": forward.aligned_sigma,
                "grew": forward.grew,
                "ratio": forward.ratio,
                "cutoff": None if cutoff is None else (cutoff if cutoff != float("inf") else "inf"),
                "planned_window": None if forward.window is None else list(forward.window),
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------- attention windows


def request_windows(request: C2SRequest, plan: C2SPlan | None, forwards: int) -> list | None:
    """One window `(wt, wh, ww)` or None (dense) per forward of the request, or None when the request asks for
    no window at all. Windows are in tokens of the forward's own grid and are not yet cut to it.

    From `attn_window` (every forward), `attn_windows` (the list, which must have `forwards` entries) or, for a
    mode `c2s` request with `eta`, the plan's windows."""
    if request.attn_window is not None:
        return [request.attn_window] * forwards
    if request.attn_windows is not None:
        if len(request.attn_windows) != forwards:
            raise ValueError(
                f"'attn_windows' has {len(request.attn_windows)} entries, the request makes {forwards} forwards"
            )
        return list(request.attn_windows)
    if request.mode == "c2s" and request.eta is not None and request.apply_windows:
        if plan is None or len(plan.forwards) != forwards:
            raise ValueError("the planned windows need the C2S plan of this request")
        return [None if forward.window is None else tuple(int(v) for v in forward.window) for forward in plan.forwards]
    return None


def fix_stage_windows(windows: list) -> tuple[list, tuple[int, int, int] | None]:
    """One attention window for a whole stage (the request's `windows_fixed`): every entry becomes the stage's middle
    forward's (index `count // 2`; None, dense, included). Returns the new list and the entry chosen."""
    if not windows:
        return [], None
    chosen = windows[len(windows) // 2]
    return [chosen] * len(windows), chosen


# ---------------------------------------------------------------------------------------------- small helpers


def summarize_times(values: Sequence[float]) -> dict[str, float | None]:
    """first / median / min / max / mean of a per-forward list. median, min and max leave out the first
    entry when there is more than one (the base e2e test's convention: its step list starts at forward 2)."""
    values = [float(v) for v in values]
    if not values:
        return {"first": None, "median": None, "min": None, "max": None, "mean": None, "count": 0}
    rest = values[1:] if len(values) > 1 else values
    return {
        "first": values[0],
        "median": statistics.median(rest),
        "min": min(rest),
        "max": max(rest),
        "mean": sum(values) / len(values),
        "count": len(values),
    }


__all__ = [
    "C2S_AUDIO_NOISE",
    "C2S_CLEAN_GAINS",
    "C2S_CONTINUOUS_TOKEN_GRIDS",
    "C2S_DECODES",
    "C2S_DEFAULT_TOKEN_GRIDS",
    "C2S_GAIN_SEED_STRIDE",
    "C2S_HANDOVER_GAINS",
    "C2S_HANDOVER_MODES",
    "C2S_MODES",
    "C2S_NOISE",
    "C2S_PRESETS",
    "C2S_REF_POOLS",
    "C2SKeyframeAnchors",
    "C2SPlannedStage",
    "C2SReferenceBlocks",
    "C2SRequest",
    "C2SStageSpec",
    "C2SStart",
    "HandoverGains",
    "REGRID_FUNCTIONS",
    "RegridFn",
    "apply_c2s_preset",
    "audio_rows_from_latents",
    "build_c2s_plan",
    "condition_block_rows",
    "coupled_initial_noise",
    "coupled_noise_field",
    "dct_resize_latents",
    "enter_stages_at",
    "fix_stage_windows",
    "keyframe_anchor_rows",
    "keyframe_rows_per_frame",
    "load_native_spectra",
    "make_catchup",
    "make_coupled_expand",
    "make_fresh_expand",
    "make_stage_scheduler",
    "plan_c2s_stages",
    "plan_from_stage_forwards",
    "plan_stages",
    "plan_table",
    "pooled_reference_grid",
    "regrid_dct_zero_pad",
    "regrid_identity",
    "regrid_spectral_expand",
    "register_regrid",
    "request_stage_shape",
    "request_windows",
    "resolve_regrid",
    "split_for_catchup",
    "start_state_grid",
    "summarize_times",
]
