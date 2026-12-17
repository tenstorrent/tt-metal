# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""C2S for HyperFlow-Flash (`MINIMAX_H3_FLASH_C2S`): the first forwards run on a spatially coarse latent grid,
then the latent returns to the full grid with the high band of the start noise restored.

The coarse grid holds the low spatial frequencies of the full one in an orthonormal real Fourier basis, so the
start noise is unit-variance noise there and a clean latent comes out `ratio` times larger (`ratio` is the full
height over the coarse height). A full-grid state at sigma `s` then reads on the coarse grid as a state at sigma
`s / (ratio - (ratio - 1) * s)` times a gain: the coarse forwards run on those sigmas at both ends of each step,
and the return to the full grid undoes the gain.
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

import torch

from .packing import patchify_video_latents, unpatchify_video_tokens
from .vsa_geometry import VSA_TILE_SHAPE

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .scheduler import MiniMaxH3Scheduler

C2S_ENV = "MINIMAX_H3_FLASH_C2S"
C2S_MODES = ("off", "coarse", "full")
#: Forwards on the coarse grid, and the full grid's size as (numerator, denominator) of the coarse grid's.
C2S_COARSE_FORWARDS = 2
C2S_RATIO = (3, 2)
#: Set to 1, a C2S request's sound waits for the full grid: the coarse forwards' sound steps are dropped (off unset).
C2S_SOUND_HOLD_ENV = "MINIMAX_H3_FLASH_C2S_SOUND_HOLD"


def c2s_mode(environ: Mapping[str, str]) -> str:
    """The mode `C2S_ENV` asks for; unset is "off"."""
    mode = environ.get(C2S_ENV, "off")
    if mode not in C2S_MODES:
        raise ValueError(f"{C2S_ENV}={mode!r}: expected one of {', '.join(C2S_MODES)}")
    return mode


def c2s_sound_hold(environ: Mapping[str, str]) -> bool:
    """Whether `C2S_SOUND_HOLD_ENV` is set to 1; unset is 0."""
    value = environ.get(C2S_SOUND_HOLD_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{C2S_SOUND_HOLD_ENV}={value!r}: expected 0 or 1")
    return value == "1"


def coarse_size(latent_height: int, latent_width: int) -> tuple[int, int] | None:
    """The coarse grid of a full latent grid, or None when the full grid has no even grid at `C2S_RATIO`."""
    up, down = C2S_RATIO
    if latent_height % up or latent_width % up:
        return None
    size = latent_height * down // up, latent_width * down // up
    return None if latent_height % 2 or latent_width % 2 else size  # the coarse sizes are even: 2 * (size // 3)


def coarse_sigmas(sigmas: torch.Tensor, ratio: float) -> torch.Tensor:
    """Full-grid sigmas as the sigmas the same states have on the coarse grid (float64; 0 and 1 map to themselves)."""
    sigmas = sigmas.to(torch.float64)
    return sigmas / (ratio - (ratio - 1.0) * sigmas)


def coarse_window(scheduler: MiniMaxH3Scheduler, steps: int, ratio: float) -> MiniMaxH3Scheduler:
    """The first `steps` forwards of `scheduler` as a schedule on the coarse grid. Every sigma is mapped, so the
    timestep and the endpoint the model is asked for and the Euler interval of each step are the coarse grid's,
    and the last step lands on the coarse sigma of the full grid's next forward, not on clean."""
    part = scheduler.window(0, steps)
    part.sigmas = part.grid_sigmas = coarse_sigmas(part.sigmas, ratio).to(torch.float32)
    part.timesteps = 1.0 - part.sigmas[:-1]
    return part


def fourier_resize(latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """`latents` on a `height` x `width` grid (last two axes; even sizes): its orthonormal real Fourier
    coordinates cropped or zero-extended, one axis at a time. The cosine at the smaller grid's highest frequency
    is kept, scaled so that white unit-variance noise stays white and unit-variance when cropped."""
    out = latents.to(torch.float64)
    for dim, target in ((-2, height), (-1, width)):
        source = out.shape[dim]
        if target == source:
            continue
        if min(source, target) <= 0 or source % 2 or target % 2:
            raise ValueError(f"fourier_resize takes even sizes, got {source} to {target}")
        spectrum = torch.fft.rfft(out, dim=dim, norm="ortho").movedim(dim, -1)
        edge = min(source, target) // 2
        resized = spectrum.new_zeros((*spectrum.shape[:-1], target // 2 + 1))
        resized[..., :edge] = spectrum[..., :edge]
        resized[..., edge] = spectrum[..., edge].real * (2.0 if target < source else 0.5) ** 0.5
        out = torch.fft.irfft(resized.movedim(-1, dim), n=target, dim=dim, norm="ortho")
    return out.to(latents.dtype)


def _resize_rows(rows, num_latent_frames, source, target, channels, patch_size) -> torch.Tensor:
    latents = unpatchify_video_tokens(rows, num_latent_frames, *source, channels, patch_size)
    return patchify_video_latents(fourier_resize(latents, *target), patch_size)


def c2s_noise_rows(
    video_rows: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    channels: int,
    patch_size,
    lowres_height: int,
    lowres_width: int,
) -> torch.Tensor:
    """The request's video noise rows on the coarse grid: white unit-variance noise again."""
    return _resize_rows(
        video_rows,
        num_latent_frames,
        (latent_height, latent_width),
        (lowres_height, lowres_width),
        channels,
        patch_size,
    )


def c2s_restore_rows(
    lowres_rows: torch.Tensor,
    noise_rows: torch.Tensor,
    sigma: float,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    channels: int,
    patch_size,
    lowres_height: int,
    lowres_width: int,
) -> torch.Tensor:
    """Coarse-grid video rows, stepped to the coarse sigma of full-grid `sigma`, as full-grid rows at `sigma`:
    their clean part at the full grid's scale, under the request's own noise `noise_rows` in every band (the low
    band the coarse forwards ran on and the high band they never saw)."""
    full, low = (latent_height, latent_width), (lowres_height, lowres_width)
    ratio = latent_height / lowres_height
    low_sigma = sigma / (ratio - (ratio - 1.0) * sigma)
    gain = ratio / (1.0 + (ratio - 1.0) * low_sigma)
    low_noise = _resize_rows(noise_rows, num_latent_frames, full, low, channels, patch_size)
    clean = _resize_rows(lowres_rows - low_sigma * low_noise, num_latent_frames, low, full, channels, patch_size)
    return (sigma * noise_rows + gain * clean).to(noise_rows.dtype)


def local_radius(video_grid: tuple[int, int, int], ratio: tuple[int, int] = C2S_RATIO) -> tuple[int, int]:
    """Tile radius (rows, columns) of the late local window of mode `full`.

    The window is the method's floor: around the query tile it holds the coarse grid's extent in each spatial axis,
    rounded up to whole tiles, and every frame. The method's per-forward window formula is not applied.
    """
    return tuple(math.ceil(n * ratio[1] / (ratio[0] * 2 * tile)) for n, tile in zip(video_grid[1:], VSA_TILE_SHAPE[1:]))


def local_block_mask(geometry, radius: tuple[int, int]) -> torch.Tensor:
    """`[n_blocks, n_blocks]` bool, `[q, k]`: Q block `q` computes K block `k`.

    A video tile attends the video tiles within `radius` tiles of it in rows and columns, in every frame. Every pair
    with a prefix block (text, picture anchors, audio, the voice reference) on either side is kept, so conditioning
    stays dense both ways. A pad block keeps nothing and is kept by nothing.
    """
    t, h, w = geometry.video_grid
    real = geometry.valid_counts > 0
    video = geometry.is_candidate & real
    # A tile's valid rows come first in its block, in frame-major order: the first one is the tile's origin.
    first = geometry.gather_index[geometry.block_starts]
    row = (first - (geometry.seq_len - t * h * w)).clamp(min=0)
    tile_h = torch.div(row // w % h, VSA_TILE_SHAPE[1], rounding_mode="floor")
    tile_w = torch.div(row % w, VSA_TILE_SHAPE[2], rounding_mode="floor")
    near = ((tile_h[:, None] - tile_h[None, :]).abs() <= radius[0]) & (
        (tile_w[:, None] - tile_w[None, :]).abs() <= radius[1]
    )
    keep = ~(video[:, None] & video[None, :]) | near
    return keep & real[:, None] & real[None, :]


def local_mask_key(geometry, radius: tuple[int, int]) -> tuple:
    """All that `local_block_mask` and the blocks' valid row counts read from a geometry: two geometries with one key
    have the same mask and the same counts, whatever prompt length or split of the prefix made them."""
    first = geometry.gather_index[geometry.block_starts]
    parts = (geometry.valid_counts, geometry.is_candidate, first)
    return (geometry.video_grid, geometry.seq_len, radius, *(tuple(part.tolist()) for part in parts))


def local_device_tensors(
    mask: torch.Tensor, valid_counts: torch.Tensor, sp_factor: int, num_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """`local_block_mask` and the blocks' valid row counts in `sparse_ring_sdpa`'s layout.

    The mask is `[S, heads, nb_pad, S * nb_pad]` (dim 0 is the Q block's shard, one copy per head) and the counts are
    `[1, 1, 1, S * nb_pad]`, each shard's blocks padded to a multiple of 32 with blocks that keep nothing.
    """
    bps = mask.shape[0] // sp_factor
    nb_pad = -(-bps // 32) * 32
    out = torch.zeros(sp_factor, nb_pad, sp_factor, nb_pad, dtype=torch.int32)
    out[:, :bps, :, :bps] = mask.reshape(sp_factor, bps, sp_factor, bps)
    counts = torch.zeros(sp_factor, nb_pad, dtype=torch.int32)
    counts[:, :bps] = valid_counts.reshape(sp_factor, bps)
    return (
        out.reshape(sp_factor, 1, nb_pad, sp_factor * nb_pad).expand(-1, num_heads, -1, -1).contiguous(),
        counts.reshape(1, 1, 1, sp_factor * nb_pad),
    )


def local_mask_stats(geometry, mask: torch.Tensor) -> dict:
    """What `local_block_mask` keeps, for the log: blocks, video tile pairs, exact row pairs and the mask's hash."""
    counts = geometry.valid_counts.double()
    real = counts > 0
    video = geometry.is_candidate & real
    shard = torch.arange(mask.shape[0]) // (mask.shape[0] // geometry.sp_factor)
    # K blocks a shard computes with that live on another shard (the op's own transfer count is not read back).
    remote = sum(int(mask[shard == s].any(0)[shard != s].sum()) for s in range(geometry.sp_factor))
    return {
        "blocks": int(mask.shape[0]),
        "real_blocks": int(real.sum()),
        "pad_blocks": int((~real).sum()),
        "prefix_blocks": int((real & ~video).sum()),
        "video_tiles": int(video.sum()),
        "video_tile_pairs_kept": int(mask[video][:, video].sum()),
        "video_tile_pairs": int(video.sum()) ** 2,
        "block_pairs_kept": int(mask.sum()),
        "block_pairs": int(real.sum()) ** 2,
        "row_pairs_kept": int(counts @ mask.double() @ counts),
        "row_pairs": int(counts.sum()) ** 2,
        "remote_blocks_needed": remote,
        "remote_blocks": int(real.sum()) * (geometry.sp_factor - 1),
        "mask_sha256": hashlib.sha256(mask.to(torch.uint8).numpy().tobytes()).hexdigest(),
    }
