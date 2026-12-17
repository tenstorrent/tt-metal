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

from typing import TYPE_CHECKING

import torch

from .packing import patchify_video_latents, unpatchify_video_tokens

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .scheduler import MiniMaxH3Scheduler

C2S_ENV = "MINIMAX_H3_FLASH_C2S"
C2S_MODES = ("off", "coarse")
#: Forwards on the coarse grid, and the full grid's size as (numerator, denominator) of the coarse grid's.
C2S_COARSE_FORWARDS = 2
C2S_RATIO = (3, 2)


def c2s_mode(environ: Mapping[str, str]) -> str:
    """The mode `C2S_ENV` asks for; unset is "off"."""
    mode = environ.get(C2S_ENV, "off")
    if mode not in C2S_MODES:
        raise ValueError(f"{C2S_ENV}={mode!r}: expected one of {', '.join(C2S_MODES)}")
    return mode


def coarse_size(latent_height: int, latent_width: int) -> tuple[int, int] | None:
    """The coarse grid of a full latent grid, or None when the full grid has no even grid at `C2S_RATIO`."""
    up, down = C2S_RATIO
    if latent_height % up or latent_width % up:
        return None
    size = latent_height * down // up, latent_width * down // up
    return None if latent_height % 2 or latent_width % 2 or size[0] % 2 or size[1] % 2 else size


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


__all__ = [
    "C2S_COARSE_FORWARDS",
    "C2S_ENV",
    "C2S_MODES",
    "C2S_RATIO",
    "c2s_mode",
    "c2s_noise_rows",
    "c2s_restore_rows",
    "coarse_sigmas",
    "coarse_window",
    "coarse_size",
    "fourier_resize",
]
