# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""An experimental coarse-to-sparse schedule for the four-forward LightX2V FL2V adapter.

One temporally coarse, globally dense forward followed by three full-resolution local forwards.
Use the five latent phases of H3's 17-frame chunks as separate signals. Reducing the 72 slices
as one signal aliases phases together and increases frame-to-frame noise on stationary edges.
Both keyframes, the prompt and sound always stay at their original resolution.

This is a fixed operating point for H3. It does not fit spectra or change the window every step.
"""

from __future__ import annotations

import math

import torch

from .c2s_minimax_h3 import _cosine_basis
from .c2s_tiles import C2STiles
from .packing import build_packed_sequence
from .pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline

_FULL = 72
_COARSE = 52
_PHASES = 5


def phase_resize(rows: torch.Tensor, source: int, target: int) -> torch.Tensor:
    """DCT resize along the chunk axis of frame-major rows, keeping the two boundary slices."""
    if any(n <= 2 or (n - 2) % _PHASES for n in (source, target)) or rows.shape[0] % source:
        raise ValueError("phase_resize requires frame-major rows and 5n+2 latent grids")
    n, m = (source - 2) // _PHASES, (target - 2) // _PHASES
    size = min(n, m)
    transform = _cosine_basis(m)[:size].T @ _cosine_basis(n)[:size]
    frames = rows.reshape(source, -1)
    body = transform.to(device=rows.device, dtype=torch.float32) @ frames[1:-1].reshape(n, -1).float()
    result = torch.cat((frames[:1], body.reshape(target - 2, -1).to(rows.dtype), frames[-1:]))
    return result.reshape(-1, rows.shape[-1])


def phase_handoff(coarse, low_noise, noise, sigma):
    """Restore the clean contribution under the same full-grid draw, including unscaled endpoints."""
    if not 0.0 <= sigma < 1.0:
        raise ValueError("phase handoff needs a coarse endpoint below unit noise")
    ratio = math.sqrt((_FULL - 2) / (_COARSE - 2))
    gain = ratio / (1.0 + (ratio - 1.0) * sigma)
    high = gain * sigma
    clean = coarse.float() - sigma * low_noise.float()
    restored = phase_resize(clean, _COARSE, _FULL) * gain + high * noise.float()
    # The boundary slices were not resampled, so undo the DCT amplitude correction there.
    for end in (0, -1):
        estimate = clean.reshape(_COARSE, -1)[end]
        eps = noise.reshape(_FULL, -1)[end].float()
        restored.reshape(_FULL, -1)[end].copy_(estimate * (1 - high) / (1 - sigma) + high * eps)
    return restored.to(noise.dtype), high


class LightX2VC2SPipeline(C2STiles, MiniMaxH3TurboPipeline):
    """Opt in with phase_c2s=True on an isolated FL2V pipeline. No change to the served class."""

    def __call__(self, prompt, *, phase_c2s=False, **kwargs):
        if phase_c2s and (
            self.task != "t2va"
            or self._sol_preset() != "lightx2v"
            or self._requested_sol_schedule() is not None
            or self.vsa_config is not None
            or kwargs.get("num_inference_steps") != 5
            or kwargs.get("image") is None
            or kwargs.get("last_image") is None
            or (kwargs.get("num_frames"), kwargs.get("height"), kwargs.get("width")) != (243, 768, 1344)
        ):
            raise ValueError("phase_c2s requires four-step LightX2V FL2V, 243 frames at 1344x768 without Sol or VSA")
        self._c2s_late = phase_c2s
        try:
            return super().__call__(prompt, **kwargs)
        finally:
            self._c2s_late = False

    def _denoise_lowres(self, *args, stage, **kwargs):
        if not self._c2s_late:
            return super()._denoise_lowres(*args, stage=stage, **kwargs)
        (
            transformer,
            layout,
            prompt,
            video,
            audio,
            scheduler,
            sound,
            frames,
            height,
            width,
            sound_frames,
            event,
            generator,
            anchors,
            *_,
        ) = args
        if (
            stage is not None
            or frames != _FULL
            or self.patch_size[0] != 1
            or scheduler.num_inference_steps != 4
            or sound.num_inference_steps != 4
        ):
            raise ValueError("phase_c2s requires the native H3 grid without an additional low-res pass")
        smaller = build_packed_sequence(
            layout.token_tags[layout.text_indices], _COARSE, height, width, sound_frames, self.patch_size, anchors
        )
        k = layout.num_condition_video_rows
        if smaller.num_condition_video_rows != k:
            raise ValueError("phase_c2s must retain all anchor tokens")
        noise = video[k:]
        low_noise = phase_resize(noise, frames, _COARSE)
        window = scheduler.window(0, 1)
        low, audio = self._denoise(
            transformer,
            smaller,
            prompt,
            torch.cat((video[:k], low_noise)),
            audio,
            window,
            sound.window(0, 1),
            on_event=event,
            first_stage=True,
            num_latent_frames=_COARSE,
            keyframe_anchors=anchors,
            sampler_noise=generator,
        )
        restored, high = phase_handoff(low[k:], low_noise, noise, float(window.sigmas[-1]))
        tail = scheduler.window(1, 4)
        tail.grid_sigmas = tail.sigmas = tail.sigmas.clone()
        tail.sigmas[0] = high
        tail.timesteps = 1 - tail.sigmas[:-1]
        return torch.cat((video[:k], restored)), audio, tail, sound.window(1, 4)
