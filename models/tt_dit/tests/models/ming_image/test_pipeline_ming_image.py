# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design text-to-image on a 4x8 Blackhole Galaxy at the checkpoint's recommended run: 2048x2048,
12 steps, guidance 1.0 (no classifier-free guidance), seed 0, the two spec prompts.

- test_ming_image_pipeline: the host token ids and schedule match the reference processor and scheduler; each image
  clears its CLIP floor (the CPU reference's own score minus 3) and is not flat. The PSNR against the CPU reference
  image is reported (12 bf16 steps amplify small differences, so it is not expected to be high).
- test_ming_image_pipeline_low_precision: the same images with the DiT at `precision="low"`, each within 1 CLIP point
  of the lossless image and above the floor.

Images go to MING_OUT. Reference (optional): MING_REFERENCE/{cpu, cpu-pipeline2048}.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.ming_image.pipeline_ming_image import MingImagePipeline
from models.tt_dit.tests.models.ming_image.common import (
    CLIP_FLOORS,
    DEVICE_PARAMS,
    MESH_SHAPE,
    PROMPTS,
    Checks,
    reference_dir,
    weights_dir,
)

MING_OUT = Path(os.environ.get("MING_OUT", "ming_image_out"))
KWARGS = dict(width=2048, height=2048, num_inference_steps=12, guidance_scale=1.0, seed=0)
LOW_PRECISION_MAX_CLIP_DROP = 1.0

MESH_PARAMS = pytest.mark.parametrize(
    ("mesh_device", "device_params"), [(MESH_SHAPE, DEVICE_PARAMS)], indirect=True, ids=["4x8sp4tp8"]
)


def _psnr(ref: np.ndarray, out: np.ndarray) -> float:
    mse = np.mean((ref.astype(np.float64) - out.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def _generate(pipe: MingImagePipeline, clip, checks: Checks, tag: str) -> list[float]:
    """Both spec prompts: save, check sanity and the CLIP floor, report the PSNR vs the CPU reference image."""
    ref = reference_dir("cpu-pipeline2048", "p0_image_rgba.png", required=False)
    scores = []
    for i, prompt in enumerate(PROMPTS):
        image = pipe(prompt, **KWARGS)
        image.save(MING_OUT / f"{tag}_p{i}.png")
        logger.info(f"{tag} p{i}: {pipe.last_timings.summary()}")
        rgba = np.asarray(image)
        checks.expect(
            f"{tag} p{i} image", rgba.shape == (2048, 2048, 4) and rgba[..., :3].std() > 5.0, f"shape {rgba.shape}"
        )
        score = clip.get_clip_score(prompt, image).item() * 100.0
        checks.expect(f"{tag} p{i} CLIP", score >= CLIP_FLOORS[i], f"{score:.2f} (floor {CLIP_FLOORS[i]})")
        scores.append(score)
        if ref is not None:
            psnr = _psnr(np.asarray(Image.open(ref / f"p{i}_image_rgba.png").convert("RGBA")), rgba)
            logger.info(f"{tag} p{i}: PSNR vs the CPU reference image {psnr:.2f} dB")
    return scores


@MESH_PARAMS
def test_ming_image_pipeline(mesh_device: ttnn.MeshDevice) -> None:
    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    MING_OUT.mkdir(parents=True, exist_ok=True)
    checks = Checks("pipeline")
    pipe = MingImagePipeline(mesh_device=mesh_device, weights_dir=weights_dir())

    ref = reference_dir("cpu", required=False)
    if ref is not None:
        timesteps, sigmas = pipe.schedule.sigmas(12)
        ok = torch.allclose(timesteps, torch.load(ref / "sched_2048_timesteps.pt").float(), atol=1e-4, rtol=0)
        ok &= torch.allclose(sigmas, torch.load(ref / "sched_2048_sigmas.pt").float(), atol=1e-7, rtol=0)
        checks.expect("schedule vs reference", ok)
        for i, prompt in enumerate(PROMPTS):
            ok = torch.equal(pipe.tokenize(prompt), torch.load(ref / f"p{i}_text_input_ids.pt")[0].long())
            checks.expect(f"p{i} token ids vs reference", ok)

    _generate(pipe, CLIPEncoder(), checks, "lossless")
    checks.finish()


@MESH_PARAMS
def test_ming_image_pipeline_low_precision(mesh_device: ttnn.MeshDevice) -> None:
    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    MING_OUT.mkdir(parents=True, exist_ok=True)
    checks = Checks("pipeline_low_precision")
    clip = CLIPEncoder()
    pipe = MingImagePipeline(mesh_device=mesh_device, weights_dir=weights_dir())
    lossless = _generate(pipe, clip, checks, "lossless")
    pipe.set_precision("low")
    low = _generate(pipe, clip, checks, "low")
    for i, (a, b) in enumerate(zip(lossless, low)):
        checks.expect(
            f"p{i} low vs lossless CLIP", b >= a - LOW_PRECISION_MAX_CLIP_DROP, f"{b:.2f} vs {a:.2f} ({b - a:+.2f})"
        )
    checks.finish()
