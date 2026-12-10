# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design end-to-end text-to-image on one Blackhole Galaxy (4x8: SP 4 on axis 0, TP 8 on axis 1).

The checkpoint's recommended run: 2048x2048, 12 steps, guidance 1.0 (no CFG), seed 0. That full configuration fits
the test time limit (about 6 s per image after loading), so it is the default; there is no smaller variant.

Checks (ball-park correctness):
- the host prompt template + tokenizer give the reference processor's token ids, and the host schedule gives the
  reference scheduler's timesteps and sigmas (when the CPU reference tensors exist, MING_REF);
- the CLIP score (ViT-B/32, openai) of each image against its prompt clears a floor a few points below the reference
  model's own score on the same prompt and seed (CLIP_FLOORS);
- every image is finite and not flat;
- reported only: device vs reference final latents and image (when MING_REF_PIPELINE holds the reference run).

Images go to MING_OUT (default ./ming_image_out). Weights: MING_WEIGHTS.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.ming_image.pipeline_ming_image import MingImagePipeline
from models.tt_dit.utils.test import line_params_req_exact_devices, ring_params_req_exact_devices

MING_WEIGHTS = Path(os.environ.get("MING_WEIGHTS", "Ming-Image-0.2-Design"))
_REFERENCE = MING_WEIGHTS.parent.parent / "reference"  # <root>/weights/<checkpoint> -> <root>/reference
MING_REF = Path(os.environ.get("MING_REF", _REFERENCE / "cpu"))
MING_REF_PIPELINE = Path(os.environ.get("MING_REF_PIPELINE", _REFERENCE / "cpu-pipeline2048"))
MING_OUT = Path(os.environ.get("MING_OUT", "ming_image_out"))

PROMPTS = [
    'A minimalist e-commerce hero image of a matte white ceramic coffee mug on a pale oak table, soft morning light '
    'from the left, the headline "Slow Mornings" in clean sans-serif type above the mug.',
    "A modern mobile app login screen for a travel company, teal and coral palette, a mountain illustration at the "
    'top, email and password fields, and a rounded "Sign in" button.',
]
SEED = 0
# CLIP floors: the reference model's own score (CPU bf16, same prompt, seed 0, 2048x2048) minus CLIP_MARGIN.
CLIP_MARGIN = 3.0
CLIP_FLOORS = [37.63, 35.77]  # reference 40.63 / 38.77 (job 268513), minus CLIP_MARGIN

MESH = [pytest.param((4, 8), id="4x8sp4tp8")]
# The 1D ring fabric (the DiT's CCLs then run as rings); MING_FABRIC=line for the line fabric.
# trace region: the traced prompt encode (MLLM + connector) and the traced DiT step share it
FABRIC = line_params_req_exact_devices if os.environ.get("MING_FABRIC", "ring") == "line" else ring_params_req_exact_devices
DEVICE_PARAMS = [{**FABRIC, "l1_small_size": 32768, "trace_region_size": 400_000_000}]


def _metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    a, b = ref.flatten().double(), out.flatten().double()
    a0, b0 = a - a.mean(), b - b.mean()
    return (a0 @ b0 / (a0.norm() * b0.norm())).item(), ((a - b).pow(2).mean().sqrt() / a.std()).item()


def _psnr(ref: np.ndarray, out: np.ndarray) -> float:
    mse = np.mean((ref.astype(np.float64) - out.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def _result(case: str, what: str, tag: str = "INFO") -> None:
    logger.info(f"RESULT|pipeline_ming_image|{case}|{what}|{tag}")


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_ming_image_pipeline(mesh_device: ttnn.MeshDevice) -> None:
    if not (MING_WEIGHTS / "transformer").exists():
        pytest.skip("MING_WEIGHTS not available")
    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    t_test = time.time()
    failed: list[str] = []
    MING_OUT.mkdir(parents=True, exist_ok=True)

    pipe = MingImagePipeline(mesh_device=mesh_device, weights_dir=MING_WEIGHTS)
    _result("load", "|".join(f"{k}_s={v:.1f}" for k, v in pipe.load_timings.items()) + f"|total_s={time.time() - t_test:.1f}")

    # host inputs vs the reference processor and scheduler
    timesteps, sigmas = pipe.schedule.sigmas(12)
    if (MING_REF / "sched_2048_timesteps.pt").exists():
        ok = torch.allclose(timesteps, torch.load(MING_REF / "sched_2048_timesteps.pt").float(), atol=1e-4, rtol=0)
        ok &= torch.allclose(sigmas, torch.load(MING_REF / "sched_2048_sigmas.pt").float(), atol=1e-7, rtol=0)
        _result("schedule_vs_reference", f"timesteps={[round(float(t), 3) for t in timesteps]}", "PASS" if ok else "FAIL")
        if not ok:
            failed.append("schedule differs from the reference scheduler")
    for i, prompt in enumerate(PROMPTS):
        ref_ids = MING_REF / f"p{i}_text_input_ids.pt"
        if ref_ids.exists():
            ok = torch.equal(pipe.tokenize(prompt), torch.load(ref_ids)[0].long())
            _result(f"p{i}_token_ids_vs_reference", f"len={pipe.tokenize(prompt).numel()}", "PASS" if ok else "FAIL")
            if not ok:
                failed.append(f"p{i}: token ids differ from the reference processor")

    clip = CLIPEncoder()
    for i, prompt in enumerate(PROMPTS):
        image = pipe(prompt, width=2048, height=2048, num_inference_steps=12, guidance_scale=1.0, seed=SEED)
        tm = pipe.last_timings
        image.save(MING_OUT / f"p{i}_device.png")
        torch.save(pipe.last_latents, MING_OUT / f"p{i}_device_latents.pt")
        _result(
            f"p{i}_timing",
            f"encode_s={tm.encode_s:.2f}|caption_s={tm.caption_s:.2f}|loop_s={tm.loop_s:.2f}|"
            f"forwards={len(tm.step_s)}|step_s={tm.step_median():.3f}|decode_s={tm.decode_s:.2f}|"
            f"image_s={tm.total_s:.2f}",
        )

        rgba = np.asarray(image)
        sane = rgba.shape == (2048, 2048, 4) and rgba[..., :3].std() > 5.0
        _result(f"p{i}_image_sanity", f"shape={list(rgba.shape)}|rgb_std={rgba[..., :3].std():.1f}|alpha_mean={rgba[..., 3].mean():.1f}", "PASS" if sane else "FAIL")
        if not sane:
            failed.append(f"p{i}: image is flat or has the wrong shape")

        # The floor: the reference run's own score on this prompt minus CLIP_MARGIN, scored here with the same
        # scorer when the reference image is available, else the recorded CLIP_FLOORS.
        floor = CLIP_FLOORS[i]
        ref_png = MING_REF_PIPELINE / f"p{i}_image_rgba.png"
        if ref_png.exists():
            ref_image = Image.open(ref_png)
            ref_score = clip.get_clip_score(prompt, ref_image).item() * 100.0
            floor = round(ref_score - CLIP_MARGIN, 2)
            _result(f"p{i}_reference_clip", f"score={ref_score:.2f}|recorded_floor={CLIP_FLOORS[i]}")
            _result(f"p{i}_image_vs_reference", f"psnr_db={_psnr(np.asarray(ref_image.convert('RGBA')), rgba):.2f}")

        score = clip.get_clip_score(prompt, image).item() * 100.0
        ok = floor is not None and score >= floor
        _result(f"p{i}_clip", f"score={score:.2f}|floor={floor}", "PASS" if ok else "FAIL")
        if not ok:
            failed.append(f"p{i}: CLIP {score:.2f} < floor {floor}" if floor is not None else f"p{i}: no CLIP floor")

        # reported only: closeness to the reference run (12 bf16 steps: not expected to match closely)
        ref_noise = MING_REF_PIPELINE / f"p{i}_noise.pt"
        if ref_noise.exists():
            noise = pipe.initial_latents(*pipe.latent_size(2048, 2048), pipe.dit.in_channels, SEED)
            _result(f"p{i}_noise_vs_reference", f"equal={torch.equal(noise, torch.load(ref_noise).float())}")
        ref_lat = MING_REF_PIPELINE / f"p{i}_final_latent.pt"
        if ref_lat.exists():
            p, r = _metrics(torch.load(ref_lat).float(), pipe.last_latents)
            _result(f"p{i}_final_latents_vs_reference", f"pcc={p:.5f}|rrmse={r * 100:.2f}%")

    _result("test_time", f"seconds={time.time() - t_test:.1f}")
    assert not failed, "; ".join(failed)
