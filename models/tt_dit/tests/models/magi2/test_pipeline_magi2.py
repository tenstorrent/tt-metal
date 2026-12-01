# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 end to end on a 4x8 Blackhole Galaxy: prompt -> Qwen3.5 text encoder -> preview DiT (UniPC, CFG) ->
TurboVAED video and Oobleck audio, 10 s at 896x512 (the preview resolution; the refiner is not wired in yet).
Ball-park correctness: the mean CLIP score over 8 evenly spaced frames clears a floor, as in test_pipeline_wan.py.

Run: MAGI2_CKPT=<sand-ai/MAGI-2-preview dir> [MAGI2_STEPS=100] [MAGI2_OUTPUT=<dir>] [MAGI2_LATENTS=<latents.pt>]
     pytest models/tt_dit/tests/models/magi2/test_pipeline_magi2.py -s
MAGI2_LATENTS skips the text encoder and the DiT and decodes saved latents (from an earlier run's latents.pt).
"""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.magi2.pipeline_magi2 import NEGATIVE_PROMPT, Magi2Pipeline
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

PROMPT = "A red fox walking through fresh snow in a pine forest, soft morning light, cinematic."
# Floor for the mean CLIP score (x100). The reference's own score on this prompt is not measured yet (that needs
# MAGI-2 on GPU, stage 3); 30 is the Wan2.2 text-to-video floor (typical 37), low enough to only catch a broken
# pipeline (noise, blank, static or unrelated frames).
CLIP_FLOOR = 30.0
SECONDS, WIDTH, HEIGHT, SEED = 10.0, 896, 512, 42


def _save_audio(out_dir: str, audio: np.ndarray, sample_rate: int) -> None:
    from scipy.io import wavfile

    wav = os.path.join(out_dir, "magi2_t2v_audio.wav")
    wavfile.write(wav, sample_rate, np.clip(audio, -1, 1).astype(np.float32))
    video = os.path.join(out_dir, "magi2_t2v.mp4")
    if os.path.exists(video):
        muxed = os.path.join(out_dir, "magi2_t2v_av.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "copy", "-c:a", "aac", muxed]  # fmt: skip
        subprocess.run(cmd, check=True)


@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "l1_small_size": 32768}, id="4x8")],
    indirect=True,
)
@pytest.mark.timeout(5 * 3600)
def test_pipeline_magi2(mesh_device):
    ckpt = os.environ.get("MAGI2_CKPT")
    if not ckpt:
        pytest.skip("set MAGI2_CKPT to the sand-ai/MAGI-2-preview checkpoint directory")
    steps = int(os.environ.get("MAGI2_STEPS", "100"))
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)

    pipe = Magi2Pipeline(mesh_device, ckpt, text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    saved = os.environ.get("MAGI2_LATENTS")
    if saved:
        latents = torch.load(saved)
        latent, audio_latent, steps = latents["video_latent"], latents["audio_latent"], latents.get("steps", steps)
    else:
        text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT])
        pipe.load_transformer()
        latent, audio_latent = pipe.sample(text, null_text, seconds=SECONDS, width=WIDTH, height=HEIGHT,
                                           num_inference_steps=steps, seed=SEED)  # fmt: skip
        torch.save({"video_latent": latent, "audio_latent": audio_latent, "steps": steps},
                   os.path.join(out_dir, "latents.pt"))  # fmt: skip
        pipe.transformer.deallocate_weights()
    pipe.load_vae()
    frames = pipe.decode_video(latent)
    logger.info(f"video {frames.shape}, timings {pipe.timings}")
    try:
        from models.tt_dit.utils.video import export_to_video

        export_to_video(frames, os.path.join(out_dir, "magi2_t2v.mp4"), fps=int(round(pipe.config.fps)))
    except Exception as e:  # noqa: BLE001
        logger.warning(f"video export failed: {e}")
    try:
        pipe.load_audio_decoder()
        _save_audio(out_dir, pipe.decode_audio(audio_latent), pipe.audio_sample_rate)
    except Exception as e:  # noqa: BLE001 - audio is not part of the CLIP check; recorded, not asserted
        logger.warning(f"audio decode failed: {type(e).__name__}: {e}")

    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    indices = np.linspace(0, frames.shape[0] - 1, min(8, frames.shape[0]), dtype=int)
    clip = CLIPEncoder()
    scores = []
    for i in indices:
        img = Image.fromarray(frames[i])
        img.save(os.path.join(out_dir, f"frame_{i:03d}.png"))
        scores.append(clip.get_clip_score(PROMPT, img).item() * 100.0)
    mean = sum(scores) / len(scores)
    summary = {"prompt": PROMPT, "steps": steps, "frames": list(frames.shape), "frame_indices": indices.tolist(),
               "clip_scores": scores, "clip_mean": mean, "clip_floor": CLIP_FLOOR, "timings": pipe.timings}  # fmt: skip
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    logger.info(f"CLIP scores {[round(s, 2) for s in scores]}, mean {mean:.2f} (floor {CLIP_FLOOR})")
    assert mean >= CLIP_FLOOR, f"mean CLIP {mean:.2f} below floor {CLIP_FLOOR}"
