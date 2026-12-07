# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 end to end on a 4x8 Blackhole Galaxy at the test size (1 s clip): prompt -> Qwen3.5 text encoder -> preview
DiT (UniPC, 100 steps, CFG) -> TurboVAED video (896x512) and Oobleck audio; the refined variant adds the refiner DiT
(1920x1088). Ball-park correctness as in test_pipeline_wan.py: the mean CLIP score over 8 evenly spaced frames clears
a floor. Frames, video and audio are written to MAGI2_OUTPUT (default: the test's tmp dir).

The DiTs load from tensorbin caches (MAGI2_DIT_CACHE, MAGI2_REFINER_CACHE), built once by test_build_dit_cache /
test_build_refiner_cache from the checkpoint.

Run: MAGI2_CKPT=<sand-ai/MAGI-2-preview dir> MAGI2_TEXT_ENCODER=<Qwen3.5-27B dir> MAGI2_DIT_CACHE=<dir>
     [MAGI2_REFINER_CACHE=<dir>] [MAGI2_OUTPUT=<dir>] pytest models/tt_dit/tests/models/magi2/test_pipeline_magi2.py
"""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.magi2.pipeline_magi2 import (
    NEGATIVE_PROMPT,
    Magi2Config,
    Magi2Pipeline,
    flow_unipc_scheduler,
    set_flow_timesteps,
)
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

# The model is trained on long structured captions (the reference's prompt-enhancement format: global caption, shot and
# audio timelines); a short plain prompt is outside that range and gives oversaturated, speckled frames.
with open(os.path.join(os.path.dirname(__file__), "prompts", "fox_t2v.txt")) as _f:
    PROMPT = _f.read().strip()
# CLIP reads 77 tokens: score against the structured prompt's core caption.
CLIP_TEXT = next(line.split(":", 1)[1].strip() for line in PROMPT.splitlines() if line.startswith("core_caption:"))
# Floor for the mean CLIP score (x100): the Wan2.2 text-to-video floor (typical 37), low enough to only catch a broken
# pipeline (noise, blank, static or unrelated frames).
CLIP_FLOOR = 30.0
SEED = 42
TEST_SECONDS = 1.0

_MESH_PARAMS = {**ring_params_8k_req_exact_devices, "trace_region_size": 640_000_000}
MESH = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**_MESH_PARAMS, "l1_small_size": 32768}, id="4x8")],
    indirect=True,
)
# The full-size refiner: no l1_small reservation (sparse_ring_sdpa's K pieces at 65,536 rows per device fit L1 only
# without it).
MESH_REFINER = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**_MESH_PARAMS, "l1_small_size": 0}, id="4x8")],
    indirect=True,
)


def checkpoint_dir() -> str:
    ckpt = os.environ.get("MAGI2_CKPT")
    if not ckpt:
        pytest.skip("set MAGI2_CKPT to the sand-ai/MAGI-2-preview checkpoint directory")
    return ckpt


def _output_dir(tmp_path, name: str) -> str:
    out = os.path.join(os.environ.get("MAGI2_OUTPUT") or str(tmp_path), name)
    os.makedirs(out, exist_ok=True)
    return out


@MESH
@pytest.mark.timeout(3600)
def test_build_dit_cache(mesh_device):
    """Converts the preview checkpoint once and writes the tensorbin cache (~14 min)."""
    cache = os.environ.get("MAGI2_DIT_CACHE")
    if not cache:
        pytest.skip("set MAGI2_DIT_CACHE")
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
    pipe.load_transformer(cache)
    assert pipe.transformer.cache_exists(cache)


@MESH
@pytest.mark.timeout(2700)
def test_build_refiner_cache(mesh_device):
    """Converts the refiner checkpoint (`refiner/`, 13 GB) once and writes its tensorbin cache."""
    cache = os.environ.get("MAGI2_REFINER_CACHE")
    if not cache:
        pytest.skip("set MAGI2_REFINER_CACHE")
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
    pipe.load_refiner(cache)
    assert pipe.refiner.cache_exists(cache)


def _check_frames(frames: np.ndarray, out_dir: str) -> float:
    """Writes 8 evenly spaced frames and returns their mean CLIP score against CLIP_TEXT."""
    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    clip = CLIPEncoder()
    scores = []
    for i in np.linspace(0, frames.shape[0] - 1, min(8, frames.shape[0]), dtype=int):
        img = Image.fromarray(frames[i])
        img.save(os.path.join(out_dir, f"frame_{i:03d}.png"))
        scores.append(clip.get_clip_score(CLIP_TEXT, img).item() * 100.0)
    mean = sum(scores) / len(scores)
    logger.info(f"CLIP scores {[round(s, 2) for s in scores]}, mean {mean:.2f} (floor {CLIP_FLOOR})")
    return mean


def _write_video(frames: np.ndarray, fps: float, out_dir: str, audio: np.ndarray | None = None, sample_rate=None):
    import imageio_ffmpeg
    from scipy.io import wavfile

    from models.tt_dit.utils.video import export_to_video

    video = os.path.join(out_dir, "magi2_t2v.mp4")
    export_to_video(frames, video, fps=int(round(fps)))
    if audio is None:
        return
    wav = os.path.join(out_dir, "magi2_t2v_audio.wav")
    wavfile.write(wav, sample_rate, np.clip(audio, -1, 1).astype(np.float32))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", os.path.join(out_dir, "magi2_t2v_av.mp4")]  # fmt: skip
    subprocess.run(cmd, check=True)


@MESH
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_pipeline_magi2(mesh_device, low_precision, tmp_path):
    """Preview pipeline at the test size: text encoder, 100 preview steps, video and audio decode."""
    out_dir = _output_dir(tmp_path, "low_precision" if low_precision else "lossless")
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), config=Magi2Config(seconds=TEST_SECONDS),
                         text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"), low_precision=low_precision)  # fmt: skip
    text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT])
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    latent, audio_latent = pipe.sample(text, null_text, seed=SEED)
    pipe.transformer.deallocate_weights()
    assert torch.isfinite(latent).all() and torch.isfinite(audio_latent).all()

    pipe.load_vae()
    frames = pipe.decode_video(latent)
    pipe.load_audio_decoder()
    audio = pipe.decode_audio(audio_latent)
    logger.info(f"video {frames.shape}, audio {audio.shape}, timings {pipe.timings}")
    assert frames.shape == (4 * latent.shape[2] - 3, pipe.config.height, pipe.config.width, 3), frames.shape
    assert np.isfinite(audio).all() and audio.shape[1] == 2 and audio.std() > 0
    _write_video(frames, pipe.config.fps, out_dir, audio, pipe.audio_sample_rate)

    mean = _check_frames(frames, out_dir)
    assert mean >= CLIP_FLOOR, f"mean CLIP {mean:.2f} below floor {CLIP_FLOOR}"


@MESH
@pytest.mark.timeout(3600)
def test_pipeline_magi2_refined(mesh_device, tmp_path):
    """Refined pipeline at the test size: preview latent -> refiner (1920x1088, 5 steps, CFG 2) -> TurboVAED at
    25 fps (7 refined latent frames, 25 frames)."""
    refiner_cache = os.environ.get("MAGI2_REFINER_CACHE")
    if not refiner_cache:
        pytest.skip("set MAGI2_REFINER_CACHE (test_build_refiner_cache writes it)")
    out_dir = _output_dir(tmp_path, "refined")
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), config=Magi2Config(seconds=TEST_SECONDS),
                         text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))  # fmt: skip
    text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT])
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    latent, _ = pipe.sample(text, null_text, seed=SEED)
    pipe.transformer.deallocate_weights()

    pipe.load_refiner(refiner_cache)
    refined = pipe.refine(latent, text, null_text, seed=SEED)
    pipe.refiner.deallocate_weights()
    logger.info(f"refined latent {tuple(refined.shape)}: std {refined.std():.3f} (preview {latent.std():.3f})")
    assert tuple(refined.shape[2:]) == pipe.refiner_latent_shape(latent.shape[2]) and torch.isfinite(refined).all()

    pipe.load_vae()
    frames = pipe.decode_video(refined)
    rc = pipe.refiner_config
    assert frames.shape == (4 * refined.shape[2] - 3, rc.height, rc.width, 3), frames.shape
    _write_video(frames, 2 * pipe.config.fps, out_dir)

    mean = _check_frames(frames, out_dir)
    assert mean >= CLIP_FLOOR, f"mean CLIP {mean:.2f} below floor {CLIP_FLOOR}"


def _reference_scheduler_class():
    """sampler.FlowUniPCMultistepScheduler: the scheduler section of the reference file (it needs only diffusers);
    the rest of sampler.py imports MAGI's distributed infrastructure."""
    from models.tt_dit.tests.models.magi2.reference_shim_vae_magi2 import _code_dir

    with open(os.path.join(_code_dir(), "inference", "pipeline", "sampler.py")) as f:
        src = f.read()
    marker = "# -----------------------------------------------------------------------------\n# Flow UniPC scheduler"
    ns: dict = {"__name__": "magi2_reference_sampler"}
    exec(compile(src[src.index(marker) :], "sampler.py", "exec"), ns)
    return ns["FlowUniPCMultistepScheduler"]


def test_scheduler_matches_reference():
    """flow_unipc_scheduler + set_flow_timesteps against the reference `sampler.FlowUniPCMultistepScheduler` (shift
    7, 100 steps): timesteps, sigmas and a 100-step trajectory with a deterministic stand-in model. No device."""
    ref = _reference_scheduler_class()()
    ref.set_timesteps(100, device="cpu", shift=7.0)
    ours = flow_unipc_scheduler(7.0)
    set_flow_timesteps(ours, 100, 7.0)
    assert torch.equal(ref.timesteps.long(), ours.timesteps.long())
    assert torch.allclose(ref.sigmas.float(), ours.sigmas.float(), atol=1e-6)

    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(1, 48, 4, 8, 8, generator=gen)
    noise = torch.randn(x0.shape, generator=gen)

    def model(x, t):
        return noise - x0 + 0.1 * torch.sin(x * 3 + float(t) / 100)

    xr, xo = noise.clone(), noise.clone()
    for tr, to in zip(ref.timesteps, ours.timesteps):
        xr = ref.step(model(xr, tr), tr, xr, return_dict=False)[0]
        xo = ours.step(model(xo, to), to, xo, return_dict=False)[0]
    diff = float((xr - xo).abs().max())
    logger.info(f"scheduler: 100-step trajectory max |ref - ours| {diff:.3e}")
    assert diff < 1e-4
