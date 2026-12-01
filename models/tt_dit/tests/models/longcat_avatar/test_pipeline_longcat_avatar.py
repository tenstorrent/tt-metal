# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import json
import math
import os
import subprocess
import time

import librosa
import numpy as np
import pytest
import torch
from diffusers.utils import load_image
from loguru import logger

import ttnn

from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....pipelines.longcat_avatar import pipeline_longcat_avatar as pipeline_module
from ....pipelines.longcat_avatar.pipeline_longcat_avatar import LongCatAvatarPipeline, condition_shape
from ....utils.check import assert_quality
from ....utils.test import line_params_req_exact_devices, ring_params_req_exact_devices

CHECKPOINT_DIR = os.environ.get("LONGCAT_AVATAR_DIR", "")
BASE_CHECKPOINT_DIR = os.environ.get("LONGCAT_VIDEO_DIR", "")
EXAMPLE_DIR = os.environ.get("LONGCAT_AVATAR_EXAMPLES", "")
OUTPUT_DIR = os.environ.get("LONGCAT_AVATAR_OUTPUT", "longcat_avatar_out")
CHECK_VAE = os.environ.get("LONGCAT_AVATAR_CHECK_VAE", "0") == "1"
# python of an environment with audio-separator (see separate_vocals.py)
SEPARATOR_PYTHON = os.environ.get("LONGCAT_AVATAR_SEPARATOR_PYTHON", "")
# the example clip opens with about 5 s of music before the speech
AUDIO_START = float(os.environ.get("LONGCAT_AVATAR_AUDIO_START", "5.0"))
CHECK_TRACE = os.environ.get("LONGCAT_AVATAR_CHECK_TRACE", "0") == "1"
CHECK_WHISPER = os.environ.get("LONGCAT_AVATAR_CHECK_WHISPER", "0") == "1"
CHECK_UMT5 = os.environ.get("LONGCAT_AVATAR_CHECK_UMT5", "0") == "1"
FPS = 25
TRACE_REGION_SIZE = 1024 * 1024 * 1024  # two traced DiT phases


def _write_video(path: str, frames: np.ndarray, speech: np.ndarray, sample_rate: int) -> None:
    import av

    speech = speech[: int(len(frames) / FPS * sample_rate)].astype(np.float32)
    with av.open(path, "w") as container:
        video = container.add_stream("libx264", rate=FPS)
        video.height, video.width = frames.shape[1:3]
        video.pix_fmt = "yuv420p"
        video.options = {"crf": "18"}
        audio = container.add_stream("aac", rate=sample_rate, layout="mono")
        for frame in frames:
            container.mux(video.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(video.encode())
        samples = av.AudioFrame.from_ndarray(speech[None], format="flt", layout="mono")
        samples.sample_rate = sample_rate
        container.mux(audio.encode(samples))
        container.mux(audio.encode())


@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**ring_params_req_exact_devices, "trace_region_size": TRACE_REGION_SIZE},
            ttnn.Topology.Ring,
            id="4x8sp1tp0_ring",
        ),
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**line_params_req_exact_devices, "trace_region_size": TRACE_REGION_SIZE},
            ttnn.Topology.Linear,
            id="4x8sp1tp0_line",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("num_frames", [93])
@pytest.mark.parametrize("mode", ["at2v", "ai2v"])
def test_longcat_avatar_pipeline(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    topology: ttnn.Topology,
    num_frames: int,
    mode: str,
) -> None:
    if not (CHECKPOINT_DIR and BASE_CHECKPOINT_DIR and EXAMPLE_DIR):
        pytest.skip("set LONGCAT_AVATAR_DIR, LONGCAT_VIDEO_DIR and LONGCAT_AVATAR_EXAMPLES")

    with open(os.path.join(EXAMPLE_DIR, "single_example_1.json")) as f:
        example = json.load(f)
    audio_path = os.path.join(EXAMPLE_DIR, "single", os.path.basename(example["cond_audio"]["person1"]))
    image = None
    height, width = 480, 832
    if mode == "ai2v":
        image = load_image(os.path.join(EXAMPLE_DIR, "single", os.path.basename(example["cond_image"])))
        height, width = condition_shape(image)

    parallel_config = DiTParallelConfig(
        cfg_parallel=ParallelFactor(mesh_axis=0, factor=1),
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tuple(mesh_device.shape)[tp_axis]),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=tuple(mesh_device.shape)[sp_axis]),
    )
    pipe = LongCatAvatarPipeline(
        mesh_device=mesh_device,
        parallel_config=parallel_config,
        num_links=num_links,
        topology=topology,
        checkpoint_dir=CHECKPOINT_DIR,
        base_checkpoint_dir=BASE_CHECKPOINT_DIR,
        height=height,
        width=width,
        num_frames=num_frames,
    )

    # the conditioning uses the separated vocals and the video keeps the original mix, as upstream does
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    vocals_path = os.path.join(OUTPUT_DIR, os.path.splitext(os.path.basename(audio_path))[0] + "_vocals.wav")
    if not os.path.exists(vocals_path) and SEPARATOR_PYTHON:
        script = os.path.join(os.path.dirname(pipeline_module.__file__), "separate_vocals.py")
        subprocess.run([SEPARATOR_PYTHON, script, CHECKPOINT_DIR, audio_path, vocals_path], check=True)
    if not os.path.exists(vocals_path):
        logger.warning("LONGCAT_AVATAR_SEPARATOR_PYTHON is not set, conditioning on the unseparated audio")
        vocals_path = audio_path

    # upstream pads the speech to the clip length + 1 s before encoding
    sample_rate = 16000
    target = num_frames / FPS + 1.0

    def load(path: str) -> np.ndarray:
        y, _ = librosa.load(path, sr=sample_rate, offset=AUDIO_START, duration=target)
        return np.append(y, np.zeros(max(0, math.ceil(target * sample_rate) - len(y))))

    speech, mix = load(vocals_path), load(audio_path)
    for run in ("cold", "warm"):
        t0 = time.time()
        audio_emb = pipe.audio_windows(pipe.encode_audio(speech, fps=FPS, sample_rate=sample_rate), num_frames)
        logger.info(f"Whisper encode ({run}) {time.time() - t0:.2f} s")

    for run in ("cold", "warm"):
        t0 = time.time()
        prompt_embeds, prompt_mask = pipe.encode_prompt(example["prompt"])
        logger.info(f"umT5 encode ({run}) {time.time() - t0:.2f} s")
    if CHECK_UMT5:
        host_embeds, _ = pipe.encode_prompt(example["prompt"], on_device=False)
        valid = prompt_mask[0].bool()
        logger.info("prompt embedding, device vs host umT5:")
        assert_quality(host_embeds[:, :, valid].float(), prompt_embeds[:, :, valid].float(), pcc=0.99)

    if image is not None:
        for run in ("cold", "warm"):
            t0 = time.time()
            image_latent = pipe.encode_image(image)
            logger.info(f"VAE encode ({run}) {time.time() - t0:.2f} s")
        if CHECK_VAE:
            logger.info("image latent, device vs host VAE encoder:")
            assert_quality(pipe.encode_image(image, on_device=False), image_latent, pcc=0.99)

    def generate(traced: bool, audio_emb: torch.Tensor = audio_emb) -> torch.Tensor:
        if mode == "ai2v":
            return pipe.generate_ai2v(example["prompt"], image, audio_emb, output_type="latent", traced=traced)
        return pipe.generate_at2v(example["prompt"], audio_emb, output_type="latent", traced=traced)

    untraced = generate(traced=False) if CHECK_TRACE else None
    for _ in range(2):  # capture, then replay
        latents = generate(traced=True)
    if untraced is not None:
        assert_quality(untraced, latents, pcc=0.999)
    if CHECK_WHISPER:
        host_emb = pipe.audio_windows(
            pipe.encode_audio(speech, fps=FPS, sample_rate=sample_rate, on_device=False), num_frames
        )
        logger.info("audio embedding, device vs host Whisper:")
        assert_quality(host_emb.float(), audio_emb.float(), pcc=0.99)
        host_latents = generate(traced=True, audio_emb=host_emb)
        logger.info("latents, device vs host Whisper:")
        assert_quality(host_latents, latents, pcc=0.98)
        out = os.path.join(OUTPUT_DIR, f"{mode}_single_example_1_host_whisper.mp4")
        _write_video(out, pipe.decode(host_latents), mix, sample_rate)
    for run in ("cold", "warm"):
        t0 = time.time()
        frames = pipe.decode(latents)
        logger.info(f"VAE decode ({run}) {time.time() - t0:.1f} s")
    assert frames.shape == (num_frames, height, width, 3)

    if CHECK_VAE:
        t0 = time.time()
        expected = pipe.decode_host(latents)
        logger.info(f"host VAE decode {time.time() - t0:.1f} s")
        assert_quality(torch.from_numpy(expected).float(), torch.from_numpy(frames).float(), pcc=0.99)

    out = os.path.join(OUTPUT_DIR, f"{mode}_single_example_1.mp4")
    _write_video(out, frames, mix, sample_rate)
    logger.info(f"wrote {out}")
    pipe.release_traces()
