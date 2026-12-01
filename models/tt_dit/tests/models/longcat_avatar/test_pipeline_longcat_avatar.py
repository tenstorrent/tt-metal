# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import json
import math
import os
import time

import librosa
import numpy as np
import pytest
import torch
from loguru import logger

import ttnn

from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....pipelines.longcat_avatar.pipeline_longcat_avatar import LongCatAvatarPipeline
from ....utils.check import assert_quality
from ....utils.test import line_params_req_exact_devices, ring_params_req_exact_devices

CHECKPOINT_DIR = os.environ.get("LONGCAT_AVATAR_DIR", "")
BASE_CHECKPOINT_DIR = os.environ.get("LONGCAT_VIDEO_DIR", "")
EXAMPLE_DIR = os.environ.get("LONGCAT_AVATAR_EXAMPLES", "")
OUTPUT_DIR = os.environ.get("LONGCAT_AVATAR_OUTPUT", "longcat_avatar_out")
CHECK_VAE = os.environ.get("LONGCAT_AVATAR_CHECK_VAE", "0") == "1"
FPS = 25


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
        pytest.param((4, 8), 1, 0, 2, ring_params_req_exact_devices, ttnn.Topology.Ring, id="4x8sp1tp0_ring"),
        pytest.param((4, 8), 1, 0, 2, line_params_req_exact_devices, ttnn.Topology.Linear, id="4x8sp1tp0_line"),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("num_frames", [93])
def test_longcat_avatar_pipeline_at2v(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    topology: ttnn.Topology,
    num_frames: int,
) -> None:
    if not (CHECKPOINT_DIR and BASE_CHECKPOINT_DIR and EXAMPLE_DIR):
        pytest.skip("set LONGCAT_AVATAR_DIR, LONGCAT_VIDEO_DIR and LONGCAT_AVATAR_EXAMPLES")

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
        num_frames=num_frames,
    )

    with open(os.path.join(EXAMPLE_DIR, "single_example_1.json")) as f:
        example = json.load(f)
    audio_path = os.path.join(EXAMPLE_DIR, "single", os.path.basename(example["cond_audio"]["person1"]))

    # upstream pads the speech to the clip length + 1 s before encoding; vocal separation is not applied here
    sample_rate = 16000
    speech, _ = librosa.load(audio_path, sr=sample_rate)
    target = num_frames / FPS + 1.0
    speech = np.append(speech, np.zeros(max(0, math.ceil((target - len(speech) / sample_rate) * sample_rate))))
    audio_emb = pipe.audio_windows(pipe.encode_audio(speech, fps=FPS, sample_rate=sample_rate), num_frames)

    latents = pipe.generate_at2v(example["prompt"], audio_emb, output_type="latent")
    for run in ("cold", "warm"):
        t0 = time.time()
        frames = pipe.decode(latents)
        logger.info(f"VAE decode ({run}) {time.time() - t0:.1f} s")
    assert frames.shape == (num_frames, 480, 832, 3)

    if CHECK_VAE:
        t0 = time.time()
        expected = pipe.decode_host(latents)
        logger.info(f"host VAE decode {time.time() - t0:.1f} s")
        assert_quality(torch.from_numpy(expected).float(), torch.from_numpy(frames).float(), pcc=0.99)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, "at2v_single_example_1.mp4")
    _write_video(out, frames, speech, sample_rate)
    logger.info(f"wrote {out}")
