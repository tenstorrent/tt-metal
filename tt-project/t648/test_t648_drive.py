# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t648 device driver (copied into the worktree for one broker job, removed after; never committed to the code branch).

One pipeline per job, several seeds, so an on/off arm pays model load and warmup once:
  turbo: test_turbo_end_to_end's pipeline and request (fl2va 768p, Turbo 4-step v1.3 adapter, 5 s), a quiet warm
         gen at the first seed, then one gen per seed in T648_SEEDS.
  eros : sulphur's 10Eros H3 serve (h3r.py / worker.build_h3_pipeline): t2va, yuv420, warmup=False, a quiet 3-step
         shape warm, then one 9-step 124-frame 768x1344 gen per seed (H3_TRANSFORMER_FILE, comfy_pruned).
Each gen writes T648_OUT/<cell>_s<seed>.mp4; the pipeline logs its own "denoise breakdown" per gen.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3.packing import MINIMAX_H3_FPS
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.pipelines.minimax_h3.policy import align_num_frames
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import CALIBRATED_FOX_PROMPT, weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

SEEDS = [int(s) for s in os.environ.get("T648_SEEDS", "0,1,2").split(",")]
OUT = Path(os.environ.get("T648_OUT", "/tmp/t648"))
EROS_PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)


def _write(output, name):
    OUT.mkdir(parents=True, exist_ok=True)
    mp4 = OUT / f"{name}.mp4"
    export_video_audio_yuv(
        output.video, str(mp4), fps=output.fps, audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate)
    )
    logger.info(f"t648 wrote {mp4}")


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t648_turbo(mesh_device):
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        lora_path=os.environ["MINIMAX_H3_TURBO_LORA_PATH"],
        video_shift=6.0,
        audio_shift=3.0,
    )
    request = dict(
        image=Image.open(os.environ["MINIMAX_H3_TURBO_KEYFRAME"]).convert("RGB"),
        num_frames=align_num_frames(round(5 * MINIMAX_H3_FPS)),
        height=768,
        width=1344,
        num_inference_steps=5,
    )
    with pipeline.quiet():
        pipeline(CALIBRATED_FOX_PROMPT, seed=SEEDS[0], **request)
    for seed in SEEDS:
        logger.info(f"t648 gen turbo seed={seed}")
        _write(pipeline(CALIBRATED_FOX_PROMPT, seed=seed, **request), f"turbo_s{seed}")


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t648_eros(mesh_device):
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    request = dict(num_frames=124, height=768, width=1344)
    with pipeline.quiet():
        pipeline(EROS_PROMPT, num_inference_steps=3, seed=SEEDS[0], **request)
    for seed in SEEDS:
        logger.info(f"t648 gen eros seed={seed}")
        _write(pipeline(EROS_PROMPT, num_inference_steps=9, seed=seed, **request), f"eros_s{seed}")
