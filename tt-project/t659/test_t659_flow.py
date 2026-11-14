# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t659 device driver (copied into the tree for one broker job, removed after; never committed to the code branch).

ltx-server's H3 serve flow (worker.build_h3_pipeline + h3_shape_warm, f202's version), written in our own tree:
create_pipeline(t2va, yuv420, warmup=False: run_warmup without H3_WARMUP=full), one shape warm gen with
trace_audio off (its untraced decode runs inside the pipeline's transient CCL scope, which frees the audio CCL
buffers the vocoder recorded), no release (nothing new compiled, so _h3_guard_audio_trace releases nothing), then
the served gen with trace_audio back on: a traced audio decode over the stale record. 124 frames, 768x1344, 4x8,
10Eros 9 steps (as sulphur serves it). On 649f52ce79a the served gen raises "audio CCL buffer ... is not prepared".
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ.get("T659_OUT", "/tmp/t659"))
WARM_PROMPT = "A calm lake at dawn, mist over the water, birds calling in the distance"
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t659_flow(mesh_device):
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    assert pipeline.trace_audio, "the 4x8 preset must trace the audio decode"
    request = dict(num_frames=124, height=768, width=1344, num_inference_steps=9, seed=0)
    pipeline.trace_audio = False
    logger.info("t659 shape warm gen, trace_audio off")
    with pipeline.quiet():
        pipeline(WARM_PROMPT, **request)
    pipeline.trace_audio = True
    logger.info("t659 served gen, trace_audio on (no release)")
    out = pipeline(PROMPT, **request)
    audio = torch.as_tensor(out.audio[0])
    assert audio.numel() > 0 and torch.isfinite(audio).all() and audio.abs().max() > 0, "served audio empty or bad"
    OUT.mkdir(parents=True, exist_ok=True)
    mp4 = OUT / "flow_s0.mp4"
    export_video_audio_yuv(out.video, str(mp4), fps=out.fps, audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
    logger.info(f"t659 wrote {mp4}")
    logger.info("t659 second served gen, replays the audio trace")
    again = pipeline(PROMPT, **request)
    assert torch.equal(torch.as_tensor(again.audio[0]), audio), "audio trace replay differs from its capture gen"
    logger.info("t659 replay audio bit-identical")
