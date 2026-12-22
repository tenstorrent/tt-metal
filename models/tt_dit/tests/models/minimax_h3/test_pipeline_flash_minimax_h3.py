# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
from loguru import logger

from models.perf.benchmarking_utils import BenchmarkProfiler

from ....pipelines.minimax_h3.packing import MINIMAX_H3_FPS
from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import (
    FLASH_DEFAULT_FORWARDS,
    FLASH_PATH_ENV,
    FLASH_SUBFOLDERS,
    MiniMaxH3FlashPipeline,
    resolve_flash_dir,
)
from ....pipelines.minimax_h3.policy import align_num_frames
from ....pipelines.minimax_h3.weights_minimax_h3 import WeightsNotFoundError
from ....utils.video import Audio, export_video_audio_yuv
from .common import MESH_4X8_RING, create_fractal_image
from .common_av import (
    CALIBRATED_FOX_PROMPT,
    artifact_dir,
    check_audio_sanity,
    is_host,
    log_pipeline_perf,
    run_warm_generation,
    warm_quietly,
    weights_dir,
)

HEIGHT, WIDTH = 768, 1344
# One case, sized for a 600 s device job: a first-frame 10 s clip at the default grid on the 4x8 galaxy.
DURATION_S = 10
NUM_FORWARDS = FLASH_DEFAULT_FORWARDS
SEED = 0
PROMPT = CALIBRATED_FOX_PROMPT


@pytest.mark.timeout(600)
@pytest.mark.parametrize(("mesh_device", "device_params"), [MESH_4X8_RING], indirect=["mesh_device", "device_params"])
def test_flash_end_to_end(mesh_device, reset_seeds):
    try:
        flash_dir = resolve_flash_dir(FLASH_SUBFOLDERS["t2va"])
    except WeightsNotFoundError as error:
        pytest.skip(f"{error} ({FLASH_PATH_ENV})")

    num_frames = align_num_frames(round(DURATION_S * MINIMAX_H3_FPS))
    num_inference_steps = NUM_FORWARDS + 1

    pipeline = MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        flash_path=flash_dir,
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        # The served warm-up walks every clip length and prompt layout, which alone outlasts a 600 s device job:
        # this case warms only its own request.
        warmup=False,
    )
    request = dict(
        image=create_fractal_image(WIDTH, HEIGHT),
        num_frames=num_frames,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=num_inference_steps,
        seed=SEED,
    )
    # The first call compiles the request's programs and captures the audio decode trace, the second replays that
    # trace once: the timed call is then a repeat request that compiles nothing.
    for _ in range(2):
        warm_quietly(pipeline, PROMPT, warmup_steps=None, **request)
    benchmark_profiler = BenchmarkProfiler()
    output = run_warm_generation(pipeline, PROMPT, **request, profiler=benchmark_profiler)

    log_pipeline_perf(
        benchmark_profiler,
        label="fl2va-flash",
        pipeline=pipeline,
        num_forwards=NUM_FORWARDS,
        width=WIDTH,
        height=HEIGHT,
        num_frames=num_frames,
        fps=MINIMAX_H3_FPS,
        num_inference_steps=num_inference_steps,
        extra_lines=(f"flash {pipeline.flash_subfolder}, {len(pipeline.flash_layout.kept_blocks)} blocks",),
    )

    if is_host():
        mp4 = artifact_dir("h3_flash_artifacts") / f"fl2va_flash_{WIDTH}x{HEIGHT}_{DURATION_S}s_{NUM_FORWARDS}fwd.mp4"
        export_video_audio_yuv(
            output.video,
            str(mp4),
            fps=output.fps,
            audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
        )
        logger.info(f"wrote {mp4}")

    check_audio_sanity(output.audio, sampling_rate=output.sampling_rate, expected_seconds=num_frames / MINIMAX_H3_FPS)
    assert output.video_format == "yuv420", f"asked for yuv420 but the pipeline returned {output.video_format}"
    transformer = pipeline._transformer
    assert transformer.two_time is None and transformer.temb_from_host, "Flash mixes its two times on host"
