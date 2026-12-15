# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

import pytest
from loguru import logger
from PIL import Image

from models.perf.benchmarking_utils import BenchmarkProfiler

from ....models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig
from ....pipelines.minimax_h3.packing import MINIMAX_H3_FPS
from ....pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import (
    FLASH_DEFAULT_FORWARDS,
    FLASH_PATH_ENV,
    FLASH_REPO_ID,
    FLASH_SIGMA_GRIDS,
    FLASH_SNAPSHOT,
    FLASH_SUBFOLDERS,
    MiniMaxH3FlashPipeline,
)
from ....pipelines.minimax_h3.policy import align_num_frames
from ....pipelines.minimax_h3.weights_minimax_h3 import WeightsNotFoundError, resolve_snapshot
from ....utils.video import Audio, export_video_audio_yuv
from .common import GALAXY_MESHES, create_fractal_image
from .common_av import (
    CALIBRATED_FOX_PROMPT,
    artifact_dir,
    check_audio_sanity,
    is_host,
    log_pipeline_perf,
    run_warm_generation,
    weights_dir,
)

HEIGHT, WIDTH = 768, 1344
DURATIONS_S = (5, 10, 15)
SEED = 0
PROMPT = CALIBRATED_FOX_PROMPT

NUM_FORWARDS = int(os.environ.get("MINIMAX_H3_FLASH_NFE", FLASH_DEFAULT_FORWARDS))
if NUM_FORWARDS not in FLASH_SIGMA_GRIDS:
    raise ValueError(f"MINIMAX_H3_FLASH_NFE must be one of {sorted(FLASH_SIGMA_GRIDS)}, got {NUM_FORWARDS}")
NUM_INFERENCE_STEPS = NUM_FORWARDS + 1

TASK = os.environ.get("MINIMAX_H3_FLASH_TASK", "fl2va")
TASKS = ("fl2va", "t2va", "ref2va")


@pytest.mark.timeout(10800)
@pytest.mark.parametrize("duration_s", DURATIONS_S, ids=[f"{d}s" for d in DURATIONS_S])
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES, indirect=["mesh_device", "device_params"])
def test_flash_end_to_end(mesh_device, reset_seeds, duration_s):
    if TASK not in TASKS:
        raise ValueError(f"MINIMAX_H3_FLASH_TASK must be one of {TASKS}, got {TASK!r}")
    is_ref2va = TASK == "ref2va"
    pipeline_task = "ref2va" if is_ref2va else "t2va"
    try:
        flash_dir = resolve_snapshot(FLASH_REPO_ID, FLASH_SUBFOLDERS[pipeline_task], **FLASH_SNAPSHOT)
    except WeightsNotFoundError as error:
        pytest.skip(f"{error} ({FLASH_PATH_ENV})")
    keyframe_path = os.environ.get("MINIMAX_H3_FLASH_KEYFRAME")
    if TASK == "fl2va" and not keyframe_path:
        pytest.skip("set MINIMAX_H3_FLASH_KEYFRAME to the conditioning image for the fl2va task")

    weights = weights_dir("text_encoder", "vae", "audio_vae")
    keyframe = Image.open(keyframe_path).convert("RGB") if TASK == "fl2va" else None
    conditioning = (
        {"references": [MiniMaxH3Reference(image=create_fractal_image(1024, 1024))]}
        if is_ref2va
        else ({"image": keyframe} if keyframe is not None else {})
    )
    num_frames = align_num_frames(round(duration_s * MINIMAX_H3_FPS))

    sol_config = MiniMaxH3SolConfig.from_env()
    # Sol-Attn runs on the eager bucketed denoise path only.
    sol_kwargs = {"sol_config": sol_config, "dynamic_length": False, "trace_denoise": False} if sol_config else {}
    pipeline = MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights,
        flash_path=flash_dir,
        task=pipeline_task,
        dit_fsdp=None if is_ref2va else False,
        vae_output_type="yuv420",
        **sol_kwargs,
    )
    generation = {
        **conditioning,
        "num_frames": num_frames,
        "height": HEIGHT,
        "width": WIDTH,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "seed": SEED,
    }

    with pipeline.quiet():
        pipeline(PROMPT, **generation)

    benchmark_profiler = BenchmarkProfiler()
    output = run_warm_generation(pipeline, PROMPT, **generation, profiler=benchmark_profiler, warmup_steps=None)

    logger.info(
        f"densified linears: {'none, weights from cache' if pipeline.densified_linears is None else pipeline.densified_linears}"
    )
    log_pipeline_perf(
        benchmark_profiler,
        label=f"{TASK}-flash",
        pipeline=pipeline,
        num_forwards=NUM_FORWARDS,
        width=WIDTH,
        height=HEIGHT,
        num_frames=num_frames,
        fps=MINIMAX_H3_FPS,
        num_inference_steps=NUM_INFERENCE_STEPS,
        extra_lines=(f"flash {pipeline.flash_subfolder}, {len(pipeline.flash_layout.kept_blocks)} blocks",),
    )

    if is_host():
        mp4 = artifact_dir("h3_flash_artifacts") / f"{TASK}_flash_{WIDTH}x{HEIGHT}_{duration_s}s_{NUM_FORWARDS}fwd.mp4"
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
    assert transformer.temb_from_host and transformer.two_time is None, "Flash temb must come from the host"
