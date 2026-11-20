# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""t2va pipeline wall-clock at the published working points, via `BenchmarkProfiler`.

`ENABLE_USER_INPUT=1` opens a prompt / aspect / duration loop after the measured generation.
"""

from __future__ import annotations

import dataclasses
import os

import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.common.utility_functions import is_blackhole
from models.perf.benchmarking_utils import BenchmarkProfiler

from ....pipelines.minimax_h3.packing import MINIMAX_H3_FPS, resolve_canvas_size
from ....pipelines.minimax_h3.packing_ref2va import (
    MiniMaxH3Reference,
    decode_reference_audio,
    reference_from_video_file,
)
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from ....pipelines.minimax_h3.policy import align_num_frames, get_num_frames
from .common import GALAXY_MESHES, create_fractal_image, create_fractal_video
from .common_av import (
    CALIBRATED_FOX_PROMPT,
    artifact_dir,
    assert_generation_ok,
    frames_for_export,
    is_host,
    log_pipeline_perf,
    pretest_user_repl,
    read_user_reference_spec,
    run_user_generations,
    run_user_ref_generations,
    run_warm_generation,
    weights_dir,
    write_artifacts,
)

NUM_INFERENCE_STEPS = 50
SEED = 0

# The published working points; `resolve_canvas_size` derives each canvas (e.g. 21:9 -> 672x1536).
ASPECT_RATIOS = [(21, 9), (16, 9), (4, 3), (1, 1), (3, 4), (9, 16)]
DURATIONS_S = [5, 10, 15]

PROMPT = CALIBRATED_FOX_PROMPT

SWEEP = [
    pytest.param(ratio, seconds, id=f"{ratio[0]}x{ratio[1]}_{seconds}s")
    for seconds in DURATIONS_S
    for ratio in ASPECT_RATIOS
]


@pytest.mark.timeout(7200)
@pytest.mark.parametrize(("aspect_ratio", "duration_s"), SWEEP)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES, indirect=["mesh_device", "device_params"])
def test_t2va_performance(mesh_device, reset_seeds, aspect_ratio, duration_s):
    pretest_user_repl()
    weights = weights_dir("transformer", "text_encoder", "vae", "audio_vae")
    prompt = PROMPT

    HEIGHT, WIDTH = resolve_canvas_size(*aspect_ratio)
    NUM_FRAMES = get_num_frames(duration_s)
    if is_host():
        logger.info(f"working point: {aspect_ratio[0]}:{aspect_ratio[1]} -> {WIDTH}x{HEIGHT}, {NUM_FRAMES} frames")

    if is_host() and not os.environ.get("TT_DIT_CACHE_DIR"):
        logger.warning(
            "TT_DIT_CACHE_DIR is unset, so every weight load reads safetensors. Prepares are excluded "
            "from the total either way, but the run will take far longer than the reported compute."
        )

    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights,
        vae_output_type="yuv420",
    )

    benchmark_profiler = BenchmarkProfiler()
    output = run_warm_generation(
        pipeline,
        prompt,
        num_frames=NUM_FRAMES,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        seed=SEED,
        profiler=benchmark_profiler,
    )

    expected_frames = align_num_frames(NUM_FRAMES)
    assert_generation_ok(output, expected_frames)

    num_forwards = NUM_INFERENCE_STEPS - 1
    log_pipeline_perf(
        benchmark_profiler,
        label="t2va",
        pipeline=pipeline,
        num_forwards=num_forwards,
        width=WIDTH,
        height=HEIGHT,
        num_frames=expected_frames,
        fps=MINIMAX_H3_FPS,
        aspect_ratio=aspect_ratio,
        num_inference_steps=NUM_INFERENCE_STEPS,
    )
    if ttnn.using_distributed_env():
        ttnn.distributed_context_barrier()
    if is_host():
        artifacts = artifact_dir("h3_t2va_artifacts")
        stem = f"t2va_{aspect_ratio[0]}x{aspect_ratio[1]}_{WIDTH}x{HEIGHT}_{duration_s}s"
        frames = frames_for_export(output)
        write_artifacts(frames, output.audio.cpu().numpy(), output.sampling_rate, artifacts, stem=stem)

    run_user_generations(
        pipeline,
        default_aspect_ratio=aspect_ratio,
        default_duration_s=duration_s,
        num_inference_steps=NUM_INFERENCE_STEPS,
        seed=SEED,
    )

    pipeline.release_traces()


# --------------------------------------------------------------------- fl2va perf

FL2VA_ASPECT_RATIO = (16, 9)
FL2VA_DURATIONS_S = [5, 10, 15]


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("duration_s", FL2VA_DURATIONS_S, ids=[f"{s}s" for s in FL2VA_DURATIONS_S])
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES, indirect=["mesh_device", "device_params"])
def test_fl2va_performance(mesh_device, reset_seeds, duration_s):
    """fl2va wall-clock with a fractal first and last keyframe, so it needs no earlier t2va artifact."""
    weights = weights_dir("transformer", "text_encoder", "vae", "audio_vae")
    prompt = PROMPT
    aspect_ratio = FL2VA_ASPECT_RATIO

    HEIGHT, WIDTH = resolve_canvas_size(*aspect_ratio)
    NUM_FRAMES = get_num_frames(duration_s)
    keyframe = create_fractal_image(WIDTH, HEIGHT)
    if is_host():
        logger.info(f"working point: {aspect_ratio[0]}:{aspect_ratio[1]} -> {WIDTH}x{HEIGHT}, {NUM_FRAMES} frames")

    if is_host() and not os.environ.get("TT_DIT_CACHE_DIR"):
        logger.warning(
            "TT_DIT_CACHE_DIR is unset, so every weight load reads safetensors. Prepares are excluded "
            "from the total either way, but the run will take far longer than the reported compute."
        )

    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights,
        vae_output_type="yuv420",
    )

    benchmark_profiler = BenchmarkProfiler()
    output = run_warm_generation(
        pipeline,
        prompt,
        image=keyframe,
        last_image=keyframe,
        num_frames=NUM_FRAMES,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        seed=SEED,
        profiler=benchmark_profiler,
    )

    expected_frames = align_num_frames(NUM_FRAMES)
    assert_generation_ok(output, expected_frames)

    log_pipeline_perf(
        benchmark_profiler,
        label="fl2va",
        pipeline=pipeline,
        num_forwards=NUM_INFERENCE_STEPS - 1,
        width=WIDTH,
        height=HEIGHT,
        num_frames=expected_frames,
        fps=MINIMAX_H3_FPS,
        aspect_ratio=aspect_ratio,
        num_inference_steps=NUM_INFERENCE_STEPS,
        extra_lines=("Conditioning: first+last anchors",),
    )
    if ttnn.using_distributed_env():
        ttnn.distributed_context_barrier()
    if is_host():
        artifacts = artifact_dir("h3_fl2va_perf_artifacts")
        stem = f"fl2va_{aspect_ratio[0]}x{aspect_ratio[1]}_{WIDTH}x{HEIGHT}_{duration_s}s"
        frames = frames_for_export(output)
        write_artifacts(frames, output.audio.cpu().numpy(), output.sampling_rate, artifacts, stem=stem)

    pipeline.release_traces()


# --------------------------------------------------------------------- ref2va perf

REF2VA_ASPECT_RATIO = (16, 9)
REF2VA_DURATIONS_S = [5, 10, 15]
REF2VA_DURATION_S = REF2VA_DURATIONS_S[0]  # the REPL's default duration


# Wormhole runs untraced and unbucketed.
# - The Wormhole preset is non-coresident, so the pipeline drops tracing anyway.
# - Bucketing binds the whole ladder up front; the largest bucket OOMs on Wormhole's 12 GB chips. TODO: Fix
# A traced denoise needs the persistent CCL buffers (the pipeline asserts it), and the 4x8 preset turns them off.
# REF2VA_PRESET_DEFAULTS=1 keeps the mesh preset's own mode (dynamic length, untraced), which needs less DRAM: the
# bucketed, traced mode does not fit a DRAM-harvested chip (7 of 8 banks) at 15 s.
REF2VA_SERVING_FLAGS = (
    dict(trace_denoise=True, bucket_denoise=True, use_persistent_ccl_buffers=True)
    if is_blackhole() and os.environ.get("REF2VA_PRESET_DEFAULTS") != "1"
    else {}
)
REF2VA_REFERENCE_SETS = ["image", "video_with_sound", "mixed"]

# A real clip for the video reference sets; unset, they use a synthetic fractal clip.
REFERENCE_PATH = os.environ.get("REFERENCE_PATH")

# ref2va's taps=3 video encoder clashes with the default L1 pool, so it runs a smaller L1_SMALL.
_REF2VA_L1_SMALL = 16384
REF2VA_MESHES = [
    pytest.param(shape, {**params, "l1_small_size": _REF2VA_L1_SMALL}, id=param.id, marks=param.marks)
    for param in GALAXY_MESHES
    for shape, params in [param.values]
]


def _reference_video(width: int, height: int, duration_s: float) -> MiniMaxH3Reference:
    """The clip at `REFERENCE_PATH` when set, else a synthetic fractal clip at the canvas size."""
    if REFERENCE_PATH is None:
        return create_fractal_video(width, height, duration_s)
    if not os.path.isfile(REFERENCE_PATH):
        pytest.fail(f"REFERENCE_PATH={REFERENCE_PATH} is not a file")
    return reference_from_video_file(REFERENCE_PATH)


def ref2va_references(ref_set: str, width: int, height: int, duration_s: float) -> list[MiniMaxH3Reference]:
    """The references the ref2va perf run packs, per `REF2VA_REFERENCE_SETS` entry."""
    if ref_set == "image":
        return [MiniMaxH3Reference(image=create_fractal_image(512, 512))]
    if ref_set == "video_with_sound":
        return [_reference_video(width, height, duration_s)]
    if ref_set == "mixed":
        sounded = _reference_video(width, height, duration_s)
        return [
            MiniMaxH3Reference(image=create_fractal_image(512, 512)),
            dataclasses.replace(sounded, audio=None, sample_rate=None),
            MiniMaxH3Reference(audio=sounded.audio, sample_rate=sounded.sample_rate),
        ]
    raise ValueError(ref_set)


def read_user_input(
    default_num_steps: int = NUM_INFERENCE_STEPS,
) -> tuple[str, list[MiniMaxH3Reference], tuple[int, int], float, int] | None:
    """An interactively entered `(prompt, references, aspect_ratio, duration_s, num_steps)` request.

    None when ENABLE_USER_INPUT is unset or the entry is aborted, which stops the REPL loop.
    """
    spec = read_user_reference_spec(REF2VA_ASPECT_RATIO, REF2VA_DURATION_S, default_num_steps)
    if not spec:
        return None
    references: list[MiniMaxH3Reference] = []
    for path in spec.get("image", []):
        references.append(MiniMaxH3Reference(image=Image.open(path).convert("RGB")))
    for path in spec.get("audio", []):
        waveform, sample_rate = decode_reference_audio(path)
        references.append(MiniMaxH3Reference(audio=waveform, sample_rate=sample_rate))
    for path in spec.get("video", []):
        references.append(reference_from_video_file(path))
    return (
        spec["prompt"],
        references,
        (int(spec["aspect"][0]), int(spec["aspect"][1])),
        float(spec["duration_s"]),
        int(spec["num_steps"]),
    )


@pytest.mark.timeout(10800)
@pytest.mark.parametrize("ref_set", REF2VA_REFERENCE_SETS, ids=REF2VA_REFERENCE_SETS)
@pytest.mark.parametrize("duration_s", REF2VA_DURATIONS_S, ids=[f"{s}s" for s in REF2VA_DURATIONS_S])
@pytest.mark.parametrize(("mesh_device", "device_params"), REF2VA_MESHES, indirect=["mesh_device", "device_params"])
def test_ref2va_performance(mesh_device, reset_seeds, duration_s, ref_set):
    pretest_user_repl()
    weights = weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae")
    prompt = PROMPT
    aspect_ratio = REF2VA_ASPECT_RATIO

    HEIGHT, WIDTH = resolve_canvas_size(*aspect_ratio)
    NUM_FRAMES = get_num_frames(duration_s)
    references = ref2va_references(ref_set, WIDTH, HEIGHT, duration_s)
    if is_host():
        kinds = ", ".join(reference.kind for reference in references)
        logger.info(f"working point: {aspect_ratio[0]}:{aspect_ratio[1]} -> {WIDTH}x{HEIGHT}, {NUM_FRAMES} frames")
        logger.info(f"references ({len(references)}): {kinds}")

    if is_host() and not os.environ.get("TT_DIT_CACHE_DIR"):
        logger.warning(
            "TT_DIT_CACHE_DIR is unset, so every weight load reads safetensors. Prepares are excluded "
            "from the total either way, but the run will take far longer than the reported compute."
        )

    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights,
        task="ref2va",
        dit_fsdp=True,
        vae_output_type="yuv420",
        **REF2VA_SERVING_FLAGS,
    )

    benchmark_profiler = BenchmarkProfiler()
    output = run_warm_generation(
        pipeline,
        prompt,
        references=references,
        num_frames=NUM_FRAMES,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        seed=SEED,
        profiler=benchmark_profiler,
    )

    expected_frames = align_num_frames(NUM_FRAMES)
    assert_generation_ok(output, expected_frames)

    num_forwards = NUM_INFERENCE_STEPS - 1
    log_pipeline_perf(
        benchmark_profiler,
        label="ref2va",
        pipeline=pipeline,
        num_forwards=num_forwards,
        width=WIDTH,
        height=HEIGHT,
        num_frames=expected_frames,
        fps=MINIMAX_H3_FPS,
        aspect_ratio=aspect_ratio,
        num_inference_steps=NUM_INFERENCE_STEPS,
        extra_lines=(f"L1 Small Size: {_REF2VA_L1_SMALL}",),
    )
    if ttnn.using_distributed_env():
        ttnn.distributed_context_barrier()
    if is_host():
        artifacts = artifact_dir("h3_ref2va_perf_artifacts")
        stem = f"ref2va_{ref_set}_{aspect_ratio[0]}x{aspect_ratio[1]}_{WIDTH}x{HEIGHT}_{duration_s}s"
        frames = frames_for_export(output)
        write_artifacts(frames, output.audio.cpu().numpy(), output.sampling_rate, artifacts, stem=stem)

    run_user_ref_generations(
        pipeline,
        read_user_input,
        seed=SEED,
    )

    pipeline.release_traces()
