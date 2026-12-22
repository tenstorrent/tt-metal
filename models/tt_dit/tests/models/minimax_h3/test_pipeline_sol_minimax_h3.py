# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end MiniMax-H3 pipeline verification for unified Sol-Attn (`ttnn.transformer.sol_ring_sdpa`).

Default tests run the calibrated 5 s 768p (1344x768, 124 frames, 50 steps) working point with `warmup=False`
so every test finishes well under the 15-minute test budget (model load included) while keeping the model's
exact sampling schedule (50 steps, trained resolution, calibrated fox prompt, seed 0). Full 10 s / 15 s
durations are opt-in via `MINIMAX_H3_SOL_RUN_LONG=1`.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.perf.benchmarking_utils import BenchmarkProfiler

from ....models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig
from ....pipelines.minimax_h3.packing import MINIMAX_H3_FPS, resolve_canvas_size
from ....pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from ....pipelines.minimax_h3.policy import align_num_frames, get_num_frames
from ....utils.test import ring_params_8k_req_exact_devices
from ..wan2_2.common import check_output_sanity
from .common import MESH_4X8_RING, create_fractal_image
from .common_av import (
    CALIBRATED_FOX_PROMPT,
    VBENCH_PYTHON,
    artifact_dir,
    check_audio_sanity,
    check_av_sync,
    check_spatial_seams,
    check_written_file,
    gate_clip,
    gate_vbench,
    is_host,
    log_pipeline_perf,
    log_spectral_flatness,
    run_warm_generation,
    to_uint8_frames,
    weights_dir,
    write_artifacts,
)
from .test_pipeline_fl2va_minimax_h3 import ANCHOR_PCC_FLOOR, check_keyframe_anchor, check_tile_boundary_gradient
from .test_pipeline_minimax_h3 import CLIP_THRESHOLD, VBENCH_THRESHOLDS
from .test_pipeline_ref2va_minimax_h3 import (
    PROMPT as REF2VA_PROMPT,
    REF2VA_CLIP_THRESHOLD,
    REF2VA_VBENCH_THRESHOLDS,
)

HEIGHT, WIDTH = 768, 1344
NUM_INFERENCE_STEPS = 50
SEED = 0
PROMPT = CALIBRATED_FOX_PROMPT
RUNG_5S_16X9 = 37888

_BH_ONLY = MESH_4X8_RING.marks
_L1_SMALL_DEFAULT = 65536
_L1_SMALL_REF2VA = 16384
# Single 5 s rung of 50 DiT layers needs ~350 MB of trace command space.
_RING_8K_SOL_TRACE = {
    **ring_params_8k_req_exact_devices,
    "trace_region_size": 450_000_000,
    "l1_small_size": _L1_SMALL_DEFAULT,
}
_RING_8K_REF2VA = {
    **ring_params_8k_req_exact_devices,
    "l1_small_size": _L1_SMALL_REF2VA,
}

MESH_4X8_SOL_EAGER = [MESH_4X8_RING]
MESH_4X8_SOL_TRACED = [pytest.param((4, 8), _RING_8K_SOL_TRACE, id="4x8_traced", marks=_BH_ONLY)]
MESH_4X8_SOL_REF2VA = [pytest.param((4, 8), _RING_8K_REF2VA, id="4x8_ref2va", marks=_BH_ONLY)]


def _sol_artifact_dir() -> Path:
    explicit = os.environ.get("H3_SOL_ARTIFACT_DIR")
    if explicit:
        directory = Path(explicit)
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    return artifact_dir("h3_sol_artifacts")


def _save_keyframes(frames: np.ndarray, directory: Path, stem: str) -> list[str]:
    num_frames = frames.shape[0]
    indices = sorted({0, min(17, num_frames - 1), num_frames // 2, num_frames - 1})
    saved = []
    for idx in indices:
        path = directory / f"{stem}_frame_{idx}.png"
        Image.fromarray(frames[idx]).save(path)
        saved.append(str(path))
    return saved


def _measure_real_weight_density(pipeline: MiniMaxH3Pipeline, prompt: str, **gen_kwargs) -> float | None:
    """Run one 2-step probe with `report_density=True` to record actual kept block density on real weights."""
    transformer = pipeline._transformer
    if pipeline.sol_config is None or transformer.sol_state is None:
        return None
    orig_cfg = pipeline.sol_config
    probe_cfg = dataclasses.replace(orig_cfg, report_density=True)
    layer_densities: list[float] = []
    orig_layer_cfgs = [block.attn.sol_config for block in transformer.transformer_blocks]
    try:
        for block in transformer.transformer_blocks:
            block.attn.sol_config = probe_cfg
        pipeline.sol_config = probe_cfg
        with pipeline.quiet():
            pipeline(prompt, num_inference_steps=2, seed=SEED, **gen_kwargs)
        if transformer.sol_state.last_density is not None:
            layer_densities.append(float(transformer.sol_state.last_density))
    finally:
        pipeline.sol_config = orig_cfg
        for block, cfg in zip(transformer.transformer_blocks, orig_layer_cfgs):
            block.attn.sol_config = cfg
        transformer.sol_state.release()
    return layer_densities[-1] if layer_densities else None


def _run_vbench_if_enabled(paths: dict, prompt: str, thresholds: dict, stem: str) -> dict[str, float] | None:
    run_vbench_env = os.environ.get("RUN_VBENCH", "auto").strip().lower()
    if run_vbench_env in ("0", "false", "no"):
        return None
    if run_vbench_env == "auto" and not VBENCH_PYTHON.is_file():
        logger.info(f"{stem}: VBench env not present at {VBENCH_PYTHON}; skipping optional VBench check")
        return None
    return gate_vbench(paths, prompt, thresholds, stem)


def _run_t2va_case(
    mesh_device,
    *,
    stem: str,
    sol_config: MiniMaxH3SolConfig | None,
    duration_s: int = 5,
    trace_denoise: bool = False,
    bucket_denoise: bool | None = None,
    bucket_ladder: tuple[int, ...] | None = None,
    dynamic_length: bool | None = None,
    probe_density: bool = False,
) -> dict:
    pytest.importorskip("open_clip", reason="CLIP gate requires open_clip")
    t_start = time.perf_counter()
    weights = weights_dir("transformer", "text_encoder", "vae", "audio_vae")
    artifacts = _sol_artifact_dir()
    height, width = resolve_canvas_size(16, 9)
    num_frames = get_num_frames(duration_s)
    expected_frames = align_num_frames(num_frames)

    create_kwargs: dict = dict(
        mesh_device=mesh_device,
        weights_dir=weights,
        vae_output_type="float",
        warmup=False,
        trace_audio=False,
        sol_config=sol_config,
    )
    if trace_denoise:
        create_kwargs["trace_denoise"] = True
        create_kwargs["bucket_denoise"] = True if bucket_denoise is None else bucket_denoise
        if bucket_ladder is not None:
            create_kwargs["bucket_ladder"] = bucket_ladder
        create_kwargs["dynamic_length"] = False
        create_kwargs["use_persistent_ccl_buffers"] = True
    elif dynamic_length is not None:
        create_kwargs["dynamic_length"] = dynamic_length

    t_load0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(**create_kwargs)
    t_load = time.perf_counter() - t_load0

    metrics: dict = {
        "stem": stem,
        "duration_s": duration_s,
        "width": width,
        "height": height,
        "num_frames": expected_frames,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "seed": SEED,
        "sol_config": dataclasses.asdict(sol_config) if sol_config is not None else None,
        "trace_denoise": pipeline.trace_denoise,
        "dynamic_length": pipeline.dynamic_length,
        "load_s": round(t_load, 2),
    }

    try:
        if trace_denoise:
            # With warmup=False, one 2-step eager pass compiles programs and marks the rung warm so
            # run_warm_generation's warmup pass captures the trace and the measured 50-step run is pure replay.
            with pipeline.quiet():
                pipeline(
                    PROMPT,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                    num_inference_steps=2,
                    seed=SEED,
                )
        profiler = BenchmarkProfiler()
        t_gen0 = time.perf_counter()
        output = run_warm_generation(
            pipeline,
            PROMPT,
            num_frames=num_frames,
            height=height,
            width=width,
            num_inference_steps=NUM_INFERENCE_STEPS,
            seed=SEED,
            profiler=profiler,
            warmup_steps=3,
        )
        t_gen_with_warm = time.perf_counter() - t_gen0

        num_forwards = NUM_INFERENCE_STEPS - 1
        log_pipeline_perf(
            profiler,
            label=stem,
            pipeline=pipeline,
            num_forwards=num_forwards,
            width=width,
            height=height,
            num_frames=expected_frames,
            fps=MINIMAX_H3_FPS,
            aspect_ratio=(16, 9),
            num_inference_steps=NUM_INFERENCE_STEPS,
        )

        frames = to_uint8_frames(output)
        check_output_sanity(frames, num_frames=expected_frames, height=height, width=width, log=True)
        check_audio_sanity(
            output.audio,
            sampling_rate=output.sampling_rate,
            expected_seconds=expected_frames / MINIMAX_H3_FPS,
        )
        sync = check_av_sync(frames, output.audio, sampling_rate=output.sampling_rate, fps=MINIMAX_H3_FPS)
        audio_spec = log_spectral_flatness(output.audio, sampling_rate=output.sampling_rate)

        ratio = pipeline.vae_config.spatial_compression_ratio
        (y_starts, _, _), (x_starts, _, _) = pipeline.vae.decode_tile_grid(height // ratio, width // ratio)
        seams = check_spatial_seams(frames, vertical_boundaries=x_starts[1:], horizontal_boundaries=y_starts[1:])

        kept_density = None
        if probe_density and sol_config is not None and not trace_denoise:
            kept_density = _measure_real_weight_density(
                pipeline,
                PROMPT,
                num_frames=num_frames,
                height=height,
                width=width,
            )
            if kept_density is not None:
                logger.info(f"{stem}: real-weight kept block density (last layer probe) = {kept_density:.4f}")

        if is_host():
            paths = write_artifacts(frames, output.audio.cpu().numpy(), output.sampling_rate, artifacts, stem=stem)
            check_written_file(paths, expected_frames, height=height, width=width)
            keyframes = _save_keyframes(frames, artifacts, stem)
            clip_scores = gate_clip(frames, PROMPT, CLIP_THRESHOLD, stem)
            logger.info(
                f"{stem} CLIP mean={clip_scores['mean']:.2f} min={clip_scores['min']:.2f} "
                f"max={clip_scores['max']:.2f} (bar >= {CLIP_THRESHOLD})"
            )
            vbench_scores = _run_vbench_if_enabled(paths, PROMPT, VBENCH_THRESHOLDS, stem)

            for key, step in (
                ("encoder_s", "encoder"),
                ("denoising_s", "denoising"),
                ("vae_s", "vae"),
                ("audio_s", "audio"),
                ("run_s", "run"),
            ):
                if profiler.contains_step(step, 0):
                    metrics[key] = round(profiler.get_duration(step, 0), 3)
            if "denoising_s" in metrics:
                metrics["denoise_ms_per_step"] = round(metrics["denoising_s"] * 1000.0 / num_forwards, 1)
            metrics["seq_len_logical"] = pipeline.last_seq_len.logical if pipeline.last_seq_len else None
            metrics["seq_len_padded"] = pipeline.last_seq_len.padded if pipeline.last_seq_len else None
            metrics["gen_with_warm_s"] = round(t_gen_with_warm, 2)
            metrics["total_test_s"] = round(time.perf_counter() - t_start, 2)
            metrics["kept_density_probe"] = kept_density
            metrics["clip"] = clip_scores
            metrics["vbench"] = vbench_scores
            metrics["seams"] = seams
            metrics["av_sync"] = sync
            metrics["audio_flatness"] = audio_spec["flatness"]
            metrics["mp4"] = str(paths.get("mp4", ""))
            metrics["keyframes"] = keyframes
            (artifacts / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2))
            logger.info(
                f"{stem} DONE in {metrics['total_test_s']:.1f}s "
                f"(load {metrics['load_s']:.1f}s, run {metrics.get('run_s', 0):.1f}s, "
                f"denoise {metrics.get('denoise_ms_per_step', 0):.1f} ms/step, CLIP {clip_scores['mean']:.2f})"
            )
    finally:
        pipeline.release_traces()

    return metrics


@pytest.mark.timeout(900)
@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_SOL_EAGER, indirect=["mesh_device", "device_params"])
def test_sol_t2va_5s_end_to_end(mesh_device, reset_seeds):
    """Primary Stage 3 gate (<15 min): 50-step 5 s 768p t2va with unified lossless Sol-Attn (bf16/HiFi2, tau=1.0)."""
    _run_t2va_case(
        mesh_device,
        stem="sol_t2va_5s_lossless",
        sol_config=MiniMaxH3SolConfig(tau=1.0),
        duration_s=5,
        dynamic_length=True,
        probe_density=True,
    )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_SOL_TRACED, indirect=["mesh_device", "device_params"])
def test_sol_t2va_5s_traced(mesh_device, reset_seeds):
    """End-to-end quality gate for traced Sol-Attn (`trace_denoise=True`, single 5 s bucket rung)."""
    _run_t2va_case(
        mesh_device,
        stem="sol_t2va_5s_traced",
        sol_config=MiniMaxH3SolConfig(tau=1.0),
        duration_s=5,
        trace_denoise=True,
        bucket_denoise=True,
    )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_SOL_EAGER, indirect=["mesh_device", "device_params"])
def test_sol_t2va_5s_low_precision(mesh_device, reset_seeds):
    """End-to-end quality gate for low-precision Sol-Attn (bf16 Q, bf8 K/V / LoFi, tau=1.0)."""
    _run_t2va_case(
        mesh_device,
        stem="sol_t2va_5s_low_precision",
        sol_config=MiniMaxH3SolConfig(tau=1.0, low_precision=True),
        duration_s=5,
        dynamic_length=True,
    )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_SOL_EAGER, indirect=["mesh_device", "device_params"])
def test_dense_t2va_5s_reference(mesh_device, reset_seeds):
    """Dense MiniMax-H3 reference on the exact same 5 s 768p fox prompt & seed 0 for apples-to-apples comparison."""
    _run_t2va_case(
        mesh_device,
        stem="dense_t2va_5s_ref",
        sol_config=None,
        duration_s=5,
        dynamic_length=True,
    )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_SOL_EAGER, indirect=["mesh_device", "device_params"])
def test_sol_fl2va_5s_end_to_end(mesh_device, reset_seeds):
    """End-to-end 50-step 5 s 768p fl2va (first+last keyframe conditioning) with unified lossless Sol-Attn."""
    pytest.importorskip("open_clip", reason="CLIP gate requires open_clip")
    t_start = time.perf_counter()
    weights = weights_dir("transformer", "text_encoder", "vae", "audio_vae")
    artifacts = _sol_artifact_dir()
    num_frames = get_num_frames(5)
    expected_frames = align_num_frames(num_frames)

    keyframe_path = os.environ.get("H3_SOL_FL2VA_KEYFRAME")
    default_candidates = (
        artifacts / "sol_t2va_5s_lossless_frame_0.png",
        artifacts / "dense_t2va_5s_ref_frame_0.png",
    )
    keyframe_source = "fractal"
    if keyframe_path and Path(keyframe_path).is_file():
        keyframe = Image.open(keyframe_path).convert("RGB")
        keyframe_source = keyframe_path
    else:
        found = next((p for p in default_candidates if p.is_file()), None)
        if found is not None:
            keyframe = Image.open(found).convert("RGB")
            keyframe_source = str(found)
        else:
            keyframe = create_fractal_image(WIDTH, HEIGHT)

    t_load0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights,
        vae_output_type="float",
        warmup=False,
        trace_audio=False,
        dynamic_length=True,
        sol_config=MiniMaxH3SolConfig(tau=1.0),
    )
    t_load = time.perf_counter() - t_load0

    try:
        profiler = BenchmarkProfiler()
        output = run_warm_generation(
            pipeline,
            PROMPT,
            image=keyframe,
            last_image=keyframe,
            num_frames=num_frames,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=NUM_INFERENCE_STEPS,
            seed=SEED,
            profiler=profiler,
            warmup_steps=3,
        )
        log_pipeline_perf(
            profiler,
            label="sol-fl2va-5s",
            pipeline=pipeline,
            num_forwards=NUM_INFERENCE_STEPS - 1,
            width=WIDTH,
            height=HEIGHT,
            num_frames=expected_frames,
            fps=MINIMAX_H3_FPS,
            num_inference_steps=NUM_INFERENCE_STEPS,
            extra_lines=(f"Keyframe source: {keyframe_source}",),
        )
        frames = to_uint8_frames(output)
        check_output_sanity(frames, num_frames=expected_frames, height=HEIGHT, width=WIDTH, log=True)
        check_audio_sanity(
            output.audio,
            sampling_rate=output.sampling_rate,
            expected_seconds=expected_frames / MINIMAX_H3_FPS,
        )
        sync = check_av_sync(frames, output.audio, sampling_rate=output.sampling_rate, fps=MINIMAX_H3_FPS)
        log_spectral_flatness(output.audio, sampling_rate=output.sampling_rate)

        ratio = pipeline.vae_config.spatial_compression_ratio
        (y_starts, _, _), (x_starts, _, _) = pipeline.vae.decode_tile_grid(HEIGHT // ratio, WIDTH // ratio)
        seams = check_spatial_seams(frames, vertical_boundaries=x_starts[1:], horizontal_boundaries=y_starts[1:])
        grad = check_tile_boundary_gradient(frames, vertical_boundaries=x_starts[1:], horizontal_boundaries=y_starts[1:])
        pcc_first = check_keyframe_anchor(
            frames, keyframe, index=0, stretch=True, width=WIDTH, height=HEIGHT, pcc_floor=ANCHOR_PCC_FLOOR
        )
        pcc_last = check_keyframe_anchor(
            frames, keyframe, index=-1, stretch=False, width=WIDTH, height=HEIGHT, pcc_floor=ANCHOR_PCC_FLOOR
        )

        if is_host():
            stem = "sol_fl2va_5s_lossless"
            paths = write_artifacts(frames, output.audio.cpu().numpy(), output.sampling_rate, artifacts, stem=stem)
            check_written_file(paths, expected_frames, height=HEIGHT, width=WIDTH)
            keyframes = _save_keyframes(frames, artifacts, stem)
            clip_bar = CLIP_THRESHOLD if keyframe_source != "fractal" else 20.0
            clip_scores = gate_clip(frames, PROMPT, clip_bar, stem)
            logger.info(
                f"{stem} CLIP mean={clip_scores['mean']:.2f} (bar >= {clip_bar}), "
                f"anchor PCC first={pcc_first:.4f} last={pcc_last:.4f}"
            )
            metrics = {
                "stem": stem,
                "keyframe_source": keyframe_source,
                "load_s": round(t_load, 2),
                "run_s": round(profiler.get_duration("run", 0), 3) if profiler.contains_step("run", 0) else None,
                "denoising_s": (
                    round(profiler.get_duration("denoising", 0), 3) if profiler.contains_step("denoising", 0) else None
                ),
                "total_test_s": round(time.perf_counter() - t_start, 2),
                "anchor_pcc_first": round(pcc_first, 5),
                "anchor_pcc_last": round(pcc_last, 5),
                "seams": seams,
                "tile_gradient_control": grad.get("control"),
                "av_sync": sync,
                "clip": clip_scores,
                "mp4": str(paths.get("mp4", "")),
                "keyframes": keyframes,
            }
            (artifacts / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2))
    finally:
        pipeline.release_traces()


@pytest.mark.timeout(900)
@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_SOL_REF2VA, indirect=["mesh_device", "device_params"])
def test_sol_ref2va_5s_end_to_end(mesh_device, reset_seeds):
    """End-to-end 50-step 5 s 768p ref2va (`one_image`, gapped `sink_ranges`) with unified lossless Sol-Attn."""
    pytest.importorskip("open_clip", reason="CLIP gate requires open_clip")
    t_start = time.perf_counter()
    weights = weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae")
    artifacts = _sol_artifact_dir()
    num_frames = get_num_frames(5)
    expected_frames = align_num_frames(num_frames)
    references = [MiniMaxH3Reference(image=create_fractal_image(1024, 1024))]

    t_load0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights,
        task="ref2va",
        vae_output_type="float",
        warmup=False,
        trace_audio=False,
        dynamic_length=True,
        # keep_video_reference_dense=False exercises non-contiguous gapped sink_ranges (text + audio spans) end-to-end.
        sol_config=MiniMaxH3SolConfig(tau=1.0, keep_video_reference_dense=False),
    )
    t_load = time.perf_counter() - t_load0

    try:
        profiler = BenchmarkProfiler()
        output = run_warm_generation(
            pipeline,
            REF2VA_PROMPT,
            references=references,
            num_frames=num_frames,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=NUM_INFERENCE_STEPS,
            seed=SEED,
            profiler=profiler,
            warmup_steps=3,
        )
        eff_sinks = pipeline._transformer.sol_state.effective_sink_ranges if pipeline._transformer.sol_state else ()
        assert len(eff_sinks) >= 2, f"expected gapped ref2va sink ranges (>=2 spans), got {eff_sinks}"
        logger.info(f"sol-ref2va-5s effective gapped sink_ranges: {eff_sinks}")

        log_pipeline_perf(
            profiler,
            label="sol-ref2va-5s",
            pipeline=pipeline,
            num_forwards=NUM_INFERENCE_STEPS - 1,
            width=WIDTH,
            height=HEIGHT,
            num_frames=expected_frames,
            fps=MINIMAX_H3_FPS,
            num_inference_steps=NUM_INFERENCE_STEPS,
            extra_lines=(f"Gapped sink_ranges: {eff_sinks}", f"L1 Small Size: {_L1_SMALL_REF2VA}"),
        )
        frames = to_uint8_frames(output)
        check_output_sanity(frames, num_frames=expected_frames, height=HEIGHT, width=WIDTH, log=True)
        check_audio_sanity(
            output.audio,
            sampling_rate=output.sampling_rate,
            expected_seconds=expected_frames / MINIMAX_H3_FPS,
        )
        sync = check_av_sync(frames, output.audio, sampling_rate=output.sampling_rate, fps=MINIMAX_H3_FPS)
        seams_v = check_spatial_seams(frames, vertical_boundaries=(448, 896), horizontal_boundaries=(), max_ratio=2.0)
        seams_h = check_spatial_seams(frames, vertical_boundaries=(), horizontal_boundaries=(384,), max_ratio=3.0)

        if is_host():
            stem = "sol_ref2va_5s_gapped_sinks"
            paths = write_artifacts(frames, output.audio.cpu().numpy(), output.sampling_rate, artifacts, stem=stem)
            check_written_file(paths, expected_frames, height=HEIGHT, width=WIDTH)
            keyframes = _save_keyframes(frames, artifacts, stem)
            clip_scores = gate_clip(frames, REF2VA_PROMPT, REF2VA_CLIP_THRESHOLD, stem)
            logger.info(
                f"{stem} CLIP mean={clip_scores['mean']:.2f} (bar >= {REF2VA_CLIP_THRESHOLD}), "
                f"sinks={eff_sinks}"
            )
            vbench_scores = _run_vbench_if_enabled(paths, REF2VA_PROMPT, REF2VA_VBENCH_THRESHOLDS, stem)
            metrics = {
                "stem": stem,
                "effective_sink_ranges": [list(r) for r in eff_sinks],
                "seq_len_logical": pipeline.last_seq_len.logical if pipeline.last_seq_len else None,
                "seq_len_padded": pipeline.last_seq_len.padded if pipeline.last_seq_len else None,
                "load_s": round(t_load, 2),
                "run_s": round(profiler.get_duration("run", 0), 3) if profiler.contains_step("run", 0) else None,
                "denoising_s": (
                    round(profiler.get_duration("denoising", 0), 3) if profiler.contains_step("denoising", 0) else None
                ),
                "total_test_s": round(time.perf_counter() - t_start, 2),
                "seams_vertical": seams_v["vertical"],
                "seams_horizontal": seams_h["horizontal"],
                "av_sync": sync,
                "clip": clip_scores,
                "vbench": vbench_scores,
                "mp4": str(paths.get("mp4", "")),
                "keyframes": keyframes,
            }
            (artifacts / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2))
    finally:
        pipeline.release_traces()


@pytest.mark.skipif(
    os.environ.get("MINIMAX_H3_SOL_RUN_LONG") != "1",
    reason="opt-in full-length 10s/15s Sol-Attn pipeline test: set MINIMAX_H3_SOL_RUN_LONG=1",
)
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("duration_s", [10, 15], ids=["10s", "15s"])
@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_SOL_EAGER, indirect=["mesh_device", "device_params"])
def test_sol_t2va_long_opt_in(mesh_device, reset_seeds, duration_s):
    """Opt-in full-size 10 s / 15 s 768p 50-step t2va test with unified lossless Sol-Attn."""
    _run_t2va_case(
        mesh_device,
        stem=f"sol_t2va_{duration_s}s_lossless",
        sol_config=MiniMaxH3SolConfig(tau=1.0),
        duration_s=duration_s,
        dynamic_length=True,
    )
