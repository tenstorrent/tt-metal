# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Bench harness for the C2S experiment pipeline: one pipeline, then a list of jobs from a JSON file.

Built like `test_t2va_e2e_wall` (same mesh rows, same y4m / wav / mp4 writers), but the requests come from the
file named by `C2S_JOBS` and every job writes its own folder under `C2S_OUT`:

    C2S_OUT/<job name>/video.y4m, audio.wav, video.mp4, video_latents.npy, audio_latents.npy, row.json
    C2S_OUT/rows.jsonl          one line per job, appended

The jobs file is `{"defaults": {...}, "jobs": [{...}, ...]}` (or a bare list). Job keys:

    name          folder name, unique in the file
    prompt        text, or "CALIBRATED_FOX_PROMPT" for the calibrated fox prompt (the default)
    seed, steps, duration_s, aspect ([16, 9])
    mode          "off" | "fixed_grid" | "stages" | "c2s"
    grid          [H, W] latent grid                                  (fixed_grid)
    stages        [{"grid": [H, W], "base_range": [first, last]} or {"grid": ..., "sigmas": [...]}, ...] (stages)
    spatial       {"A": .., "beta": ..} power law of the spatial latent spectrum              (c2s)
    delta         coarse tolerance in (0, 1), or null = one full-grid stage                    (c2s)
    grids         allowed TOKEN grids [[h, w], ...], default [[12,21],[16,28],[20,35],[24,42]], or "continuous"
                  = token rows 12..24 with round(1.75 * rows) columns                           (c2s)
    handover      {"gain": "none" | "equal" | "taper" | "equal+taper", "rho": 0.75, "spectra": "<json file>"}:
                  how the carried low band is treated when the grid grows; or the clean-part hand-over (coupled
                  noise): {"mode": "clean", "gain": "channel_power" | "channel_power_radial" | "slope" | "token" |
                  "none", "top_rows": "keep" | "drop" | "move", "tables": "<npz>"}, with "channel": {...} for the
                  other keys of c2s_channel_handover; "catchup" / "catchup_band" go with both      (c2s)
    stage_forwards  [n1, n2, ..]: the plan by hand instead of delta: forwards on each listed grid, then on the
                  full grid                                                                    (c2s)
    noise         "coupled" (default) | "fresh"                                               (c2s)
    eta, temporal, window   sparse-schedule settings ("window": {"floor": [wt, wh, ww], "temporal_window": bool}):
                  with eta every forward attends through the plan's window                     (c2s)
    apply_windows false = plan and report the windows, keep attention dense; max_masks = at most that many
                  different planned windows per stage                                          (c2s)
    attn_window   [wt, wh, ww] tokens: this window on every forward ("window" as a list means the same)
    attn_windows  one [wt, wh, ww] or null (dense) per forward ("windows" means the same)
    attn_force_sparse   a whole-grid window also runs through the sparse op (everything kept)
    attn_dense_above    a forward whose window mask would keep more than this fraction runs dense; or one
                  fraction per token grid, {"24x42": 0.75, "20x35": 0.6}: a grid that is not listed is always dense
                  (the attn_* keys: every mode but "off")
    decode        true / "auto" | "native" | "dct_up" | false / "none"
    audio_noise   "baseline" | "native"
    warm          false | true (the same request once, quietly, first) | N (the same request at N sigma points;
                  not for "stages" and "c2s", whose stage list depends on the sigma list)
    start         {"video": "<.npy>", "audio": "<.npy>", "forward": k, "sigma": s}: start from this state at
                  forward k instead of the noise (the state is on the grid of forward k - 1)  (every mode but "off")
    dump_states   write the latents right before and right after every stage change, and the first state, into
                  <job>/states/                                                                (every mode but "off")
    dump_latents  write video_latents.npy and audio_latents.npy
    delete_y4m    remove video.y4m after the mp4 and the hashes are written
    clip          score CLIP prompt alignment on 8 frames (as the e2e test does for run 0)

A failing job is recorded (traceback in its row) and the next job runs; the test fails at the very end, after
the pipeline is released, so the mesh is always closed by the fixture.

    C2S_JOBS=jobs.json C2S_OUT=out/tag pytest -s --timeout=0 \
        "models/tt_dit/tests/models/minimax_h3/test_c2s_bench_minimax_h3.py::test_c2s_bench[blackhole-4x8]"
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import statistics
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pytest
from loguru import logger

import ttnn
from models.perf.benchmarking_utils import BenchmarkProfiler

from ....pipelines.events import profiler_event_callback
from ....pipelines.minimax_h3.c2s_minimax_h3 import summarize_times
from ....pipelines.minimax_h3.packing import resolve_canvas_size
from ....pipelines.minimax_h3.pipeline_minimax_h3_c2s import MiniMaxH3C2SPipeline
from ....pipelines.minimax_h3.policy import align_num_frames, get_num_frames
from .common import GALAXY_MESHES
from .common_av import CALIBRATED_FOX_PROMPT, clip_prompt_alignment, frames_for_export, is_host, weights_dir, write_wav
from .test_e2e_wall_minimax_h3 import mux_mp4, rgb_frames_from_y4m, write_y4m_wav

_JOB_KEYS = {
    "name",
    "prompt",
    "seed",
    "steps",
    "duration_s",
    "aspect",
    "mode",
    "grid",
    "stages",
    "decode",
    "audio_noise",
    "warm",
    "dump_latents",
    "delete_y4m",
    "clip",
    "note",
    "spatial",
    "delta",
    "grids",
    "noise",
    "eta",
    "temporal",
    "window",
    "apply_windows",
    "max_masks",
    "attn_window",
    "attn_windows",
    "windows",
    "attn_force_sparse",
    "attn_dense_above",
    "handover",
    "stage_forwards",
    "start",
    "dump_states",
}
_C2S_KEYS = (
    "spatial",
    "delta",
    "grids",
    "noise",
    "eta",
    "temporal",
    "apply_windows",
    "max_masks",
    "handover",
    "stage_forwards",
)
# A given start state and the hand-over state dumps: every mode but off.
_STATE_KEYS = ("start", "dump_states")
# Attention windows: every mode but off. "window" is one of them when it is a list ([wt, wh, ww]) and a mode
# c2s setting when it is a dict; the request class tells them apart.
_ATTENTION_KEYS = ("window", "attn_window", "attn_windows", "windows", "attn_force_sparse", "attn_dense_above")

# Denoise stage of the unchanged pipeline for the 15 s 1344x768 fox request (50 sigma points, seed 0, one galaxy at
# 130 W), measured once through this harness with mode off; rows of that shape carry their ratio against it.
BASELINE_DENOISE_S = 236.506
BASELINE_DENOISE_SOURCE = (
    "stage_denoising_s of a mode off job (15 s 1344x768, 50 sigma points, seed 0, fox prompt, one galaxy at 130 W)"
)
BASELINE_SHAPE = {"duration_s": 15.0, "steps": 50, "aspect": (16, 9)}


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _mem_available_kb() -> int | None:
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def load_jobs(path: str | os.PathLike) -> tuple[dict, list[dict]]:
    """`(defaults, jobs)` of a jobs file, with the defaults merged into every job and the names checked."""
    spec = json.loads(Path(path).read_text())
    if isinstance(spec, list):
        spec = {"jobs": spec}
    defaults = dict(spec.get("defaults") or {})
    jobs = [{**defaults, **job} for job in spec.get("jobs") or []]
    if not jobs:
        raise ValueError(f"{path}: no jobs")
    names = [job.get("name") for job in jobs]
    for job in jobs:
        name = job.get("name")
        if not name or not isinstance(name, str) or "/" in name or name.startswith("."):
            raise ValueError(f"{path}: every job needs a plain 'name', got {name!r}")
        unknown = set(job) - _JOB_KEYS
        if unknown:
            raise ValueError(f"{path}: job {name!r} has unknown keys {sorted(unknown)}")
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: job names must be unique, got {names}")
    return defaults, jobs


def _c2s_request(job: dict) -> dict:
    mode = job.get("mode", "off")
    request: dict = {"mode": mode}
    if mode == "fixed_grid":
        request["grid"] = job["grid"]
    if mode == "stages":
        request["stages"] = job["stages"]
    if mode == "c2s":
        for key in _C2S_KEYS:
            if key in job:
                request[key] = job[key]
    elif any(job.get(key) is not None for key in _C2S_KEYS):
        raise ValueError(f"job {job.get('name')!r}: {list(_C2S_KEYS)} belong to mode 'c2s', not {mode!r}")
    if mode != "off":
        if "decode" in job:
            request["decode"] = job["decode"]
        if "audio_noise" in job:
            request["audio_noise"] = job["audio_noise"]
        for key in _ATTENTION_KEYS + _STATE_KEYS:
            if key in job:
                request[key] = job[key]
    elif any(job.get(key) is not None for key in _ATTENTION_KEYS) or any(job.get(key) for key in _STATE_KEYS):
        raise ValueError(f"job {job.get('name')!r}: {list(_ATTENTION_KEYS + _STATE_KEYS)} do not go with mode 'off'")
    return request


def _attention_summary(report: dict) -> dict | None:
    """The report's attention block without its per-forward lists (those are `forward_attention` in the row),
    plus the kept fraction as mean, min and max over the forwards."""
    attention = report.get("attention")
    if attention is None:
        return None
    kept = attention.get("kept_fraction") or []
    per_forward = ("kept_fraction", "windows", "requested_windows", "forward_sparse_op")
    summary = {key: value for key, value in attention.items() if key not in per_forward}
    windows = attention.get("windows") or []
    summary["distinct_windows"] = sorted({tuple(w) for w in windows if w is not None})
    summary["dense_forwards_by_request"] = sum(1 for w in windows if w is None)
    summary["requested_windows_differ"] = attention.get("requested_windows") is not None
    if kept:
        summary["kept_fraction_mean"] = round(sum(kept) / len(kept), 6)
        summary["kept_fraction_min"] = min(kept)
        summary["kept_fraction_max"] = max(kept)
    return summary


def _run_job(pipeline, job: dict, directory: Path, row: dict) -> None:
    """One job. Fills `row` as it goes, so a failure keeps everything measured up to that point."""
    prompt = job.get("prompt", "CALIBRATED_FOX_PROMPT")
    if prompt == "CALIBRATED_FOX_PROMPT":
        prompt = CALIBRATED_FOX_PROMPT
    seed = int(job.get("seed", 0))
    steps = int(job.get("steps", 50))
    duration_s = float(job.get("duration_s", 15))
    aspect = tuple(job.get("aspect", (16, 9)))
    height, width = resolve_canvas_size(*aspect)
    num_frames = get_num_frames(duration_s)
    expected_frames = align_num_frames(num_frames)
    gen = dict(num_frames=num_frames, height=height, width=width, seed=seed, num_inference_steps=steps)
    request = _c2s_request(job)
    dump_latents = bool(job.get("dump_latents", False))
    row.update(
        {
            "mode": request["mode"],
            "prompt": prompt,
            "seed": seed,
            "steps": steps,
            "duration_s": duration_s,
            "frames": expected_frames,
            "canvas": f"{width}x{height}",
            "request": request,
        }
    )

    warm = job.get("warm", False)
    if warm:
        warm_gen = dict(gen)
        if not isinstance(warm, bool):
            if request["mode"] in ("stages", "c2s"):
                raise ValueError(f"a {request['mode']!r} job can only warm with the whole request (warm: true)")
            if request.get("attn_windows") is not None or request.get("windows") is not None:
                raise ValueError("a job with one window per forward can only warm with the whole request (warm: true)")
            warm_gen["num_inference_steps"] = int(warm)
        t_warm = time.perf_counter()
        with pipeline.quiet():
            # The warm pass is the same request; it keeps no states (the measured pass does).
            warm_output = pipeline(
                prompt, c2s={**request, "dump_states": False} if "dump_states" in request else request, **warm_gen
            )
        ttnn.synchronize_device(pipeline.mesh_device)
        row["warmup_s"] = round(time.perf_counter() - t_warm, 3)
        row["warm_steps"] = warm_gen["num_inference_steps"]
        row["warm_cache_misses"] = dict(pipeline.last_program_cache_misses)
        row["warm_stage_cache_misses"] = [stage["program_cache_misses"] for stage in warm_output.c2s["stages"]]
        row["warm_decode_mode"] = warm_output.c2s["decode_mode"]
        row["warm_decode_error"] = warm_output.c2s["decode_error"]
        row["warm_forward_s"] = warm_output.c2s["forward_s"]
        row["warm_attention"] = _attention_summary(warm_output.c2s)
        del warm_output
        gc.collect()

    profiler = BenchmarkProfiler()
    sections = profiler_event_callback(profiler, 0)
    row["utc_generate_start"] = _utc()
    t0 = time.perf_counter()
    output = pipeline(prompt, on_event=sections, c2s={**request, "return_latents": dump_latents}, **gen)
    ttnn.synchronize_device(pipeline.mesh_device)
    t_generated = time.perf_counter()

    paths: dict[str, Path] = {}
    video = None
    if is_host():
        if output.video is not None:
            video = frames_for_export(output)
            paths = write_y4m_wav(video, output.audio.float().cpu().numpy(), output.sampling_rate, directory)
        elif output.audio is not None:
            paths = {"wav": directory / "audio.wav"}
            write_wav(output.audio.float().cpu().numpy(), output.sampling_rate, paths["wav"])
    t_files = time.perf_counter()
    mp4 = mux_mp4(paths, directory) if "y4m" in paths else None
    t_mp4 = time.perf_counter()

    report = output.c2s
    stages = {}
    for name in ("encoder", "denoising", "vae", "audio"):
        if profiler.contains_step(name, 0):
            stages[name] = round(profiler.get_duration(name, 0), 3)
    forwards = report["forward_s"]
    deltas = [delta for stage in report["stages"] for delta in stage["step_delta_s"]]
    forward_stats = summarize_times(forwards)
    last_stage = report["stages"][-1] if report["stages"] else {}
    generate_s = t_generated - t0
    same_shape_as_baseline = (
        duration_s == BASELINE_SHAPE["duration_s"]
        and steps == BASELINE_SHAPE["steps"]
        and aspect == BASELINE_SHAPE["aspect"]
    )
    start_forward = int((request.get("start") or {}).get("forward", 0))
    whole_request = start_forward == 0
    denoise_s = stages.get("denoising")
    row.update(
        {
            "seq_padded": last_stage.get("seq_padded"),
            "generate_s": round(generate_s, 3),
            "files_s": round(t_files - t_generated, 3),
            "prompt_to_files_s": round(t_files - t0, 3),
            "mp4_mux_s": round(t_mp4 - t_files, 3),
            **{f"stage_{k}_s": v for k, v in stages.items()},
            "other_s": round(generate_s - sum(stages.values()), 3),
            # As in the H3_E2E row: gaps between consecutive DenoiseStep events (here: inside each stage).
            "step_median_s": round(statistics.median(deltas), 4) if deltas else None,
            "step_min_s": round(min(deltas), 4) if deltas else None,
            "step_max_s": round(max(deltas), 4) if deltas else None,
            # Per forward, from the loop's own start mark to its DenoiseStep event; median/min/max skip forward 1.
            "forward_count": forward_stats["count"],
            "forward_first_s": forward_stats["first"],
            "forward_median_s": None if forward_stats["median"] is None else round(forward_stats["median"], 4),
            "forward_min_s": forward_stats["min"],
            "forward_max_s": forward_stats["max"],
            "forward_mean_s": None if forward_stats["mean"] is None else round(forward_stats["mean"], 4),
            "forward_sum_s": round(sum(forwards), 3),
            "denoise_around_forwards_s": round(stages.get("denoising", 0.0) - sum(forwards), 3)
            if "denoising" in stages
            else None,
            "generate_around_forwards_s": round(generate_s - sum(forwards), 3),
            "forward_s": forwards,
            "stages": [
                {key: value for key, value in stage.items() if key not in ("forward_s", "step_delta_s")}
                for stage in report["stages"]
            ],
            "stage_forward_s": [stage["forward_s"] for stage in report["stages"]],
            # Per stage (= per `_denoise` call = per grid): forwards, plain median over all of them, the first one.
            "stage_grid": [stage["grid"] for stage in report["stages"]],
            "stage_tokens": [stage["tokens"] for stage in report["stages"]],
            "stage_forwards": [stage["forwards"] for stage in report["stages"]],
            "stage_forward_median_s": [
                round(statistics.median(stage["forward_s"]), 4) if stage["forward_s"] else None
                for stage in report["stages"]
            ],
            "stage_forward_first_s": [
                stage["forward_s"][0] if stage["forward_s"] else None for stage in report["stages"]
            ],
            "stage_forward_sum_s": [round(sum(stage["forward_s"]), 3) for stage in report["stages"]],
            "stage_preamble_s": [stage["preamble_s"] for stage in report["stages"]],
            "transitions": report.get("transitions"),
            "transitions_total_s": round(sum(t["total_s"] for t in report.get("transitions") or []), 3),
            "c2s_plan": report.get("c2s_plan"),
            # Attention windows: the request's summary (None without windows) and one record per forward
            # (window, kept fraction, whether the mask was already on the device, its build and upload seconds).
            "attention": _attention_summary(report),
            "forward_attention": [entry for stage in report["stages"] for entry in stage.get("attention") or []],
            # Against the unchanged pipeline's denoise stage. Only for a request of the baseline's shape.
            "baseline_denoise_s": BASELINE_DENOISE_S,
            "baseline_denoise_source": BASELINE_DENOISE_SOURCE,
            "speedup_vs_baseline_denoise": round(BASELINE_DENOISE_S / denoise_s, 4)
            if (same_shape_as_baseline and whole_request and denoise_s)
            else None,
            "speedup_note": (
                None
                if whole_request
                else f"not computed: the request starts at forward {start_forward} from a given state"
            )
            if same_shape_as_baseline
            else "not computed: the baseline number is for 15 s, 50 sigma points, 16:9",
            # A given start state (None without one) and the kept hand-over states (None without dump_states).
            "start": report.get("start"),
            "states_kept": report.get("states"),
            "seq_padded_per_stage": [stage["seq_padded"] for stage in report["stages"]],
            "rows_per_chip_per_stage": [stage["rows_per_chip"] for stage in report["stages"]],
            "length_class_per_stage": [stage["length_class"] for stage in report["stages"]],
            "cache_misses": report["program_cache_misses"],
            "stage_cache_misses": [stage["program_cache_misses"] for stage in report["stages"]],
            "decode_mode": report["decode_mode"],
            "decode_error": report["decode_error"],
            "audio_noise": report["audio_noise"],
            "full_grid": report["full_grid"],
            "final_grid": report["final_grid"],
            "num_latent_frames": report["num_latent_frames"],
            "num_audio_latents": report["num_audio_latents"],
            "base_video_sigmas": report["base_video_sigmas"],
            "base_audio_sigmas": report["base_audio_sigmas"],
            "output_frames": output.num_frames,
        }
    )
    if video is not None:
        frames, planar_height, out_width = video.shape
        out_height = planar_height * 2 // 3
        row["output_canvas"] = f"{out_width}x{out_height}"
        row["frames_ok"] = frames == expected_frames

    if dump_latents and is_host():
        row["latents"] = output.save_latents(directory)
        for entry in row["latents"].values():
            entry["sha256"] = _sha256(Path(entry["file"]))
    if request.get("dump_states") and is_host():
        row["states"] = output.save_states(directory / "states")
        for state in row["states"]:
            for part in ("video", "audio"):
                if part in state:
                    state[part]["sha256"] = _sha256(Path(state[part]["file"]))

    for key, name in (("y4m", "sha256_y4m"), ("wav", "sha256_wav")):
        if key in paths:
            row[name] = _sha256(paths[key])
            row[f"bytes_{key}"] = paths[key].stat().st_size
    if mp4 is not None:
        row["bytes_mp4"] = mp4.stat().st_size

    if job.get("clip", False) and "y4m" in paths and video is not None:
        try:
            rgb = rgb_frames_from_y4m(paths["y4m"], 8, video.shape[0], out_height, out_width)
            if rgb is None:
                row["clip_error"] = "no ffmpeg to decode the y4m"
            else:
                clip = clip_prompt_alignment(rgb, prompt, num_frames=8)
                row["clip_mean"] = round(clip["mean"], 3)
                row["clip_min"] = round(clip["min"], 3)
        except Exception as error:  # noqa: BLE001 - a scoring problem must not fail a measured job
            row["clip_error"] = f"{type(error).__name__}: {error}"[:500]

    if job.get("delete_y4m", False) and "y4m" in paths and mp4 is not None and "sha256_y4m" in row:
        paths["y4m"].unlink()
        row["y4m_deleted"] = True
    del output, video
    gc.collect()


@pytest.mark.timeout(0)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES, indirect=["mesh_device", "device_params"])
def test_c2s_bench(mesh_device, reset_seeds):
    jobs_path = os.environ.get("C2S_JOBS")
    out_dir = os.environ.get("C2S_OUT")
    if not jobs_path or not out_dir:
        pytest.skip("set C2S_JOBS (a jobs file) and C2S_OUT (an output folder)")
    _, jobs = load_jobs(jobs_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    label = os.environ.get("C2S_TAG", out_root.name)
    weights = weights_dir("transformer", "text_encoder", "vae", "audio_vae")

    t_create = time.perf_counter()
    init_warmup = os.environ.get("H3_E2E_INIT_WARMUP", "1") == "1"
    pipeline = MiniMaxH3C2SPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights, vae_output_type="yuv420", warmup=init_warmup
    )
    ttnn.synchronize_device(pipeline.mesh_device)
    create_s = time.perf_counter() - t_create
    logger.info(
        f"C2S_BENCH pipeline ready in {create_s:.1f} s, {mesh_device.num_program_cache_entries()} programs cached, "
        f"{len(jobs)} jobs: {[job['name'] for job in jobs]}"
    )

    failed: list[str] = []
    for index, job in enumerate(jobs):
        name = job["name"]
        directory = out_root / name
        directory.mkdir(parents=True, exist_ok=True)
        row = {
            "label": label,
            "job": name,
            "job_index": index,
            "note": job.get("note"),
            "utc_start": _utc(),
            "create_s": round(create_s, 1),
            "programs_before": mesh_device.num_program_cache_entries(),
        }
        logger.info(f"C2S_JOB_START {index + 1}/{len(jobs)} {name}: {json.dumps(job)[:600]}")
        t_job = time.perf_counter()
        try:
            _run_job(pipeline, job, directory, row)
            row["ok"] = True
        except Exception as error:  # noqa: BLE001 - one job's failure must not stop the others
            row["ok"] = False
            row["error"] = f"{type(error).__name__}: {error}"[:2000]
            row["traceback"] = traceback.format_exc()[-8000:]
            failed.append(name)
            logger.error(f"C2S_JOB_FAILED {name}: {row['error']}\n{row['traceback']}")
            try:
                ttnn.synchronize_device(pipeline.mesh_device)
            except Exception as sync_error:  # noqa: BLE001
                row["sync_after_error"] = f"{type(sync_error).__name__}: {sync_error}"[:500]
            gc.collect()
        row["job_s"] = round(time.perf_counter() - t_job, 3)
        row["utc_end"] = _utc()
        row["programs_after"] = mesh_device.num_program_cache_entries()
        row["mem_available_kb"] = _mem_available_kb()
        if is_host():
            text = json.dumps(row)
            (directory / "row.json").write_text(json.dumps(row, indent=1) + "\n")
            with open(out_root / "rows.jsonl", "a") as handle:
                handle.write(text + "\n")
            short_row = {
                key: row.get(key)
                for key in (
                    "job",
                    "ok",
                    "mode",
                    "seq_padded_per_stage",
                    "generate_s",
                    "stage_denoising_s",
                    "forward_first_s",
                    "forward_median_s",
                    "forward_min_s",
                    "forward_max_s",
                    "stage_forwards",
                    "stage_forward_median_s",
                    "transitions_total_s",
                    "speedup_vs_baseline_denoise",
                    "attention",
                    "clip_mean",
                    "cache_misses",
                    "decode_mode",
                    "sha256_y4m",
                    "sha256_wav",
                    "error",
                )
            }
            logger.info("C2S_ROW " + json.dumps(short_row))

    pipeline.release_traces()
    logger.info(f"C2S_BENCH done: {len(jobs) - len(failed)} of {len(jobs)} jobs ok; failed: {failed}")
    if failed:
        pytest.fail(f"{len(failed)} of {len(jobs)} C2S jobs failed: {failed}", pytrace=False)
