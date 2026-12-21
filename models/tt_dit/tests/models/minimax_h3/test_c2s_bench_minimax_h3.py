# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Bench harness for the C2S experiment pipeline: one pipeline, then a list of jobs from a JSON file.

Built like `test_t2va_e2e_wall` (same mesh rows, same y4m / wav / mp4 writers), but the requests come from the
file named by `C2S_JOBS` and every job writes its own folder under `C2S_OUT`:

    C2S_OUT/<job name>/video.y4m, audio.wav, video.mp4, video_latents.npy, audio_latents.npy, row.json
    C2S_OUT/rows.jsonl          one line per job, appended

The jobs file is `{"defaults": {...}, "jobs": [{...}, ...]}` (or a bare list). A job holds the request's keys
(`c2s_minimax_h3.C2SRequest` documents them: mode, grid, stages, spatial, delta, grids, noise, eta, temporal,
window, apply_windows, max_masks, handover, stage_forwards, retime, the attn_* keys, decode, audio_noise, start,
dump_states; `dump_states` writes the kept states into <job>/states/) and the harness's own keys:

    name          folder name, unique in the file
    prompt        text, or "CALIBRATED_FOX_PROMPT" for the calibrated fox prompt (the default)
    seed, steps, duration_s, aspect ([16, 9]); no steps = the pipeline class's own sigma points
    warm          false | true (the same request once, quietly, first) | N (the same request at N sigma points;
                  not for "stages" and "c2s", whose stage list depends on the sigma list)
    dump_latents  write video_latents.npy and audio_latents.npy
    delete_y4m    remove video.y4m after the mp4 and the hashes are written
    clip          score CLIP prompt alignment on 8 frames (as the e2e test does for run 0)
    note          free text, copied into the row

A job may carry conditioning inputs by asset file name (`c2s_bench_jobs`): `image` / `last_image` (keyframes,
fl2va) or `references` (a list of `{"image": name}`, `{"video": name, "with_audio": bool}`, `{"audio": name}`;
ref2va), resolved against `assets_dir`. They are loaded as the repo's flash and PDD benches load them (PIL
images, `reference_from_video_file`, `decode_reference_audio`) and passed to the pipeline with the job's height
and width and no `aspect_ratio` (the pipeline's rule with a keyframe). A C2S mode other than `off` serves t2va
and fl2va (the keyframe anchors ride along at every stage grid; the pipeline refuses keyframes in mode
`fixed_grid`) and, in mode `c2s` on the classes with references (`c2s_bench_jobs.C2S_REFERENCE_CLASSES`), ref2va:
the reference blocks ride along pooled to the stage grid (`ref_pool: "stage"`, the default) or at their own grid
(`"none"`); `vsa_coarse` runs a VSA pipeline's VSA on the coarse stages too. Mode off runs every task. Every row
records the condition video and audio rows of each stage, the `ref_pool` switch and the pipeline's `references`
report.

`defaults["pipeline"]` picks the pipeline of the process (one per process): `class` base | turbo | hyperflow |
fast | flash | pdd, `task` (t2va serves t2va and fl2va jobs, ref2va the references jobs; left out it follows the
jobs, and a file mixing the two families is refused), `lora_path` and `lora_strength` for the adapter classes,
`vsa_sparsity` for fast (0 = dense), `flash_path` (flash: the hub snapshot holding `fl2va_bf16` / `ref2va_bf16`),
`pdd_export_dir` (pdd, ref2va only), `env` (variables set before the build, e.g. MINIMAX_H3_DIT_FSDP), and the
`create_pipeline` kwargs `sol_config`, `bucket_ladder`, `dynamic_length`, `trace_denoise`, `bucket_denoise`,
`max_sequence_length`, `dit_fsdp`, `coresident`, `warmup` (`_pipeline_spec`). pdd runs mode off only (the
pipeline code has no C2S class for it yet; the loader refuses other modes); flash runs every mode through
`MiniMaxH3C2SFlashPipeline`.

Before the pipeline is built the harness names the converted-weight cache entry the class will look up
(`c2s_bench_jobs.cache_check`: task, FSDP, adapter / partition / export digest, VSA) and fails unless it is
complete, because a miss converts the transformer (tens of GB) into the shared cache folder; the pipeline block's
`allow_cache_miss: true` overrides that. The key, the entry path and hit / miss go into every row's `pipeline`
record, with what the built pipeline keyed itself as. Every row records what the pipeline resolved to
(`pipeline`: class, task, adapter path and digest, Flash / PDD facts, VSA / Sol configs, the sigma grid of the
default step count) and, per job, the task and the conditioning inputs it was given.

A failing job is recorded (traceback in its row) and the next job runs; the test fails at the very end, after
the pipeline is released, so the mesh is always closed by the fixture.

    C2S_JOBS=jobs.json C2S_OUT=out/tag pytest -s --timeout=0 \
        "models/tt_dit/tests/models/minimax_h3/test_c2s_bench_minimax_h3.py::test_c2s_bench[blackhole-4x8]"
"""

from __future__ import annotations

import gc
import json
import os
import statistics
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.common.utility_functions import is_blackhole
from models.perf.benchmarking_utils import BenchmarkProfiler

from ....models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig
from ....pipelines.events import profiler_event_callback
from ....pipelines.minimax_h3.c2s_channel_handover import file_sha256
from ....pipelines.minimax_h3.c2s_minimax_h3 import summarize_times
from ....pipelines.minimax_h3.packing import resolve_canvas_size
from ....pipelines.minimax_h3.packing_ref2va import (
    MiniMaxH3Reference,
    decode_reference_audio,
    reference_from_video_file,
)
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MODEL_NAME, resolve_mesh_preset
from ....pipelines.minimax_h3.pipeline_minimax_h3_c2s import (
    MiniMaxH3C2SFastPipeline,
    MiniMaxH3C2SFlashPipeline,
    MiniMaxH3C2SHyperFlowPipeline,
    MiniMaxH3C2SMixin,
    MiniMaxH3C2SPipeline,
    MiniMaxH3C2STurboPipeline,
)
from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SUBFOLDERS
from ....pipelines.minimax_h3.pipeline_minimax_h3_pdd import MiniMaxH3PDDPipeline
from ....pipelines.minimax_h3.policy import align_num_frames, get_num_frames
from ....pipelines.minimax_h3.weights_minimax_h3 import VSA_SPARSITY_ENV
from . import c2s_bench_jobs
from .c2s_bench_jobs import (
    CACHE_DIR_ENV,
    DIT_FSDP_ENV,
    DYNAMIC_LENGTH_ENV,
    ConditioningSpec,
    PipelineSpec,
    cache_check,
    conditioning_spec,
    pipeline_spec,
)
from .common import GALAXY_MESHES
from .common_av import CALIBRATED_FOX_PROMPT, clip_prompt_alignment, frames_for_export, is_host, weights_dir, write_wav
from .test_e2e_wall_minimax_h3 import mux_mp4, rgb_frames_from_y4m, write_y4m_wav

# The job-file side (keys, pipeline block, conditioning, cache key) lives in `c2s_bench_jobs`, which imports no
# device code; the literals below stay here for the tools that read this file's key sets from its source.
assert c2s_bench_jobs.FLASH_SUBFOLDERS == FLASH_SUBFOLDERS, "c2s_bench_jobs.FLASH_SUBFOLDERS is out of date"
assert c2s_bench_jobs.MODEL_NAME == MODEL_NAME, "c2s_bench_jobs.MODEL_NAME is out of date"
assert c2s_bench_jobs.VSA_SPARSITY_ENV == VSA_SPARSITY_ENV, "c2s_bench_jobs.VSA_SPARSITY_ENV is out of date"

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
    "retime",
    "start",
    "dump_states",
    # Bench-only keys: "pipeline" (defaults only) = which pipeline class to build and its create_pipeline kwargs
    # (`_pipeline_spec`); "sol_density" = the kept-fraction readback of the Sol pre-pass on chosen (forward, layer)
    # calls of one job.
    "pipeline",
    "sol_density",
    # Conditioning inputs by asset file name (`c2s_bench_jobs.conditioning_spec`).
    "image",
    "last_image",
    "references",
    "assets_dir",
    # The reference path's request keys (every mode but off): the pooling of the reference blocks, VSA on the
    # coarse stages of a VSA pipeline.
    "ref_pool",
    "vsa_coarse",
}
assert _JOB_KEYS == set(c2s_bench_jobs.JOB_KEYS), "the harness and c2s_bench_jobs disagree on the job keys"
# `create_pipeline` kwargs a jobs file may set in its defaults["pipeline"] (besides the keys `_pipeline_spec` handles).
_PIPELINE_PLAIN_KEYS = (
    "dynamic_length",
    "trace_denoise",
    "bucket_denoise",
    "max_sequence_length",
    "dit_fsdp",
    "coresident",
    "warmup",
)
assert _PIPELINE_PLAIN_KEYS == c2s_bench_jobs.PIPELINE_PLAIN_KEYS, "c2s_bench_jobs.PIPELINE_PLAIN_KEYS is out of date"


class MiniMaxH3C2SPDDBenchPipeline(MiniMaxH3C2SMixin, MiniMaxH3PDDPipeline):
    """`MiniMaxH3PDDPipeline` (a FastVideo PDD ref2va student: the export's forwards + 1 sigma points, its own
    `transformer_ref`, VSA from its contract) with the C2S hooks for the time marks and the report. Mode off only:
    the pipeline code has no C2S class for it, so the job loader refuses the other modes
    (`c2s_bench_jobs.C2S_CLASSES`)."""

    def _c2s_default_num_inference_steps(self) -> int:
        return self.pdd.num_forwards + 1


# The pipeline class per defaults["pipeline"]["class"]; the adapter classes take "lora_path" and "lora_strength".
# Flash is the pipeline module's own C2S class (7 sigma points = the 6-forward grid, its partition per task).
_PIPELINE_CLASSES = {
    "base": MiniMaxH3C2SPipeline,
    "turbo": MiniMaxH3C2STurboPipeline,
    "hyperflow": MiniMaxH3C2SHyperFlowPipeline,
    "fast": MiniMaxH3C2SFastPipeline,
    "flash": MiniMaxH3C2SFlashPipeline,
    "pdd": MiniMaxH3C2SPDDBenchPipeline,
}
assert tuple(_PIPELINE_CLASSES) == c2s_bench_jobs.PIPELINE_CLASSES, "c2s_bench_jobs.PIPELINE_CLASSES is out of date"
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
    "retime",
)
# A given start state and the hand-over state dumps: every mode but off.
_STATE_KEYS = ("start", "dump_states")
# The reference path's switches (`C2SRequest.ref_pool`, `vsa_coarse`): every mode but off.
_REFERENCE_KEYS = ("ref_pool", "vsa_coarse")
# Attention windows: every mode but off. "window" is one of them when it is a list ([wt, wh, ww]) and a mode
# c2s setting when it is a dict; the request class tells them apart.
_ATTENTION_KEYS = ("window", "attn_window", "attn_windows", "windows", "attn_force_sparse", "attn_dense_above")

# Denoise stage of the unchanged pipeline for the 15 s 1344x768 fox request (50 sigma points, seed 0): one measurement
# through this harness with mode off at main b2782108 on one Blackhole galaxy (mesh 4x8) at 130 W. Rows of that shape
# on that mesh carry their ratio against it (the power limit is not visible here); `speedup_vs_off_job_denoise` is
# the same ratio against a mode-off job of the same run (see `_run_job`).
BASELINE_DENOISE_S = 236.506
BASELINE_DENOISE_SOURCE = (
    "stage_denoising_s of one mode off job at main b2782108 (15 s 1344x768, 50 sigma points, seed 0, fox prompt, "
    "one Blackhole galaxy, mesh 4x8, at 130 W)"
)
BASELINE_SHAPE = {"duration_s": 15.0, "steps": 50, "aspect": (16, 9), "mesh": (4, 8)}


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    """`(defaults, jobs)` of a jobs file, with the defaults merged into every job and the names, keys and
    conditioning inputs checked (`c2s_bench_jobs.load_jobs`)."""
    return c2s_bench_jobs.load_jobs(path)


def _pipeline_build(defaults: dict, jobs: list[dict] | None = None) -> tuple[PipelineSpec, type, dict, dict]:
    """`(spec, pipeline class, create_pipeline kwargs, environment)` from defaults["pipeline"] and, when given, the
    file's jobs (`c2s_bench_jobs.pipeline_spec` resolves the task and checks the jobs against the class):

    - "class": "base" (default) | "turbo" | "hyperflow" | "fast" | "flash" | "pdd" (`_PIPELINE_CLASSES`), "task";
    - "lora_path", "lora_strength": the adapter of a turbo / hyperflow / fast pipeline (refused for the others;
      left out, the class falls back to MINIMAX_H3_LORA_PATH and 1.0);
    - "vsa_sparsity" (fast only): the student's VSA sparsity, 0 = dense; set through MINIMAX_H3_VSA_SPARSITY, which
      the Fast class reads when it builds (the only way to build it dense);
    - "flash_path" (flash), "pdd_export_dir" (pdd), "env" (set before the build), "allow_cache_miss";
    - "sol_config" (a dict of MiniMaxH3SolConfig fields, {} = the class defaults; null = no Sol-Attn) becomes the
      config, "bucket_ladder" a tuple of ints, the plain keys pass through. Anything else is refused."""
    spec = pipeline_spec(defaults, jobs)
    kwargs: dict = {}
    for key, value in spec.kwargs.items():
        if key == "sol_config":
            kwargs[key] = MiniMaxH3SolConfig(**value)
        elif key == "bucket_ladder":
            kwargs[key] = tuple(int(rung) for rung in value)
        else:
            kwargs[key] = value
    return spec, _PIPELINE_CLASSES[spec.class_name], kwargs, dict(spec.env)


def _pipeline_spec(defaults: dict) -> tuple[type, dict, dict]:
    """`(pipeline class, create_pipeline kwargs, environment)` from defaults["pipeline"] alone (`_pipeline_build`)."""
    return _pipeline_build(defaults)[1:]


def _pipeline_kwargs(defaults: dict) -> dict:
    """The `create_pipeline` kwargs of `_pipeline_spec` (kept for the Sol-Attn tooling that reads only those)."""
    return _pipeline_spec(defaults)[1]


def _conditioning_inputs(spec: ConditioningSpec) -> dict:
    """The call kwargs of a job's keyframes or references, built as the repo benches build them
    (`test_bench_flash_minimax_h3._conditioning`, `test_pdd_bench_samples_minimax_h3._references`): PIL images in
    RGB, `reference_from_video_file` with the soundtrack unless the entry declines it, `decode_reference_audio`
    waveforms at their own rate. The pipeline's resize mode stays its served default (`match`) and no
    `aspect_ratio` goes with a keyframe: the canvas is the job's height x width, as in the flash bench."""
    assets = Path(spec.assets_dir)
    if spec.task == "fl2va":
        inputs = {}
        if spec.image:
            inputs["image"] = Image.open(assets / spec.image).convert("RGB")
        if spec.last_image:
            inputs["last_image"] = Image.open(assets / spec.last_image).convert("RGB")
        return inputs
    references = []
    for reference in spec.references:
        if reference.kind == "image":
            references.append(MiniMaxH3Reference(image=Image.open(assets / reference.name).convert("RGB")))
        elif reference.kind == "video":
            references.append(reference_from_video_file(assets / reference.name, with_audio=reference.carries_audio))
        else:
            waveform, sample_rate = decode_reference_audio(assets / reference.name)
            references.append(MiniMaxH3Reference(audio=waveform, sample_rate=sample_rate))
    return {"references": references}


def _media_record(inputs: dict) -> dict:
    """What was decoded: keyframe sizes; per reference its kind, whether it carries audio (a silent file carries
    none whatever the entry asked), frames and fps, samples and rate; the audio count the reference limits see."""
    record: dict = {}
    for key in ("image", "last_image"):
        if key in inputs:
            record[key] = {"size": list(inputs[key].size)}
    if "references" in inputs:
        entries = []
        for reference in inputs["references"]:
            entry: dict = {"kind": reference.kind, "has_audio": reference.audio is not None}
            if reference.image is not None:
                entry["size"] = list(reference.image.size)
            if reference.video is not None:
                entry["frames"] = int(len(reference.video))
                entry["fps"] = reference.fps
            if reference.audio is not None:
                entry["samples"] = int(reference.audio.shape[-1])
                entry["sample_rate"] = reference.sample_rate
            entries.append(entry)
        record["references"] = entries
        record["audio_references"] = sum(1 for reference in inputs["references"] if reference.audio is not None)
    return record


def _pipeline_record(
    pipeline, kwargs: dict, env: dict | None = None, spec: PipelineSpec | None = None, cache: dict | None = None
) -> dict:
    """What the pipeline was built with and resolved to (for the row): the denoise path, the attention backends,
    the class and its adapter, the task and the converted-cache entry, and the sigma grid a request without
    `num_inference_steps` runs on."""
    steps = pipeline._c2s_default_num_inference_steps()
    video_scheduler, audio_scheduler = pipeline._build_schedulers(steps)
    hyperflow = getattr(pipeline, "hyperflow", None)
    lora_path = getattr(pipeline, "lora_path", None)
    flash_layout = getattr(pipeline, "flash_layout", None)
    pdd = getattr(pipeline, "pdd", None)
    return {
        "kwargs": {key: (asdict(value) if key == "sol_config" else value) for key, value in kwargs.items()},
        # What the harness set for the build (MINIMAX_*) plus the chip power limit the process runs under.
        "env": {
            **(env or {}),
            "TT_METAL_TDP_LIMIT_WATTS": os.environ.get("TT_METAL_TDP_LIMIT_WATTS"),
            DIT_FSDP_ENV: os.environ.get(DIT_FSDP_ENV),
            DYNAMIC_LENGTH_ENV: os.environ.get(DYNAMIC_LENGTH_ENV),
        },
        "spec": None if spec is None else spec.record(),
        "task": pipeline.task,
        "transformer_subfolder": pipeline.transformer_subfolder,
        "dit_fsdp": pipeline.dit_fsdp,
        "coresident": pipeline.coresident,
        "cache": cache,
        "flash": None
        if flash_layout is None
        else {
            "dir": str(pipeline.flash_dir),
            "subfolder": pipeline.flash_subfolder,
            "digest": pipeline._flash_digest[:12],
            "gate": flash_layout.gate,
            "dropped_blocks": list(flash_layout.dropped_blocks),
            "layers_kept": len(flash_layout.kept_blocks),
        },
        "pdd": None
        if pdd is None
        else {
            "export_dir": str(pipeline.pdd_export_dir),
            "digest": pipeline._pdd_digest[:12],
            "num_forwards": pdd.num_forwards,
            "pdd_steps": pdd.pdd_steps,
            "step_indices": list(pdd.step_indices),
            "video_shift": pdd.video_shift,
            "audio_shift": pdd.audio_shift,
            "vsa_sparsity": pdd.vsa_sparsity,
            "vsa_tile_size": pdd.vsa_tile_size,
            "vsa_ref_keep_rate": pdd.vsa_ref_keep_rate,
        },
        "class": f"{type(pipeline).__module__}.{type(pipeline).__name__}",
        "mro": [base.__name__ for base in type(pipeline).__mro__ if base.__name__.startswith("MiniMaxH3")],
        "dynamic_length": pipeline.dynamic_length,
        "bucket_denoise": pipeline.bucket_denoise,
        "trace_denoise": pipeline.trace_denoise,
        "trace_audio": pipeline.trace_audio,
        "bucket_ladder": list(pipeline.bucket_ladder),
        "max_sequence_length": pipeline.max_sequence_length,
        "sol_config": None if pipeline.sol_config is None else asdict(pipeline.sol_config),
        "vsa_config": None if pipeline.vsa_config is None else asdict(pipeline.vsa_config),
        "video_shift": pipeline.video_shift,
        "audio_shift": pipeline.audio_shift,
        "lora_path": None if lora_path is None else str(lora_path),
        "lora_strength": getattr(pipeline, "lora_strength", None),
        "lora_digest": getattr(pipeline, "_lora_digest", None),
        "merged_targets": getattr(pipeline, "merged_targets", None),
        "hyperflow": None
        if hyperflow is None
        else {
            "version": hyperflow.version,
            "gate": hyperflow.gate,
            "raw_sigmas": list(hyperflow.sigmas),
            "num_forwards": hyperflow.num_forwards,
        },
        "default_num_inference_steps": steps,
        "video_sigmas": [float(s) for s in video_scheduler.sigmas],
        "audio_sigmas": [float(s) for s in audio_scheduler.sigmas],
    }


class _SolDensityProbe:
    """Reads the Sol pre-pass's kept fraction (`SolPrepass.last_density`, a host readback of the routed mask) on
    chosen calls of one job. The transformer's layers share one pre-pass, called once per layer per forward in
    layer order, so call index = forward * layers + layer. `layers` are probed at every forward and every layer at
    the `all_layers_forwards`."""

    def __init__(self, pipeline, spec: dict) -> None:
        transformer = pipeline._transformer
        if getattr(transformer, "sol_prepass", None) is None:
            raise ValueError("sol_density needs a pipeline built with sol_config")
        self.prepass = transformer.sol_prepass
        self.layers_per_forward = len(transformer.transformer_blocks)
        self.layers = {int(layer) for layer in spec.get("layers") or ()}
        self.all_layers_forwards = {int(forward) for forward in spec.get("all_layers_forwards") or ()}
        self.calls = 0
        self.records: list[list] = []  # [forward, layer, kept fraction]
        self.probed_s = 0.0

    def __enter__(self) -> "_SolDensityProbe":
        prepass = self.prepass
        original = prepass.forward

        def forward(q, k, v, *, scale, report_density=False):
            index = self.calls
            self.calls += 1
            forward_index, layer = divmod(index, self.layers_per_forward)
            probe = layer in self.layers or forward_index in self.all_layers_forwards
            t0 = time.perf_counter()
            out = original(q, k, v, scale=scale, report_density=report_density or probe)
            if probe:
                self.probed_s += time.perf_counter() - t0
                self.records.append([forward_index, layer, prepass.last_density])
            return out

        prepass.forward = forward  # instance attribute: shadows the class method until deleted
        return self

    def __exit__(self, *exc) -> bool:
        del self.prepass.forward
        return False

    def summary(self) -> dict:
        values = [record[2] for record in self.records if record[2] is not None]
        by_forward: dict[int, list] = {}
        for forward_index, _layer, density in self.records:
            if density is not None:
                by_forward.setdefault(forward_index, []).append(density)
        return {
            "calls": self.calls,
            "layers_per_forward": self.layers_per_forward,
            "forwards_seen": -(-self.calls // self.layers_per_forward) if self.layers_per_forward else None,
            "probe_layers": sorted(self.layers),
            "all_layers_forwards": sorted(self.all_layers_forwards),
            "readbacks": len(self.records),
            "probed_calls_s": round(self.probed_s, 3),
            "kept_mean": round(sum(values) / len(values), 6) if values else None,
            "kept_min": min(values) if values else None,
            "kept_max": max(values) if values else None,
            "per_forward_mean": [[f, round(sum(v) / len(v), 6)] for f, v in sorted(by_forward.items())],
            "records": [[f, l, None if d is None else round(d, 6)] for f, l, d in self.records],
        }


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
        for key in _ATTENTION_KEYS + _STATE_KEYS + _REFERENCE_KEYS:
            if key in job:
                request[key] = job[key]
    elif (
        any(job.get(key) is not None for key in _ATTENTION_KEYS)
        or any(job.get(key) for key in _STATE_KEYS)
        or any(job.get(key) is not None for key in _REFERENCE_KEYS)
    ):
        raise ValueError(
            f"job {job.get('name')!r}: {list(_ATTENTION_KEYS + _STATE_KEYS + _REFERENCE_KEYS)} do not go with mode 'off'"
        )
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


def _run_job(pipeline, job: dict, directory: Path, row: dict, off_denoise: dict) -> None:
    """One job. Fills `row` as it goes, so a failure keeps everything measured up to that point. `off_denoise`
    holds `(job name, denoise seconds)` of the first mode-off job of each (duration, steps, aspect) that ran
    before it in this file: the same build and session, so the ratio against it does not go stale."""
    prompt = job.get("prompt", "CALIBRATED_FOX_PROMPT")
    if prompt == "CALIBRATED_FOX_PROMPT":
        prompt = CALIBRATED_FOX_PROMPT
    seed = int(job.get("seed", 0))
    # No "steps" (or null): the class's own sigma points (base 50, HyperFlow its header's 9, Fast 5); the key is
    # then left out of the call, so mode off runs exactly what the plain class runs by default.
    steps = job.get("steps")
    steps = pipeline._c2s_default_num_inference_steps() if steps is None else int(steps)
    duration_s = float(job.get("duration_s", 15))
    aspect = tuple(job.get("aspect", (16, 9)))
    height, width = resolve_canvas_size(*aspect)
    num_frames = get_num_frames(duration_s)
    expected_frames = align_num_frames(num_frames)
    gen = dict(num_frames=num_frames, height=height, width=width, seed=seed)
    if job.get("steps") is not None:
        gen["num_inference_steps"] = steps
    request = _c2s_request(job)
    dump_latents = bool(job.get("dump_latents", False))
    conditioning = conditioning_spec(job)
    row.update(
        {
            "mode": request["mode"],
            "prompt": prompt,
            "seed": seed,
            "steps": steps,
            "steps_from": "job" if job.get("steps") is not None else "pipeline class default",
            "retime": request.get("retime", True) if request["mode"] == "c2s" else None,
            "duration_s": duration_s,
            "frames": expected_frames,
            "canvas": f"{width}x{height}",
            "request": request,
            # The job's task and its conditioning inputs (names, soundtrack flags, counts); `loaded` says what the
            # decoders gave (a silent video carries no audio whatever the entry asked).
            "task": "t2va" if conditioning is None else conditioning.task,
            "conditioning": None if conditioning is None else conditioning.record(),
        }
    )
    if conditioning is not None:
        t_media = time.perf_counter()
        inputs = _conditioning_inputs(conditioning)
        row["conditioning"]["loaded"] = _media_record(inputs)
        row["conditioning"]["decode_s"] = round(time.perf_counter() - t_media, 3)
        # Height and width name the canvas and no aspect_ratio goes with a keyframe (the pipeline's rule).
        row["conditioning"]["aspect_ratio_arg"] = None
        gen.update(inputs)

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
        # A job without `steps` leaves the key out of the call (the class's own grid): record the resolved count.
        row["warm_steps"] = warm_gen.get("num_inference_steps", steps)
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
    if job.get("sol_density"):
        # Readbacks inside the forwards: this pass measures the kept fraction, its times are not clean.
        with _SolDensityProbe(pipeline, job["sol_density"]) as probe:
            output = pipeline(prompt, on_event=sections, c2s={**request, "return_latents": dump_latents}, **gen)
        row["sol_density"] = probe.summary()
    else:
        output = pipeline(prompt, on_event=sections, c2s={**request, "return_latents": dump_latents}, **gen)
    ttnn.synchronize_device(pipeline.mesh_device)
    t_generated = time.perf_counter()
    # The packed length of the measured request (the base pipeline's own record: reference and keyframe rows are
    # inside the logical count; it reports no per-reference row counts).
    seq_len = pipeline.last_seq_len
    row["seq_logical"] = None if seq_len is None else int(seq_len.logical)
    row["seq_padded_pipeline"] = None if seq_len is None else int(seq_len.padded)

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
        # The baked-in number comes from one Blackhole galaxy: another mesh or arch gets no ratio against it.
        and tuple(pipeline.mesh_device.shape) == BASELINE_SHAPE["mesh"]
        and is_blackhole()
    )
    start_forward = int((request.get("start") or {}).get("forward", 0))
    whole_request = start_forward == 0
    denoise_s = stages.get("denoising")
    shape = (duration_s, steps, aspect)
    reference = off_denoise.get(shape)
    if reference is None and request["mode"] == "off" and whole_request and denoise_s:
        off_denoise[shape] = (job["name"], denoise_s)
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
            # Per stage: the condition video rows (keyframe anchors or reference blocks at that grid) and the
            # condition audio rows (reference soundtracks and audio references) the call's layout held; the
            # reference path's switches and the pipeline's own description of the blocks it carried (None without).
            "condition_rows_per_stage": [stage.get("condition_rows") for stage in report["stages"]],
            "condition_audio_rows_per_stage": [stage.get("condition_audio_rows") for stage in report["stages"]],
            "ref_pool": report.get("ref_pool"),
            "vsa_coarse": report.get("vsa_coarse"),
            "references": report.get("references"),
            "keyframes": report.get("keyframes"),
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
            else "not computed: the baseline is 15 s, 50 sigma points, 16:9, one Blackhole galaxy (4x8)",
            # Against the first mode-off job of the same length that ran before this one in the same file.
            "off_job": None if reference is None else reference[0],
            "speedup_vs_off_job_denoise": round(reference[1] / denoise_s, 4)
            if (reference is not None and whole_request and denoise_s)
            else None,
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
            entry["sha256"] = file_sha256(entry["file"])
    if request.get("dump_states") and is_host():
        row["states"] = output.save_states(directory / "states")
        for state in row["states"]:
            for part in ("video", "audio"):
                if part in state:
                    state[part]["sha256"] = file_sha256(state[part]["file"])

    for key, name in (("y4m", "sha256_y4m"), ("wav", "sha256_wav")):
        if key in paths:
            row[name] = file_sha256(paths[key])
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
    defaults, jobs = load_jobs(jobs_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    label = os.environ.get("C2S_TAG", out_root.name)
    spec, pipeline_cls, pipeline_kwargs, pipeline_env = _pipeline_build(defaults, jobs)
    os.environ.update(pipeline_env)
    # The base partitions the class reads for the task (Flash and PDD bring their own transformer).
    weights = weights_dir(*pipeline_cls._base_partitions(spec.task))
    # The converted-weight cache entry the class will look up, named before anything is built: a miss converts the
    # transformer (tens of GB) into the shared cache folder, which only the block's allow_cache_miss permits.
    preset = resolve_mesh_preset(tuple(mesh_device.shape))
    cache = cache_check(
        spec,
        cache_root=os.environ.get(CACHE_DIR_ENV),
        mesh_shape=tuple(mesh_device.shape),
        tp_axis=preset["tp_axis"],
        sp_axis=preset["sp_axis"],
        preset_dynamic_length=preset.get("dynamic_length", False),
        preset_dit_fsdp=preset.get("dit_fsdp"),
    )
    logger.info(
        f"C2S_BENCH pipeline {pipeline_cls.__name__} task {spec.task} ({spec.task_source}) from the jobs file: "
        f"kwargs {pipeline_kwargs}, env {pipeline_env}; converted cache {json.dumps(cache)}"
    )
    if not cache["hit"] and not spec.allow_cache_miss:
        pytest.fail(
            f"no complete converted-weight cache entry for key {cache['key']!r} (entry {cache['entry']}): building "
            "would convert the transformer into the shared cache; check the key (task, FSDP, adapter, flash_path, "
            "VSA) or set defaults.pipeline.allow_cache_miss",
            pytrace=False,
        )

    t_create = time.perf_counter()
    init_warmup = os.environ.get("H3_E2E_INIT_WARMUP", "1") == "1"
    warmup = pipeline_kwargs.pop("warmup", init_warmup)
    pipeline = pipeline_cls.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights,
        vae_output_type="yuv420",
        warmup=warmup,
        task=spec.task,
        **pipeline_kwargs,
    )
    ttnn.synchronize_device(pipeline.mesh_device)
    create_s = time.perf_counter() - t_create
    built_key = pipeline._transformer_spec()["subfolder"]
    cache["key_after_build"] = built_key
    cache["key_confirmed"] = built_key == cache["key"]
    cache["warmup"] = warmup
    if not cache["key_confirmed"]:
        logger.error(
            f"C2S_BENCH the pipeline keyed its transformer as {built_key!r}; the pre-build check said {cache['key']!r}"
        )
    pipeline_record = _pipeline_record(pipeline, pipeline_kwargs, pipeline_env, spec=spec, cache=cache)
    logger.info(
        f"C2S_BENCH pipeline ready in {create_s:.1f} s, {mesh_device.num_program_cache_entries()} programs cached, "
        f"{len(jobs)} jobs: {[job['name'] for job in jobs]}; pipeline {json.dumps(pipeline_record)}"
    )

    failed: list[str] = []
    off_denoise: dict = {}  # the mode-off denoise times of this run, by (duration, steps, aspect)
    for index, job in enumerate(jobs):
        name = job["name"]
        directory = out_root / name
        directory.mkdir(parents=True, exist_ok=True)
        row = {
            "label": label,
            "job": name,
            "job_index": index,
            "mesh": [int(n) for n in mesh_device.shape],
            "arch": ttnn.get_arch_name(),
            "note": job.get("note"),
            "utc_start": _utc(),
            "create_s": round(create_s, 1),
            "programs_before": mesh_device.num_program_cache_entries(),
            "pipeline": pipeline_record,
        }
        logger.info(f"C2S_JOB_START {index + 1}/{len(jobs)} {name}: {json.dumps(job)[:600]}")
        t_job = time.perf_counter()
        try:
            _run_job(pipeline, job, directory, row, off_denoise)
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
                    "speedup_vs_off_job_denoise",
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
