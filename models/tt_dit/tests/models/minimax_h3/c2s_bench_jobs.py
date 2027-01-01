# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Job files of the C2S bench harness (`test_c2s_bench_minimax_h3.py`), without the pipeline code: the job key set,
the pipeline block (`defaults["pipeline"]`), a job's conditioning inputs (keyframes or references by asset file
name under `assets_dir`), its task, and the converted-weight-cache key the pipeline class will look up. Plain
Python (no ttnn, torch or PIL), so a job file can be checked on any machine before a pipeline is built.

Conditioning keys: `image` / `last_image` (fl2va), `references` (`[{"image": name} | {"video": name, "with_audio":
bool} | {"audio": name}, ...]` in the order the model reads them; with_audio defaults to true), `ref_pool` and
`vsa_coarse` (`C2SRequest`). Pipeline block keys beyond the harness's: `task`, `flash_path` (else
MINIMAX_H3_FLASH_PATH), `pdd_export_dir` (required for pdd), `env` (set before the build) and `allow_cache_miss`
(a miss converts tens of GB into the shared cache folder).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------------------------------- the job file

JOB_KEYS = frozenset(
    {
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
        # Mode c2s: a named setting (`C2SRequest.preset`: "h3", the measured H3 setting, or "paper-wan"); the keys
        # after it fill in or override it.
        "preset",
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
        "pipeline",
        "sol_density",
        # Conditioning inputs (this module).
        "image",
        "last_image",
        "references",
        "assets_dir",
        # Request keys of the reference path (`C2SRequest.ref_pool`, `vsa_coarse`).
        "ref_pool",
        "vsa_coarse",
        # The step cache of the request (the pipeline's `step_cache` argument: a dict of STEP_CACHE_KEYS, any mode)
        # and the one-window-per-full-grid-stage switch (`C2SRequest.windows_fixed`, every mode but off).
        "step_cache",
        "windows_fixed",
        # The window-mask cache's per-chip DRAM budget in MB (`C2SRequest.mask_cache_mb`, every mode but off; null =
        # the pipeline's constant).
        "mask_cache_mb",
    }
)
# `step_cache_minimax_h3.STEP_CACHE_KEYS`: the threshold on block 0's relative change, the warm-up steps, the cap on
# cached steps in a row (null = none) and the TaylorSeer order (0 or 1).
STEP_CACHE_KEYS = ("threshold", "warmup", "max_consecutive", "taylorseer")
TAYLORSEER_ORDERS = (0, 1)

PIPELINE_CLASSES = ("base", "turbo", "hyperflow", "fast", "flash", "pdd")
ADAPTER_CLASSES = ("turbo", "hyperflow", "fast")
# References in a C2S mode run on the classes whose student serves ref2va (the mixin's `c2s_references`).
C2S_REFERENCE_CLASSES = ("base", "hyperflow", "flash", "pdd")
TASKS = ("t2va", "ref2va")
# `create_pipeline` kwargs the pipeline block passes through unchanged.
PIPELINE_PLAIN_KEYS = (
    "dynamic_length",
    "trace_denoise",
    "bucket_denoise",
    "max_sequence_length",
    "dit_fsdp",
    "coresident",
    "warmup",
)
PIPELINE_BLOCK_KEYS = (
    "class",
    "task",
    "sol_config",
    "bucket_ladder",
    "lora_path",
    "lora_strength",
    "vsa_sparsity",
    "flash_path",
    "pdd_export_dir",
    "env",
    "allow_cache_miss",
) + PIPELINE_PLAIN_KEYS

# The Flash checkpoint's partition per task (`pipeline_minimax_h3_flash.FLASH_SUBFOLDERS`) and the variable the Flash
# class reads for its snapshot directory when no `flash_path` is given; the cache key derives from the partition's
# files (`flash_partition_digest`), so a snapshot other than the converted one keys a new entry.
FLASH_SUBFOLDERS = {"t2va": "fl2va_bf16", "ref2va": "ref2va_bf16"}
FLASH_PATH_ENV = "MINIMAX_H3_FLASH_PATH"
# The PDD class takes its export directory as a kwarg only (`pipeline_minimax_h3_pdd`: no environment variable).
PDD_CONTRACT_FILE = "fastvideo_inference.json"
PDD_TRANSFORMER = "transformer_ref"
# `pipeline_minimax_h3_fast.FASTH3_VSA_SPARSITY`: the Fast class builds with VSA unless the env says 0.
FASTH3_VSA_SPARSITY = 0.9

DIT_FSDP_ENV = "MINIMAX_H3_DIT_FSDP"
DYNAMIC_LENGTH_ENV = "MINIMAX_H3_DYNAMIC_LENGTH"
VSA_SPARSITY_ENV = "MINIMAX_H3_VSA_SPARSITY"
# `weights_minimax_h3.LORA_PATH_ENV` and `LORA_STRENGTH_ENV`: the adapter file and its strength the adapter classes
# read when no `lora_path` / `lora_strength` is given (the strength is part of the cache key).
LORA_PATH_ENV = "MINIMAX_H3_LORA_PATH"
LORA_STRENGTH_ENV = "MINIMAX_H3_LORA_STRENGTH"
CACHE_DIR_ENV = "TT_DIT_CACHE_DIR"
# `pipeline_minimax_h3.MODEL_NAME` and `utils.cache.CACHE_DICT_FILE` (the completeness marker of an entry).
MODEL_NAME = "minimax-h3"
CACHE_DICT_FILE = "cache_dict.json"
INDEX_FILE = "diffusion_pytorch_model.safetensors.index.json"

# `packing_ref2va`'s documented per-request limits; soundtracks also count as audio, but only the pipeline knows
# which file carries one, so the audio count here is of audio files alone.
MAX_REFERENCE_IMAGES = 9
MAX_REFERENCE_VIDEOS = 3
MAX_REFERENCE_AUDIOS = 3
MAX_REFERENCES = 12


def load_jobs(path) -> tuple:
    """`(defaults, jobs)` of a jobs file, with the defaults merged into every job and the names, keys, and
    conditioning inputs checked. A bare list is a jobs list without defaults."""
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
        unknown = set(job) - JOB_KEYS
        if unknown:
            raise ValueError(f"{path}: job {name!r} has unknown keys {sorted(unknown)}")
        try:
            conditioning_spec(job)
            step_cache_setting(job)
            if not isinstance(job.get("windows_fixed", False), bool):
                raise ValueError(f"'windows_fixed' must be true or false, got {job.get('windows_fixed')!r}")
            budget = job.get("mask_cache_mb")
            if budget is not None and (
                isinstance(budget, bool)
                or not isinstance(budget, (int, float))
                or not math.isfinite(budget)
                or budget <= 0
            ):
                raise ValueError(f"'mask_cache_mb' must be a number of MB above 0 or null, got {budget!r}")
        except ValueError as error:
            raise ValueError(f"{path}: job {name!r}: {error}") from None
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: job names must be unique, got {names}")
    return defaults, jobs


def step_cache_setting(job: dict):
    """The job's `step_cache` as the pipeline will read it (`step_cache_minimax_h3.step_cache_setting`'s rule, without
    the pipeline code): None when the key is absent or null, else the dict with every key present and typed; a
    threshold of 0 is off and gives None too. Raises on a malformed value."""
    value = job.get("step_cache")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"'step_cache' must be an object of {STEP_CACHE_KEYS} or null, got {value!r}")
    unknown = set(value) - set(STEP_CACHE_KEYS)
    if unknown:
        raise ValueError(f"'step_cache' has unknown keys {sorted(unknown)}; the keys are {STEP_CACHE_KEYS}")
    if value.get("threshold") is None:
        raise ValueError("'step_cache' needs 'threshold' (0 = off)")
    try:
        threshold = float(value["threshold"])
        warmup = int(value.get("warmup") or 0)
        cap = value.get("max_consecutive")
        cap = None if cap is None else int(cap)
        order = int(value.get("taylorseer") or 0)
    except (TypeError, ValueError) as error:
        raise ValueError(f"'step_cache': {error}") from None
    if threshold == 0.0:
        return None
    if not threshold > 0.0:
        raise ValueError(f"'step_cache': threshold must be a positive number, got {threshold!r}")
    if warmup < 0:
        raise ValueError(f"'step_cache': warmup must be 0 or more steps, got {warmup!r}")
    if cap is not None and cap < 1:
        raise ValueError(f"'step_cache': max_consecutive must be null or 1 or more, got {cap!r}")
    if order not in TAYLORSEER_ORDERS:
        raise ValueError(f"'step_cache': taylorseer must be one of {TAYLORSEER_ORDERS}, got {order!r}")
    return {"threshold": threshold, "warmup": warmup, "max_consecutive": cap, "taylorseer": order}


def step_cache_argument(job: dict):
    """The pipeline's `step_cache` argument for the job: its `step_cache` object as given (checked as above), or None
    when the key is absent or null, when the argument is left out and MINIMAX_H3_STEP_CACHE decides. A threshold of
    0 is passed on: the pipeline takes an explicit 0 as off without reading the variable, whereas an argument left
    out would let the variable turn the cache on."""
    step_cache_setting(job)
    value = job.get("step_cache")
    return None if value is None else dict(value)


# ---------------------------------------------------------------------------------------------- conditioning inputs


@dataclass(frozen=True)
class ReferenceSpec:
    """One `references` entry: an image, a video (with or without its soundtrack) or an audio file."""

    kind: str
    name: str
    with_audio: bool | None = None  # video only; None = the loader's default (the soundtrack is carried)

    @property
    def carries_audio(self) -> bool:
        """Whether the loader is asked for the file's soundtrack (a silent file has none to carry)."""
        return self.kind == "video" and self.with_audio is not False

    def record(self) -> dict:
        entry = {"kind": self.kind, "name": self.name}
        if self.kind == "video":
            entry["with_audio"] = self.carries_audio
        return entry


@dataclass(frozen=True)
class ConditioningSpec:
    """The keyframes (fl2va) or the references (ref2va) of one job, as file names under `assets_dir`."""

    task: str
    assets_dir: str
    image: str | None = None
    last_image: str | None = None
    references: tuple = ()

    @property
    def keyframes(self) -> tuple:
        return tuple(name for name in (self.image, self.last_image) if name)

    def paths(self) -> list:
        root = Path(self.assets_dir)
        names = list(self.keyframes) + [reference.name for reference in self.references]
        return [root / name for name in names]

    def counts(self) -> dict:
        kinds = [reference.kind for reference in self.references]
        return {
            "keyframes": len(self.keyframes),
            "images": kinds.count("image"),
            "videos": kinds.count("video"),
            "videos_with_audio": sum(1 for reference in self.references if reference.carries_audio),
            "audios": kinds.count("audio"),
            "references": len(kinds),
        }

    def record(self) -> dict:
        return {
            "task": self.task,
            "assets_dir": self.assets_dir,
            "image": self.image,
            "last_image": self.last_image,
            "references": [reference.record() for reference in self.references],
            "counts": self.counts(),
        }


def _asset_name(value, what: str) -> str:
    if not isinstance(value, str) or not value or "/" in value or "\\" in value or value.startswith("."):
        raise ValueError(f"{what} must be a plain file name under assets_dir, got {value!r}")
    return value


def _reference_spec(index: int, entry) -> ReferenceSpec:
    if not isinstance(entry, dict):
        raise ValueError(f"references[{index}] must be an object, got {type(entry).__name__}")
    kinds = [kind for kind in ("image", "video", "audio") if kind in entry]
    if len(kinds) != 1:
        raise ValueError(f"references[{index}] must hold exactly one of image, video, audio, got {sorted(entry)}")
    kind = kinds[0]
    extra = set(entry) - {kind, "with_audio"}
    if extra:
        raise ValueError(f"references[{index}] has unknown keys {sorted(extra)}")
    with_audio = entry.get("with_audio")
    if with_audio is not None and (kind != "video" or not isinstance(with_audio, bool)):
        raise ValueError(f"references[{index}]: with_audio is a boolean of a video entry")
    return ReferenceSpec(kind=kind, name=_asset_name(entry[kind], f"references[{index}].{kind}"), with_audio=with_audio)


def conditioning_spec(job: dict):
    """The job's `ConditioningSpec`, or None for a text-only (t2va) job. Raises on a malformed job."""
    image, last_image, references = job.get("image"), job.get("last_image"), job.get("references")
    if image is None and last_image is None and references is None:
        return None
    if references is not None and (image is not None or last_image is not None):
        raise ValueError("keyframes (image, last_image) and references are different tasks; give one kind")
    assets_dir = job.get("assets_dir")
    if not isinstance(assets_dir, str) or not assets_dir:
        raise ValueError("a job with image, last_image or references needs 'assets_dir' (usually in the defaults)")
    if references is None:
        return ConditioningSpec(
            task="fl2va",
            assets_dir=assets_dir,
            image=None if image is None else _asset_name(image, "image"),
            last_image=None if last_image is None else _asset_name(last_image, "last_image"),
        )
    if not isinstance(references, list) or not references:
        raise ValueError("references must be a non-empty list")
    spec = ConditioningSpec(
        task="ref2va",
        assets_dir=assets_dir,
        references=tuple(_reference_spec(index, entry) for index, entry in enumerate(references)),
    )
    counts = spec.counts()
    for key, limit in (
        ("images", MAX_REFERENCE_IMAGES),
        ("videos", MAX_REFERENCE_VIDEOS),
        ("audios", MAX_REFERENCE_AUDIOS),
        ("references", MAX_REFERENCES),
    ):
        if counts[key] > limit:
            raise ValueError(f"at most {limit} {key} per request, got {counts[key]}")
    return spec


def job_task(job: dict) -> str:
    """`t2va`, `fl2va` or `ref2va`: what the job's inputs make it."""
    spec = conditioning_spec(job)
    return "t2va" if spec is None else spec.task


def pipeline_task_of(task: str) -> str:
    """The pipeline task that serves a job task: `t2va` serves t2va and fl2va, `ref2va` serves ref2va."""
    return "ref2va" if task == "ref2va" else "t2va"


def conditioning_digest(job: dict, prompt: str) -> str:
    """Twelve hex characters naming the job's prompt and conditioning inputs (the keyframes or references, their
    asset files and audio flags). The harness keys its mode-off baseline with them: text, condition and reference
    rows all change the denoise work, so a ratio is only taken against an off job of the same inputs. `prompt` is
    the text as sent (the harness resolves its placeholder)."""
    spec = conditioning_spec(job)
    payload = {"prompt": prompt, "conditioning": None if spec is None else spec.record()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def conditioning_from_case(case: dict, with_audio=None) -> dict:
    """The conditioning job keys of a benchmark-kit case (`cases.json`: task, images, videos, audios), as the
    repo's flash bench reads it: fl2va = first image (+ last image), ref2va = images, then videos, then audio
    files. `with_audio` is an optional list of booleans, one per video, for a video loaded without its soundtrack
    (the PDD bench's way of keeping REF2VA-M at three audio references)."""
    task = case.get("task")
    if task == "t2va":
        return {}
    if task == "fl2va":
        images = list(case.get("images") or [])
        if not images:
            raise ValueError(f"case {case.get('id')!r}: fl2va needs at least one image")
        job = {"image": images[0]}
        if len(images) > 1:
            job["last_image"] = images[1]
        if len(images) > 2:
            raise ValueError(f"case {case.get('id')!r}: fl2va takes at most two images (first, last)")
        return job
    if task != "ref2va":
        raise ValueError(f"case {case.get('id')!r}: unknown task {task!r}")
    videos = list(case.get("videos") or [])
    flags = list(with_audio) if with_audio is not None else [None] * len(videos)
    if len(flags) != len(videos):
        raise ValueError(f"case {case.get('id')!r}: with_audio needs one entry per video ({len(videos)})")
    references = [{"image": name} for name in case.get("images") or []]
    for name, flag in zip(videos, flags):
        references.append({"video": name} if flag is None else {"video": name, "with_audio": bool(flag)})
    references += [{"audio": name} for name in case.get("audios") or []]
    return {"references": references}


# --------------------------------------------------------------------------------------------------- pipeline block


@dataclass
class PipelineSpec:
    """`defaults["pipeline"]` resolved: the class, the task, the `create_pipeline` kwargs (plain values: a Sol config
    stays a dict, a ladder a list; the harness converts them), the environment to set before the build."""

    class_name: str = "base"
    task: str = "t2va"
    task_source: str = "default"
    kwargs: dict = field(default_factory=dict)
    env: dict = field(default_factory=dict)
    allow_cache_miss: bool = False

    @property
    def lora_path(self):
        return self.kwargs.get("lora_path")

    @property
    def lora_strength(self) -> float:
        return float(self.kwargs.get("lora_strength", 1.0))

    @property
    def flash_path(self):
        return self.kwargs.get("flash_path")

    @property
    def pdd_export_dir(self):
        return self.kwargs.get("pdd_export_dir")

    def record(self) -> dict:
        return {
            "class": self.class_name,
            "task": self.task,
            "task_source": self.task_source,
            "kwargs": dict(self.kwargs),
            "env": dict(self.env),
            "allow_cache_miss": self.allow_cache_miss,
        }


def pipeline_spec(defaults: dict, jobs=None) -> PipelineSpec:
    """Resolve `defaults["pipeline"]`; with `jobs` (the merged jobs of the file) the task follows them when the block
    gives none, and the jobs are checked against the class: one pipeline serves one task (`t2va` for t2va and fl2va
    jobs, `ref2va` for references; a mix is refused), `fast` takes no keyframes, `pdd` is ref2va only, references in
    a C2S mode need `C2S_REFERENCE_CLASSES`. `flash` needs `flash_path` (or MINIMAX_H3_FLASH_PATH) and `pdd` needs
    `pdd_export_dir`: the cache key derives from the files there, so neither has a default."""
    block = defaults.get("pipeline") or {}
    if not isinstance(block, dict):
        raise ValueError("defaults['pipeline'] must be an object")
    unknown = set(block) - set(PIPELINE_BLOCK_KEYS)
    if unknown:
        raise ValueError(f"defaults['pipeline'] keys {sorted(unknown)} are not ones the harness passes")
    name = block.get("class", "base")
    if name not in PIPELINE_CLASSES:
        raise ValueError(f"defaults['pipeline']['class'] must be one of {sorted(PIPELINE_CLASSES)}, got {name!r}")

    job_tasks = {}
    if jobs is not None:
        for job in jobs:
            job_tasks[job.get("name")] = job_task(job)
    families = {pipeline_task_of(task) for task in job_tasks.values()}
    if len(families) > 1:
        mixed = {task: [n for n, t in job_tasks.items() if pipeline_task_of(t) == task] for task in sorted(families)}
        raise ValueError(f"one pipeline serves one task; split the file: {mixed}")

    task = block.get("task")
    if task is not None:
        if task not in TASKS:
            raise ValueError(f"defaults['pipeline']['task'] must be one of {TASKS}, got {task!r}")
        source = "pipeline block"
    elif name == "pdd":
        task, source = "ref2va", "class"
    elif families:
        task, source = families.pop(), "jobs"
    else:
        task, source = "t2va", "default"
    if jobs is not None:
        wrong = [n for n, t in job_tasks.items() if pipeline_task_of(t) != task]
        if wrong:
            raise ValueError(f"jobs {wrong} are not {task!r} jobs, which this file's pipeline serves")
    if name == "pdd" and task != "ref2va":
        raise ValueError(f"the pdd class is a ref2va student, got task {task!r}")
    if name == "flash" and task not in FLASH_SUBFOLDERS:
        raise ValueError(f"the flash class serves {sorted(FLASH_SUBFOLDERS)}, got task {task!r}")
    if jobs is not None:
        if name == "fast":
            keyframed = [n for n, t in job_tasks.items() if t == "fl2va"]
            if keyframed:
                raise ValueError(f"the fast class takes no keyframes (FastH3 is t2va only): jobs {keyframed}")
        if name not in C2S_REFERENCE_CLASSES:
            with_references = [
                job.get("name")
                for job in jobs
                if job.get("mode", "off") != "off" and job_tasks[job.get("name")] == "ref2va"
            ]
            if with_references:
                raise ValueError(
                    f"the {name!r} class takes no references in a C2S mode (references run on "
                    f"{C2S_REFERENCE_CLASSES}): jobs {with_references}"
                )

    spec = PipelineSpec(class_name=name, task=task, task_source=source)
    for key, value in block.items():
        if key in ("class", "task"):
            continue
        if key == "allow_cache_miss":
            if not isinstance(value, bool):
                raise ValueError("defaults['pipeline']['allow_cache_miss'] must be a boolean")
            spec.allow_cache_miss = value
        elif key == "env":
            if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
                raise ValueError("defaults['pipeline']['env'] must be an object of variable names")
            spec.env.update({k: str(v) for k, v in value.items()})
        elif key == "sol_config":
            if value is not None:
                if not isinstance(value, dict):
                    raise ValueError(
                        "defaults['pipeline']['sol_config'] must be an object of MiniMaxH3SolConfig fields"
                    )
                spec.kwargs[key] = dict(value)
        elif key == "bucket_ladder":
            spec.kwargs[key] = [int(rung) for rung in value]
        elif key in ("lora_path", "lora_strength"):
            if name not in ADAPTER_CLASSES:
                raise ValueError(
                    f"defaults['pipeline'] key {key!r} needs an adapter class ({ADAPTER_CLASSES}), not {name!r}"
                )
            if value is not None:
                spec.kwargs[key] = str(value) if key == "lora_path" else float(value)
        elif key == "vsa_sparsity":
            if name != "fast":
                raise ValueError("defaults['pipeline'] key 'vsa_sparsity' belongs to the 'fast' class")
            if value is not None:
                spec.env[VSA_SPARSITY_ENV] = str(float(value))
        elif key == "flash_path":
            if name != "flash":
                raise ValueError("defaults['pipeline'] key 'flash_path' belongs to the 'flash' class")
            if value is not None:
                spec.kwargs[key] = str(value)
        elif key == "pdd_export_dir":
            if name != "pdd":
                raise ValueError("defaults['pipeline'] key 'pdd_export_dir' belongs to the 'pdd' class")
            if value is not None:
                spec.kwargs[key] = str(value)
        else:  # a PIPELINE_PLAIN_KEYS key: the check against PIPELINE_BLOCK_KEYS above left no other
            spec.kwargs[key] = value
    if name == "flash" and "flash_path" not in spec.kwargs:
        env_path = spec.env.get(FLASH_PATH_ENV) or os.environ.get(FLASH_PATH_ENV)
        if not env_path:
            raise ValueError(
                "the 'flash' class needs defaults['pipeline']['flash_path'] (the snapshot directory holding "
                f"{' and '.join(FLASH_SUBFOLDERS.values())}) or {FLASH_PATH_ENV}"
            )
        spec.kwargs["flash_path"] = env_path
    if name == "pdd" and "pdd_export_dir" not in spec.kwargs:
        raise ValueError(
            "the 'pdd' class needs defaults['pipeline']['pdd_export_dir'] (the export directory holding "
            f"{PDD_TRANSFORMER}/ and {PDD_CONTRACT_FILE})"
        )
    if name in ADAPTER_CLASSES and "lora_path" not in spec.kwargs:
        env_path = spec.env.get(LORA_PATH_ENV) or os.environ.get(LORA_PATH_ENV)
        if not env_path:
            raise ValueError(f"the {name!r} class needs defaults['pipeline']['lora_path'] (or {LORA_PATH_ENV})")
        spec.kwargs["lora_path"] = env_path
    if name in ADAPTER_CLASSES:
        # The strength the same way (the block, else the variable from the block's env, then the process
        # environment, else 1.0), always into the kwargs: left out, the factory reads the variable itself, and the
        # key this module names and the key the build uses must start from one number.
        if "lora_strength" not in spec.kwargs:
            raw = spec.env.get(LORA_STRENGTH_ENV) or os.environ.get(LORA_STRENGTH_ENV)
            try:
                spec.kwargs["lora_strength"] = float(raw) if raw else 1.0
            except ValueError:
                raise ValueError(f"{LORA_STRENGTH_ENV}={raw!r} must be a number") from None
        if not spec.kwargs["lora_strength"] > 0:
            raise ValueError(f"lora_strength must be positive, got {spec.kwargs['lora_strength']!r}")
    return spec


# ------------------------------------------------------------------------------------------- the converted-cache key
#
# `MiniMaxH3Pipeline._transformer_spec` names an entry `<transformer|transformer_ref>_<weight mode><class part>[_vsa]`
# under `TT_DIT_CACHE_DIR/minimax-h3/`, complete when `cache_dict.json` is in its mesh subfolder
# (`utils.cache.model_cache_dir`). The weight mode is `resident_adaln[_fsdp]`; the class part is the adapter stem and
# digest (Turbo / HyperFlow / Fast), `_flash_<partition>_<digest>` or `_pdd_<digest>`.


def file_sha256(path) -> str:
    """`pipeline_minimax_h3_turbo._file_digest`: the sha256 of a whole file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_id(*paths) -> str:
    """`utils.cache.checkpoint_id`: per file the Hugging Face blob hash it resolves to, else the resolved path,
    size and modification time."""

    def file_id(path) -> str:
        real = Path(os.path.realpath(path))
        if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", real.name):
            return real.name[:16]
        stat = real.stat()
        return hashlib.sha256(f"{real}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:16]

    ids = [file_id(path) for path in paths]
    return ids[0] if len(ids) == 1 else hashlib.sha256(":".join(ids).encode()).hexdigest()[:16]


def flash_partition_digest(directory) -> str:
    """`pipeline_minimax_h3_flash.flash_digest` of a partition directory (config, index, the indexed shards)."""
    directory = Path(directory)
    index = directory / INDEX_FILE
    shards = sorted({directory / name for name in json.loads(index.read_text())["weight_map"].values()})
    layout = hashlib.sha256((directory / "config.json").read_bytes() + index.read_bytes()).hexdigest()
    return hashlib.sha256(f"{layout}:{checkpoint_id(*shards)}".encode()).hexdigest()


def pdd_export_digest(transformer_dir) -> str:
    """`pipeline_minimax_h3_pdd._export_digest`: the export's checkpoint-identity aggregate, else the index's hash."""
    transformer_dir = Path(transformer_dir)
    identity = transformer_dir.parent / "checkpoint-identity.json"
    if identity.is_file():
        return json.loads(identity.read_text())["aggregate_sha256"]
    return hashlib.sha256((transformer_dir / INDEX_FILE).read_bytes()).hexdigest()


def _env_flag(environ, name: str):
    raw = environ.get(name)
    if raw is None:
        return None
    if raw not in ("0", "1"):
        raise ValueError(f"{name}={raw!r} must be '0' or '1'")
    return raw == "1"


def resolve_dynamic_length(kwargs: dict, environ, preset_dynamic_length: bool = True) -> bool:
    """`_resolve_denoise_path`'s rule: the kwarg, else MINIMAX_H3_DYNAMIC_LENGTH, else the preset's default, which
    a bucketed kwarg (trace_denoise, bucket_denoise, bucket_ladder) pins to the bucketed path."""
    if kwargs.get("dynamic_length") is not None:
        return bool(kwargs["dynamic_length"])
    from_env = _env_flag(environ, DYNAMIC_LENGTH_ENV)
    if from_env is not None:
        return from_env
    pinned = any(kwargs.get(key) is not None for key in ("trace_denoise", "bucket_denoise", "bucket_ladder"))
    return bool(preset_dynamic_length) and not pinned


def resolve_dit_fsdp(kwargs: dict, environ, task: str, dynamic_length: bool, preset_dit_fsdp=None) -> tuple:
    """`_resolve_dit_fsdp`'s rule, as `(dit_fsdp, source)`: MINIMAX_H3_DIT_FSDP, else the kwarg, else the preset,
    else on for dynamic-length ref2va only."""
    from_env = _env_flag(environ, DIT_FSDP_ENV)
    if from_env is not None:
        return from_env, f"from {DIT_FSDP_ENV}"
    if kwargs.get("dit_fsdp") is not None:
        return bool(kwargs["dit_fsdp"]), "kwarg"
    if preset_dit_fsdp is not None:
        return bool(preset_dit_fsdp), "preset"
    if dynamic_length and task == "ref2va":
        return True, "dynamic ref2va"
    return False, "default"


def resolve_vsa(spec: PipelineSpec, environ) -> bool:
    """Whether the class builds with a VSA config (`_vsa` in the key): Fast at its trained 0.9, PDD at its
    contract's sparsity, both unless MINIMAX_H3_VSA_SPARSITY says 0; the other classes never."""
    if spec.class_name == "fast":
        trained = FASTH3_VSA_SPARSITY
    elif spec.class_name == "pdd":
        contract = json.loads((Path(spec.pdd_export_dir) / PDD_CONTRACT_FILE).read_text())
        trained = float(contract["vsa_sparsity"])
    else:
        return False
    raw = environ.get(VSA_SPARSITY_ENV)
    return bool(trained if raw is None else float(raw))


def cache_key(
    spec: PipelineSpec,
    *,
    dit_fsdp: bool,
    vsa: bool = False,
    lora_digest=None,
    flash_digest=None,
    pdd_digest=None,
) -> str:
    """The cache subfolder name the class's `_transformer_spec` will use (digests given, see the digest helpers)."""
    subfolder = "transformer_ref" if spec.task == "ref2va" else "transformer"
    key = f"{subfolder}_resident_adaln_fsdp" if dit_fsdp else f"{subfolder}_resident_adaln"
    if spec.class_name in ADAPTER_CLASSES:
        if not lora_digest:
            raise ValueError(f"the {spec.class_name!r} key needs the adapter file's digest")
        key += f"_{Path(spec.lora_path).stem}_{lora_digest[:12]}_x{spec.lora_strength!r}"
    elif spec.class_name == "flash":
        if not flash_digest:
            raise ValueError("the flash key needs the partition digest")
        key += f"_flash_{FLASH_SUBFOLDERS[spec.task]}_{flash_digest[:12]}"
    elif spec.class_name == "pdd":
        if not pdd_digest:
            raise ValueError("the pdd key needs the export digest")
        key += f"_pdd_{pdd_digest[:12]}"
    if vsa:
        key += "_vsa"
    return key


def cache_entry_dir(cache_root, key: str, mesh_shape, tp_axis: int = 0, sp_axis: int = 1, ownership: str = "") -> Path:
    """`utils.cache.model_cache_dir` for the DiT: root / minimax-h3 / key / TP<tp>_<axis>_SP<sp>_<axis>_mesh<R>x<C>_bf16,
    then `ownership` when given: on a multi-host mesh the loader keys each host's part by the mesh coordinates it
    holds (`host_coords_r<a>-<b>_c<c>-<d>`, its `_cache_ownership_suffix`; single host: none), and the caller passes
    the loader's own answer. TP and SP take the mesh's size along their axes."""
    shape = tuple(int(n) for n in mesh_shape)
    parallel = f"TP{shape[tp_axis]}_{tp_axis}_SP{shape[sp_axis]}_{sp_axis}_"
    entry = Path(cache_root) / MODEL_NAME / key / f"{parallel}mesh{'x'.join(str(n) for n in shape)}_bf16"
    return entry / ownership if ownership else entry


def cache_check(
    spec: PipelineSpec,
    *,
    cache_root,
    mesh_shape,
    tp_axis: int = 0,
    sp_axis: int = 1,
    environ=None,
    preset_dynamic_length: bool = True,
    preset_dit_fsdp=None,
    ownership: str = "",
) -> dict:
    """The key the class will use, where its entry would be (under `ownership`, the loader's multi-host suffix, when
    given) and whether a complete entry is there. Reads the adapter file (its sha256), the Flash partition's config
    and index, or the PDD export's identity to name it."""
    environ = {**os.environ, **spec.env} if environ is None else environ
    dynamic = resolve_dynamic_length(spec.kwargs, environ, preset_dynamic_length)
    fsdp, fsdp_source = resolve_dit_fsdp(spec.kwargs, environ, spec.task, dynamic, preset_dit_fsdp)
    digests = {}
    if spec.class_name in ADAPTER_CLASSES:
        digests["lora_digest"] = file_sha256(spec.lora_path)
    elif spec.class_name == "flash":
        digests["flash_digest"] = flash_partition_digest(Path(spec.flash_path) / FLASH_SUBFOLDERS[spec.task])
    elif spec.class_name == "pdd":
        digests["pdd_digest"] = pdd_export_digest(Path(spec.pdd_export_dir) / PDD_TRANSFORMER)
    vsa = resolve_vsa(spec, environ)
    key = cache_key(spec, dit_fsdp=fsdp, vsa=vsa, **digests)
    entry = None if not cache_root else cache_entry_dir(cache_root, key, mesh_shape, tp_axis, sp_axis, ownership)
    hit = entry is not None and (entry / CACHE_DICT_FILE).is_file()
    return {
        "key": key,
        "entry": None if entry is None else str(entry),
        "hit": hit,
        "cache_root": None if not cache_root else str(cache_root),
        "ownership": ownership or None,
        "dynamic_length": dynamic,
        "dit_fsdp": fsdp,
        "dit_fsdp_source": fsdp_source,
        "vsa": vsa,
        "digests": {name: value[:12] for name, value in digests.items()},
        "allow_cache_miss": spec.allow_cache_miss,
    }


__all__ = [
    "ADAPTER_CLASSES",
    "C2S_REFERENCE_CLASSES",
    "CACHE_DICT_FILE",
    "CACHE_DIR_ENV",
    "DIT_FSDP_ENV",
    "DYNAMIC_LENGTH_ENV",
    "FLASH_PATH_ENV",
    "FLASH_SUBFOLDERS",
    "JOB_KEYS",
    "LORA_PATH_ENV",
    "LORA_STRENGTH_ENV",
    "PIPELINE_BLOCK_KEYS",
    "PIPELINE_CLASSES",
    "PIPELINE_PLAIN_KEYS",
    "STEP_CACHE_KEYS",
    "TAYLORSEER_ORDERS",
    "ConditioningSpec",
    "PipelineSpec",
    "ReferenceSpec",
    "cache_check",
    "cache_entry_dir",
    "cache_key",
    "checkpoint_id",
    "conditioning_digest",
    "conditioning_from_case",
    "conditioning_spec",
    "file_sha256",
    "flash_partition_digest",
    "job_task",
    "load_jobs",
    "pdd_export_digest",
    "pipeline_spec",
    "pipeline_task_of",
    "resolve_dit_fsdp",
    "resolve_dynamic_length",
    "resolve_vsa",
    "step_cache_argument",
    "step_cache_setting",
]
