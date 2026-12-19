# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

import pytest
from loguru import logger
from PIL import Image

from models.perf.benchmarking_utils import BenchmarkProfiler

from ....pipelines.events import profiler_event_callback
from ....pipelines.minimax_h3.packing import MINIMAX_H3_FPS
from ....pipelines.minimax_h3.packing_ref2va import (
    MiniMaxH3Reference,
    decode_reference_audio,
    reference_from_video_file,
)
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
from .common import galaxy_meshes
from .common_av import (
    SOL_ATTN_CONFIG,
    _allgather_host_int,
    assert_warm,
    is_host,
    sol_kwargs_from_env,
    warm_quietly,
    weights_dir,
)

HEIGHT, WIDTH = 768, 1344
NUM_FORWARDS = int(os.environ.get("MINIMAX_H3_FLASH_NFE", FLASH_DEFAULT_FORWARDS))
if NUM_FORWARDS not in FLASH_SIGMA_GRIDS:
    raise ValueError(f"MINIMAX_H3_FLASH_NFE must be one of {sorted(FLASH_SIGMA_GRIDS)}, got {NUM_FORWARDS}")
NUM_INFERENCE_STEPS = NUM_FORWARDS + 1

TASK = os.environ.get("MINIMAX_H3_FLASH_TASK", "fl2va")
# Rows for the task the pipeline runs (fl2va is served by the t2va pipeline).
MESHES = galaxy_meshes(task="ref2va" if TASK == "ref2va" else "t2va")
RUNS = int(os.environ.get("H3_BENCH_RUNS", "3"))
DURATIONS = (5, 10, 15)

USE_CASES = {
    1: ("fl2va", "T2VA", {5: "T2VA-L", 10: "T2VA-M", 15: "T2VA-H"}),
    2: ("fl2va", "FL2VA first keyframe only", {5: "FL2VA-L", 10: "FL2VA-M", 15: "FL2VA-H1"}),
    3: ("fl2va", "FL2VA first + last keyframe", {5: "FL2VA-L2", 10: "FL2VA-M2", 15: "FL2VA-H"}),
    4: ("ref2va", "Ref2VA 1 img + 1 vid + 1 aud (min)", {5: "REF2VA-L", 10: "REF2VA-L10", 15: "REF2VA-L15"}),
    5: ("ref2va", "Ref2VA 3 img + 2 vid + 2 aud", {5: "REF2VA-M5", 10: "REF2VA-M", 15: "REF2VA-M15"}),
    6: ("ref2va", "Ref2VA 6 img + 3 vid + 3 aud (12-file cap)", {5: "REF2VA-H5", 10: "REF2VA-H10", 15: "REF2VA-H"}),
    7: ("ref2va", "Ref2VA 1 video, 47.6 MB", {5: "SIZE-V", 10: "SIZE-V10", 15: "SIZE-V15"}),
}

DURATION_SERIES = {
    "FL2VA-L2": ("FL2VA-H", 5),
    "FL2VA-M2": ("FL2VA-H", 10),
    "FL2VA-H1": ("FL2VA-M", 15),
    "REF2VA-L10": ("REF2VA-L", 10),
    "REF2VA-L15": ("REF2VA-L", 15),
    "REF2VA-M5": ("REF2VA-M", 5),
    "REF2VA-M15": ("REF2VA-M", 15),
    "REF2VA-H5": ("REF2VA-H", 5),
    "REF2VA-H10": ("REF2VA-H", 10),
    "SIZE-V10": ("SIZE-V", 10),
    "SIZE-V15": ("SIZE-V", 15),
}

STAGES = (
    ("encoder", "Text encode"),
    ("vae_encode", "VAE encode"),
    ("denoising", "Denoise"),
    ("vae", "VAE decode"),
    ("audio", "Audio decode"),
    ("run", "Total pipeline"),
)


def _assets() -> Path:
    path = os.environ.get("H3_BENCH_ASSETS")
    if not path or not Path(path).is_dir():
        pytest.skip("set H3_BENCH_ASSETS to the h3-assets directory")
    return Path(path)


def _cases() -> dict[str, dict]:
    path = os.environ.get("H3_BENCH_CASES")
    if not path or not Path(path).is_file():
        pytest.skip("set H3_BENCH_CASES to the benchmark cases.json")
    loaded = json.loads(Path(path).read_text())
    loaded = loaded["cases"] if isinstance(loaded, dict) and "cases" in loaded else loaded
    cases = {case["id"]: case for case in loaded}
    for case_id, (anchor, duration) in DURATION_SERIES.items():
        cases.setdefault(case_id, dict(cases[anchor], id=case_id, duration_s=duration))
    return cases


def _selected(name: str, allowed: tuple[int, ...]) -> list[int]:
    text = os.environ.get(name, "").strip()
    return [int(item) for item in text.split(",")] if text else list(allowed)


def _conditioning(case: dict, assets: Path) -> dict:
    if case["task"] == "t2va":
        return {}
    if case["task"] == "fl2va":
        images = [Image.open(assets / name).convert("RGB") for name in case["images"]]
        return {"image": images[0], **({"last_image": images[1]} if len(images) > 1 else {})}
    references = [MiniMaxH3Reference(image=Image.open(assets / name).convert("RGB")) for name in case.get("images", [])]
    references += [reference_from_video_file(assets / name) for name in case.get("videos", [])]
    for name in case.get("audios", []):
        waveform, sample_rate = decode_reference_audio(assets / name)
        references.append(MiniMaxH3Reference(audio=waveform, sample_rate=sample_rate))
    return {"references": references}


def _done_runs(jsonl: Path, use_case: int, duration: int) -> int:
    if not jsonl.exists():
        return 0
    records = (json.loads(line) for line in jsonl.read_text().splitlines() if line.strip())
    return sum(1 for r in records if r["use_case"] == use_case and r["duration"] == duration)


def _cell(values: list[float]) -> str:
    if not values:
        return "—"
    return f"{statistics.median(values):.2f} ({min(values):.2f}–{max(values):.2f}, n={len(values)})"


def render_report(jsonl: Path, task: str) -> str:
    records = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    use_cases = [uc for uc, (t, _, _) in USE_CASES.items() if t == task]
    lines = [
        "Seconds: median (min–max, n = timed runs), pipeline level: no queue, HTTP or download.",
        f"HyperFlow H3 Flash {task}, {WIDTH}x{HEIGHT}, {NUM_FORWARDS} denoise forwards, warm (0 program-cache misses).",
        "",
    ]
    for key, title in STAGES:
        if key in ("vae_encode",) and not any(key in r["stages"] for r in records):
            continue
        lines += [f"### {title}", "", "| # | Use case | 5 s | 10 s | 15 s |", "|---|---|---|---|---|"]
        for uc in use_cases:
            cells = [
                _cell(
                    [
                        r["stages"][key]
                        for r in records
                        if r["use_case"] == uc and r["duration"] == d and key in r["stages"]
                    ]
                )
                for d in DURATIONS
            ]
            lines.append(f"| {uc} | {USE_CASES[uc][1]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "### Packed sequence (logical / bucket)",
        "",
        "| # | Use case | 5 s | 10 s | 15 s |",
        "|---|---|---|---|---|",
    ]
    for uc in use_cases:
        cells = []
        for d in DURATIONS:
            seq = next((r["seq"] for r in records if r["use_case"] == uc and r["duration"] == d), None)
            cells.append("—" if seq is None else f"{seq[0]} / {seq[1]}")
        lines.append(f"| {uc} | {USE_CASES[uc][1]} | " + " | ".join(cells) + " |")
    lines += ["", "Case ids per cell:", ""]
    for uc in use_cases:
        lines.append(f"- {uc}: " + ", ".join(f"{d} s = {USE_CASES[uc][2][d]}" for d in DURATIONS))
    return "\n".join(lines) + "\n"


@pytest.mark.timeout(43200)
@pytest.mark.parametrize(
    ("mesh_device", "device_params", "pipeline_config"), MESHES, indirect=["mesh_device", "device_params"]
)
def test_flash_bench(mesh_device, pipeline_config, reset_seeds):
    if TASK not in ("fl2va", "ref2va"):
        raise ValueError(f"MINIMAX_H3_FLASH_TASK must be fl2va or ref2va for the bench, got {TASK!r}")
    pipeline_task = "ref2va" if TASK == "ref2va" else "t2va"
    try:
        flash_dir = resolve_snapshot(FLASH_REPO_ID, FLASH_SUBFOLDERS[pipeline_task], **FLASH_SNAPSHOT)
    except WeightsNotFoundError as error:
        pytest.skip(f"{error} ({FLASH_PATH_ENV})")
    assets, cases = _assets(), _cases()
    out = Path(os.environ.get("H3_BENCH_OUT", "h3_flash_bench"))
    out.mkdir(parents=True, exist_ok=True)
    sol_kwargs = sol_kwargs_from_env()
    # Dense and Sol-Attn runs, and different forward counts, are not one series: each gets its own file.
    config = f"{TASK}_{'sol' if sol_kwargs else 'dense'}_{NUM_FORWARDS}fwd"
    jsonl = out / f"{config}.jsonl"
    pipeline = MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device,
        pipeline_config={
            **pipeline_config,
            **({} if TASK == "ref2va" else {"is_fsdp": False}),
            **(SOL_ATTN_CONFIG if sol_kwargs else {}),
        },
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        flash_path=flash_dir,
        vae_output_type="yuv420",
        **sol_kwargs,
    )

    use_cases = [uc for uc in _selected("H3_BENCH_USE_CASES", tuple(USE_CASES)) if USE_CASES[uc][0] == TASK]
    durations = _selected("H3_BENCH_DURATIONS", DURATIONS)
    for duration in durations:
        for use_case in use_cases:
            case = cases[USE_CASES[use_case][2][duration]]
            assert case["duration_s"] == duration, case["id"]
            # Only rank 0 writes the file; every rank must take the same skip decision or the collectives hang.
            have = _allgather_host_int(_done_runs(jsonl, use_case, duration))
            if have >= RUNS:
                logger.info(f"UC{use_case} {duration}s {case['id']}: {have} runs on file, skipping")
                continue
            prompt = (assets / case["prompt"]).read_text().strip()
            generation = {
                **_conditioning(case, assets),
                "num_frames": align_num_frames(round(duration * MINIMAX_H3_FPS)),
                "height": HEIGHT,
                "width": WIDTH,
                "num_inference_steps": NUM_INFERENCE_STEPS,
                "seed": int(case["seed"]),
            }
            warm_quietly(pipeline, prompt, warmup_steps=None, **generation)
            for run in range(have, RUNS):
                profiler = BenchmarkProfiler()
                with profiler("run", iteration=0):
                    output = pipeline(prompt, on_event=profiler_event_callback(profiler, 0), **generation)
                assert_warm(pipeline, f"UC{use_case} {duration}s run {run}")
                if not is_host():
                    continue
                if run == 0 and os.environ.get("H3_BENCH_VIDEOS"):
                    videos = Path(os.environ["H3_BENCH_VIDEOS"])
                    videos.mkdir(parents=True, exist_ok=True)
                    export_video_audio_yuv(
                        output.video,
                        str(videos / f"uc{use_case}_{case['id']}_{duration}s_{NUM_FORWARDS}fwd.mp4"),
                        fps=output.fps,
                        audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
                    )
                record = {
                    "use_case": use_case,
                    "duration": duration,
                    "case": case["id"],
                    "run": run,
                    "forwards": NUM_FORWARDS,
                    "seq": [pipeline.last_seq_len.logical, pipeline.last_seq_len.padded],
                    "stages": {
                        key: profiler.get_duration(key, 0) for key, _ in STAGES if profiler.contains_step(key, 0)
                    },
                }
                with jsonl.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                logger.info(f"UC{use_case} {duration}s {case['id']} run {run}: {record['stages']}")
            if is_host():
                (out / f"{config}_summary.md").write_text(render_report(jsonl, TASK))
