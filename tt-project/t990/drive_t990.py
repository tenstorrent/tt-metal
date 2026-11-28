# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t990 blx04 driver (from t990's drive_t990.py): the dense arm and the default beside it on sulphur's bench cases,
on one ref2va pipeline set up as sulphur's F3 worker is (yuv420, eager audio, no warm-up). Its clips are for the
background-stability sheet: no untimed clip is run, the first clip of each (cell, arm) block is marked `first`.

T990_PLAN: groups split by ';', each '<arm>,<arm>=<cell>,<cell>[/<cases>]'. Arms: dense (H3_SOL_ATTN=0 and
MINIMAX_H3_LOWRES_STEPS=0), default (no switch set: what a served request runs; on this ref2va pipeline the
10Eros-Max Sol default does not apply, so it equals dense: job 190), sol (H3_SOL_ATTN=1: the model's Sol preset,
which is what the default runs on a t2va pipeline), full (the base model with
MINIMAX_H3_STEP_CACHE=0), lowres (H3_SOL_ATTN=0 alone: the low-res default without the Sol default). T990_TASK=t2va
builds a text pipeline instead (the camera-motion cells: T990_CASES then needs only ex, seed and video_prompt), and
T990_LORA names an adapter for MiniMaxH3TurboPipeline (model `hf`: HyperFlow, set up as t884 ran it). A cell is <model>-<kind>-<N>s-<forwards>; kind r2v (one reference: the case's sheet, with
its H3 prompt), t2v (the case's video prompt), i2v (the case's first frame and its video prompt). <cases>: the first
N entries of T990_CASES (a list of case and seed, ex4 first); T990_SEEDS (e.g. "42") keeps only those seeds. An arm
runs as a block over its group's cells. Results: <root>/<cell>/results.jsonl; clips
<root>/<cell>/<arm>_<case>_s<seed>.mp4 with the float audio beside them. A rerun resumes: a clip whose mp4 exists is
skipped.

Each gen logs the dense/sparse flag the pipeline gave the transformer at every step (observed, not recomputed) and
the pipeline's own attention and low-res lines.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

sys.path.insert(0, os.environ["T990_DIR"])  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

import torch  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.tracing import live_tracers  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ROOT = Path(os.environ["T990_ROOT"])
SEEDS = [int(seed) for seed in os.environ.get("T990_SEEDS", "").split(",") if seed]
CASES = json.loads(Path(os.environ["T990_CASES"]).read_text())
DEADLINE = float(os.environ["T990_DEADLINE"])
EXPORT = os.environ.get("T990_EXPORT", "1") == "1"
ARM_ENV = {"dense": {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}, "default": {},
           "sol": {"H3_SOL_ATTN": "1", "MINIMAX_H3_LOWRES_STEPS": "0"},
           "full": {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0", "MINIMAX_H3_STEP_CACHE": "0"},
           "lowres": {"H3_SOL_ATTN": "0"}}
TASK = os.environ.get("T990_TASK", "ref2va")
LORA = os.environ.get("T990_LORA", "")
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_PRESET", "H3_SOL_TAU", "H3_SOL_POOLED", "H3_SOL_DENSE_STEPS", "H3_SOL_DENSE_LAYERS",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_STEP_CACHE")
KEEP = ("denoise breakdown", "packed sequence", "program cache misses", "attention:", "does not apply to this request",
        "low-res", "step cache", "reused")
FRAMES = {4: 107, 6: 158, 10: 243, 15: 362}
KINDS = {"r2v": "ref", "t2v": "text", "i2v": "image"}
STEMS = {"mystic": "v1tm", "turbo": "v1t", "base": "", "hf": ""}
#: a dense forward and the rest of a warm clip, seconds, by frames (#960's jobs 084/087); an untimed clip adds COLD
STEP_S = {107: 0.67, 158: 1.06, 243: 1.8, 362: 3.0}
REST_S = {107: 2.0, 158: 2.4, 243: 3.3, 362: 5.0}
COLD_S = {107: 10, 158: 10, 243: 10, 362: 28}

FLAGS: list[bool] = []
_set_dense = MiniMaxH3Transformer3DModel.set_sol_dense_step


def _record_dense(self, dense):
    FLAGS.append(bool(dense))
    return _set_dense(self, dense)


MiniMaxH3Transformer3DModel.set_sol_dense_step = _record_dense


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _cell(name):
    model, kind, length, forwards = name.split("-")
    return {"cell": name, "model": model, "job_kind": KINDS[kind], "frames": FRAMES[int(length.rstrip("s"))],
            "forwards": int(forwards)}


def _plan(text):
    groups = []
    for group in text.split(";"):
        arms, cells = group.split("=")
        group_cells = []
        for item in cells.split(","):
            name, _, seeds = item.partition("/")
            group_cells.append(dict(_cell(name), seeds=int(seeds or len(CASES))))
        groups.append((arms.split(","), group_cells))
    return groups


def _counts(pipeline, mesh_device):
    """Programs, captured tracers of any module, captured denoise traces of this transformer."""
    transformer, denoise = pipeline._transformer, 0
    if transformer is not None:
        traced = getattr(type(transformer), "block_stack", None) or type(transformer).run_blocks
        tracers = [traced._tracers.get(transformer), *traced._tracers_keyed.get(transformer, {}).values()]
        denoise = sum(bool(tracer.trace_captured) for tracer in tracers if tracer is not None)
    return {"programs": mesh_device.num_program_cache_entries(),
            "traces_live": sum(bool(tracer.trace_captured) for tracer in live_tracers()), "traces_denoise": denoise}


def _gen(pipeline, mesh_device, cell, arm, case):
    for key in SOL_KEYS:
        os.environ.pop(key, None)
    os.environ.update(ARM_ENV[arm])
    prompt, keys = case["video_prompt"], {}
    if cell["job_kind"] == "ref":
        prompt = case["h3_prompt"]
        keys = {"references": [MiniMaxH3Reference(image=Image.open(case["sheet"]).convert("RGB"))]}
    elif cell["job_kind"] == "image":
        keys = {"image": Image.open(case["first"]).convert("RGB")}
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO",
                      filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP))
    del FLAGS[:]
    before = _counts(pipeline, mesh_device)
    try:
        t0 = time.perf_counter()
        out = pipeline(prompt, seed=case["seed"], num_frames=cell["frames"], height=768, width=1344,
                       num_inference_steps=cell["forwards"] + 1, on_event=on_event, **keys)
        t1 = time.perf_counter()
    finally:
        logger.remove(sink)
    after = _counts(pipeline, mesh_device)
    open_, dur, start, steps = {}, {}, {}, []
    for kind, name, t in ev:
        if kind == "SectionStart":
            open_[name] = t
            start.setdefault(name, t)
        elif kind == "SectionEnd" and name in open_:
            dur[name] = dur.get(name, 0.0) + t - open_.pop(name)
        elif kind == "DenoiseStep":
            steps.append(t)
    den = start.get("denoising", t0)
    flags = "".join("d" if flag else "s" for flag in FLAGS)
    sparse = flags.count("s") if pipeline._sol_schedule is not None else 0
    rec = {"wall_s": round(t1 - t0, 4), "sections_s": {key: round(v, 4) for key, v in dur.items()},
           "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
           "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
           "log": lines, "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
           "sol": repr(pipeline._sol_schedule), "sol_flags": flags, "sparse_forwards": sparse,
           "stage_steps": [cell["forwards"] - sparse, sparse] if sparse else [cell["forwards"]],
           "before": before, "after": after, "trace_denoise": bool(pipeline.trace_denoise),
           "trace_audio": bool(pipeline.trace_audio)}
    return out, rec


def _have(folder, tag):
    if EXPORT:
        return (folder / f"{tag}.mp4").exists()
    log = folder / "results.jsonl"
    return log.exists() and any(f'"tag": "{tag}"' in line and '"kind": "timed"' in line for line in log.read_text().splitlines())


def _run(pipeline, mesh_device, groups, setup):
    first = True
    for arms, cells in groups:
        for arm in arms:
            for cell in cells:
                folder = ROOT / cell["cell"]
                folder.mkdir(parents=True, exist_ok=True)
                cases = [case for case in CASES[: cell["seeds"]] if not SEEDS or case["seed"] in SEEDS]
                cases = [case for case in cases if not _have(folder, f"{arm}_{case['ex']}_s{case['seed']}")]
                if not cases:
                    continue
                clips = [(cases[0], "first")] + [(case, "timed") for case in cases[1:]]
                est = cell["forwards"] * STEP_S[cell["frames"]] + REST_S[cell["frames"]] + cell["frames"] / 243 * 3.5 * EXPORT
                for case, kind in clips:
                    need = est + (COLD_S[cell["frames"]] if kind == "first" else 0) + (45 if first else 0)
                    if not first and time.time() + need + 15 > DEADLINE:
                        raise _OutOfTime(f"before {cell['cell']} {arm} {case['ex']} s{case['seed']} {kind}: "
                                         f"{DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                    state = fasth3_ab.host_state()
                    out, rec = _gen(pipeline, mesh_device, cell, arm, case)
                    first = False
                    compiled = rec["after"]["programs"] > rec["before"]["programs"]
                    tag = f"{arm}_{case['ex']}_s{case['seed']}"
                    rec.update(state, arm=arm, seed=case["seed"], kind=kind, tag=tag, ex=case["ex"], env=ARM_ENV[arm],
                               pipeline=setup, job=os.environ.get("T990_JOB", ""), host=os.uname().nodename,
                               utc=time.strftime("%F %T", time.gmtime()), **cell)
                    if EXPORT:
                        t = time.perf_counter()
                        export_video_audio_yuv(out.video, str(folder / f"{tag}.tmp.mp4"), fps=out.fps,
                                               audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
                        np.save(folder / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
                        os.replace(folder / f"{tag}.tmp.mp4", folder / f"{tag}.mp4")  # the mp4 marks the clip as kept
                        rec["sampling_rate"], rec["export_s"] = int(out.sampling_rate), round(time.perf_counter() - t, 3)
                        rec["audio_md5"], rec["mp4_md5"] = _md5(folder / f"{tag}.audio.npy"), _md5(folder / f"{tag}.mp4")
                    del out
                    if not compiled:
                        est = rec["wall_s"] + rec.get("export_s", 0.0)
                    with (folder / "results.jsonl").open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    logger.info(f"t990 gen {json.dumps({k: v for k, v in rec.items() if k not in ('log', 'pipeline')})}")


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t990(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    groups = _plan(os.environ["T990_PLAN"])
    stem = Path(os.environ.get("H3_TRANSFORMER_FILE", "")).stem
    assert all(STEMS[cell["model"]] == stem for _, cells in groups for cell in cells), f"the plan names a model other than {stem}"
    assert all((cell["model"] == "hf") == bool(LORA) for _, cells in groups for cell in cells), "model hf needs T990_LORA"
    for key in SOL_KEYS:
        os.environ.pop(key, None)
    t0 = time.perf_counter()
    cls, extra = MiniMaxH3Pipeline, {}
    if LORA:  # HyperFlow as t884 ran it (settings as in sulphur's h3.py)
        from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline

        cls, extra = MiniMaxH3TurboPipeline, dict(lora_path=LORA, lora_strength=1.0, video_shift=12.0, audio_shift=3.0)
    pipeline = cls.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir(*(() if stem else ("transformer",)), "text_encoder", "vae", "audio_vae"),
        task=TASK,
        vae_output_type="yuv420",
        warmup=False,
        **extra,
    )
    was_trace_audio = bool(pipeline.trace_audio)
    if TASK == "ref2va":  # as the served ref2va worker: audio decoded eagerly, its CCL pairs kept
        pipeline.trace_audio, pipeline._warming_audio_trace = False, True
    setup = {"up_s": round(time.perf_counter() - t0, 1), "task": TASK, "lora": LORA, "file": str(pipeline.transformer_file),
             "trace_denoise": bool(pipeline.trace_denoise), "trace_audio_preset": was_trace_audio,
             "programs": mesh_device.num_program_cache_entries()}
    logger.info(f"t990 pipeline up {json.dumps(setup)}")
    try:
        _run(pipeline, mesh_device, groups, setup)
    except _OutOfTime as stop:
        (ROOT / "stopped").write_text(f"{stop}\n")
        logger.warning(f"t990 out of time, a rerun resumes: {stop}")
        return
    (ROOT / f"done_{os.environ.get('T990_LABEL', 'x')}").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t990 done")
