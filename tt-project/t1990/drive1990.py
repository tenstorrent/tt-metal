"""Task 1990: ErosMax fast (3 small + 1 full as served, job 124's recipe) with the first pass's sound (arm a) and with the
refine pass's sound kept (arm b), on the Momo scene (seed 42, task 1940's noise) and the hedgehog scene (seed 44, task 1981).

One process = one model load, all clips. Arm b runs the served tree's `_denoise_refine` with one source edit made here:
its return line gives the refine copy of the sound for every own_sound request (the change task 1990 proposes), nothing else.
The raw vocoder output is saved as audio-<scene>-<arm>-s<seed>.npy (float32, before the export's limiter) beside the mp4 with
sound; the audio rows each two-pass stage returns are saved (arm b's refine rows are the second pass's audio latents).
Each draw of start noise is hashed the way task 1940's recorder did (sha256 of the float32 bytes, 16 hex).
Env: T1990_ROOT (out dir), T1990_IN_MOMO and T1990_IN_HEDGE (prompt.txt and the pictures), T1990_PLAN (scene:arm:seed,...),
T1990_DEADLINE.
"""
import glob
import hashlib
import inspect
import json
import os
import signal
import textwrap
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.test import ring_params
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1990_ROOT"])
INS = {"momo": Path(os.environ["T1990_IN_MOMO"]), "hedge": Path(os.environ["T1990_IN_HEDGE"])}
DEADLINE = float(os.environ.get("T1990_DEADLINE") or 0)
PLAN = [(p.split(":")[0], p.split(":")[1], int(p.split(":")[2])) for p in os.environ["T1990_PLAN"].split(",")]
FRAMES, H, W = 243, 768, 1344
K = "MINIMAX_H3_"
# arm: (num_inference_steps, per-request keys, seconds the first clip of a process needs)
# ErosMax quality "fast" as served: 3 forwards at 2/3 size, learned upscaler, 1 full-size refine, Euler (task 1940's arm
# `base`, task 1981's arm `p31`, job 124's recipe). Arm a = first pass's sound as served, a2 = arm a again (repeat),
# b = the refine pass's sound kept.
RECIPE = {
    K + "PROMPT_KEYFRAMES": "1",
    K + "SAMPLER": "euler",
    K + "LOWRES_SCALE": "2/3",
    K + "LOWRES_UPSCALE": "learned",
    K + "LOWRES_STEPS": "3",
    K + "REFINE_STEPS": "1",
}
# The other served two-pass recipes (task 1990's widening): TWO_PASS_ENV of serving's h3.py (LCM, 2/3, learned upscale), small + refine forwards.
# w = web default 8+3, p = picker 4+3, s = split 3+2 (steps = small forwards + 1, as serving sends: split_steps/job_steps in h3.py; job 137 sent small + refine + 1 by mistake); a = first pass's sound, b = the refine pass's sound kept.
LCM = {**RECIPE, K + "SAMPLER": "lcm"}


def _lcm(small, refine):
    return {**LCM, K + "LOWRES_STEPS": str(small), K + "REFINE_STEPS": str(refine)}


ARMS = {
    "a": (4, RECIPE, 90),
    "a2": (4, RECIPE, 90),
    "b": (4, RECIPE, 90),
    "wa": (9, _lcm(8, 3), 90),
    "wb": (9, _lcm(8, 3), 90),
    "pa": (5, _lcm(4, 3), 90),
    "pb": (5, _lcm(4, 3), 90),
    "sa": (4, _lcm(3, 2), 90),
    "sb": (4, _lcm(3, 2), 90),
    # the landing head's default path, unpatched: d = as served by default, o = MINIMAX_H3_REFINE_SOUND=off (the head before)
    "fd": (4, RECIPE, 90),
    "fo": (4, {**RECIPE, K + "REFINE_SOUND": "off"}, 90),
    "wd": (9, _lcm(8, 3), 90),
    "wo": (9, {**_lcm(8, 3), K + "REFINE_SOUND": "off"}, 90),
    "pd": (5, _lcm(4, 3), 90),
    "po": (5, {**_lcm(4, 3), K + "REFINE_SOUND": "off"}, 90),
}
ARM_KEYS = sorted({k for _, env, _ in ARMS.values() for k in env})
# task 1940's device job a1 on yyz2-c21u08 (index.json of base-s42-f243-ja1-c1): what the authors' run was fed
T1940 = {
    "audio_p1": "0373310fab9b8f55",
    "audio_p2": "e154bee79a84b138",
    "video_draw1": "86f4a49fd5b0211e",
    "video_p2": "edc20f665521b218",
    "audio_after_small_pass": "fdf7958a45d14b42",
}
DRAWS, STAGES, LABEL, VARIANT = [], {}, [""], {}
OLD_RETURN = "return video_rows, audio_rows if own_sound and layout.num_condition_audio_rows else first_pass_sound"
NEW_RETURN = "return video_rows, audio_rows if own_sound else first_pass_sound"


def _refined_sound(pipeline):
    """The served tree's _denoise_refine with its return line edited: the refine copy of the sound for every own_sound request."""
    src = textwrap.dedent(inspect.getsource(pme.MiniMaxH3Pipeline._denoise_refine))
    assert src.count(OLD_RETURN) == 1, "the return line of _denoise_refine is not the served one"
    scope = {}
    exec(compile(src.replace(OLD_RETURN, NEW_RETURN), "<t1990 arm b>", "exec"), vars(pme), scope)
    return scope["_denoise_refine"].__get__(pipeline)


def _host():
    aiclk = []
    for f in glob.glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            aiclk.append(int(open(f).read().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {
        "load1": round(os.getloadavg()[0], 1),
        "aiclk": [min(aiclk), max(aiclk), len(aiclk)] if aiclk else None,
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


def _sha(t):
    a = np.ascontiguousarray(t.detach().to(torch.float32).cpu().numpy())
    return hashlib.sha256(a.tobytes()).hexdigest()[:16], a


def _record_draws():
    real = pme.draw_request_latents

    def draw(*args, **kwargs):
        out = real(*args, **kwargs)
        try:
            entry = {}
            for i, t in enumerate(out if isinstance(out, (tuple, list)) else (out,)):
                if isinstance(t, torch.Tensor):
                    sha, a = _sha(t)
                    entry[f"o{i}"] = {"shape": list(a.shape), "sha16": sha}
                    if a.ndim == 2 and a.shape[1] == 32:
                        np.save(ROOT / f"noise-audio-{sha}.npy", a)
            DRAWS.append(entry)
        except Exception:  # the record never stops the clip
            logger.exception("t1990: noise record failed")
        return out

    pme.draw_request_latents = draw


def _record_stage(pipeline, name):
    real = getattr(pipeline, name)

    def stage(*args, **kwargs):
        out = (VARIANT.get(name) or real)(*args, **kwargs)
        try:
            seen = [
                ("a", args),
                ("k", tuple(kwargs.values())),
                ("o", out if isinstance(out, (tuple, list)) else (out,)),
            ]
            for tag, values in seen:
                for i, t in enumerate(values):
                    if isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[1] == 32:
                        sha, a = _sha(t)
                        np.save(ROOT / f"rows-{LABEL[0]}{name}-{tag}{i}-audio.npy", a)
                        STAGES[f"{name}.{tag}{i}"] = {"shape": list(a.shape), "sha16": sha}
        except Exception:
            logger.exception("t1990: stage record failed")
        return out

    setattr(pipeline, name, stage)


def _row(row):
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def _clip(pipeline, scene, prompt, pictures, arm, seed):
    steps, env, _ = ARMS[arm]
    tag = f"{scene}-{arm}-s{seed}"
    LABEL[0] = tag + "-"
    VARIANT.clear()
    if arm.endswith("b"):
        VARIANT["_denoise_refine"] = _refined_sound(pipeline)
    host0 = _host()
    for k in ARM_KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    names = []
    del DRAWS[:]
    STAGES.clear()
    t0 = time.perf_counter()
    result = pipeline(
        prompt,
        seed=seed,
        num_inference_steps=steps,
        num_frames=FRAMES,
        height=H,
        width=W,
        image=pictures[0],
        last_image=pictures[1],
        on_event=lambda ev: names.append(type(ev).__name__),
    )
    clip_s = time.perf_counter() - t0
    a = result.audio[0]
    a = a.detach().cpu().float().numpy() if hasattr(a, "detach") else np.asarray(a, dtype=np.float32)
    rate = int(result.sampling_rate)
    np.save(ROOT / f"audio-{tag}.npy", a)
    part = ROOT / f"clip-{tag}.part.mp4"
    export_video_audio_yuv(
        np.ascontiguousarray(np.asarray(result.video)),
        str(part),
        fps=24,
        audio=Audio(waveform=result.audio[0], sampling_rate=rate),
    )
    part.rename(ROOT / f"clip-{tag}.mp4")
    drawn = {v["sha16"] for d in DRAWS for v in d.values()}
    row = {
        "kind": "clip",
        "scene": scene,
        "arm": arm,
        "seed": seed,
        "host_before": host0,
        "host_after": _host(),
        "steps": steps,
        "frames": FRAMES,
        "size": [W, H],
        "rate": rate,
        "audio_shape": list(a.shape),
        "audio_peak": float(np.abs(a).max()),
        "denoise_steps": names.count("DenoiseStep"),
        "plan_clip_s": round(clip_s, 1),
        "env": {k: os.environ[k] for k in ARM_KEYS if k in os.environ},
        "draws": list(DRAWS),
        "stages": dict(STAGES),
        "t1940": T1940,
        "noise_same_as_t1940": {k: v in drawn for k, v in T1940.items() if k != "audio_after_small_pass"}
        if scene == "momo"
        else None,
    }
    _row(row)
    (ROOT / f"done-{tag}.json").write_text(json.dumps(row))
    return clip_s


def _scene(name):
    """prompt and (first, last) pictures. Momo (task 1940/1986): one picture is first and last; hedgehog (task 1981): two."""
    d = INS[name]
    prompt = (d / "prompt.txt").read_text().strip()
    names = ("home.png", "home.png") if name == "momo" else ("first.png", "last.png")
    pictures = tuple(Image.open(d / n).convert("RGB") for n in names)
    assert all(x.size == (W, H) for x in pictures), [x.size for x in pictures]
    return prompt, pictures


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    scenes = {n: _scene(n) for n in {x[0] for x in PLAN}}
    todo = [x for x in PLAN if not (ROOT / f"done-{x[0]}-{x[1]}-s{x[2]}.json").exists()]
    if not todo:
        (ROOT / "done").touch()
        return
    t0 = time.perf_counter()
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    pipeline._prepare_transformer()
    _record_draws()
    for name in ("_denoise_lowres", "_denoise_refine"):
        _record_stage(pipeline, name)
    _row(
        {
            "kind": "load",
            "plan": PLAN,
            "plan_load_s": round(time.perf_counter() - t0, 1),
            "host": _host(),
            "file": os.environ.get("H3_TRANSFORMER_FILE"),
            "layout": os.environ.get("H3_TRANSFORMER_LAYOUT"),
            "cache": os.environ.get("TT_DIT_CACHE_DIR"),
        }
    )
    last = None
    for scene, arm, seed in todo:
        need = ARMS[arm][2] if last is None else last * 1.15 + 25
        left = DEADLINE - time.time() if DEADLINE else 1e9
        if (ROOT / "stop").exists() or left < need:
            logger.info(f"t1990: stop before {scene} {arm} s{seed}: {left:.0f} s left, {need:.0f} s needed")
            (ROOT / "stopped").touch()
            return
        last = _clip(pipeline, scene, scenes[scene][0], scenes[scene][1], arm, seed)
        logger.info(f"t1990: clip {scene} {arm} s{seed} saved")
    (ROOT / "done").touch()


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1990(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except BaseException:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "failed").write_text(traceback.format_exc())
        raise
