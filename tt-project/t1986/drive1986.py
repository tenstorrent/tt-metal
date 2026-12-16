"""Task 1986: task 1940's device request again (Momo scene, seed 42, ErosMax fast 3+1 as served), its sound kept.

One process = one model load, one clip. The raw vocoder output is saved as audio-<arm>-s<seed>.npy (float32, before
the export's limiter) beside the mp4 with sound. Each draw of start noise is hashed the way task 1940's recorder did
(sha256 of the float32 bytes, 16 hex) and the audio noise and the audio rows after each pass are saved.
No timing row is reported from this driver: clip seconds are kept only to plan the job's time.
Env: T1986_ROOT (out dir), T1986_IN (prompt.txt, home.png), T1986_ARMS, T1986_SEEDS, T1986_DEADLINE.
"""
import hashlib
import json
import os
import signal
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

ROOT = Path(os.environ["T1986_ROOT"])
IN = Path(os.environ["T1986_IN"])
DEADLINE = float(os.environ.get("T1986_DEADLINE") or 0)
SEEDS = [int(s) for s in os.environ.get("T1986_SEEDS", "42").split(",")]
ARMS_ON = os.environ["T1986_ARMS"].split(",")
FRAMES, H, W = 243, 768, 1344
K = "MINIMAX_H3_"
# arm: (num_inference_steps, per-request keys, seconds the first clip of a process needs)
ARMS = {
    # ErosMax quality "fast" as served: 3 forwards at 2/3 size, learned upscaler, 1 full-size refine, Euler
    # (task 1940's arm `base`, task 1981's arm `p31`)
    "p31": (
        4,
        {
            K + "PROMPT_KEYFRAMES": "1",
            K + "SAMPLER": "euler",
            K + "LOWRES_SCALE": "2/3",
            K + "LOWRES_UPSCALE": "learned",
            K + "LOWRES_STEPS": "3",
            K + "REFINE_STEPS": "1",
        },
        90,
    ),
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
DRAWS, STAGES = [], {}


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
            logger.exception("t1986: noise record failed")
        return out

    pme.draw_request_latents = draw


def _record_stage(pipeline, name):
    real = getattr(pipeline, name)

    def stage(*args, **kwargs):
        out = real(*args, **kwargs)
        try:
            seen = [("a", args), ("k", tuple(kwargs.values())), ("o", out if isinstance(out, (tuple, list)) else (out,))]
            for tag, values in seen:
                for i, t in enumerate(values):
                    if isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[1] == 32:
                        sha, a = _sha(t)
                        np.save(ROOT / f"rows{name}-{tag}{i}-audio.npy", a)
                        STAGES[f"{name}.{tag}{i}"] = {"shape": list(a.shape), "sha16": sha}
        except Exception:
            logger.exception("t1986: stage record failed")
        return out

    setattr(pipeline, name, stage)


def _row(row):
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def _clip(pipeline, prompt, pictures, arm, seed):
    steps, env, _ = ARMS[arm]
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
    np.save(ROOT / f"audio-{arm}-s{seed}.npy", a)
    part = ROOT / f"clip-{arm}-s{seed}.part.mp4"
    export_video_audio_yuv(
        np.ascontiguousarray(np.asarray(result.video)),
        str(part),
        fps=24,
        audio=Audio(waveform=result.audio[0], sampling_rate=rate),
    )
    part.rename(ROOT / f"clip-{arm}-s{seed}.mp4")
    drawn = {v["sha16"] for d in DRAWS for v in d.values()}
    row = {
        "kind": "clip",
        "arm": arm,
        "seed": seed,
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
        "noise_same_as_t1940": {k: v in drawn for k, v in T1940.items() if k != "audio_after_small_pass"},
    }
    _row(row)
    (ROOT / f"done-{arm}-s{seed}.json").write_text(json.dumps(row))
    return clip_s


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    prompt = (IN / "prompt.txt").read_text().strip()
    picture = Image.open(IN / "home.png").convert("RGB")  # task 1940: the one picture is the first and the last
    assert picture.size == (W, H), picture.size
    pictures = (picture, picture)
    todo = [(a, s) for s in SEEDS for a in ARMS_ON if not (ROOT / f"done-{a}-s{s}.json").exists()]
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
            "arms": ARMS_ON,
            "plan_load_s": round(time.perf_counter() - t0, 1),
            "file": os.environ.get("H3_TRANSFORMER_FILE"),
            "layout": os.environ.get("H3_TRANSFORMER_LAYOUT"),
            "cache": os.environ.get("TT_DIT_CACHE_DIR"),
        }
    )
    last = None
    for arm, seed in todo:
        need = ARMS[arm][2] if last is None else last * 1.15 + 25
        left = DEADLINE - time.time() if DEADLINE else 1e9
        if (ROOT / "stop").exists() or left < need:
            logger.info(f"t1986: stop before {arm} s{seed}: {left:.0f} s left, {need:.0f} s needed")
            (ROOT / "stopped").touch()
            return
        last = _clip(pipeline, prompt, pictures, arm, seed)
        logger.info(f"t1986: clip {arm} s{seed} saved")
    (ROOT / "done").touch()


_MESHES = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1986(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except BaseException:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "failed").write_text(traceback.format_exc())
        raise
