"""Task 1981: the same prompt, pictures and seed on full H3 (50 steps), ErosMax fast (3+1) and old 10Eros (4 forwards).

One process = one model load. Each clip's raw vocoder output is saved as audio-<arm>-s<seed>.npy beside its mp4.
No timing row is reported from this driver: clip seconds are kept only to plan the job's time.
Env: T1981_ROOT (out dir), T1981_IN (prompt.txt, first.png, last.png), T1981_ARMS, T1981_SEEDS, T1981_DEADLINE.
"""
import json
import os
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.test import ring_params
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1981_ROOT"])
IN = Path(os.environ["T1981_IN"])
DEADLINE = float(os.environ.get("T1981_DEADLINE") or 0)
SEEDS = [int(s) for s in os.environ.get("T1981_SEEDS", "44").split(",")]
ARMS_ON = os.environ["T1981_ARMS"].split(",")
FRAMES, H, W = 243, 768, 1344
K = "MINIMAX_H3_"
# arm: (num_inference_steps, per-request keys, seconds the first clip of a process needs). A key an arm does not
# name is removed before its clip.
ARMS = {
    # base H3 at its full 50 steps (49 forwards), one pass, no step cache (serving's h3 entry sends the same key)
    "full50": (50, {K + "PROMPT_KEYFRAMES": "1", K + "LOWRES_STEPS": "0", K + "STEP_CACHE": "0"}, 230),
    # ErosMax quality "fast" as served: 3 forwards at 2/3 size, learned upscaler, 1 full-size refine, Euler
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
    # ErosMax quality "high": one pass of 4 Euler forwards
    "p4": (5, {K + "PROMPT_KEYFRAMES": "1", K + "SAMPLER": "euler", K + "LOWRES_STEPS": "0"}, 90),
    # old 10Eros as it was served: one pass of 4 Euler forwards
    "q4": (5, {K + "PROMPT_KEYFRAMES": "1", K + "LOWRES_STEPS": "0"}, 90),
}
ARM_KEYS = sorted({k for _, env, _ in ARMS.values() for k in env})


def _serve_ladder(pipeline):  # serving's 2048-row ladder (untraced denoise only)
    ladder, sp, step = pipeline.bucket_ladder, pipeline.sp_factor, 2048
    if pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length and not step % (sp * 32):
        top = min(131072, ladder[-1])
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))


def _row(row):
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def _clip(pipeline, prompt, pictures, arm, seed):
    steps, env, _ = ARMS[arm]
    for k in ARM_KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    names = []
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
    }
    _row(row)
    (ROOT / f"done-{arm}-s{seed}.json").write_text(json.dumps(row))
    return clip_s


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    prompt = (IN / "prompt.txt").read_text().strip()
    pictures = tuple(Image.open(IN / n).convert("RGB") for n in ("first.png", "last.png"))
    assert all(x.size == (W, H) for x in pictures), [x.size for x in pictures]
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
    _serve_ladder(pipeline)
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
            logger.info(f"t1981: stop before {arm} s{seed}: {left:.0f} s left, {need:.0f} s needed")
            (ROOT / "stopped").touch()
            return
        last = _clip(pipeline, prompt, pictures, arm, seed)
        logger.info(f"t1981: clip {arm} s{seed} saved")
    (ROOT / "done").touch()


_MESHES = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1981(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except BaseException:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "failed").write_text(traceback.format_exc())
        raise
