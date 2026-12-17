"""Task 2028: the mallow set on Harry's clip (one prompt, his first and last frames, 5 s, seed 42) on the served H3 models, sound kept.

One process = one model load. Each clip's raw vocoder output is saved as audio-<arm>-s<seed>.npy beside its mp4.
No timing row is reported from this driver: clip seconds are kept to plan the job's time and as a plain fact for the
INDEX. Env: T2028_ROOT (out dir), T2028_IN (prompt.txt, first.png, last.png), T2028_ARMS, T2028_SEEDS,
T2028_DEADLINE, T2028_KIND (plain: the H3 pipeline, weights by H3_TRANSFORMER_*; turbo: the base weights with the
step adapter T2028_ADAPTER folded in, as LightX2V and HyperFlow are served; flash: the HyperFlow Flash weights in
T2028_FLASH).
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

ROOT = Path(os.environ["T2028_ROOT"])
IN = Path(os.environ["T2028_IN"])
DEADLINE = float(os.environ.get("T2028_DEADLINE") or 0)
SEEDS = [int(s) for s in os.environ.get("T2028_SEEDS", "42").split(",")]
ARMS_ON = os.environ["T2028_ARMS"].split(",")
KIND = os.environ.get("T2028_KIND", "plain")
ADAPTER = os.environ.get("T2028_ADAPTER")
FLASH = os.environ.get("T2028_FLASH")
FRAMES, H, W = 124, 768, 1344  # 5 s as serving snaps it (24 fps, up to 17n + 5)
K = "MINIMAX_H3_"
FAST = {  # ErosMax quality "fast" as served: 3 forwards at 2/3 size, learned upscaler, 1 full-size refine, Euler
    K + "PROMPT_KEYFRAMES": "1",
    K + "SAMPLER": "euler",
    K + "LOWRES_SCALE": "2/3",
    K + "LOWRES_UPSCALE": "learned",
    K + "LOWRES_STEPS": "3",
    K + "REFINE_STEPS": "1",
}
ONE = {K + "PROMPT_KEYFRAMES": "1", K + "LOWRES_STEPS": "0"}
# arm: (num_inference_steps or None for the adapter's own grid, per-request keys, seconds the first clip of a
# process needs). A key an arm does not name is removed before its clip.
ARMS = {
    # on the head with the second-pass sound fix: the default returns the refine pass's sound ...
    "fixed": (4, FAST, 90),
    # ... and this key returns the first pass's sound, as ErosMax fast was served until the fix
    "bad": (4, {**FAST, K + "REFINE_SOUND": "off"}, 90),
    # old 10Eros as it was served: one pass of 4 Euler forwards
    "q4": (5, ONE, 90),
    # base H3 at its full 50 steps (49 forwards), one pass, no step cache (serving's h3 entry sends the same key)
    "full50": (50, {**ONE, K + "STEP_CACHE": "0"}, 230),
    # LightX2V: 4 forwards with the first + last adapter folded into the base weights
    "lx4": (5, ONE, 120),
    # HyperFlow: the adapter's own grid, 8 forwards
    "hf8": (None, ONE, 140),
    # HyperFlow Flash as served (mode h3-hyperflow-flash, the web's default quality "high"): 6 Euler forwards, one
    # pass at full size; serving sends only the keyframe key for it
    "fl6": (7, {K + "PROMPT_KEYFRAMES": "1"}, 130),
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
    kw = {} if steps is None else {"num_inference_steps": steps}
    t0 = time.perf_counter()
    result = pipeline(
        prompt,
        seed=seed,
        num_frames=FRAMES,
        height=H,
        width=W,
        image=pictures[0],
        last_image=pictures[1],
        on_event=lambda ev: names.append(type(ev).__name__),
        **kw,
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
        "at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    _row(row)
    (ROOT / f"done-{arm}-s{seed}.json").write_text(json.dumps(row))
    return clip_s


def _build(mesh_device):
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    if KIND == "turbo":
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt

        assert ADAPTER and Path(ADAPTER).is_file(), ADAPTER
        return pt.MiniMaxH3TurboPipeline.create_pipeline(**common, dit_fsdp=False, lora_path=ADAPTER, lora_strength=1.0)
    if KIND == "flash":
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf

        assert FLASH and Path(FLASH, "fl2va_bf16", "config.json").is_file(), FLASH
        return pf.MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH)
    assert KIND == "plain", KIND
    return pme.MiniMaxH3Pipeline.create_pipeline(**common)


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
    pipeline = _build(mesh_device)
    pipeline._prepare_transformer()
    _serve_ladder(pipeline)
    _row(
        {
            "kind": "load",
            "arms": ARMS_ON,
            "pipeline": KIND,
            "adapter": ADAPTER if KIND == "turbo" else None,
            "flash": FLASH if KIND == "flash" else None,
            "plan_load_s": round(time.perf_counter() - t0, 1),
            "file": os.environ.get("H3_TRANSFORMER_FILE"),
            "layout": os.environ.get("H3_TRANSFORMER_LAYOUT"),
            "cache": os.environ.get("TT_DIT_CACHE_DIR"),
            "shifts": [os.environ.get(K + "VIDEO_SHIFT"), os.environ.get(K + "AUDIO_SHIFT")],
        }
    )
    last = None
    for arm, seed in todo:
        need = ARMS[arm][2] if last is None else last * 1.15 + 25
        left = DEADLINE - time.time() if DEADLINE else 1e9
        if (ROOT / "stop").exists() or left < need:
            logger.info(f"t2028: stop before {arm} s{seed}: {left:.0f} s left, {need:.0f} s needed")
            (ROOT / "stopped").touch()
            return
        last = _clip(pipeline, prompt, pictures, arm, seed)
        logger.info(f"t2028: clip {arm} s{seed} saved")
    (ROOT / "done").touch()


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2028(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except BaseException:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "failed").write_text(traceback.format_exc())
        raise
