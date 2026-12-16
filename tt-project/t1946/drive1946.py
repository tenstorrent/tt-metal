# Task 1946 box driver (a copy of task 1942's drive1942.py; only the layout of the reference list changes): ErosMax (v1t),
# voice B on ref2va, one pass 8 full forwards Euler (task 1942's v1 form), 10 s 1344x768, seeds 42-44, same noise as v1.
#   v-start  the woman picture as the clip's first frame (anchor first) + the voice; no last picture
#   v-text   the woman picture as a plain reference (no anchor, no frame pinned) + the voice. A voice with no picture at
#            all cannot run: packing_ref2va.py raises 'an audio reference must be paired with at least one image or video'.
# Existing (task 1946 does not render them again): v1 of task 1942 = voice + first + last, and the plain p83 controls.
import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.test import ring_params
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1946_ROOT"])
IN = Path(os.environ["T1946_IN"])
VOICE = Path(os.environ["T1946_VOICE"])
PROC = os.environ["T1946_PROC"]  # plain | voice
DEADLINE = float(os.environ.get("T1946_DEADLINE") or 0)
SEEDS = [int(s) for s in os.environ.get("T1946_SEEDS", "42,43,44").split(",")]
ARMS_ON = os.environ["T1946_ARMS"].split(",")
FRAMES, H, W = 243, 768, 1344

K = "MINIMAX_H3_"
# arm: (num_inference_steps, per-request keys); a key an arm does not name is removed before its clip.
SPLIT = {K + "SAMPLER": "lcm", K + "LOWRES_SCALE": "2/3", K + "LOWRES_UPSCALE": "learned", K + "REFINE_STEPS": "2"}
ARMS = {
    "p83": (
        9,
        {
            K + "PROMPT_KEYFRAMES": "1",
            K + "SAMPLER": "lcm",
            K + "LOWRES_SCALE": "2/3",
            K + "LOWRES_UPSCALE": "learned",
            K + "LOWRES_STEPS": "8",
            K + "REFINE_STEPS": "3",
        },
    ),
    "p32": (4, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "3"}),
    "v1": (9, {K + "PROMPT_KEYFRAMES": "1"}),
    "v-start": (9, {K + "PROMPT_KEYFRAMES": "1"}),
    "v-text": (9, {K + "PROMPT_KEYFRAMES": "1"}),
    "6f-af": (7, {K + "PROMPT_KEYFRAMES": "1", K + "LOWRES_STEPS": "0"}),
    "6f-al": (7, {K + "PROMPT_KEYFRAMES": "1", K + "LOWRES_STEPS": "0"}),
    "1p-af": (9, {K + "PROMPT_KEYFRAMES": "1"}),
    "1p-al": (9, {K + "PROMPT_KEYFRAMES": "1"}),
    "vs": (4, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "3"}),
}
ARM_KEYS = sorted({k for _, env in ARMS.values() for k in env})
KEEP = (
    "low-res first stage",
    "learned latent upscale",
    "refine pass",
    "denoise breakdown",
    "sampler:",
    "adaLN tables",
    "text-only prompt",
    "keyframe",
    "prompt encode",
    "presentation tokens",
    "program cache misses",
    "is ignored",
    "decod",
    "does not run",
    "audio",
    "voice",
    "reference",
    "encode",
    "trace",
)


def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1946 ROW " + json.dumps(row)[:1500])


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def _host():
    clk = []
    for p in sorted(glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            clk.append(int(Path(p).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
    return {
        "load1": round(os.getloadavg()[0], 2),
        "aiclk": [min(clk), max(clk)] if clk else None,
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


def _serve_ladder(pipeline):
    # what serving does after its load: 2048-row steps between the tree's buckets (untraced denoise only)
    try:
        ladder, sp = pipeline.bucket_ladder, pipeline.sp_factor
        step = 2048
        if (
            pipeline.bucket_denoise
            and not pipeline.trace_denoise
            and not pipeline.dynamic_length
            and not step % (sp * 32)
        ):
            top = min(131072, ladder[-1])
            pipeline.bucket_ladder = tuple(
                sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step)))
            )
        return list(pipeline.bucket_ladder)
    except AttributeError as exc:
        logger.warning(f"t1946: the tree's ladder is kept ({exc})")
        return None


def _refs(picture, voice, arm="v1"):
    if arm[-3:] in ("-af", "-al"):  # scene W: first + last picture, the voice first (12-13's order) or last (task 1942's)
        refs = [MiniMaxH3Reference(image=picture[0], anchor="first"), MiniMaxH3Reference(image=picture[1], anchor="last")]
        wave, rate = voice
        refs.insert(0 if arm.endswith("-af") else len(refs), MiniMaxH3Reference(audio=wave, sample_rate=rate))
        return refs
    if arm == "v-start":
        refs = [MiniMaxH3Reference(image=picture, anchor="first")]
    elif arm == "v-text":
        refs = [MiniMaxH3Reference(image=picture)]
    else:
        refs = [MiniMaxH3Reference(image=picture, anchor="first"), MiniMaxH3Reference(image=picture, anchor="last")]
    wave, rate = voice
    refs.append(MiniMaxH3Reference(audio=wave, sample_rate=rate))
    return refs


def _clip(pipeline, prompt, picture, voice, arm, seed, timed):
    steps, env = ARMS[arm]
    for k in ARM_KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    lines = []
    t0 = time.perf_counter()

    def sink(message):
        text = message.record["message"]
        if len(lines) < 80 and any(k in text for k in KEEP):
            lines.append([round(time.perf_counter() - t0, 3), text[:300]])

    kw = dict(seed=seed, num_inference_steps=steps, num_frames=FRAMES, height=H, width=W)
    if PROC == "plain":
        kw.update(image=picture, last_image=picture)
    else:
        kw.update(references=_refs(picture, voice, arm))
    before = _host()
    handle = logger.add(sink, level="INFO")
    try:
        t0 = time.perf_counter()
        result = pipeline(prompt, **kw)
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
    after = _host()
    frames = np.asarray(result.video)
    seq = getattr(pipeline, "last_seq_len", None)
    row = {
        "arm": arm,
        "seed": seed,
        "timed": timed,
        "steps": steps,
        "proc": PROC,
        "env": {k: os.environ[k] for k in ARM_KEYS if k in os.environ},
        "wall_s": round(wall, 3),
        "frames": list(frames.shape),
        "dtype": str(frames.dtype),
        "sha": _sha(frames),
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "before": before,
        "after": after,
        "lines": lines,
    }
    return frames, result, row


def _export(result, arm, seed):
    """The clip with its sound as an mp4 (timed apart: the stage split's export), and the waveform as .npy."""
    audio = getattr(result, "audio", None)
    if audio is None:
        return {"export_s": None, "audio": None}
    a = audio[0]
    a = a.detach().cpu().float().numpy() if hasattr(a, "detach") else np.asarray(a, dtype=np.float32)
    rate = int(result.sampling_rate)
    np.save(ROOT / f"audio-{arm}-s{seed}.npy", a)
    t1 = time.perf_counter()
    part = ROOT / f"clip-{arm}-s{seed}.part.mp4"
    export_video_audio_yuv(
        np.ascontiguousarray(np.asarray(result.video)),
        str(part),
        fps=24,
        audio=Audio(waveform=audio[0], sampling_rate=rate),
    )
    part.rename(ROOT / f"clip-{arm}-s{seed}.mp4")
    return {"export_s": round(time.perf_counter() - t1, 2), "audio": {"shape": list(a.shape), "rate": rate}}


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    task = "t2va" if PROC == "plain" else "ref2va"
    parts = (
        ("transformer", "text_encoder", "vae", "audio_vae")
        if PROC == "plain"
        else ("transformer_ref", "text_encoder", "vae", "audio_vae")
    )
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir(*parts), task=task, vae_output_type="yuv420", warmup=False
    )
    if PROC == "plain":
        pipeline._prepare_transformer()
    else:  # as tt-project/t1905/drive1905.py: no audio trace without the tree's own warm-up, serving's 2048-row ladder
        pipeline._warming_audio_trace, pipeline.trace_audio = pipeline.trace_audio, False
        _serve_ladder(pipeline)
    load_s = round(time.perf_counter() - t0, 1)
    scene = os.environ.get("T1946_SCENE")  # a folder with first.jpg, last.jpg, prompt.txt (the woman set)
    if scene:
        prompt = (Path(scene) / "prompt.txt").read_text().strip()
        picture = tuple(Image.open(Path(scene) / n).convert("RGB") for n in ("first.jpg", "last.jpg"))
        assert all(x.size == (W, H) for x in picture), [x.size for x in picture]
    else:
        prompt = (IN / "prompt.txt").read_text().strip()
        picture = Image.open(IN / "home.png").convert("RGB")
        assert picture.size == (W, H), picture.size
    voice = decode_reference_audio(str(VOICE)) if PROC == "voice" else None
    if voice is not None:
        assert int(voice[1]) == 32000, voice[1]
    warm_s = None
    warm_lines = []
    if PROC == "voice" and os.environ.get(getattr(pme, "WARMUP_SPLIT_VOICE_ENV", "FASTH3_NO_SUCH_ENV")) and not (ROOT / "warmed").exists():
        handle = logger.add(
            lambda m: warm_lines.append(m.record["message"][:300])
            if len(warm_lines) < 40 and any(k in m.record["message"] for k in KEEP)
            else None,
            level="INFO",
        )
        t1 = time.perf_counter()
        try:
            pipeline.warm_split_voice()
        finally:
            logger.remove(handle)
        warm_s = round(time.perf_counter() - t1, 1)
    _append(
        {
            "kind": "load",
            "proc": PROC,
            "load_s": load_s,
            "warm_split_voice_s": warm_s,
            "warm_lines": warm_lines,
            "warm_key": os.environ.get(getattr(pme, "WARMUP_SPLIT_VOICE_ENV", "FASTH3_NO_SUCH_ENV")),
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "picture_sha": _sha(np.asarray(picture[0] if scene else picture)),
            "voice": str(VOICE),
            "seeds": SEEDS,
            "arms": ARMS_ON,
            **_host(),
        }
    )
    warm = set()
    for arm in ARMS_ON:
        for seed in SEEDS:
            done = ROOT / f"done-{arm}-s{seed}.json"
            if done.exists():
                continue
            first = arm not in warm
            if (ROOT / "stop").exists() or (DEADLINE and DEADLINE - time.time() < (60 if first else 25)):
                _append({"kind": "stopped", "before": f"{arm}-s{seed}", "left_s": round(DEADLINE - time.time(), 1)})
                (ROOT / "stopped").touch()
                return
            if first and seed != SEEDS[0]:
                # a resend: the arm's first clip of this process is its seed-42 clip again, not saved
                saved = ROOT / f"done-{arm}-s{SEEDS[0]}.json"
                _, _, row = _clip(pipeline, prompt, picture, voice, arm, SEEDS[0], False)
                row.pop("lines")
                _append(
                    {
                        "kind": "warm",
                        **row,
                        "saved_sha": json.loads(saved.read_text())["sha"] if saved.exists() else None,
                    }
                )
                warm.add(arm)
                first = False
            frames, result, row = _clip(pipeline, prompt, picture, voice, arm, seed, not first)
            warm.add(arm)
            t1 = time.perf_counter()
            tmp = ROOT / f"frames-{arm}-s{seed}.tmp.npy"
            np.save(tmp, frames)
            tmp.rename(ROOT / f"frames-{arm}-s{seed}.npy")
            row = {"kind": "clip", **row, "save_s": round(time.perf_counter() - t1, 2), **_export(result, arm, seed)}
            _append(row)
            done.write_text(json.dumps(row))
    if PROC == "voice":
        (ROOT / "warmed").touch()
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").touch()
    _append({"kind": "done", "total_s": round(time.perf_counter() - t0, 1)})


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1946(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1946 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
