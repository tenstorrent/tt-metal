# Task 1947 box driver (a copy of task 1946's drive1946.py; arms and the per-arm scene change): ErosMax fast (v1t),
# voice B on ref2va, 10 s 1344x768, seeds 42-44. Arms ending -af run the woman scene (voice, first, last picture);
# v1 and vs are task 1942's arms on the Momo scene (one picture as first and last, the voice last), seed 42 only.
#   1p-af   one pass, 8 full forwards (the control)            vs-af   the split as task 1942 sends it (3 small + 2 full, LCM)
#   vsr-af  the split, the clip's sound from the small stage   vse-af  the split with the Euler step
#   l3-af   3 full forwards LCM, no small stage, no refine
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
import torch
import pytest
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.test import ring_params
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1952_ROOT"])
IN = Path(os.environ["T1952_IN"])
VOICE = Path(os.environ["T1952_VOICE"])
PROC = os.environ["T1952_PROC"]  # plain | voice
DEADLINE = float(os.environ.get("T1952_DEADLINE") or 0)
SEEDS = [int(s) for s in os.environ.get("T1952_SEEDS", "42,43,44").split(",")]
ARMS_ON = os.environ["T1952_ARMS"].split(",")
FRAMES, H, W = 243, 768, 1344
_t1952_first_guard = float(os.environ.get("T1952_FIRST_S") or 60)  # the first clip of a process on a cold kernel cache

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
    # one pass, the two scenes crossed: which of task 1942's prompt and pictures loses the voice
    "xp-af": (9, {K + "PROMPT_KEYFRAMES": "1"}),  # the woman pictures, task 1942's prompt
    "xi": (9, {K + "PROMPT_KEYFRAMES": "1"}),  # task 1942's picture, the woman prompt
    "xn": (9, {K + "PROMPT_KEYFRAMES": "1"}),  # task 1942's scene, the prompt without its voice description
    # one pass, parts of task 1942's prompt on the woman pictures, and the woman's face in task 1942's picture form
    "xl-af": (9, {K + "PROMPT_KEYFRAMES": "1"}),  # the woman prompt with task 1942's spoken line
    "xd-af": (9, {K + "PROMPT_KEYFRAMES": "1"}),  # task 1942's prompt, its delivery words made calm (the person kept)
    "xc-af": (9, {K + "PROMPT_KEYFRAMES": "1"}),  # task 1942's delivery words and line, the woman scene's person
    "xw": (9, {K + "PROMPT_KEYFRAMES": "1"}),  # the woman's first picture as first and last, voice last, woman prompt
    "1p-al": (9, {K + "PROMPT_KEYFRAMES": "1"}),
    "vs": (4, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "3"}),
    "vs-af": (4, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "3"}),
    "vsr-af": (4, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "3", K + "REFINE_SOUND": "off"}),
    "vse-af": (4, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "3", K + "SAMPLER": "euler"}),
    "l3-af": (4, {K + "PROMPT_KEYFRAMES": "1", K + "SAMPLER": "lcm", K + "LOWRES_STEPS": "0"}),
}
# Task 1952: every arm is the split as served. st = task 1942's streamer scene, sd = the woman pictures with the
# streamer's line, person and room (task 1947's xd-af prompt), wo = the plain woman scene; a 2 = the voice sample
# repeated to twice its length; sn = the streamer scene with the voice encoded at its own length (no pad to 604 hops).
_S = (4, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "3"})
ARMS.update({a: _S for a in ("st", "st2", "sd-af", "sd2-af", "wo-af", "wo2-af", "sn", "sdn-af", "won-af")})
# one pass with the card's sampler ('LCM/simple, 8-12 steps'): 8 forwards against 4 on the two lost scenes, same noise
ARMS.update(
    {
        a: (9, {K + "PROMPT_KEYFRAMES": "1", K + "SAMPLER": "lcm", K + "LOWRES_STEPS": "0"})
        for a in ("s8l", "sd8l-af", "wo8l-af")
    }
)
ARMS.update(
    {a: (5, {K + "PROMPT_KEYFRAMES": "1", K + "SAMPLER": "lcm", K + "LOWRES_STEPS": "0"}) for a in ("s4l", "sd4l-af")}
)


def _own_length(arm):  # task 1952: the voice encoded at its own length, as the authors do (no zero-pad to 604 hops)
    return arm.replace("-af", "").endswith("n")


ONE_SEED = ("v1", "vs")  # task 1942's arms: its seed-42 clips are on disk to compare with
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
    logger.info("T1952 ROW " + json.dumps(row)[:1500])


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
        logger.warning(f"t1952: the tree's ladder is kept ({exc})")
        return None


def _refs(picture, voice, arm="v1"):
    if arm.replace("-af", "").endswith("2"):  # task 1952: the voice sample repeated to twice its length
        voice = (torch.cat([voice[0], voice[0]], dim=-1), voice[1])
    if arm[-3:] in (
        "-af",
        "-al",
    ):  # scene W: first + last picture, the voice first (12-13's order) or last (task 1942's)
        refs = [
            MiniMaxH3Reference(image=picture[0], anchor="first"),
            MiniMaxH3Reference(image=picture[1], anchor="last"),
        ]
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
        pipeline._reference_audio_pad_to_max_duration = not _own_length(arm)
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
    scene = Path(os.environ["T1952_SCENE"])  # a folder with first.jpg, last.jpg, prompt.txt (the woman set)
    scenes = {
        True: (
            (scene / "prompt.txt").read_text().strip(),
            tuple(Image.open(scene / n).convert("RGB") for n in ("first.jpg", "last.jpg")),
        ),
        False: ((IN / "prompt.txt").read_text().strip(), Image.open(IN / "home.png").convert("RGB")),
    }
    assert all(x.size == (W, H) for x in (*scenes[True][1], scenes[False][1]))
    voice = decode_reference_audio(str(VOICE)) if PROC == "voice" else None
    if voice is not None:
        assert int(voice[1]) == 32000, voice[1]
    warm_s = None
    warm_lines = []
    if PROC == "voice" and os.environ.get(pme.WARMUP_SPLIT_VOICE_ENV) and not (ROOT / "warmed").exists():
        handle = logger.add(
            lambda m: (
                warm_lines.append(m.record["message"][:300])
                if len(warm_lines) < 40 and any(k in m.record["message"] for k in KEEP)
                else None
            ),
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
            "warm_key": os.environ.get(pme.WARMUP_SPLIT_VOICE_ENV),
            "prompt_sha": [hashlib.sha256(scenes[k][0].encode()).hexdigest()[:16] for k in (True, False)],
            "voice": str(VOICE),
            "seeds": SEEDS,
            "arms": ARMS_ON,
            **_host(),
        }
    )
    warm = set()
    for arm in ARMS_ON:
        prompt, picture = scenes[arm.endswith("-af")]
        if arm == "xp-af":
            prompt = scenes[False][0]
        elif arm == "xi":
            prompt = scenes[True][0]
        elif arm == "xn":
            cut = ", in a sweet, bubbly voice with a soft Japanese accent"
            assert cut in prompt
            prompt = prompt.replace(cut, "")
        elif arm in ("xl-af", "xd-af", "xc-af", "xw", "sd-af", "sd2-af", "sdn-af", "sd8l-af", "sd4l-af"):
            momo, woman = scenes[False][0], scenes[True][0]
            line_m = "\"Stop it, you're gonna make me... no, I'm already blushing!\""
            line_w = '"The quick delivery arrives on Tuesday morning before the market opens."'
            head_m = momo[: momo.index(line_m)]
            assert line_w in woman and head_m.endswith("accent: ")
            if arm == "xl-af":
                prompt = woman.replace(line_w, line_m)
            elif arm in ("xd-af", "sd-af", "sd2-af", "sdn-af", "sd8l-af", "sd4l-af"):
                prompt = "She says clearly, in a calm voice: " + momo[momo.index(line_m) :]
            elif arm == "xc-af":
                prompt = (
                    head_m
                    + line_m
                    + " "
                    + woman[: woman.index(" She looks straight")]
                    + " The room is quiet, with no music."
                )
            else:
                prompt, picture = woman, scenes[True][1][0]
        for seed in SEEDS[:1] if arm in ONE_SEED else SEEDS:
            done = ROOT / f"done-{arm}-s{seed}.json"
            if done.exists():
                continue
            first = arm not in warm
            if (ROOT / "stop").exists() or (
                DEADLINE and DEADLINE - time.time() < ((_t1952_first_guard if not warm else 60) if first else 25)
            ):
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
            try:
                frames, result, row = _clip(pipeline, prompt, picture, voice, arm, seed, not first)
            except Exception as exc:  # noqa: BLE001
                if not _own_length(arm):
                    raise
                row = {
                    "kind": "arm-failed",
                    "arm": arm,
                    "seed": seed,
                    "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                }
                _append(row)
                for s2 in SEEDS:
                    if not (ROOT / f"done-{arm}-s{s2}.json").exists():
                        (ROOT / f"done-{arm}-s{s2}.json").write_text(json.dumps(row))
                break
            warm.add(arm)
            t1 = time.perf_counter()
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
def test_t1952(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1952 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
