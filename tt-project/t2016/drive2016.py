"""Task 2016: which pass's sound an unpatched two-pass Mystic (v1tm025) 8 + 3 LCM request returns on the ltx-rt tip.

One process = one model load, both arms from the same start noise (momo, seed 42), from task 1990's driveh1990.py:
  default  h3.py's two-pass keys, MINIMAX_H3_REFINE_SOUND unset: the Mystic row of policy.REFINE_SOUND_ON must be hit
  off      the same with MINIMAX_H3_REFINE_SOUND=off
The pipeline is not patched. Every hook here only wraps a function and calls the original with the caller's arguments:
_denoise_lowres, _denoise, _denoise_refine and _decode_audio on the pipeline (the audio rows each was given and returned,
sha256 of the float32 bytes, 16 hex), policy's refine_sound and refine_sound_listed as the pipeline module names them (their
arguments but the env, and what they returned) and draw_request_latents (the start noise).
Per clip one T2016PROOF line: first_pass_rows = the rows _denoise_refine was given, refine_own_rows = the rows the refine
pass's own _denoise returned, returned_rows = the rows _denoise_refine returned, decoded = the rows _decode_audio was given.
sound_from = refine if decoded == refine_own_rows != first_pass_rows, first_pass if decoded == first_pass_rows != refine_own_rows.
Env: T2016_ROOT (out dir), T2016_IN_MOMO (prompt.txt, home.png), T2016_PLAN (scene:arm:seed,...), T2016_DEADLINE.
"""
import glob
import hashlib
import json
import os
import re
import signal
import time
import traceback
import wave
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

ROOT = Path(os.environ["T2016_ROOT"])
INS = {"momo": Path(os.environ["T2016_IN_MOMO"])}
DEADLINE = float(os.environ.get("T2016_DEADLINE") or 0)
PLAN = [(p.split(":")[0], p.split(":")[1], int(p.split(":")[2])) for p in os.environ["T2016_PLAN"].split(",")]
FRAMES, H, W = 243, 768, 1344
K = "MINIMAX_H3_"
RS = K + "REFINE_SOUND"

# h3.py TWO_PASS_ENV with LOWRES_STEPS = the small forwards: LCM, 2/3 size, learned upscale, refine forwards.
TWO = {
    K + "PROMPT_KEYFRAMES": "1",
    K + "SAMPLER": "lcm",
    K + "LOWRES_SCALE": "2/3",
    K + "LOWRES_UPSCALE": "learned",
    K + "LOWRES_STEPS": "8",
    K + "REFINE_STEPS": "3",
}
STAGES = "grid:9|lowres:8of8@32x56|refine:3@0.813"
# arm: (label, num_inference_steps as the server sends it, per-request keys, seconds the first clip of a process needs,
# the sound the pass rule names)
FORMS = {
    "default": ("mystic-twopass-8+3-lcm-default", 9, TWO, 90, "refine"),
    "off": ("mystic-twopass-8+3-lcm-refinesound-off", 9, {**TWO, RS: "off"}, 90, "first_pass"),
}
FORM_KEYS = sorted({k for f in FORMS.values() for k in f[2]})
# task 1940's device job a1 on yyz2-c21u08 (index.json of base-s42-f243-ja1-c1): the start noise of momo seed 42
T1940 = {
    "audio_p1": "0373310fab9b8f55",
    "audio_p2": "e154bee79a84b138",
    "video_draw1": "86f4a49fd5b0211e",
    "video_p2": "edc20f665521b218",
}
DRAWS, EVENTS, LOGS, POLICY, LABEL, DEPTH = [], [], [], [], [""], [0]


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


def _audio_rows(values):
    """(sha16, shape, array) of every audio-row tensor among `values`: 2-D with 32 columns, as task 1990 took them."""
    found = []
    for t in values:
        if isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[1] == 32:
            sha, a = _sha(t)
            found.append((sha, list(a.shape), a))
    return found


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
            DRAWS.append(entry)
        except Exception:  # the record never stops the clip
            logger.exception("t2016: noise record failed")
        return out

    pme.draw_request_latents = draw


def _table():
    """The refine-sound table of the tree's policy module, read only, for the load row."""
    try:
        from models.tt_dit.pipelines.minimax_h3 import policy

        return {str(k): [list(r) for r in v] for k, v in policy.REFINE_SOUND_ON.items()}
    except Exception:
        logger.exception("t2016: table read failed")
        return None


def _record_policy(name):
    """Record each call the pipeline module makes of policy's `name`: its arguments after the env, and what it returned.
    The original is called with the caller's arguments and its result is returned as it is."""
    real = getattr(pme, name)

    def call(*args, **kwargs):
        out = real(*args, **kwargs)
        try:
            POLICY.append(
                {
                    "fn": name,
                    "args": [list(a) if isinstance(a, tuple) else a for a in args[1:]],
                    "sampler": os.environ.get(K + "SAMPLER"),
                    "key": os.environ.get(RS),
                    "out": bool(out),
                }
            )
        except Exception:
            logger.exception("t2016: policy record failed")
        return out

    setattr(pme, name, call)


def _trace(pipeline, name):
    """Record each call of `name` on this pipeline: its depth among the traced calls, the audio rows it was given and
    returned. The original is called with the caller's arguments and its result is returned as it is."""
    real = getattr(pipeline, name)

    def call(*args, **kwargs):
        ev = {"name": name, "depth": DEPTH[0], "seq": len(EVENTS), "in": [], "out": [], "under": LABEL[1:] and LABEL[-1]}
        EVENTS.append(ev)
        try:
            ev["in"] = [(s, sh) for s, sh, _ in _audio_rows((*args, *kwargs.values()))]
        except Exception:
            logger.exception("t2016: trace (in) failed")
        DEPTH[0] += 1
        LABEL.append(name)
        try:
            out = real(*args, **kwargs)
        finally:
            DEPTH[0] -= 1
            LABEL.pop()
        try:
            for i, (sha, shape, a) in enumerate(_audio_rows(out if isinstance(out, (tuple, list)) else (out,))):
                ev["out"].append((sha, shape))
                np.save(ROOT / f"rows-{LABEL[0]}{ev['seq']}{name}-o{i}-audio.npy", a)
        except Exception:
            logger.exception("t2016: trace (out) failed")
        return out

    setattr(pipeline, name, call)


def _proof(form, arm, scene, seed, denoise_steps, clip_s):
    """The T2016PROOF line of the clip just made, from the log lines and the traced rows only."""
    grid, lowres, refine = None, "off", "none"
    for m in LOGS:
        g = re.match(r"^(t2va|fl2va\w*|ref2va\w*) (\d+)x(\d+), (\d+) frames .*?(\d+) steps(,|$)", m)
        if g:
            grid = int(g.group(5))
        g = re.match(r"^low-res first stage: (\d+) of (\d+) forwards at latent (\d+)x(\d+)", m)
        if g:
            lowres = f"{g.group(1)}of{g.group(2)}@{g.group(3)}x{g.group(4)}"
        g = re.match(r"^low-res first stage does not run for (.*?): (.*); one pass at full size", m)
        if g:
            lowres = "none(" + re.sub(r"\W+", "_", g.group(2))[:60] + ")"
        g = re.match(r"^refine pass: (\d+) forwards from sigma ([\d.]+)$", m)
        if g:
            refine = f"{g.group(1)}@{g.group(2)}"
    stages = f"grid:{grid}|lowres:{lowres}|refine:{refine}"
    calls = []
    for e in EVENTS:
        if e["depth"] == 0:
            calls.append(e["name"])
        else:
            calls[-1] += ">" + e["name"]
    calls = "|".join(calls)
    decoded = next((e["in"][0][0] for e in reversed(EVENTS) if e["name"] == "_decode_audio" and e["in"]), None)
    refs = [e for e in EVENTS if e["name"] == "_denoise_refine"]
    own = [e for e in EVENTS if e["name"] == "_denoise" and e["under"] == "_denoise_refine" and e["out"]]
    r_in = r_out = r_own = None
    if refs:
        r_in = refs[-1]["in"][0][0] if refs[-1]["in"] else None
        r_out = refs[-1]["out"][0][0] if refs[-1]["out"] else None
    if own:
        r_own = own[-1]["out"][0][0]
    if decoded is None:
        sound = "unknown(no decode seen)"
    elif not refs:
        sound = "unknown(no refine pass ran)"
    elif r_in is None or r_own is None:
        sound = "unknown(a stage's rows were not seen)"
    elif r_in == r_own:
        sound = "unknown(the two passes' rows are identical)"
    elif decoded == r_own:
        sound = "refine"
    elif decoded == r_in:
        sound = "first_pass"
    else:
        sound = "unknown(decoded rows are neither)"
    listed = [p for p in POLICY if p["fn"] == "refine_sound_listed"]
    listed_s = (
        ";".join(
            f"weights:{str(p['args'][0])[:12] if p['args'] else None},recipe:{p['args'][1] if len(p['args']) > 1 else None},"
            f"sampler:{p['sampler']}->{p['out']}"
            for p in listed
        ).replace(" ", "")
        or "not_called"
    )
    on = [p["out"] for p in POLICY if p["fn"] == "refine_sound"]
    want = FORMS[arm][4]
    diff = [f"{k}:{have}!={exp}" for k, have, exp in (("stages", stages, STAGES), ("sound", sound, want)) if have != exp]
    line = (
        f"T2016PROOF arm={arm} form={form} sound_from={sound} decoded={decoded} first_pass_rows={r_in} refine_own_rows={r_own} "
        f"returned_rows={r_out} key={os.environ.get(RS, 'unset')} refine_sound={on} listed={listed_s} stages={stages} "
        f"calls={calls} forwards_run={denoise_steps} scene={scene} seed={seed} clip_s={clip_s:.1f} "
        f"check={'as_expected' if not diff else 'DIFFERS(' + ','.join(diff) + ')'}"
    )
    print(line, flush=True)
    with open(ROOT / "proof.txt", "a") as f:
        f.write(line + "\n")
    return line, {
        "stages": stages,
        "sound_from": sound,
        "decoded": decoded,
        "first_pass_rows": r_in,
        "refine_own_rows": r_own,
        "returned_rows": r_out,
        "refine_sound": on,
        "listed": listed,
        "as_expected": not diff,
    }


def _row(row):
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def _wav16(path, a, rate):
    """The returned sound as it is, 16-bit PCM (channels x samples in, clipped at full scale)."""
    x = np.squeeze(np.asarray(a, dtype=np.float64))
    x = x[None] if x.ndim == 1 else x
    x = x.T if x.shape[0] < x.shape[1] else x  # samples x channels
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.ascontiguousarray(pcm).tobytes())


def _clip(pipeline, scene, prompt, pictures, arm, seed):
    form, steps, env, _, _ = FORMS[arm]
    tag = f"{scene}-{arm}-s{seed}"
    LABEL[:] = [tag + "-"]
    host0 = _host()
    for k in FORM_KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    names = []
    del DRAWS[:], EVENTS[:], LOGS[:], POLICY[:]
    DEPTH[0] = 0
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
    try:
        proof_line, proof = _proof(form, arm, scene, seed, names.count("DenoiseStep"), clip_s)
    except Exception:  # the proof never stops the clip; a missing one is itself the finding
        logger.exception("t2016: proof failed")
        proof_line, proof = f"T2016PROOF arm={arm} form={form} sound_from=ERROR", {}
        print(proof_line, flush=True)
    video = np.ascontiguousarray(np.asarray(result.video))
    part = ROOT / f"clip-{tag}.part.mp4"
    export_video_audio_yuv(video, str(part), fps=24, audio=Audio(waveform=result.audio[0], sampling_rate=rate))
    part.rename(ROOT / f"clip-{tag}.mp4")
    extra = {}
    try:
        _wav16(ROOT / f"audio-{tag}.wav", a, rate)
        extra["video_frames_sha16"] = hashlib.sha256(video.tobytes()).hexdigest()[:16]
        extra["audio_npy_sha256"] = hashlib.sha256((ROOT / f"audio-{tag}.npy").read_bytes()).hexdigest()
    except Exception:
        logger.exception("t2016: wav or hash failed")
    drawn = {v["sha16"] for d in DRAWS for v in d.values()}
    row = {
        "kind": "clip",
        "scene": scene,
        "arm": arm,
        "form": form,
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
        "env": {k: os.environ[k] for k in FORM_KEYS if k in os.environ},
        "draws": list(DRAWS),
        "proof_line": proof_line,
        "proof": proof,
        "policy_calls": list(POLICY),
        "events": [{k: v for k, v in e.items()} for e in EVENTS],
        "log_lines": [m[:240] for m in LOGS][:120],
        "t1940": T1940,
        "noise_same_as_t1940": {k: v in drawn for k, v in T1940.items()},
        **extra,
    }
    _row(row)
    (ROOT / f"done-{tag}.json").write_text(json.dumps(row))
    return clip_s


def _scene(name):
    """prompt and (first, last) pictures. Momo (task 1940/1986): one picture is first and last."""
    d = INS[name]
    prompt = (d / "prompt.txt").read_text().strip()
    pictures = tuple(Image.open(d / n).convert("RGB") for n in ("home.png", "home.png"))
    assert all(x.size == (W, H) for x in pictures), [x.size for x in pictures]
    return prompt, pictures


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    bad = [x for x in PLAN if x[1] not in FORMS or x[0] not in INS]
    assert not bad, f"unknown arm or scene in {bad}"
    scenes = {n: _scene(n) for n in {x[0] for x in PLAN}}
    todo = [x for x in PLAN if not (ROOT / f"done-{x[0]}-{x[1]}-s{x[2]}.json").exists()]
    if not todo:
        (ROOT / "done").touch()
        return
    logger.add(
        lambda m: LOGS.append(m.record["message"]),
        level="INFO",
        filter=lambda r: r["name"].startswith("models.tt_dit.pipelines.minimax_h3"),
    )
    t0 = time.perf_counter()
    # the pipeline class and arguments the served worker builds (worker.build_h3_pipeline), warm-up off
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    pipeline._prepare_transformer()
    _record_draws()
    for name in ("refine_sound", "refine_sound_listed"):
        _record_policy(name)
    for name in ("_denoise_lowres", "_denoise", "_denoise_refine", "_decode_audio"):
        _trace(pipeline, name)
    weights = None
    try:
        weights = pipeline._tile_overlap_weights()
    except Exception:
        logger.exception("t2016: weights name failed")
    _row(
        {
            "kind": "load",
            "plan": PLAN,
            "class": type(pipeline).__name__,
            "plan_load_s": round(time.perf_counter() - t0, 1),
            "host": _host(),
            "file": os.environ.get("H3_TRANSFORMER_FILE"),
            "layout": os.environ.get("H3_TRANSFORMER_LAYOUT"),
            "cache": os.environ.get("TT_DIT_CACHE_DIR"),
            "weights_name": weights,
            "table": _table(),
        }
    )
    last = None
    for scene, arm, seed in todo:
        need = FORMS[arm][3] if last is None else min(last, 40) * 1.15 + 25
        left = DEADLINE - time.time() if DEADLINE else 1e9
        if (ROOT / "stop").exists() or left < need:
            logger.info(f"t2016: stop before {scene} {arm} s{seed}: {left:.0f} s left, {need:.0f} s needed")
            (ROOT / "stopped").touch()
            return
        last = _clip(pipeline, scene, scenes[scene][0], scenes[scene][1], arm, seed)
        logger.info(f"t2016: clip {scene} {arm} s{seed} saved")
    (ROOT / "done").touch()


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2016(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except BaseException:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "failed").write_text(traceback.format_exc())
        raise
