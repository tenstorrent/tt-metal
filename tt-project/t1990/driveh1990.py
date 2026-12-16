"""Task 1990, job H: which stages each served form runs, and which latents its sound is decoded from.

One process = one model load, all clips of that model. Forms (T1990_PLAN = scene:form:seed,...; T1990_CLASS = base | turbo | flash):
  lx  LightX2V 4 forwards (h3-fast: base H3 + the v1.3 adapter, Turbo pipeline), served env LOWRES_STEPS=0 (OFF_ENV)
  hf  HyperFlow 8 (base H3 + the hyperflow adapter, Turbo pipeline), served env LOWRES_STEPS=0
  fl  Flash fast 4 (fl2va DiT, Flash pipeline), MINIMAX_H3_FLASH_STEPS_JOB=4, LOWRES_STEPS=0
  md  Mystic (v1tm025) test two-pass 8+3 (h3.py twopass), the default as the tree has it today
  mo  the same with MINIMAX_H3_REFINE_SOUND=off
  mb  the same with the return line of _denoise_refine edited (the refine copy of the sound), as drive1990.py's arm b
  eo  old 10Eros (q7a), one pass (served: LOWRES_STEPS=0)
Nothing here is read from the env alone: every clip's T1990PROOF line is built from (1) the pipeline's own log lines of that
request (the 'fl2va WxH ... N steps' line, 'low-res first stage: N of M forwards ...' or '... does not run ...; one pass at
full size', 'refine pass: K forwards ...') caught by a log sink, and (2) the audio rows each stage of _denoise_and_decode
was given and returned, hashed (sha256 of the float32 bytes, 16 hex), against the rows _decode_audio was given.
sound_from is the stage whose returned rows are the rows that were decoded; 'unknown' if none is.
Same noise as task 1940 (momo, seed 42): each draw of start noise is hashed as drive1990.py does.
Env: T1990_ROOT (out dir), T1990_IN_MOMO (prompt.txt, home.png), T1990_PLAN, T1990_DEADLINE, T1990_CLASS, and for turbo
T1990_LORA, T1990_VIDEO_SHIFT, T1990_AUDIO_SHIFT (optional), for flash T1990_FLASH_PATH.
"""
import glob
import hashlib
import inspect
import json
import os
import re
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
INS = {"momo": Path(os.environ["T1990_IN_MOMO"])}
if os.environ.get("T1990_IN_HEDGE"):
    INS["hedge"] = Path(os.environ["T1990_IN_HEDGE"])
DEADLINE = float(os.environ.get("T1990_DEADLINE") or 0)
PLAN = [(p.split(":")[0], p.split(":")[1], int(p.split(":")[2])) for p in os.environ["T1990_PLAN"].split(",")]
CLASS = os.environ.get("T1990_CLASS", "base")
FRAMES, H, W = 243, 768, 1344
K = "MINIMAX_H3_"
PK = K + "PROMPT_KEYFRAMES"
LS = K + "LOWRES_STEPS"

# One pass as served: LOWRES_STEPS=0 (h3.OFF_ENV / LOWRES_OFF_CELLS), no refine, no sampler key.
ONE = {PK: "1", LS: "0"}
# h3.py TWO_PASS_ENV with LOWRES_STEPS = the small forwards: LCM, 2/3 size, learned upscale, refine forwards.
TWO = {
    PK: "1",
    K + "SAMPLER": "lcm",
    K + "LOWRES_SCALE": "2/3",
    K + "LOWRES_UPSCALE": "learned",
    LS: "8",
    K + "REFINE_STEPS": "3",
}


def _exp(grid, lowres, refine, sound):
    return {"grid": grid, "lowres": lowres, "refine": refine, "sound": sound}


# form: (label, num_inference_steps as the server sends it, per-request keys, seconds the first clip of a process needs, expected)
FORMS = {
    "lx": ("lightx2v4", 5, ONE, 60, _exp(5, "off", "none", "single_pass")),
    "hf": ("hyperflow8", 9, ONE, 60, _exp(9, "off", "none", "single_pass")),
    "fl": (
        "flashfast4",
        5,
        {**ONE, K + "FLASH_STEPS_JOB": "4", "H3_SOL_DENSE_JOB": "1"},
        100,
        _exp(5, "off", "none", "single_pass"),
    ),
    "md": ("mystic-twopass-default", 9, TWO, 60, _exp(9, "8of8@32x56", "3@0.813", "first_pass")),
    "mo": (
        "mystic-twopass-refinesound-off",
        9,
        {**TWO, K + "REFINE_SOUND": "off"},
        60,
        _exp(9, "8of8@32x56", "3@0.813", "first_pass"),
    ),
    "mb": ("mystic-twopass-refinesound-patched", 9, TWO, 60, _exp(9, "8of8@32x56", "3@0.813", "refine")),
    "eo": ("eros-old-onepass", 5, ONE, 60, _exp(5, "off", "none", "single_pass")),
}
FORM_KEYS = sorted({k for f in FORMS.values() for k in f[2]})
# task 1940's device job a1 on yyz2-c21u08 (index.json of base-s42-f243-ja1-c1): what the authors' run was fed
T1940 = {
    "audio_p1": "0373310fab9b8f55",
    "audio_p2": "e154bee79a84b138",
    "video_draw1": "86f4a49fd5b0211e",
    "video_p2": "edc20f665521b218",
    "audio_after_small_pass": "fdf7958a45d14b42",
}
DRAWS, EVENTS, LOGS, LABEL, VARIANT, DEPTH = [], [], [], [""], {}, [0]
OLD_RETURN = "return video_rows, audio_rows if own_sound else first_pass_sound"
NEW_RETURN = "return video_rows, audio_rows"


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


def _audio_rows(values):
    """(sha16, shape, array) of every audio-row tensor among `values`: 2-D with 32 columns, as drive1990.py took them."""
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
                    if a.ndim == 2 and a.shape[1] == 32:
                        np.save(ROOT / f"noise-audio-{sha}.npy", a)
            DRAWS.append(entry)
        except Exception:  # the record never stops the clip
            logger.exception("t1990: noise record failed")
        return out

    pme.draw_request_latents = draw


def _trace(pipeline, name):
    """Record each call of `name` on this pipeline: its depth among the traced calls, the audio rows it was given and returned."""
    real = getattr(pipeline, name)

    def call(*args, **kwargs):
        ev = {"name": name, "depth": DEPTH[0], "seq": len(EVENTS), "in": [], "out": []}
        EVENTS.append(ev)
        try:
            ev["in"] = [(s, sh) for s, sh, _ in _audio_rows((*args, *kwargs.values()))]
        except Exception:
            logger.exception("t1990: trace (in) failed")
        DEPTH[0] += 1
        try:
            out = (VARIANT.get(name) or real)(*args, **kwargs)
        finally:
            DEPTH[0] -= 1
        try:
            for i, (sha, shape, a) in enumerate(_audio_rows(out if isinstance(out, (tuple, list)) else (out,))):
                ev["out"].append((sha, shape))
                np.save(ROOT / f"rows-{LABEL[0]}{ev['seq']}{name}-o{i}-audio.npy", a)
            if name == "_decode_audio" and ev["in"]:
                ev["decoded"] = ev["in"][0][0]
        except Exception:
            logger.exception("t1990: trace (out) failed")
        return out

    setattr(pipeline, name, call)


def _proof(form, arm, scene, seed, denoise_steps, clip_s):
    """The T1990PROOF line of the clip just made, from the log lines and the traced rows only."""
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
    tops = [e for e in EVENTS if e["name"] == "_denoise" and e["depth"] == 0 and e["out"]]
    r_in = r_out = None
    if decoded is None:
        sound = "unknown(no decode seen)"
    elif refs:
        r = refs[-1]
        r_in = r["in"][0][0] if r["in"] else None
        r_out = r["out"][0][0] if r["out"] else None
        if decoded == r_in and decoded == r_out:
            sound = "refine_or_first_pass(rows identical)"
        elif decoded == r_out:
            sound = "refine"
        elif decoded == r_in:
            sound = "first_pass"
        else:
            sound = "unknown(decoded rows are neither)"
    elif tops and decoded == tops[-1]["out"][0][0]:
        sound = "single_pass" if lowres == "off" else "full_size_pass"
    else:
        sound = "unknown(decoded rows match no stage)"
    want = FORMS[arm][4]
    diff = [
        f"{k}:{have}!={want[k]}"
        for k, have in (("grid", grid), ("lowres", lowres), ("refine", refine), ("sound", sound))
        if have != want[k]
    ]
    line = (
        f"T1990PROOF form={form} stages={stages} sound_from={sound} calls={calls} decoded={decoded} first_pass_rows={r_in} "
        f"refine_rows={r_out} forwards_run={denoise_steps} arm={arm} scene={scene} seed={seed} clip_s={clip_s:.1f} "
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
        "refine_rows": r_out,
    }


def _row(row):
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def _clip(pipeline, scene, prompt, pictures, arm, seed):
    form, steps, env, _, _ = FORMS[arm]
    tag = f"{scene}-{arm}-s{seed}"
    LABEL[0] = tag + "-"
    VARIANT.clear()
    if arm == "mb":
        VARIANT["_denoise_refine"] = _refined_sound(pipeline)
    host0 = _host()
    for k in FORM_KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    names = []
    del DRAWS[:], EVENTS[:], LOGS[:]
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
        logger.exception("t1990: proof failed")
        proof_line, proof = f"T1990PROOF form={form} stages=ERROR sound_from=ERROR", {}
        print(proof_line, flush=True)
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
        "events": [{k: v for k, v in e.items()} for e in EVENTS],
        "log_lines": [m[:240] for m in LOGS][:120],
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


def _build(mesh_device):
    """The pipeline class and arguments the served worker builds (worker.build_h3_pipeline), warm-up off."""
    kw = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    if CLASS == "turbo":
        from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline as cls

        audio = os.environ.get("T1990_AUDIO_SHIFT")
        kw.update(
            lora_path=os.environ["T1990_LORA"],
            lora_strength=1.0,
            video_shift=float(os.environ["T1990_VIDEO_SHIFT"]),
            audio_shift=float(audio) if audio else None,
        )
    elif CLASS == "flash":
        from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashPipeline as cls

        kw.update(flash_path=os.environ["T1990_FLASH_PATH"])
    else:
        cls = pme.MiniMaxH3Pipeline
    return cls.create_pipeline(**kw)


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    bad = [x for x in PLAN if x[1] not in FORMS or x[0] not in INS]
    assert not bad, f"unknown form or scene in {bad}"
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
    pipeline = _build(mesh_device)
    pipeline._prepare_transformer()
    _record_draws()
    for name in ("_denoise_lowres", "_denoise", "_denoise_refine", "_decode_audio"):
        _trace(pipeline, name)
    _row(
        {
            "kind": "load",
            "plan": PLAN,
            "class": type(pipeline).__name__,
            "plan_load_s": round(time.perf_counter() - t0, 1),
            "host": _host(),
            "file": os.environ.get("H3_TRANSFORMER_FILE"),
            "layout": os.environ.get("H3_TRANSFORMER_LAYOUT"),
            "lora": os.environ.get("T1990_LORA"),
            "flash": os.environ.get("T1990_FLASH_PATH"),
            "cache": os.environ.get("TT_DIT_CACHE_DIR"),
        }
    )
    last = None
    for scene, arm, seed in todo:
        need = FORMS[arm][3] if last is None else last * 1.15 + 25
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
