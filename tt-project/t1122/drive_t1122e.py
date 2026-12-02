"""Task #1122, arm e: tt-metal main renders the text clips of drive_t1122.py from the same seeds, for the pairs against ltx-rt.

Adapted from tt-project/t1108/drive_t1108.py (the finished main task), text only. Main's own pipeline at main's 4x8 defaults
(task t2va, eager, every forward dense: main has no Sol-Attn and no low-res first steps), HyperFlow and LightX2V through
MiniMaxH3TurboPipeline with the adapter's own shifts; HyperFlow's step count is not passed, LightX2V gets 5 (4 forwards).
A missing transformer leaf is converted in memory (no large leaf written). The prompt is the same text drive_t1122.py sends
(cases.json). Plan tokens <case>-<seconds>-f<forwards>-e-s<seed>; a clip is kept when <name>.json exists (written last), in
drive_t1122.py's record format, so post1122.py exports it. Copied into the main worktree for one broker job, removed after;
never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T1122_ROOT"])
DEADLINE = float(os.environ["T1122_DEADLINE"])
LABEL = os.environ["T1122_LABEL"]  # hf.e or lx.e
MODEL = LABEL.split(".")[0]
JOB = os.environ.get("T1122_JOB", "")
TREE = os.environ.get("T1122_SHA", "")
COLLECT = os.environ.get("T1122_COLLECT") == "1"
A = "/home/smarton/models/lightx2v-h3-turbo/"
# steps: what the driver passes as num_inference_steps (None: the adapter's own grid), as in t1108
ARMS = {
    "hf": dict(name="HyperFlow", lora=A + "minimax_h3_hyperflow_8step_v1.0.safetensors", video_shift=12.0, audio_shift=3.0, forwards=8, steps=None),
    "lx": dict(name="LightX2V", lora=A + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", video_shift=6.0, audio_shift=3.0, forwards=4, steps=5),
}
M = ARMS[MODEL]
WIDTH, HEIGHT = 1344, 768
CASES = json.loads(Path("/home/smarton/fasth3/data/t1122/cases.json").read_text())
TIMES = ROOT / "times.json"
ATTRS = ("task", "video_shift", "audio_shift", "coresident", "vae_residency_mode", "trace_denoise", "bucket_denoise", "dynamic_length",
         "encoder_dynamic_length", "agmm_mode", "trace_audio", "bucket_ladder", "vae_output_type", "dit_fsdp", "max_sequence_length",
         "transformer_subfolder", "lora_strength")


def frames_of(seconds):  # the served tree's policy.get_num_frames: the 24 fps count, snapped up to the next 17n + 5
    n = round(seconds * 24)
    while n % 17 != 5:
        n += 1
    return n


def clip_of(token):
    m = re.fullmatch(r"(ex1|ex4|c4)-(6|10)-f(\d+)-e-s(\d+)", token)
    assert m, f"plan token {token!r}: arm e only"
    case, dur, forwards, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    assert forwards == M["forwards"], f"token {token}: {LABEL} runs {M['forwards']} forwards"
    return {"name": f"{MODEL}-{token}", "token": token, "case": case, "dur": dur, "frames": frames_of(dur), "forwards": forwards, "seed": seed}


def plan():
    out = []
    for key, required in (("T1122_PLAN", True), ("T1122_OPT", False)):
        out += [(clip_of(t), required) for t in os.environ.get(key, "").split(",") if t and t != "-"]
    assert out and len({c["name"] for c, _ in out}) == len(out), "empty plan or a token twice"
    return out


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "label": LABEL, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _times():
    return json.loads(TIMES.read_text()) if TIMES.exists() else {}


def _set_time(key, value):
    times = _times()
    times[key] = round(float(value), 1)
    TIMES.write_text(json.dumps(times) + "\n")


def _plain(v):
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    return str(v)


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_"))}


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        if k in ("MemAvailable", "MemFree"):
            mem[k] = int(v.split()[0]) // 1024
    return {"load1": os.getloadavg()[0], "mem_available_mb": mem.get("MemAvailable"), "mem_free_mb": mem.get("MemFree")}


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


# ---- the load: main's own paths, nothing large written (as t1108) -----------------------------------------------------

loads = []
_orig_load_model = cache.load_model


def _load_model(tt_model, *, model_name, subfolder, parallel_config, mesh_shape, mesh_device, dtype="bf16", is_fsdp=False, get_torch_state_dict=None, create_cache=True):
    kw = dict(model_name=model_name, subfolder=subfolder, parallel_config=parallel_config, mesh_shape=mesh_shape, mesh_device=mesh_device,
              dtype=dtype, is_fsdp=is_fsdp, get_torch_state_dict=get_torch_state_dict, create_cache=create_cache)
    kind = next((k for k in ("transformer", "text_encoder") if subfolder.startswith(k)), None)
    if kind is None or tt_model.is_loaded() or get_torch_state_dict is None or not create_cache:
        return _orig_load_model(tt_model, **kw)  # a small leaf: main's own path
    cache_dir = cache.model_cache_dir(model_name=model_name, subfolder=subfolder, parallel_config=parallel_config, mesh_shape=mesh_shape,
                                      mesh_device=mesh_device, dtype=dtype, is_fsdp=is_fsdp, required=False)
    on_disk = cache_dir is not None and cache._cache_is_complete(cache_dir)
    if kind == "text_encoder" and not on_disk:
        raise RuntimeError(f"t1122e: no complete text encoder leaf at '{cache_dir}'; this job writes no large leaf")
    t0 = time.perf_counter()
    logger.info(f"T1122E load '{subfolder}': {'from its leaf' if on_disk else 'converted in memory, no leaf written'} ({_left():.0f} s left)")
    out = _orig_load_model(tt_model, **(kw if on_disk else kw | {"create_cache": False}))
    rec = {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": on_disk, "seconds": round(time.perf_counter() - t0, 1)}
    loads.append(rec)
    _append("setup.jsonl", rec)
    logger.info(f"T1122E load: {json.dumps(rec)}")
    return out


# ---- the clips --------------------------------------------------------------------------------------------------------


def _render(pipeline, c, req):
    name = c["name"]
    req.clear()
    req["seed"] = c["seed"]
    steps, marks = [], {}
    t = time.perf_counter()

    def on_event(ev):
        kind = type(ev).__name__
        now = time.perf_counter()
        if kind == "DenoiseStep":
            steps.append(now)
            _append("progress.jsonl", {"name": name, "step": len(steps), "sigma": float(ev.sigma), "t": round(now - t, 3)})
        elif hasattr(ev, "name"):
            marks.setdefault(ev.name, []).append(now)

    kwargs = {} if M["steps"] is None else {"num_inference_steps": M["steps"]}
    out = pipeline(CASES[c["case"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_frames=c["frames"], height=HEIGHT, width=WIDTH, **kwargs)
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    frames = np.ascontiguousarray(video)
    end = time.perf_counter()
    start = marks.get("denoise", [steps[0] if steps else end])[0]
    # the denoise section's start when main names it; else the forwards' own gaps (the first has no start mark: left out)
    step_s = [round(y - x, 3) for x, y in zip([start, *steps], steps)] if "denoise" in marks else [round(y - x, 3) for x, y in zip(steps, steps[1:])]
    rec = {
        "name": name, "token": c["token"], "case": c["case"], "kind": "text", "seconds": c["dur"], "seed": c["seed"], "forwards": len(steps),
        "mode": "e", "arm_env": {}, "load_env": {}, "variant": "e", "arm_sinks": None, "size": f"{WIDTH}x{HEIGHT}", "frames": c["frames"],
        "prompt_sha256": CASES[c["case"]]["sha256"][:12], "prompt_chars": CASES[c["case"]]["chars"], "weights": M["lora"],
        "pattern_ran": "d" * len(steps), "lowres_forwards": 0, "lowres_latent": None, "sol_schedule": "None", "sol_asked": "None",
        "noise_sha256": req.get("noise_sha256", []), "num_inference_steps": M["steps"], "adapter": M["lora"], "ring_matmul_lofi": None,
        "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3), "step_s": step_s, "step_s_from": "denoise section" if "denoise" in marks else "gaps between forwards",
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
        "sections": sorted(marks), "host": _host(), "tree": TREE, "pipeline": type(pipeline).__name__,
        "attention_log": [f"tt-metal main {TREE[:12]}: its pipeline has no Sol-Attn and no low-res first steps; every forward dense at full size"],
        "warnings": [] if len(steps) == M["forwards"] and len(req.get("noise_sha256", [])) == 1 else [f"{len(steps)} forwards, noise draws {req.get('noise_sha256')}"],
        "sampling_rate": int(out.sampling_rate), "fps": float(out.fps), "video_format": str(getattr(out, "video_format", None)),
    }
    frames.tofile(ROOT / f"{name}.yuv")
    rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
    rec["crc32"] = _crc(frames)
    wave = out.audio[0]
    wave = wave.detach().cpu().float().numpy() if hasattr(wave, "detach") else np.asarray(wave, dtype=np.float32)
    np.save(ROOT / f"{name}.aud.npy", wave)
    rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
    rec["save_s"] = round(time.perf_counter() - end, 2)
    _append("renders.jsonl", rec)
    tmp = ROOT / f"{name}.json.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **rec}, indent=1))
    os.replace(tmp, ROOT / f"{name}.json")  # the record marks the clip as kept
    logger.info(f"T1122E clip {name}: {rec['render_s']} s, forwards {rec['step_s']}, noise {rec['noise_sha256']}, warnings {rec['warnings'] or 'none'}")
    return end - t


def _run(mesh_device):
    clips = plan()
    todo = [(c, r) for c, r in clips if not (ROOT / f"{c['name']}.json").exists()]
    if not todo:
        return
    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
                  dit_fsdp=False, vae_output_type="yuv420", warmup=False)
    cache.load_model = _load_model
    t0 = time.perf_counter()
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(**common, lora_path=M["lora"], lora_strength=1.0, video_shift=M["video_shift"], audio_shift=M["audio_shift"])
    finally:
        cache.load_model = _orig_load_model
    setup = {"kind": "load", "load_s": round(time.perf_counter() - t0, 3), "loads": loads, "tree": TREE, "arm": M, "pipeline": type(pipeline).__name__,
             "dit_weight_mode": pipeline._dit_weight_mode(), **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
             "switches": _switches(), "host": _host()}
    _append("setup.jsonl", setup)
    logger.info(f"T1122E loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")

    req = {}
    draw0 = pm.draw_request_latents

    def draw(*args, **kw):
        out = draw0(*args, **kw)
        if "seed" in req:  # the same checksum drive_t1122.py records: the first 16 hex of the sha256 of the float32 rows
            try:
                req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                           "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})
            except Exception as e:  # noqa: BLE001 - the clip matters more than the checksum
                req["noise_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    pm.draw_request_latents = draw
    rendered = 0
    try:
        for c, required in todo:
            # the first clip of a process compiles or loads every program (what it compiles stays for the next job): it starts
            # with whatever time is left; a later clip only when it fits. Warm clips on main (t1108): 23.6 s at 8 forwards and
            # 16.8 s at 4, 10 s clips.
            warm = _times().get(f"clip_s_{c['dur']}", (10.0 + 2.25 * M["forwards"]) * c["dur"] / 10) + 20
            need = 40.0 if rendered == 0 else warm
            if _left() < need:
                if required:
                    raise OutOfTime(f"{c['name']}: {_left():.0f} s left, the clip needs about {need:.0f} s")
                logger.info(f"T1122E optional {c['name']} left out: {_left():.0f} s left, needs about {need:.0f} s")
                continue
            clip_s = _render(pipeline, c, req)
            rendered += 1
            _set_time(f"clip_s_{c['dur']}" if rendered > 1 else "first_clip_s", clip_s)
    finally:
        pm.draw_request_latents = draw0


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1122e(mesh_device):
    if COLLECT:
        logger.info(f"T1122E collect: {LABEL}, {[c['name'] for c, _ in plan()]}")
        return
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1122E stopped: {type(e).__name__}: {e}")
    missing = [c["name"] for c, required in plan() if required and not (ROOT / f"{c['name']}.json").exists()]
    if not missing:
        (ROOT / "done").write_text("0\n")
    logger.info(f"T1122E end: required clips missing {missing or 'none'}")
