"""Task #1140, arm e: tt-metal main renders Sulphur 3 at full steps from the same seeds as drive_t1140.py's legs on ltx-rt.

Main has no loader for a ComfyUI single file, so it loads Sulphur 3 as a regular H3 folder (hybrid1140.py: every tensor
s3.safetensors publishes, in base H3's shard layout; the time embedder and the AdaLN linears, which the file ships pruned to
a curve table, from base H3, checked equal to the table within the limit in the folder's SOURCE.json). Main's own pipeline at
main's 4x8 defaults (MiniMaxH3Pipeline, task t2va, eager, every forward dense, main's shifts 12/3), num_inference_steps 50
(49 forwards). The transformer has no leaf at first: the first job converts it and writes it as a leaf of our own (the cache
folder is this task's, run1140e.sh), and a clip starts only when it fits the time left. Plan tokens
<alley|ex4s|c4>-<seconds>-f<forwards>-e-s<seed>; ex4s sends the start frame (image=) with case ex4's video prompt. A clip is
kept when <name>.json exists (written last), in drive_t1140.py's record format, so post1140.py exports it. Copied into the
main worktree for one broker job, removed after; never on a code branch. From tt-project/t1122/drive_t1122e.py.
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
from PIL import Image

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T1140_ROOT"])
DEADLINE = float(os.environ["T1140_DEADLINE"])
LABEL = os.environ["T1140_LABEL"]  # s3h.e
MODEL = LABEL.split(".")[0]
JOB = os.environ.get("T1140_JOB", "")
TREE = os.environ.get("T1140_SHA", "")
COLLECT = os.environ.get("T1140_COLLECT") == "1"
# steps: what the driver passes as num_inference_steps (50 runs 49 forwards on main, as on ltx-rt)
ARMS = {
    "s3h": dict(name="Sulphur 3 as a regular H3 folder", weights="/home/smarton/models/sulphur-3/h3-layout", forwards=49, steps=50),
}
M = ARMS[MODEL]
WIDTH, HEIGHT = 1344, 768
CASES = json.loads(Path(os.environ.get("T1140_CASES", "/home/smarton/fasth3/data/t1140/cases.json")).read_text())
FRAME = os.environ.get("T1140_FRAME", "/home/smarton/fasth3/data/t1140/frames/ex4-first.png")
FIRST = 235.0  # a process's first 49-forward clip: 49 x 2.25 s x 1.3, + 10 s, + 60 s of first-clip compiles, + 20 s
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
    m = re.fullmatch(r"(alley|ex4s|c4)-(6|10)-f(\d+)-e-s(\d+)", token)
    assert m, f"plan token {token!r}: arm e only"
    case, dur, forwards, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    assert forwards == M["forwards"], f"token {token}: {LABEL} runs {M['forwards']} forwards"
    return {"name": f"{MODEL}-{token}", "token": token, "case": case, "prompt": "ex4" if case == "ex4s" else case, "image": case == "ex4s", "dur": dur, "frames": frames_of(dur),
            "forwards": forwards, "seed": seed}


def plan():
    out = []
    for key, required in (("T1140_PLAN", True), ("T1140_OPT", False)):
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
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "label": LABEL, "commit": TREE, **rec}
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


# ---- the load: main's own paths; the one large leaf written is our own transformer's -----------------------------------------------------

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
        raise RuntimeError(f"t1140e: no complete text encoder leaf at '{cache_dir}'; this job writes no large leaf")
    if not on_disk:  # the transformer of Sulphur 3's folder: converted once and written as a leaf of our own
        own = os.path.realpath(os.environ["TT_DIT_CACHE_DIR"])
        assert own.startswith("/home/smarton/fasth3/data/t1140/") and cache_dir is not None and os.path.realpath(cache_dir).startswith(own + os.sep), cache_dir
    t0 = time.perf_counter()
    logger.info(f"T1140E load '{subfolder}': {'from its leaf' if on_disk else 'converted and written as our own leaf'} ({_left():.0f} s left)")
    out = _orig_load_model(tt_model, **kw)
    rec = {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": on_disk, "wrote_leaf": not on_disk, "seconds": round(time.perf_counter() - t0, 1)}
    loads.append(rec)
    _append("setup.jsonl", rec)
    logger.info(f"T1140E load: {json.dumps(rec)}")
    return out


# ---- the clips --------------------------------------------------------------------------------------------------------


def _render(pipeline, c, req):
    name = c["name"]
    req.clear()
    req["seed"] = c["seed"]
    steps, sigmas, marks = [], [], {}
    t = time.perf_counter()

    def on_event(ev):
        kind = type(ev).__name__
        now = time.perf_counter()
        if kind == "DenoiseStep":
            steps.append(now)
            sigmas.append(round(float(ev.sigma), 5))
            _append("progress.jsonl", {"name": name, "step": len(steps), "sigma": float(ev.sigma), "t": round(now - t, 3)})
        elif hasattr(ev, "name"):
            marks.setdefault(ev.name, []).append(now)

    kwargs = {"num_inference_steps": M["steps"]}
    if c["image"]:
        kwargs["image"] = Image.open(FRAME).convert("RGB")
    out = pipeline(CASES[c["prompt"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_frames=c["frames"], height=HEIGHT, width=WIDTH, **kwargs)
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    frames = np.ascontiguousarray(video)
    end = time.perf_counter()
    start = marks.get("denoise", [steps[0] if steps else end])[0]
    # the denoise section's start when main names it; else the forwards' own gaps (the first has no start mark: left out)
    step_s = [round(y - x, 3) for x, y in zip([start, *steps], steps)] if "denoise" in marks else [round(y - x, 3) for x, y in zip(steps, steps[1:])]
    rec = {
        "name": name, "token": c["token"], "case": c["case"], "kind": "start frame" if c["image"] else "text", "seconds": c["dur"], "seed": c["seed"], "forwards": len(steps),
        "mode": "e", "arm_env": {}, "load_env": {}, "variant": "e", "arm_sinks": None, "size": f"{WIDTH}x{HEIGHT}", "frames": c["frames"],
        "frame_files": {"image": FRAME} if c["image"] else {}, "video_shift": float(pipeline.video_shift), "audio_shift": float(pipeline.audio_shift),
        "video_sigmas": sigmas, "prompt_sha256": CASES[c["prompt"]]["sha256"][:12], "prompt_chars": CASES[c["prompt"]]["chars"], "weights": M["weights"],
        "pattern_ran": "d" * len(steps), "lowres_forwards": 0, "lowres_latent": None, "sol_schedule": "None", "sol_asked": "None",
        "noise_sha256": req.get("noise_sha256", []), "num_inference_steps": M["steps"], "adapter": None, "ring_matmul_lofi": None,
        "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3), "step_s": step_s, "step_s_from": "denoise section" if "denoise" in marks else "gaps between forwards",
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
        "sections": sorted(marks), "host": _host(), "tree": TREE, "pipeline": type(pipeline).__name__,
        "attention_log": [f"tt-metal main {TREE[:12]}: its pipeline has no Sol-Attn and no low-res first steps; every forward dense at full size",
                          "video_sigmas: the sigma of each forward's step event; shifts read from the pipeline (main's defaults, none passed)"],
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
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, "commit": TREE, **rec}, indent=1))
    os.replace(tmp, ROOT / f"{name}.json")  # the record marks the clip as kept
    logger.info(f"T1140E clip {name}: {rec['render_s']} s, forwards {rec['step_s']}, noise {rec['noise_sha256']}, warnings {rec['warnings'] or 'none'}")
    return end - t


def _run(mesh_device):
    clips = plan()
    todo = [(c, r) for c, r in clips if not (ROOT / f"{c['name']}.json").exists()]
    # the hedgehog on seed 44 goes first wherever the plan names it: the cut check (spec update s3-cut-seeds) waits for it
    todo.sort(key=lambda cr: cr[0]["token"] != "ex4s-10-f49-e-s44")
    if not todo:
        return
    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
                  dit_fsdp=False, vae_output_type="yuv420", warmup=False)
    assert os.environ.get("MINIMAX_H3_MODEL_PATH") == M["weights"], os.environ.get("MINIMAX_H3_MODEL_PATH")
    source = json.loads(Path(M["weights"], "SOURCE.json").read_text())
    cache.load_model = _load_model
    t0 = time.perf_counter()
    try:
        pipeline = pm.MiniMaxH3Pipeline.create_pipeline(**common)
    finally:
        cache.load_model = _orig_load_model
    setup = {"kind": "load", "load_s": round(time.perf_counter() - t0, 3), "loads": loads, "tree": TREE, "arm": M, "pipeline": type(pipeline).__name__,
             "dit_weight_mode": getattr(pipeline, "_dit_weight_mode", lambda: None)(),
             "weights_source": {k: source.get(k) for k in ("s3", "s3_bytes", "from_s3", "adaln_worst_rel_err", "adaln_worst_grid_point", "total_bytes", "index_sha256")},
             **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
             "switches": _switches(), "host": _host()}
    _append("setup.jsonl", setup)
    logger.info(f"T1140E loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")

    req = {}
    draw0 = pm.draw_request_latents

    def draw(*args, **kw):
        out = draw0(*args, **kw)
        if "seed" in req:  # the same checksum drive_t1140.py records: the first 16 hex of the sha256 of the float32 rows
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
            # a clip starts only when it fits: a 49-forward clip cut by the clock is device time lost. The first clip of a process
            # also compiles or loads every program (FIRST); main's forward at 10 s takes about 2.25 s (t1108, t1122).
            warm = _times().get(f"clip_s_{c['dur']}", (10.0 + 2.25 * M["forwards"]) * c["dur"] / 10) + 20
            need = FIRST * c["dur"] / 10 if rendered == 0 else warm
            if _left() < need:
                if required:
                    raise OutOfTime(f"{c['name']}: {_left():.0f} s left, the clip needs about {need:.0f} s")
                logger.info(f"T1140E optional {c['name']} left out: {_left():.0f} s left, needs about {need:.0f} s")
                continue
            clip_s = _render(pipeline, c, req)
            rendered += 1
            _set_time(f"clip_s_{c['dur']}" if rendered > 1 else "first_clip_s", clip_s)
    finally:
        pm.draw_request_latents = draw0


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1140e(mesh_device):
    if COLLECT:
        logger.info(f"T1140E collect: {LABEL}, {[c['name'] for c, _ in plan()]}")
        return
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1140E stopped: {type(e).__name__}: {e}")
    missing = [c["name"] for c, required in plan() if required and not (ROOT / f"{c['name']}.json").exists()]
    if not missing:
        (ROOT / "done").write_text("0\n")
    logger.info(f"T1140E end: required clips missing {missing or 'none'}")
