# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_flash1642.py: task #1642 (task #1445's drive_flash1445.py with the 362-frame clip added), arm A: HyperFlow Flash as its author's branch runs it.

The python files of pshah/hyperflow-flash (4bf18ea1f153) laid over task #1419's built tt-metal main tree
(runa1642.sh). The branch's own MiniMaxH3FlashPipeline at its own 4x8 defaults (task t2va, dit_fsdp=False, yuv420),
weights from MINIMAX_H3_FLASH_PATH (fl2va_bf16, safetensors only). One difference from the author's test, named in
setup.jsonl: warmup=False (the constructor's warm-up walk does not fit a 570 s job); instead each kind of request
(scene, mode, frame count) gets a warm-up clip, plan token with a leading w, before its row clips in every process.
Plan tokens (T1205_PLAN): [w](ex4|mo)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45); e = start + last picture,
a = start picture only, t = text alone (the tracking shot, scene mo); f = forwards on the branch's own grid
(num_inference_steps = forwards + 1). Sound always. 1344x768.
From tt-project/t1419/drive_main1419.py: the load wrapper (a transformer with no converted leaf is converted in
memory and then written to its leaf, one tensor at a time, the next job goes on from the files there), the start-noise
record, the event log, the kept final latent rows. Kept per row clip: frames/<clip>.yuv (lossless yuv420p),
frames/<clip>.audio.npy, <clip>.rows.npy, <clip>.mp4 by the tree's exporter and <clip>.json (written last); a warm-up
clip keeps its mp4 and json only. Never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import faulthandler
import signal
import sys
import threading
import time
import _thread
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SIGMA_GRIDS, MiniMaxH3FlashPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1205_ROOT"])
PROF = None
if os.environ.get("T1675_PROF"):
    import importlib.util

    _ps = importlib.util.spec_from_file_location("prof1675", os.environ["T1675_PROF"])
    PROF = importlib.util.module_from_spec(_ps)
    _ps.loader.exec_module(PROF)
    PROF.install()
PROF_STOP = os.environ.get("T1675_PROF_STOP", "audio")
PROF_CLOSE = float(os.environ.get("T1675_PROF_CLOSE", "190"))
DEADLINE = float(os.environ["T1205_DEADLINE"])
MODEL = os.environ["T1205_LABEL"]
JOB = os.environ.get("T1205_JOB", "")
FLASH = os.environ["MINIMAX_H3_FLASH_PATH"]  # the folder that holds fl2va_bf16/
FRAME = os.environ["T1205_FRAME"]
END = os.environ.get("T1205_END", "")
PLAN = [x for x in os.environ.get("T1205_PLAN", "e").split(",") if x]
CASES = json.loads(Path(os.environ["T1205_CASES"]).read_text())
FRAMES = 243  # each clip sets REQUEST["num_frames"] from its plan token
REQUEST = dict(num_frames=FRAMES, height=768, width=1344)
SEEDS = (44,)
TIMES = ROOT / "times.json"
ATTRS = (
    "task",
    "video_shift",
    "audio_shift",
    "coresident",
    "vae_residency_mode",
    "trace_denoise",
    "bucket_denoise",
    "dynamic_length",
    "encoder_dynamic_length",
    "agmm_mode",
    "trace_audio",
    "bucket_ladder",
    "vae_output_type",
    "dit_fsdp",
    "max_sequence_length",
    "transformer_subfolder",
    "lora_strength",
)


TOKEN = re.compile(r"(w)?(ex4|mo)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45)(?:-r[2-9])?")  # t1672: -rN, the clip once more


def _plan():
    """One dict per plan token, e.g. ex4s-n243-f6-e-s44 or the warm-up clip wex4s-n243-f6-e-s44."""
    todo = []
    for tok in PLAN:
        m = TOKEN.fullmatch(tok)
        assert m, f"unknown clip {tok}"
        c = dict(warm=bool(m.group(1)), scene=m.group(2), frames=int(m.group(3)), forwards=int(m.group(4)), mode=m.group(5), seed=int(m.group(6)), name=f"{MODEL}-{tok}")
        assert c["forwards"] in FLASH_SIGMA_GRIDS, f"{tok}: no grid of {c['forwards']} forwards"
        assert c["scene"] == "ex4" or c["mode"] == "t", f"{tok}: the tracking shot is text alone"  # t1672: the hedgehog from text alone too
        todo.append(c)
    return todo


class OutOfTime(Exception):
    pass


# t1672, the stop path of commit 610bb9728a6a for this driver: the job body writes the stop file (T1205_STOP_FILE); a
# watcher thread then has the main thread take SIGTERM's handler, which raises KeyboardInterrupt there; test_t1205 catches
# it and the mesh_device fixture closes the device. Asked again every 2 s while the test body still runs. SIGUSR1 dumps
# every thread's stack to the log.
STOP_FILE = Path(os.environ.get("T1205_STOP_FILE") or (ROOT / "stop-request"))
_STOP = {"armed": True, "why": None}


def _term(signum, frame):
    global DEADLINE
    DEADLINE = 0.0
    if _STOP["why"] is None:
        _STOP["why"] = f"signal {signum}"
    if _STOP["armed"]:
        raise KeyboardInterrupt(_STOP["why"])


def _watch_stop_file():
    while True:
        if _STOP["armed"] and STOP_FILE.exists():
            if _STOP["why"] is None:
                _STOP["why"] = "stop file: " + STOP_FILE.read_text().strip()[:200]
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:  # Python < 3.10: only SIGINT can be simulated
                _thread.interrupt_main()
            time.sleep(2.0)
        time.sleep(0.1)




def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "model": MODEL, **rec}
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


# ---- the load: main's own paths, nothing large written ------------------------------------------------------------

loads = []
_orig_load_model = cache.load_model


def _load_model(tt_model, *, model_name, subfolder, parallel_config, mesh_shape, mesh_device, dtype="bf16", is_fsdp=False, get_torch_state_dict=None, create_cache=True):
    kw = dict(
        model_name=model_name,
        subfolder=subfolder,
        parallel_config=parallel_config,
        mesh_shape=mesh_shape,
        mesh_device=mesh_device,
        dtype=dtype,
        is_fsdp=is_fsdp,
        get_torch_state_dict=get_torch_state_dict,
        create_cache=create_cache,
    )
    kind = next((k for k in ("transformer", "text_encoder") if subfolder.startswith(k)), None)
    if kind is None or tt_model.is_loaded() or get_torch_state_dict is None or not create_cache:
        return _orig_load_model(tt_model, **kw)  # a small leaf: main's own path
    cache_dir = cache.model_cache_dir(
        model_name=model_name, subfolder=subfolder, parallel_config=parallel_config, mesh_shape=mesh_shape, mesh_device=mesh_device, dtype=dtype, is_fsdp=is_fsdp, required=False
    )
    on_disk = cache_dir is not None and cache._cache_is_complete(cache_dir)
    if kind == "text_encoder" and not on_disk:
        raise RuntimeError(f"T1205 main: no complete text encoder leaf at '{cache_dir}'; this job writes no large leaf")
    t0 = time.perf_counter()
    leaf = not on_disk and kind == "transformer" and cache_dir is not None and os.environ.get("T1419_LEAF", "1") != "0"
    logger.info(f"T1205 main load '{subfolder}': {'from its leaf' if on_disk else 'converted in memory, ' + ('its leaf written after' if leaf else 'no leaf written')} ({_left():.0f} s left)")
    out = _orig_load_model(tt_model, **(kw if on_disk else kw | {"create_cache": False}))
    rec = {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": on_disk, "seconds": round(time.perf_counter() - t0, 1)}
    if leaf:
        rec["leaf"] = _save_leaf(tt_model, cache_dir)
    loads.append(rec)
    _append("prep.jsonl", rec)
    logger.info(f"T1205 main load: {json.dumps(rec)}")
    if leaf and rec["leaf"].get("missing"):
        raise OutOfTime(f"leaf of '{subfolder}': {rec['leaf']['missing']} of {rec['leaf']['tensors']} tensors still to write; the next job goes on from the files there")
    return out


def _leaf_items(module, prefix=""):
    # the walk of Module.save (layers/module.py): the children first, then the module's own parameters
    for name, child in module.named_children():
        yield from _leaf_items(child, f"{prefix}{name}.")
    for name, parameter in module.named_parameters():
        yield f"{prefix}{name}.tensorbin", parameter


def _leaf_modules(module):
    yield module
    for _, child in module.named_children():
        yield from _leaf_modules(child)


def _save_leaf(tt_model, cache_dir):
    """Task #1419: write the transformer this job converted to its leaf, so the next job loads it in about 100 s and
    not 380 s (jobs 458 and 460 rendered nothing: the conversion left no time). The files are the ones
    `tt_model.save(cache_dir)` writes, one tensor at a time under a temp name and then renamed, until 5 s before the
    deadline: a job that runs out leaves whole files only and the next job writes the rest. The leaf is marked complete
    only once every tensor is there. The tree's own weights and conversion: nothing of ltx-rt is read."""
    from models.tt_dit.layers.module import Module

    t0 = time.perf_counter()
    odd = sorted({type(m).__name__ for m in _leaf_modules(tt_model) if type(m).save is not Module.save})
    if odd:  # a module with its own save: its files are not ours to name
        logger.warning(f"T1419 leaf: not written, {odd} save their own way")
        return {"written": 0, "skipped": "own save: " + ",".join(odd)}
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    for stale in d.glob(".part-*"):
        stale.unlink()
    items = list(_leaf_items(tt_model))
    wrote = had = size = missing = 0
    for i, (fname, parameter) in enumerate(items):
        if (d / fname).is_file():
            had += 1
            continue
        if _left() < 5:
            missing = sum(1 for f, _ in items[i:] if not (d / f).is_file())
            break
        tmp = d / f".part-{fname}"
        parameter.save(tmp)
        size += tmp.stat().st_size
        os.replace(tmp, d / fname)
        wrote += 1
    if not missing:
        cache._mark_cache_complete(d)
    rec = {"tensors": len(items), "there": had, "written": wrote, "missing": missing, "gb": round(size / 1e9, 2), "seconds": round(time.perf_counter() - t0, 1), "complete": not missing}
    logger.info(f"T1419 leaf '{d}': {json.dumps(rec)} ({_left():.0f} s left)")
    return rec


# ---- the clips ---------------------------------------------------------------------------------------------------


def _save_noise(seed, out, kw, kind):
    """The request's start noise: what `draw_request_latents` returned for torch.Generator().manual_seed(seed); the
    rows themselves once per seed."""
    folder = ROOT / "noise"
    folder.mkdir(exist_ok=True)
    meta = {"model": MODEL, "seed": seed, "generator": "torch.Generator().manual_seed(seed)", "request": dict(REQUEST), "tree": os.environ.get("T1205_SHA")}
    meta["draw_kwargs"] = {k: _plain(v) for k, v in kw.items() if isinstance(v, (int, float, str, tuple, list))}
    sums = {}
    for part, rows in (("video", out[1]), ("audio", out[2])):
        a = np.ascontiguousarray(rows.float().numpy())
        sums[part] = hashlib.sha256(a.tobytes()).hexdigest()
        meta[part] = {"file": f"{MODEL}-{kind}-n{REQUEST['num_frames']}-s{seed}-{part}.npy", "shape": list(a.shape), "dtype": str(a.dtype), "sha256_of_bytes": sums[part]}
        path = folder / meta[part]["file"]
        if not path.exists():
            np.save(str(path) + ".tmp.npy", a)
            os.replace(str(path) + ".tmp.npy", path)
    (folder / f"{MODEL}-{kind}-n{REQUEST['num_frames']}-s{seed}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return sums


def _render(pipeline, c, req, image, first, last):
    seed, name, mode, scene, forwards = c["seed"], c["name"], c["mode"], c["scene"], c["forwards"]
    req.clear()
    req["seed"] = seed
    req["kind"] = f"{scene}{mode}"
    steps, marks = [], {}
    t = time.perf_counter()

    def on_event(ev):
        kind = type(ev).__name__
        now = round(time.perf_counter() - t, 3)
        rec = {"clip": name, "kind": kind, "t": now}
        if kind == "DenoiseStep":
            rec.update(step=ev.step, total=ev.total, sigma=float(ev.sigma))
            steps.append({"step": ev.step, "total": ev.total, "sigma": float(ev.sigma), "t": now})
        elif hasattr(ev, "name"):
            rec["name"] = ev.name
            marks[f"{ev.name}:{'start' if kind == 'SectionStart' else 'end'}"] = now
        if PROF:
            PROF.mark(name, rec)
        with open(ROOT / "progress.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if PROF and kind == "SectionStart" and rec.get("name") == PROF_STOP:
            raise PROF.Stop

    pics = {} if mode == "t" else {"image": image} if mode == "a" else {"image": image, "last_image": last}
    out = pipeline(CASES[scene]["video_prompt"], seed=seed, on_event=on_event, num_inference_steps=forwards + 1, **pics, **REQUEST)
    call_s = time.perf_counter() - t
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    video = np.ascontiguousarray(video)
    wave = out.audio[0]
    rec = {
        "clip": name,
        "case": scene,
        "mode": {"t": "text alone", "a": "start frame only (image=)", "e": "start + last frame (image=, last_image=)"}[mode],
        "end_picture": END if mode == "e" else None,
        "decode_geometry": req.get("decode_geometry"),
        "seed": seed,
        "forwards": forwards,
        "steps_passed": forwards + 1,
        "grid": _plain(FLASH_SIGMA_GRIDS[forwards]),
        "events_denoise": len(steps),
        "sigmas": [s["sigma"] for s in steps],
        "step_t": [s["t"] for s in steps],
        "marks": marks,
        "noise_sha256": req.get("noise_sha256") or {},
        "noise_error": req.get("noise_error"),
        "request": dict(REQUEST),
        "start_picture": FRAME if mode != "t" else None,
        "first_clip_of_process": first,
        "first_of_kind_in_process": c["first_of_kind"],
        "first_of_grid_in_process": c["first_of_grid"],
        "warm_up_clip": c["warm"],
        "call_s": round(call_s, 3),
        "fps": out.fps,
        "sampling_rate": out.sampling_rate,
        "video_format": out.video_format,
        "frames_shape": list(video.shape),
        "frames_dtype": str(video.dtype),
        "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
        "host": _host(),
    }
    (ROOT / "frames").mkdir(exist_ok=True)
    if not c["warm"]:  # a warm-up clip is no row: its lossless frames are not kept
        video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
        os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
    w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
    np.save(ROOT / "frames" / f"{name}.audio.tmp.npy", w)
    os.replace(ROOT / "frames" / f"{name}.audio.tmp.npy", ROOT / "frames" / f"{name}.audio.npy")
    rec["audio_shape"] = list(w.shape)
    if req.get("rows") is not None and not c["warm"]:
        rows = req.pop("rows")
        np.save(ROOT / f"{name}.rows.tmp.npy", rows)
        os.replace(ROOT / f"{name}.rows.tmp.npy", ROOT / f"{name}.rows.npy")
        rec["latent_sha256"], rec["latent_shape"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16], list(rows.shape)
    t1 = time.perf_counter()
    export_video_audio_yuv(video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps, audio=Audio(waveform=wave, sampling_rate=out.sampling_rate))
    rec["export_s"] = round(time.perf_counter() - t1, 3)
    _append("results.jsonl", rec)
    os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
    (ROOT / f"{name}.json").write_text(json.dumps({"job": JOB, "tree": os.environ.get("T1205_SHA"), **rec}, indent=1) + "\n")
    logger.info(f"T1205 main clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    return time.perf_counter() - t


def _run(mesh_device):
    todo = _plan()
    if all((ROOT / f"{c['name']}.mp4").exists() for c in todo if not c["warm"]):
        (ROOT / "done").write_text("all clips exist\n")
        return
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    cache.load_model = _load_model  # stays for the whole run: residency may load a module at its first use
    t0 = time.perf_counter()
    pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH)
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "loads": loads,
        "tree": os.environ.get("T1205_SHA"),
        "flash_path": FLASH,
        "flash": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ("flash_subfolder", "flash_dir", "flash_layout", "_flash_digest")},
        "grids": {str(k): _plain(v) for k, v in FLASH_SIGMA_GRIDS.items()},
        "differs_from_the_authors_test": "warmup=False; warm-up clips rendered by the driver instead",
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": pipeline._dit_weight_mode(),
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "switches": _switches(),
        "host": _host(),
    }
    _append("setup.jsonl", setup)
    logger.info(f"T1205 main loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")

    image = Image.open(FRAME).convert("RGB")  # as the ltx-rt driver hands it over
    assert image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"
    req = {}
    draw0 = pm.draw_request_latents

    def draw(*args, **kw):
        out = draw0(*args, **kw)
        if "seed" in req and "noise_sha256" not in req:  # the request's own draw is the first one
            try:
                req["noise_sha256"] = _save_noise(req["seed"], out, kw, req["kind"])
            except Exception as e:  # noqa: BLE001 - the clip matters more than the copy
                req["noise_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    last = None
    if any(c["mode"] == "e" for c in todo):
        last = Image.open(END).convert("RGB")
        assert last.size == (REQUEST["width"], REQUEST["height"]), f"{END}: {last.size}"
    decode0 = pipeline._decode_video
    held = {}

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["args"] = (vae_, int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows))
        req["decode_geometry"] = list(held["args"][1:])
        req["rows"] = rows.detach().cpu().float().numpy().copy()
        if PROF:
            raise PROF.Stop
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pipeline._decode_video = decode
    pm.draw_request_latents = draw
    rendered = 0
    seen, grids = set(), set()
    try:
        for i, c in enumerate(todo):
            name, frames, kind = c["name"], c["frames"], (c["scene"], c["mode"], c["frames"])
            if c["warm"]:
                # rendered again in every process, before the first row clip of its kind that is still to make
                later = [x for x in todo[i + 1 :] if not x["warm"] and (x["scene"], x["mode"], x["frames"]) == kind]
                if kind in seen or all((ROOT / f"{x['name']}.mp4").exists() for x in later):
                    continue
            elif (ROOT / f"{name}.mp4").exists():
                continue
            REQUEST["num_frames"] = frames
            key = f"clip_s_n{frames}_f{c['forwards']}_{c['mode']}"
            # the first clip of a process compiles or loads every program: it starts with whatever time is left
            need = 40.0 if rendered == 0 else 45.0 if kind not in seen else _times().get(key, 60.0 if frames == 362 else 28.0 if frames == 243 else 18.0) + 15
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            c["first_of_kind"], c["first_of_grid"] = kind not in seen, c["forwards"] not in grids
            if PROF and rendered and _left() < PROF_CLOSE + 25:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the profiler's close needs {PROF_CLOSE:.0f} s")
            watch = None
            if PROF:
                watch = threading.Timer(
                    max(1.0, _left() - PROF_CLOSE),
                    lambda: signal.pthread_kill(threading.main_thread().ident, signal.SIGTERM),
                )
                watch.daemon = True
                watch.start()
            try:
                clip_s = _render(pipeline, c, req, image, rendered == 0, last)
                ended = "whole clip"
            except BaseException as e:
                if not PROF:
                    raise
                clip_s, ended = None, type(e).__name__
                if not isinstance(e, PROF.Stop):
                    PROF.dump(ROOT / f"prof.{os.environ.get('T1205_JOB', 'x')}.c{rendered + 1}.json", clip=name, n=rendered + 1, ended=ended)
                    raise
            finally:
                if watch is not None:
                    watch.cancel()
            if PROF:
                kept = PROF.dump(ROOT / f"prof.{os.environ.get('T1205_JOB', 'x')}.c{rendered + 1}.json", clip=name, n=rendered + 1, ended=ended)
                logger.info(f"T1675 prof: {name} ended with {ended}, {kept} records, op id {PROF.ops()}, {_left():.0f} s left")
            rendered += 1
            if clip_s is not None and not (c["warm"] or c["first_of_kind"]):
                _set_time(key, clip_s)
            seen.add(kind)
            grids.add(c["forwards"])
    finally:
        pm.draw_request_latents = draw0
        pipeline._decode_video = decode0
        cache.load_model = _orig_load_model
    (ROOT / "done").write_text("all clips exist\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    for _s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(_s, _term)
    faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
    threading.Thread(target=_watch_stop_file, name="t1205-stop-file", daemon=True).start()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        _STOP["armed"] = False
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1205 main stopped: {type(e).__name__}: {e}")
