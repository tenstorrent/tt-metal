# READY1205
"""t1936 on the f302 lane (om-f3-gbh02, /mnt/sulphur/fasth3): the ErosMax fast arms of tt-project/t1936/box/drive1936.py
as a driver the lane's job body (t1599/job1599.sh) can run: T1599_DRIVER=drive_flash1936.py in the tasks/ file.

The stop path, the resumable leaf writer and the load guard are copied unchanged from tt-project/t1598/drive_flash1598.py
(the lane's rules: a stop ends in the fixture's device close, never in a kill; an arm job converts and writes nothing
large). The arms, their keys, the two wraps and the clip call are copied from drive1936.py.

Plan tokens (T1205_PLAN, joined by commas, done in this order in one process, each skipped once its marker exists):
  build      the load alone, with T1588_BUILD=1 in the job's keys: our own ErosMax leaf is converted and written to the
             lane's cache (resumable; a cut job is sent again). Marker: built.
  warm       base of the first seed once, nothing saved: the kernels and traces of the two passes compile into the
             lane's kernel cache. Marker: warm-done (with its seconds).
  <arm>      an arm of ARMS; all arm tokens of the plan run seed by seed (base first when it is in the plan), each clip
             from the seed's own noise. After a clip its raw frames stay in the lane (frames-<arm>-s<seed>.npy) and
             post1936.py (nice 19, at most two at once) writes the files that go home: <arm>-s<seed>-u00.mp4, -k25.mp4
             and -rawwin.mp4. Marker: done-<arm>-s<seed>.json; post-<arm>-s<seed>.ok once the files exist.
A job that ends before its plan is whole writes `stopped` and is sent again; `done` is written when every token's
marker and every clip's files exist. On a resend the base clip of the first seed is rendered once more, unsaved, and
its hash is set beside the saved one (does a clip repeat bit for bit across processes on this box).
"""
import hashlib
import json
import os
import signal
import subprocess
import time
from glob import glob
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.test import ring_params

ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
MODEL = "erosmax-fast-f302"
JOB = os.environ.get("T1205_JOB", "")
PLAN = [x for x in os.environ.get("T1205_PLAN", "").split(",") if x]
IN = Path(os.environ["T1936_IN"])
SEEDS = [int(s) for s in os.environ.get("T1936_SEEDS", "42,43,44").split(",")]
FRAMES, H, W = int(os.environ.get("T1940_FRAMES", "243")), 768, 1344
CLIP_S = 75.0  # no clip starts with less than this to the deadline
POSTS = 2  # post1936.py processes at once

K = "MINIMAX_H3_"
X = "T1936_X_"  # the driver's own keys, read by the two wraps below
COMMON = {K + "PROMPT_KEYFRAMES": "1", K + "LOWRES_SCALE": "2/3", K + "LOWRES_UPSCALE": "learned"}
BASE = {K + "SAMPLER": "euler", K + "LOWRES_STEPS": "3", K + "REFINE_STEPS": "1"}
# arm: (num_inference_steps, per-request keys). A key an arm does not name is removed before its clip.
ARMS = {
    "base": (4, BASE),
    "samp-euler-lcm": (4, {**BASE, X + "REFINE_SAMPLER": "lcm"}),
    "samp-lcm-euler": (4, {**BASE, K + "SAMPLER": "lcm", X + "REFINE_SAMPLER": "euler"}),
    "samp-lcm": (4, {**BASE, K + "SAMPLER": "lcm"}),
    "noise-lo": (4, {**BASE, K + "REFINE_DENOISE": "0.2"}),
    "noise-hi": (4, {**BASE, K + "REFINE_DENOISE": "0.4"}),
    "upscale-plain": (4, {**BASE, K + "LOWRES_UPSCALE": "trilinear"}),
    "refine3": (4, {**BASE, K + "REFINE_STEPS": "3"}),
    "noise-held": (4, {**BASE, X + "NOISE_HELD": "1"}),
    "full": (9, {K + "SAMPLER": "lcm", K + "LOWRES_STEPS": "8", K + "REFINE_STEPS": "3"}),
}
ARM_KEYS = sorted({k for _, env in ARMS.values() for k in env} | set(COMMON))
KEEP = (
    "low-res first stage",
    "learned latent upscale",
    "refine pass",
    "T1936 ",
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
)



class OutOfTime(Exception):
    pass


# Stop path (t1598, after job 526 on f202: a SIGTERM that never reached this handler, then a SIGKILL with the
# device open). A stop must end in the device close of the fixture's teardown, never in a kill:
# - the handlers are set at import and only record until the test body arms them, so a stop that lands while the
#   fixture opens the device is kept and the open is not torn;
# - the first stop also collapses the deadline, so every deadline checkpoint stops as well;
# - outside the test body a signal raises nothing, so the close itself is never interrupted;
# - the job body's stop file is read by a thread and handed to the main thread without a kernel signal (the route
#   that does not depend on what the launcher or a library did to the signal table);
# - SIGUSR1 dumps every thread's stack to the log (the job body asks for it when a stop is not taken).
import _thread  # noqa: E402
import faulthandler  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

_STOP = {"why": None, "armed": False, "raised": 0.0, "at": []}
STOP_FILE = Path(os.environ.get("T1205_STOP_FILE") or (ROOT / "stop-request"))
RETRY_S = 0.5  # a stop that did not reach the test body is raised again after this long (job 464: 3 s lost 9 s)


def _term(signum, frame):
    global DEADLINE
    now = time.time()
    if _STOP["why"] is None:
        _STOP["why"] = f"signal {signum}"
        DEADLINE = 0.0
    if _STOP["armed"] and now - _STOP["raised"] >= RETRY_S:
        _STOP["raised"] = now
        if frame is not None and len(_STOP["at"]) < 40:  # where each raise went in: the log names the ones that were lost
            _STOP["at"].append(f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}")
        raise KeyboardInterrupt(_STOP["why"])


def _watch_stop_file():
    while True:
        if STOP_FILE.exists() and (_STOP["why"] is None or _STOP["armed"]):
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:  # Python < 3.10: only SIGINT can be simulated
                _thread.interrupt_main()
            time.sleep(RETRY_S)
        time.sleep(0.1)


for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(_s, _term)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1})
faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
threading.Thread(target=_watch_stop_file, name="t1205-stop-file", daemon=True).start()


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "model": MODEL, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")



loads = []
_orig_load_model = cache.load_model

# --- task 1588 (task 1467's resumable leaf writer; the only change against tt-project/t1526/drive_flash1526.py, with the `not BUILD` below) -------------
# T1588_BUILD=1, for a box whose weight cache is empty: a leaf that is missing is converted and written here instead of
# refused. The writer is task 1452's (drive1452.py): each tensor goes to <leaf>.t1588-staging by a rename, a tensor
# already there is kept, and the write stops before the job's deadline, so the job ends by itself; the next job
# converts the weights again and goes on. The manifest and the leaf's rename are the tree's.
BUILD = os.environ.get("T1588_BUILD") == "1"
_PUBLISH_TREE = cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    import shutil

    if _save_overridden(tt_model):
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("T1588 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"kind": "leaf built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1), "job": JOB}
        _append("setup.jsonl", rec)
        logger.info(f"T1588 {rec}")
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1588-staging"
    part = staging / "_part"
    part.mkdir(parents=True, exist_ok=True)
    params = list(c._walk_parameters(tt_model))
    t0, wrote, had, size = time.time(), 0, 0, 0
    for name, p in params:
        f = staging / f"{name}.tensorbin"
        if f.exists():
            had += 1
            continue
        if time.time() + 10 > DEADLINE:
            rec = {"kind": "build stopped", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote,
                   "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1), "job": JOB}
            _append("setup.jsonl", rec)
            logger.info(f"T1588 {rec}")
            raise KeyboardInterrupt(f"T1588 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on")
        tmp = part / f"{name}.tensorbin"
        tmp.unlink(missing_ok=True)
        p.save(tmp)
        size += tmp.stat().st_size
        os.rename(tmp, f)
        wrote += 1
    shutil.rmtree(part)
    manifest = {"format": c.CACHE_FORMAT}
    if key is not None:
        parameters = c._structure(tt_model)
        for name, spec in parameters.items():
            spec["bytes"] = (staging / f"{name}.tensorbin").stat().st_size
        manifest |= {"content_key": key, "parameters": parameters}
    (staging / c.CACHE_DICT_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    try:
        os.rename(staging, cache_dir)
    except OSError:  # an incomplete leaf sits there (load_model found it unusable): swap, as the tree does
        with c._leaf_lock(cache_dir):
            c._swap_into_place(staging, cache_dir)
        shutil.rmtree(staging, ignore_errors=True)
    rec = {"kind": "leaf built", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote,
           "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1), "job": JOB}
    _append("setup.jsonl", rec)
    logger.info(f"T1588 {rec}")


if BUILD:
    assert callable(_PUBLISH_TREE) and cache.load_model.__module__ == cache.__name__
    cache._publish_cache = _publish_resumable
# --- end of task 1588's change ---------------------------------------------------------------------------------------


def _load_model(tt_model, **kw):
    sub = kw.get("subfolder", "")
    if not BUILD and sub.startswith(("transformer", "text_encoder")) and kw.get("get_torch_state_dict") is not None and not tt_model.is_loaded():

        def refuse():
            raise RuntimeError(f"T1205 no converted leaf for '{sub}': this job converts and writes nothing large")

        kw = kw | {"get_torch_state_dict": refuse}
    t0 = time.perf_counter()
    out = _orig_load_model(tt_model, **kw)
    loads.append({"subfolder": sub, "seconds": round(time.perf_counter() - t0, 1)})
    logger.info(f"T1205 load '{sub}': {loads[-1]['seconds']} s ({_left():.0f} s left)")
    return out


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



SAVE = os.environ.get("T1940_SAVE") == "1"
_REC = {"dir": None, "n": 0, "clips": 0, "index": [], "seen": {}, "steps": 0}


def _rec_open(arm, seed):
    if not SAVE:
        return
    _REC["clips"] += 1
    _REC.update(dir=ROOT / "lat" / f"{arm}-s{seed}-f{FRAMES}-j{JOB}-c{_REC['clips']}", n=0, index=[], seen={}, steps=0)
    _REC["dir"].mkdir(parents=True, exist_ok=True)


def _rec_close():
    if _REC["dir"] is not None:
        (_REC["dir"] / "index.json").write_text(json.dumps(_REC["index"], indent=1))
        logger.info(f"T1940 saved {_REC['n']} tensors, {len(_REC['index'])} calls -> {_REC['dir']}")
    _REC["dir"] = None


def _rec_value(value, tag, depth=0):
    """A host tensor goes to a file (once per content), a plain value into the index, anything else by type name."""
    import torch

    if isinstance(value, torch.Tensor):
        array = np.ascontiguousarray(value.detach().to(torch.float32).cpu().numpy())
        sha = hashlib.sha256(array.tobytes()).hexdigest()[:16]
        entry = {"tensor": list(array.shape), "dtype": str(value.dtype), "sha": sha}
        if sha not in _REC["seen"]:
            _REC["n"] += 1
            name = f"{_REC['n']:02d}-{tag}.npy"
            np.save(_REC["dir"] / name, array)
            _REC["seen"][sha] = name
        entry["file"] = _REC["seen"][sha]
        return entry
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)) and depth < 3:
        return [_rec_value(v, f"{tag}.{i}", depth + 1) for i, v in enumerate(value)]
    if isinstance(value, dict) and depth < 3:
        return {str(k): _rec_value(v, f"{tag}.{k}", depth + 1) for k, v in value.items()}
    return f"<{type(value).__name__}>"


def _rec_wrap(name, function):
    def recorded(*args, **kwargs):
        result = function(*args, **kwargs)
        if _REC["dir"] is not None:
            try:
                call = len(_REC["index"])
                _REC["index"].append(
                    {
                        "call": call,
                        "name": name,
                        "args": _rec_value(list(args), f"{call:02d}{name}.a"),
                        "kwargs": _rec_value(dict(kwargs), f"{call:02d}{name}.k"),
                        "out": _rec_value(result, f"{call:02d}{name}.o"),
                    }
                )
            except Exception as error:  # a save that fails never fails the clip
                logger.warning(f"T1940 save of {name} failed: {error!r}")
        return result

    return recorded


def _rec_step_wrap(pipeline, function):
    """Before step i > 0 of a denoise loop: the device's video and audio rows as they stand (after forward i)."""

    def before_step(transformer, i, *args, **kwargs):
        if _REC["dir"] is not None and i > 0:
            try:
                _REC["steps"] += 1
                for kind, held in (("video", pipeline._tt_video), ("audio", pipeline._tt_audio)):
                    rows = pme.local_device_to_torch(held.value).float()
                    array = np.ascontiguousarray(rows.reshape(-1, rows.shape[-1]).cpu().numpy(), dtype=np.float32)
                    np.save(_REC["dir"] / f"step-{_REC['steps']:02d}-before{i}-{kind}.npy", array)
            except Exception as error:  # a save that fails never fails the clip
                logger.warning(f"T1940 save before step {i} failed: {error!r}")
        return function(transformer, i, *args, **kwargs)

    return before_step


def _rec_install(pipeline):
    if not SAVE:
        return
    pipeline._before_step = _rec_step_wrap(pipeline, pipeline._before_step)
    for name in ("_decode_video", "_learned_upscale", "_refine_noise", "_denoise_lowres", "_denoise_refine"):
        setattr(pipeline, name, _rec_wrap(name, getattr(pipeline, name)))
    for name in ("draw_request_latents", "lowres_noise_rows", "lowres_handoff_rows"):
        setattr(pme, name, _rec_wrap(name, getattr(pme, name)))
    logger.info("T1940 recorder on")


def _clip(pipeline, prompt, picture, arm, seed, timed):
    """One clip of an arm: its keys set, the others removed, the pipeline's stage lines kept with their times."""
    steps, env = ARMS[arm]
    for k in ARM_KEYS:
        os.environ.pop(k, None)
    os.environ.update({**COMMON, **env})
    lines = []
    t0 = time.perf_counter()

    def sink(message):
        text = message.record["message"]
        if len(lines) < 60 and any(k in text for k in KEEP):
            lines.append([round(time.perf_counter() - t0, 3), text[:300]])

    before = _host()
    handle = logger.add(sink, level="INFO")
    try:
        _rec_open(arm, seed)
        t0 = time.perf_counter()
        result = pipeline(
            prompt,
            seed=seed,
            num_inference_steps=steps,
            num_frames=FRAMES,
            height=H,
            width=W,
            image=picture,
            last_image=picture,
        )
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
        _rec_close()
    after = _host()
    frames = np.asarray(result.video)
    row = {
        "arm": arm,
        "seed": seed,
        "timed": timed,
        "steps": steps,
        "env": {k: os.environ[k] for k in ARM_KEYS if k in os.environ},
        "wall_s": round(wall, 3),
        "frames": list(frames.shape),
        "dtype": str(frames.dtype),
        "sha": _sha(frames),
        "before": before,
        "after": after,
        "lines": lines,
    }
    return frames, row


def _wrap(pipeline):
    """The two driver-side arms that have no key in the tree: a sampler for the full-size pass alone, and the
    full-size pass's fresh noise held over the latent frames."""
    refine, noise = pipeline._denoise_refine, pipeline._refine_noise

    def denoise_refine(*args, **kwargs):
        want = os.environ.get(X + "REFINE_SAMPLER")
        if not want:
            return refine(*args, **kwargs)
        small = os.environ.get(K + "SAMPLER")
        os.environ[K + "SAMPLER"] = want
        logger.info(f"T1936 full-size pass sampler: {want} (small pass: {small})")
        try:
            return refine(*args, **kwargs)
        finally:
            if small is None:
                os.environ.pop(K + "SAMPLER", None)
            else:
                os.environ[K + "SAMPLER"] = small

    def refine_noise(seed, num_latent_frames, *args, **kwargs):
        video, audio = noise(seed, num_latent_frames, *args, **kwargs)
        if os.environ.get(X + "NOISE_HELD"):
            shape = video.shape
            tokens = shape[-2] // num_latent_frames
            assert tokens * num_latent_frames == shape[-2], (shape, num_latent_frames)
            frames = video.reshape(*shape[:-2], num_latent_frames, tokens, shape[-1])
            video = frames[..., 1:2, :, :].expand_as(frames).reshape(shape).contiguous()
            logger.info(f"T1936 refine noise held: latent frame 1 of {num_latent_frames} repeated, rows {list(shape)}")
        return video, audio

    pipeline._denoise_refine = denoise_refine
    pipeline._refine_noise = refine_noise



def _row(rec):
    _append("rows.jsonl", rec)
    short = {k: v for k, v in rec.items() if k not in ("lines", "before", "after", "env")}
    logger.info(f"T1936 ROW {json.dumps(short)}")


def _posts():
    """post1936.py per clip as our own child processes at nice 19: the files that go home, beside the device job."""
    queue, running = [], {}

    def add(name):
        if (ROOT / f"post-{name}.ok").exists() or name in queue or name in running:
            return
        for tail in ("rawwin", "u00", "k25"):  # what a cut post left
            (ROOT / f"{name}-{tail}.mp4").unlink(missing_ok=True)
        queue.append(name)

    def pump():
        for name, (p, log) in list(running.items()):
            if p.poll() is not None:
                log.close()
                del running[name]
                _row({"kind": "post", "clip": name, "rc": p.returncode, "ok": (ROOT / f"post-{name}.ok").exists()})
        while queue and len(running) < POSTS:
            name = queue.pop(0)
            log = open(ROOT / f"post-{name}.log", "w")
            cmd = ["nice", "-n", "19", sys.executable, "-B", str(IN / "post1936.py"), name, str(ROOT / f"frames-{name}.npy"), str(ROOT)]
            running[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(IN)), log)
        return len(queue) + len(running)

    def stop():
        for p, _ in running.values():
            if p.poll() is None:
                p.terminate()  # our own children, each by its pid
        for p, log in running.values():
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=10)
            log.close()
        running.clear()

    return add, pump, stop


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    unknown = [t for t in PLAN if t not in ARMS and t not in ("build", "warm")]
    assert PLAN and not unknown, (PLAN, unknown)
    arms = [t for t in PLAN if t in ARMS]
    clips = [(seed, arm) for seed in SEEDS for arm in arms]
    todo = [(seed, arm) for seed, arm in clips if not (ROOT / f"done-{arm}-s{seed}.json").exists()]
    add, pump, stop = _posts()
    for seed, arm in clips:
        if (seed, arm) not in todo:
            add(f"{arm}-s{seed}")
    pump()
    built, warm = ROOT / "built", ROOT / "warm-done"
    need_load = bool(todo) or ("build" in PLAN and not built.exists()) or ("warm" in PLAN and not warm.exists())
    t0 = time.perf_counter()
    cache.load_model = _load_model
    try:
        if need_load:
            pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
                mesh_device=mesh_device,
                weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                task="t2va",
                vae_output_type="yuv420",
                warmup=False,
            )
            pipeline._prepare_transformer()
            _wrap(pipeline)
            _rec_install(pipeline)
            prompt = (IN / "prompt.txt").read_text().strip()
            picture = Image.open(IN / "home.png").convert("RGB")
            assert picture.size == (W, H), picture.size
            load_s = round(time.perf_counter() - t0, 1)
            _row(
                {
                    "kind": "load",
                    "load_s": load_s,
                    "loads": loads,
                    "build": BUILD,
                    "plan": PLAN,
                    "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                    "picture_sha": _sha(np.asarray(picture)),
                    "seeds": SEEDS,
                    "left_s": round(_left(), 1),
                    **_host(),
                }
            )
            if "build" in PLAN and not built.exists():
                built.write_text(json.dumps({"job": JOB, "load_s": load_s, "loads": loads}) + "\n")
            if "warm" in PLAN and not warm.exists():
                if _left() < 60:
                    raise OutOfTime(f"before the warm clip: {_left():.0f} s left")
                _, row = _clip(pipeline, prompt, picture, "base", SEEDS[0], False)
                logger.info(f"T1205 warm base-s{SEEDS[0]}: {row['wall_s']} s, sha {row['sha']} ({_left():.0f} s left)")
                _row({"kind": "warm", **row})
                warm.write_text(json.dumps({"job": JOB, "wall_s": row["wall_s"], "sha": row["sha"]}) + "\n")
            check = ROOT / f"done-base-s{SEEDS[0]}.json"
            if todo and check.exists() and _left() > 240:
                # a resend: base of the first seed once more, unsaved, its hash beside the saved one
                _, row = _clip(pipeline, prompt, picture, "base", SEEDS[0], False)
                row.pop("lines")
                _row({"kind": "repeat", **row, "saved_sha": json.loads(check.read_text())["sha"]})
            need = 150.0  # the first clip of a process also compiles its traces
            for seed, arm in todo:
                name = f"{arm}-s{seed}"
                pump()
                if _left() < need:
                    raise OutOfTime(f"before {name}: {_left():.0f} s left, {need:.0f} s wanted")
                frames, row = _clip(pipeline, prompt, picture, arm, seed, False)
                t1 = time.perf_counter()
                tmp = ROOT / f"frames-{name}.tmp.npy"
                np.save(tmp, frames)
                tmp.rename(ROOT / f"frames-{name}.npy")
                row = {"kind": "clip", **row, "save_s": round(time.perf_counter() - t1, 2), "left_s": round(_left(), 1)}
                logger.info(f"T1205 clip {name}: {row['wall_s']} s, sha {row['sha']} ({_left():.0f} s left)")
                _row(row)
                (ROOT / f"done-{name}.json").write_text(json.dumps(row))
                add(name)
                need = max(CLIP_S, 1.5 * row["wall_s"] + 20)
        while pump():
            if _left() < 8:
                raise OutOfTime(f"posts still running: {_left():.0f} s left")
            time.sleep(1.0)
        missing = [f"{arm}-s{seed}" for seed, arm in clips if not (ROOT / f"post-{arm}-s{seed}.ok").exists()]
        if missing:
            raise RuntimeError(f"T1936 post1936.py left no files for {missing}: see post-<clip>.log")
    finally:
        cache.load_model = _orig_load_model
        stop()
    _row({"kind": "done", "plan": PLAN, "total_s": round(time.perf_counter() - t0, 1)})
    (ROOT / "done").write_text("every token of the plan is done\n")


# The serving worker's device parameters as the spec names them: ring, the fabric's default 4352 B payload,
# l1_small_size 32768, a 640 MiB trace region.
_MESHES = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")]


@pytest.fixture(autouse=True)
def _stop_gate():
    # set up before mesh_device (autouse fixtures come first in a scope): a stop that is already there ends the job
    # before the device open
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] if STOP_FILE.exists() else None)
    if why:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "stopped").write_text(f"stop before the device open: {why}\n")
        logger.warning(f"T1205 stopped before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("T1205 gate: no stop, the device opens next")
    yield


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    logger.info("T1205 body: the device is open")
    try:
        try:
            _STOP["armed"] = True
            if _STOP["why"] is not None:
                raise KeyboardInterrupt(f"{_STOP['why']} before the test body")
            _run(mesh_device)
        except (OutOfTime, KeyboardInterrupt) as e:
            _STOP["armed"] = False
            (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
            logger.warning(f"T1205 stopped: {type(e).__name__}: {e}")
        finally:
            _STOP["armed"] = False
    except KeyboardInterrupt as e:  # a second raise that came in before the first one's disarm
        _STOP["armed"] = False
        (ROOT / "stopped").write_text(f"KeyboardInterrupt: {e}\n")
        logger.warning(f"T1205 stopped: KeyboardInterrupt (second raise): {e}")
    if _STOP["at"]:
        logger.info(f"T1205 stop raised {len(_STOP['at'])} time(s), at: {' | '.join(_STOP['at'])}")
    logger.info("T1205 body ends: the fixture closes the device")
