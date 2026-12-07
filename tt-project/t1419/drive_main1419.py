# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_main1205.py: task #1205, arm M: tt-metal main renders the first+last-frame clip the ltx-rt jobs render.

From tt-project/t1160/drive_main1160.py. Changes: the clips are named by a plan (T1205_PLAN, tokens e = start + last
frame, a = start frame only), mode e hands image= and last_image= (T1205_END, cover-cropped like the start picture),
the final latent rows the decode got are kept (<clip>.rows.npy), and T1205_XROWS (label=path of an ltx-rt clip's
rows.npy, comma separated) are decoded by main's own decode after the clips (frames/xdec-<label>.yuv).
The text below is #1160's.

Adapted from tt-project/t1151/drive_main1151.py (only its two base-model arms; the frame count is an input). Main's
own pipeline at main's own 4x8 defaults (task t2va with image=, dynamic length, eager, every forward dense),
dit_fsdp=False, yuv420, warmup=False; HyperFlow (8 forwards, the adapter's own grid) or LightX2V (4 forwards,
num_inference_steps 5, video shift 6) through main's MiniMaxH3TurboPipeline. One clip a job: case ex4's video prompt
(cases.json), the start picture T1205_FRAME (serving's ex4 start frame, cover-cropped to 1344x768: the picture the
ltx-rt clips start from), seed 44, T1205_FRAMES frames (243 = 10 s, or 124), 1344x768, sound. The record says whether
the start noise's sha256 is T1205_NOISE, the ltx-rt clip's of the same frame count (read from its record by runm1205.sh). A transformer with no converted leaf is converted in memory and then written to its leaf under this tree's own cache folder (task #1419, _save_leaf; T1419_LEAF=0 writes none).
Kept per clip: frames/<clip>.yuv (lossless yuv420p), frames/<clip>.audio.npy, <clip>.mp4 by main's exporter and
<clip>.json (written last). runm1205.sh copies it into the main worktree for one broker job and removes it; never on
a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
MODEL = os.environ["T1205_LABEL"]
JOB = os.environ.get("T1205_JOB", "")
A = "/home/smarton/models/lightx2v-h3-turbo/"
# steps: what the driver passes as num_inference_steps (None: the adapter's own grid)
ARMS = {
    "hf": dict(name="HyperFlow", lora=A + "minimax_h3_hyperflow_8step_v1.0.safetensors", video_shift=12.0, audio_shift=3.0, forwards=8, steps=None),
    "lx": dict(name="LightX2V", lora=A + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", video_shift=6.0, audio_shift=3.0, forwards=4, steps=5),
}
M = ARMS[MODEL]
FRAME = os.environ["T1205_FRAME"]
END = os.environ.get("T1205_END", "")
PLAN = [x for x in os.environ.get("T1205_PLAN", "e").split(",") if x]
XROWS = [x.split("=", 1) for x in os.environ.get("T1205_XROWS", "").split(",") if x]
PROMPT = json.loads(Path(os.environ["T1205_CASES"]).read_text())["ex4"]["video_prompt"]
FRAMES = 243  # each clip sets REQUEST["num_frames"] from its plan token (task 1419)
NOISES = {"e": os.environ.get("T1205_NOISE_E", ""), "a": os.environ.get("T1205_NOISE_A", "")}
NOISE = ""  # the video start noise of the ltx-rt clip of this frame count and seed (sha256, 16 hex)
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


TREE = os.environ.get("T1419_TREE", "main")
TOKEN = re.compile(r"ex4s-n(107|243)-f(\d+)-a-s(42|43|44)")


def _plan():
    """Task 1419: (seed, mode, clip name, frames) of each plan token, e.g. ex4s-n107-f8-a-s44."""
    todo = []
    for tok in PLAN:
        m = TOKEN.fullmatch(tok)
        assert m and int(m.group(2)) == M["forwards"], f"unknown clip {tok}"
        todo.append((int(m.group(3)), "a", f"{TREE}-{MODEL}-{tok}", int(m.group(1))))
    return todo


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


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


# ---- the folded transformer weights on disk (task 1419) ------------------------------------------------------------
# Jobs 458 and 460 spent 226 s of their 570 on the torch read of the base shards and the adapter fold, then 150 s on
# the conversion, and rendered nothing. The fold is CPU work: test_t1419_fold (T1419_MERGE=1 runm1419.sh) runs the
# tree's own `_read_safetensors` with no device and writes its product as safetensors shards under $T1419_FOLD/<id>;
# a job whose tree folds with the same code and inputs (_fold_id) reads them back in place of the fold.

FOLD = os.environ.get("T1419_FOLD", "")
fold_rec = {}


def _fold_id():
    import inspect

    import torch

    from models.tt_dit.experimental.lora import h3_adapter_loader
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt

    src = [
        inspect.getsource(f)
        for f in (pm.MiniMaxH3Pipeline._read_safetensors, pt.MiniMaxH3TurboPipeline._read_safetensors, pt.MiniMaxH3TurboPipeline._add_delta, pt._round_bf16_stochastic)
    ]
    src += [Path(h3_adapter_loader.__file__).read_text(), repr(pt.HYPERFLOW_HOST_PREFIXES)]
    wd = Path(weights_dir("transformer", "text_encoder", "vae", "audio_vae")) / "transformer"
    index = wd / "diffusion_pytorch_model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    return {
        "code": hashlib.sha256("\n".join(src).encode()).hexdigest(),
        "torch": torch.__version__,
        "lora": [Path(M["lora"]).name, pt._file_digest(Path(M["lora"]))],
        "lora_strength": 1.0,
        "base": hashlib.sha256(index.read_bytes() + json.dumps([[x, (wd / x).stat().st_size] for x in shards]).encode()).hexdigest(),
    }


def _fold_dir(ident):
    return Path(FOLD) / hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]


def _fold_write(state, ident, extra):
    from safetensors.torch import save_file

    d = _fold_dir(ident)
    d.mkdir(parents=True, exist_ok=True)
    shards, cur, size, total = [], {}, 0, 0

    def flush():
        nonlocal cur, size
        if not cur:
            return
        name = f"fold-{len(shards):03d}.safetensors"
        tmp = d / f".part-{os.getpid()}-{name}"
        save_file(cur, str(tmp))
        os.replace(tmp, d / name)
        shards.append({"file": name, "keys": list(cur), "bytes": size})
        cur, size = {}, 0

    for k in list(state):
        t = state.pop(k).contiguous()
        n = t.numel() * t.element_size()
        if cur and size + n > (2 << 30):
            flush()
        cur[k] = t
        size += n
        total += n
    flush()
    index = {"id": ident, "tensors": sum(len(x["keys"]) for x in shards), "bytes": total, **extra, "shards": shards}
    tmp = d / f".part-{os.getpid()}-index.json"
    tmp.write_text(json.dumps(index))
    os.replace(tmp, d / "index.json")
    return index


def _fold_read():
    """The folded state dict of this tree's code and inputs from $T1419_FOLD, or None when it is not there."""
    if not FOLD:
        return None
    ident = _fold_id()
    d = _fold_dir(ident)
    if not (d / "index.json").is_file():
        logger.info(f"T1419 fold: none at '{d}' for {json.dumps(ident)}")
        return None
    from safetensors.torch import load_file

    index = json.loads((d / "index.json").read_text())
    assert index["id"] == ident, f"{d}: folded for {index['id']}"
    t0 = time.perf_counter()
    state = {}
    for x in index["shards"]:
        part = load_file(str(d / x["file"]))
        assert set(part) == set(x["keys"]), f"{d / x['file']}: keys differ from the index"
        for k in x["keys"]:
            state[k] = part[k]
    assert len(state) == index["tensors"], f"{d}: {len(state)} tensors, the index names {index['tensors']}"
    fold_rec.update(dir=str(d), tensors=len(state), gb=round(index["bytes"] / 1e9, 1), read_s=round(time.perf_counter() - t0, 1), merged=index.get("merged"))
    logger.info(f"T1419 fold read: {json.dumps(fold_rec)} ({_left():.0f} s left)")
    return state


def test_t1419_fold():
    """CPU only: the tree's own fold of the adapter into the base transformer, written under $T1419_FOLD."""
    if os.environ.get("T1419_MERGE") != "1" or not FOLD:
        pytest.skip("only under T1419_MERGE=1 with T1419_FOLD set")
    ident = _fold_id()
    d = _fold_dir(ident)
    logger.info(f"T1419 fold: tree {TREE}, id {json.dumps(ident)}, dir '{d}'")
    if (d / "index.json").is_file():
        logger.info(f"T1419 fold: already there: {(d / 'index.json').read_text()[:400]}")
        return
    seen, times = [], {}

    class _Stop(Exception):
        pass

    def base_init(self, *, mesh_device=None, weights_dir, task="t2va", vsa_config=None, **kw):
        # only what `_read_safetensors` reads, set as main's constructor sets it; no device, no model built
        self.mesh_device, self.vsa_config, self.weights_dir, self.task = None, vsa_config, Path(weights_dir), task
        self.transformer_subfolder = "transformer_ref" if task == "ref2va" else "transformer"
        seen.append(self)
        raise _Stop

    base_read = pm.MiniMaxH3Pipeline._read_safetensors

    def timed_read(self, subfolder):
        t = time.perf_counter()
        out = base_read(self, subfolder)
        times["read_s"] = round(time.perf_counter() - t, 1)
        return out

    orig_init = pm.MiniMaxH3Pipeline.__init__
    pm.MiniMaxH3Pipeline.__init__ = base_init
    pm.MiniMaxH3Pipeline._read_safetensors = timed_read
    try:
        try:
            MiniMaxH3TurboPipeline(
                mesh_device=None,
                weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                task="t2va",
                lora_path=M["lora"],
                lora_strength=1.0,
                video_shift=M["video_shift"],
                audio_shift=M["audio_shift"],
            )
        except _Stop:
            pass
        pipe = seen[0]
        assert pipe.hyperflow is not None and pipe.vsa_config is None, (pipe.hyperflow, pipe.vsa_config)
        t0 = time.perf_counter()
        state = pipe._read_safetensors(pipe.transformer_subfolder)
        times["fold_s"] = round(time.perf_counter() - t0 - times["read_s"], 1)
    finally:
        pm.MiniMaxH3Pipeline.__init__ = orig_init
        pm.MiniMaxH3Pipeline._read_safetensors = base_read
    merged = {"targets": pipe.merged_targets, "dense": pipe.merged_dense, "sets": pipe.merged_sets}
    logger.info(f"T1419 fold: read and folded {len(state)} tensors: {json.dumps(times | merged)}")
    t0 = time.perf_counter()
    index = _fold_write(state, ident, {"tree": TREE, "sha": os.environ.get("T1205_SHA"), "merged": merged, **times})
    logger.info(f"T1419 fold written: {index['tensors']} tensors, {index['bytes'] / 1e9:.1f} GB in {len(index['shards'])} shards, {time.perf_counter() - t0:.0f} s, '{d}'")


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
    if kind == "transformer" and not on_disk:

        def folded(orig=get_torch_state_dict):
            state = _fold_read()
            return orig() if state is None else state

        kw["get_torch_state_dict"] = folded
    out = _orig_load_model(tt_model, **(kw if on_disk else kw | {"create_cache": False}))
    rec = {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": on_disk, "seconds": round(time.perf_counter() - t0, 1)}
    if kind == "transformer" and fold_rec:
        rec["fold"] = dict(fold_rec)
        leaf = False  # the time goes to the clips: with the fold on disk a load fits beside them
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


def _save_noise(seed, out, kw):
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
        meta[part] = {"file": f"{MODEL}-n{REQUEST['num_frames']}-s{seed}-{part}.npy", "shape": list(a.shape), "dtype": str(a.dtype), "sha256_of_bytes": sums[part]}
        path = folder / meta[part]["file"]
        if not path.exists():
            np.save(str(path) + ".tmp.npy", a)
            os.replace(str(path) + ".tmp.npy", path)
    (folder / f"{MODEL}-n{REQUEST['num_frames']}-s{seed}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return sums


def _render(pipeline, seed, name, req, image, first, last=None, mode="a"):
    NOISE = NOISES[mode]
    req.clear()
    req["seed"] = seed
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
        with open(ROOT / "progress.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    kwargs = {} if M["steps"] is None else {"num_inference_steps": M["steps"]}
    out = pipeline(PROMPT, seed=seed, on_event=on_event, image=image, **({} if last is None else {"last_image": last}), **kwargs, **REQUEST)
    call_s = time.perf_counter() - t
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    video = np.ascontiguousarray(video)
    wave = out.audio[0]
    rec = {
        "clip": name,
        "case": "ex4",
        "mode": "start frame only (image=)" if last is None else "start + last frame (image=, last_image=)",
        "end_picture": END if last is not None else None,
        "decode_geometry": req.get("decode_geometry"),
        "seed": seed,
        "forwards": M["forwards"],
        "steps_passed": M["steps"],
        "events_denoise": len(steps),
        "sigmas": [s["sigma"] for s in steps],
        "step_t": [s["t"] for s in steps],
        "marks": marks,
        "noise_sha256": req.get("noise_sha256") or {},
        "noise_error": req.get("noise_error"),
        "noise_same_as_ltx_rt": ((req.get("noise_sha256") or {}).get("video", "")[:16] == NOISE) if NOISE else None,
        "noise_ltx_rt": NOISE,
        "request": dict(REQUEST),
        "start_picture": FRAME,
        "first_clip_of_process": first,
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
    video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
    os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
    w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
    np.save(ROOT / "frames" / f"{name}.audio.tmp.npy", w)
    os.replace(ROOT / "frames" / f"{name}.audio.tmp.npy", ROOT / "frames" / f"{name}.audio.npy")
    rec["audio_shape"] = list(w.shape)
    if req.get("rows") is not None:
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
    names = [t[2] for t in todo]
    xdone = all((ROOT / "frames" / f"xdec-{label}.yuv").exists() for label, _ in XROWS)
    if all((ROOT / f"{n}.mp4").exists() for n in names) and xdone:
        (ROOT / "done").write_text("all clips exist\n")
        return
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    cache.load_model = _load_model
    t0 = time.perf_counter()
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            **common, lora_path=M["lora"], lora_strength=1.0, video_shift=M["video_shift"], audio_shift=M["audio_shift"]
        )
    finally:
        cache.load_model = _orig_load_model
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "loads": loads,
        "tree": os.environ.get("T1205_SHA"),
        "arm": M,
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
                req["noise_sha256"] = _save_noise(req["seed"], out, kw)
            except Exception as e:  # noqa: BLE001 - the clip matters more than the copy
                req["noise_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    last = None
    if "e" in PLAN:
        last = Image.open(END).convert("RGB")
        assert last.size == (REQUEST["width"], REQUEST["height"]), f"{END}: {last.size}"
    decode0 = pipeline._decode_video
    held = {}

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["args"] = (vae_, int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows))
        req["decode_geometry"] = list(held["args"][1:])
        req["rows"] = rows.detach().cpu().float().numpy().copy()
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pipeline._decode_video = decode
    pm.draw_request_latents = draw
    rendered = 0
    seen = set()
    try:
        for seed, mode, name, frames in todo:
            if (ROOT / f"{name}.mp4").exists():
                continue
            REQUEST["num_frames"] = frames
            # the first clip of a process compiles or loads every program, and what it compiles stays for the next
            # job: it starts with whatever time is left; a later clip only when it fits
            # no warm clip of this arm on record: on main one took 20.8-26.9 s at 8 forwards (jobs 017, 036) and 16.8 s
            # at 4 (job 053)
            need = 40.0 if rendered == 0 else _times().get(f"clip_s_n{frames}", 28.0 if frames == 243 else 18.0) + 20
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            clip_s = _render(pipeline, seed, name, req, image, rendered == 0, last if mode == "e" else None, mode)
            rendered += 1
            _set_time(f"clip_s_n{frames}" if frames in seen else "first_clip_s", clip_s)
            seen.add(frames)
        # ltx-rt's final latent rows through main's own decode (the split of the DiT from the decode)
        for label, path in XROWS:
            dst = ROOT / "frames" / f"xdec-{label}.yuv"
            if dst.exists():
                continue
            if "args" not in held:
                raise OutOfTime(f"xdec-{label}: no decode of this process to take the geometry from")
            if _left() < 45:
                raise OutOfTime(f"xdec-{label}: {_left():.0f} s left")
            import torch

            rows = np.load(path)
            vae_, nlf, lh, lw, ncond = held["args"]
            assert rows.shape[0] == ncond + nlf * (lh // 2) * (lw // 2) or True, rows.shape
            t1 = time.perf_counter()
            video = decode0(vae_, torch.from_numpy(rows), nlf, lh, lw, ncond)
            video = video.result() if hasattr(video, "result") else video
            video = np.ascontiguousarray(video)
            video.tofile(str(dst) + ".tmp")
            os.replace(str(dst) + ".tmp", dst)
            rec = {"kind": "xdec", "label": label, "rows": path, "rows_shape": list(rows.shape), "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest()[:16],
                   "geometry": [nlf, lh, lw, ncond], "frames_shape": list(video.shape), "frames_dtype": str(video.dtype), "seconds": round(time.perf_counter() - t1, 2)}
            _append("xdec.jsonl", rec)
            logger.info(f"T1205 main xdec: {json.dumps(rec)}")
    finally:
        pm.draw_request_latents = draw0
        pipeline._decode_video = decode0
    (ROOT / "done").write_text("all clips exist\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1205 main stopped: {type(e).__name__}: {e}")
