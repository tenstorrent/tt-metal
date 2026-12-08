# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# drive_dump1517.py: task 1517's copy of tt-project/t1445/drive_port1445.py with one change: for every clip that is
# not a warm-up, each transformer forward's input rows and velocity rows (video, audio) are read from the device and
# kept as float32 npy files under <root>/fwd/<clip>/ (fNN-x, fNN-v, fNN-xa, fNN-va). The docstring below is task 1445's.
"""drive_port1445.py: task #1445, arms S and O: HyperFlow Flash from an ltx-rt head (runp1445.sh).

An unchanged copy of tt-project/t1444/drive_flash1444.py (task #1444, cancelled), whose header follows.

From tt-project/t1445/drive_flash1445.py (arm A, the author's branch on main), so a clip of this driver and its
arm-A twin share the request, the start-noise record and the kept files. The tree's own MiniMaxH3FlashPipeline
(task t2va, dit_fsdp=False, yuv420, warmup=False), weights from MINIMAX_H3_FLASH_PATH (fl2va_bf16). The arm is the
job's load-time environment, set by run1444.sh from the label (flashs*, flasho*, flashw*).
Plan tokens (T1205_PLAN), in order:
  [w][h](ex4|mo)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44)   one clip; w = warm-up clip (rendered again in
      every process, no row), h = rendered by the 8-step HyperFlow adapter (f8, its own grid) instead of Flash;
      e = start + last picture, a = start picture only, t = text alone (the tracking shot, scene mo).
  swaph | swapf   swap the live pipeline to the 8-step HyperFlow adapter, or to Flash, in this process: the class and
      its attributes are put on the live object as serving's hot swap does (Flash through the tree's own
      MiniMaxH3FlashPipeline.adopt), then the tree's weights-switch steps of test_transformer_switch_minimax_h3.py.
T1205_FIRST=hyperflow builds the 8-step HyperFlow pipeline first (a swap job that goes to Flash).
The load wrapper only times each load and refuses to convert a transformer or text encoder that has no leaf (this
job writes nothing large). Kept per row clip: frames/<clip>.yuv (lossless yuv420p), frames/<clip>.audio.npy,
<clip>.rows.npy, <clip>.mp4 by the tree's exporter and <clip>.json (written last); a warm-up clip keeps its mp4 and
json only. Never on a code branch.
"""
# READY1205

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

from safetensors import safe_open

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SIGMA_GRIDS, MiniMaxH3FlashPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

# --- task 1517: per-forward dump (the only change against drive_port1445.py) ---
from models.tt_dit.models.transformers.minimax_h3 import transformer_minimax_h3 as _tm1517
from models.tt_dit.utils.tensor import local_device_to_torch as _to_torch1517

DUMP = {"name": None, "i": 0, "errors": []}
_DUMP_ROWS = {"x": 34272, "v": 34272, "xa": 512, "va": 512, "p": 8192, "cv": 4096, "ca": 4096}  # a little past the 32256 video and 356 audio rows in use
_forward1517 = _tm1517.MiniMaxH3Transformer3DModel.forward


def _keep1517(kind, i, tensor):
    try:
        t = _to_torch1517(tensor).float()
        rows = np.ascontiguousarray(t.reshape(-1, t.shape[-1])[: _DUMP_ROWS[kind]].numpy())
        d = Path(os.environ["T1205_ROOT"]) / "fwd" / DUMP["name"]
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"f{i:02d}-{kind}.tmp.npy", rows)
        os.replace(d / f"f{i:02d}-{kind}.tmp.npy", d / f"f{i:02d}-{kind}.npy")
    except Exception as e:  # noqa: BLE001 - the clip matters more than the copy
        DUMP["errors"].append(f"f{i:02d}-{kind}: {type(e).__name__}: {e}"[:300])


def _forward_dump1517(self, *, traced=False, **inputs):
    if DUMP["name"] is None:
        return _forward1517(self, traced=traced, **inputs)
    i = DUMP["i"]
    DUMP["i"] = i + 1
    _keep1517("x", i, inputs["video_1BVC"])
    _keep1517("xa", i, inputs["audio_1BAC"])
    out = _forward1517(self, traced=traced, **inputs)
    _keep1517("v", i, out[0])
    _keep1517("va", i, out[1])
    return out


_tm1517.MiniMaxH3Transformer3DModel.forward = _forward_dump1517

# Job 2 (a): the step-invariant inputs of a request (prompt rows, start-picture rows), kept once per dumped clip, so they
# can be set beside the reference's text state and condition rows.
_sources1517 = _tm1517.MiniMaxH3Transformer3DModel.prepare_static_sources


def _sources_dump1517(self, **kw):
    if DUMP["name"] is not None and DUMP.get("src") != DUMP["name"]:
        DUMP["src"] = DUMP["name"]
        for kind, key in (("p", "prompt_1BLP"), ("cv", "condition_video_1BKC"), ("ca", "condition_audio_1BKC")):
            if kw.get(key) is not None:
                _keep1517(kind, 0, kw[key])
        try:
            d = Path(os.environ["T1205_ROOT"]) / "fwd" / DUMP["name"]
            d.mkdir(parents=True, exist_ok=True)
            meta = {k: (list(v.shape) if hasattr(v, "shape") else v) for k, v in kw.items() if k != "traced"}
            (d / "sources.json").write_text(json.dumps(meta, default=str, indent=1) + "\n")
        except Exception as e:  # noqa: BLE001
            DUMP["errors"].append(f"sources.json: {type(e).__name__}: {e}"[:300])
    return _sources1517(self, **kw)


_tm1517.MiniMaxH3Transformer3DModel.prepare_static_sources = _sources_dump1517

# Job 2 (b), T1517_HIFI4_ALL=1: every compute kernel config made by code under transformers/minimax_h3/ (or by a layer it
# builds) runs HiFi4 with approx mode off. The fp32 accumulation flags stay as the tree sets them. The VAE, the text
# encoder and the audio path keep their own configs, so only the transformer differs from job 141.
HIFI1517 = {"on": os.environ.get("T1517_HIFI4_ALL") == "1", "sites": {}}
if HIFI1517["on"]:
    import sys as _sys1517

    _cfg1517 = ttnn.init_device_compute_kernel_config

    def _cfg_hifi1517(*a, **kw):
        f, site, inside, depth = _sys1517._getframe(1), None, False, 0
        while f is not None and depth < 60:
            fn = f.f_code.co_filename
            if site is None:
                site = f"{fn.rsplit('/', 1)[-1]}:{f.f_lineno}"
            if "/transformers/minimax_h3/" in fn:
                inside = True
                break
            f, depth = f.f_back, depth + 1
        if inside:
            key = f"{site} was {kw.get('math_fidelity')} approx {kw.get('math_approx_mode')}"
            kw["math_fidelity"] = ttnn.MathFidelity.HiFi4
            kw["math_approx_mode"] = False
            HIFI1517["sites"][key] = HIFI1517["sites"].get(key, 0) + 1
        return _cfg1517(*a, **kw)

    ttnn.init_device_compute_kernel_config = _cfg_hifi1517
# Job 3, T1517_REF_PROMPT=<npz with rows and tags>: the request's prompt rows are the float32 reference's (the text state
# of task 1446), put on the device the way the tree uploads a reused prompt encode (pipeline_minimax_h3.py:1965). The
# device encode still runs and its rows past the reference's length (the pad rows) are kept, so only the prompt rows
# differ from job 141.
REFP1517 = {"path": os.environ.get("T1517_REF_PROMPT", ""), "log": []}
if REFP1517["path"]:
    import torch as _torch1517
    from models.tt_dit.utils.tensor import bf16_tensor as _bf16_1517

    _enc1517 = pm.MiniMaxH3Pipeline._encode_request_prompt

    def _enc_ref1517(self, *a, **kw):
        emb, tags = _enc1517(self, *a, **kw)
        ref = np.load(REFP1517["path"])
        rows, rtags = _torch1517.from_numpy(ref["rows"]).float(), ref["tags"].reshape(-1)
        host = _to_torch1517(emb).float().contiguous().clone()
        flat, n = host.view(-1, host.shape[-1]), rows.shape[0]
        dtags = tags.reshape(-1).cpu().numpy()
        if flat.shape[0] < n or flat.shape[1] != rows.shape[1] or dtags.shape[0] < n or not (dtags[:n] == rtags).all():
            raise RuntimeError(
                f"T1517 ref-prompt: the device encode {tuple(host.shape)} with {dtags.shape[0]} tags does not fit the "
                f"reference's {tuple(rows.shape)} rows and tags"
            )
        rel = float((flat[:n] - rows).norm() / rows.norm())
        flat[:n] = rows
        new = _bf16_1517(host, device=self.mesh_device)
        back = _to_torch1517(new).float().reshape(-1, host.shape[-1])
        rel_back = float((back[:n] - rows).norm() / rows.norm())
        line = (
            f"T1517 ref-prompt on: {n} of {flat.shape[0]} rows replaced by the reference's; the device's rows were "
            f"rel {rel:.4f} off; shape {list(new.shape)} against {list(emb.shape)}; read back rel {rel_back:.5f}"
        )
        REFP1517["log"].append(line)
        logger.info(line)
        if list(new.shape) != list(emb.shape) or rel_back > 0.01:
            raise RuntimeError("T1517 ref-prompt: the uploaded rows do not read back as the reference's")
        return new, tags

    pm.MiniMaxH3Pipeline._encode_request_prompt = _enc_ref1517
# --- end of task 1517's change, but for the two lines around the pipeline call in _render ---

ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
MODEL = os.environ["T1205_LABEL"]
JOB = os.environ.get("T1205_JOB", "")
FLASH = os.environ["MINIMAX_H3_FLASH_PATH"]  # the folder that holds fl2va_bf16/
FRAME = os.environ["T1205_FRAME"]
END = os.environ.get("T1205_END", "")
ADAPTER = os.environ.get("T1205_ADAPTER", "")
FIRST = os.environ.get("T1205_FIRST", "flash")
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


TOKEN = re.compile(r"(w)?(h)?(ex4|mo)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44)")
COLD_S = {107: 60.0, 124: 60.0, 243: 95.0, 362: 135.0}  # time a first clip of its kind must still have
WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 362: 50.0}


def _plan():
    """One dict per plan token: a clip (ex4s-n243-f6-e-s44, its warm-up wex4s-n243-f6-e-s44, the HyperFlow clip
    hex4s-n243-f8-e-s44) or a swap (swaph, swapf)."""
    todo = []
    for tok in PLAN:
        if tok in ("swaph", "swapf"):
            todo.append(dict(swap={"swaph": "hyperflow", "swapf": "flash"}[tok], name=f"{MODEL}-{tok}"))
            continue
        m = TOKEN.fullmatch(tok)
        assert m, f"unknown clip {tok}"
        c = dict(swap=None, warm=bool(m.group(1)), hyper=bool(m.group(2)), scene=m.group(3), frames=int(m.group(4)), forwards=int(m.group(5)), mode=m.group(6), seed=int(m.group(7)), name=f"{MODEL}-{tok}")
        assert c["forwards"] == 8 if c["hyper"] else c["forwards"] in FLASH_SIGMA_GRIDS, f"{tok}: no grid of {c['forwards']} forwards"
        assert (c["scene"] == "mo") == (c["mode"] == "t"), f"{tok}: the tracking shot is text alone, the hedgehog has pictures"
        todo.append(c)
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
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_", "T1517_"))}


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        if k in ("MemAvailable", "MemFree"):
            mem[k] = int(v.split()[0]) // 1024
    return {"load1": os.getloadavg()[0], "mem_available_mb": mem.get("MemAvailable"), "mem_free_mb": mem.get("MemFree")}

# ---- the load and the swap ------------------------------------------------------------------------------------------

loads = []
_orig_load_model = cache.load_model


def _load_model(tt_model, **kw):
    sub = kw.get("subfolder", "")
    if sub.startswith(("transformer", "text_encoder")) and kw.get("get_torch_state_dict") is not None and not tt_model.is_loaded():

        def refuse():
            raise RuntimeError(f"T1205 no converted leaf for '{sub}': this job converts and writes nothing large")

        kw = kw | {"get_torch_state_dict": refuse}
    t0 = time.perf_counter()
    out = _orig_load_model(tt_model, **kw)
    loads.append({"subfolder": sub, "seconds": round(time.perf_counter() - t0, 1)})
    logger.info(f"T1205 load '{sub}': {loads[-1]['seconds']} s ({_left():.0f} s left)")
    return out


def _as_hyperflow(pipeline):
    """The Turbo class and its adapter attributes on the live pipeline, what MiniMaxH3TurboPipeline.__init__ sets."""
    settings = pt.resolve_adapter_settings(
        lora_path=ADAPTER, lora_strength=1.0, video_shift=None, audio_shift=None, default_video_shift=pm.VIDEO_SHIFT, default_audio_shift=pm.AUDIO_SHIFT
    )
    with safe_open(str(settings.lora_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    pipeline.__class__ = pt.MiniMaxH3TurboPipeline
    pipeline.lora_path, pipeline.lora_strength = settings.lora_path, 1.0
    pipeline._lora_digest = pt._file_digest(settings.lora_path)
    pipeline.merged_targets = pipeline.merged_dense = pipeline.merged_sets = None
    pipeline._time_embedder_states = None
    pipeline.video_shift, pipeline.audio_shift = settings.video_shift, settings.audio_shift
    pipeline.hyperflow = pt.MiniMaxH3HyperFlow.from_adapter_metadata(metadata, video_shift=settings.video_shift, audio_shift=settings.audio_shift)


def _swap(pipeline, to):
    """One swap of the live pipeline's model: the new class and attributes, then the tree's weights-switch steps."""
    t0 = time.perf_counter()
    before = (type(pipeline).__name__, pipeline._dit_weight_mode())
    if to == "flash":
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=FLASH)
    else:
        _as_hyperflow(pipeline)
    new = pipeline._build_transformer()
    pipeline.release_traces()
    for state in (*pipeline._buckets.values(), pipeline._request_state):
        state.warm = False
    pipeline._transformer.deallocate_weights()
    cache.load_model(new, **pipeline._transformer_spec())
    pipeline._transformer = new
    rec = {"kind": "swap", "to": to, "from": list(before), "now": [type(pipeline).__name__, pipeline._dit_weight_mode()], "seconds": round(time.perf_counter() - t0, 1)}
    rec.update(video_shift=pipeline.video_shift, audio_shift=pipeline.audio_shift, blocks=len(new.transformer_blocks) if hasattr(new, "transformer_blocks") else None)
    _append("setup.jsonl", rec)
    logger.info(f"T1205 swap: {json.dumps(rec)} ({_left():.0f} s left)")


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
        with open(ROOT / "progress.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    pics = {} if mode == "t" else {"image": image} if mode == "a" else {"image": image, "last_image": last}
    steps_kw = {} if c["hyper"] else {"num_inference_steps": forwards + 1}  # the adapter runs its own grid
    DUMP.update(name=None if c["warm"] else name, i=0)  # task 1517
    try:
        out = pipeline(CASES[scene]["video_prompt"], seed=seed, on_event=on_event, **steps_kw, **pics, **REQUEST)
    finally:
        DUMP["name"] = None
    if DUMP["errors"]:
        logger.warning(f"T1517 dump errors: {DUMP['errors']}")
    logger.info(f"T1517 {name}: {DUMP['i']} forwards seen by the dump hook")
    logger.info(f"T1517 hifi4-all {HIFI1517['on']}: {sum(HIFI1517['sites'].values())} configs set: {json.dumps(HIFI1517['sites'])}")
    logger.info(f"T1517 ref-prompt {bool(REFP1517['path'])}: {len(REFP1517['log'])} encodes replaced")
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
        "grid": None if c["hyper"] else _plain(FLASH_SIGMA_GRIDS[forwards]),
        "rendered_by": type(pipeline).__name__,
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
    logger.info(f"T1205 clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    return time.perf_counter() - t

def _run(mesh_device):
    todo = _plan()
    if all((ROOT / f"{c['name']}.mp4").exists() for c in todo if not c["swap"] and not c["warm"]):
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
    if FIRST == "hyperflow":
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(**common, lora_path=ADAPTER, lora_strength=1.0)
    else:
        pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH)
    live = FIRST
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "loads": list(loads),
        "tree": os.environ.get("T1205_SHA"),
        "first": FIRST,
        "flash_path": FLASH,
        "adapter": ADAPTER,
        "flash": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ("flash_subfolder", "flash_dir", "flash_layout", "_flash_digest")},
        "grids": {str(k): _plain(v) for k, v in FLASH_SIGMA_GRIDS.items()},
        "warm_up": "warmup=False; warm-up clips rendered by the driver instead",
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": pipeline._dit_weight_mode(),
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "switches": _switches(),
        "host": _host(),
    }
    _append("setup.jsonl", setup)
    logger.info(f"T1205 loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")

    image = Image.open(FRAME).convert("RGB")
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
    if any(c.get("mode") == "e" for c in todo):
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
    seen, grids = set(), set()
    try:
        for i, c in enumerate(todo):
            name = c["name"]
            if c["swap"]:
                # a swap is redone in every process: the clips after it need it
                if all((ROOT / f"{x['name']}.mp4").exists() for x in todo[i + 1 :] if not x["swap"] and not x["warm"]):
                    continue
                if _left() < 150:
                    raise OutOfTime(f"{name}: {_left():.0f} s left, a swap and its clip need about 150 s")
                _swap(pipeline, c["swap"])
                live = c["swap"]
                seen.clear()  # the traces went with the old transformer
                grids.clear()
                continue
            frames, kind = c["frames"], (c["hyper"], c["scene"], c["mode"], c["frames"], c["forwards"])
            assert c["hyper"] == (live == "hyperflow"), f"{name}: the live model is {live}"
            if c["warm"]:
                # rendered again in every process, before the first row clip of its kind that is still to make
                later = []
                for x in todo[i + 1 :]:
                    if x["swap"]:
                        break
                    if not x["warm"] and (x["hyper"], x["scene"], x["mode"], x["frames"], x["forwards"]) == kind:
                        later.append(x)
                if kind in seen or all((ROOT / f"{x['name']}.mp4").exists() for x in later):
                    continue
            elif (ROOT / f"{name}.mp4").exists():
                continue
            REQUEST["num_frames"] = frames
            key = f"clip_s_{'h' if c['hyper'] else ''}n{frames}_f{c['forwards']}_{c['mode']}"
            # the first clip of a process compiles or loads every program: it starts with whatever time is left
            need = 40.0 if rendered == 0 else COLD_S[frames] if kind not in seen else _times().get(key, WARM_S[frames]) + 15
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            c["first_of_kind"], c["first_of_grid"] = kind not in seen, (c["hyper"], c["forwards"]) not in grids
            clip_s = _render(pipeline, c, req, image, rendered == 0, last)
            rendered += 1
            if not (c["warm"] or c["first_of_kind"]):
                _set_time(key, clip_s)
            seen.add(kind)
            grids.add((c["hyper"], c["forwards"]))
    finally:
        pm.draw_request_latents = draw0
        pipeline._decode_video = decode0
        cache.load_model = _orig_load_model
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
        logger.warning(f"T1205 stopped: {type(e).__name__}: {e}")
