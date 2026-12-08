# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_port1525.py: task #1525 copy of t1509/drive_port1509.py with one change (scene tokens sc1, sc2, sc3: the text requests of t1525/cases1525.json, a still textured background behind a slow tracking camera). Its header follows.
drive_port1509.py: task #1509 copy of t1445/drive_port1445.py with one change (a plan token may end in -r1..-r9: the same
request rendered once more under its own name, for a second warm call). Its header follows.
drive_port1445.py: task #1445, arms S and O: HyperFlow Flash from an ltx-rt head (runp1445.sh).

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
  hostmix | devmix   task 1509, 19:50 PST 12-07: on the live 8-step HyperFlow pipeline (T1205_FIRST=hyperflow, no swap
      in the plan) do its two-time mix emb_t + gate * (emb_r - emb_t) on host in float64 with the tree's own
      MiniMaxH3FlashTimeEmbedding over the pipeline's fused float32 embedder states, or go back to the device mix.
      Driver only: the transformer takes the rows through its temb_from_host switch; the traces are released and the
      AdaLN table rows dropped so no row of the other mix is reused. A clip rendered under the host mix carries the
      suffix -hm (hex4s-n243-f8-e-s44-hm): same request, same noise, its own name.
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
import torch
from loguru import logger
from PIL import Image

from safetensors import safe_open

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import (
    FLASH_SIGMA_GRIDS,
    MiniMaxH3FlashPipeline,
    MiniMaxH3FlashTimeEmbedding,
)
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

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


TOKEN = re.compile(r"(w)?(h)?(ex4|mo|sc1|sc2|sc3)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45|46)(-r[1-9])?(-hm)?")  # task 1509: -r1 = the same request once more under its own name (a second warm call for the seconds; no row)
COLD_S = {107: 60.0, 124: 60.0, 243: 95.0, 362: 135.0}  # time a first clip of its kind must still have
WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 362: 50.0}


def _plan():
    """One dict per plan token: a clip (ex4s-n243-f6-e-s44, its warm-up wex4s-n243-f6-e-s44, the HyperFlow clip
    hex4s-n243-f8-e-s44) or a swap (swaph, swapf)."""
    todo = []
    for tok in PLAN:
        if tok in ("swaph", "swapf"):
            todo.append(dict(swap={"swaph": "hyperflow", "swapf": "flash"}[tok], toggle=None, name=f"{MODEL}-{tok}"))
            continue
        if tok in ("hostmix", "devmix"):
            todo.append(dict(swap=None, toggle=tok[:-3], warm=True, name=f"{MODEL}-{tok}"))
            continue
        m = TOKEN.fullmatch(tok)
        assert m, f"unknown clip {tok}"
        c = dict(swap=None, warm=bool(m.group(1)), hyper=bool(m.group(2)), scene=m.group(3), frames=int(m.group(4)), forwards=int(m.group(5)), mode=m.group(6), seed=int(m.group(7)), name=f"{MODEL}-{tok}")
        c.update(toggle=None, mix="host" if m.group(9) else "dev")
        assert c["hyper"] or c["mix"] == "dev", f"{tok}: the host mix arm is the 8-step HyperFlow adapter's"
        assert c["forwards"] == 8 if c["hyper"] else c["forwards"] in FLASH_SIGMA_GRIDS, f"{tok}: no grid of {c['forwards']} forwards"
        assert (c["scene"] != "ex4") == (c["mode"] == "t"), f"{tok}: the tracking shot and task 1525's scenes sc1..sc3 are text alone, the hedgehog has pictures"
        todo.append(c)
    mixes = [c for c in todo if c["toggle"]]
    assert not mixes or (FIRST == "hyperflow" and not any(c["swap"] for c in todo)), "hostmix / devmix: T1205_FIRST=hyperflow and no swap"
    return todo


def _kind(c):
    return (c["hyper"], c["scene"], c["mode"], c["frames"], c["forwards"], c["mix"])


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


MIX = {"on": False, "emb": None, "stats": False}


def _mix_stats(emb, t, r, out):
    """Beside the float64 rows: the same formula in float32 on host (not the device's own rows), once per process."""

    def e32(state, x):
        hidden = torch.nn.functional.silu(emb.project(x).float() @ state["linear_1.weight"].float().T + state["linear_1.bias"].float())
        return hidden @ state["linear_2.weight"].float().T + state["linear_2.bias"].float()

    a, b = e32(emb.time, t), e32(emb.endpoint, r)
    m32 = a + (b - a) * emb.gate
    m64 = out[:, : m32.shape[1]]
    top = m64.abs().amax(dim=1).clamp_min(1e-12)
    rec = {"kind": "hostmix-rows", "rows": int(out.shape[0]), "width": int(out.shape[1]), "gate": emb.gate, "freq_dim": emb.freq_dim}
    rec.update(t=[round(float(x), 4) for x in t.flatten()[:12]], r=[round(float(x), 4) for x in r.flatten()[:12]])
    rec.update(emb_t_absmax=float(a.abs().max()), emb_r_absmax=float(b.abs().max()), mix_absmax=float(m64.abs().max()))
    rec["host_f32_minus_f64_over_row_top_max"] = float(((m32 - m64).abs().amax(dim=1) / top).max())
    rec["sha256_rows"] = hashlib.sha256(np.ascontiguousarray(out.numpy()).tobytes()).hexdigest()[:16]
    _append("setup.jsonl", rec)
    logger.info(f"T1205 host mix rows: {json.dumps(rec)}")


def _install_mix(pipeline):
    """Once per process: the pipeline's time-row hook goes through the host float64 mix while MIX['on'] is set."""
    rows0 = pipeline._timestep_rows

    def rows(timestep, endpoint):
        if not MIX["on"]:
            return rows0(timestep, endpoint)
        assert endpoint is not None, "the 8-step adapter gives every forward its endpoint"
        emb = MIX["emb"]
        if emb is None:
            states = pipeline._time_embedder_states  # the fused float32 weights the device embedders were loaded from
            w1, w2 = states["time_embedder"]["linear_1.weight"], states["time_embedder"]["linear_2.weight"]
            emb = MIX["emb"] = MiniMaxH3FlashTimeEmbedding(
                time=states["time_embedder"],
                endpoint=states["endpoint_time_embedder"],
                gate=float(pipeline.hyperflow.gate),
                width=int(w2.shape[0]),
                freq_dim=int(w1.shape[1]),
            )
        out = emb(timestep, endpoint)
        if not MIX["stats"]:
            MIX["stats"] = True
            try:
                _mix_stats(emb, timestep, endpoint, out)
            except Exception as e:  # noqa: BLE001 - the clip matters more than this record
                logger.info(f"T1205 host mix rows: no record ({type(e).__name__}: {e})")
        return out, None

    pipeline._timestep_rows = rows


def _host_mix(pipeline, on):
    """The two-time mix on host in float64 (on) or on device as served (off), from the next request on."""
    t0 = time.perf_counter()
    assert type(pipeline).__name__ == "MiniMaxH3TurboPipeline" and pipeline.hyperflow is not None, type(pipeline).__name__
    pipeline._release_denoise_traces()  # as the tree does on a Sol-schedule change; the audio trace stays
    for state in (*pipeline._buckets.values(), pipeline._request_state):
        state.warm = False
    plan = getattr(pipeline, "_adaln_plan", None)
    dropped = None
    if plan is not None:
        dropped = len(plan.segments)
        plan.segments = []  # no table row written under the other mix is reused
    pipeline._transformer.temb_from_host = bool(on)
    MIX["on"], MIX["stats"] = bool(on), False
    rec = {"kind": "mix", "to": "host" if on else "dev", "adaln_segments_dropped": dropped, "temb_from_host": pipeline._transformer.temb_from_host}
    rec.update(two_time=pipeline._transformer.two_time is not None, gate=float(pipeline.hyperflow.gate), seconds=round(time.perf_counter() - t0, 1))
    _append("setup.jsonl", rec)
    logger.info(f"T1205 mix: {json.dumps(rec)} ({_left():.0f} s left)")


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
    out = pipeline(CASES[scene]["video_prompt"], seed=seed, on_event=on_event, **steps_kw, **pics, **REQUEST)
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
        "mix": c["mix"],
        "temb_from_host": bool(getattr(pipeline._transformer, "temb_from_host", False)),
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
        # task 1509 arm O2 (RULE-1509.txt): the author's padded lengths. T1509_DROP_RUNG names the bucket-ladder rung the request
        # lands on in arm O (76800 for the 243-frame 1344x768 text request); with it dropped the request is padded one rung longer.
        drop = {int(x) for x in os.environ.get("T1509_DROP_RUNG", "").split(",") if x}
        ladder = {"bucket_ladder": tuple(r for r in pm.MINIMAX_H3_BUCKET_LADDER_4X8 if r not in drop)} if drop else {}
        pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH, **ladder)
    live = FIRST
    mix = "dev"
    if any(c["toggle"] for c in todo):
        _install_mix(pipeline)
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
    shape_frames = None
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
            if c["toggle"]:
                # redone in every process: the clips after it need it
                if all((ROOT / f"{x['name']}.mp4").exists() for x in todo[i + 1 :] if not x["warm"]):
                    continue
                if c["toggle"] != mix:
                    _host_mix(pipeline, c["toggle"] == "host")
                    mix = c["toggle"]
                    grids.clear()  # the table rows went with the other mix
                continue
            frames, kind = c["frames"], _kind(c)
            assert c["hyper"] == (live == "hyperflow"), f"{name}: the live model is {live}"
            assert c["mix"] == mix, f"{name}: the live mix is {mix}"
            if c["warm"]:
                # rendered again in every process, before the first row clip of its kind that is still to make
                later = []
                for x in todo[i + 1 :]:
                    if x["swap"] or x["toggle"]:
                        break
                    if not x["warm"] and _kind(x) == kind:
                        later.append(x)
                if kind in seen or all((ROOT / f"{x['name']}.mp4").exists() for x in later):
                    continue
            elif (ROOT / f"{name}.mp4").exists():
                continue
            if c["hyper"] and shape_frames not in (None, frames):
                # task 1509, job 005: the 8-step pipeline's audio decoder refuses a new shape while a trace of another
                # shape is live ("audio CCL is not prepared for this decoder/shape"): release, as a swap does
                pipeline.release_traces()
                for state in (*pipeline._buckets.values(), pipeline._request_state):
                    state.warm = False
                seen.clear()
                _append("setup.jsonl", {"kind": "frames-change", "from": shape_frames, "to": frames})
            shape_frames = frames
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
