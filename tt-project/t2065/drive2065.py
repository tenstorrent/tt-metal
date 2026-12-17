# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Task 2065: task 2058's driver (tt-project/t2058/drive2058.py), copied with three changes: a plan token may
name its arm ("<arm>:<token>"), the arms are nosink / sink / default (BATCH_ARMS: his Sol settings without and with
H3_SOL_SINKS=1, and no Sol key at all), and a clip row records the Sol keys and schedule in force. Only
T2065_STACK=ours with T2065_MODEL=hf is used here; the tree is the head to be pushed. The rest is task 2058's text.

Task 2058: one driver for both trees, kept outside them (no file is written into either tree).

T2065_STACK=his  : tt-metal main a1a797985f28 (Parshwa's changes 69002, 69403, 69404), unchanged. The pipeline is
                   built the way his bench and his turbo test build it; `sol_kwargs_from_env()` / `MiniMaxH3SolConfig
                   .from_env()` decide the arm. Every row of this stack is a PROXY for Console's deployment.
T2065_STACK=ours : ltx-rt tip 0f426385c2fe, built the way task 2056's driver builds it (serving's ladder for Flash).
T2065_MODEL=flash (6 forwards) | hf (HyperFlow, 8 forwards). The forward count is passed explicitly.

Differences from his own runs, named in the report: `warmup=False` (the constructor's warm-up walk does not fit a
570 s job; the first clip of each length and kind in a process is the warm-up, seed 41, and gives no seconds row),
and the mp4 is written by this driver from the raw frames (libx264 ultrafast, crf 20) for both stacks.

A clip whose json exists is skipped, so a job resumes. Plan tokens: <case>-n<frames>-<t|i|e>-s<seed>
(t text, i start picture only, e first + last picture).
"""

import faulthandler
import hashlib
import json
import os
import signal
import statistics
import sys
import threading
import time
from glob import glob
from pathlib import Path

import _thread
import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

STACK = os.environ.get("T2065_STACK", "his")
MODEL = os.environ.get("T2065_MODEL", "flash")
TASK = os.environ.get("T2065_TASK", "t2va")  # ref2va (task 2064): the reference weights, kinds r and v
ROOT = Path(os.environ.get("T2065_ROOT", "t2065-out"))
KEEP = Path(os.environ.get("T2065_KEEP") or ROOT)
LABEL = os.environ.get("T2065_LABEL", "x")
JOB = os.environ.get("T2065_JOB", "x")
# task 2065: a plan token may be "<arm>:<token>"; the arm's Sol keys (BATCH_ARMS) are then set per request, the
# arms run as blocks on one model load and each block starts with its own untimed seed-41 clip (a changed Sol
# schedule releases the denoise traces, so the first clip of a block recaptures)
_PLAN = [t for t in os.environ.get("T2065_PLAN", "").split(",") if t]
PLAN_ARMS = [t.split(":")[0] if ":" in t else None for t in _PLAN]
PLAN = [t.split(":")[-1] for t in _PLAN]
DEADLINE = float(os.environ.get("T2065_DEADLINE", "0") or 0) or time.time() + 500
STOP_FILE = Path(os.environ.get("T2065_STOP_FILE") or (ROOT / "stop-request"))
WIDTH, HEIGHT, FPS = 1344, 768, 24
FORWARDS = {"flash": 6, "hf": 8}[MODEL]
STILLS = (0, 8, 24, 120)
_STOP = {"armed": True, "why": None}
_NOISE = []

if STACK == "ours" and MODEL == "hf":
    from models.tt_dit.utils.test import ring_params

    _MESHES = [
        pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
    ]
else:
    _MESHES = GALAXY_MESHES[:1]

_randn = torch.randn


def _randn_logged(*args, **kwargs):
    out = _randn(*args, **kwargs)
    if kwargs.get("generator") is not None:
        data = out.detach().to(torch.float32).cpu().numpy().tobytes()
        _NOISE.append({"shape": list(out.shape), "sha": hashlib.sha256(data).hexdigest()[:16]})
    return out


torch.randn = _randn_logged


class OutOfTime(Exception):
    pass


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
                _STOP["why"] = "stop file"
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:
                _thread.interrupt_main()
            time.sleep(2.0)
        time.sleep(0.1)


def _left():
    return DEADLINE - time.time()


_HWMON = [Path(p).parent for p in glob("/sys/class/hwmon/hwmon*/name") if Path(p).read_text().strip() == "blackhole"]


def _watts():
    vals = []
    for d in _HWMON:
        try:
            vals.append(int((d / "power1_input").read_text()) / 1e6)
        except (OSError, ValueError):
            pass
    return vals


class _Power(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self._halt = [], threading.Event()

    def run(self):
        while not self._halt.is_set():
            vals = _watts()
            if vals:
                self.rows.append((time.time(), sum(vals) / len(vals), max(vals)))
            self._halt.wait(1.0)

    def summary(self, lo=None, hi=None):
        self._halt.set()
        rows = [r for r in self.rows if (lo is None or r[0] >= lo) and (hi is None or r[0] <= hi)] or self.rows
        if not rows:
            return None
        return {
            "chips": len(_HWMON),
            "samples": len(rows),
            "w_chip_mean": round(sum(r[1] for r in rows) / len(rows), 1),
            "w_chip_peak_mean": round(max(r[1] for r in rows), 1),
            "w_chip_max": round(max(r[2] for r in rows), 1),
        }


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:6]:
        key, _, rest = line.partition(":")
        mem[key] = int(rest.split()[0]) // 1024
    clk = []
    for p in glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            clk.append(int(Path(p).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return {
        "box": "blx04",
        "load1": os.getloadavg()[0],
        "mem_available_mb": mem.get("MemAvailable"),
        "mem_free_mb": mem.get("MemFree"),
        "aiclk_min": min(clk) if clk else None,
        "aiclk_max": max(clk) if clk else None,
    }


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _say(text):
    print(f"T2065 {time.strftime('%H:%M:%S')} {text}", flush=True)


NAMES = (
    "MINIMAX_H3_SOL_ATTN MINIMAX_H3_SOL_TAU MINIMAX_H3_SOL_SINK MINIMAX_H3_SOL_PREFIX MINIMAX_H3_SOL_LENGTH_TENSOR "
    "MINIMAX_H3_SOL_K_CHUNK MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_DIT_FSDP "
    "MINIMAX_H3_TOPOLOGY MINIMAX_H3_MODEL_PATH MINIMAX_H3_FLASH_PATH MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_AUDIO_T_SHARD "
    "MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_WARMUP_SKIP_DECODE_WARM TT_DIT_HOST_WEIGHT_CACHE H3_SOL_ATTN H3_SOL_TAU "
    "H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_DENSE_BLOCKS H3_SOL_SINKS TT_DIT_CACHE_DIR TT_METAL_HOME TT_METAL_CACHE "
    "LTX_TRACED TT_METAL_OPERATION_TIMEOUT_SECONDS"
).split()


def _switches():
    return {k: os.environ[k] for k in NAMES if k in os.environ}


# r: picture references (the first and the last picture as plain references); v: first + last with a voice (the
# two pictures anchored and a sound reference: our tree only, the proxy has no anchored reference picture)
KINDS = {
    "t": "text",
    "i": "start picture",
    "e": "first+last",
    "r": "picture references",
    "v": "first+last with a voice",
}


def _refs(kind, pictures):
    from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio

    first, last = pictures["image"], pictures["last_image"]
    if kind == "r":
        return [MiniMaxH3Reference(image=first), MiniMaxH3Reference(image=last)]
    wave_, rate = decode_reference_audio(os.environ["T2065_VOICE"])  # (channels, samples), the file's own rate
    return [
        MiniMaxH3Reference(image=first, anchor="first"),
        MiniMaxH3Reference(image=last, anchor="last"),
        MiniMaxH3Reference(audio=wave_, sample_rate=rate),
    ]


def _parse(token):
    case, frames, kind, seed = token.split("-")
    assert frames[0] == "n" and kind in KINDS and seed[0] == "s", token
    assert (kind in "rv") == (TASK == "ref2va"), (token, TASK)
    return case, int(frames[1:]), kind, int(seed[1:])


def _forget(pipeline):  # kept prompt and picture encodes are cleared before every clip (our tree keeps them)
    done = []
    for name in ("_prompt_reuse", "_keyframe_reuse", "_reference_rows"):
        store = getattr(pipeline, name, None)
        if hasattr(store, "clear"):
            store.clear()
            done.append(name)
    return done


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t2065 writes no cache leaf into another task's cache: {cache_dir} lacks {key}")


def _serve_ladder(pipeline):  # serving's rung rule for a bucketed job (task 2052's), as task 2056's driver has it
    ladder, sp, step = pipeline.bucket_ladder, pipeline.sp_factor, 2048
    if pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length and not step % (sp * 32):
        top = min(131072, ladder[-1])
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))
    return list(pipeline.bucket_ladder)


def _build(mesh_device):
    info = {}
    if STACK == "his":
        from models.tt_dit.models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig

        if MODEL == "flash":
            from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import (
                FLASH_REPO_ID,
                FLASH_SNAPSHOT,
                FLASH_SUBFOLDERS,
                MiniMaxH3FlashPipeline,
            )
            from models.tt_dit.pipelines.minimax_h3.weights_minimax_h3 import resolve_snapshot
            from models.tt_dit.tests.models.minimax_h3.common_av import sol_kwargs_from_env

            flash_dir = resolve_snapshot(FLASH_REPO_ID, FLASH_SUBFOLDERS[TASK], **FLASH_SNAPSHOT)
            sol_kwargs = sol_kwargs_from_env()
            info = {
                "flash_dir": str(flash_dir),
                "sol_config": repr(sol_kwargs.get("sol_config")),
                "sol_kwargs": sorted(sol_kwargs),
            }
            pipeline = MiniMaxH3FlashPipeline.create_pipeline(
                mesh_device=mesh_device,
                weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
                flash_path=flash_dir,
                task=TASK,
                dit_fsdp=None if TASK == "ref2va" else False,  # as his bench test builds it
                vae_output_type="yuv420",
                warmup=False,
                **sol_kwargs,
            )
        else:
            from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3HyperFlowPipeline

            cfg = MiniMaxH3SolConfig.from_env()
            sol_kwargs = {"dynamic_length": False, "trace_denoise": False} if cfg else {}
            info = {"sol_config": repr(cfg), "sol_kwargs": sorted(sol_kwargs)}
            pipeline = MiniMaxH3HyperFlowPipeline.create_pipeline(
                mesh_device=mesh_device,
                weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                task="t2va",
                dit_fsdp=False,
                vae_output_type="yuv420",
                lora_path=os.environ["T2065_ADAPTER"],
                video_shift=None,
                audio_shift=None,
                warmup=False,
                sol_config=cfg,
                **sol_kwargs,
            )
        return pipeline, info
    from models.tt_dit.utils import cache

    if os.environ.get("T2065_NO_LEAF", "1") == "1":
        cache._publish_cache = _no_leaf
    common = dict(mesh_device=mesh_device, vae_output_type="yuv420", warmup=False, dit_fsdp=False)
    if MODEL == "flash":
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf

        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            **common,
            weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
            task=TASK,
            flash_path=os.environ["T2065_FLASH"],
        )
        info["ladder"] = _serve_ladder(pipeline)
    else:
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt

        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
            **common,
            weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va",
            lora_path=os.environ["T2065_ADAPTER"],
            lora_strength=1.0,
        )
    return pipeline, info


def _simple(obj, limit=60):
    out = {}
    for k, v in sorted(getattr(obj, "__dict__", {}).items()):
        if isinstance(v, (bool, int, float, type(None))) or (isinstance(v, str) and len(v) <= 200):
            out[k] = v
        elif isinstance(v, (tuple, list)) and len(v) <= 16 and all(isinstance(x, (bool, int, float, str)) for x in v):
            out[k] = list(v)
        elif "sol" in k.lower() or "config" in k.lower():
            out[k] = repr(v)[:400]
        if len(out) >= limit:
            break
    return out


def _pins(pipeline):
    """What this arm loaded, for the settings table: class, source file, build, attributes (never fails a job)."""
    pins = {}
    try:
        import inspect

        import ttnn

        cls = type(pipeline)
        pins["pipeline_class"] = f"{cls.__module__}.{cls.__qualname__}"
        pins["pipeline_file"] = inspect.getsourcefile(cls)
        pins["ttnn_file"] = getattr(ttnn, "__file__", "")
        pins["python"] = sys.version.split()[0]
        pins["torch"] = torch.__version__
        pins["pipeline_attrs"] = _simple(pipeline)
        for name in ("transformer", "_transformer", "dit", "sol_config", "_sol_config", "scheduler"):
            obj = getattr(pipeline, name, None)
            if obj is not None:
                pins[f"{name}_class"] = f"{type(obj).__module__}.{type(obj).__qualname__}"
                pins[f"{name}_attrs"] = _simple(obj, 40)
    except Exception as e:
        pins["pins_error"] = f"{type(e).__name__}: {e}"[:300]
    return pins


def _render(pipeline, prompt, pics, frames, seed):
    marks, steps, lines = {}, [], []

    def on_event(ev):
        now = time.time()
        what = type(ev).__name__
        if what == "DenoiseStep":
            steps.append({"step": ev.step, "total": ev.total, "sigma": float(ev.sigma), "t": now})
        elif hasattr(ev, "name"):
            marks.setdefault(f"{ev.name}:{'start' if what == 'SectionStart' else 'end'}", []).append(now)

    def sink(message):
        text = message.record["message"]
        if len(lines) < 12 and ("sol" in text.lower() or "sparse" in text.lower()):
            lines.append(text[:220])

    forgot = _forget(pipeline)
    del _NOISE[:]
    host = _host()
    power = _Power()
    power.start()
    handle = logger.add(sink, level="INFO")
    t0 = time.time()
    try:
        out = pipeline(
            prompt,
            on_event=on_event,
            **pics,
            num_frames=frames,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=FORWARDS + 1,
            seed=seed,
        )
        video = out.video
        video = video.result() if hasattr(video, "result") else video
    finally:
        t1 = time.time()
        logger.remove(handle)
        power._halt.set()
    sections = {}
    for key, starts in marks.items():
        name, _, edge = key.rpartition(":")
        if edge == "start":
            ends = marks.get(f"{name}:end", [])
            sections[name] = [round(e - s, 3) for s, e in zip(starts, ends)]
    rel = [round(s["t"] - t0, 3) for s in steps]
    gaps = [round(b - a, 3) for a, b in zip(rel, rel[1:])]
    lo = (marks.get("denoising:start") or [None])[0]
    hi = (marks.get("denoising:end") or [None])[-1]
    return {
        "out": out,
        "video": np.ascontiguousarray(video),
        "call_s": round(t1 - t0, 3),
        "t0": t0,
        "t1": t1,
        "sections": sections,
        "step_end_rel": rel,
        "step_gaps": gaps,
        "forward_s": round(statistics.median(gaps[1:] or gaps), 3) if gaps else None,
        "steps_seen": len(steps),
        "sigmas": [round(s["sigma"], 5) for s in steps],
        "noise": list(_NOISE),
        "host": host,
        "forgot": forgot,
        "power_denoise": power.summary(lo, hi),
        "sol_lines": lines,
    }


def _write_mp4(video, path):
    import av

    container = av.open(str(path), mode="w", format="mp4")
    stream = container.add_stream("libx264", rate=FPS)
    stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
    stream.options = {"preset": "ultrafast", "crf": "20"}
    stream.thread_type = "AUTO"
    for plane in video:
        for packet in stream.encode(av.VideoFrame.from_ndarray(plane, format="yuv420p")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _stills(video, name):
    import av

    paths = []
    for idx in sorted(set(i for i in STILLS if i < len(video)) | {len(video) - 1}):
        path = KEEP / f"{name}-f{idx:03d}.png"
        av.VideoFrame.from_ndarray(video[idx], format="yuv420p").to_image().save(path)
        paths.append(str(path))
    return paths


def _clip(pipeline, token, cases, pictures, state):
    case_id, frames, kind, seed = _parse(token)
    name = f"{LABEL}-{token}"
    if (ROOT / f"{name}.json").exists():
        _say(f"clip {name}: on disk, skipped")
        return
    prompt = cases[case_id]["video_prompt"]
    if kind in "rv":
        pics = {"references": _refs(kind, pictures)}
    else:
        pics = {} if kind == "t" else {"image": pictures["image"]}
    if kind == "e":
        pics["last_image"] = pictures["last_image"]
    shape = (frames, kind)
    cold = shape not in state["warm"]
    need = (120.0 if cold else state.get("last_s", 30.0) * (2 if cold else 1)) + 15.0
    if _left() < need:
        raise OutOfTime(f"{_left():.0f} s left, {name} needs {need:.0f} s")
    if cold and seed != 41:
        # a resumed job: the warm-up clip of this length and kind is on disk, so render it again, unsaved
        r = _render(pipeline, prompt, pics, frames, 41)
        state["decodes"] += 1
        _say(f"warm-up {LABEL} n{frames} {kind}: call {r['call_s']} s (no row), {_left():.0f} s left")
        del r
        if _left() < state.get("last_s", 30.0) + 15.0:
            state["warm"].add(shape)
            raise OutOfTime(f"{_left():.0f} s left after the warm-up of {name}")
    r = _render(pipeline, prompt, pics, frames, seed)
    t1 = time.time()
    video, out = r.pop("video"), r.pop("out")
    assert video.dtype == np.uint8 and video.shape == (frames, HEIGHT * 3 // 2, WIDTH), (video.dtype, video.shape)
    (ROOT / "frames").mkdir(exist_ok=True)
    raw = ROOT / "frames" / f"{name}.yuv"
    video.tofile(str(raw) + ".tmp")
    os.replace(str(raw) + ".tmp", raw)
    audio = {}
    try:
        wave = out.audio[0].detach().float().cpu().numpy()
        np.save(ROOT / f"{name}.audio.npy", wave)
        audio = {"audio_shape": list(wave.shape), "sampling_rate": int(out.sampling_rate)}
    except Exception as e:  # the sound is kept where the output has it in this form
        audio = {"audio_error": f"{type(e).__name__}: {e}"[:200]}
    t2 = time.time()
    _write_mp4(video, KEEP / f"{name}.mp4.tmp")
    os.replace(KEEP / f"{name}.mp4.tmp", KEEP / f"{name}.mp4")
    t3 = time.time()
    stills = _stills(video, name)
    seq = getattr(pipeline, "last_seq_len", None)
    timed = not cold and seed != 41
    row = {
        "name": name,
        "label": LABEL,
        "stack": STACK,
        "baseline_role": "proxy for Console (identity unverified)" if STACK == "his" else "ours",
        "model": MODEL,
        "job": JOB,
        "token": token,
        "case": case_id,
        "frames": frames,
        "kind": KINDS[kind],
        "task": TASK,
        "seed": seed,
        "forwards": FORWARDS,
        "timed": timed,
        "decodes_before": state["decodes"],
        **r,
        "export_s": round(t3 - t2, 3),
        "raw_write_s": round(t2 - t1, 3),
        "padded": getattr(seq, "padded", None),
        "logical": getattr(seq, "logical", None),
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12],
        "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
        "luma_raw": [round(float(v), 4) for v in video[:, :HEIGHT, :].mean(axis=(1, 2))],
        "clip": str(KEEP / f"{name}.mp4"),
        "stills": stills,
        "sha": os.environ.get("T2065_SHA", ""),
        "leaf_note": os.environ.get("T2065_LEAF_NOTE", ""),
        "sol_keys": {k: os.environ[k] for k in SOL_KEYS if k in os.environ},
        "sol": repr(getattr(pipeline, "_sol_schedule", None))[:300],
        **audio,
    }
    (ROOT / f"{name}.json").write_text(json.dumps(row) + "\n")
    short = {k: v for k, v in row.items() if k not in ("luma_raw", "stills", "step_end_rel", "sigmas")}
    _append(ROOT / "results.jsonl", short)
    state["warm"].add(shape)
    state["decodes"] += 1
    state["last_s"] = time.time() - r["t0"]
    print(
        "T2065 ROW "
        + json.dumps(
            {
                k: short[k]
                for k in (
                    "name",
                    "stack",
                    "model",
                    "kind",
                    "frames",
                    "seed",
                    "timed",
                    "call_s",
                    "forward_s",
                    "steps_seen",
                    "sections",
                    "export_s",
                    "padded",
                    "noise",
                    "host",
                    "power_denoise",
                    "job",
                )
            }
        ),
        flush=True,
    )
    _say(f"clip {name}: call {row['call_s']} s, timed {timed}, {_left():.0f} s left")


# 10 at once (update of 04:34 PST 12-17): the arm's requests are queued at once and one worker calls the pipeline back
# to back; hash and export on one host thread behind it; no server. Both arms of the pair in one job on one model load:
# our tree reads its Sol keys per request (pipeline_minimax_h3.py _requested_sol_schedule), so the arm is set before
# its calls. Per arm one untimed clip (seed 41), then N requests from the plan's seed; the clock starts at the first.
BATCH = int(os.environ.get("T2065_BATCH", "0") or 0)
_HIS = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.25", "H3_SOL_DENSE_STEPS": "0", "H3_SOL_DENSE_LAYERS": "0"}
BATCH_ARMS = {
    "nosink": dict(_HIS),  # arm A: his Sol settings without the key (HyperFlow's preset: no sinks)
    "sink": dict(_HIS, H3_SOL_SINKS="1"),  # arm B: the key on (the proxy tree's schedule)
    "default": {},  # no Sol key at all: the default path
}
SOL_KEYS = (
    "H3_SOL_ATTN",
    "H3_SOL_TAU",
    "H3_SOL_DENSE_STEPS",
    "H3_SOL_DENSE_LAYERS",
    "H3_SOL_DENSE_BLOCKS",
    "H3_SOL_SINKS",
)


def _set_arm(arm):
    global LABEL
    for k in SOL_KEYS:
        os.environ.pop(k, None)
    os.environ.update(BATCH_ARMS[arm])
    LABEL = arm
    _say(f"arm {arm}: Sol keys {({k: os.environ[k] for k in SOL_KEYS if k in os.environ})}")


def _ready(video, name, b0):  # host thread of a batch clip: hash, then the same export as the single-clip rows
    t = time.time()
    sha = hashlib.sha256(video.tobytes()).hexdigest()
    te = time.time()
    _write_mp4(video, KEEP / f"{name}.mp4.tmp")
    os.replace(KEEP / f"{name}.mp4.tmp", KEEP / f"{name}.mp4")
    now = time.time()
    return {
        "frames_sha256": sha,
        "export_s": round(now - te, 3),
        "host_s": round(now - t, 3),
        "ready_s": round(now - b0, 3),
        "clip": str(KEEP / f"{name}.mp4"),
    }


def _run_batch(mesh_device, cases, pictures):
    from concurrent.futures import ThreadPoolExecutor

    assert STACK == "ours" and len(PLAN) == 1, (STACK, PLAN)
    case_id, frames, kind, first = _parse(PLAN[0])
    arms = [a for a in os.environ["T2065_BATCH_ARMS"].split(",") if a]
    est = dict(zip(arms, (float(v) for v in os.environ["T2065_BATCH_EST"].split(","))))
    tag = f"{LABEL}-{case_id}-n{frames}-{kind}"
    path = ROOT / "batch.jsonl"
    _say(f"{tag}: batch of {BATCH}, arms {arms}, {_left():.0f} s left")
    t0 = time.time()
    pipeline, info = _build(mesh_device)
    load_s = round(time.time() - t0, 1)
    _append(
        ROOT / "setup.jsonl",
        {
            "job": JOB,
            "label": LABEL,
            "batch": tag,
            "stack": STACK,
            "model": MODEL,
            "task": TASK,
            "load_s": load_s,
            **info,
            "switches": _switches(),
            "mesh": str(mesh_device.shape),
            "sha": os.environ.get("T2065_SHA", ""),
            "pins": _pins(pipeline),
            "host": _host(),
        },
    )
    n = BATCH

    def cost(k):  # per arm: the untimed clip, then k requests
        return sum(45.0 + 1.05 * k * est[a] + 5.0 for a in arms)

    while n > 5 and cost(n) > _left() - 15.0:
        n -= 1
    _say(f"load {load_s} s, {info}, {_left():.0f} s left: {n} requests an arm, estimated {cost(n):.0f} s")
    if cost(n) > _left() - 15.0:
        raise OutOfTime(f"{_left():.0f} s left, {tag} needs {cost(n):.0f} s at 5 requests an arm")
    prompt = cases[case_id]["video_prompt"]
    pics = {} if kind == "t" else {"image": pictures["image"]}
    if kind == "e":
        pics["last_image"] = pictures["last_image"]
    keys = ("call_s", "forward_s", "step_gaps", "step_end_rel", "sections", "steps_seen", "noise", "host", "forgot")
    for arm in arms:
        for k in SOL_KEYS:
            os.environ.pop(k, None)
        os.environ.update(BATCH_ARMS[arm])
        r = _render(pipeline, prompt, pics, frames, 41)
        sol = repr(getattr(pipeline, "_sol_schedule", None))[:300]
        _append(
            path,
            {"row": "warm", "tag": tag, "arm": arm, "job": JOB, "sol": sol, "sol_lines": r["sol_lines"][:4]}
            | {k: r[k] for k in keys},
        )
        _say(f"{tag} {arm}: untimed clip {r['call_s']} s, forward {r['forward_s']} s, sol {sol}, {_left():.0f} s left")
        del r
        pool, futs, rows = ThreadPoolExecutor(1), [], []
        b0 = time.time()
        for seed in range(first, first + n):
            if _left() < est[arm] + 12.0:
                raise OutOfTime(f"{_left():.0f} s left inside the batch of {tag} {arm}: the batch is void")
            r = _render(pipeline, prompt, pics, frames, seed)
            video = r.pop("video")
            r.pop("out")
            assert video.dtype == np.uint8 and video.shape == (frames, HEIGHT * 3 // 2, WIDTH), video.shape
            futs.append((seed, pool.submit(_ready, video, f"{tag}-{arm}-s{seed}", b0)))
            row = {"row": "clip", "tag": tag, "arm": arm, "job": JOB, "seed": seed}
            row |= {"start_s": round(r["t0"] - b0, 3), "dev_end_s": round(r["t1"] - b0, 3)}
            row |= {k: r[k] for k in keys} | {"power_denoise": r["power_denoise"]}
            rows.append(row)
            _append(path, row)
            del r, video
        dev_s = rows[-1]["dev_end_s"]
        ready = [{"row": "ready", "tag": tag, "arm": arm, "job": JOB, "seed": seed, **f.result()} for seed, f in futs]
        pool.shutdown()
        for row in ready:
            _append(path, row)
        calls = [row["call_s"] for row in rows]
        sec = {}
        for name in sorted({k for row in rows for k in row["sections"]}):
            sec[name] = round(statistics.mean(sum(row["sections"].get(name, [0])) for row in rows), 3)
        out = {
            "row": "batch",
            "tag": tag,
            "arm": arm,
            "job": JOB,
            "model": MODEL,
            "kind": KINDS[kind],
            "frames": frames,
            "requests": n,
            "seeds": [first, first + n - 1],
            "dev_s": dev_s,
            "ready_s": ready[-1]["ready_s"],
            "dev_per_clip_s": round(dev_s / n, 3),
            "ready_per_clip_s": round(ready[-1]["ready_s"] / n, 3),
            "call_mean_s": round(statistics.mean(calls), 3),
            "call_min_s": min(calls),
            "call_max_s": max(calls),
            "between_calls_s": round((dev_s - sum(calls)) / n, 3),
            "forward_s": round(statistics.mean(row["forward_s"] for row in rows), 3),
            "sections_mean_s": sec,
            "export_mean_s": round(statistics.mean(row["export_s"] for row in ready), 3),
            "host_mean_s": round(statistics.mean(row["host_s"] for row in ready), 3),
            "sol": sol,
            "switches": {k: os.environ.get(k) for k in SOL_KEYS if k in os.environ},
            "path": "driver queue: the arm's requests are queued at once and one worker calls the pipeline back to "
            "back; hash and export on one host thread behind it; no server",
            **_host(),
        }
        _append(path, out)
        print("T2065 BATCH " + json.dumps(out), flush=True)
    (ROOT / "done").write_text(f"{JOB}\n")


def _run(mesh_device):
    cases = json.loads(Path(os.environ["T2065_CASES"]).read_text())
    pictures = {}
    if any(_parse(t)[2] != "t" for t in PLAN):
        for key, env in (("image", "T2065_FRAME"), ("last_image", "T2065_END")):
            pictures[key] = Image.open(os.environ[env]).convert("RGB")
            assert pictures[key].size == (WIDTH, HEIGHT), pictures[key].size
    if BATCH:
        return _run_batch(mesh_device, cases, pictures)
    todo = [(a, t) for a, t in zip(PLAN_ARMS, PLAN) if not (ROOT / f"{a or LABEL}-{t}.json").exists()]
    _say(f"{LABEL} ({STACK} {MODEL}): plan {len(PLAN)} clips, {len(todo)} to do, {_left():.0f} s left")
    if not todo:
        (ROOT / "done").write_text("all on disk\n")
        return
    t0 = time.time()
    pipeline, info = _build(mesh_device)
    load_s = round(time.time() - t0, 1)
    _append(
        ROOT / "setup.jsonl",
        {
            "job": JOB,
            "label": LABEL,
            "stack": STACK,
            "model": MODEL,
            "task": TASK,
            "load_s": load_s,
            **info,
            "switches": _switches(),
            "mesh": str(mesh_device.shape),
            "sha": os.environ.get("T2065_SHA", ""),
            "pins": _pins(pipeline),
            "host": _host(),
            "watts_idle": _watts()[:4],
        },
    )
    _say(f"load {load_s} s, {info}, {_left():.0f} s left")
    state = {"warm": set(), "decodes": 0}
    arm_now = None
    for arm, token in todo:
        if arm is not None and arm != arm_now:
            _set_arm(arm)
            state["warm"].clear()
            arm_now = arm
        _clip(pipeline, token, cases, pictures, state)
    (ROOT / "done").write_text(f"{JOB}\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2065(mesh_device, reset_seeds):
    for _s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(_s, _term)
    faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
    threading.Thread(target=_watch_stop_file, daemon=True).start()
    ROOT.mkdir(parents=True, exist_ok=True)
    KEEP.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        _STOP["armed"] = False
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        _say(f"stop: {type(e).__name__}: {e}")
    finally:
        _STOP["armed"] = False


# READY2065
