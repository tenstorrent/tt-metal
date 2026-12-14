"""Task 1899 arm M: tt-metal main's LightX2V (Turbo) pipeline, built and called the way TT Console's runner does
(tt-media-server _MiniMaxH3Runner: task t2va, dit_fsdp off on Blackhole, no trace or bucket switch, no step count,
adapter strength 1.0, yuv420 output), timed per stage with the pipeline's own on_event sections.

One worker process, one load, then the clips of the plan (T1899_PLAN, the same format as arm S). Console warms every
shape when the pipeline is made; here warmup is off and the first clip of the process pays the first-use costs: it is
recorded as its own row. No tree file is changed and no large leaf is written (a missing leaf stops the job).
Rows go to results.jsonl in T1899_ROOT; rows1899.py reads them.
"""
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1899_ROOT"])
DEADLINE = float(os.environ["T1899_DEADLINE"])
PLAN = json.loads(Path(os.environ["T1899_PLAN"]).read_text())
ADAPTER = os.environ["T1899_ADAPTER"]
JOB = os.environ.get("T1899_JOB", "")
FRAMES, H, W = 243, 768, 1344
ATTRS = ("task", "video_shift", "audio_shift", "trace_denoise", "bucket_denoise", "dynamic_length", "agmm_mode",
         "trace_audio", "vae_output_type", "dit_fsdp", "lora_strength", "coresident", "vae_residency_mode")  # fmt: skip


class Stop(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _plain(v):
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    return str(v)


def _aiclk():
    vals = []
    for p in Path("/sys/class/tenstorrent").glob("*/tt_aiclk"):
        try:
            vals.append(int(p.read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return [min(vals), max(vals), len(vals)] if vals else None


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        if k in ("MemAvailable", "MemFree"):
            mem[k] = int(v.split()[0]) // 1024
    return {"load1": os.getloadavg()[0], "mem_available_mb": mem.get("MemAvailable"), "aiclk": _aiclk()}


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_"))}


loads = []
_orig_load_model = cache.load_model


def _load_model(tt_model, **kw):
    subfolder = kw.get("subfolder", "")
    big = subfolder.startswith(("transformer", "text_encoder"))
    if not big or tt_model.is_loaded() or kw.get("get_torch_state_dict") is None or not kw.get("create_cache", True):
        return _orig_load_model(tt_model, **kw)
    cache_dir = cache.model_cache_dir(
        model_name=kw["model_name"], subfolder=subfolder, parallel_config=kw["parallel_config"], mesh_shape=kw["mesh_shape"],
        mesh_device=kw["mesh_device"], dtype=kw.get("dtype", "bf16"), is_fsdp=kw.get("is_fsdp", False), required=False,
    )  # fmt: skip
    if cache_dir is None or not cache._cache_is_complete(cache_dir):
        raise RuntimeError(f"T1899 M: no complete leaf for '{subfolder}' at '{cache_dir}'; this job converts nothing")
    t0 = time.perf_counter()
    out = _orig_load_model(tt_model, **kw)
    rec = {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "seconds": round(time.perf_counter() - t0, 1)}
    loads.append(rec)
    logger.info(f"T1899 M load: {json.dumps(rec)}")
    return out


def _text(spec):
    return Path(spec[1:]).read_text().strip() if spec.startswith("@") else spec


def _run(mesh_device):
    t0 = time.perf_counter()
    cache.load_model = _load_model
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va",
            dit_fsdp=False,
            trace_denoise=None,  # Console's runner passes None for both (MINIMAX_H3_TRACE_DENOISE and
            bucket_denoise=None,  # MINIMAX_H3_BUCKET_DENOISE unset): the 4x8 preset's dynamic-length eager path
            vae_output_type="yuv420",
            warmup=False,
            lora_path=ADAPTER,
            lora_strength=1.0,
            video_shift=6.0,
            audio_shift=3.0,
        )
    finally:
        cache.load_model = _orig_load_model
    setup = {"kind": "load", "arm": "M", "job": JOB, "load_s": round(time.perf_counter() - t0, 3), "loads": loads,
             "tree": os.environ.get("T1899_SHA"), "adapter": ADAPTER, "pipeline": type(pipeline).__name__,
             **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS}, "switches": _switches(), "host": _host()}  # fmt: skip
    _append("setup.jsonl", setup)
    logger.info(f"T1899 LOAD {json.dumps(setup)}")
    need, exports = 150.0, []
    for n, clip in enumerate(PLAN["clips"]):
        tag, seed = clip["tag"], int(clip["seed"])
        ins = PLAN["sets"][clip["set"]]
        left = DEADLINE - time.time()
        if left < need:
            (ROOT / "stopped").write_text(f"before clip {n} ({tag}): {left:.0f} s left, {need:.0f} needed\n")
            logger.info(f"T1899 STOP before clip {n} ({tag}): {left:.0f} s left, {need:.0f} needed")
            return
        prompt = _text(ins["prompt"])
        host, marks, steps = _host(), {}, []
        t = time.perf_counter()

        def on_event(ev, t=t, marks=marks, steps=steps):
            kind = type(ev).__name__
            now = round(time.perf_counter() - t, 3)
            if kind == "DenoiseStep":
                steps.append({"step": ev.step, "total": ev.total, "t": now})
            elif hasattr(ev, "name"):
                marks[f"{ev.name}:{'start' if kind == 'SectionStart' else 'end'}"] = now

        image = Image.open(ins["first"]).convert("RGB")
        read_s = time.perf_counter() - t
        # ef845e9eb28a keeps the base default of 50 steps for a plain Turbo adapter; the main Console's runner
        # is written against defaults the step count to the adapter's (4 forwards = 5 grid points).
        out = pipeline(prompt, seed=seed, on_event=on_event, image=image, num_frames=FRAMES, height=H, width=W,
                       num_inference_steps=5)  # fmt: skip
        call_s = time.perf_counter() - t
        video = out.video
        video = video.result() if hasattr(video, "result") else video
        video = np.ascontiguousarray(video)
        wall_s = time.perf_counter() - t
        names = sorted({k.split(":")[0] for k in marks})
        row = {
            "kind": "i", "tag": tag, "set": clip["set"], "seed": seed, "n": n, "arm": "M", "job": JOB,
            "wall_s": round(wall_s, 3), "call_s": round(call_s, 3), "read_pictures_s": round(read_s, 3),
            "sections_s": {k: round(marks[f"{k}:end"] - marks[f"{k}:start"], 3) for k in names if f"{k}:end" in marks and f"{k}:start" in marks},
            "section_start_s": {k: marks.get(f"{k}:start") for k in names},
            "step_end_s": [s["t"] for s in steps], "steps_total": steps[-1]["total"] if steps else None,
            "frames": list(video.shape), "sha": hashlib.blake2b(video.tobytes(), digest_size=8).hexdigest(),
            **host, "load1_end": os.getloadavg()[0], "aiclk_end": _aiclk(),
        }  # fmt: skip
        _append("results.jsonl", row)
        logger.info(f"T1899 ROW {json.dumps(row)}")
        if clip.get("export"):
            exports.append((tag, video, out.audio[0], out.fps, out.sampling_rate))
        need = wall_s * 1.3 + 12.0 if n else 60.0
    for tag, video, wave, fps, rate in exports:
        if DEADLINE - time.time() < 20:
            break
        path = ROOT / f"m-{tag}.mp4"
        t = time.perf_counter()
        export_video_audio_yuv(video, str(path), fps=fps, audio=Audio(waveform=wave, sampling_rate=rate))
        rec = {"kind": "export", "of": tag, "tag": tag, "arm": "M", "export_s": round(time.perf_counter() - t, 3),
               "mp4_mb": round(path.stat().st_size / 1e6, 2), "load1": os.getloadavg()[0]}  # fmt: skip
        _append("results.jsonl", rec)
        logger.info(f"T1899 ROW {json.dumps(rec)}")
    (ROOT / "done").write_text("all clips ran\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1899m(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    try:
        _run(mesh_device)
    except KeyboardInterrupt as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1899 STOP {type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001
        logger.error(f"T1899 FAILED {type(e).__name__}: {str(e)[:600]}")
        raise
