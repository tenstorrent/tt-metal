"""Task 2056: decode tile overlap 64 (as served, arm `srv`) against 32 (`H3_VAE_TILE_OVERLAP=32`, arm `ov32`),
same noise, one model load. Lines: PASSLINE.md.
Plan: each arm a block of seeds 42-44 after one untimed clip of that arm (T2056_PLAN=alternate: per seed, as
the Flash job ran).

T2056_MODEL  flash (HyperFlow-Flash voice + picture, task ref2va, 6 forwards) | lx (LightX2V h3-fast, 4 forwards,
             start picture) | hf (HyperFlow h3-hyperflow, 8 forwards, start picture)
T2056_ROOT   out folder of this model, shared by every send (rows.jsonl appended, a seed done when both clips exist)
T2056_IN     inputs (flash: first.png last.png voice.wav prompt.txt; lx, hf: home.png prompt.txt)
T2056_DEADLINE  epoch second the clips must end by; T2056_FLASH / T2056_ADAPTER the model's file or folder.
The arm is set in os.environ before each pipeline call (never in the job env): the pipeline reads the key per job.
Before every clip the prompt and keyframe reuse is forgotten, so a timed clip pays what a new request pays."""
import hashlib
import json
import os
import signal
import sys
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fasth3_ab  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils import cache  # noqa: E402
from models.tt_dit.utils.test import ring_params  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

MODEL = os.environ.get("T2056_MODEL", "flash")
ROOT = Path(os.environ.get("T2056_ROOT", "/tmp/t2056"))
IN = Path(os.environ.get("T2056_IN", "/tmp/t2056/in"))
TAG = os.environ.get("T2056_TAG", "local")
DEADLINE = float(os.environ.get("T2056_DEADLINE", "0")) or time.time() + 540
KEY = "H3_VAE_TILE_OVERLAP"
ARMS = {"srv": None, "ov32": "32"}  # the value of KEY; None: unset, the VAE's own 64
ORDER = {42: ("srv", "ov32"), 43: ("ov32", "srv"), 44: ("srv", "ov32")}
WARM_SEED, WARM_ROUNDS = 41, int(os.environ.get("T2056_WARM", "2"))
W, H, FRAMES = 1344, 768, 243
FORWARDS = {"flash": 6, "lx": 4, "hf": 8}[MODEL]
KEEP = ("packed sequence", "low-res first stage", "learned latent upscale", "refine pass", "denoise breakdown",
        "sampler:", "attention:", "adaLN", "program cache misses", "encode reused", "is ignored", "does not run",
        "tile overlap", "released", "releasing", "re-captur", "recaptur")


def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": MODEL, "job": TAG, **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T2056 ROW " + json.dumps(row)[:1200])
    return row


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def _host():
    clk = []
    for p in glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            clk.append(int(Path(p).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return {**fasth3_ab.host_state(), "aiclk": [min(clk), max(clk)] if clk else None}


def _forget(pipeline):
    done = []
    for name in ("_prompt_reuse", "_keyframe_reuse"):
        store = getattr(pipeline, name, None)
        if hasattr(store, "clear"):
            store.clear()
            done.append(name)
    return done


def _vae_seen(pipeline):
    vae = pipeline._vae
    return {"tile_overlap": int(vae.decode_tile_overlap), "pack_spare_columns": bool(vae.pack_spare_columns)}


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t2056 writes no cache leaf: {cache_dir} lacks {key}")


def _serve_ladder(pipeline):  # serving's rung rule for a bucketed job (task 2052's)
    ladder, sp, step = pipeline.bucket_ladder, pipeline.sp_factor, 2048
    if pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length and not step % (sp * 32):
        top = min(131072, ladder[-1])
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))
    return list(pipeline.bucket_ladder)


def _build(mesh_device):
    common = dict(mesh_device=mesh_device, vae_output_type="yuv420", warmup=False, dit_fsdp=False)
    prompt = (IN / "prompt.txt").read_text().strip()
    if MODEL == "flash":
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
        from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio

        assert pf.FLASH_DEFAULT_FORWARDS == FORWARDS, pf.FLASH_DEFAULT_FORWARDS
        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            **common, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
            flash_path=os.environ["T2056_FLASH"])
        ladder = _serve_ladder(pipeline)
        first, last = (Image.open(IN / n).convert("RGB") for n in ("first.png", "last.png"))
        wave, rate = decode_reference_audio(str(IN / "voice.wav"))
        refs = [MiniMaxH3Reference(image=first, anchor="first"), MiniMaxH3Reference(image=last, anchor="last"),
                MiniMaxH3Reference(audio=wave, sample_rate=rate)]
        kw = dict(references=refs, num_inference_steps=FORWARDS + 1)
    else:
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt

        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
            **common, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
            lora_path=os.environ["T2056_ADAPTER"], lora_strength=1.0)
        ladder = None
        kw = dict(image=Image.open(IN / "home.png").convert("RGB"))  # the adapter's own grid
    return pipeline, prompt, kw, ladder


def _clip(pipeline, prompt, kw, arm, seed, kind, rnd):
    value = ARMS[arm]
    os.environ.pop(KEY, None)
    if value is not None:
        os.environ[KEY] = value
    forgot = _forget(pipeline)
    lines, sections, opened, step_end = [], {}, {}, []

    def sink(message):
        text = message.record["message"]
        if len(lines) < 80 and (fasth3_ab.keep(text) or any(k in text for k in KEEP)):
            lines.append(text[:300])

    def on_event(ev):
        now, name = time.perf_counter(), type(ev).__name__
        if name == "SectionStart":
            opened[ev.name] = now
        elif name == "SectionEnd":
            sections[ev.name] = round(sections.get(ev.name, 0.0) + now - opened.pop(ev.name, now), 3)
        elif name == "DenoiseStep":
            step_end.append(round(now - opened.get("denoising", now), 3))

    before = _host()
    handle = logger.add(sink, level="INFO")
    try:
        t0 = time.perf_counter()
        result = pipeline(prompt, seed=seed, on_event=on_event, num_frames=FRAMES, height=H, width=W, **kw)
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
        os.environ.pop(KEY, None)
    frames = np.asarray(result.video)
    audio = result.audio[0]
    wave = audio.detach().cpu().float().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
    phase = {}
    for m in filter(None, map(fasth3_ab.PHASE.search, lines)):
        phase[m.group(1)] = round(phase.get(m.group(1), 0.0) + float(m.group(2)), 3)
    seq = getattr(pipeline, "last_seq_len", None)
    row = _append({
        "row": "clip", "arm": arm, "cell": arm, "kind": kind, "round": rnd, "seed": seed, "vae_env": value,
        "vae_seen": _vae_seen(pipeline), "forgot": forgot, "forwards": len(step_end), "wall_s": round(wall, 3),
        "sections_s": sections, "step_end_s": step_end, "decode_device_s": phase.get("device (dispatch)"),
        "decode_join_s": phase.get("blend"), "video_shape": list(frames.shape), "sha": _sha(frames),
        "audio_sha": _sha(wave), "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}), "before": before, "log": lines,
        **_host()})
    want = 64 if value is None else int(value)
    if row["vae_seen"]["tile_overlap"] != want or len(step_end) != FORWARDS:
        raise RuntimeError(f"{arm} s{seed}: overlap {row['vae_seen']} (want {want}), {len(step_end)} forwards")
    if kind == "timed":
        tag = f"{arm}-s{seed}"
        keys = sorted({0, 8, 24, 120, 242, len(frames) - 1})
        np.save(ROOT / f"ykeys-{tag}.npy", frames[keys, :H, :])
        np.save(ROOT / f"audio-{tag}.npy", wave)
        part = ROOT / f"part-{tag}.mp4"
        export_video_audio_yuv(np.ascontiguousarray(frames), str(part), fps=24,
                               audio=Audio(waveform=result.audio[0], sampling_rate=int(result.sampling_rate)))
        part.rename(ROOT / f"clip-{tag}.mp4")
    return wall


def _run(mesh_device):
    cache._publish_cache = _no_leaf
    t0 = time.perf_counter()
    pipeline, prompt, kw, ladder = _build(mesh_device)
    _append({"row": "load", "load_s": round(time.perf_counter() - t0, 1), "ladder": ladder, "forwards": FORWARDS,
             "left_s": round(DEADLINE - time.time(), 1), **_host()})
    if os.environ.get("T2056_PLAN", "blocks") == "alternate":  # the Flash job of 12-16 (broker job 325) ran this
        todo = [s for s, arms in ORDER.items() if not all((ROOT / f"clip-{a}-s{s}.mp4").exists() for a in arms)]
        plan = [("warm", a, WARM_SEED, r) for r in range(WARM_ROUNDS) for a in ARMS]
        plan += [("timed", a, s, 0) for s in todo for a in ORDER[s]]
    else:  # coordinator 12-17 00:20 PST (rule of task 866): each arm a block, one untimed clip of that arm first
        plan = [("warm", a, WARM_SEED, 0) for a in ARMS]  # the decode traced at each overlap
        for a in ARMS:
            left = [s for s in ORDER if not (ROOT / f"clip-{a}-s{s}.mp4").exists()]
            plan += [("warm", a, WARM_SEED, 1)] + [("timed", a, s, 0) for s in left] if left else []
    need = 60.0
    for kind, arm, seed, rnd in plan:
        if (ROOT / "stop").exists() or time.time() + need > DEADLINE:
            _append({"row": "cut", "at_clip": [kind, arm, seed], "left_s": round(DEADLINE - time.time(), 1)})
            return
        wall = _clip(pipeline, prompt, kw, arm, seed, kind, rnd)
        need = wall * 1.3 + 14
    if all((ROOT / f"clip-{a}-s{s}.mp4").exists() for s, arms in ORDER.items() for a in arms):
        (ROOT / "complete").write_text(TAG + "\n")
        _append({"row": "complete"})


if MODEL == "flash":  # the mesh task 2052 ran this form on
    from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES

    _MESHES = GALAXY_MESHES[:1]
else:
    _MESHES = [
        pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
    ]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2056(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except BaseException as e:
        _append({"row": "failed", "error": f"{type(e).__name__}: {e}"[:600], "trace": traceback.format_exc()[-1500:]})
        (ROOT / "failed").write_text(TAG + "\n")
        raise
