"""Task 2019: HyperFlow 8 forwards, 10 s 1344x768 start-picture clips with the sound kept, one arm of matmul and pin
switches per process (the switches are read at the model's build), as serving sends an h3-hyperflow start-picture job.

One process = one model load = one arm (T2019_LABEL: A as served, B ErosMax's settings, C LoFi feed-forward, C2 LoFi
feed-forward + balanced pins; the runner sets the switches). Per clip: the pipeline's section times, the end time of
every DenoiseStep, its log lines, the chip clock and host load; then, outside the timed window, the clip (mp4 with
sound), its raw luma at the key frames and its raw sound. Env: T2019_ROOT, T2019_IN (<scene>.png, <scene>.txt),
T2019_SCENES, T2019_SEEDS, T2019_DEADLINE, T2019_ADAPTER, T2019_LABEL, T2019_EXPORT (0: rows only), T2019_MAX (clips).
"""

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401
from loguru import logger

sys.path.insert(
    0, os.path.dirname(os.path.abspath(__file__))
)  # pytest.ini runs --import-mode=importlib: this folder is not on the path
import fasth3_ab  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.test import ring_params
from models.tt_dit.utils.video import Audio, export_video_audio_yuv
from PIL import Image

ROOT = Path(os.environ["T2019_ROOT"])
IN = Path(os.environ["T2019_IN"])
DEADLINE = float(os.environ.get("T2019_DEADLINE") or 0)
SEEDS = [int(s) for s in os.environ.get("T2019_SEEDS", "42").split(",")]
SCENES = os.environ["T2019_SCENES"].split(",")
EXPORT = os.environ.get("T2019_EXPORT", "1") != "0"
MAX = int(os.environ.get("T2019_MAX") or 0)
ADAPTER = os.environ.get("T2019_ADAPTER")
LABEL = os.environ.get("T2019_LABEL", "")
FRAMES, H, W = 243, 768, 1344
K = "MINIMAX_H3_"
REQUEST = {K + "PROMPT_KEYFRAMES": "1"}  # what serving sets per h3-hyperflow request (h3.py:957)
STEPS = 9  # serving's num_inference_steps for h3-hyperflow: 8 forwards
CLIP_S = 24
SECS = ("encode", "denoising", "vae", "audio")
QSH = os.environ.get(
    "QUIET_SH"
)  # the broker-box kit's quiet.sh (a timing job sent with BROKER_BOX_QUIET=1); unset: no-op


def _quiet(*args, wait=0):
    """quiet.sh gate | mark start | mark end, outside every timed window."""
    if not QSH:
        return None
    try:
        p = subprocess.Popen(["bash", QSH, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if wait:
            p.wait(timeout=wait)
        return p
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.info(f"t2019: quiet {args}: {exc}")
        return None


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def _host():
    clk = []
    for p in sorted(glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            clk.append(int(Path(p).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return {**fasth3_ab.host_state(), "aiclk": [min(clk), max(clk)] if clk else None}


def _serve_ladder(pipeline):  # serving's 2048-row ladder (untraced denoise only)
    ladder, sp, step = pipeline.bucket_ladder, pipeline.sp_factor, 2048
    if pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length and not step % (sp * 32):
        top = min(131072, ladder[-1])
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))


def _row(row):
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


KEEP = (
    "denoise breakdown",
    "sampler:",
    "adaLN",
    "program cache misses",
    "packed sequence",
    "text-only prompt",
    "encode reused",
    "is ignored",
    "does not run",
    "AdaLN",
    "step cache",
)


def keys_at(frames):
    return sorted({k for k in (0, 8, 24, 120, 242, frames - 1) if k < frames})


def _export(result, frames, audio, tag):
    keys = keys_at(frames.shape[0])
    np.save(ROOT / f"ykeys-{tag}.npy", np.ascontiguousarray(frames[keys, :H, :]))
    np.save(ROOT / f"audio-{tag}.npy", audio)
    part = ROOT / f"clip-{tag}.part.mp4"
    export_video_audio_yuv(
        np.ascontiguousarray(frames),
        str(part),
        fps=24,
        audio=Audio(waveform=result.audio[0], sampling_rate=int(result.sampling_rate)),
    )
    part.rename(ROOT / f"clip-{tag}.mp4")
    return keys


def _clip(pipeline, prompt, picture, scene, seed, n):
    for k in REQUEST:
        os.environ.pop(k, None)
    os.environ.update(REQUEST)
    lines, sections, opened, step_end = [], {}, {}, []

    def sink(message):
        text = message.record["message"]
        if len(lines) < 80 and (fasth3_ab.keep(text) or any(k in text for k in KEEP)):
            lines.append(text[:300])

    def on_event(ev):
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            opened[ev.name] = now
        elif kind == "SectionEnd":
            sections[ev.name] = round(sections.get(ev.name, 0.0) + now - opened.pop(ev.name, now), 3)
        elif kind == "DenoiseStep":
            step_end.append(round(now - opened.get("denoising", now), 3))

    before = _host()
    handle = logger.add(sink, level="INFO")
    try:
        t0 = time.perf_counter()
        result = pipeline(
            prompt,
            seed=seed,
            num_inference_steps=STEPS,
            num_frames=FRAMES,
            height=H,
            width=W,
            image=picture,
            on_event=on_event,
        )
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
    frames = np.asarray(result.video)
    a = result.audio[0]
    a = a.detach().cpu().float().numpy() if hasattr(a, "detach") else np.asarray(a, dtype=np.float32)
    seq = getattr(pipeline, "last_seq_len", None)
    phase = {}
    for m in filter(None, map(fasth3_ab.PHASE.search, lines)):
        phase[m.group(1)] = round(phase.get(m.group(1), 0.0) + float(m.group(2)), 3)
    row = {
        "row": "clip",
        "arm": LABEL,
        "scene": scene,
        "n": n,  # 1 = the process's first clip (not timed)
        "seed": seed,
        "num_inference_steps": STEPS,
        "wall_s": round(wall, 3),
        "sections_s": sections,
        "step_end_s": step_end,
        "decode_device_s": phase.get("device (dispatch)"),
        "decode_join_s": phase.get("blend"),
        "video_shape": list(frames.shape),
        "sampling_rate": int(result.sampling_rate),
        "sha": _sha(frames),
        "audio_sha": _sha(a),
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "env": {
            k: os.environ.get(K + k) for k in ("QKV_MM_FIDELITY", "FF_UP_MM_FIDELITY", "SDPA_MM_FIDELITY", "AGMM_MODE")
        },
        "before": before,
        "log": lines,
        **_host(),
    }
    return wall, row, result, frames, a


def _build(mesh_device):
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt

    assert ADAPTER and Path(ADAPTER).is_file(), ADAPTER
    return pt.MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        dit_fsdp=False,
        lora_path=ADAPTER,
        lora_strength=1.0,
    )


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    scenes = {}
    for sc in SCENES:
        picture = Image.open(IN / f"{sc}.png").convert("RGB")
        assert picture.size == (W, H), (sc, picture.size)
        scenes[sc] = ((IN / f"{sc}.txt").read_text().strip(), picture)
    todo = [(sc, s) for s in SEEDS for sc in SCENES if not (ROOT / f"done-{LABEL}-{sc}-s{s}.json").exists()]
    if MAX:
        todo = todo[: max(0, MAX - len(list(ROOT.glob(f"done-{LABEL}-*.json"))))]
    if not todo:
        (ROOT / "done").touch()
        return
    t0 = time.perf_counter()
    pipeline = _build(mesh_device)
    pipeline._prepare_transformer()
    _serve_ladder(pipeline)
    _row(
        {
            "row": "load",
            "arm": LABEL,
            "scenes": SCENES,
            "load_s": round(time.perf_counter() - t0, 1),
            "adapter": ADAPTER,
            "mm": {
                k: os.environ.get(K + k)
                for k in ("QKV_MM_FIDELITY", "FF_UP_MM_FIDELITY", "SDPA_MM_FIDELITY", "AGMM_MODE")
            },
            "agmm": str(getattr(pipeline, "agmm_mode", None)),
            "shifts": [os.environ.get(K + "VIDEO_SHIFT"), os.environ.get(K + "AUDIO_SHIFT")],
            **_host(),
        }
    )
    last = gate = None
    for n, (sc, seed) in enumerate(todo, 1):
        need = CLIP_S * 4 + 10 if last is None else last * 1.15 + 15
        left = DEADLINE - time.time() if DEADLINE else 1e9
        if (ROOT / "stop").exists() or left < need:
            logger.info(f"t2019: stop before {sc} s{seed}: {left:.0f} s left, {need:.0f} s needed")
            (ROOT / "stopped").touch()
            return
        if n == 1:
            gate = _quiet("gate")  # waits for a quiet host while the untimed first clip runs
        else:
            if gate is not None:
                try:
                    gate.wait(timeout=160)
                except subprocess.TimeoutExpired:
                    logger.info("t2019: quiet gate still waits after 160 s")
                gate = None
            _quiet("mark", "start", wait=20)
        prompt, picture = scenes[sc]
        last, row, result, frames, audio = _clip(pipeline, prompt, picture, sc, seed, n)
        if n > 1:
            _quiet("mark", "end", wait=20)
        t1 = time.perf_counter()
        if EXPORT:
            row["keys"] = _export(result, frames, audio, f"{LABEL}-{sc}-s{seed}")
        row["export_s"] = round(time.perf_counter() - t1, 2)
        _row(row)
        del result, frames, audio
        (ROOT / f"done-{LABEL}-{sc}-s{seed}.json").write_text(json.dumps({"wall": last}))
        logger.info(f"t2019: clip {LABEL} {sc} s{seed} n{n}: {last:.2f} s, export {row['export_s']} s")
    (ROOT / "done").touch()


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2019(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except BaseException:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "failed").write_text(traceback.format_exc())
        raise
