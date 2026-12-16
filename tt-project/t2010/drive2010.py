"""Task 2010: one same-box timing job, HyperFlow 8 forwards against ErosMax v1t one pass of 4, 10 s 1344x768 text clips.

One process = one model load. Per clip: the pipeline's own section times (SectionStart/SectionEnd), the end time of every
DenoiseStep from the denoising section's start, the pipeline's own log lines (denoise breakdown, sampler, adaLN,
program cache misses), the chip clock and the host load before and after. No picture or sound is saved: only a sha of the
frames and of the sound, to show the arms ran. Env: T2010_ROOT, T2010_IN (prompt.txt), T2010_ARMS, T2010_SEEDS,
T2010_DEADLINE, T2010_KIND (plain | turbo), T2010_ADAPTER, T2010_LABEL (the arm's switch label).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pytest.ini runs --import-mode=importlib: this folder is not on the path
import fasth3_ab  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.test import ring_params

ROOT = Path(os.environ["T2010_ROOT"])
IN = Path(os.environ["T2010_IN"])
DEADLINE = float(os.environ.get("T2010_DEADLINE") or 0)
SEEDS = [int(s) for s in os.environ.get("T2010_SEEDS", "42").split(",")]
ARMS_ON = os.environ["T2010_ARMS"].split(",")
KIND = os.environ.get("T2010_KIND", "plain")
ADAPTER = os.environ.get("T2010_ADAPTER")
LABEL = os.environ.get("T2010_LABEL", "")
FRAMES, H, W = 243, 768, 1344
K = "MINIMAX_H3_"
ONE = {K + "LOWRES_STEPS": "0"}
# arm: (num_inference_steps or None for the adapter's own grid, per-request keys, a clip's rough seconds)
ARMS = {
    "hf8": (None, ONE, 24),  # HyperFlow: the adapter's own grid, 8 forwards
    "p4": (5, ONE, 14),  # ErosMax v1t as a stream's text clip: one pass of 4 Euler forwards, full size
}
ARM_KEYS = sorted({k for _, env, _ in ARMS.values() for k in env})
SECS = ("encode", "denoising", "vae", "audio")
QSH = os.environ.get("QUIET_SH")  # the broker-box kit's quiet.sh (a timing job sent with BROKER_BOX_QUIET=1); unset: no-op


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
        logger.info(f"t2010: quiet {args}: {exc}")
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


KEEP = ("denoise breakdown", "sampler:", "adaLN", "program cache misses", "packed sequence", "text-only prompt",
        "encode reused", "is ignored", "does not run", "AdaLN", "step cache")


def _clip(pipeline, prompt, arm, seed, n):
    steps, env, _ = ARMS[arm]
    for k in ARM_KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    kw = {} if steps is None else {"num_inference_steps": steps}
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
        result = pipeline(prompt, seed=seed, num_frames=FRAMES, height=H, width=W, on_event=on_event, **kw)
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
        "arm": arm,
        "label": LABEL,
        "n": n,  # 1 = the process's first clip (dropped from the table)
        "seed": seed,
        "num_inference_steps": steps,
        "wall_s": round(wall, 3),
        "sections_s": sections,
        "step_end_s": step_end,
        "decode_device_s": phase.get("device (dispatch)"),
        "decode_join_s": phase.get("blend"),
        "video_shape": list(frames.shape),
        "sha": _sha(frames),
        "audio_sha": _sha(a),
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "env": {k: os.environ.get(K + k) for k in ("QKV_MM_FIDELITY", "FF_UP_MM_FIDELITY", "SDPA_MM_FIDELITY", "AGMM_MODE")},
        "before": before,
        "log": lines,
        **_host(),
    }
    _row(row)
    return wall


def _build(mesh_device):
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    if KIND == "turbo":
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt

        assert ADAPTER and Path(ADAPTER).is_file(), ADAPTER
        return pt.MiniMaxH3TurboPipeline.create_pipeline(**common, dit_fsdp=False, lora_path=ADAPTER, lora_strength=1.0)
    assert KIND == "plain", KIND
    return pme.MiniMaxH3Pipeline.create_pipeline(**common)


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    prompt = (IN / "prompt.txt").read_text().strip()
    todo = [(a, s) for s in SEEDS for a in ARMS_ON if not (ROOT / f"done-{LABEL}-{a}-s{s}.json").exists()]
    if not todo:
        (ROOT / "done").touch()
        return
    t0 = time.perf_counter()
    pipeline = _build(mesh_device)
    pipeline._prepare_transformer()
    _serve_ladder(pipeline)
    _row({"row": "load", "label": LABEL, "arms": ARMS_ON, "pipeline": KIND, "load_s": round(time.perf_counter() - t0, 1),
          "file": os.environ.get("H3_TRANSFORMER_FILE"), "adapter": ADAPTER,
          "mm": {k: os.environ.get(K + k) for k in ("QKV_MM_FIDELITY", "FF_UP_MM_FIDELITY", "SDPA_MM_FIDELITY", "AGMM_MODE")},
          "shifts": [os.environ.get(K + "VIDEO_SHIFT"), os.environ.get(K + "AUDIO_SHIFT")], **_host()})
    last = gate = None
    for n, (arm, seed) in enumerate(todo, 1):
        need = ARMS[arm][2] * 2 + 5 if last is None else last * 1.15 + 10
        left = DEADLINE - time.time() if DEADLINE else 1e9
        if (ROOT / "stop").exists() or left < need:
            logger.info(f"t2010: stop before {arm} s{seed}: {left:.0f} s left, {need:.0f} s needed")
            (ROOT / "stopped").touch()
            return
        if n == 1:
            gate = _quiet("gate")  # waits for a quiet host while the dropped first clip runs
        else:
            if gate is not None:
                try:
                    gate.wait(timeout=160)
                except subprocess.TimeoutExpired:
                    logger.info("t2010: quiet gate still waits after 160 s")
                gate = None
            _quiet("mark", "start", wait=20)
        last = _clip(pipeline, prompt, arm, seed, n)
        if n > 1:
            _quiet("mark", "end", wait=20)
        (ROOT / f"done-{LABEL}-{arm}-s{seed}.json").write_text(json.dumps({"wall": last}))
        logger.info(f"t2010: clip {LABEL} {arm} s{seed} n{n}: {last:.2f} s")
    (ROOT / "done").touch()


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2010(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except BaseException:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "failed").write_text(traceback.format_exc())
        raise
