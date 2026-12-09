# READY1657
"""t1657: timed A/B of the served ErosMax two-pass start-picture clip (8 small + 3 full forwards, 10 s, 1344x768).

One process renders the arms of one tree as blocks: an untimed clip opens each block (two at the start of the
process), then seeds 44, 42, 43. Arms: A and A2 as served, K with MINIMAX_H3_CHROMA_RAMP_TRIM=0 on the request,
B as served (the older tree). A finished block is skipped on a rerun; an unfinished block is rendered whole again.
Env: T1657_ROOT (output dir), T1657_ARMS (e.g. "A,K"), T1657_DEADLINE (epoch), T1657_JOB, T1657_COMMIT.
"""
import hashlib
import json
import os
import signal
import time

import numpy as np
import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = os.environ.get("T1657_ROOT", "")
ARMS = [a for a in os.environ.get("T1657_ARMS", "").split(",") if a]
DEADLINE = float(os.environ.get("T1657_DEADLINE", "0"))
JOB, COMMIT = os.environ.get("T1657_JOB", ""), os.environ.get("T1657_COMMIT", "")
CASES, FRAME = "/home/smarton/fasth3/data/t1431/cases.json", "/home/smarton/fasth3/data/t1431/frames/ex4-first.png"
SEEDS = (44, 42, 43)
CLIP_S, FIRST_CLIP_S = 19.0, 75.0  # room a steady clip and a process's first clip need before the deadline
REQUEST = {
    "MINIMAX_H3_SAMPLER": "lcm",
    "MINIMAX_H3_PROMPT_KEYFRAMES": "0",
    "MINIMAX_H3_LOWRES_STEPS": "8",
    "MINIMAX_H3_LOWRES_SCALE": "2/3",
    "MINIMAX_H3_LOWRES_UPSCALE": "learned",
    "MINIMAX_H3_REFINE_STEPS": "3",
}
ARM_ENV = {"A": {}, "A2": {}, "B": {}, "K": {"MINIMAX_H3_CHROMA_RAMP_TRIM": "0"}}
REQUEST_KEYS = sorted(set(REQUEST) | {k for e in ARM_ENV.values() for k in e})
KEEP = ("adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "device (dispatch)", "blend",
        "low-res", "lowres", "refine", "upscale", "one pass", "does not run", "chroma", "recaptur", "sampler", "keyframe")
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {
        "pid": os.getpid(),
        "load1": round(os.getloadavg()[0], 1),
        "mem_free_gb": round(int(mem["MemFree"].split()[0]) / 2**20, 1),
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


def _sha(obj):
    h = hashlib.sha256()

    def feed(x):
        if isinstance(x, (bytes, bytearray, memoryview)):
            h.update(bytes(x))
        elif isinstance(x, (list, tuple)):
            for y in x:
                feed(y)
        elif hasattr(x, "detach"):
            feed(x.detach().cpu().numpy())
        else:
            a = np.ascontiguousarray(np.asarray(x))
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())

    feed(obj)
    return h.hexdigest()[:16]


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {str(k): round(float(v), 4) for k, v in profile.items() if isinstance(v, (int, float))}


def _clip(pipeline, vae, prompt, image, arm, seed, kind):
    steps, marks, lines = [], {}, []

    def on_event(event):
        now, name = time.perf_counter(), type(event).__name__
        if name == "DenoiseStep":
            steps.append(now)
        elif name in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    def sink(m):
        text = m.record["message"]
        if any(k in text for k in KEEP):
            lines.append(text[:300])

    sid = logger.add(sink, level="INFO")
    for k in REQUEST_KEYS:
        os.environ.pop(k, None)
    os.environ.update(REQUEST)
    os.environ.update(ARM_ENV[arm])
    vae.last_decode_profile = None
    host = _host()
    t = time.perf_counter()
    try:
        out = pipeline(prompt, seed=seed, on_event=on_event, num_inference_steps=9,
                       num_frames=policy.get_num_frames(10), height=768, width=1344, image=image)
        end = time.perf_counter()
    finally:
        logger.remove(sid)
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
    start = marks.get("denoising", [t])[0]
    rec = {
        "arm": arm, "seed": seed, "kind": kind, "job": JOB, "commit": COMMIT[:12], "at": round(time.time(), 1),
        "wall_s": round(end - t, 4),
        "to_denoise_s": round(start - t, 4),
        "step_end_s": [round(s - start, 4) for s in steps],
        "stage_steps": [8, 3] if len(steps) == 11 else [len(steps)],
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 4) for n, m in marks.items() if len(m) % 2 == 0},
        "after_last_step_s": round(end - steps[-1], 4) if steps else None,
        "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)),
        "load1_end": round(os.getloadavg()[0], 1),
        "log": lines[:80],
    }
    rec.update(host)
    try:
        rec["video_sha"] = _sha(out.video)
        rec["audio_sha"] = _sha(out.audio)
    except Exception as e:  # a hash is a by-product: the timing row stands without it
        rec["hash_error"] = repr(e)[:200]
    return rec


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1657(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    assert ROOT and ARMS and all(a in ARM_ENV for a in ARMS), (ROOT, ARMS)
    os.makedirs(ROOT, exist_ok=True)
    results, setup = os.path.join(ROOT, "results.jsonl"), os.path.join(ROOT, "setup.jsonl")
    todo = [a for a in ARMS if not os.path.exists(os.path.join(ROOT, f"block-{a}.done"))]
    if not todo:
        open(os.path.join(ROOT, f"done-{'-'.join(ARMS)}"), "w").write("nothing left\n")
        return
    prompt = json.load(open(CASES))["ex4"]["video_prompt"]
    image = Image.open(FRAME).convert("RGB")
    assert image.size == (1344, 768), image.size

    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer must come from the warm cache: a conversion would eat the job
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)

        def get():
            raise RuntimeError(f"t1657: the cached weights of {sub} did not load as a cache hit")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        return load0(tt_model, **kw)

    pm.cache.load_model = load
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)
    # As in t1490's drive: with warmup=False no audio trace exists, so the audio decode runs untraced in every arm.
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    assert pipeline._latent_upscaler is not None, "the learned upscaler is not loaded"
    assert weights == policy.EROS_MAX_V1_TURBO, weights
    _append(setup, dict(_host(), job=JOB, commit=COMMIT[:12], arms=ARMS, todo=todo, load_s=round(time.perf_counter() - t0, 2)))

    first = True
    for arm in todo:
        warm = 2 if first else 1
        need = (FIRST_CLIP_S + CLIP_S if first else CLIP_S) + len(SEEDS) * CLIP_S
        if time.time() + need > DEADLINE:
            open(os.path.join(ROOT, "stopped"), "w").write(f"arm {arm}: {need:.0f} s needed, {DEADLINE - time.time():.0f} s left\n")
            return
        rows = []
        for seed, kind in [(SEEDS[0], "warm")] * warm + [(s, "timed") for s in SEEDS]:
            rec = _clip(pipeline, vae, prompt, image, arm, seed, kind)
            two_pass = any("refine" in m for m in rec["log"]) and len(rec["step_end_s"]) == 11
            rec["two_pass"] = two_pass
            rows.append(rec)
            logger.info(f"t1657 {arm} seed {seed} {kind}: {rec['wall_s']:.2f} s, load {rec['load1']}, two_pass {two_pass}")
        for rec in rows:  # a block reaches the record only whole: a cut block is rendered again
            _append(results, rec)
        open(os.path.join(ROOT, f"block-{arm}.done"), "w").write(f"{JOB}\n")
        first = False
    open(os.path.join(ROOT, f"done-{'-'.join(ARMS)}"), "w").write(f"{JOB}\n")
