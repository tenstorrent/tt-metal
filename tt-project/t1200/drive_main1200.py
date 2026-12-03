# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_main1200.py: task #1200: tt-metal main with Sulphur 3 + HyperFlow at 8 forwards, 1344x768 (the banner's cause).

From tt-project/t1186/drive_main1186.py (task 1186's main leg, job 334), with two things added:
  T1200_LEAF_ONLY=1  the job only loads: it converts the transformer, writes it as this task's own leaf, records the
                     load (leaf.json) and ends without a clip (task 1186's leaf was deleted; its clip is not rendered again)
  T1200_SEED, T1200_LABEL  the second seed's clip (seed 42), in its own label folder

From tt-project/t1177/drive_main1177.py (Sulphur 3 + LightX2V on main) with the HyperFlow arm of
tt-project/t1151/drive_main1151.py (main's MiniMaxH3TurboPipeline, the adapter's own grid).
Main's own pipeline at main's own 4x8 defaults (task t2va with image=, eager, every forward dense), dit_fsdp=False,
yuv420, warmup=False; the HyperFlow adapter at strength 1, num_inference_steps not passed (the adapter's own 9-point
grid, 8 forwards), video shift 12, audio shift 3: what blx04 job 226 ran on our tree. One clip: case ex4's video
prompt (cases.json of task 1140), the start picture ex4-first.png (1344x768), seed 44, 243 frames, sound. The record
says whether the start noise's sha256 is job 226's on both tensors (T1200_NOISE video, T1200_NOISE_AUDIO audio).

The transformer (Sulphur 3's folder with the adapter folded in) has no converted leaf: main's cache key names the
adapter but not the base model, so a leaf of base H3 + HyperFlow must never be linked here. The first job converts it
and writes it as a leaf of this task's own (the cache folder is /home/smarton/fasth3/data/t1200/..., checked), so a
second job reads it if the first ran out of time.
Kept: <name>.yuv (lossless yuv420p), <name>.aud.npy and <name>.json (written last). runm1200.sh copies this file
into the main worktree for one broker job and removes it; never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T1200_ROOT"])
DEADLINE = float(os.environ["T1200_DEADLINE"])
LABEL = os.environ.get("T1200_LABEL", "s3hf.e")
LEAF_ONLY = os.environ.get("T1200_LEAF_ONLY") == "1"
JOB = os.environ.get("T1200_JOB", "")
TREE = os.environ.get("T1200_SHA", "")
COLLECT = os.environ.get("T1200_COLLECT") == "1"
WEIGHTS = "/home/smarton/models/sulphur-3/h3-layout"
OWN = "/home/smarton/fasth3/data/t1200/"
M = dict(
    name="Sulphur 3 (folder copy) + HyperFlow",
    lora="/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors",
    video_shift=12.0,
    audio_shift=3.0,
    forwards=8,
    steps=None,  # not passed: the adapter's own grid (9 points)
)
WIDTH, HEIGHT, FRAMES = 1344, 768, 243
SEED = int(os.environ.get("T1200_SEED", "44"))
NAME = f"s3hf-ex4s-10-f{M['forwards']}-e-s{SEED}"
CASE = json.loads(Path(os.environ.get("T1200_CASES", OWN + "cases.json")).read_text())["ex4"]
FRAME = os.environ.get("T1200_FRAME", OWN + "frames/ex4-first.png")
NOISE = os.environ.get("T1200_NOISE", "3cf73970d8b8d41b")  # the video start noise of job 226 (sha256, 16 hex)
NOISE_AUDIO = os.environ.get("T1200_NOISE_AUDIO", "2661cf4b2d127018")  # its audio start noise
FIRST = 110.0  # a process's first 8-forward clip with the kernels on disk: task 1151's job 272 took 72 s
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


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "label": LABEL, "commit": TREE, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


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


def _contract(pipeline):
    c = getattr(pipeline, "hyperflow", None)
    if c is None:
        return None
    out = {"version": c.version, "gate": c.gate, "grid_points": c.num_grid_points, "forwards": c.num_forwards, "raw_sigmas": list(c.sigmas)}
    for k, shift in (("video_sigmas", pipeline.video_shift), ("audio_sigmas", pipeline.audio_shift)):
        try:
            out[k] = [round(float(x), 5) for x in c.modality_sigmas(shift)]
        except Exception as e:  # noqa: BLE001 - a record field only
            out[k] = f"{type(e).__name__}: {e}"[:200]
    return out


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


# ---- the load: main's own paths; the one large leaf written is our own transformer's ---------------------------------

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
        raise RuntimeError(f"T1200 main: no complete text encoder leaf at '{cache_dir}'; this job writes no text encoder leaf")
    if kind == "transformer":
        # read or written, the transformer leaf is this task's own real folder: a linked one would be base H3's
        own = os.path.realpath(os.environ["TT_DIT_CACHE_DIR"])
        assert own.startswith(OWN) and cache_dir is not None, (own, cache_dir)
        assert os.path.realpath(cache_dir).startswith(own + os.sep), f"the transformer leaf {cache_dir} is not under {own}"
        assert os.path.abspath(cache_dir) == os.path.realpath(cache_dir), f"the transformer leaf {cache_dir} goes through a link"
    t0 = time.perf_counter()
    logger.info(f"T1200 main load '{subfolder}': {'from its leaf' if on_disk else 'converted and written as our own leaf'} ({_left():.0f} s left)")
    out = _orig_load_model(tt_model, **kw)
    rec = {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": on_disk, "wrote_leaf": not on_disk, "seconds": round(time.perf_counter() - t0, 1)}
    loads.append(rec)
    _append("setup.jsonl", rec)
    logger.info(f"T1200 main load: {json.dumps(rec)}")
    return out


# ---- the clip ----------------------------------------------------------------------------------------------------


def _render(pipeline, req, image):
    req.clear()
    req["seed"] = SEED
    steps, sigmas, marks = [], [], {}
    t = time.perf_counter()

    def on_event(ev):
        kind = type(ev).__name__
        now = time.perf_counter()
        if kind == "DenoiseStep":
            steps.append(now)
            sigmas.append(round(float(ev.sigma), 5))
            _append("progress.jsonl", {"name": NAME, "step": len(steps), "sigma": float(ev.sigma), "t": round(now - t, 3)})
        elif hasattr(ev, "name"):
            marks.setdefault(ev.name, []).append(now)

    kwargs = {} if M["steps"] is None else {"num_inference_steps": M["steps"]}
    out = pipeline(CASE["video_prompt"], seed=SEED, on_event=on_event, image=image, num_frames=FRAMES, height=HEIGHT, width=WIDTH, **kwargs)
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    frames = np.ascontiguousarray(video)
    end = time.perf_counter()
    noise = req.get("noise_sha256", [])
    rec = {
        "name": NAME,
        "case": "ex4",
        "kind": "start frame",
        "seconds": 10,
        "seed": SEED,
        "forwards": len(steps),
        "mode": "e",
        "arm_env": {},
        "load_env": {},
        "load_switches": _switches(),  # a dict, as the page script reads it
        "variant": "e",
        "arm_sinks": None,
        "size": f"{WIDTH}x{HEIGHT}",
        "frames": FRAMES,
        "frame_files": {"image": FRAME},
        "video_shift": float(pipeline.video_shift),
        "audio_shift": float(pipeline.audio_shift),
        "video_sigmas": sigmas,
        "prompt_sha256": hashlib.sha256(CASE["video_prompt"].encode()).hexdigest()[:12],
        "weights": WEIGHTS,
        "pattern_ran": "d" * len(steps),
        "lowres_forwards": 0,
        "lowres_latent": None,
        "sol_schedule": "None",
        "sol_asked": "None",
        "noise_sha256": noise,
        "noise_error": req.get("noise_error"),
        "noise_to_match": {"video": NOISE, "audio": NOISE_AUDIO} if SEED == 44 else None,
        "noise_same_as_job_226": SEED == 44 and len(noise) == 1 and noise[0] == {"video": NOISE, "audio": NOISE_AUDIO},
        "num_inference_steps": M["steps"],
        "hyperflow": _contract(pipeline),
        "adapter": M["lora"],
        "ring_matmul_lofi": None,
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
        "host": _host(),
        "tree": TREE,
        "pipeline": type(pipeline).__name__,
        "attention_log": [
            f"tt-metal main {TREE[:12]}: its pipeline has no Sol-Attn and no low-res first steps; every forward dense at full size",
            "video_sigmas: the sigma of each forward's step event",
        ],
        "warnings": [] if len(steps) == M["forwards"] and len(noise) == 1 else [f"{len(steps)} forwards, noise draws {noise}"],
        "sampling_rate": int(out.sampling_rate),
        "fps": float(out.fps),
        "video_format": str(getattr(out, "video_format", None)),
    }
    frames.tofile(ROOT / f"{NAME}.yuv")
    rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
    rec["crc32"] = _crc(frames)
    wave = out.audio[0]
    wave = wave.detach().cpu().float().numpy() if hasattr(wave, "detach") else np.asarray(wave, dtype=np.float32)
    np.save(ROOT / f"{NAME}.aud.npy", wave)
    rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
    _append("renders.jsonl", rec)
    tmp = ROOT / f"{NAME}.json.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, "commit": TREE, **rec}, indent=1))
    os.replace(tmp, ROOT / f"{NAME}.json")  # the record marks the clip as kept
    logger.info(f"T1200 main clip {NAME}: forwards {len(steps)}, sigmas {sigmas}, noise {noise}, same as job 226 on both tensors: {rec['noise_same_as_job_226']}, warnings {rec['warnings'] or 'none'}")


def _run(mesh_device):
    if (ROOT / ("leaf.json" if LEAF_ONLY else f"{NAME}.json")).exists():
        return
    assert os.environ.get("MINIMAX_H3_MODEL_PATH") == WEIGHTS, os.environ.get("MINIMAX_H3_MODEL_PATH")
    source = json.loads(Path(WEIGHTS, "SOURCE.json").read_text())
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    logger.info(f"T1200 main weights_dir={common['weights_dir']} adapter={M['lora']} load_switches={json.dumps(_switches())}")
    cache.load_model = _load_model
    t0 = time.perf_counter()
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(**common, lora_path=M["lora"], lora_strength=1.0, video_shift=M["video_shift"], audio_shift=M["audio_shift"])
    finally:
        cache.load_model = _orig_load_model
    setup = {
        "kind": "load",
        "loads": loads,
        "tree": TREE,
        "arm": M,
        "weights": WEIGHTS,
        "weights_dir": str(common["weights_dir"]),
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": getattr(pipeline, "_dit_weight_mode", lambda: None)(),
        "hyperflow": _contract(pipeline),
        "weights_source": {k: source.get(k) for k in ("s3", "s3_bytes", "from_s3", "adaln_worst_rel_err", "adaln_worst_grid_point", "total_bytes", "index_sha256")},
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "switches": _switches(),
        "host": _host(),
    }
    _append("setup.jsonl", setup)
    logger.info(f"T1200 main loaded in {time.perf_counter() - t0:.0f} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")
    assert any(r["subfolder"].startswith("transformer") for r in loads), "the transformer did not go through the checked load"
    assert getattr(pipeline, "hyperflow", None) is not None, "main did not read the HyperFlow contract from the adapter"
    if LEAF_ONLY:  # the leaf is on disk with its marker (cache.load_model writes the marker last): record it and end
        leaf = next(r for r in loads if r["subfolder"].startswith("transformer"))
        assert cache._cache_is_complete(leaf["cache_dir"]), f"the leaf {leaf['cache_dir']} has no marker after the load"
        tmp = ROOT / "leaf.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, "commit": TREE, "leaf": leaf, "setup": setup}, indent=1))
        os.replace(tmp, ROOT / "leaf.json")
        logger.info(f"T1200 main leaf only: {json.dumps(leaf)}; no clip in this job")
        return

    image = Image.open(FRAME).convert("RGB")  # as the ltx-rt driver hands it over
    assert image.size == (WIDTH, HEIGHT), f"{FRAME}: {image.size}"
    req = {}
    draw0 = pm.draw_request_latents

    def draw(*args, **kw):
        out = draw0(*args, **kw)
        if "seed" in req:  # the same checksum drive_t1140.py records: the first 16 hex of the sha256 of the float32 rows
            try:
                req.setdefault("noise_sha256", []).append(
                    {"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16], "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]}
                )
            except Exception as e:  # noqa: BLE001 - the clip matters more than the checksum
                req["noise_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    pm.draw_request_latents = draw
    try:
        if _left() < FIRST:
            raise OutOfTime(f"{NAME}: {_left():.0f} s left, the clip needs about {FIRST:.0f} s; the leaf is written, the next job renders")
        _render(pipeline, req, image)
    finally:
        pm.draw_request_latents = draw0


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1200(mesh_device):
    if COLLECT:
        logger.info(f"T1200 collect: {NAME}, prompt {hashlib.sha256(CASE['video_prompt'].encode()).hexdigest()[:12]}")
        return
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1200 main stopped: {type(e).__name__}: {e}")
    kept = ROOT / ("leaf.json" if LEAF_ONLY else f"{NAME}.json")
    if kept.exists():
        (ROOT / "done").write_text("0\n")
    logger.info(f"T1200 main end: {kept.name} {'kept' if kept.exists() else 'missing'}")
