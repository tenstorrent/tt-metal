# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""drive_ref1151.py: the reference request of task #1151 (rung1151.sh copies it into the tree as a test and removes it).

One ref2va model load on the default path (LightX2V's ref2v 4-forward adapter, shifts left to the tree's default),
then one request: 6 s (158 frames), 1344x768, sound, seed 44, case ex4's video prompt, with two references: the
case's picture sheet and a reference video as long as the clip (the first 158 frames of a kept 10 s ex4 clip, no
soundtrack). It shows the float32 picture and video encoders load and the request fits in device memory
(MINIMAX_H3_DRAM_PROBE=1 logs the allocator's numbers). The clip is kept as lossless yuv420p frames (<name>.yuv), its
waveform (<name>.aud.npy) and a record (<name>.json, written last: a kept record is not rendered again).
A request that raises (out of memory, over the length cap) is a finding: its record carries the error, the job ends.
"""
# READY1151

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

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, reference_from_video_file
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1151_ROOT"])
DEADLINE = float(os.environ["T1151_DEADLINE"])
LABEL = os.environ.get("T1151_LABEL", "")
JOB = os.environ.get("T1151_JOB", "")
COMMIT = os.environ.get("T1151_COMMIT", "")
ADAPTER = os.environ.get("T1151_ADAPTER", "")
SHEET = os.environ.get("T1151_SHEET", "")
REFVIDEO = os.environ.get("T1151_REFVIDEO", "")
WIDTH, HEIGHT, N, FORWARDS, SEED = 1344, 768, 158, 4, 44
NAME = f"{LABEL}-ex4r-6-f{FORWARDS}-pv-s{SEED}"  # pv: a reference picture and a reference video
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "attention: ", "ref2va", "references=", "T1151",
        "DRAM probe", "turbo adapter", "shift")


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, "commit": COMMIT, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemFree", "MemAvailable"):
            mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {"load1": os.getloadavg()[0], **mem}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1151(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / f"{NAME}.json").exists():
        (ROOT / "done").write_text(f"{JOB}\n")
        return
    case = json.load(open(os.environ["T1151_CASES"]))["ex4"]
    for k in ("H3_VAE_ENCODER_BF16", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_VIDEO_SHIFT", "MINIMAX_H3_AUDIO_SHIFT", "H3_SOL_ATTN",
              "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_STEP_CACHE"):
        assert k not in os.environ, f"{k} is set"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1151_"))}
    lines, cached = [], []
    logger.add(lambda m: lines.append(m.record["message"][:1500]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")

    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's leaf is a folder of links into another owner's cache: read it, never write there
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes minutes, no clip would fit after it
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1151 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1151 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load
    t0 = time.perf_counter()
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
            vae_output_type="yuv420", warmup=False, lora_path=ADAPTER, lora_strength=1.0)
    finally:
        pm.cache.load_model = load0
    pipeline.trace_audio, pipeline._warming_audio_trace = False, True  # the ref2va worker decodes audio eagerly
    load_s = round(time.perf_counter() - t0, 1)
    vae = pipeline._vae
    encoders = {"dtype": str(vae.dtype), "picture": vae.image_encoder is not None, "video": vae.video_encoder is not None}
    setup = {"kind": "load", "load_s": load_s, "pipeline": type(pipeline).__name__, "adapter": Path(ADAPTER).name,
             "adapter_digest": str(getattr(pipeline, "_lora_digest", ""))[:12], "video_shift": getattr(pipeline, "video_shift", None),
             "audio_shift": getattr(pipeline, "audio_shift", None), "encoders": encoders, "transformer_cache": cached,
             "max_sequence_length": getattr(pipeline, "max_sequence_length", None), "switches": switches, "host": _host(),
             "dram": [x for x in lines if "DRAM probe" in x]}
    _append("setup.jsonl", setup)
    logger.info(f"T1151 load {load_s} s, shifts {setup['video_shift']}/{setup['audio_shift']}, encoders {encoders}")
    assert vae.dtype == ttnn.float32, f"the VAE encoder is {vae.dtype}, not float32"
    assert encoders["video"], "the ref2va VAE has no video encoder"

    req, steps, marks = {}, [], {}
    draw0, pack0 = pm.draw_request_latents, pm.build_ref2va_packed_sequence

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "condition_shapes": [list(s) for s in kw.get("condition_latent_shapes", ())]})
        return out

    def pack(text_token_tags, references, *args, **kw):
        layout = pack0(text_token_tags, references, *args, **kw)
        req["packed"] = {"text_tokens": int(text_token_tags.shape[0]), "sequence_length": int(layout.sequence_length),
                         "condition_video_rows": int(getattr(layout, "num_condition_video_rows", -1)),
                         "references": [{"kind": r.kind, "rows": int(r.num_video_rows), "latent_frames": int(r.num_latent_frames),
                                         "latent": [int(r.latent_height), int(r.latent_width)]} for r in references]}
        return layout

    def on_event(event):
        now, kind = time.perf_counter(), type(event).__name__
        if kind == "DenoiseStep":
            steps.append(now)
            _append("progress.jsonl", {"name": NAME, "step": len(steps)})
        elif kind in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    video = reference_from_video_file(REFVIDEO, with_audio=False)
    given = [len(video.video), *(int(x) for x in np.asarray(video.video[0]).shape)]
    references = [MiniMaxH3Reference(image=Image.open(SHEET).convert("RGB")), video]
    prompt = case["video_prompt"]
    stopped, error, out = None, None, None
    pm.draw_request_latents, pm.build_ref2va_packed_sequence = draw, pack
    try:
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt(f"{DEADLINE - time.time():.0f} s left after a load of {load_s} s")
        out = pipeline(prompt, seed=SEED, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=N, height=HEIGHT,
                       width=WIDTH, references=references)
    except KeyboardInterrupt as e:
        stopped = f"stopped by the clock or a signal ({e})"
    except Exception as e:
        error = e
    finally:
        pm.draw_request_latents, pm.build_ref2va_packed_sequence = draw0, pack0
    if stopped:
        (ROOT / "stopped").write_text(f"{stopped}; missing {NAME}\n")
        _append("setup.jsonl", {"kind": "stopped", "why": stopped, "forwards_ran": len(steps), **req, "log": lines[-40:]})
        logger.warning(f"T1151 {stopped}")
        return
    rec = {"name": NAME, "case": "ex4", "seed": SEED, "forwards": FORWARDS, "num_inference_steps": FORWARDS + 1, "frames": N,
           "size": f"{WIDTH}x{HEIGHT}", "task": "ref2va", "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12],
           "references": {"picture": SHEET, "video": REFVIDEO, "video_given": given, "video_sound": False},
           "pipeline": type(pipeline).__name__, "adapter": Path(ADAPTER).name, "video_shift": setup["video_shift"],
           "audio_shift": setup["audio_shift"], "encoders": encoders, "load_s": load_s, **req, "forwards_ran": len(steps),
           "sections": sorted(marks), "host": _host(), "dram": [x for x in lines if "DRAM probe" in x],
           "log": [x[:300] for x in lines if "DRAM probe" not in x][:60]}
    if error is None and len(steps) != FORWARDS:
        error = AssertionError(f"{len(steps)} forwards ran, not {FORWARDS}")
    if error is not None:
        rec["error"] = f"{type(error).__name__}: {error}"[:1500]
        logger.warning(f"T1151 the request failed: {rec['error'][:400]}")
    else:
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        assert frames.shape == (N, HEIGHT * 3 // 2, WIDTH) and frames.dtype == np.uint8, (frames.shape, frames.dtype)
        frames.tofile(ROOT / f"{NAME}.yuv")
        np.save(ROOT / f"{NAME}.aud.npy", out.audio[0].detach().cpu().float().numpy())
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps), raw={"shape": list(frames.shape), "dtype": str(frames.dtype)},
                   crc32=f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}")
    _append("renders.jsonl", rec)
    tmp = ROOT / f"{NAME}.json.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, "commit": COMMIT, **rec}, indent=1))
    os.replace(tmp, ROOT / f"{NAME}.json")
    (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1151 kept {NAME}: error {rec.get('error')}, packed {json.dumps(req.get('packed'))}")
