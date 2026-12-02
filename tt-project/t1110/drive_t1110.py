"""Task 1110, the device control: Mystic 0.25, case ex4, start frame only, seed 42, 8 forwards all dense, one model load.

One request per cell (a length and a size), in the order of CELLS, each checked against the job's deadline first. A size
below 1344x768 is not a served canvas: for those cells the canvas snap is taken out for the request (named in the row).
Each cell leaves, under T1110_ROOT: its final video rows (saved before the device decode, so a failed decode keeps them),
the request's noise draws, the clean keyframe rows, the device's prompt encode and presentation, the prepared keyframe,
the sigma lists, the decoded yuv420 frames and a row in renders.jsonl. An error is a recorded row; the job goes on.
"""
import hashlib
import json
import os
import re
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn  # noqa: F401 - the device fixtures need it loaded
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1110_ROOT"])
DEADLINE = float(os.environ["T1110_DEADLINE"])
JOB = os.environ.get("T1110_JOB", "")
INPUTS = Path(os.environ["T1110_IN"])
SEED, FORWARDS = 42, 8
SERVED = (1344, 768)
# name, frames, width, height: the served size first (the 10 s clip is the case as reported; 6 s and 4 s are the spec's
# candidates), then the lower sizes of the same shape, which leave the served canvases and may fail.
CELLS = [
    # order of the 15:52 PST update: 10 s at lower sizes, then 8 s and 6 s at the served size (10 s at 1344x768 is not
    # rendered again: the chat agent's all-dense clips of 15:18-15:22 PST stand for it), seed 44 where there is room
    ("10s-448x256", 243, 448, 256),
    ("10s-672x384", 243, 672, 384),
    ("8s-1344x768", 192, 1344, 768),
    ("6s-1344x768", 158, 1344, 768),
    ("8s-448x256", 192, 448, 256),
    ("10s-448x256-s44", 243, 448, 256, 44),
    ("8s-1344x768-s44", 192, 1344, 768, 44),
    ("8s-672x384", 192, 672, 384),
    ("10s-896x512", 243, 896, 512),
    ("10s-672x384-s44", 243, 672, 384, 44),
    ("6s-1344x768-s44", 158, 1344, 768, 44),
    ("6s-448x256", 158, 448, 256),
    ("4s-1344x768", 107, 1344, 768),
    # job 2: the reference's cell again, twice, with the video rows read back after each forward (<name>.fwd<k>.pt):
    # where the device parts from the fp32 reference, and whether a second render gives the same rows
    ("10s-448x256-s44-fwd", 243, 448, 256, 44),
    ("10s-448x256-s44-fwd2", 243, 448, 256, 44),
]
SETTINGS = ("MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_REFINE_STEPS",
            "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_STEP_CACHE", "H3_STEPS")
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "sampler", "canvas", "cache", "bucket",
        "low-res first", "refine pass")


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]


def _save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _host(t):
    return t.detach().cpu().clone() if isinstance(t, torch.Tensor) else t


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1110_job(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for m in ("stopped", "done"):
        (ROOT / m).unlink(missing_ok=True)
    stopped, short = [], []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}
    assert {k: v for k, v in switches.items() if k.startswith("H3_SOL_")} == {"H3_SOL_ATTN": "0"}, switches
    assert not any(k in os.environ for k in SETTINGS), "a request setting is in the job's own environment"
    errors_file = ROOT / "errors.json"
    errors = json.loads(errors_file.read_text()) if errors_file.exists() else {}
    prompt = (INPUTS / "prompt-video.txt").read_text()
    first = Image.open(INPUTS / "first.jpg")
    first.load()
    names = [n for n in os.environ.get("T1110_CELLS", "").split(",") if n]
    cells = [c for c in CELLS if not names or c[0] in names]

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    # T1110_WEIGHTS=turbo: the Turbo control (17:05 PST update), the same cells with the plain Turbo file
    want = {"mystic025": policy.EROS_MAX_V1_TURBO_MYSTIC_025, "turbo": policy.EROS_MAX_V1_TURBO}
    assert pipeline._lowres_weights() == want[os.environ.get("T1110_WEIGHTS", "mystic025")], pipeline._lowres_weights()
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0)
    assert pipeline._pdd is None and pipeline._requested_sol_schedule() is None
    pipeline._warming_audio_trace, pipeline.trace_audio = getattr(pipeline, "trace_audio", False), False  # as task 1094
    _append("setup.jsonl", {"kind": "load", "load_s": round(time.perf_counter() - t0, 3),
                            "weights": pipeline._lowres_weights(), "transformer_file": str(pipeline.transformer_file),
                            "trace_denoise": pipeline.trace_denoise, "ladder": list(pipeline.bucket_ladder),
                            "switches": switches, "attention": "dense (H3_SOL_ATTN=0)", "cells": [c[0] for c in cells],
                            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16], "prompt_chars": len(prompt)})

    cur = {}
    snap, enc, keys, sched, dec, aud, draw = (pipeline._resolve_explicit_canvas, pipeline._encode_request_prompt,
                                              pipeline._encode_keyframes, pipeline._build_schedulers,
                                              pipeline._decode_video, pipeline._decode_audio, pm.draw_request_latents)

    def canvas(height, width):
        return (height, width) if cur.get("forced") else snap(height, width)

    def encode(flavor, text, keyframes):
        cur["flavor"] = flavor
        for i, k in enumerate(keyframes):
            k.save(ROOT / f"{cur['name']}.key{i}.png")
        embeds, tags = enc(flavor, text, keyframes)
        back = pm.local_device_to_torch(embeds)
        _save(ROOT / f"{cur['name']}.prompt.pt", {"embeds": _host(back), "tags": _host(tags)})
        cur["prompt_tokens"] = int(tags.shape[0])
        cur["embeds_shape"] = list(back.shape)
        return embeds, tags

    presentation = pipeline._build_presentation

    def present(text, keyframes):
        out = presentation(text, keyframes)
        _save(ROOT / f"{cur['name']}.presentation.pt", [_host(x) for x in out])
        return out

    def keyrows(vae, keyframes):
        rows = keys(vae, keyframes)
        if "cond" not in cur:
            cur["cond"] = _sha(rows)
            _save(ROOT / f"{cur['name']}.cond.pt", {"clean_condition_rows": _host(rows)})
        return rows

    def schedulers(n):
        video, audio = sched(n)
        cur["sigmas"] = {k: [round(float(x), 6) for x in torch.as_tensor(getattr(s, "sigmas", [])).flatten().tolist()]
                         for k, s in (("video", video), ("audio", audio))}
        cur["scheduler"] = type(video).__name__
        return video, audio

    def noise(generator, **kw):
        out = draw(generator, **kw)
        if "noise" not in cur:
            cur["noise"] = {k: (_sha(x), list(x.shape)) for k, x in zip(("condition", "video", "audio"), out) if x is not None}
            _save(ROOT / f"{cur['name']}.noise.pt", {k: _host(x) for k, x in zip(("condition", "video", "audio"), out)})
        return out

    def decode(vae, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, on_frames=None):
        host = rows if isinstance(rows, torch.Tensor) else pm.local_device_to_torch(rows)
        _save(ROOT / f"{cur['name']}.rows.pt", {"rows": host.detach().float().cpu().clone(), "F": num_latent_frames,
                                                "H": latent_height, "W": latent_width,
                                                "num_condition_video_rows": num_condition_video_rows})
        cur["rows"] = (_sha(host.float()), list(host.shape), num_latent_frames, latent_height, latent_width,
                       num_condition_video_rows)
        return dec(vae, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, on_frames=on_frames)

    def audio_decode(decoder, rows, *a, **kw):
        if isinstance(rows, torch.Tensor):
            _save(ROOT / f"{cur['name']}.audiorows.pt", {"rows": rows.detach().float().cpu().clone(), "args": [x for x in a if isinstance(x, int)]})
        return aud(decoder, rows, *a, **kw)

    pipeline._resolve_explicit_canvas, pipeline._encode_request_prompt, pipeline._encode_keyframes = canvas, encode, keyrows
    pipeline._build_schedulers, pipeline._decode_video, pipeline._decode_audio = schedulers, decode, audio_decode
    pipeline._build_presentation, pm.draw_request_latents = present, noise

    def render(name, frames, width, height, seed=SEED):
        rows = (frames - 5) // 17 * 5 + 2
        rows = rows * (height // 32) * (width // 32)
        need = 12.0 + FORWARDS * max(0.25, 1.85 * rows / 72576) * 1.05 + 45.0
        if time.time() + need > DEADLINE:
            short.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return False
        marks, steps, lines, dumps = {}, [], [], []
        cur.clear()
        cur.update(name=name, forced=(width, height) != SERVED)

        def on_event(event):
            now, k = time.perf_counter(), type(event).__name__
            if k == "DenoiseStep":
                steps.append(now)
                if "-fwd" in name:  # the padded target rows as the device holds them after this forward's update
                    try:
                        dumps.append(pm.local_device_to_torch(pipeline._tt_video.value).detach().float().cpu().clone())
                    except Exception as e:  # noqa: BLE001 - recorded, the render goes on
                        dumps.append(f"{type(e).__name__}: {e}"[:300])
            elif k in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300])
                          if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        os.environ["MINIMAX_H3_PROMPT_REUSE"] = "0"
        load1 = round(os.getloadavg()[0], 1)
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(prompt, seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=frames,
                           height=height, width=width, image=first.copy())
        except Exception as e:  # noqa: BLE001 - recorded
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        rec = {"name": name, "case": "ex4", "keyframes": "start frame only", "seed": seed, "frames": frames, "width": width,
               "height": height, "canvas_snap": "taken out for this request (not a served size)" if cur["forced"] else "as served",
               "num_inference_steps": FORWARDS + 1, "forwards": len(steps), "attention": "dense (H3_SOL_ATTN=0)",
               "flavor": cur.get("flavor"), "prompt_tokens": cur.get("prompt_tokens"), "embeds_shape": cur.get("embeds_shape"),
               "sigmas": cur.get("sigmas"), "scheduler": cur.get("scheduler"), "noise": cur.get("noise"),
               "clean_condition_rows_sha": cur.get("cond"), "final_rows": cur.get("rows"),
               "sampler_env": os.environ.get("MINIMAX_H3_SAMPLER", "unset: the pipeline's default"),
               "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
               "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
               "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
               "load1": load1, "pst": time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600)), "log": lines[:120]}
        if dumps:  # step_s of such a cell holds the readback's time too
            shape, cond = (cur["rows"][1], cur["rows"][5]) if "rows" in cur else (None, None)
            for k, raw in enumerate(dumps, 1):
                if isinstance(raw, torch.Tensor) and shape:
                    _save(ROOT / f"{name}.fwd{k}.pt", {"raw": raw.reshape(-1, shape[-1])[: shape[0] - cond].clone(),
                                                       "channels": shape[-1], "rows": shape[0] - cond, "step": k})
            rec["forward_dumps"] = [list(x.shape) if isinstance(x, torch.Tensor) else x for x in dumps]
        misses = [x.split("misses:", 1)[1] for x in lines if "program cache misses" in x and "misses:" in x]
        rec["cache_misses"] = sum(int(n) for n in re.findall(r": (\d+)", misses[-1])) if misses else None
        if error is None and len(steps) != FORWARDS:
            error = AssertionError(f"{len(steps)} forwards, wanted {FORWARDS}")
        if error is None and any("low-res first" in x or "refine pass" in x for x in lines):
            error = AssertionError("the request took a two-pass branch")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:1200]
            rec["rows_saved_before_the_error"] = (ROOT / f"{name}.rows.pt").exists()
            errors[name] = errors.get(name, 0) + 1
            errors_file.write_text(json.dumps(errors))
        else:
            video = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
            video.tofile(ROOT / f"{name}.yuv")
            rec["raw"] = {"shape": list(video.shape), "dtype": str(video.dtype), "fps": float(out.fps)}
            rec["crc32"] = f"{zlib.crc32(memoryview(np.ascontiguousarray(video)).cast('B')):08x}"
            (ROOT / f"{name}.ok").write_text(JOB + "\n")
            rec["ok"] = True
        _append("renders.jsonl", rec)
        logger.info(f"t1110 {name}: {'ok' if rec.get('ok') else rec.get('error')} render {rec['render_s']} s steps {rec['step_s']}")
        return True

    def todo():
        return [c for c in cells if not (ROOT / f"{c[0]}.ok").exists() and errors.get(c[0], 0) < 2]

    try:
        for cell in todo():
            try:
                if not render(*cell):
                    break
            except Exception as e:  # noqa: BLE001 - a cell's own set-up or saving failed: recorded, the job goes on
                errors[cell[0]] = errors.get(cell[0], 0) + 1
                errors_file.write_text(json.dumps(errors))
                _append("renders.jsonl", {"name": cell[0], "error": f"outside the pipeline call: {type(e).__name__}: {e}"[:800]})
                logger.info(f"t1110 {cell[0]}: {type(e).__name__}: {e}")
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
    left = [c[0] for c in todo()]
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB} left: {' '.join(left) or 'none'}\n")
    _append("setup.jsonl", {"kind": "end", "stopped": stopped[:1], "short": short[:1], "left": left, "errors": errors})
