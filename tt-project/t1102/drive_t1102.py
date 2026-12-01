# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1102 device driver: the card's two-pass recipe as ONE pipeline request, beside the same request without the new
settings. One model load a job; set-up as task 1094's driver (same ladder, warmup off, audio decode untraced), but
nothing of the pipeline is replaced: a request's settings go in through os.environ, as a serving worker's would.

Every clip: Mystic 0.25, start + last frame job (task 1086's frames 0 and 242), 10 s (243 frames), with sound, every
forward dense (H3_SOL_ATTN=0), the case's video text only.
  d4-<key>, d4r-<key>   no setting: 4 Euler forwards at 1344x768 (the dddd request), twice (run to run, steady times)
  2p-<key>, 2pr-<key>   one request: 8 lcm forwards at 896x512, bicubic upscale, 3 lcm refine forwards at 1344x768
  2p42-1024-<key>       one request: 4 lcm forwards at 640x480, bicubic upscale, 2 refine forwards at 1024x768
  2ptri-<key>           as 2p with MINIMAX_H3_LOWRES_UPSCALE=trilinear (the setting's other value has run on a device)
<key> = fl-c<case>-s<seed>. Resumable: an item whose .ok file exists is skipped.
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
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1102_ROOT"])
DEADLINE = float(os.environ["T1102_DEADLINE"])
JOB = os.environ.get("T1102_JOB", "")
CASES = json.loads(Path(os.environ["T1102_CASES"]).read_text())
assert not any(w in c["video_prompt"] for c in CASES.values() for w in ("Reference sheet", "Top Row", "Generated video:")), "sheet prompt"
FRAMES_DIR = Path(os.environ["T1102_FRAMES"]) / "1344x768"

FRAMES = 243
FULL = (1344, 768)
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))  # task 1094's
SETTINGS = ("MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_REFINE_STEPS",
            "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE")
TWO = {"MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "8", "MINIMAX_H3_LOWRES_SCALE": "2/3",
       "MINIMAX_H3_REFINE_STEPS": "3"}
SMALL = {"MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "4", "MINIMAX_H3_LOWRES_SCALE": "5/8",
         "MINIMAX_H3_REFINE_STEPS": "2"}
# name, case, seed, (width, height), settings, low-res latent
ITEMS = [
    ("d4-fl-c4-s42", "4", 42, FULL, {}, None),
    ("d4r-fl-c4-s42", "4", 42, FULL, {}, None),
    ("2p-fl-c4-s42", "4", 42, FULL, TWO, "32x56"),
    ("2pr-fl-c4-s42", "4", 42, FULL, TWO, "32x56"),
    ("2p-fl-ca-s6", "a", 6, FULL, TWO, "32x56"),
    ("d4-fl-cx-s42", "x", 42, FULL, {}, None),
    ("2p42-1024-fl-c4-s42", "4", 42, (1024, 768), SMALL, "30x40"),
    ("2ptri-fl-ca-s6", "a", 6, FULL, {**TWO, "MINIMAX_H3_LOWRES_UPSCALE": "trilinear"}, "32x56"),
]
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "device (dispatch)", "blend  ", "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "sampler",
        "low-res first", "refine pass")


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _numbers(profile):
    return {k: round(float(v), 4) for k, v in (profile or {}).items() if isinstance(v, (int, float, np.floating))}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1102(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for m in ("stopped", "done"):
        (ROOT / m).unlink(missing_ok=True)
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}
    assert {k: v for k, v in switches.items() if k.startswith("H3_SOL_")} == {"H3_SOL_ATTN": "0"}, switches
    assert not any(k in os.environ for k in SETTINGS), "a request setting is in the job's own environment"
    errors_file = ROOT / "errors.json"
    errors = json.loads(errors_file.read_text()) if errors_file.exists() else {}

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    assert pipeline._lowres_weights() == policy.EROS_MAX_V1_TURBO_MYSTIC_025, pipeline._lowres_weights()
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0)
    assert pipeline._pdd is None and pipeline._requested_sol_schedule() is None
    pipeline._warming_audio_trace, pipeline.trace_audio = getattr(pipeline, "trace_audio", False), False  # as task 1094
    vae = pipeline._vae
    _append("setup.jsonl", {"kind": "load", "load_s": round(time.perf_counter() - t0, 3),
                            "weights": pipeline._lowres_weights(), "transformer_file": str(pipeline.transformer_file),
                            "trace_denoise": pipeline.trace_denoise, "ladder": list(pipeline.bucket_ladder),
                            "switches": switches, "attention": "dense ring (H3_SOL_ATTN=0)"})
    warm = set()

    def render(name, case, seed, size, settings, lowres):
        width, height = size
        first = int(settings.get("MINIMAX_H3_LOWRES_STEPS", 4))
        refine = int(settings.get("MINIMAX_H3_REFINE_STEPS", 0))
        shape = (size, lowres)
        need = 14.0 + (first * 0.8 + refine * 2.0 if lowres else first * 2.0) * 1.05 + (0.0 if shape in warm else 45.0)
        if time.time() + need > DEADLINE:
            stopped.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return False
        marks, steps, lines = {}, [], []

        def on_event(event):
            now, k = time.perf_counter(), type(event).__name__
            if k == "DenoiseStep":
                steps.append(now)
            elif k in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300])
                          if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        keys = {}
        for k, n in (("image", 0), ("last_image", FRAMES - 1)):
            keys[k] = Image.open(FRAMES_DIR / f"c{case}-s{seed}-f{n}.png").convert("RGB")
            assert keys[k].size == FULL, keys[k].size
            if size != FULL:  # the 1024x768 stream size: the centre columns of the 1344x768 frame
                left = (FULL[0] - width) // 2
                keys[k] = keys[k].crop((left, 0, left + width, height))
        os.environ["MINIMAX_H3_PROMPT_REUSE"] = "0"
        os.environ.update(settings)
        vae.last_decode_profile = None
        load1 = round(os.getloadavg()[0], 1)
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(CASES[case]["video_prompt"], seed=seed, on_event=on_event, num_inference_steps=first + 1,
                           num_frames=FRAMES, height=height, width=width, **keys)
        except Exception as e:  # noqa: BLE001 - recorded, the item is retried once in a later job
            error = e
        finally:
            end = time.perf_counter()
            for k in SETTINGS:
                os.environ.pop(k, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        rec = {"name": name, "case": case, "seed": seed, "width": width, "height": height, "settings": settings,
               "num_inference_steps": first + 1, "first_forwards": first, "refine_forwards": refine,
               "prompt_kind": "clean prompt", "prompt_head": CASES[case]["video_prompt"][:80],
               "prompt_sha256": hashlib.sha256(CASES[case]["video_prompt"].encode()).hexdigest()[:12],
               "attention": "dense ring (H3_SOL_ATTN=0)", "render_s": round(end - t, 3),
               "to_denoise_s": round(start - t, 3), "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
               "sections_at": {n: [round(x - t, 3) for x in m] for n, m in marks.items()},
               "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
               "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "load1": load1,
               "pst": time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600)), "log": lines[:80]}
        misses = [x.split("misses:", 1)[1] for x in lines if "program cache misses" in x and "misses:" in x]
        rec["cache_misses"] = sum(int(n) for n in re.findall(r": (\d+)", misses[-1])) if misses else None
        if shape not in warm or rec["cache_misses"]:
            rec["not_steady"] = f"first request of its sizes in this job: {shape not in warm}, {rec['cache_misses']} cache misses"
        warm.add(shape)
        new = [x for x in lines if "low-res first" in x or "refine pass" in x]
        if error is None and len(steps) != first + refine:
            error = AssertionError(f"{len(steps)} forwards, wanted {first} + {refine}")
        if error is None and lowres:
            want = (f"low-res first stage: {first} of {first} forwards at latent {lowres}", f"refine pass: {refine} forwards")
            if not all(any(w in x for x in new) for w in want):
                error = AssertionError(f"not the two-pass path: {new}")
        if error is None and not lowres and new:
            error = AssertionError(f"a request without the settings took a new branch: {new}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            errors[name] = errors.get(name, 0) + 1
            errors_file.write_text(json.dumps(errors))
        else:
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
            frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
            frames.tofile(ROOT / f"{name}.yuv")
            rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
            rec["crc32"] = f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"
            np.save(ROOT / f"{name}.aud.npy", out.audio[0].detach().cpu().float().numpy())
            (ROOT / f"{name}.ok").write_text(JOB + "\n")
            rec["kept"] = True
        _append("renders.jsonl", rec)
        if rec.get("kept"):
            _append("results.jsonl", {k: v for k, v in rec.items() if k != "log"})
        logger.info(f"t1102 {name}: {'kept' if rec.get('kept') else rec.get('error')} render {rec['render_s']} s steps {rec['step_s']}")
        return True

    def todo():
        return [i for i in ITEMS if not (ROOT / f"{i[0]}.ok").exists() and errors.get(i[0], 0) < 2]

    try:
        for item in todo():
            try:
                if not render(*item):
                    break
            except Exception as e:  # noqa: BLE001 - an item's own set-up or saving failed: recorded, the job goes on
                errors[item[0]] = errors.get(item[0], 0) + 1
                errors_file.write_text(json.dumps(errors))
                _append("renders.jsonl", {"name": item[0], "error": f"outside the pipeline call: {type(e).__name__}: {e}"[:800]})
                logger.info(f"t1102 {item[0]}: {type(e).__name__}: {e}")
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
    left = [i[0] for i in todo()]
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB} left: {' '.join(left) or 'none'}\n")
    _append("setup.jsonl", {"kind": "end", "stopped": stopped[:1], "left": left, "errors": errors})
