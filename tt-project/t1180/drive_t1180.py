# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""drive_t1180.py: the blx04 broker job of task #1180 (run1180.sh copies it into the tree as a test and removes it).

One ref2va model load of the low-step ErosMax file (v1t) with no switch set, then the plan's reference clips
(10 s, 1344x768, the case's sheet and prompt), each in one of two arms from the same start noise:
  a  the tree default: no Sol switch in the environment
  b  H3_SOL_ATTN=0, set only around the request (the pipeline reads it per request): every forward dense
Nothing is tuned or timed for speed. Per clip a record (<name>.json, written last: a clip with a record is skipped by
a later job, so a stopped job resumes) holds the arm's environment, the dense/sparse pattern that ran, the sha256 of
the start noise, block 0's four settings and the seconds of each forward; the lossless frames (<name>.yuv, yuv420)
and the audio (<name>.aud.npy) are kept beside it.

Plan token: <case>-f<forwards>-<arm>-s<seed>; the clip's name is v1t-<token>. Arm a's clips come first in a plan: a
change of arm releases the denoise traces, so each arm is one block.
"""
# READY1180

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

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1180_ROOT"])
DEADLINE = float(os.environ["T1180_DEADLINE"])
JOB = os.environ.get("T1180_JOB", "")
SHA = os.environ.get("T1180_SHA", "")
PLAN = [x for x in os.environ.get("T1180_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1180_OPT", "").split(",") if x]
UNSET = ("MINIMAX_H3_AGMM_MODE", "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY",
         "H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", policy.SOL_DENSE_JOB_ENV, "MINIMAX_H3_LOWRES_STEPS")
FORWARD_S = 4.0  # planning only, until this job has timed a forward of its own
WIDTH, HEIGHT, N = 1344, 768, policy.get_num_frames(10)
ARMS = {"a": {}, "b": {"H3_SOL_ATTN": "0"}}  # what each arm adds to the environment around its request
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "attention: ", "ref2va", "references=", "T1180")


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "tree": SHA[:12], **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def clip_of(token):
    m = re.fullmatch(r"(ex\d+)-f(\d+)-([ab])-s(\d+)", token)
    assert m, f"plan token {token!r}"
    return {"name": f"v1t-{token}", "token": token, "case": m.group(1), "forwards": int(m.group(2)), "arm": m.group(3),
            "seed": int(m.group(4))}


def block0_settings(pipeline):
    """Block 0's four settings as built: the all-gather matmul pins (BALANCED sets them, ACCURATE leaves them None)
    and the fidelity of the to_qkv, FF up and ring attention matmuls."""
    b0 = pipeline._transformer.transformer_blocks[0]
    return {
        "ff1_pins": b0._ff1_pins is not None,
        "qkv_pins": b0.attn._qkv_pins is not None,
        "qkv_mm": str(b0.attn.qkv_compute_kernel_config.math_fidelity),
        "ff1_mm": str(b0.ff1_compute_kernel_config.math_fidelity),
        "sdpa_mm_override": str(b0.attn.sdpa_matmul_fidelity),  # None: the op's own fidelity, the config below
        "sdpa_mm": str(b0.attn.sdpa_compute_kernel_config.math_fidelity),
    }


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1180(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1180_CASES"]))
    for k in UNSET:
        assert k not in os.environ, f"{k} is set"
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "empty plan"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1180_"))}

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
        vae_output_type="yuv420", warmup=False)
    pipeline.trace_audio, pipeline._warming_audio_trace = False, True  # the ref2va worker decodes audio eagerly
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    try:
        block0 = block0_settings(pipeline)
    except Exception as e:  # a finding to report, not a reason to lose the run
        block0 = {"error": f"{type(e).__name__}: {e}"[:300]}
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "speed_defaults_off_by_stem": Path(str(pipeline.transformer_file)).stem in policy.PRUNED_SPEED_DEFAULTS_OFF,
        "block0": block0, "switches": switches, "requested_sol": str(requested), "load1": round(os.getloadavg()[0], 1),
    })
    logger.info(f"T1180 load_switches {json.dumps(switches)}")
    logger.info(f"T1180 load {load_s} s, weights {str(weights)[:12]}, requested sol {requested}, tree {SHA[:12]}, block 0 {json.dumps(block0)}")
    assert weights == policy.EROS_MAX_V1_TURBO, weights

    req = {}
    dense0, draw0 = pipeline._is_sol_dense_step, pm.draw_request_latents

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        return out

    pipeline._is_sol_dense_step, pm.draw_request_latents = dense_step, draw
    compiled = set()

    def per_forward():
        best = 0.0
        try:
            for line in open(ROOT / "progress.jsonl"):
                r = json.loads(line)
                if r.get("job") == JOB and r.get("step", 0) > 1:
                    best = max(best, float(r["step_s"]))
        except OSError:
            pass
        return min(best, 2 * FORWARD_S) or FORWARD_S

    def render(c):
        name, forwards, case, arm = c["name"], c["forwards"], cases[c["case"]], c["arm"]
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        req.clear()
        error = out = None
        os.environ.update(ARMS[arm])
        arm_env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("H3_SOL")}
        asked = str(pipeline._requested_sol_schedule())
        t = time.perf_counter()
        try:
            out = pipeline(case["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=forwards + 1, num_frames=N,
                           height=HEIGHT, width=WIDTH, references=[MiniMaxH3Reference(image=Image.open(case["sheet"]).convert("RGB"))])
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            for k in ARMS[arm]:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        flags, sol = req.get("dense_steps", []), getattr(pipeline, "_sol_schedule", None)
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "seed": c["seed"], "forwards": forwards, "size": f"{WIDTH}x{HEIGHT}",
            "arm": arm, "arm_env": arm_env, "load_switches": switches, "requested_sol": asked,
            "frames": N, "weights": weights, "block0": block0, "dense_calls": flags,
            # No Sol schedule in force: every forward ran the dense ring (`_is_sol_dense_step` answers False then).
            "pattern_ran": "d" * forwards if sol is None else "".join("d" if f else "s" for f in flags[-forwards:]),
            "noise_sha256": req.get("noise_sha256"),
            "sol_schedule": str(sol), "num_inference_steps": forwards + 1,
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)], "log": lines[:60],
        }
        if error is None and len(steps) != forwards:
            error = AssertionError(f"{name}: {len(steps)} forwards ran, not {forwards}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            _append("renders.jsonl", rec)
            raise error
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        assert frames.shape == (N, HEIGHT * 3 // 2, WIDTH) and frames.dtype == np.uint8, (frames.shape, frames.dtype)
        luma = frames[:: N // 8, :HEIGHT]  # that the clip is a picture, not a flat or broken one
        rec.update(fps=float(out.fps), sampling_rate=int(out.sampling_rate),
                   crc32=f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}",
                   luma_mean=round(float(luma.mean()), 2), luma_std=round(float(luma.std()), 2))
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
        rec["save_s"] = round(time.perf_counter() - end, 2)
        _append("renders.jsonl", rec)
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "tree": SHA, **rec}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1180 kept {name}: arm {arm}, arm env {json.dumps(arm_env)}, pattern {rec['pattern_ran']}, {rec['render_s']} s, "
                    f"steps {rec['step_s']}, noise {json.dumps(rec['noise_sha256'])}, crc32 {rec['crc32']}, "
                    f"luma {rec['luma_mean']} +- {rec['luma_std']}")

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            warm = (c["forwards"], c["arm"]) in compiled  # a change of arm releases the denoise traces
            need = 22.0 + c["forwards"] * per_forward() * 1.04 + (0.0 if warm else 45.0)
            if time.time() + need > DEADLINE:
                stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
                logger.warning(f"T1180 out of time: {stopped[-1]}")
                break
            render(c)
            compiled.clear()
            compiled.add((c["forwards"], c["arm"]))
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1180 stopped by a signal: what is kept stays")
    finally:
        pipeline._is_sol_dense_step, pm.draw_request_latents = dense0, draw0
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped[:3] or ["not rendered"]) + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1180 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
