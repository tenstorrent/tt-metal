# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1070 blx04 driver (from t979's drive_t979.py): the per-request dense step count H3_SOL_DENSE_STEPS_JOB on one
t2va pipeline of Mystic 0.25 (v1tm025), loaded once with sulphur's worker switches (H3_SOL_ATTN=1, H3_SOL_TAU=1.13,
H3_SOL_DENSE_STEPS=3, MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160, set by run1070.sh before the load), yuv420, warmup=False.

One request, one seed: the start and last frame of T1070_CASE with its prompt, 10 s (243 frames), 1344x768, 4
forwards. In order: two untimed warm-up clips with the switch unset, then `unset_a` (ddds), `two` (the switch at 2:
ddss), `one` (at 1: dsss), `unset_b` (unset again: ddds). The switch is set in the environment around the pipeline
call and restored after it, as sulphur's request_env does.

Each clip records the dense/sparse flag the pipeline gave the transformer at every step (observed, not recomputed),
each step's end time, the pipeline's `denoise breakdown` and `program cache misses` lines, the program and trace
counts and every rung's warm flag before and after, and the sha256 of the decoded frames and of the audio. The rule
(RULE.txt, written before the job) is applied at the end and saved as verdict.json. A preempted job starts over: the
six clips need one process.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

sys.path.insert(0, os.environ["T1070_DIR"])  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

import torch  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import policy  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.tracing import live_tracers  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ROOT = Path(os.environ["T1070_ROOT"])
CASE = json.loads(Path(os.environ["T1070_CASE"]).read_text())
DEADLINE = float(os.environ["T1070_DEADLINE"])
SWITCH = policy.SOL_DENSE_STEPS_JOB_ENV
FORWARDS, SEED = 4, 4243
#: clip, the switch's value for it (None: unset), the flags it must run
CLIPS = [("warm1", None, "ddds"), ("warm2", None, "ddds"), ("unset_a", None, "ddds"), ("two", "2", "ddss"),
         ("one", "1", "dsss"), ("unset_b", None, "ddds")]
KEEP = ("denoise breakdown", "program cache misses", "attention:", SWITCH, "captured", "adaLN tables")

FLAGS: list[bool] = []
_set_dense = MiniMaxH3Transformer3DModel.set_sol_dense_step


def _record_dense(self, dense):
    FLAGS.append(bool(dense))
    return _set_dense(self, dense)


MiniMaxH3Transformer3DModel.set_sol_dense_step = _record_dense


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _counts(pipeline, mesh_device):
    """Programs, captured tracers of any module, captured denoise traces of this transformer, each rung's warm flag."""
    transformer, denoise = pipeline._transformer, 0
    if transformer is not None:
        traced = getattr(type(transformer), "block_stack", None) or type(transformer).run_blocks
        tracers = [traced._tracers.get(transformer), *traced._tracers_keyed.get(transformer, {}).values()]
        denoise = sum(bool(tracer.trace_captured) for tracer in tracers if tracer is not None)
    rungs = {str(key): [bool(state.warm), sorted(state.warm_lofi), repr(state.shape_key)]
             for key, state in (*pipeline._buckets.items(), ("request", pipeline._request_state))}
    return {"programs": mesh_device.num_program_cache_entries(),
            "traces_live": sum(bool(tracer.trace_captured) for tracer in live_tracers()), "traces_denoise": denoise,
            "warm": rungs, "sol": repr(pipeline._sol_schedule)}


def _gen(pipeline, mesh_device, value, frames):
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(lambda m: lines.append(m.record["message"][:400]), level="INFO",
                      filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP))
    del FLAGS[:]
    before = _counts(pipeline, mesh_device)
    was = os.environ.pop(SWITCH, None)
    if value is not None:
        os.environ[SWITCH] = value
    try:
        t0 = time.perf_counter()
        out = pipeline(CASE["video_prompt"], seed=SEED, num_frames=243, height=768, width=1344,
                       num_inference_steps=FORWARDS + 1, on_event=on_event, **frames)
        t1 = time.perf_counter()
    finally:
        os.environ.pop(SWITCH, None)
        if was is not None:
            os.environ[SWITCH] = was
        logger.remove(sink)
    after = _counts(pipeline, mesh_device)
    open_, dur, start, steps = {}, {}, {}, []
    for kind, name, t in ev:
        if kind == "SectionStart":
            open_[name] = t
            start.setdefault(name, t)
        elif kind == "SectionEnd" and name in open_:
            dur[name] = dur.get(name, 0.0) + t - open_.pop(name)
        elif kind == "DenoiseStep":
            steps.append(t)
    den = start.get("denoising", t0)
    ends = [round(t - den, 4) for t in steps]  # from the start of the denoising section
    rec = {"wall_s": round(t1 - t0, 4), "sections_s": {key: round(v, 4) for key, v in dur.items()},
           "section_start_s": {key: round(v - t0, 4) for key, v in start.items()}, "step_end_s": ends,
           "step_s": [round(b - a, 4) for a, b in zip([0.0, *ends], ends)],
           "flags": "".join("d" if flag else "s" for flag in FLAGS), "log": lines,
           "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
           "before": before, "after": after}
    return out, rec


def _psnr(a, b):
    if a.shape != b.shape:
        return None
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return "identical" if mse == 0 else round(10 * np.log10(255.0**2 / mse), 2)


def _verdict(recs, psnr):
    """RULE.txt, as written before the job."""
    by = {rec["clip"]: rec for rec in recs}
    kept = [by[name] for name in ("unset_a", "two", "one", "unset_b")]
    base = by["warm2"]["after"]
    ref = by["unset_a"]["step_s"]
    dense_s, sparse_s = (ref[1] + ref[2]) / 2, ref[3]
    as_asked = all(
        ("d" if abs(step - dense_s) < abs(step - sparse_s) else "s") == flag
        for rec in kept for step, flag in zip(rec["step_s"][1:], rec["expect"][1:])
    )
    checks = {
        "flags as asked": all(rec["flags"] == rec["expect"] for rec in recs),
        "no program compiled after warm-up": all(rec["after"]["programs"] == base["programs"] for rec in kept)
        and all(not any(rec["cache_misses"].values()) for rec in kept),
        "no trace captured after warm-up": all(
            (rec["after"]["traces_live"], rec["after"]["traces_denoise"])
            == (base["traces_live"], base["traces_denoise"]) for rec in kept),
        "every rung's warm flag and the schedule unchanged after warm-up": all(
            (rec[at]["warm"], rec[at]["sol"]) == (base["warm"], base["sol"]) for rec in kept for at in ("before", "after")),
        "no ignored-switch line": not any(SWITCH in line for rec in recs for line in rec["log"]),
        "each clip in the warm time range": all(rec["wall_s"] <= 1.15 * by["warm2"]["wall_s"] for rec in kept),
        "forward times dense or sparse as asked": as_asked and sparse_s < dense_s,
        "the two unset clips identical": psnr["unset_a~unset_b"]["frames"] == "identical"
        and psnr["unset_a~unset_b"]["audio"],
        "the switch changed the clip": psnr["unset_a~two"]["frames"] != "identical"
        and psnr["unset_a~one"]["frames"] != "identical",
    }
    return {"pass": all(checks.values()), "checks": checks, "dense_forward_s": round(dense_s, 4),
            "sparse_forward_s": round(sparse_s, 4), "psnr": psnr,
            "wall_s": {rec["clip"]: rec["wall_s"] for rec in recs},
            "step_s": {rec["clip"]: rec["step_s"] for rec in recs},
            "flags": {rec["clip"]: rec["flags"] for rec in recs}}


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1070(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    os.environ.pop(SWITCH, None)
    frames = {"image": Image.open(CASE["first"]).convert("RGB"), "last_image": Image.open(CASE["last"]).convert("RGB")}
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    setup = {"up_s": round(time.perf_counter() - t0, 1), "file": str(pipeline.transformer_file),
             "trace_denoise": bool(pipeline.trace_denoise), "trace_audio": bool(pipeline.trace_audio),
             "sol": repr(pipeline._requested_sol_schedule()), "programs": mesh_device.num_program_cache_entries(),
             "case": {key: CASE[key] for key in ("ex", "first", "last")}, "seed": SEED, "forwards": FORWARDS}
    logger.info(f"t1070 pipeline up {json.dumps(setup)}")
    (ROOT / "setup.json").write_text(json.dumps(setup) + "\n")
    recs, video, audio = [], {}, {}
    for name, value, expect in CLIPS:
        if time.time() + (60 if name == "warm1" else 25) > DEADLINE:
            (ROOT / "stopped").write_text(f"before {name}: {DEADLINE - time.time():.0f} s left\n")
            logger.warning(f"t1070 out of time before {name}: a rerun starts over")
            return
        state = fasth3_ab.host_state()
        logger.info(f"t1070 clip {name} starts: {SWITCH}={value}")
        out, rec = _gen(pipeline, mesh_device, value, frames)
        rec.update(state, clip=name, switch=value, expect=expect, job=os.environ.get("T1070_JOB", ""),
                   host=os.uname().nodename, utc=time.strftime("%F %T", time.gmtime()))
        clip = out.video.result() if hasattr(out.video, "result") else out.video
        clip = np.ascontiguousarray(clip)  # the decoded frames, raw, before any encode
        sound = torch.as_tensor(out.audio[0]).float().cpu().numpy()
        rec.update(frames_shape=list(clip.shape), frames_sha256=hashlib.sha256(clip.tobytes()).hexdigest(),
                   audio_sha256=hashlib.sha256(sound.tobytes()).hexdigest())
        if not name.startswith("warm"):
            video[name], audio[name] = clip, sound
            t = time.perf_counter()
            export_video_audio_yuv(clip, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps,
                                   audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")
            rec["export_s"] = round(time.perf_counter() - t, 3)
        del out
        recs.append(rec)
        with (ROOT / "results.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t1070 clip {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
    psnr = {f"unset_a~{other}": {"frames": _psnr(video["unset_a"], video[other]),
                                 "audio": bool(np.array_equal(audio["unset_a"], audio[other]))}
            for other in ("unset_b", "two", "one")}
    verdict = _verdict(recs, psnr)
    (ROOT / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    logger.info(f"t1070 verdict {json.dumps(verdict)}")
    (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
