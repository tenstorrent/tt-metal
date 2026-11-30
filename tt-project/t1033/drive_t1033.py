# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1033 device job (from t1026's drive_t1026.py, itself t1022's): the two-pass shape of the 10Eros-Max card's
workflow on the low-res first stage the head has: a small pass at 896x512, the head's hand-off, a short pass at
1344x768. Look and measurement only. Copied into the job's tree snapshot for one broker job, removed after; never
committed to the code branch. The pipeline file is not edited: every arm is set by the request's step count and the
two low-res switches, but `c8p3`, which also replaces the video sigma list (below).

One process, one model load of the file sulphur serves (v1/v1t.safetensors, run1033.sh) with warmup=False, yuv420,
1344x768, 10 s (243 frames), the bucketed path on t985's five-rung ladder, every forward dense (H3_SOL_ATTN=0).
  1. `base`: the dense full-resolution request at 4 forwards, which compiles its programs, its audio decoded
     untraced; then the audio decode warmed and captured, in the order `warmup()` has (setup.jsonl).
  2. The arms as blocks (#866: together their schedules need more AdaLN rows than the tables' 128), each one untimed
     clip (seed 6) and then the two cases of cases.json, seed 6 first, timed and exported as mp4 through the served
     yuv route (results.jsonl, clips <case>-<arm>.mp4). MINIMAX_H3_LOWRES_SCALE=2/3 in all:
     `6p2`  8 forwards (num_inference_steps=9), MINIMAX_H3_LOWRES_STEPS=6
     `5p3`  8 forwards, MINIMAX_H3_LOWRES_STEPS=5
     `3p1`  4 forwards (num_inference_steps=5), MINIMAX_H3_LOWRES_STEPS=3
     `2p2`  4 forwards, MINIMAX_H3_LOWRES_STEPS=2 (the served default cell, t1022's arm T, set by hand here)
     `c8p3` the extra arm pair, closer to the card's workflow: 11 forwards (num_inference_steps=12),
            MINIMAX_H3_LOWRES_STEPS=8, and the video sigma list `_build_schedulers` returns is replaced, in this
            driver only, by the whole 8-forward shift-12 list followed by the card's second-pass list (ComfyUI
            BasicScheduler linear_quadratic, 3 steps, denoise 0.3: about 0.813, 0.618, 0.347, 0). The head's own
            stage code then runs the small pass to its end (its 8th step lands on sigma 0, as in a single 8-forward
            pass), hands off at sigma 0.813 and runs 3 full-size forwards. Still the head's, not the card's:
            trilinear latent upscale, the request's own noise for the re-noise, Euler, and the audio on its own
            11-forward shift-3 list through both stages.
Each clip records the sigma lists the request ran on, the sigma of the hand-off as `lowres_handoff_rows` was called
with it, the noise it drew (sha256), its low-res log line and whether each forward ran sparse. A case whose mp4
exists is skipped: a job resubmitted after a preempt or a stop resumes. A step that no longer fits the job's time
stops the run (`stopped`); lines written so far stay. What each arm is expected to show is checked after everything
is on disk; a mismatch is written to proof-mismatch.jsonl and logged, not raised.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

sys.path.insert(0, os.environ["T1033_DIR"])
import fasth3_ab  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import (  # noqa: E402
    EROS_MAX_V1_TURBO,
    LOWRES_SCALE_ENV,
    LOWRES_STEPS_ENV,
    MiniMaxH3Pipeline,
    audio_latent_num_frames,
)
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ROOT = Path(os.environ["T1033_ROOT"])
DEADLINE = float(os.environ["T1033_DEADLINE"])
CASES = json.loads(Path(os.environ["T1033_CASES"]).read_text())  # s6 (the alley, seed 6), ex4 (old case 4, seed 42)
KEYS = list(CASES)  # in the file's order: seed 6 first
JOB = os.environ.get("T1033_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344, num_inference_steps=5)  # 10 s, 4 forwards: the served cell
LADDER = (21760, 33536, 48896, 76800, 120320)  # t985's: the low-res and full rungs of the 10 s clip among them
SCALE = "2/3"  # 1344x768 -> 896x512, latent 48x84 -> 32x56
BASE_ENV = {"H3_SOL_ATTN": "0", LOWRES_STEPS_ENV: "0"}  # every forward dense at full resolution
# arm -> (forwards of the small pass, forwards at full size, whether the video sigma list is the card-shaped one)
ARMS = {
    "6p2": (6, 2, False),
    "5p3": (5, 3, False),
    "3p1": (3, 1, False),
    "2p2": (2, 2, False),
    "c8p3": (8, 3, True),
}
ONLY = [a for a in os.environ.get("T1033_ARMS", "6p2,5p3,3p1,2p2,c8p3").split(",") if a]
KEEP = ("low-res", "attention:", "packed sequence", "adaLN tables", "program cache misses", "captur", "warmed", "VAE decode profile")
NEED, COLD = 30, 60  # seconds a warm request may take for the deadline check, and more for one that compiles
CAPTURES = [0]
REQ = {}  # what the request in flight is asked to do (card) and what its hooks saw


def card_tail(steps=3, denoise=0.3, threshold_noise=0.025):
    """The sigma list of ComfyUI's BasicScheduler(scheduler=linear_quadratic, steps, denoise) on a flow model whose
    sigma_max is 1: the last steps + 1 entries of the int(steps / denoise)-step list of comfy/samplers.py's
    linear_quadratic_schedule. For 3 steps at denoise 0.3: [0.813, 0.618, 0.347, 0.0]."""
    total = int(steps / denoise)
    linear_steps = total // 2
    linear = [i * threshold_noise / linear_steps for i in range(linear_steps)]
    diff = linear_steps - threshold_noise * total
    quadratic_steps = total - linear_steps
    coef = diff / (linear_steps * quadratic_steps**2)
    linear_coef = threshold_noise / linear_steps - 2 * diff / quadratic_steps**2
    const = coef * linear_steps**2
    quadratic = [coef * i**2 + linear_coef * i + const for i in range(linear_steps, total)]
    return [1.0 - x for x in linear + quadratic + [1.0]][-(steps + 1) :]


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _count_captures():
    """Count every trace capture of the process: tracing.py calls ttnn.begin_trace_capture once per device."""
    begin = ttnn.begin_trace_capture

    def counted(*args, **kwargs):
        CAPTURES[0] += 1
        return begin(*args, **kwargs)

    ttnn.begin_trace_capture = counted


def _hooks(pipeline):
    """Record every request's sigma lists, drawn noise and hand-off sigma; give a `card` request its sigma list."""
    build0, draw0, handoff0 = pipeline._build_schedulers, pm.draw_request_latents, pm.lowres_handoff_rows

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        if REQ.get("card"):
            first = ARMS["c8p3"][0]
            head = build0(first + 1)[0].sigmas[:-1]  # the small pass's own list, without its last 0
            sigmas = torch.cat([head, torch.tensor(card_tail(), dtype=head.dtype)])
            assert len(head) == first and len(sigmas) == num_inference_steps, (len(head), len(sigmas))
            # not through set_timesteps: it refuses a list that rises again; each stage's window is decreasing
            scheduler.sigmas = sigmas
            scheduler.timesteps = 1.0 - sigmas[:-1]
            scheduler.num_inference_steps = int(scheduler.timesteps.numel())
        REQ["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        REQ["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        REQ["noise_sha256"] = {
            "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
            "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16],
        }
        return out

    def handoff(*args, **kw):
        REQ["handoff_sigma"] = round(float(args[2]), 5)
        return handoff0(*args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents, pm.lowres_handoff_rows = build, draw, handoff


def _kept(lines):
    return logger.add(
        lambda m: lines.append(m.record["message"][:300]),
        level="INFO",
        filter=lambda r: any(k in r["message"] for k in KEEP) or fasth3_ab.keep(r["message"]),
    )


def _gen(pipeline, mesh_device, case, steps, card):
    marks, ends, lines, sparse = {}, [], [], []

    def on_event(event):
        now = time.perf_counter()
        name = type(event).__name__
        if name == "DenoiseStep":
            ends.append(now)
            sol = pipeline._transformer.transformer_blocks[-1].attn._sol
            sparse.append(bool(sol["on"] and not sol["dense_step"]))  # the attention's own test for the sparse op
        elif name in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    sink = _kept(lines)
    before = (mesh_device.num_program_cache_entries(), CAPTURES[0])
    REQ.clear()
    REQ["card"] = card
    error = out = None
    t = time.perf_counter()
    try:
        out = pipeline(case["video_prompt"], seed=case["seed"], on_event=on_event, **{**REQUEST, "num_inference_steps": steps})
    except Exception as e:  # recorded, then raised by the caller
        error = e
    finally:
        end = time.perf_counter()
        logger.remove(sink)
    start = marks.get("denoising", [t])[0]
    rec = {
        "wall_s": round(end - t, 3),
        "to_denoise_s": round(start - t, 3),  # the prompt encode before the first forward
        "step_s": [round(b - a, 3) for a, b in zip([start, *ends], ends)],
        "step_end_s": [round(s - start, 3) for s in ends],
        # a section's start and end marks alternate: its time is the sum of the pairs
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
        "programs_added": mesh_device.num_program_cache_entries() - before[0],
        "capture_calls": CAPTURES[0] - before[1],
        "misses": dict(pipeline.last_program_cache_misses),
        "sparse": sparse,
        "lowres_line": next((line for line in lines if "low-res" in line), None),
        "video_sigmas": REQ.get("video_sigmas"),
        "audio_sigmas": REQ.get("audio_sigmas"),
        "handoff_sigma": REQ.get("handoff_sigma"),
        "noise_sha256": REQ.get("noise_sha256"),
        "log": lines[:60],
    }
    if error is not None:
        rec["error"] = f"{type(error).__name__}: {error}"[:600]
    return out, rec, error


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1033(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_"))]:
        del os.environ[k]
    _count_captures()
    clips, stopped = [], []

    def write(name, rec):
        rec.update(job=JOB)
        with (ROOT / name).open("a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        logger.info(f"t1033 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")

    def fits(tag, need):
        if not stopped and time.time() + need > DEADLINE:
            stopped.append(f"out of time before {tag}: {DEADLINE - time.time():.0f} s left, needs about {need} s")
            logger.warning(f"t1033 {stopped[0]}")
        return not stopped

    def clip(arm, stages, kind, key, need, card=False, **more):
        """One pipeline call as one line of results.jsonl, a timed one of an arm kept as <case>-<arm>.mp4; None once
        the job's time no longer holds it."""
        if not fits(f"{arm}:{kind}:{key}", need):
            return None
        state = fasth3_ab.host_state()
        out, rec, error = _gen(pipeline, mesh_device, CASES[key], sum(stages) + 1, card)
        rec.update(state, arm=arm, kind=kind, key=key, seed=CASES[key]["seed"], stage_steps=stages, card=card, **more)
        if error is None and kind == "timed":
            tag, t = f"{key}-{arm}", time.perf_counter()
            export_video_audio_yuv(out.video, str(ROOT / f"{tag}.tmp.mp4"), fps=out.fps,
                                   audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
            os.replace(ROOT / f"{tag}.tmp.mp4", ROOT / f"{tag}.mp4")  # the mp4 marks the clip as kept
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps), export_s=round(time.perf_counter() - t, 3))
        del out
        write("results.jsonl", rec)
        if error is not None:
            raise error
        clips.append(rec)
        return rec

    state = fasth3_ab.host_state()
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    _hooks(pipeline)
    write("setup.jsonl", {
        "kind": "load", "load_s": round(time.perf_counter() - t0, 3), "weights": pipeline._lowres_weights(),
        "transformer_file": str(pipeline.transformer_file), "trace_denoise": pipeline.trace_denoise,
        "trace_audio": pipeline.trace_audio, "ladder": list(pipeline.bucket_ladder),
        "default_requests": pipeline.lowres_default_requests(), "programs": mesh_device.num_program_cache_entries(),
        "video_shift": float(pipeline.video_shift), "audio_shift": float(pipeline.audio_shift),
        "pdd": pipeline._pdd is not None, "card_tail": [round(x, 5) for x in card_tail()], "arms": {a: ARMS[a] for a in ONLY},
        **state,
    })
    # the file is the one sulphur serves, and the helper names the served request of its one default cell
    assert pipeline._lowres_weights() == EROS_MAX_V1_TURBO, pipeline._lowres_weights()
    assert pipeline.lowres_default_requests() == [REQUEST], pipeline.lowres_default_requests()

    # 1. a server's own full-resolution warm request, its audio decoded untraced; then the audio decode, eager and
    # only then captured: warmup()'s order and its flags, for the one length this job serves.
    channels = pipeline.audio_config["latent_channels"]
    pipeline._audio_warm_inputs = lambda: [torch.zeros(2, channels, audio_latent_num_frames(REQUEST["num_frames"]))]
    os.environ.update(BASE_ENV)
    trace_audio, lines = pipeline.trace_audio, []
    audio = {"kind": "audio", "trace_audio": trace_audio, **fasth3_ab.host_state()}
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    sink = None
    try:
        try:
            clip("dense", [0, 4], "base", KEYS[0], NEED + 2 * COLD, base=True, env=BASE_ENV)
        finally:
            for k in BASE_ENV:
                del os.environ[k]
        sink = _kept(lines)
        before, t = (mesh_device.num_program_cache_entries(), CAPTURES[0]), time.perf_counter()
        if trace_audio and fits("audio warm", COLD):
            pipeline._warm_audio_decode()
            audio.update(warm_s=round(time.perf_counter() - t, 3), warm_programs_added=mesh_device.num_program_cache_entries() - before[0])
    finally:
        pipeline.trace_audio, pipeline._warming_audio_trace = trace_audio, False
        if sink is not None and "warm_s" not in audio:
            logger.remove(sink)
    if "warm_s" in audio:
        try:
            t = time.perf_counter()
            pipeline._capture_audio(trace_audio)
        finally:
            logger.remove(sink)
        audio.update(capture_s=round(time.perf_counter() - t, 3), capture_calls=CAPTURES[0] - before[1],
                     programs_added=mesh_device.num_program_cache_entries() - before[0], log=lines[:20])
    write("setup.jsonl", audio)

    # 2. the arms, each a block: one untimed clip, then seed 6 and old case 4, timed and kept
    for arm in ONLY:
        low, full, card = ARMS[arm]
        env = {"H3_SOL_ATTN": "0", LOWRES_STEPS_ENV: str(low), LOWRES_SCALE_ENV: SCALE}
        todo = [key for key in KEYS if not (ROOT / f"{key}-{arm}.mp4").exists()]
        if not todo:
            logger.info(f"t1033 arm {arm}: its clips are on disk, skipped")
            continue
        if card and pipeline._pdd is not None:
            write("proof-mismatch.jsonl", {"arm": arm, "check": "pdd", "got": True, "want": False, "note": "arm not run"})
            continue
        os.environ.update(env)
        try:
            recs = [clip(arm, [low, full], "warm", todo[0], NEED + COLD, card, env=env)]
            recs += [clip(arm, [low, full], "timed", key, NEED, card, env=env, first_timed=key == todo[0]) for key in todo]
        finally:
            for k in env:
                os.environ.pop(k, None)
        if all(recs):
            (ROOT / f"arm-{arm}.done").write_text(f"job {JOB}\n")

    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    else:
        (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info("t1033 done")
    # the claim, after everything is on disk: every arm ran its small pass at latent 32x56 for `low` forwards and
    # `full` forwards at full size, all dense, handed off at the sigma its list has at index `low`, and no timed clip
    # compiled a program or captured a trace. Recorded, not raised.
    for rec in clips:
        if rec["kind"] == "base":
            continue
        low, full = rec["stage_steps"]
        sigmas = rec["video_sigmas"] or []
        checks = [
            ("lowres_line", rec["lowres_line"], f"low-res first stage: {low} of {low + full} forwards at latent 32x56"),
            ("forwards", len(rec["step_s"]), low + full),
            ("sparse", rec["sparse"], [False] * (low + full)),
            ("handoff_sigma", rec["handoff_sigma"], sigmas[low] if len(sigmas) > low else None),
        ]
        if rec["card"]:
            checks.append(("card_tail", sigmas[low:], [round(x, 5) for x in card_tail()]))
        if rec["kind"] == "timed":
            checks.append(("compiled", [rec["programs_added"], rec["capture_calls"]], [0, 0]))
        for name, got, want in checks:
            if got != want:
                write("proof-mismatch.jsonl", {"arm": rec["arm"], "kind": rec["kind"], "key": rec["key"], "check": name, "got": got, "want": want})
