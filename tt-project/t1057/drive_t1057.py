# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1057 device job (from t1048's drive_t1048.py): the cells of the refine switch MINIMAX_H3_REFINE_STEPS. Text jobs,
10 s (243 frames) at 1344x768 with sound, shift 12 video / 3 audio, the pipeline's own export, on the slow-camera
wording of cases 4 and 1 (cases.json). Every arm of a clip starts from the same noise (same seed; the sha256 of every
noise draw is in results.jsonl: the first is the starting noise, a refine pass draws a second one).

One process, one model load, warmup=False, yuv420, the bucketed path on the five-rung ladder, no attention, low-res,
sampler or refine switch in the environment at the load: the tree's own defaults. Per request the driver sets
  MINIMAX_H3_SAMPLER=euler or =lcm     (checked against the pipeline's `sampler: lcm` log lines)
  MINIMAX_H3_REFINE_STEPS=N            for a refine arm (checked: its `refine pass:` line and N more forwards, all dense)
  H3_SOL_DENSE_JOB=1                   for a dense reference (every step dense on the same traces)
and records the per-step dense flags the pipeline computed (with no Sol schedule in force, as after H3_SOL_ATTN=0,
every forward is dense and its flag reads False).

Labels (T1057_LABEL; run1057.sh picks the model file):
  turbo   v1 Turbo. Block 1: the plain 8-forward Euler clip of case 4 seed 42 with the refine switch unset (the same
          order as task 1048's first kept clip: one warm-up clip, then this one). Block 2, after H3_SOL_ATTN=0 and
          MINIMAX_H3_LOWRES_STEPS=0 are set as task 1045's dense label set them (after the load): 8 LCM forwards + 3
          refine forwards, case 4 seed 42; the frames handed to the encoder are also written raw (<name>.yuv).
  base    v1 Turbo on a tree without the switch: block 1 of `turbo` only (run only if that clip is not identical to
          task 1048's).
  mystic  Mystic 0.25. Block 1: 8-forward Euler at the tree default (the control) and dense (the background and VBench
          reference), cases 4 and 1, seeds 42 and 43. Block 2: 8 LCM + 3 refine. Block 3: 6 LCM + 3 refine.
  mysticd Mystic 0.25, every forward of every arm dense (H3_SOL_DENSE_JOB=1 on each request, as serving asks for
          Mystic text jobs over 6 s): 8-forward Euler control, 8 LCM + 3 refine, 6 LCM + 3 refine, one block each.
Arms run as blocks (the step schedules of all arms need more AdaLN rows than the tables hold); each block starts with
one untimed warm-up clip of its own arm (case 4, seed 1, not kept). A clip on disk is skipped, so a rerun resumes.
Copied into the job's tree copy for one broker job, removed after; never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1057_ROOT"])
DEADLINE = float(os.environ["T1057_DEADLINE"])
LABEL = os.environ["T1057_LABEL"]  # turbo | base | mystic
CASES = json.loads(Path(os.environ["T1057_CASES"]).read_text())
JOB = os.environ.get("T1057_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344)
LADDER = (21760, 33536, 48896, 76800, 120320)
REFINE_ENV = "MINIMAX_H3_REFINE_STEPS"  # by name: the `base` label's tree has no policy.REFINE_STEPS_ENV
WEIGHTS = policy.EROS_MAX_V1_TURBO_MYSTIC_025 if LABEL.startswith("mystic") else policy.EROS_MAX_V1_TURBO
DENSE_1045 = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}  # task 1045's dense label, set after the load
FORWARD_S = 1.95  # a dense forward before this label's jobs have measured one
SOL8 = [True] * 3 + [False] * 5  # the tree default of an 8-forward 10 s text job on these two files
KEEP = (
    "packed sequence",
    "adaLN tables",
    "program cache misses",
    "denoise breakdown",
    "VAE decode profile",
    "device (dispatch)",
    "blend  ",
    "sampler: lcm",
    "refine pass",
    "low-res",
    "attention: ",
)


def arm(sampler, main, refine, attention, **kw):
    return dict(sampler=sampler, main=main, refine=refine, attention=attention, **kw)


# a block: (the switches set before it, its arms); clips of a block: seed by seed, case by case, arm by arm
PLAIN = arm("euler", 8, 0, "sol", flags=SOL8)
if LABEL == "mystic":
    PAIRS = [("4", 42), ("1", 42), ("4", 43), ("1", 43)]
    BLOCKS = [
        ({}, {"mystic-ctl": PLAIN, "mystic-dense": arm("euler", 8, 0, "dense", flags=[True] * 8)}),
        ({}, {"mystic-8p3-lcm": arm("lcm", 8, 3, "sol", flags=SOL8)}),
        ({}, {"mystic-6p3-lcm": arm("lcm", 6, 3, "sol")}),  # the 6-forward flags are recorded, not asserted
    ]
elif LABEL == "mysticd":
    PAIRS = [("4", 42), ("1", 42), ("4", 43), ("1", 43)]
    BLOCKS = [
        ({}, {"mysticd-ctl": arm("euler", 8, 0, "dense", flags=[True] * 8)}),
        ({}, {"mysticd-8p3-lcm": arm("lcm", 8, 3, "dense", flags=[True] * 8)}),
        ({}, {"mysticd-6p3-lcm": arm("lcm", 6, 3, "dense", flags=[True] * 6)}),
    ]
else:
    PAIRS = [("4", 42)]
    BLOCKS = [({}, {"turbo-plain": PLAIN})]
    if LABEL == "turbo":
        BLOCKS.append((DENSE_1045, {"turbo-8p3-lcm-dense": arm("lcm", 8, 3, "off", flags=[False] * 8, raw=True)}))


def clips_of(arms):
    return [(f"{stem}-c{case}-s{seed}", a, case, seed) for case, seed in PAIRS for stem, a in arms.items()]


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL)
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _forward_s():
    """Longest steady forward of a kept clip seen so far in this label's jobs (progress.jsonl is written step by
    step), at most twice the first guess: one stalled step must not end every later job early."""
    best = 0.0
    p = ROOT / "progress.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("step", 0) > 1 and not str(rec.get("name", "")).startswith("warm_"):
                best = max(best, float(rec.get("step_s", 0.0)))
    return min(best, 2 * FORWARD_S)


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:5]:
        k, v = line.split(":")
        mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {
        "load1": round(os.getloadavg()[0], 1),
        "mem_free_gb": mem.get("MemFree"),
        "mem_avail_gb": mem.get("MemAvailable"),
    }


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1057(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [
        k
        for k in os.environ
        if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_")) or k in (policy.SAMPLER_ENV, REFINE_ENV)
    ]:
        del os.environ[k]
    assert (LABEL == "base") != hasattr(policy, "REFINE_STEPS_ENV"), "the tree copy does not fit the label"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    assert pipeline._lowres_weights() == WEIGHTS, pipeline._lowres_weights()
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0), (pipeline.video_shift, pipeline.audio_shift)
    assert pipeline._pdd is None, "a file with PDD heads takes no refine pass"
    requested = pipeline._requested_sol_schedule()
    assert requested is not None, "the tree default for this pipeline is dense: the arm list assumes Sol attention"
    # the audio decode untraced for every clip, the flags of the standard job's own first clip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    _append(
        "setup.jsonl",
        {
            "kind": "load",
            "load_s": round(time.perf_counter() - t0, 3),
            "weights": pipeline._lowres_weights(),
            "transformer_file": str(pipeline.transformer_file),
            "trace_denoise": pipeline.trace_denoise,
            "trace_audio_preset": trace_audio,
            "ladder": list(pipeline.bucket_ladder),
            "switches": switches,
            "requested_sol": str(requested),
            "sol_preset": pipeline._sol_preset(),
            "lowres_default_requests": [str(r) for r in pipeline.lowres_default_requests()],
            "step_cache_env": os.environ.get("MINIMAX_H3_STEP_CACHE"),
            "video_shift": pipeline.video_shift,
            "audio_shift": pipeline.audio_shift,
        },
    )
    logger.info(f"t1057 loaded in {time.perf_counter() - t0:.1f} s")

    # path proof for every request (driver side: the pipeline file is not touched)
    req = {}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    refine0 = getattr(pipeline, "_refine_schedulers", None)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def refine_schedules():
        out = refine0()
        if out is not None:
            req["refine_video_sigmas"] = [round(float(x), 5) for x in out[0].sigmas]
            req["refine_audio_sigmas"] = [round(float(x), 5) for x in out[1].sigmas]
        return out

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append(
            {
                "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16],
            }
        )
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("dense_step_args", []).append([step, bool(first_stage), bool(kw.get("after_lowres"))])
        return out

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    if refine0 is not None:
        pipeline._refine_schedulers = refine_schedules

    def fits(name, forwards, first):
        per = _forward_s() or FORWARD_S
        need = 12.0 + forwards * per * 1.04 + (60.0 if first else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1057 {stopped[0]}")
            return False
        return True

    def render(name, a, case, seed, keep=True):
        marks, steps, lines = {}, [], []
        forwards = a["main"] + a["refine"]

        def on_event(event):
            now = time.perf_counter()
            kind = type(event).__name__
            if kind == "DenoiseStep":
                last = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO",
        )
        per_request = {policy.SAMPLER_ENV: a["sampler"]}
        if a["refine"]:
            per_request[REFINE_ENV] = str(a["refine"])
        if a["attention"] == "dense":
            per_request[policy.SOL_DENSE_JOB_ENV] = "1"
        for k in (policy.SAMPLER_ENV, REFINE_ENV, policy.SOL_DENSE_JOB_ENV):
            os.environ.pop(k, None)
        os.environ.update(per_request)
        req.clear()
        host = _host()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(
                CASES[case]["video_prompt"], seed=seed, on_event=on_event, num_inference_steps=a["main"] + 1, **REQUEST
            )
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            for k in per_request:
                os.environ.pop(k, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        lcm_lines = [line for line in lines if "sampler: lcm" in line]
        refine_lines = [line for line in lines if "refine pass" in line]
        flags = req.get("dense_steps", [])
        rec = {
            "name": name,
            "file": "mystic" if LABEL.startswith("mystic") else "turbo",
            "sampler": a["sampler"],
            "attention": a["attention"],
            "case": case,
            "seed": seed,
            "forwards": forwards,
            "main_forwards": a["main"],
            "refine_forwards": a["refine"],
            "per_request_env": per_request,
            "block_env": {k: os.environ.get(k) for k in DENSE_1045},
            "sampler_ran": "lcm" if lcm_lines else "euler",
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            "audio_shift": pipeline.audio_shift,
            "video_shift": pipeline.video_shift,
            **req,
            "num_inference_steps": a["main"] + 1,
            "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "host": host,
            "log": lines[:60],
        }
        if not keep:
            rec["warm_up"] = True
        checks = [
            (rec["sampler_ran"] == a["sampler"], f"asked for {a['sampler']}, the pipeline ran {rec['sampler_ran']}"),
            (len(lcm_lines) == (a["sampler"] == "lcm") * (1 + bool(a["refine"])), f"lcm lines {lcm_lines}"),
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(refine_lines) == bool(a["refine"]), f"refine lines {refine_lines}"),
            (len(req.get("noise_sha256", [])) == 1 + bool(a["refine"]), f"noise draws {req.get('noise_sha256')}"),
            (len(flags) >= forwards, f"dense flags {flags}"),
            # with no Sol schedule in force (attention "off") every forward is dense and its flag reads False
            (
                not a["refine"] or flags[-a["refine"] :] == [a["attention"] != "off"] * a["refine"],
                f"refine forwards not dense: {flags}",
            ),
            (
                "flags" not in a or flags[: len(flags) - a["refine"]][-a["main"] :] == a["flags"],
                f"attention {a['attention']}, dense flags {flags}",
            ),
            (
                not any("low-res" in line for line in lines),
                f"a low-res line: {[x for x in lines if 'low-res' in x][:2]}",
            ),
        ]
        if error is None:
            bad = [why for ok, why in checks if not ok]
            if bad:
                error = AssertionError(f"{name}: {bad[0]}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        elif keep:
            t = time.perf_counter()
            if a.get("raw"):  # the frames the encoder gets, for the export's own loss (deleted once scored)
                frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
                frames.tofile(ROOT / f"{name}.yuv")
                rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
            export_video_audio_yuv(
                out.video,
                str(ROOT / f"{name}.tmp.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec.update(
                sampling_rate=int(out.sampling_rate), fps=float(out.fps), export_s=round(time.perf_counter() - t, 3)
            )
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1057 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    every = [c for _, arms in BLOCKS for c in clips_of(arms)]
    try:
        first = True
        for env, arms in BLOCKS:
            todo = [c for c in clips_of(arms) if not (ROOT / f"{c[0]}.mp4").exists()]
            if not todo:
                continue
            if env:
                os.environ.update(env)
                assert pipeline._requested_sol_schedule() is None, "H3_SOL_ATTN=0 left a Sol schedule requested"
                assert pipeline.lowres_default_requests() == [], pipeline.lowres_default_requests()
            warm = todo[0][1]
            if not fits(f"the warm-up clip of {todo[0][0]}", warm["main"] + warm["refine"], first):
                break
            error = render(f"warm_j{JOB or int(time.time())}_{todo[0][0]}", warm, "4", 1, keep=False)
            first = False
            if error is not None:
                raise error
            for name, a, case, seed in todo:
                if not fits(name, a["main"] + a["refine"], False):
                    break
                error = render(name, a, case, seed)
                if error is not None:
                    raise error
            if stopped:
                break
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1057 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif all((ROOT / f"{c[0]}.mp4").exists() for c in every):
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
