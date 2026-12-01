# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Task 1066 driver (from t1057's drive_t1057.py): Mystic 0.25 stream clips on one model load, 1344x768, as a
start-frame job (`image=`) or a start + last-frame job (`image=`, `last_image=`), under the worker environment
sulphur serves (H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160; set by
run1066.sh, checked here).

Labels (one broker job each; a rerun resumes at the first clip without an mp4):
  a    8 forwards, 10 s: start-frame Sol (dddsssss) and all dense, start+last-frame Sol and all dense
  b    4 forwards (ddds) start+last frame at 10 s and at 4 s, then H3_SOL_DENSE_STEPS=2 (ddssssss) at 8 forwards,
       10 s, start-frame and start+last-frame
  v32  the pipeline built with H3_VAE_TILE_OVERLAP=32: 4 forwards start+last frame at 10 s and 4 s, 8 forwards Sol
       start+last frame at 10 s (against the same cells of a and b, built with the default 64)
  lofi the pipeline built with H3_VAE_DECODER_MM_FIDELITY=lofi: the same three cells (spare)
An arm is a block: one untimed warm-up clip (case 4, seed 1, the frames of case 4 seed 42), then its four clips.
All dense is the per-request H3_SOL_DENSE_JOB=1, as sulphur's server sets it. Per clip: the stage times from the
pipeline's own events, each forward's time, the dense flag of each forward, the VAE's own decode profile, the
sha256 of the rows handed to the video decode (and the rows themselves, float16), the raw yuv420 frames (for the
lossless export) and the pipeline's own export (x264 ultrafast crf 20, no sharpen: the /v1 export).
"""
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1066_ROOT"])
DEADLINE = float(os.environ["T1066_DEADLINE"])
LABEL = os.environ["T1066_LABEL"]  # a | b | c | v32 | lofi
CASES = json.loads(Path(os.environ["T1066_CASES"]).read_text())
FRAMES = Path(os.environ["T1066_FRAMES"])
JOB = os.environ.get("T1066_JOB", "")
# Rungs as sulphur's worker serves them (worker.py h3_dense_ladder: the tree's 4x8 ladder plus a rung every 2048
# rows): below 70000 the same set, so a 4 s clip pads as in serving; a 10 s start + last-frame clip (77531-77719
# rows) pads to 77824 as in serving. A 10 s start-frame clip (75507-75695 rows) stays on 76800, the rung of job a
# (serving: 75776, 1.3% fewer rows). Job a ran on (21760, 33536, 48896, 76800, 120320): its start + last-frame
# clips padded to 120320, which serving never does; label b repeats those two arms on 77824.
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896,
            52736, 56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
if os.environ["T1066_LABEL"] == "a":
    LADDER = (21760, 33536, 48896, 76800, 120320)
SERVED = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3"}  # sulphur's worker (h3.py SOL_ENV)
VAE_ENV = ("H3_VAE_TILE_OVERLAP", "H3_VAE_DECODER_MM_FIDELITY", "H3_VAE_ASSEMBLE_BESIDE_DECODE")
FORWARD_S = 1.95  # a dense forward before this label's jobs have measured one
PAIRS = [("4", 42), ("4", 43), ("1", 42), ("a", 6)]
KEEP = (
    "packed sequence",
    "adaLN tables",
    "program cache misses",
    "denoise breakdown",
    "VAE decode profile",
    "device (dispatch)",
    "blend  ",
    "low-res",
    "attention: ",
    "anchors=",
    "keyframe",
)


def arm(kind, main, frames, attention, flags):
    """kind: s = start frame, fl = start + last frame; attention: sol | dense (the per-request switch)."""
    return dict(kind=kind, main=main, frames=frames, attention=attention, flags=flags)


def sol(dense, main):
    return [True] * dense + [False] * (main - dense)


SOL2 = {"H3_SOL_DENSE_STEPS": "2"}
# a block: (the worker switches it changes, its one arm)
if LABEL == "a":
    BLOCKS = [
        ({}, {"s8-sol3": arm("s", 8, 243, "sol", sol(3, 8))}),
        ({}, {"s8-dense": arm("s", 8, 243, "dense", sol(8, 8))}),
        ({}, {"fl8-sol3": arm("fl", 8, 243, "sol", sol(3, 8))}),
        ({}, {"fl8-dense": arm("fl", 8, 243, "dense", sol(8, 8))}),
    ]
elif LABEL == "b":
    BLOCKS = [
        ({}, {"fl8-dense": arm("fl", 8, 243, "dense", sol(8, 8))}),
        ({}, {"fl8-sol3": arm("fl", 8, 243, "sol", sol(3, 8))}),
        ({}, {"fl4-ctl-10s": arm("fl", 4, 243, "sol", sol(3, 4))}),
        ({}, {"fl4-ctl-4s": arm("fl", 4, 107, "sol", sol(3, 4))}),
    ]
elif LABEL == "c":
    BLOCKS = [
        (SOL2, {"s8-sol2": arm("s", 8, 243, "sol", sol(2, 8))}),
        (SOL2, {"fl8-sol2": arm("fl", 8, 243, "sol", sol(2, 8))}),
    ]
elif LABEL in ("v32", "lofi"):
    BLOCKS = [
        ({}, {f"fl4-{LABEL}-10s": arm("fl", 4, 243, "sol", sol(3, 4))}),
        ({}, {f"fl4-{LABEL}-4s": arm("fl", 4, 107, "sol", sol(3, 4))}),
        ({}, {f"fl8-sol3-{LABEL}": arm("fl", 8, 243, "sol", sol(3, 8))}),
    ]
else:
    raise SystemExit(f"label {LABEL}: a | b | c | v32 | lofi")


def clips_of(arms):
    return [(f"{stem}-c{case}-s{seed}", a, case, seed) for stem, a in arms.items() for case, seed in PAIRS]


def frame_files(a, case, seed):
    files = {"image": FRAMES / f"c{case}-s{seed}-f0.png"}
    if a["kind"] == "fl":
        files["last_image"] = FRAMES / f"c{case}-s{seed}-f{a['frames'] - 1}.png"
    return files


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL)
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _forward_s():
    """Longest steady forward of a kept clip seen so far in this label's jobs, at most twice the first guess."""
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
def test_t1066(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k, v in SERVED.items():
        assert os.environ.get(k) == v, f"{k}={os.environ.get(k)!r}, the served worker has {v!r}"
    for k in (policy.SOL_DENSE_JOB_ENV, "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE"):
        os.environ.pop(k, None)
    want_vae = {"v32": {"H3_VAE_TILE_OVERLAP": "32"}, "lofi": {"H3_VAE_DECODER_MM_FIDELITY": "lofi"}}.get(LABEL, {})
    have_vae = {k: os.environ[k] for k in VAE_ENV if k in os.environ}
    assert have_vae == want_vae, f"VAE switches {have_vae}, label {LABEL} takes {want_vae}"
    for _, arms in BLOCKS:
        for _, a, case, seed in clips_of(arms):
            for f in frame_files(a, case, seed).values():
                assert f.is_file(), f"missing frame {f}"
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
    assert pipeline._lowres_weights() == policy.EROS_MAX_V1_TURBO_MYSTIC_025, pipeline._lowres_weights()
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0), (pipeline.video_shift, pipeline.audio_shift)
    requested = pipeline._requested_sol_schedule()
    assert requested is not None, "no Sol schedule requested under the served switches"
    # the audio decode untraced for every clip, as task 1057's jobs on this tree
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    vae = pipeline._vae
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
            "vae": {
                k: str(getattr(vae, k, None))
                for k in ("decode_tile_overlap", "tile_overlap", "decoder_matmul_fidelity", "assemble_beside_decode")
            },
            "video_shift": pipeline.video_shift,
            "audio_shift": pipeline.audio_shift,
        },
    )
    logger.info(f"t1066 loaded in {time.perf_counter() - t0:.1f} s")

    # path proof for every request (driver side: the pipeline file is not touched)
    req, held = {}, {}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0 = pipeline._decode_video

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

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
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        # only a reference is kept inside the timed decode; the rows are hashed and saved after the request
        held["rows"] = rows
        req["decode_geometry"] = [
            int(num_latent_frames),
            int(latent_height),
            int(latent_width),
            int(num_condition_video_rows),
        ]
        return decode0(
            vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw
        )

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video = decode

    def fits(name, forwards, warm_up):
        per = _forward_s() or FORWARD_S
        need = 14.0 + forwards * per * 1.04 + (45.0 if warm_up else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1066 {stopped[0]}")
            return False
        return True

    def render(name, a, case, seed, keep=True, frames_of=None):
        marks, steps, lines = {}, [], []
        forwards = a["main"]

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
        files = frame_files(a, *(frames_of or (case, seed)))
        keys = {key: Image.open(f).convert("RGB") for key, f in files.items()}
        per_request = {policy.SOL_DENSE_JOB_ENV: "1"} if a["attention"] == "dense" else {}
        os.environ.pop(policy.SOL_DENSE_JOB_ENV, None)
        os.environ.update(per_request)
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(
                CASES[case]["video_prompt"],
                seed=seed,
                on_event=on_event,
                num_inference_steps=a["main"] + 1,
                num_frames=a["frames"],
                height=768,
                width=1344,
                **keys,
            )
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            for k in per_request:
                os.environ.pop(k, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        flags = req.get("dense_steps", [])
        profile = getattr(vae, "last_decode_profile", None) or {}
        rec = {
            "name": name,
            "kind": a["kind"],
            "attention": a["attention"],
            "case": case,
            "seed": seed,
            "forwards": forwards,
            "frames": a["frames"],
            "frame_files": {k: f.name for k, f in files.items()},
            "per_request_env": per_request,
            "worker_env": {k: os.environ.get(k) for k in SERVED},
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            **req,
            "flags_ok": flags[-forwards:] == a["flags"],
            "num_inference_steps": a["main"] + 1,
            "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": {
                k: round(float(v), 4) for k, v in profile.items() if isinstance(v, (int, float, np.floating))
            },
            "host": host,
            "log": lines[:60],
        }
        if not keep:
            rec["warm_up"] = True
        if not rec["flags_ok"]:
            logger.warning(f"t1066 {name}: dense flags {flags}, the arm expects {a['flags']}")
        checks = [
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (len(flags) >= forwards, f"dense flags {flags}"),
            (a["attention"] != "dense" or all(flags[-forwards:]), f"a dense arm with sparse forwards: {flags}"),
            (a["attention"] != "sol" or not all(flags[-forwards:]), f"a Sol arm with every forward dense: {flags}"),
        ]
        if error is None:
            bad = [why for ok, why in checks if not ok]
            if bad:
                error = AssertionError(f"{name}: {bad[0]}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        else:
            t = time.perf_counter()
            rows = held.get("rows")
            if rows is not None:
                rows = rows.detach().float().cpu().numpy()
                rec["latent_sha256"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16]
                rec["latent_shape"] = list(rows.shape)
            if keep:
                if rows is not None:
                    np.save(ROOT / f"{name}.lat.npy", rows.astype(np.float16))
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
                rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
            rec["export_s"] = round(time.perf_counter() - t, 3)
        del out
        held.clear()
        _append("results.jsonl", rec)
        logger.info(f"t1066 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    every = [c for _, arms in BLOCKS for c in clips_of(arms)]
    try:
        for env, arms in BLOCKS:
            todo = [c for c in clips_of(arms) if not (ROOT / f"{c[0]}.mp4").exists()]
            if not todo:
                continue
            os.environ.update(SERVED)
            os.environ.update(env)
            warm = todo[0][1]
            if not fits(f"the warm-up clip of {todo[0][0]}", warm["main"], True):
                break
            error = render(f"warm_j{JOB or int(time.time())}_{todo[0][0]}", warm, "4", 1, keep=False, frames_of=("4", 42))
            if error is not None:
                raise error
            if warm["frames"] == 107 and fits("the second warm-up clip", warm["main"], True):
                # job 788: a 4 s clip of the alley prompt packs to the rung under the other cases' rung and
                # compiled its programs inside a counted clip (10.46 s against 4.2 s): warm that rung too
                error = render(f"warm_j{JOB or int(time.time())}_{next(iter(arms))}-ca-s6", warm, "a", 1, keep=False, frames_of=("a", 6))
                if error is not None:
                    raise error
            for name, a, case, seed in todo:
                if not fits(name, a["main"], False):
                    break
                error = render(name, a, case, seed)
                if error is not None:
                    raise error
            if stopped:
                break
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1066 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif all((ROOT / f"{c[0]}.mp4").exists() for c in every):
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
