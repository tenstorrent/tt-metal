"""t1086 driver (from t1082's drive_t1082.py and t1081's drive_t1081.py): dense attention on every forward against
today's 3 dense + 1 Sol sparse, on Mystic 0.25 stream clips (start + last frame, 10 s, sound) as sulphur's worker
serves them, at 1344x768 and at 1024x768. Rule: /home/smarton/fasth3/private/streaming/shimmer-dense/RULE.txt.

One model load a job, one block a cell (its warm-up clips, then its three clips):
  ddds-1344    4 forwards, ddds    no request switch (the served stream clip)
  dddd-1344    4 forwards, dddd    H3_SOL_DENSE_JOB=1
  ddds-1024    4 forwards, ddds    no request switch
  dddd-1024    4 forwards, dddd    H3_SOL_DENSE_JOB=1
  dense6-1024  6 forwards, dddddd  H3_SOL_DENSE_JOB=1
d = dense, s = Sol sparse. The 1024x768 start and last frames are the centre crop (x 160..1184) of the 1344x768
ones. Every request, warm-ups too, runs with MINIMAX_H3_PROMPT_REUSE=0 (a request whose prompt is new: message 2074).
Warm-ups (seed 1, never counted): the first cell at a size takes one with each case's prompt and frames (the first
clip at a size compiles), a later cell one. A counted clip with a trace capture or a program-cache miss inside is
run once more under the same name and only the second run is kept.
A clip is kept by its mp4 (the pipeline's own export, with the clip's sound) beside its raw yuv420p frames and its
waveform: a rerun resumes. results.jsonl: one record a kept clip; renders.jsonl: one a rendered clip (stage times,
the pipeline's own dense flag of every forward); setup.jsonl: one a model load; progress.jsonl: one a forward.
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

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1086_ROOT"])
DEADLINE = float(os.environ["T1086_DEADLINE"])
LABEL = os.environ["T1086_LABEL"]  # all
CASES = json.loads(Path(os.environ["T1086_CASES"]).read_text())
FRAMES = Path(os.environ["T1086_FRAMES"])  # <FRAMES>/<width>/c<case>-s<seed>-f<n>.png
JOB = os.environ.get("T1086_JOB", "")
# rungs as sulphur's worker serves them (see drive_t1066.py)
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896,
            52736, 56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SERVED = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3"}  # sulphur's worker (h3.py SOL_ENV)
REUSE = "MINIMAX_H3_PROMPT_REUSE"
DENSE = {policy.SOL_DENSE_JOB_ENV: "1"}
REQUEST_ENV = (policy.SOL_DENSE_JOB_ENV, policy.SOL_DENSE_STEPS_JOB_ENV, REUSE)  # cleared before every request
FORWARD_S = 1.95  # a dense forward at 1344x768 before this label's jobs have measured one
HEIGHT, N = 768, 243
PAIRS = [("4", 42), ("4", 43), ("a", 6)]  # (case, seed): the clip takes its own start and last frame
W4, WA = ("4", ("4", 42)), ("a", ("a", 6))  # warm-up clips: (case, the frames of), seed 1
KEEP = (
    "packed sequence",
    "adaLN tables",
    "program cache misses",
    "denoise breakdown",
    "VAE decode profile",
    "device (dispatch)",
    "blend  ",
    "attention: ",
    "anchors=",
    "keyframe",
    "prompt encode",
    "ignored",
)
assert LABEL == "all", f"label {LABEL}: all"


def arm(pattern, width, env=None):
    """A start + last-frame Sol arm, a letter a forward (d dense, s sparse): the pipeline's own dense flag is True
    for d."""
    return dict(main=len(pattern), frames=N, width=width, pattern=pattern, flags=[c == "d" for c in pattern],
                env=dict(env or {}))  # fmt: skip


# (cell, the arm, its warm-up clips)
BLOCKS = [
    ("ddds-1344", arm("ddds", 1344), [W4, WA]),
    ("dddd-1344", arm("dddd", 1344, DENSE), [W4]),
    ("ddds-1024", arm("ddds", 1024), [W4, WA]),
    ("dddd-1024", arm("dddd", 1024, DENSE), [W4]),
    ("dense6-1024", arm("dddddd", 1024, DENSE), [W4]),
]


def key(case, seed):
    return f"c{case}-s{seed}"


def frame_files(a, case, seed):
    d = FRAMES / str(a["width"])
    return {"image": d / f"c{case}-s{seed}-f0.png", "last_image": d / f"c{case}-s{seed}-f{a['frames'] - 1}.png"}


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


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _numbers(profile):
    return {k: round(float(v), 4) for k, v in (profile or {}).items() if isinstance(v, (int, float, np.floating))}


def clip_name(cell, case, seed):
    return f"{cell}-{key(case, seed)}"


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1086(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k, v in SERVED.items():
        assert os.environ.get(k) == v, f"{k}={os.environ.get(k)!r}, the served worker has {v!r}"
    for k in REQUEST_ENV:
        os.environ.pop(k, None)
    for _, a, warms in BLOCKS:
        for of in [*PAIRS, *(w[1] for w in warms)]:
            for f in frame_files(a, *of).values():
                assert f.is_file(), f"missing frame {f}"
                with Image.open(f) as im:
                    assert im.size == (a["width"], HEIGHT), f"{f}: {im.size}, not {(a['width'], HEIGHT)}"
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
    # the audio decode untraced for every clip, as the jobs of tasks 1066, 1072, 1081 and 1082
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    vae = pipeline._vae
    vae_state = {
        k: str(getattr(vae, k, None))
        for k in ("decode_tile_overlap", "tile_overlap", "pack_spare_columns", "decoder_matmul_fidelity", "assemble_beside_decode")
    }  # fmt: skip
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
            "vae": vae_state,
            "video_shift": pipeline.video_shift,
            "audio_shift": pipeline.audio_shift,
        },
    )
    logger.info(f"t1086 loaded in {time.perf_counter() - t0:.1f} s, vae {vae_state}")

    # path proof for every request (driver side: the pipeline file is not touched)
    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture

    def capture(*args, **kw):
        # every trace capture begun inside a request, with the seconds since the request began
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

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
        # called once a forward, in order: the pipeline's own answer whether that forward runs dense
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("sol_steps", []).append(
            {"step": int(step), "first_stage": bool(first_stage), "after_lowres": bool(kw.get("after_lowres")),
             "dense_steps_job": kw.get("dense_steps"), "dense": bool(out)}
        )  # fmt: skip
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        # only a reference is kept inside the timed decode; the rows are hashed after the request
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
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1086 {stopped[0]}")
            return True
        return False

    def fits(name, forwards, warm_up):
        per = _forward_s() or FORWARD_S
        return not out_of_time(name, 14.0 + forwards * per * 1.04 + (45.0 if warm_up else 0.0))

    dirty = []  # why the last clip was not a steady one

    def render(name, cell, a, case, seed, keep, frames_of, last_try=True):
        """keep: False (a warm-up) or True (frames, sound and the mp4 are written, unless the clip is not a steady
        one and may run once more). Returns (the error or None, the record)."""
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
        files = frame_files(a, *frames_of)
        keys = {k: Image.open(f).convert("RGB") for k, f in files.items()}
        per_request = {**a["env"], REUSE: "0"}
        for k in REQUEST_ENV:
            os.environ.pop(k, None)
        os.environ.update(per_request)
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(
                CASES[case]["video_prompt"],
                seed=seed,
                on_event=on_event,
                num_inference_steps=a["main"] + 1,
                num_frames=a["frames"],
                height=HEIGHT,
                width=a["width"],
                **keys,
            )
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            for k in REQUEST_ENV:
                os.environ.pop(k, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        flags = req.get("dense_steps", [])
        hit = any("prompt encode reused" in x for x in lines)
        rec = {
            "name": name,
            "cell": cell,
            "size": f"{a['width']}x{HEIGHT}",
            "kind": "fl",
            "attention": "sol",
            "pattern": a["pattern"],
            "pattern_ran": "".join("d" if f else "s" for f in flags[-forwards:]),
            "case": case,
            "seed": seed,
            "forwards": forwards,
            "frames": a["frames"],
            "frame_files": {k: f"{f.parent.name}/{f.name}" for k, f in files.items()},
            "per_request_env": per_request,
            "prompt_reuse": "off",
            "prompt_reuse_hit": hit,
            "worker_env": {k: os.environ.get(k) for k in SERVED},
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            **req,
            "flags_ok": flags[-forwards:] == a["flags"],
            "num_inference_steps": a["main"] + 1,
            "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)),
            "host": host,
            "log": lines[:60],
        }
        misses = [x.split("misses:", 1)[1] for x in lines if "program cache misses" in x and "misses:" in x]
        rec["cache_misses"] = sum(int(n) for n in re.findall(r": (\d+)", misses[-1])) if misses else None
        dirty.clear()
        if rec.get("trace_captures") or rec["cache_misses"]:
            dirty.append(f"{len(rec.get('trace_captures', []))} trace captures, {rec['cache_misses']} cache misses")
            rec["not_steady"] = dirty[0]
        if not keep:
            rec["warm_up"] = True
        if not rec["flags_ok"]:
            logger.warning(f"t1086 {name}: dense flags {flags}; the arm is {a['pattern']}")
        checks = [
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (rec["flags_ok"], f"ran {rec['pattern_ran']} ({flags}), not {a['pattern']}: {req.get('sol_steps')}"),
            (not hit, "the prompt encode was reused with MINIMAX_H3_PROMPT_REUSE=0"),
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
                rows = rows.detach().cpu()
                rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
                rec["latent_shape"], rec["latent_dtype"] = list(rows.shape), str(rows.dtype)
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
            if keep and (last_try or not dirty):
                frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
                frames.tofile(ROOT / f"{name}.yuv")
                rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
                rec["crc32"] = _crc(frames)
                wave = out.audio[0].detach().cpu().float().numpy()
                np.save(ROOT / f"{name}.aud.npy", wave)
                rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
                export_video_audio_yuv(
                    out.video,
                    str(ROOT / f"{name}.tmp.mp4"),
                    fps=out.fps,
                    audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
                )
                os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
                rec["kept"] = True
                del frames
            rec["export_s"] = round(time.perf_counter() - t, 3)
        del out
        held.clear()
        _append("renders.jsonl", rec)
        if rec.get("kept"):
            _append("results.jsonl", {k: v for k, v in rec.items() if k != "log"})
        logger.info(f"t1086 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error, rec

    def counted(name, cell, a, case, seed):
        """A counted clip; once more under the same name when a trace capture or a cache miss fell inside it.
        False: out of time before the second run (the clip is not kept)."""
        error, rec = render(name, cell, a, case, seed, True, (case, seed), last_try=False)
        if error is None and dirty:
            logger.warning(f"t1086 {name}: {dirty[0]} on a counted clip: run once more")
            _append("renders.jsonl", {"name": name, "rerun_after": dirty[0]})
            if not fits(name, a["main"], False):
                return False
            error, rec = render(name, cell, a, case, seed, True, (case, seed), last_try=True)
        if error is not None:
            raise error
        return True

    seen = set()  # sizes a clip of this process has run at

    def render_block(cell, a, warms):
        """One cell: its warm-up clips, then its clips that are not kept yet. False: out of time."""
        todo = [(c, s) for c, s in PAIRS if not (ROOT / f"{clip_name(cell, c, s)}.mp4").exists()]
        if not todo:
            return True
        os.environ.update(SERVED)
        for i, (case, of) in enumerate(warms if a["width"] not in seen else warms[:1]):
            if not fits(f"warm-up clip {i + 1} of {cell}", a["main"], True):
                return False
            error, rec = render(f"warm_j{JOB or int(time.time())}_{cell}-c{case}-w{i + 1}", cell, a, case, 1, False, of)
            if error is not None:
                raise error
        if a["width"] not in seen:
            # a job that resumes at a later cell of a size: the other case's prompt has not run in this process
            for case, of in (W4, WA):
                if (case, of) not in warms and any(c == case for c, _ in todo):
                    if not fits(f"warm-up clip of case {case} for {cell}", a["main"], True):
                        return False
                    error, rec = render(f"warm_j{JOB or int(time.time())}_{cell}-c{case}-wx", cell, a, case, 1, False, of)
                    if error is not None:
                        raise error
        seen.add(a["width"])
        for case, seed in todo:
            name = clip_name(cell, case, seed)
            if not fits(name, a["main"], False):
                return False
            if not counted(name, cell, a, case, seed):
                return False
        return True

    def kept():
        return all((ROOT / f"{clip_name(cell, c, s)}.mp4").exists() for cell, _, _ in BLOCKS for c, s in PAIRS)

    try:
        go = True
        for block in BLOCKS:
            go = go and render_block(*block)
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
        logger.warning(f"t1086 {stopped[-1]}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    if kept():
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"t1086 ends: stopped={stopped[:1]} done={(ROOT / 'done').exists()}")
