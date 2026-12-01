"""t1082 driver (from t1081's drive_t1081.py and t1072's drive_t1072.py): the cuts that passed alone, stacked in
one request, on Mystic 0.25 stream clips (start + last frame, 4 forwards, 1344x768, sound) as sulphur's worker
serves them. Rule: /home/smarton/fasth3/private/streaming/stack/RULE.txt.

A job (label) loads the model twice, in two processes of run1082.sh: phase A without a VAE switch, phase B with
H3_VAE_TILE_OVERLAP=32 in the worker environment (read when the model loads).
  s10  A: 10 s clips, one block an arm (its warm-up clips, then its four clips):
            ctl   ddds  no request switch (the served stream clip)
            ldds  Ldds  MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3 H3_SOL_COUNT_LOWRES=1
            ldss  Ldss  the same and H3_SOL_DENSE_STEPS_JOB=2
            ddss  ddss  H3_SOL_DENSE_STEPS_JOB=2 alone, at full size (message 2074)
          latents and sound kept; then every latent decoded by default (tile overlap 64): <arm>-10s-o64-<clip>
       B: the same latents decoded with tile overlap 32: <arm>-10s-o32-<clip>
  s4   the same at 4 s with ctl (ddds) and dsss (H3_SOL_DENSE_STEPS_JOB=1); no repeated request
L = the forward at 896x512, d = dense at full size, s = Sol sparse. Every counted clip is rendered with
MINIMAX_H3_PROMPT_REUSE=0 (a request whose prompt is new), and so is every warm-up. Since message 2074 (00:06 PST
12-01: a real stream sends a new prompt every clip) no block asks for the repeated request with prompt reuse on
(<arm>-10s-reuse-c4-s42); its code below stays, switched off by each block's last field. A counted clip with a trace capture or a program-cache miss inside is run once more under the same name.
Decodes: one block a process over all latents, through the pipeline's own _decode_video: two decodes that are not
timed, then one timed decode a clip; a clip's frames are written (raw yuv420p, and the pipeline's own export with
the clip's sound) and let go before the next decode.
A clip is kept by its mp4 (a decode), its meta file (latents) or its json (a repeated request): a rerun resumes.
results.jsonl: one record a kept video; renders.jsonl: one a rendered clip (stage times, the path proof per
forward); decodes.jsonl: the decode times; setup.jsonl: one a model load.
"""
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

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1082_ROOT"])
DEADLINE = float(os.environ["T1082_DEADLINE"])

ROOT = Path(os.environ["T1082_ROOT"])
DEADLINE = float(os.environ["T1082_DEADLINE"])
LABEL = os.environ["T1082_LABEL"]  # s10 | s4
PHASE = os.environ["T1082_PHASE"]  # A | B
CASES = json.loads(Path(os.environ["T1082_CASES"]).read_text())
FRAMES = Path(os.environ["T1082_FRAMES"])
JOB = os.environ.get("T1082_JOB", "")
# rungs as sulphur's worker serves them (see drive_t1066.py)
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896,
            52736, 56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SERVED = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3"}  # sulphur's worker (h3.py SOL_ENV)
VAE_ENV = ("H3_VAE_TILE_OVERLAP", "H3_VAE_DECODER_MM_FIDELITY", "H3_VAE_ASSEMBLE_BESIDE_DECODE")
SWITCH = {"H3_VAE_TILE_OVERLAP": "32"}
DSJ, REUSE = policy.SOL_DENSE_STEPS_JOB_ENV, "MINIMAX_H3_PROMPT_REUSE"
LR = {"MINIMAX_H3_LOWRES_STEPS": "1", "MINIMAX_H3_LOWRES_SCALE": "2/3", pm.SOL_COUNT_LOWRES_ENV: "1"}
REQUEST_ENV = (*LR, policy.SOL_DENSE_JOB_ENV, DSJ, REUSE)  # cleared before every request
FORWARD_S = 1.95  # a dense forward before this label's jobs have measured one
PAIRS = [("4", 42), ("4", 43), ("1", 42), ("a", 6)]  # (case, seed): the clip takes its own start and last frame
W4, W1, WA = ("4", ("4", 42)), ("1", ("1", 42)), ("a", ("a", 6))  # warm-up clips: (case, the frames of), seed 1
REPEAT = ("4", 42)  # the clip rendered once more as a repeated request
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
    "prompt encode",
    "ignored",
)
assert LABEL in ("s10", "s4"), f"label {LABEL}: s10 | s4"
assert PHASE in ("A", "B"), PHASE
N, S = (243, "10s") if LABEL == "s10" else (107, "4s")


def arm(pattern, env=None):
    """A 4-forward start + last-frame Sol arm. pattern: a letter a forward (L low-res, d dense, s sparse); the
    pipeline's own dense flag is True for L and d."""
    return dict(kind="fl", main=4, frames=N, attention="sol", pattern=pattern, flags=[c in "Ld" for c in pattern],
                lowres=pattern.count("L"), env=dict(env or {}))  # fmt: skip


# (arm name, the arm, its warm-up clips as (clip, prompt reuse on), a repeated request after its four clips).
# Warm-up lists as task 1072's blocks. Message 2074: no warm-up with prompt reuse on and no repeated request.
if LABEL == "s10":
    BLOCKS = [
        # message 2074 (00:06 PST 12-01): no repeated request with prompt reuse on; the arm ddss (full size, 2 dense)
        ("ctl", arm("ddds"), [(W4, False), (W1, False), (WA, False)], False),
        ("ldds", arm("Ldds", LR), [(W4, False), (WA, False)], False),
        ("ldss", arm("Ldss", {**LR, DSJ: "2"}), [(W4, False), (WA, False)], False),
        ("ddss", arm("ddss", {DSJ: "2"}), [(W4, False), (WA, False)], False),
    ]
else:
    BLOCKS = [
        ("ctl", arm("ddds"), [(W4, False), (W1, False), (WA, False)], False),
        ("dsss", arm("dsss", {DSJ: "1"}), [(W4, False), (WA, False)], False),
    ]



def key(case, seed):
    return f"c{case}-s{seed}"


def frame_files(a, case, seed):
    files = {"image": FRAMES / f"c{case}-s{seed}-f0.png"}
    if a["kind"] == "fl":
        files["last_image"] = FRAMES / f"c{case}-s{seed}-f{a['frames'] - 1}.png"
    return files


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL, phase=PHASE)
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



def clip_name(a_name, case, seed, tag=None):
    return f"{a_name}-{S}-{tag + '-' if tag else ''}{key(case, seed)}"


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1082(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k, v in SERVED.items():
        assert os.environ.get(k) == v, f"{k}={os.environ.get(k)!r}, the served worker has {v!r}"
    for k in REQUEST_ENV:
        os.environ.pop(k, None)
    want_vae = SWITCH if PHASE == "B" else {}
    have_vae = {k: os.environ[k] for k in VAE_ENV if k in os.environ}
    assert have_vae == want_vae, f"VAE switches {have_vae}, label {LABEL} phase {PHASE} takes {want_vae}"
    for _, a, warms, _ in BLOCKS:
        for of in [*PAIRS, *(w[1] for w, _ in warms)]:
            for f in frame_files(a, *of).values():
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
    # the audio decode untraced for every clip, as the jobs of tasks 1066, 1072 and 1081
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    vae = pipeline._vae
    vae_state = {
        k: str(getattr(vae, k, None))
        for k in ("decode_tile_overlap", "tile_overlap", "pack_spare_columns", "decoder_matmul_fidelity", "assemble_beside_decode")
    }  # fmt: skip
    overlap = 32 if PHASE == "B" else 64
    tag = f"o{overlap}"
    assert int(vae.decode_tile_overlap) == overlap, f"decode tile overlap {vae.decode_tile_overlap}, not {overlap}"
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
            "vae": vae_state,
            "video_shift": pipeline.video_shift,
            "audio_shift": pipeline.audio_shift,
        },
    )
    logger.info(f"t1082 phase {PHASE} loaded in {time.perf_counter() - t0:.1f} s, vae {vae_state}")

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
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1082 {stopped[0]}")
            return True
        return False

    def fits(name, forwards, warm_up):
        per = _forward_s() or FORWARD_S
        return not out_of_time(name, 14.0 + forwards * per * 1.04 + (45.0 if warm_up else 0.0))

    primes = [0]  # requests of the repeated clip's prompt and frames made with prompt reuse on, in this process
    dirty = []  # why the last clip was not a steady one

    def render(name, a, case, seed, keep, frames_of, reuse=False):
        """keep: None (a warm-up), 'latents' (rows, sound and a meta file) or 'check' (a repeated request: hashes).
        Returns (the error or None, the record)."""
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
        per_request = dict(a["env"]) if reuse else {**a["env"], REUSE: "0"}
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
                height=768,
                width=1344,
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
        lowres_lines = sum("low-res first stage" in x for x in lines)
        hit = any("prompt encode reused" in x for x in lines)
        if reuse and error is None and (case, frames_of) == (REPEAT[0], REPEAT):
            primes[0] += 1
        rec = {
            "name": name,
            "kind": a["kind"],
            "attention": a["attention"],
            "pattern": a["pattern"],
            "pattern_ran": "".join(
                ("L" if i < lowres_lines * a["lowres"] else "d") if f else "s" for i, f in enumerate(flags[-forwards:])
            ),
            "case": case,
            "seed": seed,
            "forwards": forwards,
            "lowres_forwards": a["lowres"],
            "frames": a["frames"],
            "frame_files": {k: f.name for k, f in files.items()},
            "per_request_env": per_request,
            "prompt_reuse": "on" if reuse else "off",
            "prompt_reuse_hit": hit,
            "worker_env": {k: os.environ.get(k) for k in SERVED},
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            **req,
            "flags_ok": flags[-forwards:] == a["flags"] and lowres_lines == (1 if a["lowres"] else 0),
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
        if keep is None:
            rec["warm_up"] = True
        if not rec["flags_ok"]:
            logger.warning(f"t1082 {name}: dense flags {flags}, {lowres_lines} low-res stages; the arm is {a['pattern']}")
        checks = [
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            # a warm-up clip off its arm's pattern switches the arm off (render_block); a counted clip fails
            (keep is None or rec["flags_ok"], f"ran {rec['pattern_ran']} ({flags}, {lowres_lines} low-res stages), not {a['pattern']}"),
            (reuse or not hit, "the prompt encode was reused with MINIMAX_H3_PROMPT_REUSE=0"),
        ]  # fmt: skip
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
            if keep in ("latents", "check"):
                assert rows is not None, f"{name}: the decode saw no rows"
                frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
                rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
                rec["served_decode_crc32"] = _crc(frames)
                rec["audio_sha256"] = hashlib.sha256(out.audio[0].detach().cpu().float().numpy().tobytes()).hexdigest()[:16]  # fmt: skip
            if keep == "latents":
                torch.save(rows.clone(), ROOT / f"{name}.lat.pt")
                torch.save(out.audio[0].detach().cpu().clone(), ROOT / f"{name}.aud.pt")
                meta = {k: rec[k] for k in ("name", "decode_geometry", "latent_sha256", "latent_shape", "latent_dtype",
                                            "sampling_rate", "fps", "raw", "served_decode_crc32", "audio_sha256",
                                            "frame_files", "pattern", "pattern_ran")}  # fmt: skip
                (ROOT / f"{name}.meta.tmp").write_text(json.dumps(meta))
                os.replace(ROOT / f"{name}.meta.tmp", ROOT / f"{name}.meta.json")  # the meta file marks the latents as kept
            rec["export_s"] = round(time.perf_counter() - t, 3)
        del out
        held.clear()
        _append("renders.jsonl", rec)
        logger.info(f"t1082 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error, rec

    def counted(name, a, case, seed, keep, reuse=False):
        """A counted clip; once more under the same name when a trace capture or a cache miss fell inside it."""
        error, rec = render(name, a, case, seed, keep, (case, seed), reuse)
        if error is None and dirty and fits(name, a["main"], False):
            logger.warning(f"t1082 {name}: {dirty[0]} on a counted clip: run once more")
            _append("renders.jsonl", {"name": name, "rerun_after": dirty[0]})
            error, rec = render(name, a, case, seed, keep, (case, seed), reuse)
        if error is not None:
            raise error
        return rec

    def render_block(a_name, a, warms, repeat):
        """One arm: its warm-up clips, its clips that are not kept yet, its repeated request. False: out of time."""
        if (ROOT / f"{a_name}-{S}.unreachable").exists():
            return True
        todo = [(c, s) for c, s in PAIRS if not (ROOT / f"{clip_name(a_name, c, s)}.meta.json").exists()]
        again = ROOT / f"{clip_name(a_name, *REPEAT, tag='reuse')}.json"
        repeat = repeat and not again.exists()
        if not todo and not repeat:
            return True
        os.environ.update(SERVED)
        for i, ((case, of), on) in enumerate(warms):
            if not fits(f"warm-up clip {i + 1} of {a_name}", a["main"], True):
                return False
            error, rec = render(f"warm_j{JOB or int(time.time())}_{a_name}-{S}-c{case}-w{i + 1}", a, case, 1, None, of, on)
            if error is not None:
                raise error
            if not rec["flags_ok"]:
                assert a_name != "ctl", f"the control ran {rec['pattern_ran']}, not {a['pattern']}: {rec.get('sol_steps')}"
                why = f"{a_name} ({a['pattern']}) with {a['env']} ran {rec['pattern_ran']}: {rec.get('sol_steps')}"
                (ROOT / f"{a_name}-{S}.unreachable").write_text(why + "\n")
                logger.warning(f"t1082 arm switched off: {why}")
                return True
        for case, seed in todo:
            name = clip_name(a_name, case, seed)
            if not fits(name, a["main"], False):
                return False
            counted(name, a, case, seed, "latents")
        if repeat:
            name = clip_name(a_name, *REPEAT, tag="reuse")
            while primes[0] < 2:  # the copy is taken on the second request and used from the third
                if not fits(f"a request of {name}'s prompt before it", a["main"], False):
                    return False
                error, _ = render(f"warm_j{JOB or int(time.time())}_{a_name}-{S}-prime{primes[0] + 1}", a, REPEAT[0], 1, None, REPEAT, True)
                if error is not None:
                    raise error
            if not fits(name, a["main"], False):
                return False
            rec = counted(name, a, *REPEAT, "check", reuse=True)
            for _ in range(2):  # a key of its own (not seen yet) is reused from its third request
                if rec["prompt_reuse_hit"] or not fits(name, a["main"], False):
                    break
                _append("renders.jsonl", {"name": name, "rerun_after": "the prompt encode was not reused"})
                rec = counted(name, a, *REPEAT, "check", reuse=True)
            base = json.loads((ROOT / f"{clip_name(a_name, *REPEAT)}.meta.json").read_text())
            same = {k: rec.get(k) == base.get(k) for k in ("latent_sha256", "served_decode_crc32", "audio_sha256")}
            out = {k: rec.get(k) for k in ("name", "pattern", "pattern_ran", "prompt_reuse_hit", "render_s", "step_s",
                                           "sections_s", "latent_sha256", "served_decode_crc32", "audio_sha256")}  # fmt: skip
            out.update(same_as_no_reuse=same, no_reuse_clip=base["name"], job=JOB)
            again.with_suffix(".tmp").write_text(json.dumps(out))
            os.replace(again.with_suffix(".tmp"), again)
            logger.info(f"t1082 repeated request {json.dumps(out)}")
        return True

    def source(n):
        """The saved rows of a clip, its decode geometry, its sound, its meta."""
        meta = json.loads((ROOT / f"{n}.meta.json").read_text())
        rows = torch.load(ROOT / f"{n}.lat.pt")
        audio = Audio(waveform=torch.load(ROOT / f"{n}.aud.pt"), sampling_rate=meta["sampling_rate"])
        return rows, meta["decode_geometry"], audio, meta

    def arms_on():
        return [(n, a) for n, a, _, _ in BLOCKS if not (ROOT / f"{n}-{S}.unreachable").exists()]

    def decode_block():
        """This process's decodes of every kept latent as one block, a clip's arms side by side: two not timed, then
        one a clip. As in serving, a clip's frames are written and let go before the next decode."""
        todo = [(n, a, c, s) for c, s in PAIRS for n, a in arms_on()
                if (ROOT / f"{clip_name(n, c, s)}.meta.json").exists() and not (ROOT / f"{clip_name(n, c, s, tag)}.mp4").exists()]  # fmt: skip
        if not todo:
            return True
        per_clip = 4.5 if N > 200 else 2.5  # a decode and its files

        def once(n, case, seed):
            rows, geometry, audio, meta = source(clip_name(n, case, seed))
            vae.last_decode_profile = None
            host = _host()
            t = time.perf_counter()
            video = decode0(vae, rows, *geometry)
            wall = time.perf_counter() - t
            return video, audio, meta, wall, _numbers(getattr(vae, "last_decode_profile", None)), host

        if out_of_time(f"the {tag} decodes", 25.0 + 3 * per_clip):
            return False
        first = (todo[0][0], *todo[0][2:])
        for i in range(2):
            video, _, _, wall, profile, host = once(*first)
            del video
            _append("decodes.jsonl", {"name": f"warm{i}_{clip_name(*first, tag)}", "tag": tag, "warm_up": True,
                                      "decode_wall_s": round(wall, 4), "decode_profile": profile, "host": host})  # fmt: skip
        for i, (n, a, case, seed) in enumerate(todo):
            name = clip_name(n, case, seed, tag)
            if out_of_time(name, 8.0 + per_clip):
                return False
            video, audio, meta, wall, profile, host = once(n, case, seed)
            t = time.perf_counter()
            frames = video.numpy() if hasattr(video, "numpy") else np.asarray(video)
            frames.tofile(ROOT / f"{name}.yuv")
            crc = _crc(frames)
            export_video_audio_yuv(video, str(ROOT / f"{name}.tmp.mp4"), fps=meta["fps"], audio=audio)
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec = {
                "name": name,
                "arm": n,
                "tile_overlap": overlap,
                "kind": a["kind"],
                "attention": a["attention"],
                "pattern": meta.get("pattern_ran"),
                "case": case,
                "seed": seed,
                "forwards": a["main"],
                "frames": a["frames"],
                "frame_files": meta.get("frame_files"),
                "latents_of": meta["name"],
                "latent_sha256": meta.get("latent_sha256"),
                "latent_dtype": meta.get("latent_dtype"),
                "decode_geometry": meta["decode_geometry"],
                "block_index": i,
                "decode_wall_s": round(wall, 4),
                "decode_profile": profile,
                "host": host,
                "vae": vae_state,
                "worker_env": {**{k: os.environ.get(k) for k in SERVED}, **have_vae},
                "raw": {"shape": list(frames.shape), "dtype": str(frames.dtype)},
                "crc32": crc,
                "same_as_served_decode": crc == meta["served_decode_crc32"],
                "sound": "the clip's own",
                "fps": float(meta["fps"]),
                "export_s": round(time.perf_counter() - t, 3),
            }
            del video, frames
            _append("results.jsonl", rec)
            _append("decodes.jsonl", {k: rec[k] for k in ("name", "block_index", "decode_wall_s", "decode_profile", "host")} | {"tag": tag})  # fmt: skip
            logger.info(f"t1082 {json.dumps(rec)}")
        return True

    def kept(phase):
        t_ = "o64" if phase == "A" else "o32"
        need = [ROOT / f"{clip_name(n, c, s, t_)}.mp4" for n, _ in arms_on() for c, s in PAIRS]
        if phase == "A":
            need += [ROOT / f"{clip_name(n, c, s)}.meta.json" for n, _ in arms_on() for c, s in PAIRS]
            need += [ROOT / f"{clip_name(n, *REPEAT, tag='reuse')}.json" for n, _, _, r in BLOCKS
                     if r and not (ROOT / f"{n}-{S}.unreachable").exists()]  # fmt: skip
        return all(p.exists() for p in need)

    try:
        go = True
        if PHASE == "A":
            for block in BLOCKS:
                go = go and render_block(*block)
        go = go and decode_block()
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
        logger.warning(f"t1082 {stopped[-1]}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    if PHASE == "A" and kept("A"):
        (ROOT / "doneA").write_text(f"{JOB}\n")
    if kept("A") and kept("B") and PHASE == "B":
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"t1082 phase {PHASE} ends: stopped={stopped[:1]} doneA={(ROOT / 'doneA').exists()} done={(ROOT / 'done').exists()}")
