"""t1081 driver (from t1066's drive_t1066.py): the wider seed check of the VAE decode switches on Mystic 0.25 stream
clips (start + last frame, 4 forwards Sol ddds, 1344x768, sound), as sulphur's worker serves them.

A job (label) loads the model twice, in two processes of run1081.sh: phase A without a VAE switch, phase B with the
label's switch in the worker environment (H3_VAE_TILE_OVERLAP=32, or H3_VAE_DECODER_MM_FIDELITY=lofi): both switches
are read when the model loads. Every arm decodes the same saved latents through the pipeline's own _decode_video, as
a block of its own: two decodes that are not timed, then one timed decode a clip; as in serving, a clip's frames are
written (raw yuv420p, and the pipeline's own export with the clip's sound) and let go before the next decode.
  o10   A: 20 stream clips at 10 s (latents and sound kept), then the default decode of each (fl4-o64-10s)
        B: the same latents decoded with tile overlap 32 (fl4-o32-10s)
  o4    the same at 4 s (fl4-o64-4s, fl4-o32-4s)
  lofi  A: task 1066's 8 saved control latents (fl4-ctl, 4 at 10 s and 4 at 4 s) decoded by default (fl4-def-*), then
           the all-dense 4-forward 4 s clips of all 24 seeds (fl4-dense-4s: the background reference, not timed)
        B: the same 8 latents decoded with the decoder's matmuls at LoFi (fl4-lofi-*)
  d10   A: the all-dense 4-forward 10 s clips of all 24 seeds (fl4-dense-10s: the background reference, not timed)
The references were planned at 8 forwards; message id 2074 (00:06 PST 12-01) closed 8-forward runs before either
reference job was submitted, so they are 4 forwards all dense (H3_SOL_DENSE_JOB=1): AMENDMENT.txt, amendment 2.
A clip is kept by its mp4 (a decode) or its meta file (latents): a rerun resumes. results.jsonl: one record a kept
video; renders.jsonl: one a rendered clip (stage times); setup.jsonl: one a model load.
"""
import hashlib
import json
import os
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

ROOT = Path(os.environ["T1081_ROOT"])
DEADLINE = float(os.environ["T1081_DEADLINE"])
LABEL = os.environ["T1081_LABEL"]  # o10 | o4 | lofi | d10
PHASE = os.environ["T1081_PHASE"]  # A | B
CASES = json.loads(Path(os.environ["T1081_CASES"]).read_text())
FRAMES = Path(os.environ["T1081_FRAMES"])
JOB = os.environ.get("T1081_JOB", "")
SRC = Path(os.environ.get("T1081_SRC", "/nonexistent"))  # task 1066's label b folder (the lofi cells' latents)
# rungs as sulphur's worker serves them (see drive_t1066.py)
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896,
            52736, 56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SERVED = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3"}  # sulphur's worker (h3.py SOL_ENV)
VAE_ENV = ("H3_VAE_TILE_OVERLAP", "H3_VAE_DECODER_MM_FIDELITY", "H3_VAE_ASSEMBLE_BESIDE_DECODE")
FORWARD_S = 1.95  # a dense forward before this label's jobs have measured one
# (case, seed, the case and seed whose start and last frames the clip takes): the amendment of 11-30 names them
SEEDS = (
    [("4", s, ("4", 42)) for s in (11, 12, 13, 14)]
    + [("4", s, ("4", 43)) for s in (15, 16, 17)]
    + [("1", s, ("1", 42)) for s in range(21, 27)]
    + [("a", s, ("a", 6)) for s in range(31, 38)]
)
OLD = [("4", 42, ("4", 42)), ("4", 43, ("4", 43)), ("1", 42, ("1", 42)), ("a", 6, ("a", 6))]  # task 1066's four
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
    """kind: fl = start + last frame; attention: sol | dense (the per-request switch)."""
    return dict(kind=kind, main=main, frames=frames, attention=attention, flags=flags)


def sol(dense, main):
    return [True] * dense + [False] * (main - dense)


STREAM10, STREAM4 = arm("fl", 4, 243, "sol", sol(3, 4)), arm("fl", 4, 107, "sol", sol(3, 4))
DENSE10, DENSE4 = arm("fl", 4, 243, "dense", sol(4, 4)), arm("fl", 4, 107, "dense", sol(4, 4))
# LATENTS: stream clips rendered in phase A, latents and sound kept; REFS: clips rendered in phase A and kept as
# video; DECODES[phase]: (the stem of the decoded clips, the stem of the latents, where they are, the arm, seeds)
if LABEL == "o10":
    LATENTS, REFS = [("fl4-10s", STREAM10, SEEDS)], []
    DECODES = {"A": [("fl4-o64-10s", "fl4-10s", "own", STREAM10, SEEDS)], "B": [("fl4-o32-10s", "fl4-10s", "own", STREAM10, SEEDS)]}  # fmt: skip
    SWITCH = {"H3_VAE_TILE_OVERLAP": "32"}
elif LABEL == "o4":
    LATENTS, REFS = [("fl4-4s", STREAM4, SEEDS)], []
    DECODES = {"A": [("fl4-o64-4s", "fl4-4s", "own", STREAM4, SEEDS)], "B": [("fl4-o32-4s", "fl4-4s", "own", STREAM4, SEEDS)]}  # fmt: skip
    SWITCH = {"H3_VAE_TILE_OVERLAP": "32"}
elif LABEL == "lofi":
    LATENTS, REFS = [], [("fl4-dense-4s", DENSE4, SEEDS + OLD)]
    DECODES = {
        "A": [("fl4-def-10s", "fl4-ctl-10s", "t1066", STREAM10, OLD), ("fl4-def-4s", "fl4-ctl-4s", "t1066", STREAM4, OLD)],
        "B": [("fl4-lofi-10s", "fl4-ctl-10s", "t1066", STREAM10, OLD), ("fl4-lofi-4s", "fl4-ctl-4s", "t1066", STREAM4, OLD)],
    }  # fmt: skip
    SWITCH = {"H3_VAE_DECODER_MM_FIDELITY": "lofi"}
elif LABEL == "d10":
    LATENTS, REFS, DECODES, SWITCH = [], [("fl4-dense-10s", DENSE10, SEEDS + OLD)], {"A": [], "B": []}, {}
else:
    raise SystemExit(f"label {LABEL}: o10 | o4 | lofi | d10")
assert PHASE in ("A", "B"), PHASE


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


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1081(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k, v in SERVED.items():
        assert os.environ.get(k) == v, f"{k}={os.environ.get(k)!r}, the served worker has {v!r}"
    for k in (policy.SOL_DENSE_JOB_ENV, "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE"):
        os.environ.pop(k, None)
    want_vae = SWITCH if PHASE == "B" else {}
    have_vae = {k: os.environ[k] for k in VAE_ENV if k in os.environ}
    assert have_vae == want_vae, f"VAE switches {have_vae}, label {LABEL} phase {PHASE} takes {want_vae}"
    renders = (LATENTS + REFS) if PHASE == "A" else []
    for _, a, seeds in renders:
        for _, _, of in seeds:
            for f in frame_files(a, *of).values():
                assert f.is_file(), f"missing frame {f}"
    old = {}
    if any(where == "t1066" for _, _, where, _, _ in DECODES[PHASE]):
        for line in (SRC / "results.jsonl").read_text().splitlines():
            rec = json.loads(line)
            if "error" not in rec and "decode_geometry" in rec:
                old[rec["name"]] = rec
    for _, src, where, _, seeds in DECODES[PHASE]:
        if where == "t1066":
            for case, seed, _ in seeds:
                n = f"{src}-{key(case, seed)}"
                assert n in old and (SRC / f"{n}.lat.npy").is_file(), f"no saved latents of {n} under {SRC}"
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
    # the audio decode untraced for every clip, as task 1066's jobs
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    vae = pipeline._vae
    vae_state = {
        k: str(getattr(vae, k, None))
        for k in ("decode_tile_overlap", "tile_overlap", "pack_spare_columns", "decoder_matmul_fidelity", "assemble_beside_decode")
    }  # fmt: skip
    overlap = 32 if want_vae.get("H3_VAE_TILE_OVERLAP") == "32" else 64
    assert int(vae.decode_tile_overlap) == overlap, f"decode tile overlap {vae.decode_tile_overlap}, not {overlap}"
    lofi = "H3_VAE_DECODER_MM_FIDELITY" in want_vae
    assert (vae.decoder_matmul_fidelity is not None) == lofi, f"decoder fidelity {vae.decoder_matmul_fidelity}"
    assert not lofi or "lofi" in str(vae.decoder_matmul_fidelity).lower(), vae.decoder_matmul_fidelity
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
    logger.info(f"t1081 phase {PHASE} loaded in {time.perf_counter() - t0:.1f} s, vae {vae_state}")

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

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1081 {stopped[0]}")
            return True
        return False

    def fits(name, forwards, warm_up):
        per = _forward_s() or FORWARD_S
        return not out_of_time(name, 14.0 + forwards * per * 1.04 + (45.0 if warm_up else 0.0))

    def render(name, a, case, seed, keep, frames_of):
        """keep: None (a warm-up), 'latents' (rows, sound and a meta file) or 'video' (raw frames and the mp4)."""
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
            "prompt_reuse": os.environ.get("MINIMAX_H3_PROMPT_REUSE", "on (unset, the default)"),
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
        if keep is None:
            rec["warm_up"] = True
        if not rec["flags_ok"]:
            logger.warning(f"t1081 {name}: dense flags {flags}, the arm expects {a['flags']}")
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
                rows = rows.detach().cpu()
                rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
                rec["latent_shape"], rec["latent_dtype"] = list(rows.shape), str(rows.dtype)
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
            if keep == "latents":
                assert rows is not None, f"{name}: the decode saw no rows"
                frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
                rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
                rec["served_decode_crc32"] = _crc(frames)
                torch.save(rows.clone(), ROOT / f"{name}.lat.pt")
                torch.save(out.audio[0].detach().cpu().clone(), ROOT / f"{name}.aud.pt")
                meta = {k: rec[k] for k in ("name", "decode_geometry", "latent_sha256", "latent_shape", "latent_dtype",
                                            "sampling_rate", "fps", "raw", "served_decode_crc32", "frame_files")}  # fmt: skip
                (ROOT / f"{name}.meta.tmp").write_text(json.dumps(meta))
                os.replace(ROOT / f"{name}.meta.tmp", ROOT / f"{name}.meta.json")  # the meta file marks the latents as kept
            elif keep == "video":
                frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
                frames.tofile(ROOT / f"{name}.yuv")
                rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
                rec["crc32"] = _crc(frames)
                export_video_audio_yuv(
                    out.video,
                    str(ROOT / f"{name}.tmp.mp4"),
                    fps=out.fps,
                    audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
                )
                os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec["export_s"] = round(time.perf_counter() - t, 3)
        del out
        held.clear()
        _append("results.jsonl" if keep == "video" else "renders.jsonl", rec)
        logger.info(f"t1081 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    def render_block(stem, a, seeds, keep):
        """The clips of one arm that are not kept yet, after the warm-up clips of its rungs. False: out of time."""
        mark = ".meta.json" if keep == "latents" else ".mp4"
        todo = [(c, s, of) for c, s, of in seeds if not (ROOT / f"{stem}-{key(c, s)}{mark}").exists()]
        if not todo:
            return True
        os.environ.update(SERVED)
        if not fits(f"the warm-up clip of {stem}", a["main"], True):
            return False
        error = render(f"warm_j{JOB or int(time.time())}_{stem}", a, "4", 1, None, ("4", 42))
        if error is not None:
            raise error
        if a["frames"] == 107:
            # task 1066, job 788: a 4 s clip of the alley prompt packs to the rung under the other cases' rung and
            # compiled its programs inside a counted clip: warm that rung too
            if not fits("the second warm-up clip", a["main"], True):
                return False
            error = render(f"warm_j{JOB or int(time.time())}_{stem}-ca", a, "a", 1, None, ("a", 6))
            if error is not None:
                raise error
        for case, seed, of in todo:
            name = f"{stem}-{key(case, seed)}"
            if not fits(name, a["main"], False):
                return False
            error = render(name, a, case, seed, keep, of)
            if error is not None:
                raise error
        return True

    def source(src, where, case, seed):
        """The saved rows of a clip, its decode geometry, its sound (None: task 1066's, joined by the scorer), meta."""
        n = f"{src}-{key(case, seed)}"
        if where == "own":
            meta = json.loads((ROOT / f"{n}.meta.json").read_text())
            rows = torch.load(ROOT / f"{n}.lat.pt")
            audio = Audio(waveform=torch.load(ROOT / f"{n}.aud.pt"), sampling_rate=meta["sampling_rate"])
            return rows, meta["decode_geometry"], audio, meta
        rec = old[n]
        rows = torch.from_numpy(np.load(SRC / f"{n}.lat.npy").astype(np.float32))
        meta = {"name": n, "decode_geometry": rec["decode_geometry"], "fps": rec.get("fps", 24.0),
                "latent_sha256": rec.get("latent_sha256"), "latent_dtype": "float32 (from task 1066's float16 file)",
                "frame_files": rec.get("frame_files"), "from": str(SRC)}  # fmt: skip
        return rows, rec["decode_geometry"], None, meta

    def decode_block(stem, src, where, a, seeds):
        """One arm's decodes as a block: two not timed, then one a clip. As in serving, a clip's frames are written
        and let go before the next decode (the decode's host buffer is one a clip before it gave back)."""
        todo = [(c, s) for c, s, _ in seeds if not (ROOT / f"{stem}-{key(c, s)}.mp4").exists()]
        if where == "own":
            todo = [(c, s) for c, s in todo if (ROOT / f"{src}-{key(c, s)}.meta.json").exists()]
        if not todo:
            return True
        per_clip = 4.5 if a["frames"] > 200 else 2.5  # a decode and its files

        def once(case, seed):
            rows, geometry, audio, meta = source(src, where, case, seed)
            vae.last_decode_profile = None
            host = _host()
            t = time.perf_counter()
            video = decode0(vae, rows, *geometry)
            wall = time.perf_counter() - t
            return video, audio, meta, wall, _numbers(getattr(vae, "last_decode_profile", None)), host

        if out_of_time(f"the decodes of {stem}", 25.0 + 3 * per_clip):
            return False
        for i in range(2):
            video, _, _, wall, profile, host = once(*todo[0])
            del video
            _append("decodes.jsonl", {"name": f"warm{i}_{stem}-{key(*todo[0])}", "stem": stem, "warm_up": True,
                                      "decode_wall_s": round(wall, 4), "decode_profile": profile, "host": host})  # fmt: skip
        for n, (case, seed) in enumerate(todo):
            name = f"{stem}-{key(case, seed)}"
            if out_of_time(name, 8.0 + per_clip):
                return False
            video, audio, meta, wall, profile, host = once(case, seed)
            t = time.perf_counter()
            frames = video.numpy() if hasattr(video, "numpy") else np.asarray(video)
            frames.tofile(ROOT / f"{name}.yuv")
            crc = _crc(frames)
            export_video_audio_yuv(video, str(ROOT / f"{name}.tmp.mp4"), fps=meta["fps"], audio=audio)
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec = {
                "name": name,
                "kind": a["kind"],
                "attention": a["attention"],
                "case": case,
                "seed": seed,
                "forwards": a["main"],
                "frames": a["frames"],
                "frame_files": meta.get("frame_files"),
                "latents_of": meta["name"],
                "latents_from": meta.get("from", str(ROOT)),
                "latent_sha256": meta.get("latent_sha256"),
                "latent_dtype": meta.get("latent_dtype"),
                "decode_geometry": meta["decode_geometry"],
                "block_index": n,
                "decode_wall_s": round(wall, 4),
                "decode_profile": profile,
                "host": host,
                "vae": vae_state,
                "worker_env": {**{k: os.environ.get(k) for k in SERVED}, **have_vae},
                "raw": {"shape": list(frames.shape), "dtype": str(frames.dtype)},
                "crc32": crc,
                "same_as_served_decode": (crc == meta["served_decode_crc32"]) if "served_decode_crc32" in meta else None,
                "sound": "the clip's own" if audio is not None else "none in this file",
                "fps": float(meta["fps"]),
                "export_s": round(time.perf_counter() - t, 3),
            }  # fmt: skip
            del video, frames
            _append("results.jsonl", rec)
            _append("decodes.jsonl", {k: rec[k] for k in ("name", "block_index", "decode_wall_s", "decode_profile", "host")} | {"stem": stem})  # fmt: skip
            logger.info(f"t1081 {json.dumps(rec)}")
        return True

    def kept(phase):
        need = [ROOT / f"{stem}-{key(c, s)}.mp4" for stem, _, _, _, seeds in DECODES[phase] for c, s, _ in seeds]
        if phase == "A":
            need += [ROOT / f"{stem}-{key(c, s)}.meta.json" for stem, _, seeds in LATENTS for c, s, _ in seeds]
            need += [ROOT / f"{stem}-{key(c, s)}.mp4" for stem, _, seeds in REFS for c, s, _ in seeds]
        return all(p.exists() for p in need)

    try:
        go = True
        if PHASE == "A":
            for stem, a, seeds in LATENTS:
                go = go and render_block(stem, a, seeds, "latents")
        for block in DECODES[PHASE]:
            go = go and decode_block(*block)
        if PHASE == "A":
            for stem, a, seeds in REFS:
                go = go and render_block(stem, a, seeds, "video")
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
        logger.warning(f"t1081 {stopped[-1]}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video = decode0
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    if PHASE == "A" and kept("A"):
        (ROOT / "doneA").write_text(f"{JOB}\n")
    if kept("A") and kept("B") and (PHASE == "B" or not DECODES["B"]):
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"t1081 phase {PHASE} ends: stopped={stopped[:1]} doneA={(ROOT / 'doneA').exists()} done={(ROOT / 'done').exists()}")
