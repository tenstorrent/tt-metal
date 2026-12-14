# t1860 driver (from tt-project/t1842/drive1842.py): does a HyperFlow H3 Flash job with a reference voice ignore the
# two-thirds keys of commit 33060df8d39f on a device?
# One process, task ref2va, 10 s 1344x768 (243 frames), 4 forwards, start + last pictures as anchored references plus a
# voice. Behind two untimed clips of seed 41, seed 42 runs three times from the same noise:
#   twin   MINIMAX_H3_FLASH_STEPS_JOB=4 only
#   keys   MINIMAX_H3_FLASH_STEPS_JOB=4 + MINIMAX_H3_LOWRES_STEPS=1 + MINIMAX_H3_LOWRES_SCALE=2/3
#   twin2  as twin again: the run-to-run control of the comparison
# The pipeline reads the keys from the process environment at each request, so the driver sets them per clip.
# Per clip: sha256 of the frames and of the sound, the keys as the request saw them, the forwards counted, what
# `_lowres_stage` answered (and what the base class would have answered: the stage the guard turned down), and each
# stage's rung, canvas and forwards as `_before_denoise` got them.
# Env: T1860_ROOT, T1860_IN, T1860_FLASH, T1860_DEADLINE, T1860_SHA, T1860_JOB.
import hashlib
import json
import os
import re
import signal
import time
import traceback
import wave as wavelib
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401  (the build's library must load before the pipeline's modules)
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T1860_ROOT"])
IN = Path(os.environ["T1860_IN"])
FLASH = os.environ["T1860_FLASH"]
DEADLINE = float(os.environ.get("T1860_DEADLINE", "0") or 0)
W, H = 1344, 768
FRAMES = 243
FORWARDS = 4
SEED = 42
WARM_SEED = 41
STEPS_JOB = pf.FLASH_STEPS_JOB_ENV
LOW_STEPS = "MINIMAX_H3_LOWRES_STEPS"
LOW_SCALE = "MINIMAX_H3_LOWRES_SCALE"
KEYS = {LOW_STEPS: "1", LOW_SCALE: "2/3"}
# (name, seed, keys set, kept)
CLIPS = [("warm1", WARM_SEED, False, False), ("warm2", WARM_SEED, False, False),
         ("twin", SEED, False, True), ("keys", SEED, True, True), ("twin2", SEED, False, True)]
KEEP = re.compile(r"packed sequence|low-res|lowres|one pass|two-thirds|refine|rung|ignored", re.I)
KEPT = []
NOISE = {}
LOWRES = []
STAGES = []


class Stop(Exception):
    pass


def _sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


_orig_draw = pm.draw_request_latents


def _draw(generator, **kw):
    out = _orig_draw(generator, **kw)
    NOISE.clear()
    NOISE.update(cond=_sha(out[0]) if out[0] is not None else None, video=_sha(out[1]), audio=_sha(out[2]))
    return out


pm.draw_request_latents = _draw


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t1860 writes no cache leaf: {cache_dir} is not on the box")


cache._publish_cache = _no_leaf


def _append(name, row):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _stop_asked():
    return (ROOT / "stop").exists()


def _serve_ladder(pipeline):
    """The serving project's rung rule (from tt-project/t1761/drive_da1761.py): rungs every 2048 rows."""
    ladder, sp = pipeline.bucket_ladder, pipeline.sp_factor
    step = 2048
    if pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length and not step % (sp * 32):
        top = min(131072, ladder[-1])
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))
    return list(pipeline.bucket_ladder)


def _fail(where, exc):
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    (ROOT / "error.txt").write_text(f"{where}\n{text}")
    _append("results.jsonl", {"kind": "error", "where": where, "error": f"{type(exc).__name__}: {str(exc)[:1500]}",
                              "lowres": list(LOWRES), "stages": list(STAGES), "log": KEPT[-12:]})
    (ROOT / "failed").write_text(f"{where}\n")
    logger.info(f"T1860 FAILED {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1860 TRACE " + text[-3000:])


def _sound(result, d):
    audio = getattr(result, "audio", None)
    if audio is None:
        return None, {"audio": None}
    wave = audio[0] if isinstance(audio, (list, tuple)) or getattr(audio, "ndim", 0) == 3 else audio
    a = np.asarray(torch.as_tensor(np.asarray(wave.detach().cpu()) if hasattr(wave, "detach") else np.asarray(wave)).float())
    if a.ndim == 1:
        a = a[None]
    if a.shape[0] > 8:
        a = a.T
    a = np.ascontiguousarray(a.astype(np.float32))
    rate = int(getattr(result, "sampling_rate", 0) or 0)
    np.save(d / "audio.npy", a)
    if rate > 0 and a.size:
        pcm = (np.clip(np.nan_to_num(a), -1.0, 1.0) * 32767.0).astype("<i2").T
        with wavelib.open(str(d / "audio.wav"), "wb") as f:
            f.setnchannels(pcm.shape[1])
            f.setsampwidth(2)
            f.setframerate(rate)
            f.writeframes(np.ascontiguousarray(pcm).tobytes())
    facts = {"shape": list(a.shape), "rate": rate, "peak": round(float(np.abs(a).max()), 4),
             "finite": bool(np.isfinite(a).all()), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
    return a, facts


def _differ(d_a, d_b):
    """Where two kept clips differ: the picture by frame and by pixel, the sound by sample."""
    out = {}
    a = np.memmap(d_a / "frames.yuv", dtype=np.uint8, mode="r")
    b = np.memmap(d_b / "frames.yuv", dtype=np.uint8, mode="r")
    out["frame_bytes"] = [int(a.size), int(b.size)]
    if a.size == b.size:
        per = a.size // FRAMES
        bad, top, total = [], 0, 0.0
        for i in range(FRAMES):
            diff = np.abs(a[i * per:(i + 1) * per].astype(np.int16) - b[i * per:(i + 1) * per].astype(np.int16))
            m = int(diff.max())
            if m:
                bad.append(i)
                top = max(top, m)
                total += float(diff.mean())
        out.update(frames_differing=len(bad), first_differing=bad[0] if bad else None, max_abs=top,
                   mean_abs_over_clip=round(total / FRAMES, 4))
    sa, sb = np.load(d_a / "audio.npy"), np.load(d_b / "audio.npy")
    out["sound_shape"] = [list(sa.shape), list(sb.shape)]
    if sa.shape == sb.shape:
        out["sound_max_abs"] = float(np.abs(sa - sb).max())
    return out


def _set_keys(on):
    os.environ[STEPS_JOB] = str(FORWARDS)
    for k, v in KEYS.items():
        if on:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)
    return {k: os.environ.get(k) for k in (STEPS_JOB, LOW_STEPS, LOW_SCALE)}


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    if (ROOT / "done").exists():
        return
    prompt = (IN / "prompt.txt").read_text().strip()
    first = Image.open(IN / "first.png").convert("RGB")
    last = Image.open(IN / "last.png").convert("RGB")
    assert first.size == (W, H) and last.size == (W, H), (first.size, last.size)
    wave_, rate = decode_reference_audio(str(IN / "voice.wav"))
    refs = [MiniMaxH3Reference(image=first, anchor="first"), MiniMaxH3Reference(image=last, anchor="last"),
            MiniMaxH3Reference(audio=wave_, sample_rate=rate)]
    logger.add(lambda m: KEPT.append(str(m).strip()[-300:]), filter=lambda r: bool(KEEP.search(r["message"])),
               format="{message}")
    _set_keys(False)
    t0 = time.time()
    try:
        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
            dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=FLASH)
        ladder = _serve_ladder(pipeline)
    except Exception as exc:  # noqa: BLE001 (the row of a run that raises is its error)
        _fail("create_pipeline", exc)
        return

    flash_stage = pipeline._lowres_stage
    flash_before = pipeline._before_denoise

    def lowres_stage(*request):
        answer = flash_stage(*request)
        try:
            base = pm.MiniMaxH3Pipeline._lowres_stage(pipeline, *request)
        except Exception as exc:  # noqa: BLE001 (evidence only)
            base = f"raised {type(exc).__name__}: {str(exc)[:200]}"
        LOWRES.append({"request": [int(v) for v in request], "flash": answer, "base_would": base,
                       "text_job": bool(getattr(pipeline, "_text_job", None)),
                       "all_dense": bool(getattr(pipeline, "_all_dense", None))})
        return answer

    def before_denoise(rung, canvas, steps, *a, **k):
        STAGES.append({"rung": int(rung), "canvas": list(canvas) if canvas is not None else None, "forwards": int(steps)})
        return flash_before(rung, canvas, steps, *a, **k)

    pipeline._lowres_stage = lowres_stage
    pipeline._before_denoise = before_denoise

    setup = {"kind": "load", "task": pipeline.task, "load_s": round(time.time() - t0, 1),
             "ladder_near": [r for r in ladder if 73000 < r < 84000], "forwards": FORWARDS,
             "tree": os.environ.get("T1860_SHA"), "job": os.environ.get("T1860_JOB"), "log": KEPT[:40]}
    _append("setup.jsonl", setup)
    logger.info(f"T1860 loaded: {json.dumps(setup, default=str)[:1500]}")
    st = {}

    def on_event(ev):
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "DenoiseStep":
            st["steps"].append(round(now - st["t1"], 3))
            if _stop_asked():
                raise Stop()

    need = 150.0
    rows = {}
    for n, (name, seed, keys_on, kept) in enumerate(CLIPS):
        d = ROOT / f"c_{name}"
        if kept and (d / "done").exists():
            rows[name] = json.loads((d / "row.json").read_text())
            continue
        left = None if not DEADLINE else DEADLINE - time.time()
        if _stop_asked() or (left is not None and left < need):
            why = "stop asked" if _stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            logger.info(f"T1860 stops before clip {name}: {why}")
            (ROOT / "stopped").write_text(f"before clip {name}: {why}\n")
            break
        del KEPT[:], LOWRES[:], STAGES[:]
        NOISE.clear()
        env = _set_keys(keys_on)
        st.update(steps=[], t1=time.perf_counter())
        try:
            result = pipeline(prompt, references=refs, seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1,
                              num_frames=FRAMES, height=H, width=W)
        except Stop:
            (ROOT / "stopped").write_text(f"in clip {name} after {len(st['steps'])} forwards\n")
            break
        except Exception as exc:  # noqa: BLE001
            _fail(f"pipeline call, clip {name} (seed {seed}, keys {'on' if keys_on else 'off'})", exc)
            break
        finally:
            _set_keys(False)
        wall = time.perf_counter() - st["t1"]
        need = wall * 1.3 + 12.0 if n else 40.0
        frames = np.ascontiguousarray(np.asarray(result.video))
        seq = pipeline.last_seq_len
        row = {"kind": "kept" if kept else "warm", "clip": name, "seed": seed, "env": env, "wall_s": round(wall, 2),
               "forwards": len(st["steps"]), "step_end_s": list(st["steps"]), "seq": [int(seq.logical), int(seq.padded)],
               "lowres": list(LOWRES), "stages": list(STAGES), "noise": dict(NOISE),
               "frames_shape": list(frames.shape), "job": os.environ.get("T1860_JOB"), "tree": os.environ.get("T1860_SHA"),
               "load1": round(os.getloadavg()[0], 1), "log": KEPT[:30]}
        if kept:
            assert frames.dtype == np.uint8 and frames.shape[1:] == (H * 3 // 2, W), (frames.dtype, frames.shape)
            d.mkdir(parents=True, exist_ok=True)
            row["frames_sha256"] = hashlib.sha256(frames.tobytes()).hexdigest()
            frames.tofile(d / "frames.yuv")  # stays on the box
            _, row["sound"] = _sound(result, d)
            (d / "row.json").write_text(json.dumps(row, default=str))
            (d / "done").write_text("ok\n")
            rows[name] = row
        _append("results.jsonl", row)
        logger.info(f"T1860 ROW {json.dumps({k: v for k, v in row.items() if k != 'log'}, default=str)[:1500]}")
        del frames, result

    if "twin" in rows and "keys" in rows:
        fs = {k: r["frames_sha256"] for k, r in rows.items()}
        ss = {k: (r.get("sound") or {}).get("sha256") for k, r in rows.items()}
        out = {"frames_sha256": fs, "sound_sha256": ss,
               "equal_frames": fs["twin"] == fs["keys"], "equal_sound": ss["twin"] is not None and ss["twin"] == ss["keys"],
               "control_equal": (fs["twin"] == fs["twin2"] and ss["twin"] == ss["twin2"]) if "twin2" in rows else None,
               "forwards": {k: r["forwards"] for k, r in rows.items()},
               "lowres": {k: r["lowres"] for k, r in rows.items()}, "stages": {k: r["stages"] for k, r in rows.items()},
               "env": {k: r["env"] for k, r in rows.items()}, "seq": {k: r["seq"] for k, r in rows.items()},
               "noise": {k: r["noise"] for k, r in rows.items()},
               "tree": os.environ.get("T1860_SHA"), "job": os.environ.get("T1860_JOB")}
        try:
            if not (out["equal_frames"] and out["equal_sound"]):
                out["keys_against_twin"] = _differ(ROOT / "c_twin", ROOT / "c_keys")
            if out["control_equal"] is False:
                out["twin2_against_twin"] = _differ(ROOT / "c_twin", ROOT / "c_twin2")
        except Exception as exc:  # noqa: BLE001 (the hashes are the result; the difference is detail)
            out["differ_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        (ROOT / "rows.json").write_text(json.dumps(out, default=str, indent=1))
        verdict = "equal" if out["equal_frames"] and out["equal_sound"] else "not-equal"
        logger.info(f"T1860 ROWS {verdict} frames twin {fs['twin']} keys {fs['keys']} sound twin {ss['twin']} "
                    f"keys {ss['keys']} control {out['control_equal']}")
    if len(rows) == sum(1 for c in CLIPS if c[3]) and not (ROOT / "failed").exists():
        (ROOT / "done").write_text("all clips\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1860(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
