# t1793 driver (from tt-project/t1789/drive1789.py; the voice reference and the resumable leaf writer from
# tt-project/t1785/drive1785.py): HyperFlow H3 Flash with a reference and start + last pictures, 10 s 1344x768,
# 6 forwards, on a tree at the ltx-rt tip. One process is one mode of one cell:
#   cell voice: mode ref: references = [start picture (anchor first), last picture (anchor last), the voice], task ref2va
#   cell pics:  mode ref: references = [sheet, start picture (anchor first), last picture (anchor last)], task ref2va
#   mode fl (the plain twin of either cell): task t2va with image= and last_image=
# Built as the serving project's rule builds Flash (ltx_server/h3.py): fsdp off in both modes; the job's env gives
# mode ref the off keys (MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0) and leaves mode fl on the tree's speed defaults.
# Audio decode: the tree's default. One prompt file for both modes.
# Same start noise: with a voice the request draws the twin's own stream (the anchors' condition noise, the video
# noise, the audio noise). With a sheet the request's generator gives exactly that stream and the sheet's block comes
# from a second generator (seed + 3000003). Each row carries the sha256 of the three blocks the twin shares.
# The first clip of a process (seed 41) is not kept. A kept clip leaves frames.yuv (on the box), audio.npy, audio.wav.
# The first ref2va load converts the Flash weights into a cache leaf: written tensor by tensor, so a job that runs out
# of time leaves `stopped` and the next job goes on from the tensors already written.
# Rule: tt-project/t1793/RULE.txt. Resumable: a `done` file per seed.
# Env: T1793_ROOT (out/<cell>/<mode>), T1793_IN, T1793_CELL, T1793_MODE, T1793_FLASH, T1793_DEADLINE.
import hashlib
import json
import os
import shutil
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
from models.tt_dit.pipelines.minimax_h3.conditioning import keyframe_condition_noise
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T1793_ROOT"])
IN = Path(os.environ["T1793_IN"])
CELL = os.environ["T1793_CELL"]
MODE = os.environ["T1793_MODE"]
FLASH = os.environ["T1793_FLASH"]
DEADLINE = float(os.environ.get("T1793_DEADLINE", "0") or 0)
assert CELL in ("voice", "pics") and MODE in ("ref", "fl"), (CELL, MODE)
TAG = f"flash-{CELL}"
N_ANCHOR = 2
SEEDS = [42, 43, 44]
WARM_SEED = 41
SHEET_SEED_ADD = 3000003
W, H = 1344, 768
FRAMES = 243
FORWARDS = pf.FLASH_DEFAULT_FORWARDS
assert FORWARDS == 6, FORWARDS
FIRST_CLIP_S = 150.0  # a guess for a process's first clip (it also compiles); only for fitting the budget
SWITCHES = ("H3_SOL_ATTN", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED",
            "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM", "MINIMAX_H3_DIT_FSDP", "MINIMAX_H3_FLASH_PATH", "H3_TRANSFORMER_FILE",
            "H3_BUCKET_STEP")
KEPT = []  # the pipeline's own lines on the packed sequence, of the clip being rendered
NOISE = {}  # what the last request drew
NOW = {"seed": None}
LEAF = {"written": 0, "had": 0, "of": 0, "s": 0.0, "whole": 0}  # what the leaf writer did in this process


class Stop(Exception):
    pass


class LeafStop(BaseException):  # not an Exception: no broad except in the tree may swallow it
    """The leaf writer ran out of the job's time; the next job goes on."""


def _sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


_orig_draw = pm.draw_request_latents


def _draw(generator, **kw):
    """Same start noise for the cell and its twin (see the head)."""
    shapes = tuple(tuple(int(v) for v in s) for s in (kw.get("condition_latent_shapes") or ()))
    facts = {"shapes": [list(s) for s in shapes]}
    if MODE == "ref" and len(shapes) > N_ANCHOR:
        n = N_ANCHOR
        frame = (1, int(kw["latent_height"]), int(kw["latent_width"]))
        assert CELL == "pics" and len(shapes) == n + 1 and all(s == frame for s in shapes[-n:]), (shapes, frame)
        want = _orig_draw(torch.Generator().manual_seed(0), **kw)[0].shape  # the shape the tree itself gives
        base, video, audio = _orig_draw(generator, **{**kw, "condition_latent_shapes": shapes[-n:]})  # the twin's stream
        g2 = torch.Generator().manual_seed(int(NOW["seed"]) + SHEET_SEED_ADD)
        sheet = keyframe_condition_noise(shapes[:-n], kw["latent_channels"], kw["patch_size"], generator=g2)
        cond = torch.cat([sheet, base])
        assert cond.shape == want, (cond.shape, want)
        facts.update(hooked=True, cond_anchor=_sha(base), sheet=_sha(sheet))
        out = (cond, video, audio)
    else:
        out = _orig_draw(generator, **kw)
        facts.update(hooked=False, cond_anchor=_sha(out[0]) if out[0] is not None else None)
    facts.update(video=_sha(out[1]), audio=_sha(out[2]), cond_rows=None if out[0] is None else int(out[0].shape[0]))
    NOISE.clear()
    NOISE.update(facts)
    return out


pm.draw_request_latents = _draw

_PUBLISH_TREE = cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    """The tree's leaf writer, one tensor file at a time into a staging folder that outlives the job (from
    tt-project/t1785/drive1785.py): same files, same manifest, same swap into place."""
    if _save_overridden(tt_model):
        if DEADLINE and time.time() + 60 > DEADLINE:
            raise LeafStop("under 60 s left before a leaf the tree writes in one go")
        LEAF["whole"] += 1
        _PUBLISH_TREE(tt_model, cache_dir, key)
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1793-staging"
    part = staging / "_part"
    part.mkdir(parents=True, exist_ok=True)
    params = list(c._walk_parameters(tt_model))
    t0 = time.time()
    LEAF["of"] += len(params)
    try:
        for name, p in params:
            f = staging / f"{name}.tensorbin"
            if f.exists():
                LEAF["had"] += 1
                continue
            if DEADLINE and time.time() + 10 > DEADLINE:
                raise LeafStop(f"{LEAF['had'] + LEAF['written']} of {LEAF['of']} tensors are written; the next job goes on")
            tmp = part / f"{name}.tensorbin"
            tmp.unlink(missing_ok=True)
            p.save(tmp)
            os.rename(tmp, f)
            LEAF["written"] += 1
    finally:
        LEAF["s"] += time.time() - t0
    shutil.rmtree(part)
    manifest = {"format": c.CACHE_FORMAT}
    if key is not None:
        parameters = c._structure(tt_model)
        for name, spec in parameters.items():
            spec["bytes"] = (staging / f"{name}.tensorbin").stat().st_size
        manifest |= {"content_key": key, "parameters": parameters}
    (staging / c.CACHE_DICT_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    try:
        os.rename(staging, cache_dir)
    except OSError:
        with c._leaf_lock(cache_dir):
            c._swap_into_place(staging, cache_dir)
        shutil.rmtree(staging, ignore_errors=True)
    logger.info(f"T1793 leaf {cache_dir.name}: {json.dumps(LEAF)}")


cache._publish_cache = _publish_resumable


def _append(name, row):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(row) + "\n")


def _load1():
    return float(open("/proc/loadavg").read().split()[0])


def _stop_asked():
    return (ROOT / "stop").exists()


def _serve_ladder(pipeline):
    """The serving project's rung rule (from tt-project/t1761/drive_da1761.py): rungs every 2048 rows, only on a
    bucketed, untraced, non-dynamic pipeline."""
    ladder = getattr(pipeline, "bucket_ladder", None)
    sp = getattr(pipeline, "sp_factor", None)
    step = int(os.environ.get("H3_BUCKET_STEP") or 2048)
    facts = {k: getattr(pipeline, k, None) for k in ("trace_denoise", "bucket_denoise", "dynamic_length")}
    if (step <= 0 or not ladder or not isinstance(sp, int) or facts["trace_denoise"]
            or not facts["bucket_denoise"] or facts["dynamic_length"] or step % (sp * 32)):
        return f"NOT added, as serving's rule skips it (step {step}, sp {sp}, {facts}); ladder {list(ladder or [])}"
    top = min(131072, ladder[-1])
    extra = set(range(step * -(-ladder[0] // step), top + 1, step)) - set(ladder)
    if extra:
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    return f"{len(pipeline.bucket_ladder)} rungs ({len(extra)} added, every {step} rows up to {top})"


def _fail(where, exc):
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    (ROOT / "error.txt").write_text(f"{where}\n{text}")
    _append("results.jsonl", {"kind": "error", "tag": TAG, "mode": MODE, "where": where,
                              "error": f"{type(exc).__name__}: {str(exc)[:1500]}", "lines": KEPT[-12:]})
    (ROOT / "failed").write_text(f"{where}\n")
    logger.info(f"T1793 FAILED tag {TAG} mode {MODE} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1793 TRACE " + text[-3000:])


def _sound(result, d):
    """The clip's sound as the pipeline returned it: audio.npy (float32, channels first) and a 16-bit audio.wav."""
    audio = getattr(result, "audio", None)
    if audio is None:
        return {"audio": None}
    wave = audio[0] if isinstance(audio, (list, tuple)) or getattr(audio, "ndim", 0) == 3 else audio
    a = np.asarray(torch.as_tensor(np.asarray(wave.detach().cpu()) if hasattr(wave, "detach") else np.asarray(wave)).float())
    if a.ndim == 1:
        a = a[None]
    if a.shape[0] > 8:  # samples first
        a = a.T
    rate = int(getattr(result, "sampling_rate", 0) or 0)
    np.save(d / "audio.npy", a.astype(np.float32))
    facts = {"audio": list(a.shape), "rate": rate, "peak": round(float(np.abs(a).max()), 4) if a.size else None,
             "finite": bool(np.isfinite(a).all())}
    if rate > 0 and a.size:
        pcm = (np.clip(np.nan_to_num(a), -1.0, 1.0) * 32767.0).astype("<i2").T  # (samples, channels)
        with wavelib.open(str(d / "audio.wav"), "wb") as f:
            f.setnchannels(pcm.shape[1])
            f.setsampwidth(2)
            f.setframerate(rate)
            f.writeframes(np.ascontiguousarray(pcm).tobytes())
    return facts


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    todo = [s for s in SEEDS if not (ROOT / f"s{s}" / "done").exists()]
    if not todo:
        (ROOT / "done").write_text("all seeds\n")
        return
    prompt = (IN / "prompt.txt").read_text().strip()
    first = Image.open(IN / "first.png").convert("RGB")
    last = Image.open(IN / "last.png").convert("RGB")
    assert first.size == (W, H) and last.size == (W, H), (first.size, last.size)
    refs, names = None, None
    if MODE == "ref":
        anchors = [MiniMaxH3Reference(image=first, anchor="first"), MiniMaxH3Reference(image=last, anchor="last")]
        if CELL == "voice":
            wave_, rate = decode_reference_audio(str(IN / "voice.wav"))  # (channels, samples), the file's own rate
            refs, names = anchors + [MiniMaxH3Reference(audio=wave_, sample_rate=rate)], ["first", "last", "voice"]
        else:
            sheet = Image.open(IN / "sheet.png").convert("RGB")
            assert sheet.size == (W, H), sheet.size
            refs, names = [MiniMaxH3Reference(image=sheet)] + anchors, ["sheet", "first", "last"]
    task = "ref2va" if MODE == "ref" else "t2va"
    logger.add(lambda m: KEPT.append(str(m).strip()[-300:]),
               filter=lambda r: "packed sequence" in r["message"] or "condition rows" in r["message"], format="{message}")
    t0 = time.time()
    try:
        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task=task,
            dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=FLASH)
    except LeafStop as exc:
        logger.info(f"T1793 stops in the leaf writer after {time.time() - t0:.0f} s: {exc} | {json.dumps(LEAF)}")
        _append("setup.jsonl", {"kind": "leaf-part", "tag": TAG, "mode": MODE, "s": round(time.time() - t0, 1), "leaf": dict(LEAF)})
        (ROOT / "stopped").write_text(f"in the leaf writer: {exc}\n")
        return
    except Exception as exc:  # noqa: BLE001 (the row of a cell that raises is its error)
        _fail("create_pipeline", exc)
        return
    ladder = _serve_ladder(pipeline)
    setup = {"kind": "load", "tag": TAG, "cell": CELL, "mode": MODE, "task": str(getattr(pipeline, "task", "?")),
             "flash": FLASH, "subfolder": pf.FLASH_SUBFOLDERS.get(task),
             "shifts": [getattr(pipeline, "video_shift", None), getattr(pipeline, "audio_shift", None)],
             "create": {"dit_fsdp": False, "warmup": False, "vae_output_type": "yuv420"},
             "resolved": {k: str(getattr(pipeline, k, None))[:80] for k in
                          ("trace_audio", "trace_denoise", "bucket_denoise", "dynamic_length", "dit_fsdp", "sol_attn",
                           "lowres_steps")},
             "pipeline": type(pipeline).__name__, "load_s": round(time.time() - t0, 1), "leaf": dict(LEAF), "ladder": ladder,
             "refs": names, "prompt_sha": hashlib.sha256((IN / "prompt.txt").read_bytes()).hexdigest()[:20],
             "forwards": FORWARDS, "tree": os.environ.get("T1793_SHA"), "build": os.environ.get("T1793_BUILD"),
             "switches": {k: os.environ.get(k) for k in SWITCHES}}
    _append("setup.jsonl", setup)
    logger.info(f"T1793 loaded: {json.dumps(setup, default=str)[:1300]}")
    st = {}

    def on_event(ev):
        if type(ev).__name__ == "DenoiseStep":
            st["forwards"] = st.get("forwards", 0) + 1
            if _stop_asked():
                raise Stop()

    need = FIRST_CLIP_S
    for seed in [WARM_SEED] + todo:
        left = None if not DEADLINE else DEADLINE - time.time()
        if _stop_asked() or (left is not None and left < need):
            why = "stop asked" if _stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            logger.info(f"T1793 stops before seed {seed}: {why}")
            (ROOT / "stopped").write_text(f"before seed {seed}: {why}\n")
            return
        st.clear()
        del KEPT[:]
        NOISE.clear()
        NOW["seed"] = seed
        kw = dict(seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES, height=H, width=W)
        load = _load1()
        t1 = time.time()
        try:
            if MODE == "ref":
                result = pipeline(prompt, references=refs, **kw)
            else:
                result = pipeline(prompt, image=first, last_image=last, **kw)
        except Stop:
            (ROOT / "stopped").write_text(f"in seed {seed} after {st.get('forwards')} forwards\n")
            return
        except Exception as exc:  # noqa: BLE001
            _fail(f"pipeline call, seed {seed}{' (the first clip of the process)' if seed == WARM_SEED else ''}", exc)
            return
        wall = time.time() - t1
        need = wall * 1.3 + 25.0 if seed != WARM_SEED else 45.0
        frames = np.ascontiguousarray(np.asarray(result.video))
        seq = getattr(pipeline, "last_seq_len", None)
        row = {"kind": "warm" if seed == WARM_SEED else "clip", "tag": TAG, "mode": MODE, "seed": seed,
               "frames": int(frames.shape[0]), "shape": list(frames.shape), "forwards": st.get("forwards"),
               "wall_s": round(wall, 2), "load1": load, "noise": dict(NOISE),
               "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None, "lines": KEPT[:6]}
        if seed != WARM_SEED:
            assert frames.dtype == np.uint8 and frames.shape[1:] == (H * 3 // 2, W), (frames.dtype, frames.shape)
            assert NOISE.get("video"), "the noise hook saw no draw"
            d = ROOT / f"s{seed}"
            d.mkdir(parents=True, exist_ok=True)
            row["y"] = [round(float(v), 3) for v in frames[:, :H].mean(axis=(1, 2), dtype=np.float64)]
            frames.tofile(d / "frames.yuv")  # stays on the box
            try:
                row["sound"] = _sound(result, d)
            except Exception as exc:  # noqa: BLE001 (the picture rows stand without the sound file)
                row["sound"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            _append("results.jsonl", row)
            (d / "done").write_text("ok\n")
        else:
            _append("results.jsonl", row)
        logger.info(f"T1793 ROW {json.dumps({k: v for k, v in row.items() if k != 'y'})[:900]}")
    (ROOT / "done").write_text("all seeds\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1793(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
