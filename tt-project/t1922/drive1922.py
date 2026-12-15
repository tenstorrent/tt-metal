# t1922 driver: tt-project/t1919/drive1919.py with other clips and the task taken from the job (same load, keys,
# noise rule, mp4 export, stop rule). HyperFlow H3 Flash, 10 s 1344x768, the ex1 start picture and the ex1 prompt in
# every clip, no voice anywhere. One process loads one task (T1922_TASK):
#   t2va    plain-s42, plain-s43   the plain start-picture kind: pipeline(prompt, image=<start picture>), the
#                                  fl2va_bf16 Flash weights, one first keyframe
#   ref2va  ref-novoice-s43        the reference kind as in task 1919's no-voice clip: the start picture as a picture
#                                  reference anchored first, the ref2va_bf16 Flash weights, seed 43
# Start noise: task 1918's rule (the hook below), from the clip's own seed. The plain kind asks the tree's draw for one
# keyframe's condition noise, the shape the hook's first branch takes, so at the same seed both kinds get the same
# video noise tensor and the same first-picture condition rows; the row's noise facts (hooked, hashes) say whether
# that held. A clip the tree refuses on the host before its first forward gets a `refused` row and the next clip
# runs; any other error is a failed clip. Reading rule: tt-project/t1922/RULE.txt.
# Env: T1922_ROOT (clip folder), T1922_IN (ex1-first.png, ex1-prompt.txt), T1922_TASK (t2va or ref2va), T1922_FLASH,
#      T1922_FWDS ("6"), T1922_EXTRA (call keys), T1922_EXTRA_ENV (names of the env keys the job set),
#      T1922_DEADLINE, T1922_SHA, T1922_BUILD.
import hashlib
import json
import os
import shutil
import signal
import time
import traceback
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
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

BASE = Path(os.environ["T1922_ROOT"])
IN = Path(os.environ["T1922_IN"])
FLASH = os.environ["T1922_FLASH"]
DEADLINE = float(os.environ.get("T1922_DEADLINE", "0") or 0)
FWDS = [int(v) for v in os.environ["T1922_FWDS"].split()]
TASK = os.environ["T1922_TASK"]
CELLS = {"t2va": ("plain-s42", "plain-s43"), "ref2va": ("ref-novoice-s43",)}
CLIPS = CELLS[TASK]
ALL_CLIPS = tuple(c for cs in CELLS.values() for c in cs)
N_ANCHOR = 2
SEED = 42
SEEDS = {"plain-s42": 42, "plain-s43": 43, "ref-novoice-s43": 43}


def _seed(clip):
    return SEEDS.get(clip, SEED)


PLAIN_SEED_ADD = 3000003
W, H = 1344, 768
FRAMES = 243
FIRST_CLIP_S = 110.0  # a guess for the process's first clip (it also compiles) and its mp4; only for fitting the budget
SWITCHES = ("H3_SOL_ATTN", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED",
            "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM", "MINIMAX_H3_AUDIO_T_SHARD", "MINIMAX_H3_DIT_FSDP",
            "MINIMAX_H3_FLASH_PATH", "MINIMAX_H3_FLASH_STEPS_JOB", "H3_TRANSFORMER_FILE", "H3_BUCKET_STEP")
KEPT = []  # the pipeline's own lines on the packed sequence, of the clip being rendered
NOISE = {}  # what the last request drew
NOW = {"clip": None}
LEAF = {"written": 0, "had": 0, "of": 0, "s": 0.0, "whole": 0}  # what the leaf writer did in this process


def _extra(text):
    out = {}
    for tok in text.split():
        key, eq, value = tok.partition("=")
        assert key and eq, f"T1922_EXTRA token {tok!r}: KEY=VALUE"
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


EXTRA = _extra(os.environ.get("T1922_EXTRA", ""))
EXTRA_ENV = {k: os.environ.get(k) for k in os.environ.get("T1922_EXTRA_ENV", "").split()}
assert FWDS and all(1 <= f <= 12 for f in FWDS), FWDS


class Stop(Exception):
    pass


class LeafStop(BaseException):  # not an Exception: no broad except in the tree may swallow it
    """The leaf writer ran out of the job's time; the next job goes on."""


def _sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_orig_draw = pm.draw_request_latents


def _draw(generator, **kw):
    """Same start noise for every clip (see the head). It never fails a clip: when the shared draw does not fit the
    request, the clip takes the tree's own draw from the same generator state and its row says hooked false and why."""
    state = generator.get_state()
    try:
        return _draw_shared(generator, **kw)
    except Exception as exc:  # noqa: BLE001
        generator.set_state(state)
        out = _orig_draw(generator, **kw)
        NOISE.clear()
        NOISE.update(hooked=False, why=f"{type(exc).__name__}: {str(exc)[:200]}", clip=NOW["clip"], video=_sha(out[1]),
                     audio=_sha(out[2]), cond_rows=None if out[0] is None else int(out[0].shape[0]))
        return out


def _draw_shared(generator, **kw):
    shapes = tuple(tuple(int(v) for v in s) for s in (kw.get("condition_latent_shapes") or ()))
    facts = {"shapes": [list(s) for s in shapes], "clip": NOW["clip"]}
    frame = (1, int(kw["latent_height"]), int(kw["latent_width"]))
    n = N_ANCHOR
    if len(shapes) == 1 and shapes[0] == frame:  # one anchored start picture (served-job, t1808-inputs)
        base, video, audio = _orig_draw(generator, **{**kw, "condition_latent_shapes": (frame,) * n})  # 1793's stream
        want = _orig_draw(torch.Generator().manual_seed(0), **kw)[0].shape  # the shape the tree itself gives
        cond = base[: want[0]].clone()  # the first picture's rows of task 1793's condition noise
        assert cond.shape == want, (cond.shape, want)
        facts.update(hooked=True, cond_anchor=_sha(base), cond_first=_sha(cond))
        out = (cond, video, audio)
    elif len(shapes) == 2 and shapes[-1] == frame:  # a plain picture, then the anchored start (start-as-reference)
        base, video, audio = _orig_draw(generator, **{**kw, "condition_latent_shapes": (frame,) * n})
        want = _orig_draw(torch.Generator().manual_seed(0), **kw)[0].shape
        g2 = torch.Generator().manual_seed(_seed(NOW["clip"]) + PLAIN_SEED_ADD)
        plain = keyframe_condition_noise(shapes[:-1], kw["latent_channels"], kw["patch_size"], generator=g2)
        first = base[: want[0] - plain.shape[0]].clone()
        assert first.shape[0] * n == base.shape[0], (first.shape, base.shape, plain.shape, want)
        cond = torch.cat([plain, first])
        assert cond.shape == want, (cond.shape, want)
        facts.update(hooked=True, cond_anchor=_sha(base), cond_first=_sha(first), plain=_sha(plain))
        out = (cond, video, audio)
    else:  # a request the rule did not foresee: the tree's own draw, and the row says so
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
    tt-project/t1808/drive1808.py): same files, same manifest, same swap into place. Not expected to run: the
    leaves of this tree and build are on the box."""
    if _save_overridden(tt_model):
        if DEADLINE and time.time() + 60 > DEADLINE:
            raise LeafStop("under 60 s left before a leaf the tree writes in one go")
        LEAF["whole"] += 1
        _PUBLISH_TREE(tt_model, cache_dir, key)
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1922-staging"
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
    logger.info(f"T1922 leaf {cache_dir.name}: {json.dumps(LEAF)}")


cache._publish_cache = _publish_resumable


def _append(name, row):
    with open(BASE / name, "a") as f:
        f.write(json.dumps(row) + "\n")


def _stop_asked():
    return (BASE / "stop").exists()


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


def _fail(name, where, exc):
    """The row of a clip (or of the load: name 'load') that raised is its error; the next clip still runs."""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    (BASE / f"error-{name}.txt").write_text(f"{where}\n{text}")
    _append("rows.jsonl", {"kind": "error", "name": name, "where": where,
                           "error": f"{type(exc).__name__}: {str(exc)[:1500]}", "lines": KEPT[-12:]})
    (BASE / f"{name}.failed").write_text(f"{where}\n")
    logger.info(f"T1922 FAILED {name} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1922 TRACE " + text[-3000:])


REFUSALS = (ValueError, TypeError, NotImplementedError, AssertionError, KeyError)


def _inputs(clip):
    """(prompt, the call's picture keys, their names, the prompt file) of a clip."""
    pfile, pic = IN / "ex1-prompt.txt", IN / "ex1-first.png"
    first = Image.open(pic).convert("RGB")
    assert first.size == (W, H), first.size
    if TASK == "t2va":  # the plain start-picture kind
        return pfile.read_text().strip(), {"image": first}, ["ex1-first.png (image=, plain start picture)"], pfile
    anchor = MiniMaxH3Reference(image=first, anchor="first")
    return pfile.read_text().strip(), {"references": [anchor]}, ["ex1-first.png (anchor first)"], pfile


def _all_closed():
    return all(any((BASE / f"{c}-f{f}.{e}").exists() for e in ("done", "failed", "refused")) for f in FWDS for c in ALL_CLIPS)


def _refused(name, clip, exc):
    """A request the tree turned down on the host before its first forward: a row, no failed clip."""
    _append("rows.jsonl", {"kind": "refused", "name": name, "clip": clip, "seed": _seed(clip),
                           "error": f"{type(exc).__name__}: {str(exc)[:1500]}", "lines": KEPT[-12:]})
    (BASE / f"{name}.refused").write_text(f"{type(exc).__name__}: {str(exc)[:600]}\n")
    logger.info(f"T1922 REFUSED {name}: {type(exc).__name__}: {str(exc)[:600]}")


def _run(mesh_device):
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "stopped").unlink(missing_ok=True)
    plan = [(c, f) for f in FWDS for c in CLIPS]
    todo = [(c, f) for c, f in plan if not (any((BASE / f"{c}-f{f}.{e}").exists() for e in ("done", "failed", "refused")))]
    if not todo:
        if _all_closed():
            (BASE / "done").write_text("all clips\n")
        return
    logger.add(lambda m: KEPT.append(str(m).strip()[-300:]),
               filter=lambda r: "T1922" not in r["message"] and any(
                   k in r["message"] for k in ("packed sequence", "condition rows", "bucket", "padded")),
               format="{message}")
    t0 = time.time()
    try:
        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task=TASK,
            dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=FLASH)
    except LeafStop as exc:
        logger.info(f"T1922 stops in the leaf writer after {time.time() - t0:.0f} s: {exc} | {json.dumps(LEAF)}")
        _append("setup.jsonl", {"kind": "leaf-part", "s": round(time.time() - t0, 1), "leaf": dict(LEAF)})
        (BASE / "stopped").write_text(f"in the leaf writer: {exc}\n")
        return
    except Exception as exc:  # noqa: BLE001 (the row of a load that raises is its error)
        _fail("load", "create_pipeline", exc)
        return
    ladder = _serve_ladder(pipeline)
    setup = {"kind": "load", "task": str(getattr(pipeline, "task", "?")), "todo": [f"{c}-f{f}" for c, f in todo],
             "flash": FLASH, "subfolder": pf.FLASH_SUBFOLDERS.get(TASK),
             "shifts": [getattr(pipeline, "video_shift", None), getattr(pipeline, "audio_shift", None)],
             "create": {"dit_fsdp": False, "warmup": False, "vae_output_type": "yuv420"},
             "resolved": {k: str(getattr(pipeline, k, None))[:80] for k in
                          ("trace_audio", "trace_denoise", "bucket_denoise", "dynamic_length", "dit_fsdp", "sol_attn",
                           "lowres_steps")},
             "pipeline": type(pipeline).__name__, "load_s": round(time.time() - t0, 1), "leaf": dict(LEAF), "ladder": ladder,
             "forwards": FWDS, "extra": EXTRA, "extra_env": EXTRA_ENV, "tree": os.environ.get("T1922_SHA"),
             "build": os.environ.get("T1922_BUILD"), "switches": {k: os.environ.get(k) for k in SWITCHES}}
    _append("setup.jsonl", setup)
    logger.info(f"T1922 loaded: {json.dumps(setup, default=str)[:1500]}")
    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    st = {}

    def on_event(ev):
        if type(ev).__name__ == "DenoiseStep":
            st["forwards"] = st.get("forwards", 0) + 1
            if _stop_asked():
                raise Stop()

    need = FIRST_CLIP_S
    for clip, fwd in todo:
        name = f"{clip}-f{fwd}"
        left = None if not DEADLINE else DEADLINE - time.time()
        if _stop_asked() or (left is not None and left < need):
            why = "stop asked" if _stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            logger.info(f"T1922 stops before {name}: {why}")
            (BASE / "stopped").write_text(f"before {name}: {why}\n")
            return
        st.clear()
        del KEPT[:]
        NOISE.clear()
        NOW["clip"] = clip
        try:
            prompt, inp, names, pfile = _inputs(clip)
        except Exception as exc:  # noqa: BLE001
            _fail(name, "inputs", exc)
            continue
        kw = dict(seed=_seed(clip), on_event=on_event, num_inference_steps=fwd + 1, num_frames=FRAMES, height=H, width=W)
        kw.update(EXTRA)
        t1 = time.time()
        try:
            result = pipeline(prompt, **inp, **kw)
        except Stop:
            (BASE / "stopped").write_text(f"in {name} after {st.get('forwards')} forwards\n")
            return
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, REFUSALS) and not st.get("forwards"):
                _refused(name, clip, exc)
            else:
                _fail(name, "pipeline call", exc)
            continue
        wall = time.time() - t1
        lines = list(KEPT[:8])
        frames = np.ascontiguousarray(np.asarray(result.video))
        seq = getattr(pipeline, "last_seq_len", None)
        row = {"kind": "clip", "name": name, "clip": clip, "forwards": fwd, "forwards_seen": st.get("forwards"),
               "seed": _seed(clip), "task": TASK, "job_kind": "plain start picture" if TASK == "t2va" else "reference",
               "subfolder": pf.FLASH_SUBFOLDERS.get(TASK), "refs": names, "voice": None, "prompt_sha": hashlib.sha256(pfile.read_bytes()).hexdigest()[:20],
               "frames": int(frames.shape[0]), "shape": list(frames.shape), "noise": dict(NOISE),
               "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None, "lines": lines,
               "extra": EXTRA, "extra_env": EXTRA_ENV, "wall_s_not_a_speed_row": round(wall, 1)}
        tmp, out = BASE / f"tmp-{name}.mp4", BASE / f"{name}.mp4"
        try:
            assert frames.dtype == np.uint8 and frames.shape[1:] == (H * 3 // 2, W), (frames.dtype, frames.shape)
            assert NOISE.get("video"), "the noise hook saw no draw"
            t2 = time.time()
            export_video_audio_yuv(frames, str(tmp), fps=24,
                                   audio=Audio(waveform=result.audio[0], sampling_rate=result.sampling_rate))
            os.replace(tmp, out)
            row.update(mp4=out.name, mp4_mb=round(out.stat().st_size / 2**20, 2), mp4_sha256=_sha_file(out),
                       sampling_rate=int(result.sampling_rate))
            export = time.time() - t2
        except Exception as exc:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            _fail(name, "mp4 export", exc)
            continue
        _append("rows.jsonl", row)
        (BASE / f"{name}.done").write_text("ok\n")
        logger.info(f"T1922 ROW {json.dumps(row)[:1400]}")
        for line in lines:
            logger.info(f"T1922 LINE {name}: {line}")
        need = max(45.0, (wall + export) * 1.3 + 20.0)
        del frames, result
    if _all_closed():
        (BASE / "done").write_text("all clips\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1922(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (BASE / "stop").touch())
    _run(mesh_device)
