# t1802 driver (from tt-project/t1789/drive1789.py): LightX2V with a reference sheet and ONE anchored picture, 10 s
# 1344x768, on the tree at the ltx-rt tip b5fe2096ada7. One process is one arm:
#   st4    sheet + start picture (anchor first), 4 forwards (5 grid points): task 1789's lx-st cell, rendered again only
#          if its clips cannot be reused
#   st8    the same at 8 forwards (9 grid points)
#   last4  sheet + last picture only (anchor last, no start picture), 4 forwards
#   lasttw the plain twin of last4: task t2va with last_image= only, fl2v adapter v1.3, 4 forwards (extra; runs last)
# Cell: MiniMaxH3TurboPipeline, transformer_ref + ref2v 4-step adapter v1.0, task ref2va, strength 1.0.
# Same start noise as task 1789: with one anchored picture the request's own generator gives exactly the twin's stream
# (the anchor's condition noise, then the video noise, then the audio noise); the sheet's block comes from a second
# generator (seed + 3000003). Each row carries the sha256 of the blocks, to set beside task 1789's lx-st rows.
# The sigma grids the pipeline built for the request are recorded with each row.
# The first clip of a process (seed 41) is not kept. wall_s is kept only to fit the job's budget: no seconds row.
# Rule: tt-project/t1802/RULE-forwards.txt. Resumable: a `done` file per seed.
# Env: T1802_ROOT (out/<arm>), T1802_IN, T1802_ARM, T1802_ADAPTERS, T1802_DEADLINE.
import hashlib
import json
import os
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
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.conditioning import keyframe_condition_noise
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1802_ROOT"])
IN = Path(os.environ["T1802_IN"])
ARM = os.environ["T1802_ARM"]
ADAPTERS = Path(os.environ.get("T1802_ADAPTERS") or "/nonexistent")
DEADLINE = float(os.environ.get("T1802_DEADLINE", "0") or 0)
assert ARM in ("st4", "st8", "last4", "lasttw"), ARM
REF = ARM != "lasttw"
N_ANCHOR = 1
SEEDS = [42, 43, 44]
WARM_SEED = 41
SHEET_SEED_ADD = 3000003
W, H = 1344, 768
FRAMES = 243
FORWARDS = 8 if ARM == "st8" else 4
FIRST_CLIP_S = 110.0  # a guess for a process's first clip; only for fitting the budget
ADAPTER = ("minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors" if REF
           else "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors")
SWITCHES = ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_AGMM_MODE",
            "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY", "H3_VAE_TILE_OVERLAP", "H3_SOL_ATTN",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_PROMPT_KEYFRAMES", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED",
            "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM", "MINIMAX_H3_DIT_FSDP")
KEPT = []  # the pipeline's own lines on the packed sequence, of the clip being rendered
NOISE = {}  # what the last request drew
GRID = {}  # the sigma grids the pipeline built for the last request
NOW = {"seed": None}


class Stop(Exception):
    pass


def _sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


_orig_draw = pm.draw_request_latents


def _draw(generator, **kw):
    """Same start noise for the cell and the plain twin (see the head)."""
    shapes = tuple(tuple(int(v) for v in s) for s in (kw.get("condition_latent_shapes") or ()))
    facts = {"shapes": [list(s) for s in shapes]}
    if REF and shapes:
        n = N_ANCHOR
        frame = (1, int(kw["latent_height"]), int(kw["latent_width"]))
        assert len(shapes) == n + 1 and all(s == frame for s in shapes[-n:]), (shapes, frame)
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


def _append(name, row):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(row) + "\n")


def _load1():
    return float(open("/proc/loadavg").read().split()[0])


def _stop_asked():
    return (ROOT / "stop").exists()


def _sigmas(sched):
    for name in ("sigmas", "timesteps"):
        v = getattr(sched, name, None)
        if v is not None:
            try:
                return [name] + [round(float(x), 5) for x in torch.as_tensor(v).flatten().tolist()]
            except Exception:  # noqa: BLE001
                pass
    return None


def _watch_grid(pipeline):
    """Record the grids `_build_schedulers` gives for each request (nothing is changed)."""
    orig = pipeline._build_schedulers

    def build(*args, **kwargs):
        out = orig(*args, **kwargs)
        try:
            GRID.update(points=int(args[0] if args else kwargs["num_inference_steps"]),
                        video=_sigmas(out[0]), audio=_sigmas(out[1]))
        except Exception as exc:  # noqa: BLE001
            GRID.update(error=str(exc)[:200])
        return out

    pipeline._build_schedulers = build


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
    _append("results.jsonl", {"kind": "error", "arm": ARM, "where": where,
                              "error": f"{type(exc).__name__}: {str(exc)[:1500]}", "lines": KEPT[-12:]})
    (ROOT / "failed").write_text(f"{where}\n")
    logger.info(f"T1802 FAILED arm {ARM} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1802 TRACE " + text[-3000:])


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
    sheet = Image.open(IN / "sheet.png").convert("RGB")
    assert first.size == (W, H) and last.size == (W, H) and sheet.size == (W, H), (first.size, last.size, sheet.size)
    refs = None
    if ARM in ("st4", "st8"):
        refs = [MiniMaxH3Reference(image=sheet), MiniMaxH3Reference(image=first, anchor="first")]
    elif ARM == "last4":
        refs = [MiniMaxH3Reference(image=sheet), MiniMaxH3Reference(image=last, anchor="last")]
    parts = ("transformer_ref" if REF else "transformer", "text_encoder", "vae", "audio_vae")
    task = "ref2va" if REF else "t2va"
    path = ADAPTERS / ADAPTER
    assert path.is_file(), path
    extra = dict(lora_path=str(path), lora_strength=1.0, dit_fsdp=False)
    logger.add(lambda m: KEPT.append(str(m).strip()[-300:]),
               filter=lambda r: "packed sequence" in r["message"] or "condition rows" in r["message"], format="{message}")
    t0 = time.time()
    try:
        # the step adapters load only through the Turbo pipeline (the plain class takes no lora_path)
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir(*parts), task=task, vae_output_type="yuv420", warmup=False,
            **extra)
        _watch_grid(pipeline)
    except Exception as exc:  # noqa: BLE001 (the row of a cell that raises is its error)
        _fail("create_pipeline", exc)
        return
    ladder = _serve_ladder(pipeline)
    setup = {"kind": "load", "arm": ARM, "task": str(getattr(pipeline, "task", "?")),
             "transformer": parts[0], "adapter": ADAPTER,
             "shifts": [getattr(pipeline, "video_shift", None), getattr(pipeline, "audio_shift", None)],
             "bundle_rungs": getattr(pipeline, "base_timesteps", None), "hyperflow": getattr(pipeline, "hyperflow", None) is not None,
             "create": {k: v for k, v in extra.items() if k != "lora_path"},
             "pipeline": type(pipeline).__name__, "load_s": round(time.time() - t0, 1), "ladder": ladder,
             "refs": None if refs is None else ["sheet"] + [r.anchor for r in refs[1:]],
             "plain": None if REF else "last_image only",
             "prompt_sha": hashlib.sha256((IN / "prompt.txt").read_bytes()).hexdigest()[:20], "forwards": FORWARDS,
             "tree": os.environ.get("T1802_SHA"), "build": os.environ.get("T1802_BUILD"),
             "switches": {k: os.environ.get(k) for k in SWITCHES}}
    _append("setup.jsonl", setup)
    logger.info(f"T1802 loaded: {json.dumps(setup, default=str)[:1100]}")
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
            logger.info(f"T1802 stops before seed {seed}: {why}")
            (ROOT / "stopped").write_text(f"before seed {seed}: {why}\n")
            return
        st.clear()
        del KEPT[:]
        NOISE.clear()
        GRID.clear()
        NOW["seed"] = seed
        kw = dict(seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES, height=H, width=W)
        load = _load1()
        t1 = time.time()
        try:
            if REF:
                result = pipeline(prompt, references=refs, **kw)
            else:
                result = pipeline(prompt, last_image=last, **kw)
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
        row = {"kind": "warm" if seed == WARM_SEED else "clip", "arm": ARM, "seed": seed,
               "frames": int(frames.shape[0]), "shape": list(frames.shape), "forwards": st.get("forwards"),
               "wall_s": round(wall, 2), "load1": load, "noise": dict(NOISE), "grid": dict(GRID),
               "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None, "lines": KEPT[:6]}
        if seed != WARM_SEED:
            assert frames.dtype == np.uint8 and frames.shape[1:] == (H * 3 // 2, W), (frames.dtype, frames.shape)
            assert NOISE.get("video"), "the noise hook saw no draw"
            d = ROOT / f"s{seed}"
            d.mkdir(parents=True, exist_ok=True)
            row["y"] = [round(float(v), 3) for v in frames[:, :H].mean(axis=(1, 2), dtype=np.float64)]
            frames.tofile(d / "frames.yuv")  # stays on the box
            _append("results.jsonl", row)
            (d / "done").write_text("ok\n")
        else:
            _append("results.jsonl", row)
        logger.info(f"T1802 ROW {json.dumps({k: v for k, v in row.items() if k != 'y'})[:900]}")
    (ROOT / "done").write_text("all seeds\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1802(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
