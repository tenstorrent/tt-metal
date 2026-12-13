# t1789 driver (from tt-project/t1786/drive1786.py; the base models' setup from tt-project/t1785/drive1785.py:107-125,
# 1261-1285): a sheet of reference pictures whose character is in neither the start nor the last picture, on the H3
# models as served, 10 s 1344x768, on a tree at the ltx-rt tip. One process is one mode of one tag:
#   model em = ErosMax v1t (one pass, 6 forwards; file and layout by the job's env)
#   model lx = LightX2V (4 forwards): mode ref = transformer_ref + ref2v adapter v1.0, mode fl = transformer + fl2v adapter v1.3
#   model hf = HyperFlow (8 forwards): one adapter for both modes, shifts 12.0/3.0, fsdp on in mode ref only, eager audio decode
#   arm fl: mode ref: references = [sheet, start picture (anchor first), last picture (anchor last)], task ref2va
#           mode fl (the plain twin): task t2va with image= and last_image=
#   arm st: mode ref: references = [sheet, start picture (anchor first)]; mode fl: task t2va with image= only
# One prompt file for both modes. Same start noise: in mode ref the request's own generator gives exactly the twin's
# stream (the anchors' condition noise, then the video noise, then the audio noise); the sheet's block comes from a
# second generator (seed + 3000003). Each row carries the sha256 of the three blocks the twin shares.
# The first clip of a process (seed 41) is not kept. wall_s is kept only to fit the job's budget: no seconds row.
# Rule: tt-project/t1789/RULE-sheet-novel.txt. Resumable: a `done` file per seed.
# Env: T1789_ROOT (out/<tag>/<mode>), T1789_IN, T1789_MODEL, T1789_ARM, T1789_MODE, T1789_ADAPTERS, T1789_DEADLINE.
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

ROOT = Path(os.environ["T1789_ROOT"])
IN = Path(os.environ["T1789_IN"])
MODEL = os.environ["T1789_MODEL"]
ARM = os.environ["T1789_ARM"]
MODE = os.environ["T1789_MODE"]
ADAPTERS = Path(os.environ.get("T1789_ADAPTERS") or "/nonexistent")
DEADLINE = float(os.environ.get("T1789_DEADLINE", "0") or 0)
assert MODEL in ("em", "lx", "hf") and ARM in ("fl", "st") and MODE in ("ref", "fl"), (MODEL, ARM, MODE)
TAG = f"{MODEL}-{ARM}"
N_ANCHOR = 2 if ARM == "fl" else 1
SEEDS = [42, 43, 44]
WARM_SEED = 41
SHEET_SEED_ADD = 3000003
W, H = 1344, 768
FRAMES = 243
FORWARDS = {"em": 6, "lx": 4, "hf": 8}[MODEL]
FIRST_CLIP_S = 150.0  # a guess for a process's first clip (it also compiles); only for fitting the budget
ADAPTER = {
    "em": None,
    "lx": "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors" if MODE == "ref"
    else "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
    "hf": "minimax_h3_hyperflow_8step_v1.0.safetensors",
}[MODEL]
SWITCHES = ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_AGMM_MODE",
            "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY", "H3_VAE_TILE_OVERLAP", "H3_SOL_ATTN",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_PROMPT_KEYFRAMES", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED",
            "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM", "MINIMAX_H3_DIT_FSDP")
KEPT = []  # the pipeline's own lines on the packed sequence, of the clip being rendered
NOISE = {}  # what the last request drew
NOW = {"seed": None}


class Stop(Exception):
    pass


def _sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


_orig_draw = pm.draw_request_latents


def _draw(generator, **kw):
    """Same start noise for the cell and its twin (see the head)."""
    shapes = tuple(tuple(int(v) for v in s) for s in (kw.get("condition_latent_shapes") or ()))
    facts = {"shapes": [list(s) for s in shapes]}
    if MODE == "ref" and shapes:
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
    logger.info(f"T1789 FAILED tag {TAG} mode {MODE} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1789 TRACE " + text[-3000:])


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
    if MODE == "ref":
        refs = [MiniMaxH3Reference(image=sheet), MiniMaxH3Reference(image=first, anchor="first")]
        if ARM == "fl":
            refs.append(MiniMaxH3Reference(image=last, anchor="last"))
    parts = ("transformer_ref" if MODE == "ref" else "transformer", "text_encoder", "vae", "audio_vae")
    task = "ref2va" if MODE == "ref" else "t2va"
    extra = {}
    if MODEL != "em":
        path = ADAPTERS / ADAPTER
        assert path.is_file(), path
        extra = dict(lora_path=str(path), lora_strength=1.0, dit_fsdp=False)
        if MODEL == "hf":
            extra.update(video_shift=12.0, audio_shift=3.0, dit_fsdp=MODE == "ref")
    logger.add(lambda m: KEPT.append(str(m).strip()[-300:]),
               filter=lambda r: "packed sequence" in r["message"] or "condition rows" in r["message"], format="{message}")
    t0 = time.time()
    try:
        # the step adapters load only through the Turbo pipeline (the plain class takes no lora_path)
        cls = pm.MiniMaxH3Pipeline if MODEL == "em" else pt.MiniMaxH3TurboPipeline
        pipeline = cls.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir(*parts), task=task, vae_output_type="yuv420", warmup=False,
            **extra)
        if MODEL == "hf":
            assert pipeline.hyperflow is not None, "the adapter was not taken as HyperFlow"
            pipeline._warming_audio_trace, pipeline.trace_audio = True, False  # eager audio decode, as tt-project/t1785
    except Exception as exc:  # noqa: BLE001 (the row of a cell that raises is its error)
        _fail("create_pipeline", exc)
        return
    ladder = _serve_ladder(pipeline)
    setup = {"kind": "load", "tag": TAG, "model": MODEL, "arm": ARM, "mode": MODE, "task": str(getattr(pipeline, "task", "?")),
             "transformer": parts[0], "adapter": ADAPTER,
             "shifts": [getattr(pipeline, "video_shift", None), getattr(pipeline, "audio_shift", None)],
             "create": {k: v for k, v in extra.items() if k != "lora_path"},
             "pipeline": type(pipeline).__name__, "load_s": round(time.time() - t0, 1), "ladder": ladder,
             "refs": None if refs is None else ["sheet"] + [r.anchor for r in refs[1:]],
             "prompt_sha": hashlib.sha256((IN / "prompt.txt").read_bytes()).hexdigest()[:20], "forwards": FORWARDS,
             "tree": os.environ.get("T1789_SHA"), "build": os.environ.get("T1789_BUILD"),
             "switches": {k: os.environ.get(k) for k in SWITCHES}}
    _append("setup.jsonl", setup)
    logger.info(f"T1789 loaded: {json.dumps(setup, default=str)[:1100]}")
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
            logger.info(f"T1789 stops before seed {seed}: {why}")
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
            elif ARM == "fl":
                result = pipeline(prompt, image=first, last_image=last, **kw)
            else:
                result = pipeline(prompt, image=first, **kw)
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
            _append("results.jsonl", row)
            (d / "done").write_text("ok\n")
        else:
            _append("results.jsonl", row)
        logger.info(f"T1789 ROW {json.dumps({k: v for k, v in row.items() if k != 'y'})[:800]}")
    (ROOT / "done").write_text("all seeds\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1789(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
