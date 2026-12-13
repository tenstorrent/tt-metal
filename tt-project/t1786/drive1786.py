# t1786 driver: ErosMax (v1t, one pass, 6 forwards, as the serving project serves it) with first + last pictures and a
# reference, 10 s 1344x768, on a tree at the ltx-rt tip. One process is one mode of one cell:
#   cell pictures, mode ref: references = [sheet, start picture (anchor first), last picture (anchor last)], task ref2va
#   cell video,    mode ref: references = [video clip (73 frames), start picture (anchor first), last picture (anchor last)]
#   mode fl (the plain twin of either cell): task t2va with image= and last_image=
# The first clip of a process (seed 41) is untimed and not kept. Each kept clip: frames.yuv (stays on the box), a row
# in results.jsonl with the wall seconds of the pipeline call, the 1-minute load and the mean stored Y of every frame.
# A raise in the pipeline is written to error.txt with its traceback; the process then ends cleanly (no retry).
# Rule: tt-project/t1786/RULE.txt. Resumable: a `done` file per seed.
# Env: T1786_ROOT (out/<cell>/<mode>), T1786_IN, T1786_CELL (pictures|video), T1786_MODE (ref|fl), T1786_DEADLINE (epoch s).
import json
import os
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401  (the build's library must load before the pipeline's modules)
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1786_ROOT"])
IN = Path(os.environ["T1786_IN"])
CELL = os.environ["T1786_CELL"]
MODE = os.environ["T1786_MODE"]
DEADLINE = float(os.environ.get("T1786_DEADLINE", "0") or 0)
assert CELL in ("pictures", "video") and MODE in ("ref", "fl"), (CELL, MODE)
SEEDS = [42, 43, 44]
WARM_SEED = 41
W, H = 1344, 768
FRAMES = 243
FORWARDS = 6
FIRST_CLIP_S = 150.0  # a guess for a process's first clip (it also compiles); only for fitting the budget
SWITCHES = ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_AGMM_MODE",
            "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY", "H3_VAE_TILE_OVERLAP", "H3_SOL_ATTN",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_PROMPT_KEYFRAMES", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED",
            "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM")
KEPT = []  # the pipeline's own lines on the packed sequence, of the clip being rendered


class Stop(Exception):
    pass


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
    _append("results.jsonl", {"kind": "error", "cell": CELL, "mode": MODE, "where": where,
                              "error": f"{type(exc).__name__}: {str(exc)[:1500]}", "lines": KEPT[-12:]})
    (ROOT / "failed").write_text(f"{where}\n")
    logger.info(f"T1786 FAILED cell {CELL} mode {MODE} {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1786 TRACE " + text[-3000:])


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    todo = [s for s in SEEDS if not (ROOT / f"s{s}" / "done").exists()]
    if not todo:
        (ROOT / "done").write_text("all seeds\n")
        return
    prompt = (IN / f"prompt-{CELL}-{MODE}.txt").read_text().strip()
    first = Image.open(IN / "first.png").convert("RGB")
    last = Image.open(IN / "last.png").convert("RGB")
    assert first.size == (W, H) and last.size == (W, H), (first.size, last.size)
    refs, ref_facts = None, None
    if MODE == "ref":
        if CELL == "pictures":
            sheet = Image.open(IN / "sheet.png").convert("RGB")
            lead, ref_facts = MiniMaxH3Reference(image=sheet), {"sheet": list(sheet.size)}
        else:
            names = sorted((IN / "vref").glob("*.jpg"))
            clip = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in names]).astype(np.uint8)
            assert clip.ndim == 4 and clip.shape[0] == 73 and clip.shape[-1] == 3, clip.shape
            lead, ref_facts = MiniMaxH3Reference(video=clip), {"video": list(clip.shape), "fps": "tree default (24)"}
        refs = [lead, MiniMaxH3Reference(image=first, anchor="first"), MiniMaxH3Reference(image=last, anchor="last")]
    parts = ("transformer_ref" if MODE == "ref" else "transformer", "text_encoder", "vae", "audio_vae")
    task = "ref2va" if MODE == "ref" else "t2va"
    logger.add(lambda m: KEPT.append(str(m).strip()[-300:]),
               filter=lambda r: "packed sequence" in r["message"] or "condition rows" in r["message"], format="{message}")
    t0 = time.time()
    try:
        pipeline = pm.MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir(*parts), task=task, vae_output_type="yuv420", warmup=False)
    except Exception as exc:  # noqa: BLE001 (the row of a cell that raises is its error)
        _fail("create_pipeline", exc)
        return
    ladder = _serve_ladder(pipeline)
    setup = {"kind": "load", "cell": CELL, "mode": MODE, "task": str(getattr(pipeline, "task", "?")),
             "pipeline": type(pipeline).__name__, "load_s": round(time.time() - t0, 1), "ladder": ladder,
             "refs": ref_facts, "prompt_chars": len(prompt), "forwards": FORWARDS,
             "tree": os.environ.get("T1786_SHA"), "build": os.environ.get("T1786_BUILD"),
             "switches": {k: os.environ.get(k) for k in SWITCHES}}
    _append("setup.jsonl", setup)
    logger.info(f"T1786 loaded: {json.dumps(setup)[:900]}")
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
            logger.info(f"T1786 stops before seed {seed}: {why}")
            (ROOT / "stopped").write_text(f"before seed {seed}: {why}\n")
            return
        st.clear()
        del KEPT[:]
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
        row = {"kind": "warm" if seed == WARM_SEED else "clip", "cell": CELL, "mode": MODE, "seed": seed,
               "frames": int(frames.shape[0]), "shape": list(frames.shape), "forwards": st.get("forwards"),
               "wall_s": round(wall, 2), "load1": load, "load1_after": _load1(),
               "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None, "lines": KEPT[:6]}
        if seed != WARM_SEED:
            assert frames.dtype == np.uint8 and frames.shape[1:] == (H * 3 // 2, W), (frames.dtype, frames.shape)
            d = ROOT / f"s{seed}"
            d.mkdir(parents=True, exist_ok=True)
            row["y"] = [round(float(v), 3) for v in frames[:, :H].mean(axis=(1, 2), dtype=np.float64)]
            frames.tofile(d / "frames.yuv")  # stays on the box
            _append("results.jsonl", row)
            (d / "done").write_text("ok\n")
        else:
            _append("results.jsonl", row)
        logger.info(f"T1786 ROW {json.dumps({k: v for k, v in row.items() if k != 'y'})[:700]}")
    (ROOT / "done").write_text("all seeds\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1786(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
