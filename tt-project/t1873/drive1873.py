"""drive1873.py (task 1873): task 1857's drive1857.py with the names changed and one addition, _extra_start (if room is
left after cell B-fl's clips of arm s7, one clip of cell B-start, seed 42, on the loaded pipeline). Below: task 1857's head.
drive1857.py (task 1857): task 1831's driver with cells (T1873_CELL), the last picture anchored 'last' on -fl cells,
the twin arm tw, event times, the chip clock and d(n). Written by mk1873.py; the docstring below is task 1831's.
"""
# t1831 driver (from tt-project/t1818/drive1818.py, itself from t1810): LightX2V with a reference sheet + the anchored
# start picture as it is (level 128.5), 10 s 1344x768, on the tree at b5fe2096ada7. MiniMaxH3TurboPipeline,
# transformer_ref, task ref2va. One arm per process (T1873_ARM), one model load, 8 forwards (9 grid points) each:
#   e6   ref2v 8-step adapter v1.0, strength 1.0, shifts 6 / 3 (the authors' fl2v 8-step card)
#   s7   ref2v 8-step adapter v1.0, strength 0.7, shifts 12 / 3
#   v11  ref2v 8-step adapter v1.1, strength 1.0, shifts 12 / 3
#   ep   ref2v 8-step adapter v1.0, strength 1.0, shifts 12 / 3, H3_SOL_ATTN=1 (the lightx2v-ref schedule values)
# Beside them, on record: arm (a) of task 1810 and arm (e) of task 1818; not rendered again.
# Same noise as arm (a): the request's generator gives the anchor's condition noise first, then the video noise, then
# the audio noise; the sheet's block comes from a second generator (seed + 3000003). Each row carries the sha256 of
# the blocks, to set beside arm (a)'s rows.
# The first clip of the process (seed 41) is not kept. wall_s is kept only to fit the job's budget: no seconds row.
# Sharpness (the rule's F / C) at frames 24 and 120 of each clip; arm (a)'s come from sharp-a.json (task 1818's read).
# Look frames: half-size look-fNNN.jpg as before and full-size full-fNNN.jpg (the rule reads the look on full size).
# Rule: tt-project/t1831/RULE-8step.txt. Resumable: a `done` file per arm and seed.
# Env: T1873_ROOT (out), T1873_IN, T1873_ADAPTERS, T1873_DEADLINE, T1873_ARM.
import glob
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

ROOT = Path(os.environ["T1873_ROOT"])
IN = Path(os.environ["T1873_IN"])
ADAPTERS = Path(os.environ.get("T1873_ADAPTERS") or "/nonexistent")
DEADLINE = float(os.environ.get("T1873_DEADLINE", "0") or 0)
ARM = os.environ["T1873_ARM"]
CELL = os.environ["T1873_CELL"]  # A-fl, B-start or B-fl (tt-project/t1873/RULE-fl.txt)
assert CELL in ("A-fl", "B-start", "B-fl"), CELL
FL = CELL.endswith("-fl")
ARM_SET = {
    # tw: the 4-step reference arm as served (arm (a) of tasks 1810 / 1831): no shift arguments, the tree's own preset
    "tw": dict(adapter="minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", strength=1.0, forwards=4,
               first_clip_s=60.0, shifts=[12.0, 3.0], create={}),
    "s7": dict(adapter="minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors", strength=0.7, forwards=8,
               first_clip_s=75.0, shifts=[12.0, 3.0], create=dict(video_shift=12.0, audio_shift=3.0)),
    # s6: s7's file, strength and shifts at 6 forwards (order 5688: one try, only if s7 passes first + last)
    "s6": dict(adapter="minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors", strength=0.7, forwards=6,
               first_clip_s=70.0, shifts=[12.0, 3.0], create=dict(video_shift=12.0, audio_shift=3.0)),
}[ARM]
assert os.environ.get("H3_SOL_ATTN") is None, os.environ.get("H3_SOL_ATTN")
ARMS = (ARM,)
ST = ROOT / f"st-{ARM}"  # this arm's state files (done, stopped, failed, error.txt)
REF_A = Path(os.environ.get("T1873_REF_A") or "/nonexistent")
SHARP_AT = (24, 120)
SEEDS = [42, 43, 44]
WARM_SEED = 41
SHEET_SEED_ADD = 3000003
N_ANCHOR = 2 if FL else 1
# t1873: "if room is left: s7 with a start picture only on seed 42" (cell B-start), after cell B-fl's clips of arm s7
EXTRA_SEED = 42 if (ARM, CELL) == ("s7", "B-fl") else None
EXTRA_NEED_S = 110.0  # the first clip of a new shape took 64 s in task 1857 (traces are made again); plus the saving
W, H = 1344, 768
M = 16
FRAMES = 243
FORWARDS = ARM_SET["forwards"]
LOOK = (0, 8, 24, 60, 120, 180, 218, 226, 234, 235, 240, 242)
FIRST_CLIP_S = ARM_SET["first_clip_s"]  # a guess for a process's first clip; only for fitting the budget
ADAPTER = ARM_SET["adapter"]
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
    """Same start noise as the plain twin and as task 1789's sheet + start clips (see the head)."""
    shapes = tuple(tuple(int(v) for v in s) for s in (kw.get("condition_latent_shapes") or ()))
    facts = {"shapes": [list(s) for s in shapes]}
    if shapes:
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


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _aiclk():
    """The chips' clock in MHz from the driver's sysfs files, now: [lowest, highest, chips read]."""
    v = []
    for f in glob.glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            v.append(int(open(f).read().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return [min(v), max(v), len(v)] if v else None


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
    (ST / "error.txt").write_text(f"{where}\n{text}")
    _append(ST / "errors.jsonl", {"kind": "error", "where": where,
                                    "error": f"{type(exc).__name__}: {str(exc)[:1500]}", "lines": KEPT[-12:]})
    (ST / "failed").write_text(f"{where}\n")
    logger.info(f"T1873 FAILED {where}: {type(exc).__name__}: {str(exc)[:600]}")
    logger.info("T1873 TRACE " + text[-3000:])


def _picture_level(img):
    """The rule's level of a picture: mean of 0.299 R + 0.587 G + 0.114 B of the coded values, the border left out."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return float(y[M:-M, M:-M].mean(dtype=np.float64))


def _rgb_of(fr):
    """One frame (planar yuv420, BT.601, tv range) to RGB uint8 at full size."""
    y = fr[:H].astype(np.float32)
    u = fr[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    v = fr[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    u, v = (np.repeat(np.repeat(c, 2, 0), 2, 1) for c in (u, v))
    c, k = (y - 16.0) * (255.0 / 219.0), 255.0 / 224.0
    rgb = np.stack([c + 1.402 * k * v, c - 0.344136 * k * u - 0.714136 * k * v, c + 1.772 * k * u], -1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def _preset(pipeline):
    try:
        return pipeline._sol_preset()
    except Exception as exc:  # noqa: BLE001
        return f"unread: {type(exc).__name__}"


def _sharp(yplane):
    """The rule's sharpness of a frame: F / C on the full-range luma, the border left out."""
    y = (torch.from_numpy(np.ascontiguousarray(yplane)).to(torch.float32) - 16.0) * (255.0 / 219.0)
    y = y[None, None]
    b3 = torch.nn.functional.avg_pool2d(y, 3, stride=1, padding=1, count_include_pad=False)
    b15 = torch.nn.functional.avg_pool2d(y, 15, stride=1, padding=7, count_include_pad=False)
    f = (y - b3).abs()[0, 0, M:H - M, M:W - M].mean(dtype=torch.float64)
    c = (b3 - b15).abs()[0, 0, M:H - M, M:W - M].mean(dtype=torch.float64)
    return {"F": round(float(f), 4), "C": round(float(c), 4), "S": round(float(f / c), 5)}


def _sharp_of_a():
    """Arm (a)'s frames 24 and 120, from its raw frames kept on the box (task 1810), by the same code."""
    out = ROOT / "sharp-a.json"
    if out.exists():
        return
    got = {}
    for seed in SEEDS:
        path = REF_A / f"s{seed}" / "frames.yuv"
        if not path.is_file() or path.stat().st_size != FRAMES * (H * 3 // 2) * W:
            got[str(seed)] = {"missing": str(path)}
            continue
        mm = np.memmap(path, dtype=np.uint8, mode="r", shape=(FRAMES, H * 3 // 2, W))
        got[str(seed)] = {str(f): _sharp(np.array(mm[f, :H])) for f in SHARP_AT}
        yin = np.array(mm[:, M:H - M, M:W - M]).mean(axis=(1, 2), dtype=np.float64)
        got[str(seed)]["middle"] = round(float(((yin - 16.0) * (255.0 / 219.0))[60:181].mean()), 3)
        del mm
    out.write_text(json.dumps(got) + "\n")
    logger.info(f"T1873 SHARP-A {json.dumps(got)[:900]}")


def _extra_start(pipeline, prompt, sheet, first, level, on_event, st):
    """t1873: one clip of cell B-start (the sheet and the start picture only) on this arm's loaded pipeline, if room is
    left. It runs after the cell's own clips are saved and their `done` file is written, and it never writes the cell's
    state files: a stop or an error here is a line in B-start/extra.jsonl, never a reason to send the job again.
    The clip is the first of its shape in the process, so its seconds are not a speed row."""
    global N_ANCHOR
    seed = EXTRA_SEED
    root = ROOT.parent / "B-start"
    d = root / ARM / f"s{seed}"
    if seed is None or (d / "done").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    note = lambda what: (_append(root / "extra.jsonl", {"arm": ARM, "seed": seed, "what": what, "at": time.time()}),
                         logger.info(f"T1873 EXTRA {what}"))
    left = None if not DEADLINE else DEADLINE - time.time()
    if _stop_asked() or (left is not None and left < EXTRA_NEED_S):
        note("no room: " + ("stop asked" if _stop_asked() else f"{left:.0f} s left, {EXTRA_NEED_S:.0f} needed"))
        return
    st.clear()
    del KEPT[:]
    NOISE.clear()
    GRID.clear()
    NOW["seed"] = seed
    kw = dict(seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES, height=H, width=W)
    load, clk = _load1(), _aiclk()
    t1 = st["t1"] = time.time()
    N_ANCHOR = 1
    try:
        result = pipeline(prompt, references=[MiniMaxH3Reference(image=sheet),
                                              MiniMaxH3Reference(image=first, anchor="first")], **kw)
        wall = time.time() - t1
        frames = np.ascontiguousarray(np.asarray(result.video))
        assert frames.dtype == np.uint8 and frames.shape == (FRAMES, H * 3 // 2, W), (frames.dtype, frames.shape)
        assert NOISE.get("hooked") and NOISE.get("video"), f"the noise hook did not take the draw: {NOISE}"
        seq = getattr(pipeline, "last_seq_len", None)
        row = {"kind": "clip", "arm": ARM, "seed": seed, "picture_level": level, "frames": int(frames.shape[0]),
               "shape": list(frames.shape), "forwards": st.get("forwards"), "wall_s": round(wall, 2), "load1": load,
               "load1_end": _load1(), "aiclk": clk, "cell": "B-start", "last_level": None, "ev": st.get("ev"),
               "noise": dict(NOISE), "grid": dict(GRID), "extra": True, "first_of_shape": True,
               "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None, "lines": KEPT[:6]}
        row["y"] = [round(float(v), 3) for v in frames[:, :H].mean(axis=(1, 2), dtype=np.float64)]
        yin = frames[:, M:H - M, M:W - M].mean(axis=(1, 2), dtype=np.float64)
        row["level"] = [round(float(v), 3) for v in (yin - 16.0) * (255.0 / 219.0)]
        row["sharp"] = {str(f): _sharp(frames[f, :H]) for f in SHARP_AT}
        yb = frames[:, M:H - M, M:W - M]
        row["d"] = [0.0] + [round(float(np.abs(yb[n].astype(np.int16) - yb[n - 1].astype(np.int16)).mean(
            dtype=np.float64)) * 255.0 / 219.0, 4) for n in range(1, len(yb))]
        for f in LOOK:
            Image.fromarray(_rgb_of(frames[min(f, len(frames) - 1)])).resize((W // 2, H // 2), Image.BILINEAR).save(
                d / f"look-f{f:03d}.jpg", quality=88)
            Image.fromarray(_rgb_of(frames[min(f, len(frames) - 1)])).save(d / f"full-f{f:03d}.jpg", quality=92)
        frames.tofile(d / "frames.yuv")  # stays on the box
        _append(root / ARM / "results.jsonl", row)
        (d / "done").write_text("ok\n")
        lv = row["level"]
        note(f"clip saved: {wall:.1f} s (first of its shape), {st.get('forwards')} forwards, picture {level:.1f}, middle "
             f"{float(np.mean(lv[60:181])):.1f}, f8 {lv[8]:.1f} f24 {lv[24]:.1f} f120 {lv[120]:.1f} last {lv[-1]:.1f}")
    except Stop:
        note(f"stopped on time after {st.get('forwards')} forwards")
    except Exception as exc:  # noqa: BLE001 (an error of the extra clip is its own line, not the cell's)
        note(f"FAILED: {type(exc).__name__}: {str(exc)[:900]}")
        logger.info("T1873 EXTRA TRACE " + traceback.format_exc()[-2500:])
    finally:
        N_ANCHOR = 2 if FL else 1


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    ST.mkdir(parents=True, exist_ok=True)
    (ST / "stopped").unlink(missing_ok=True)
    todo = [(a, s) for a in ARMS for s in SEEDS if not (ROOT / a / f"s{s}" / "done").exists()]
    if not todo:
        (ST / "done").write_text("all clips\n")
        return
    prompt = (IN / "prompt.txt").read_text().strip()
    first = Image.open(IN / "first.png").convert("RGB")
    sheet = Image.open(IN / "sheet.png").convert("RGB")
    assert first.size == (W, H) and sheet.size == (W, H), (first.size, sheet.size)
    pics = {ARM: first}
    levels = {a: round(_picture_level(p), 3) for a, p in pics.items()}
    assert CELL != "A-fl" or abs(levels[ARM] - 128.5) < 0.1, levels
    refs = {a: [MiniMaxH3Reference(image=sheet), MiniMaxH3Reference(image=p, anchor="first")] for a, p in pics.items()}
    last_level = None
    if FL:
        last = Image.open(IN / "last.png").convert("RGB")
        assert last.size == (W, H), last.size
        last_level = round(_picture_level(last), 3)
        for r in refs.values():
            r.append(MiniMaxH3Reference(image=last, anchor="last"))
    parts = ("transformer_ref", "text_encoder", "vae", "audio_vae")
    path = ADAPTERS / ADAPTER
    assert path.is_file(), path
    extra = dict(lora_path=str(path), lora_strength=ARM_SET["strength"], dit_fsdp=False, **ARM_SET["create"])
    logger.add(lambda m: KEPT.append(str(m).strip()[-300:]),
               filter=lambda r: "packed sequence" in r["message"] or "condition rows" in r["message"], format="{message}")
    t0 = time.time()
    try:
        # the step adapters load only through the Turbo pipeline (the plain class takes no lora_path)
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir(*parts), task="ref2va", vae_output_type="yuv420",
            warmup=False, **extra)
        _watch_grid(pipeline)
        shifts = [float(pipeline.video_shift), float(pipeline.audio_shift)]
        assert shifts == ARM_SET["shifts"], shifts
    except Exception as exc:  # noqa: BLE001 (the row of a cell that raises is its error)
        _fail("create_pipeline", exc)
        return
    ladder = _serve_ladder(pipeline)
    setup = {"kind": "load", "task": str(getattr(pipeline, "task", "?")),
             "transformer": parts[0], "adapter": ADAPTER,
             "shifts": [getattr(pipeline, "video_shift", None), getattr(pipeline, "audio_shift", None)],
             "bundle_rungs": getattr(pipeline, "base_timesteps", None), "hyperflow": getattr(pipeline, "hyperflow", None) is not None,
             "create": {k: v for k, v in extra.items() if k != "lora_path"},
             "pipeline": type(pipeline).__name__, "load_s": round(time.time() - t0, 1), "ladder": ladder,
             "refs": ["sheet", "start picture, anchored first"] + (["last picture, anchored last"] if FL else []), "arm": ARM,
             "cell": CELL, "last_level": last_level, "aiclk": _aiclk(), "load1": _load1(),
             "in_sha": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(IN.glob("*.*"))}, "sol_preset": _preset(pipeline),
             "merged": [getattr(pipeline, n, None) for n in ("merged_targets", "merged_dense", "merged_sets")],
             "adapter_sha": hashlib.sha256(path.read_bytes()).hexdigest(), "picture_levels": levels,
             "prompt_sha": hashlib.sha256((IN / "prompt.txt").read_bytes()).hexdigest()[:20], "forwards": FORWARDS,
             "tree": os.environ.get("T1873_SHA"), "build": os.environ.get("T1873_BUILD"),
             "switches": {k: os.environ.get(k) for k in SWITCHES}}
    try:
        setup["sol_schedule"] = repr(pipeline._requested_sol_schedule())
    except Exception as exc:  # noqa: BLE001
        setup["sol_schedule"] = f"unread: {type(exc).__name__}"
    _append(ROOT / "setup.jsonl", setup)
    logger.info(f"T1873 loaded: {json.dumps(setup, default=str)[:1300]}")
    st = {}

    def on_event(ev):
        if len(st.setdefault("ev", [])) < 96:  # event name and seconds from the call's start: the reconcile line
            st["ev"].append([type(ev).__name__, round(time.time() - st.get("t1", time.time()), 3)])
        if type(ev).__name__ == "DenoiseStep":
            st["forwards"] = st.get("forwards", 0) + 1
            if _stop_asked():
                raise Stop()

    need = FIRST_CLIP_S
    for arm, seed in [(todo[0][0], WARM_SEED)] + todo:
        left = None if not DEADLINE else DEADLINE - time.time()
        if _stop_asked() or (left is not None and left < need):
            why = "stop asked" if _stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            logger.info(f"T1873 stops before arm {arm} seed {seed}: {why}")
            (ST / "stopped").write_text(f"before arm {arm} seed {seed}: {why}\n")
            return
        st.clear()
        del KEPT[:]
        NOISE.clear()
        GRID.clear()
        NOW["seed"] = seed
        kw = dict(seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES, height=H, width=W)
        load, clk = _load1(), _aiclk()
        t1 = st["t1"] = time.time()
        try:
            result = pipeline(prompt, references=refs[arm], **kw)
        except Stop:
            (ST / "stopped").write_text(f"in arm {arm} seed {seed} after {st.get('forwards')} forwards\n")
            return
        except Exception as exc:  # noqa: BLE001
            _fail(f"pipeline call, arm {arm} seed {seed}{' (the first clip of the process)' if seed == WARM_SEED else ''}", exc)
            return
        wall = time.time() - t1
        need = wall * 1.3 + 30.0 if seed != WARM_SEED else 50.0
        frames = np.ascontiguousarray(np.asarray(result.video))
        seq = getattr(pipeline, "last_seq_len", None)
        row = {"kind": "warm" if seed == WARM_SEED else "clip", "arm": arm, "seed": seed, "picture_level": levels[arm],
               "frames": int(frames.shape[0]), "shape": list(frames.shape), "forwards": st.get("forwards"),
               "wall_s": round(wall, 2), "load1": load, "load1_end": _load1(), "aiclk": clk, "cell": CELL,
               "last_level": last_level, "ev": st.get("ev"), "noise": dict(NOISE), "grid": dict(GRID),
               "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None, "lines": KEPT[:6]}
        (ROOT / arm).mkdir(parents=True, exist_ok=True)
        if seed != WARM_SEED:
            assert frames.dtype == np.uint8 and frames.shape[1:] == (H * 3 // 2, W), (frames.dtype, frames.shape)
            assert NOISE.get("hooked") and NOISE.get("video"), f"the noise hook did not take the draw: {NOISE}"
            d = ROOT / arm / f"s{seed}"
            d.mkdir(parents=True, exist_ok=True)
            row["y"] = [round(float(v), 3) for v in frames[:, :H].mean(axis=(1, 2), dtype=np.float64)]
            # the rule's level of each frame: full-range luma, the 16-pixel border left out
            yin = frames[:, M:H - M, M:W - M].mean(axis=(1, 2), dtype=np.float64)
            row["level"] = [round(float(v), 3) for v in (yin - 16.0) * (255.0 / 219.0)]
            row["sharp"] = {str(f): _sharp(frames[f, :H]) for f in SHARP_AT}
            # the rule's d(n): mean |Y(n) - Y(n-1)| in full-range grey levels, the border left out (d[0] = 0)
            yb = frames[:, M:H - M, M:W - M]
            row["d"] = [0.0] + [round(float(np.abs(yb[n].astype(np.int16) - yb[n - 1].astype(np.int16)).mean(
                dtype=np.float64)) * 255.0 / 219.0, 4) for n in range(1, len(yb))]
            for f in LOOK:
                Image.fromarray(_rgb_of(frames[min(f, len(frames) - 1)])).resize((W // 2, H // 2), Image.BILINEAR).save(
                    d / f"look-f{f:03d}.jpg", quality=88)
                # the rule reads the look on full-size frames
                Image.fromarray(_rgb_of(frames[min(f, len(frames) - 1)])).save(d / f"full-f{f:03d}.jpg", quality=92)
            frames.tofile(d / "frames.yuv")  # stays on the box
            _append(ROOT / arm / "results.jsonl", row)
            (d / "done").write_text("ok\n")
        else:
            _append(ROOT / arm / "results.jsonl", row)
        logger.info(f"T1873 ROW {json.dumps({k: v for k, v in row.items() if k not in ('y', 'level', 'd', 'ev')})[:900]}")
        if seed != WARM_SEED:
            lv = row["level"]
            logger.info(f"T1873 LEVEL arm {arm} seed {seed}: picture {levels[arm]:.1f}, middle {float(np.mean(lv[60:181])):.1f}, "
                        f"f0 {lv[0]:.1f} f8 {lv[8]:.1f} f24 {lv[24]:.1f} f120 {lv[120]:.1f} last {lv[-1]:.1f}")
    (ST / "done").write_text("all clips\n")
    _extra_start(pipeline, prompt, sheet, first, levels[ARM], on_event, st)


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1873(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
