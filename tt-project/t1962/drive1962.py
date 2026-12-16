# Task 1962 box driver: ErosMax fast (v1t) plain first + last clips, 10 s 1344x768, 3 small + learned upscale + 2 full
# forwards under LCM, serving's 2048-row ladder, the long prompt (the full forward lands on rung 79872). One process.
# T1962_MODE:
#   ab    (default) the request's start noise drawn on a host thread beside the prompt encode (arm `thread`, the tree
#         as it is) against the same code with the draw and the low-res cut made in line on the main thread, after
#         the encode and in the low-res stage, as the tree did before the cut (arm `main`). Both in this process on
#         the same inputs and noise. Order from fasth3_ab.plan(): round 1 main then thread, round 2 thread then main
#         (the second block of a round repeats the first block's pictures, so its picture encode is a kept one: each
#         arm has one block of each kind). A block's first clip is untimed.
#   prof  2 untimed clips, then seeds 42-44 with host timers around the pipeline's steps (prof-s<seed>.json), then two
#         clips under a stack sampler (samp-s<seed>.json).
# To compare another cut: give _arm() its two arms and name them in _run_ab().
# Rows: rows.jsonl (row: load | clip | cut | done | failed); a clip row is a fasth3_ab.py record.
import hashlib
import inspect
import json
import os
import signal
import socket
import sys
import threading
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn
from loguru import logger
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).parent))
import fasth3_ab  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3 import transformer_minimax_h3 as tmod  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.test import ring_params  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ROOT = Path(os.environ["T1962_ROOT"])
IN = Path(os.environ["T1962_IN"])
MODE = os.environ.get("T1962_MODE", "ab")  # T1962_DRIVER_MODES: prof | ab
DEADLINE = float(os.environ.get("T1962_DEADLINE") or 0)
FIRST_S = float(os.environ.get("T1962_FIRST_S") or 60)
SEEDS = (42, 43, 44)
FRAMES, H, W = 243, 768, 1344
STEPS = [3, 2]
K = "MINIMAX_H3_"
ENV = {
    K + "PROMPT_KEYFRAMES": "1",
    K + "SAMPLER": "lcm",
    K + "LOWRES_SCALE": "2/3",
    K + "LOWRES_UPSCALE": "learned",
    K + "REFINE_STEPS": "2",
    K + "LOWRES_STEPS": "3",
}
KEEP = (
    "packed sequence",
    "low-res first stage",
    "learned latent upscale",
    "refine pass",
    "denoise breakdown",
    "sampler:",
    "adaLN tables",
    "program cache misses",
    "is ignored",
    "does not run",
)
KEYS_AT = (0, 8, 24, 120, 242)
TAIL = (
    " The room behind her stays exactly as it is: the shelf with plush toys and figurines keeps every item in place,"
    " the string lights glow steadily without flickering, the posters on the wall stay sharp and readable, and the"
    " pastel bedding and pillows do not move. Her hair falls naturally over her shoulders and sways only slightly as"
    " she moves; individual strands stay crisp. Her oversized hoodie keeps its soft fabric texture and its folds"
    " follow her arms. Her face keeps the same features throughout: the same eyes, the same smile, natural skin"
    " texture with soft indoor lighting from the monitor in front of her and warm light from the lamps behind."
    " The camera does not move, zoom or refocus. Colors stay constant from the first frame to the last, with no"
    " brightness shifts, no added saturation and no flashes. Motion is smooth and natural at normal speed."
)


def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1962 ROW " + json.dumps(row)[:1200])


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def _host():
    clk = []
    for p in sorted(glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            clk.append(int(Path(p).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return {**fasth3_ab.host_state(), "aiclk": [min(clk), max(clk)] if clk else None}


def _serve_ladder(pipeline):
    # what serving does after its load: 2048-row steps between the tree's buckets (untraced denoise only)
    ladder, step = pipeline.bucket_ladder, 2048
    assert pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length, "not serving's form"
    assert not step % (pipeline.sp_factor * 32)
    top = min(131072, ladder[-1])
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))
    return list(pipeline.bucket_ladder)


# ---- host timers (prof) ----------------------------------------------------------------------------------------
EVENTS, T0, MISSING = [], [0.0], []


def _timed(name, call, floor=0.0):
    def run(*a, **k):
        t = time.perf_counter()
        try:
            return call(*a, **k)
        finally:
            d = time.perf_counter() - t
            if d >= floor:
                EVENTS.append((name, round(t - T0[0], 5), round(d, 5), threading.current_thread().name[:12]))

    return run


def _wrap(owner, attr, floor=0.0):
    """Times owner.attr (a module's function or a class's method, static method or other descriptor)."""
    name = f"{getattr(owner, '__name__', owner)}.{attr}".split(".", 1)[-1] if inspect.ismodule(owner) else attr
    try:
        raw = inspect.getattr_static(owner, attr)
    except AttributeError:
        MISSING.append(f"{getattr(owner, '__name__', owner)}.{attr}")
        return
    if inspect.ismodule(owner):
        setattr(owner, attr, _timed(name, raw, floor))
    elif isinstance(raw, staticmethod):
        setattr(owner, attr, staticmethod(_timed(name, raw.__func__, floor)))
    elif isinstance(raw, classmethod):
        MISSING.append(f"{owner.__name__}.{attr} (class method)")
    else:

        def method(self, *a, **k):
            return _timed(name, raw.__get__(self, type(self)), floor)(*a, **k)

        setattr(owner, attr, method)


def _install_timers(pipeline):
    P = pme.MiniMaxH3Pipeline
    for attr in (
        "_denoise",
        "_denoise_lowres",
        "_denoise_refine",
        "_lowres_stage",
        "_learned_upscale",
        "_refine_noise",
        "_before_denoise",
        "_condition_video_buffer",
        "_device_metadata",
        "_pad_host_rows",
    ):
        _wrap(P, attr)
    for attr in ("local_device_to_torch", "build_packed_sequence", "lowres_noise_rows", "lowres_handoff_rows"):
        _wrap(pme, attr)
    _wrap(pme, "draw_request_latents")
    for cls in [c for c in vars(tmod).values() if inspect.isclass(c) and "block_stack" in vars(c)]:
        for attr in ("forward", "prologue", "block_stack", "epilogue", "prepare_static_sources"):
            _wrap(cls, attr)
    for attr in ("lcm_step", "scale_noise"):
        _wrap(MiniMaxH3Scheduler, attr)
    held = getattr(pipeline, "_tt_video", None)
    if held is not None:
        _wrap(type(held), "update")
    else:
        MISSING.append("pipeline._tt_video")
    _wrap(torch, "randn", 0.001)
    for attr in ("synchronize_device", "to_torch", "from_torch"):
        _wrap(ttnn, attr, 0.0005)
    # the timers' own cost, a bucket of its own: one timed no-op call
    noop = _timed("noop", lambda: None)
    t = time.perf_counter()
    for _ in range(20000):
        noop()
    per_call = (time.perf_counter() - t) / 20000
    del EVENTS[:]
    return per_call


class _Sampler(threading.Thread):
    """The main thread's stack every 2 ms; a sample carries the time since the one before (a call that holds the GIL
    delays the sample, and its time goes to the stack seen right after it)."""

    def __init__(self, tid):
        super().__init__(name="t1962-sampler", daemon=True)
        self.tid, self.halt, self.stacks, self.samples = tid, threading.Event(), {}, []

    def run(self):
        last = time.perf_counter()
        while not self.halt.is_set():
            time.sleep(0.002)
            now, f, stack = time.perf_counter(), sys._current_frames().get(self.tid), []
            while f is not None and len(stack) < 40:
                co = f.f_code
                stack.append(f"{co.co_filename.rsplit('/', 1)[-1]}:{co.co_name}:{f.f_lineno}")
                if co.co_name == "__call__" and co.co_filename.endswith("pipeline_minimax_h3.py"):
                    break
                f = f.f_back
            key = self.stacks.setdefault(tuple(stack), len(self.stacks))
            self.samples.append((round(last - T0[0], 4), round(now - last, 4), key))
            last = now


# ---- clips -----------------------------------------------------------------------------------------------------
def _clip(pipeline, prompt, pictures, seed):
    os.environ.update(ENV)
    lines, sections, opened, step_end = [], {}, {}, []

    def sink(message):
        text = message.record["message"]
        if len(lines) < 80 and (fasth3_ab.keep(text) or any(k in text for k in KEEP)):
            lines.append(text[:300])

    def on_event(ev):
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            opened[ev.name] = now
            EVENTS.append((f"section:{ev.name}:start", round(now - T0[0], 5), 0.0, "main"))
        elif kind == "SectionEnd":
            sections[ev.name] = round(sections.get(ev.name, 0.0) + now - opened.pop(ev.name, now), 3)
            EVENTS.append((f"section:{ev.name}:end", round(now - T0[0], 5), 0.0, "main"))
        elif kind == "DenoiseStep":
            step_end.append(round(now - opened.get("denoising", now), 3))
            EVENTS.append(("step:end", round(now - T0[0], 5), 0.0, "main"))

    before = _host()
    handle = logger.add(sink, level="INFO")
    del EVENTS[:]
    try:
        T0[0] = t0 = time.perf_counter()
        result = pipeline(
            prompt,
            seed=seed,
            num_inference_steps=4,
            num_frames=FRAMES,
            height=H,
            width=W,
            on_event=on_event,
            image=pictures[0],
            last_image=pictures[1],
        )
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
    frames = np.asarray(result.video)
    audio = result.audio[0]
    audio = audio.detach().cpu().float().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
    seq = getattr(pipeline, "last_seq_len", None)
    row = {
        "row": "clip",
        "seed": seed,
        "wall_s": round(wall, 3),
        "sections_s": sections,
        "step_end_s": step_end,
        "stage_steps": STEPS,
        "sha": _sha(frames),
        "audio_sha": _sha(audio),
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "before": before,
        "log": lines,
        **_host(),
    }
    return frames, audio, result, row


def _export(result, frames, audio, tag):
    np.save(ROOT / f"ykeys-{tag}.npy", np.ascontiguousarray(frames[list(KEYS_AT), :H, :]))
    np.save(ROOT / f"audio-{tag}.npy", audio)
    part = ROOT / f"clip-{tag}.part.mp4"
    export_video_audio_yuv(
        np.ascontiguousarray(frames),
        str(part),
        fps=24,
        audio=Audio(waveform=result.audio[0], sampling_rate=int(result.sampling_rate)),
    )
    part.rename(ROOT / f"clip-{tag}.mp4")


def _pictures(picture, n):
    return ImageChops.offset(picture, 16 * n, 0), ImageChops.offset(picture, 16 * n + 8, 0)


def _left():
    return DEADLINE - time.time() if DEADLINE else 1e9


def _stop(first, done):
    need = FIRST_S if first else 25
    why = "stop file" if (ROOT / "stop").exists() else ("deadline" if _left() < need else "")
    if why:
        _append({"row": "cut", "why": why, "left_s": round(_left(), 1), "clips": done})
    return bool(why)


# ---- the cut's arms (ab) ---------------------------------------------------------------------------------------
RAW = {}


class _Later:
    """What submit() hands back in arm `main`: the call runs on the thread that first asks for its result."""

    def __init__(self, call):
        self.call, self.value, self.ran = call, None, False

    def result(self, timeout=None):
        if not self.ran:
            self.value, self.ran = self.call(), True
        return self.value


class _InLine:
    def submit(self, fn, *args, **kwargs):
        return _Later(lambda: fn(*args, **kwargs))

    def shutdown(self, wait=True):
        pass


def _arm(name):
    """main: the request's noise is drawn where the pipeline first reads it (after the prompt encode) and the low-res
    rows are cut in the low-res stage, both on the main thread (the tree before the cut). thread: the tree as it is.
    Only the executor named h3_request_noise is replaced: the refine noise keeps its thread in both arms."""
    if not RAW:
        RAW.update(pool=pme.ThreadPoolExecutor)
    if name == "thread":
        pme.ThreadPoolExecutor = RAW["pool"]
        return
    pme.ThreadPoolExecutor = lambda n, prefix="": _InLine() if prefix == "h3_request_noise" else RAW["pool"](n, prefix)


def _run_ab(pipeline, prompt, picture):
    assert "h3_request_noise" in inspect.getsource(pme.MiniMaxH3Pipeline.__call__), "the tree has no cut to compare"
    arms = {"main": STEPS, "thread": STEPS}
    order = [dict(c, round=1) for c in fasth3_ab.plan(arms, SEEDS)]
    order += [dict(c, round=2) for c in fasth3_ab.plan(dict(reversed(arms.items())), SEEDS)[1:]]
    for n, clip in enumerate(order):
        if _stop(n == 0, n):
            return
        timed = clip["kind"] == "timed"
        # a timed clip's pictures are its round's and seed's; an untimed clip has pictures of its own
        shift = 10 * clip["round"] + clip["seed"] - 41 if timed else 100 + n
        _arm(clip["arm"])
        frames, audio, result, row = _clip(pipeline, prompt, _pictures(picture, shift), clip["seed"])
        _append({**row, **clip, "shift": shift, "n": n})
        if timed and os.environ.get("T1962_EXPORT") == "1":
            _export(result, frames, audio, f"{clip['arm']}-r{clip['round']}-s{clip['seed']}")
        del frames, audio, result
    _arm("thread")


def _run_prof(pipeline, prompt, picture):
    order = [("warm", 41, 100), ("warm", 41, 101)] + [("timers", s, s - 41) for s in SEEDS]
    order += [("sampler", 42, 21), ("sampler", 43, 22)]
    per_call = None
    for n, (kind, seed, shift) in enumerate(order):
        if _stop(n == 0, n):
            return
        if kind == "timers" and per_call is None:
            per_call = _install_timers(pipeline)
            _append({"row": "timers", "per_call_s": per_call, "missing": MISSING})
        sampler = _Sampler(threading.main_thread().ident) if kind == "sampler" else None
        if sampler:
            sampler.start()
        frames, audio, result, row = _clip(pipeline, prompt, _pictures(picture, shift), seed)
        if sampler:
            sampler.halt.set()
            sampler.join()
            stacks = [list(s) for s, _ in sorted(sampler.stacks.items(), key=lambda kv: kv[1])]
            (ROOT / f"samp-{n}-s{seed}.json").write_text(json.dumps({"stacks": stacks, "samples": sampler.samples}))
        if kind != "warm":
            (ROOT / f"prof-{n}-{kind}-s{seed}.json").write_text(json.dumps({"events": list(EVENTS), "row": row}))
        _append({**row, "arm": kind, "kind": "warm" if kind == "warm" else "timed", "shift": shift, "n": n})
        del frames, audio, result


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    parts = ("transformer", "text_encoder", "vae", "audio_vae")
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir(*parts), task="t2va", vae_output_type="yuv420", warmup=False
    )
    pipeline._prepare_transformer()
    ladder = _serve_ladder(pipeline)
    prompt = (IN / "prompt.txt").read_text().strip() + TAIL
    picture = Image.open(IN / "home.png").convert("RGB")
    assert picture.size == (W, H), picture.size
    _append(
        {
            "row": "load",
            "mode": MODE,
            "ladder_near": [r for r in ladder if 75000 <= r <= 84000],
            "ladder_len": len(ladder),
            "load_s": round(time.perf_counter() - t0, 2),
            "host": socket.gethostname(),
            "torch_threads": torch.get_num_threads(),
            **_host(),
        }
    )
    {"prof": _run_prof, "ab": _run_ab}[MODE](pipeline, prompt, picture)
    (ROOT / "done").touch()
    _append({"row": "done", "total_s": round(time.perf_counter() - t0, 2), **_host()})


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1962(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception:
        _append({"row": "failed", "error": traceback.format_exc()[-1500:]})
        logger.error("T1962 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
