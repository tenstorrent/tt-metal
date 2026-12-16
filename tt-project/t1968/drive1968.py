# Task 1968 box driver: ErosMax fast (v1t) clips, 10 s 1344x768, 3 small + learned upscale + 2 full forwards under LCM,
# serving's 2048-row ladder. One process, one form (T1968_FORM):
#   text   task t2va, no pictures (the start noise was on the host thread already; the low-res rows were in line)
#   voice  task ref2va, references [voice B, first picture, last picture] (both draws were in line after the encode)
# Arms, both in this process on the same inputs and noise (blocks main / thread / thread / main, seeds 42-44, a block's
# first clip untimed; fasth3_ab.plan()):
#   thread  the tree as it is (the head of task 1968)
#   main    the tree before the cut (a4828ebf596f), made from the head by one switch:
#             text:  the request noise stays on its thread, the low-res rows are cut in line in the low-res stage
#                    (the pipeline's `_draw_request_noise_beside` is called with no low-res stage)
#             voice: the request's executor runs its calls in line, where the pipeline first reads them (after the
#                    reference encode), as the tree did
# MINIMAX_H3_PROMPT_REUSE=0 (set by run1968.sh): every clip encodes its prompt, so no kept encode rides on one arm.
# Rows: rows.jsonl (row: load | clip | cut | done | failed); a clip row is a fasth3_ab.py record with the picture's
# and the sound's sha.
import hashlib
import inspect
import json
import os
import signal
import socket
import sys
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).parent))
import fasth3_ab  # noqa: E402

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import (  # noqa: E402
    MiniMaxH3Reference,
    decode_reference_audio,
)
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.test import ring_params  # noqa: E402

ROOT = Path(os.environ["T1968_ROOT"])
IN = Path(os.environ["T1968_IN"])
FORM = os.environ["T1968_FORM"]  # text | voice
VOICE = Path(os.environ["T1968_VOICE"]) if os.environ.get("T1968_VOICE") else None
DEADLINE = float(os.environ.get("T1968_DEADLINE") or 0)
FIRST_S = float(os.environ.get("T1968_FIRST_S") or 60)
SEEDS = (42, 43, 44)
FRAMES, H, W = 243, 768, 1344
STEPS = [3, 2]
K = "MINIMAX_H3_"
ENV = {
    K + "SAMPLER": "lcm",
    K + "LOWRES_SCALE": "2/3",
    K + "LOWRES_UPSCALE": "learned",
    K + "REFINE_STEPS": "2",
    K + "LOWRES_STEPS": "3",
    **({K + "PROMPT_KEYFRAMES": "1"} if FORM == "voice" else {}),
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
    "prompt encode",
    "reference",
)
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
    logger.info("T1968 ROW " + json.dumps(row)[:1200])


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


def _clip(pipeline, prompt, pictures, voice, seed):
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
        elif kind == "SectionEnd":
            sections[ev.name] = round(sections.get(ev.name, 0.0) + now - opened.pop(ev.name, now), 3)
        elif kind == "DenoiseStep":
            step_end.append(round(now - opened.get("denoising", now), 3))

    kw = dict(seed=seed, num_inference_steps=4, num_frames=FRAMES, height=H, width=W, on_event=on_event)
    if FORM == "voice":
        wave, rate = voice
        kw["references"] = [MiniMaxH3Reference(audio=wave, sample_rate=rate)] + [
            MiniMaxH3Reference(image=p, anchor=a) for p, a in zip(pictures, ("first", "last"))
        ]
    before = _host()
    handle = logger.add(sink, level="INFO")
    try:
        t0 = time.perf_counter()
        result = pipeline(prompt, **kw)
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
    frames = np.asarray(result.video)
    audio = result.audio[0]
    audio = audio.detach().cpu().float().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
    seq = getattr(pipeline, "last_seq_len", None)
    return {
        "row": "clip",
        "form": FORM,
        "seed": seed,
        "wall_s": round(wall, 3),
        "sections_s": sections,
        "step_end_s": step_end,
        "stage_steps": STEPS,
        "lowres_ran": any("low-res first stage" in m for m in lines),
        "sha": _sha(frames),
        "audio_sha": _sha(audio),
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "before": before,
        "log": lines,
        **_host(),
    }


def _inputs(picture, voice, n):
    """Pictures and voice no kept encode of this process matches: both pictures shifted by 16 * n px, the voice rolled."""
    if FORM == "text":
        return None, None
    pictures = tuple(ImageChops.offset(p, 16 * n, 0) for p in picture)
    return pictures, (voice[0].roll(16000 * n, -1), voice[1])


def _left():
    return DEADLINE - time.time() if DEADLINE else 1e9


def _stop(first, done):
    need = FIRST_S if first else 25
    why = "stop file" if (ROOT / "stop").exists() else ("deadline" if _left() < need else "")
    if why:
        _append({"row": "cut", "why": why, "left_s": round(_left(), 1), "clips": done})
    return bool(why)


# ---- the cut's arms ----------------------------------------------------------------------------------------------
RAW = {}


class _Later:
    """What submit() hands back in arm `main` of the voice form: the call runs on the thread that first asks."""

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
    if not RAW:
        RAW.update(pool=pme.ThreadPoolExecutor, beside=pme.MiniMaxH3Pipeline._draw_request_noise_beside)
    pme.ThreadPoolExecutor = RAW["pool"]
    pme.MiniMaxH3Pipeline._draw_request_noise_beside = RAW["beside"]
    if name == "thread":
        return
    if FORM == "text":

        def beside_without_rows(self, *args, **kwargs):  # the noise on its thread, no low-res rows drawn there
            if "lowres" in kwargs:
                return RAW["beside"](self, *args, **{**kwargs, "lowres": None})
            return RAW["beside"](self, *args[:-1], None)

        pme.MiniMaxH3Pipeline._draw_request_noise_beside = beside_without_rows
    else:
        pme.ThreadPoolExecutor = (
            lambda n, prefix="": _InLine() if prefix == "h3_request_noise" else RAW["pool"](n, prefix)
        )


def _run_ab(pipeline, prompt, picture, voice):
    assert "_draw_request_noise_beside" in inspect.getsource(pme.MiniMaxH3Pipeline.__call__), "the tree has no cut"
    arms = {"main": STEPS, "thread": STEPS}
    order = [dict(c, round=1) for c in fasth3_ab.plan(arms, SEEDS)]
    order += [dict(c, round=2) for c in fasth3_ab.plan(dict(reversed(arms.items())), SEEDS)[1:]]
    for n, clip in enumerate(order):
        if _stop(n == 0, n):
            return
        timed = clip["kind"] == "timed"
        # a timed clip's inputs are its round's and seed's; an untimed clip has inputs of its own
        shift = 10 * clip["round"] + clip["seed"] - 41 if timed else 100 + n
        _arm(clip["arm"])
        pictures, wave = _inputs(picture, voice, shift)
        row = _clip(pipeline, prompt, pictures, wave, clip["seed"])
        assert row["lowres_ran"], "the low-res stage did not run: not the served recipe"
        _append({**row, **clip, "shift": shift, "n": n})
    _arm("thread")


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    text = FORM == "text"
    parts = (
        ("transformer", "text_encoder", "vae", "audio_vae")
        if text
        else ("transformer_ref", "text_encoder", "vae", "audio_vae")
    )
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir(*parts),
        task="t2va" if text else "ref2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    if text:
        pipeline._prepare_transformer()
    ladder = _serve_ladder(pipeline)
    prompt = (IN / "prompt.txt").read_text().strip() + (TAIL if text else "")
    if text:
        picture, voice = None, None
    else:
        picture = tuple(Image.open(IN / n).convert("RGB") for n in ("first.jpg", "last.jpg"))
        assert all(x.size == (W, H) for x in picture), [x.size for x in picture]
        voice = decode_reference_audio(str(VOICE))
        assert int(voice[1]) == 32000, voice[1]
    _append(
        {
            "row": "load",
            "form": FORM,
            "ladder_near": [r for r in ladder if 75000 <= r <= 84000],
            "ladder_len": len(ladder),
            "load_s": round(time.perf_counter() - t0, 2),
            "host": socket.gethostname(),
            "torch_threads": torch.get_num_threads(),
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "prompt_reuse": os.environ.get("MINIMAX_H3_PROMPT_REUSE"),
            **_host(),
        }
    )
    _run_ab(pipeline, prompt, picture, voice)
    (ROOT / "done").touch()
    _append({"row": "done", "total_s": round(time.perf_counter() - t0, 2), **_host()})


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1968(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception:
        _append({"row": "failed", "error": traceback.format_exc()[-1500:]})
        logger.error("T1968 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
