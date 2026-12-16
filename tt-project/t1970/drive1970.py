# Task 1970 box driver: ErosMax fast (v1t) plain first + last clips, 10 s 1344x768, serving's 2048-row ladder, the
# long prompt. One process renders one tree (T1970_ARM: before = ltx-rt d2770f22abba, after = the task's head); the
# job runs it once per tree (run1970.sh). Recipes, in this order, each a block (T1970_RECIPES, comma list):
#   euler  3 small + learned upscale + 1 full forward, Euler: what serving gives users on quality 'fast'
#          (SAMPLER=euler, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, LOWRES_STEPS=3, REFINE_STEPS=1, PROMPT_KEYFRAMES=1)
#   lcm    3 small + 2 full forwards, LCM, MINIMAX_H3_LCM_DEVICE_STEP=1 (the test recipe of the earlier 8.0 s rows)
# A block: untimed clips with pictures of their own (2 in a process's first block, 1 later), then seeds 42-44 on
# fresh pictures, then the same three again (their picture encode is a kept one). Same pictures, prompt and seeds in
# both processes, so a clip's sha256 (frames, sound) is compared across the trees. A block starts only with time left
# for all of it. Rows: rows.jsonl (row: load | clip | cut | done | failed); a clip row is a fasth3_ab.py record.
import hashlib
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
from loguru import logger
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).parent))
import fasth3_ab  # noqa: E402

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.test import ring_params  # noqa: E402

ROOT = Path(os.environ["T1970_ROOT"])
IN = Path(os.environ["T1970_IN"])
ARM = os.environ["T1970_ARM"]
RECIPES = [r for r in os.environ.get("T1970_RECIPES", "euler,lcm").split(",") if r]
DEADLINE = float(os.environ.get("T1970_DEADLINE") or 0)
SEEDS = (42, 43, 44)
FRAMES, H, W = 243, 768, 1344
K = "MINIMAX_H3_"
COMMON = {
    K + "PROMPT_KEYFRAMES": "1",
    K + "LOWRES_SCALE": "2/3",
    K + "LOWRES_UPSCALE": "learned",
    K + "LOWRES_STEPS": "3",
}
# recipe: (keys, forwards a stage, pictures' shift base, seconds a clip for the time check)
RECIPE = {
    "euler": ({K + "SAMPLER": "euler", K + "REFINE_STEPS": "1"}, [3, 1], 10, 7.5),
    "lcm": ({K + "SAMPLER": "lcm", K + "REFINE_STEPS": "2", K + "LCM_DEVICE_STEP": "1"}, [3, 2], 20, 9.5),
}
OURS = [K + k for k in ("SAMPLER", "REFINE_STEPS", "LCM_DEVICE_STEP", "KEYFRAME_REUSE", "PROMPT_REUSE")]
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
    "kept",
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
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(), **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1970 ROW " + json.dumps(row)[:1200])


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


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


def _clip(pipeline, prompt, pictures, seed, recipe):
    for k in OURS:
        os.environ.pop(k, None)
    os.environ.update(COMMON)
    os.environ.update(RECIPE[recipe][0])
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
            sections[ev.name] = round(sections.get(ev.name, 0.0) + now - opened.pop(ev.name, now), 4)
        elif kind == "DenoiseStep":
            step_end.append(round(now - opened.get("denoising", now), 4))

    before = _host()
    handle = logger.add(sink, level="INFO")
    try:
        t0 = time.perf_counter()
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
    return {
        "row": "clip",
        "seed": seed,
        "wall_s": round(wall, 4),
        "sections_s": sections,
        "step_end_s": step_end,
        "stage_steps": RECIPE[recipe][1],
        "sha": _sha(frames),
        "audio_sha": _sha(audio),
        "shape": list(frames.shape),
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "before": before,
        "log": lines,
        **_host(),
    }


def _pictures(picture, n):
    return ImageChops.offset(picture, 16 * n, 0), ImageChops.offset(picture, 16 * n + 8, 0)


def _left():
    return DEADLINE - time.time() if DEADLINE else 1e9


def _blocks(pipeline, prompt, picture):
    n = 0
    for recipe in RECIPES:
        _, _, base, per = RECIPE[recipe]
        warm = 2 if n == 0 else 1
        order = [("warm", SEEDS[0], 100 + base + i, "own") for i in range(warm)]
        order += [("timed", s, base + s - 41, "fresh") for s in SEEDS] + [
            ("timed", s, base + s - 41, "kept") for s in SEEDS
        ]
        need = per * len(order) + (45 if n == 0 else 5)
        if (ROOT / "stop").exists() or _left() < need:
            why = "stop file" if (ROOT / "stop").exists() else "deadline"
            _append(
                {"row": "cut", "why": why, "left_s": round(_left(), 1), "need_s": need, "recipe": recipe, "clips": n}
            )
            return why == "deadline" and n > 0  # a later block with no time left is left out, the job is whole
        for kind, seed, shift, pictures in order:
            if (ROOT / "stop").exists():
                _append({"row": "cut", "why": "stop file", "left_s": round(_left(), 1), "recipe": recipe, "clips": n})
                return False
            row = _clip(pipeline, prompt, _pictures(picture, shift), seed, recipe)
            _append(
                {
                    **row,
                    "arm": f"{ARM}-{recipe}",
                    "tree": ARM,
                    "recipe": recipe,
                    "kind": kind,
                    "pictures": pictures,
                    "shift": shift,
                    "n": n,
                }
            )
            n += 1
        _append({"row": "block", "recipe": recipe, "clips": n})
    return True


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
            "arm": ARM,
            "module": pme.__file__,
            "threaded": hasattr(pme, "request_pictures"),
            "recipes": RECIPES,
            "ladder_len": len(ladder),
            "load_s": round(time.perf_counter() - t0, 2),
            "host": socket.gethostname(),
            "torch_threads": torch.get_num_threads(),
            **_host(),
        }
    )
    if _blocks(pipeline, prompt, picture):
        (ROOT / "done").touch()
    _append(
        {
            "row": "done" if (ROOT / "done").exists() else "ended",
            "total_s": round(time.perf_counter() - t0, 2),
            **_host(),
        }
    )


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1970(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception:
        _append({"row": "failed", "error": traceback.format_exc()[-1500:]})
        logger.error("T1970 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
