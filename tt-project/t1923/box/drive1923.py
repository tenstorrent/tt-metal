# Task 1923 box driver: ErosMax (v1t) two-pass arms on the Momo start+end picture job, 10 s, 1344x768, every arm
# from the same start noise, one model load, raw yuv420 frames saved (no export filter here).
# Arms (per-request keys set right before the clip, as the serving worker sets them; all with PROMPT_KEYFRAMES=1,
# LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned):
#   a   3 small + 1 full, Euler in both stages, colour keep at the tree's default (fast as served)
#   a0  a with MINIMAX_H3_REFINE_COLOR=off (the colour keep taken out)
#   b   3 small + 1 full, LCM in both stages (pipeline_minimax_h3.py:5171 picks one sampler for every stage:
#       Euler small + LCM refine has no per-request key)
#   c   3 small + 2 full, Euler in both stages
#   d   3 small + 2 full, LCM (fh3p2 as served)
#   e   2 small + 2 full, LCM (fh2p2 as served)
# Order: seed-major (seed 42 for every arm, then 43, then 44). An arm's first clip of the process is not timed.
# The three step schedules need 36 + 45 + 36 = 117 AdaLN rows (<= 128), so arms may alternate; the "adaLN tables"
# lines of each clip are kept in its row. A clip that is saved is skipped by a resend (same out folder).
import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.test import ring_params

ROOT = Path(os.environ["T1923_ROOT"])
IN = Path(os.environ["T1923_IN"])
DEADLINE = float(os.environ.get("T1923_DEADLINE") or 0)  # epoch seconds: no clip starts too close to it
SEEDS = [int(s) for s in os.environ.get("T1923_SEEDS", "42,43,44").split(",")]
ARMS_ON = os.environ.get("T1923_ARMS", "a,a0,b,c,d,e").split(",")
QUIET = [os.environ.get(k, "") for k in ("QUIET_SH", "QUIET_DIR", "QUIET_TAG")]
FRAMES, H, W = 243, 768, 1344

K = "MINIMAX_H3_"
COMMON = {K + "PROMPT_KEYFRAMES": "1", K + "LOWRES_SCALE": "2/3", K + "LOWRES_UPSCALE": "learned"}
# arm: (num_inference_steps, per-request keys). A key an arm does not name is removed before its clip.
ARMS = {
    "a": (4, {K + "SAMPLER": "euler", K + "LOWRES_STEPS": "3", K + "REFINE_STEPS": "1"}),
    "a0": (4, {K + "SAMPLER": "euler", K + "LOWRES_STEPS": "3", K + "REFINE_STEPS": "1", K + "REFINE_COLOR": "off"}),
    "b": (4, {K + "SAMPLER": "lcm", K + "LOWRES_STEPS": "3", K + "REFINE_STEPS": "1", K + "REFINE_COLOR": "off"}),
    "c": (4, {K + "SAMPLER": "euler", K + "LOWRES_STEPS": "3", K + "REFINE_STEPS": "2", K + "REFINE_COLOR": "off"}),
    "d": (4, {K + "SAMPLER": "lcm", K + "LOWRES_STEPS": "3", K + "REFINE_STEPS": "2"}),
    "e": (3, {K + "SAMPLER": "lcm", K + "LOWRES_STEPS": "2", K + "REFINE_STEPS": "2"}),
}
ARM_KEYS = sorted({k for _, env in ARMS.values() for k in env} | set(COMMON))
KEEP = (
    "low-res first stage",
    "learned latent upscale",
    "refine pass",
    "denoise breakdown",
    "sampler:",
    "adaLN tables",
    "text-only prompt",
    "keyframe",
    "prompt encode",
    "presentation tokens",
    "program cache misses",
    "is ignored",
    "decod",
)


def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1923 ROW " + json.dumps(row)[:1500])


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def _host():
    clk = []
    for p in sorted(glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            clk.append(int(Path(p).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
    return {
        "load1": round(os.getloadavg()[0], 2),
        "aiclk": [min(clk), max(clk)] if clk else None,
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


def _quiet(*args):
    """The broker kit's quiet-timing marks (quiet.sh): the gate before the first timed clip, a mark at each end."""
    if all(QUIET):
        subprocess.run(["bash", QUIET[0], *args, "--dir", QUIET[1], "--tag", QUIET[2]], check=False, timeout=200)


def _clip(pipeline, prompt, picture, arm, seed, timed):
    """One clip of an arm: its keys set, the others removed, the pipeline's stage lines kept with their times."""
    steps, env = ARMS[arm]
    for k in ARM_KEYS:
        os.environ.pop(k, None)
    os.environ.update({**COMMON, **env})
    lines = []
    t0 = time.perf_counter()

    def sink(message):
        text = message.record["message"]
        if len(lines) < 60 and any(k in text for k in KEEP):
            lines.append([round(time.perf_counter() - t0, 3), text[:300]])

    before = _host()
    if timed:
        _quiet("mark", "start")
    handle = logger.add(sink, level="INFO")
    try:
        t0 = time.perf_counter()
        result = pipeline(
            prompt,
            seed=seed,
            num_inference_steps=steps,
            num_frames=FRAMES,
            height=H,
            width=W,
            image=picture,
            last_image=picture,
        )
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
    if timed:
        _quiet("mark", "end")
    after = _host()
    frames = np.asarray(result.video)
    row = {
        "arm": arm,
        "seed": seed,
        "timed": timed,
        "steps": steps,
        "env": {k: os.environ[k] for k in ARM_KEYS if k in os.environ},
        "wall_s": round(wall, 3),
        "frames": list(frames.shape),
        "dtype": str(frames.dtype),
        "sha": _sha(frames),
        "before": before,
        "after": after,
        "lines": lines,
    }
    return frames, row


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    pipeline._prepare_transformer()
    prompt = (IN / "prompt.txt").read_text().strip()
    picture = Image.open(IN / "home.png").convert("RGB")
    assert picture.size == (W, H), picture.size
    _append(
        {
            "kind": "load",
            "load_s": round(time.perf_counter() - t0, 1),
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "picture_sha": _sha(np.asarray(picture)),
            "seeds": SEEDS,
            "arms": ARMS_ON,
            "quiet": all(QUIET),
            **_host(),
        }
    )
    warm = set()  # arms that have rendered once in this process
    gated = False
    for seed in SEEDS:
        for arm in ARMS_ON:
            done = ROOT / f"done-{arm}-s{seed}.json"
            if done.exists():
                continue
            first = arm not in warm
            if (ROOT / "stop").exists() or (DEADLINE and DEADLINE - time.time() < (60 if first else 25)):
                _append({"kind": "stopped", "before": f"{arm}-s{seed}", "left_s": round(DEADLINE - time.time(), 1)})
                (ROOT / "stopped").touch()
                return
            if first and seed != SEEDS[0]:
                # a resend: the arm's first clip of this process is its seed-42 clip again, not saved, its
                # hash set beside the saved one
                saved = ROOT / f"done-{arm}-s{SEEDS[0]}.json"
                _, row = _clip(pipeline, prompt, picture, arm, SEEDS[0], False)
                row.pop("lines")
                _append({"kind": "warm", **row, "saved_sha": json.loads(saved.read_text())["sha"] if saved.exists() else None})
                warm.add(arm)
                first = False
            timed = not first
            if timed and not gated:
                _quiet("gate")
                gated = True
            frames, row = _clip(pipeline, prompt, picture, arm, seed, timed)
            warm.add(arm)
            t1 = time.perf_counter()
            tmp = ROOT / f"frames-{arm}-s{seed}.tmp.npy"
            np.save(tmp, frames)
            tmp.rename(ROOT / f"frames-{arm}-s{seed}.npy")
            row = {"kind": "clip", **row, "save_s": round(time.perf_counter() - t1, 2)}
            _append(row)
            done.write_text(json.dumps(row))
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").touch()
    _append({"kind": "done", "total_s": round(time.perf_counter() - t0, 1)})


# The serving worker's device parameters as the spec names them: ring, the fabric's default 4352 B payload,
# l1_small_size 32768, a 640 MiB trace region.
_MESHES = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1923(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1923 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
