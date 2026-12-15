# Task 1936 box driver: ErosMax fast (v1t) recipe and sampler arms on the Momo start+end picture job, 10 s, 1344x768,
# every arm from the same start noise, one model load, raw yuv420 frames saved (no export filter here).
# From tt-project/t1923/box/drive1923.py. Arms (per-request keys set right before the clip, as the serving worker
# sets them; all with PROMPT_KEYFRAMES=1, LOWRES_SCALE=2/3):
#   base            3 small + 1 full, Euler, learned latent upscale, refine from denoise 0.3 (fast as served)
#   samp-euler-lcm  base with LCM on the full-size pass only   (driver-side: MINIMAX_H3_SAMPLER is set for the call of
#   samp-lcm-euler  LCM on the small pass, Euler on the full    pipeline._denoise_refine, which reads it when called)
#   samp-lcm        LCM on both (arm b of task 1923 with the colour keep at its default), the check of samp-lcm-euler
#   noise-lo / -hi  MINIMAX_H3_REFINE_DENOISE 0.2 / 0.4
#   upscale-plain   MINIMAX_H3_LOWRES_UPSCALE=trilinear
#   refine3         MINIMAX_H3_REFINE_STEPS=3 (costs seconds)
#   noise-held      own arm: the full-size pass's fresh noise is one latent frame's draw repeated over all latent
#                   frames (driver-side wrap of pipeline._refine_noise); audio noise as drawn
#   full            quality reference, not an arm: 8 small + 3 full, LCM
# Order: seed-major. Nothing here is a seconds row: the schedules need more than 128 AdaLN rows together, so tables
# are rewritten between arms, and no clip is timed. A clip that is saved is skipped by a resend (same out folder);
# a resend renders base of the first seed once more, unsaved, and sets its hash beside the saved one.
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

ROOT = Path(os.environ["T1936_ROOT"])
IN = Path(os.environ["T1936_IN"])
DEADLINE = float(os.environ.get("T1936_DEADLINE") or 0)  # epoch seconds: no clip starts too close to it
SEEDS = [int(s) for s in os.environ.get("T1936_SEEDS", "42,43,44").split(",")]
ARMS_ON = os.environ.get("T1936_ARMS", "base").split(",")
QUIET = [os.environ.get(k, "") for k in ("QUIET_SH", "QUIET_DIR", "QUIET_TAG")]
FRAMES, H, W = 243, 768, 1344

K = "MINIMAX_H3_"
X = "T1936_X_"  # the driver's own keys, read by the two wraps below
COMMON = {K + "PROMPT_KEYFRAMES": "1", K + "LOWRES_SCALE": "2/3", K + "LOWRES_UPSCALE": "learned"}
BASE = {K + "SAMPLER": "euler", K + "LOWRES_STEPS": "3", K + "REFINE_STEPS": "1"}
# arm: (num_inference_steps, per-request keys). A key an arm does not name is removed before its clip.
ARMS = {
    "base": (4, BASE),
    "samp-euler-lcm": (4, {**BASE, X + "REFINE_SAMPLER": "lcm"}),
    "samp-lcm-euler": (4, {**BASE, K + "SAMPLER": "lcm", X + "REFINE_SAMPLER": "euler"}),
    "samp-lcm": (4, {**BASE, K + "SAMPLER": "lcm"}),
    "noise-lo": (4, {**BASE, K + "REFINE_DENOISE": "0.2"}),
    "noise-hi": (4, {**BASE, K + "REFINE_DENOISE": "0.4"}),
    "upscale-plain": (4, {**BASE, K + "LOWRES_UPSCALE": "trilinear"}),
    "refine3": (4, {**BASE, K + "REFINE_STEPS": "3"}),
    "noise-held": (4, {**BASE, X + "NOISE_HELD": "1"}),
    "full": (11, {K + "SAMPLER": "lcm", K + "LOWRES_STEPS": "8", K + "REFINE_STEPS": "3"}),
}
ARM_KEYS = sorted({k for _, env in ARMS.values() for k in env} | set(COMMON))
KEEP = (
    "low-res first stage",
    "learned latent upscale",
    "refine pass",
    "T1936 ",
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
    logger.info("T1936 ROW " + json.dumps(row)[:1500])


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


def _wrap(pipeline):
    """The two driver-side arms that have no key in the tree: a sampler for the full-size pass alone, and the
    full-size pass's fresh noise held over the latent frames."""
    refine, noise = pipeline._denoise_refine, pipeline._refine_noise

    def denoise_refine(*args, **kwargs):
        want = os.environ.get(X + "REFINE_SAMPLER")
        if not want:
            return refine(*args, **kwargs)
        small = os.environ.get(K + "SAMPLER")
        os.environ[K + "SAMPLER"] = want
        logger.info(f"T1936 full-size pass sampler: {want} (small pass: {small})")
        try:
            return refine(*args, **kwargs)
        finally:
            if small is None:
                os.environ.pop(K + "SAMPLER", None)
            else:
                os.environ[K + "SAMPLER"] = small

    def refine_noise(seed, num_latent_frames, *args, **kwargs):
        video, audio = noise(seed, num_latent_frames, *args, **kwargs)
        if os.environ.get(X + "NOISE_HELD"):
            shape = video.shape
            tokens = shape[-2] // num_latent_frames
            assert tokens * num_latent_frames == shape[-2], (shape, num_latent_frames)
            frames = video.reshape(*shape[:-2], num_latent_frames, tokens, shape[-1])
            video = frames[..., 1:2, :, :].expand_as(frames).reshape(shape).contiguous()
            logger.info(f"T1936 refine noise held: latent frame 1 of {num_latent_frames} repeated, rows {list(shape)}")
        return video, audio

    pipeline._denoise_refine = denoise_refine
    pipeline._refine_noise = refine_noise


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
    _wrap(pipeline)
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
    check = ROOT / f"done-base-s{SEEDS[0]}.json"
    if check.exists() and not (ROOT / "done").exists():
        # a resend: base of the first seed once more, unsaved, its hash beside the saved one (does a clip repeat
        # bit for bit across processes on this box)
        _, row = _clip(pipeline, prompt, picture, "base", SEEDS[0], False)
        row.pop("lines")
        _append({"kind": "repeat", **row, "saved_sha": json.loads(check.read_text())["sha"]})
    for seed in SEEDS:
        for arm in ARMS_ON:
            done = ROOT / f"done-{arm}-s{seed}.json"
            if done.exists():
                continue
            if (ROOT / "stop").exists() or (DEADLINE and DEADLINE - time.time() < 75):
                _append({"kind": "stopped", "before": f"{arm}-s{seed}", "left_s": round(DEADLINE - time.time(), 1)})
                (ROOT / "stopped").touch()
                return
            frames, row = _clip(pipeline, prompt, picture, arm, seed, False)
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
def test_t1936(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1936 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
