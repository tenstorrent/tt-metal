# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t808 device driver (copied into the tree for one device job, removed after; never committed to the code branch).

10Eros-Max as test_t789_drive.py runs it (task t2va, yuv420, warmup off, 1344x768, dense), one clip length and one
forward count per process. An arm is "0" (the default schedule), "<k>t" (MINIMAX_H3_LOWRES_STEPS=k with the
pipeline's own trilinear hand-off) or "<k>u" (the same k with the learned x2 upscale of the clean low-res latent in
place of the trilinear one). The upscaler takes minutes per clip on the host, so it never runs here, where the
device would sit idle: a "t" gen saves the clean low-res latent it hands over (T808_LAT/lowres_<stem>.npy,
normalized, (1, 24, T, h, w)), upscale808.py turns each one into up_<stem>.npy between two jobs, and a "u" gen
loads that file at the hand-off. The "u" record holds how far this gen's own low-res latent is from the saved one
the upscale was made from ("lowres_pcc": 1.0 = the same latent, so the precomputed upscale is this gen's upscale).
A "u" gen's wall time therefore lacks the upscaler: its host time is measured apart and added as its own stage.

Gens: the warm-ups of test_t789_drive.py (seed 0, 4 forwards: k=0 until two walls agree, the same at low
resolution, one more k=0), then the timed cells: for seed, for arm in T808_ARMS order ("0" only for the first
T808_BASE_SEEDS seeds). Each gen is a line of results.jsonl; a timed gen leaves <arm>/t2v_fox_s<seed>.mp4 and
.audio.npy. A rerun skips the cells already timed; `done` marks the plan complete. No gen starts that would run
past T808_DEADLINE, except the first.
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["T808_OUT"])
LAT = Path(os.environ["T808_LAT"])
FRAMES = int(os.environ["T808_FRAMES"])
FORWARDS = int(os.environ.get("T808_FORWARDS", "8"))
ARMS = os.environ.get("T808_ARMS", "2t,5t,0").split(",")
SEEDS = int(os.environ.get("T808_SEEDS", "5"))
BASE_SEEDS = int(os.environ.get("T808_BASE_SEEDS", str(SEEDS)))
MAX_WARM = int(os.environ.get("T808_MAX_WARM", "3"))
WARM_FORWARDS = int(os.environ.get("T808_WARM_FORWARDS", "4"))
DEADLINE = float(os.environ["T808_DEADLINE"])  # epoch: no gen but the first starts that would run past it
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = ("denoise breakdown", "VAE decode profile", "packed sequence", "program cache misses", "low-res first stage")

_TRILINEAR = pm.lowres_handoff_rows
_HANDOFF: dict = {}  # the running gen's arm kind ("t" or "u"), its latent file stem, and what the hand-off measured


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _stem(forwards, k, seed):
    return f"f{forwards}_k{k}_s{seed}_n{FRAMES}"


def _handoff(lowres_rows, noise_rows, sigma, frames, height, width, channels, patch_size, lowres_height, lowres_width):
    """pipeline_minimax_h3.lowres_handoff_rows for the running gen: "t" saves the clean low-res latent and hands
    over as the pipeline does; "u" hands over the saved learned upscale of that latent, re-noised the same way."""
    kind, stem = _HANDOFF.get("kind"), _HANDOFF.get("stem")
    args = (lowres_rows, noise_rows, sigma, frames, height, width, channels, patch_size, lowres_height, lowres_width)
    if kind not in ("t", "u"):
        return _TRILINEAR(*args)
    t0 = time.perf_counter()
    lowres = pm.unpatchify_video_tokens(lowres_rows, frames, lowres_height, lowres_width, channels, patch_size)
    if kind == "t":
        np.save(LAT / f"lowres_{stem}.npy", lowres.float().cpu().numpy())
        rows = _TRILINEAR(*args)
    else:
        saved = torch.from_numpy(np.load(LAT / f"lowres_{stem}.npy"))
        upscaled = torch.from_numpy(np.load(LAT / f"up_{stem}.npy"))
        assert upscaled.shape == (1, channels, frames, height, width), tuple(upscaled.shape)
        own = lowres.float().cpu()
        _HANDOFF["lowres_pcc"] = round(float(torch.corrcoef(torch.stack([own.flatten(), saved.flatten()]))[0, 1]), 6)
        _HANDOFF["lowres_max_abs"] = round(float((own - saved).abs().max()), 5)
        rows = (1.0 - sigma) * pm.patchify_video_latents(upscaled.to(noise_rows.dtype), patch_size) + sigma * noise_rows
    _HANDOFF.update(sigma=round(float(sigma), 5), handoff_s=round(time.perf_counter() - t0, 4))
    return rows


def _gen(pipeline, seed, forwards, arm):
    k, kind = (int(arm[:-1]), arm[-1]) if arm != "0" else (0, None)
    if k:
        os.environ[pm.LOWRES_STEPS_ENV] = str(k)
    else:
        os.environ.pop(pm.LOWRES_STEPS_ENV, None)
    os.environ.pop(pm.LOWRES_SCALE_ENV, None)
    _HANDOFF.clear()
    _HANDOFF.update(kind=kind, stem=_stem(forwards, k, seed))
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: any(key in r["message"] for key in KEEP),
    )
    try:
        t0 = time.perf_counter()
        out = pipeline(
            PROMPT,
            seed=seed,
            num_frames=FRAMES,
            height=768,
            width=1344,
            num_inference_steps=forwards + 1,
            on_event=on_event,
        )
        t1 = time.perf_counter()
    finally:
        logger.remove(sink)
    open_, dur, start, steps = {}, {}, {}, []
    for name_kind, name, t in ev:
        if name_kind == "SectionStart":
            open_[name] = t
            start.setdefault(name, t)
        elif name_kind == "SectionEnd" and name in open_:
            dur[name] = dur.get(name, 0.0) + t - open_.pop(name)
        elif name_kind == "DenoiseStep":
            steps.append(t)
    den = start.get("denoising", t0)
    rec = {
        "wall_s": round(t1 - t0, 4),
        "sections_s": {key: round(v, 4) for key, v in dur.items()},
        "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
        "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
        "log": lines,
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
        "k": k,
        "handoff": {key: v for key, v in _HANDOFF.items() if key not in ("kind", "stem")},
    }
    return out, rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t808(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    LAT.mkdir(parents=True, exist_ok=True)
    log = OUT / "results.jsonl"
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    have = {(r["seed"], r["arm"]) for r in recs if r["kind"] == "timed" and r["forwards"] == FORWARDS}
    todo = [(seed, arm) for seed in range(SEEDS) for arm in ARMS if arm != "0" or seed < BASE_SEEDS]
    todo = [cell for cell in todo if cell not in have]
    for seed, arm in todo:
        if arm.endswith("u"):  # a missing upscale fails here, before the model loads
            assert (LAT / f"up_{_stem(FORWARDS, int(arm[:-1]), seed)}.npy").exists(), f"no upscaled latent for {arm} s{seed}"
    done = OUT / f"done.{'+'.join(ARMS)}"
    if not todo:
        done.write_text("resumed with nothing left\n")
        return
    pm.lowres_handoff_rows = _handoff
    pipeline = pm.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    job = os.environ.get("T808_JOB", "")
    est = [0.0]  # the first gen always starts

    def run(kind, forwards, seed, arm):
        if time.time() + est[0] + 10 > DEADLINE:
            raise _OutOfTime(f"{kind} f{forwards} {arm} s{seed}: {DEADLINE - time.time():.0f} s left, needs {est[0]:.0f} s")
        out, rec = _gen(pipeline, seed, forwards, arm)
        est[0] = rec["wall_s"]
        if kind == "timed":
            t0 = time.perf_counter()
            folder = OUT / f"k{arm}"
            folder.mkdir(exist_ok=True)
            export_video_audio_yuv(
                out.video,
                str(folder / f"t2v_fox_s{seed}.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            np.save(folder / f"t2v_fox_s{seed}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            rec["sampling_rate"] = int(out.sampling_rate)
            rec["export_s"] = round(time.perf_counter() - t0, 3)
            est[0] += rec["export_s"]
        rec.update(kind=kind, forwards=forwards, seed=seed, arm=arm, frames=FRAMES, job=job)
        rec.update(host=os.uname().nodename, utc=time.strftime("%F %T", time.gmtime()))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t808 gen {json.dumps(rec)}")
        return rec["wall_s"]

    def warm(arm):
        prev = None
        for i in range(MAX_WARM):
            wall = run("cold" if arm == "0" and i == 0 else "warm", WARM_FORWARDS, 0, arm)
            if prev is not None and abs(wall - prev) <= 0.03 * prev:
                break
            prev = wall

    try:
        warm("0")
        if any(arm != "0" for _, arm in todo):
            # one low-res layout serves every k: "w" is neither "t" nor "u", so the warm-up hands over as the pipeline does
            warm(f"{WARM_FORWARDS - 1}w")
            run("warm", WARM_FORWARDS, 0, "0")
        for seed, arm in todo:
            run("timed", FORWARDS, seed, arm)
    except _OutOfTime as e:
        logger.warning(f"t808 out of time, a rerun resumes: {e}")
        return
    done.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t808 done")
