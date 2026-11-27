# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t864 device driver (copied into the job's tree snapshot for one device job; never on the code branch).

10Eros-Max as served (t2va, yuv420, 1344x768, warmup off), one model load. Per clip length (T864_SECONDS):
two whole clips at 4 forwards (the first compiles; the second is the timed whole clip with the new joining, and
its latents are kept), then the kept latents are decoded again: once with the base joining (dropped), then 5
pairs (base joining, new joining). "base" is the base commit's temporal_minimax_h3.py (temporal_base_t864.py,
copied beside it for the job): its StreamingClipAssembly and assemble_clip_parts stand in the VAE module for
that decode. Every clip and decode is a line of results.jsonl (the VAE's own profile, wall time, sha256 of the
frames); `len<seconds>.ok` marks a length that passed, and a rerun skips it. The test fails, once every length
ran, if any decode's frames differ from the whole clip's, the size mapped at the request's start is not the
decoded one, or the new joining's median is over T864_JOIN_LIMIT_S at 6 s.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import statistics
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

from models.tt_dit.models.vae.minimax_h3 import temporal_base_t864 as base
from models.tt_dit.models.vae.minimax_h3 import temporal_minimax_h3 as new
from models.tt_dit.models.vae.minimax_h3 import vae_minimax_h3 as vm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.policy import get_num_frames
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

OUT = Path(os.environ["T864_OUT"])
SECONDS = [int(s) for s in os.environ.get("T864_SECONDS", "6,10").split(",")]
PAIRS = int(os.environ.get("T864_PAIRS", "5"))
FORWARDS = 4
DEADLINE = float(os.environ["T864_DEADLINE"])  # epoch: no length but the first starts that would run past it
JOIN_LIMIT_S = float(os.environ.get("T864_JOIN_LIMIT_S", "0.2"))
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = ("denoise breakdown", "VAE decode profile", "program cache misses")


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _sha(frames: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frames)).hexdigest()


def _profile(vae) -> dict:
    return {k: round(float(v), 4) for k, v in vae.last_decode_profile.items() if isinstance(v, (int, float))}


def _clip(pipeline, frames, seed):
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
            num_frames=frames,
            height=768,
            width=1344,
            num_inference_steps=FORWARDS + 1,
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
    }
    return out, rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t864(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [s for s in SECONDS if not (OUT / f"len{s}.ok").exists()]
    if not todo:
        return
    log = OUT / "results.jsonl"
    job = os.environ.get("T864_JOB", "")

    def write(rec):
        rec.update(job=job, load1=round(os.getloadavg()[0], 1), utc=time.strftime("%F %T", time.gmtime()))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t864 {json.dumps(rec)}")

    reserved = []
    real_reserve = vm.host_buffers.reserve

    def reserve(shape, count=None):
        reserved.append(tuple(int(d) for d in shape))
        return real_reserve(shape, count)

    vm.host_buffers.reserve = reserve
    pipeline = pm.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    vae = pipeline._vae
    vae_decode = vae.decode
    kept = {}

    def decode(latents, **kwargs):
        kept["latents"] = latents.clone()
        return vae_decode(latents, **kwargs)

    vae.decode = decode
    failed = []
    took = 0.0
    for seconds in todo:
        failures = []
        if took and time.time() + 1.7 * took > DEADLINE:
            logger.warning(
                f"t864 out of time before {seconds} s clips ({DEADLINE - time.time():.0f} s left), a rerun resumes"
            )
            return
        started = time.time()
        frames = get_num_frames(seconds)
        for kind in ("clip_first", "clip"):
            reserved.clear()
            out, rec = _clip(pipeline, frames, seed=0)
            video = out.video
            rec.update(kind=kind, seconds=seconds, frames=frames, shape=list(video.shape), profile=_profile(vae))
            rec.update(reserved=sorted(set(reserved)), reserve_matches=tuple(video.shape) in reserved)
            write(rec)
            if not rec["reserve_matches"]:
                failures.append(f"{seconds} s {kind}: reserved {sorted(set(reserved))}, decoded {tuple(video.shape)}")
        want = _sha(video)
        write({"kind": "clip_sha", "seconds": seconds, "sha": want})
        del out
        latents = kept["latents"]
        joins = []
        for i, arm in enumerate(["base"] + ["base", "new"] * PAIRS):
            source = base if arm == "base" else new
            vm.StreamingClipAssembly, vm.assemble_clip_parts = source.StreamingClipAssembly, source.assemble_clip_parts
            try:
                t0 = time.perf_counter()
                result = vae_decode(latents, output_type="yuv420")
                wall = time.perf_counter() - t0
            finally:
                vm.StreamingClipAssembly, vm.assemble_clip_parts = new.StreamingClipAssembly, new.assemble_clip_parts
            sha = _sha(result)
            same = sha == want and np.array_equal(result, video)
            del result
            rec = {"kind": "decode", "seconds": seconds, "arm": arm, "i": i, "dropped": i == 0}
            rec.update(wall_s=round(wall, 4), profile=_profile(vae), sha=sha, same=same)
            write(rec)
            if not same:
                failures.append(f"{seconds} s decode {i} ({arm}): frames differ from the whole clip's")
            if arm == "new":
                joins.append(rec["profile"]["blend"])
        del video
        if seconds == 6 and statistics.median(joins) > JOIN_LIMIT_S:
            failures.append(f"6 s: new joining median {statistics.median(joins):.3f} s over {JOIN_LIMIT_S} s ({joins})")
        if failures:
            write({"kind": "failed", "seconds": seconds, "failures": failures})
            failed += failures
        else:
            (OUT / f"len{seconds}.ok").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        took = time.time() - started
    assert not failed, failed
