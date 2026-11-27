# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t813 whole-clip A/B of #792's assemble-beside-decode switch (copied into the snapshot for one broker job; never
committed to the code branch). Coordinator steer 3077.3.

One model load: dense 10Eros-Max t2va at 1344x768, 243 frames, 4 forwards (num_inference_steps=5), same prompt and seed
every clip. Arm A: both switches unset (H3_VAE_TILE_OVERLAP, H3_VAE_ASSEMBLE_BESIDE_DECODE), no frame consumer.
Arm B: `vae.assemble_beside_decode = True`, the one attribute H3_VAE_ASSEMBLE_BESIDE_DECODE=1 sets (the env is read
once at model load, so two arms in one load toggle the attribute). Order: one cold clip (A), settle clips A B A B
(not counted: #792's job 800 saw the decode still getting faster over the first warm clips), then A B A B A B.
Each clip writes one row to results.jsonl: whole-clip wall, section walls from the pipeline's events, step times,
the VAE's own profile, md5 of the frames and audio (hashed outside the timed region), and whether the frames equal
the first clip's byte for byte.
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

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

OUT = Path(os.environ["T813_OUT"])
DEADLINE = float(os.environ["T813_DEADLINE"])  # epoch: no clip starts past it
FRAMES = 243
SEED = 1
PROMPT = (
    "A wide shot of a calm lake under a clear blue sky at noon, a small sailboat drifts from left to right, "
    "gentle ripples, distant mountains, the camera pans slowly"
)
CLIP_S = 16.0  # one warm clip with its hashing, generous


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(value))


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t813_ab(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    for name in ("H3_VAE_TILE_OVERLAP", "H3_VAE_ASSEMBLE_BESIDE_DECODE"):
        assert name not in os.environ, f"{name} is set: arm A needs both switches unset"
    lines: list[str] = []
    logger.add(lambda m: lines.append(m.record["message"]), filter=lambda r: "breakdown" in r["message"] or "VAE decode profile" in r["message"])
    load = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    vae = pipeline.vae
    assert vae.assemble_beside_decode is False and vae.pack_spare_columns is False  # both switches off
    logger.info(f"T813 model load {time.perf_counter() - load:.1f} s")
    reference: list[np.ndarray] = []
    rows: list[dict] = []

    def clip(arm: str, phase: str) -> None:
        vae.assemble_beside_decode = arm == "B"
        marks: list[tuple[float, str, object]] = []
        lines.clear()

        def on_event(event):
            marks.append((time.perf_counter(), type(event).__name__, getattr(event, "name", getattr(event, "step", None))))

        start = time.perf_counter()
        out = pipeline(PROMPT, seed=SEED, num_frames=FRAMES, height=768, width=1344, num_inference_steps=5, on_event=on_event)
        wall = time.perf_counter() - start
        sections: dict[str, float] = {}
        opened: dict[str, float] = {}
        steps: list[float] = []
        for stamp, kind, value in marks:
            if kind == "SectionStart":
                opened[value] = stamp
            elif kind == "SectionEnd" and value in opened:
                sections[value] = sections.get(value, 0.0) + stamp - opened.pop(value)
            elif kind == "DenoiseStep":
                steps.append(stamp)
        denoise_start = next((s for s, k, v in marks if k == "SectionStart" and v == "denoising"), start)
        video = _array(out.video)
        audio = _array(out.audio) if out.audio is not None else None
        if not reference:
            reference.append(video.copy())
        equal = bool(video.shape == reference[0].shape and np.array_equal(video, reference[0]))
        row = {
            "arm": arm,
            "phase": phase,
            "beside": bool(vae.assemble_beside_decode),
            "wall_s": round(wall, 4),
            "sections_s": {k: round(v, 4) for k, v in sections.items()},
            "outside_sections_s": round(wall - sum(sections.values()), 4),
            # the first entry runs from the start of the denoising section, so it holds the preamble too
            "step_s": [round(b - a, 4) for a, b in zip([denoise_start] + steps[:-1], steps)],
            "vae_profile_s": {k: round(float(v), 4) for k, v in vae.last_decode_profile.items() if isinstance(v, (int, float))},
            "log": list(lines),
            "video_shape": list(video.shape),
            "video_md5": hashlib.md5(video).hexdigest(),
            "audio_md5": hashlib.md5(audio).hexdigest() if audio is not None else None,
            "frames_equal_first_clip": equal,
            "bytes_differing": 0 if equal else int(np.count_nonzero(video != reference[0])) if video.shape == reference[0].shape else -1,
            "max_abs_diff": 0 if equal else int(np.abs(video.astype(np.int16) - reference[0]).max()) if video.shape == reference[0].shape else -1,
            "epoch": round(time.time(), 1),
        }
        del out, video, audio
        rows.append(row)
        with open(OUT / "results.jsonl", "a") as handle:
            handle.write(json.dumps(row) + "\n")
        logger.info(f"T813 row {phase} {arm} wall {wall:.2f} s sections {row['sections_s']} equal {equal}")

    clip("A", "cold")
    settle = ["A", "B", "A", "B"] if DEADLINE - time.time() > 10.5 * CLIP_S else ["A", "B"]
    for arm in settle:
        clip(arm, "settle")
    pairs = 0
    while pairs < 3 and DEADLINE - time.time() > 2 * CLIP_S:
        clip("A", "measured")
        clip("B", "measured")
        pairs += 1
    measured = {arm: [r["wall_s"] for r in rows if r["phase"] == "measured" and r["arm"] == arm] for arm in "AB"}
    summary = {
        "pairs": pairs,
        "wc-off-243": statistics.median(measured["A"]) if measured["A"] else None,
        "wc-beside-243": statistics.median(measured["B"]) if measured["B"] else None,
        "frames-equal": all(r["frames_equal_first_clip"] for r in rows),
        "video_md5s": sorted({r["video_md5"] for r in rows}),
        "audio_md5s": sorted({str(r["audio_md5"]) for r in rows}),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    logger.info(f"T813 summary {summary}")
    if pairs >= 2:
        (OUT / "done.ab").touch()
