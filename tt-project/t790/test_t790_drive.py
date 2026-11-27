# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t790 device driver (copied into the worktree for one broker job, removed after; never committed to the code branch).

One H3 model at 4 forwards with dense attention (task t2va, yuv420, warmup off, 1344x768, text to video), loaded
once for every clip length in T790_FRAMES (a comma list; one unit folder <model>_f<frames> each under T790_OUT):
per length a cold eager gen, then T790_REPS timed traced gens (seed = rep), each saved as seed<rep>.mp4 for the
quality compare. `fasth3` is FastVideo's FastH3 Preview v1 dense-datafree adapter on base H3, on the
bundle's own rungs (no step count is passed: the pipeline reads them from the manifest); `fasth3sol` is the same
with the tree's training-free Sol attention (run790.sh sets H3_SOL_ATTN=1); `eros4` is 10Eros-Max as
sulphur serves it, on 5 grid points. Stage lines are #793's (test_t793_drive.py, #697's method): the pipeline's own
SectionStart, SectionEnd and DenoiseStep events, and the start of each step from `transformer.set_sol_dense_step`.
A rerun skips the timed reps already there; `done.r<reps>` marks the unit complete.
T790_LORA: the adapter file where it is not at blx04's path. T790_MERGED: merge790.py's file, read by a cold
weight-cache fill instead of the base load and merge (the same state dict; 330 s less in blx04 jobs 745 and 755).
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import pytest
from loguru import logger

import models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 as _tm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["T790_OUT"])
MODEL = os.environ["T790_MODEL"]
FRAMES = [int(n) for n in os.environ["T790_FRAMES"].split(",")]
REPS = int(os.environ.get("T790_REPS", "5"))
DEADLINE = float(os.environ["T790_DEADLINE"])  # epoch: no gen starts that would run past it
FASTH3 = os.environ.get(
    "T790_LORA", "/home/smarton/models/fasth3-preview-v1-lora/dense-datafree/adapter_model.safetensors"
)
MERGED = os.environ.get("T790_MERGED")
# model -> (pipeline class, create_pipeline extras, num_inference_steps)
MODELS = {
    "fasth3": (MiniMaxH3TurboPipeline, dict(lora_path=FASTH3, lora_strength=1.0, video_shift=12.0, audio_shift=3.0), None),
    "eros4": (MiniMaxH3Pipeline, {}, 5),
}
MODELS["fasth3sol"] = MODELS["fasth3"]
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
STEP_STARTS: list[float] = []


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _hook_step_starts() -> int:
    """Stamp the start of every denoise step. Logging only: the wrapped call is unchanged."""
    hooked = 0
    for cls in list(vars(_tm).values()):
        if isinstance(cls, type) and "set_sol_dense_step" in vars(cls):
            orig = cls.set_sol_dense_step

            def stamped(self, dense, _orig=orig):
                STEP_STARTS.append(time.perf_counter())
                return _orig(self, dense)

            cls.set_sol_dense_step = stamped
            hooked += 1
    return hooked


def _read_merged():
    """A cold fill reads merge790.py's file: the state dict `_read_safetensors` would build, already merged."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    orig = MiniMaxH3TurboPipeline._read_safetensors

    def read(self, subfolder):
        if subfolder != self.transformer_subfolder:
            return orig(self, subfolder)
        with safe_open(MERGED, framework="pt", device="cpu") as handle:
            meta = handle.metadata()
        if meta["adapter_sha256"] != self._lora_digest or float(meta["lora_strength"]) != self.lora_strength:
            raise ValueError(f"{MERGED} was merged from another adapter or strength: {meta}")
        self.merged_targets = int(meta["merged_targets"])
        logger.info(f"t790 reading the merged transformer {MERGED} ({self.merged_targets} targets)")
        return load_file(MERGED)

    MiniMaxH3TurboPipeline._read_safetensors = read


def _r(x):
    return None if x is None else round(x, 4)


def _stages(ev, starts, t0, t1, lines):
    open_, secs, ends = {}, [], []
    for kind, name, t in ev:
        if kind == "SectionStart":
            open_[name] = t
        elif kind == "SectionEnd" and name in open_:
            secs.append((name, open_.pop(name), t))
        elif kind == "DenoiseStep":
            ends.append(t)
    dur = {}
    for name, a, b in secs:
        dur[name] = dur.get(name, 0.0) + (b - a)
    covered, edge = 0.0, t0  # time inside any section (sections may overlap or nest)
    for a, b in sorted((a, b) for _, a, b in secs):
        a = max(a, edge)
        if b > a:
            covered += b - a
            edge = b
    den = next(((a, b) for name, a, b in secs if name == "denoising"), None)
    fwd, prev = [], den[0] if den else t0  # per step: its own start (the hook) to its DenoiseStep event
    for e in ends:
        mine = [s for s in starts if prev <= s <= e]
        fwd.append((mine[0] if mine else None, e))
        prev = e
    first = fwd[0] if fwd else (None, None)
    return {
        "wall_s": _r(t1 - t0),
        "encoder_s": _r(dur.get("encoder")),
        "denoising_s": _r(dur.get("denoising")),
        "preamble_s": _r(first[0] - den[0]) if den and first[0] is not None else None,
        "step1_s": _r(first[1] - first[0]) if first[0] is not None else None,
        "step_ms": [round((b - a) * 1e3, 1) for a, b in zip(ends, ends[1:])],  # step i + 2, end to end
        "step_own_ms": [None if s is None else round((e - s) * 1e3, 1) for s, e in fwd],  # every step, start to end
        "denoise_tail_s": _r(den[1] - ends[-1]) if den and ends else None,
        "audio_s": _r(dur.get("audio")),
        "vae_s": _r(dur.get("vae")),
        "other_s": _r(t1 - t0 - covered),
        "sections": [(name, _r(a - t0), _r(b - t0)) for name, a, b in secs],
        "log": lines,
    }


def _gen(pipeline, seed, steps, frames):
    ev, lines = [], []
    STEP_STARTS.clear()

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: "denoise breakdown" in r["message"] or "VAE decode profile" in r["message"],
    )
    try:
        t0 = time.perf_counter()
        out = pipeline(
            PROMPT, seed=seed, num_frames=frames, height=768, width=1344, num_inference_steps=steps, on_event=on_event
        )
        t1 = time.perf_counter()
    finally:
        logger.remove(sink)
    rec = _stages(ev, list(STEP_STARTS), t0, t1, lines)
    rec["cache_misses"] = dict(getattr(pipeline, "last_program_cache_misses", None) or {})
    rec["frames_out"] = int(out.video.shape[0])
    return out, rec


def _todo(frames):
    log = OUT / f"{MODEL}_f{frames}" / "results.jsonl"
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    have = {r["rep"] for r in recs if r["kind"] == "timed"}
    return [rep for rep in range(REPS) if rep not in have]


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t790(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    cls, extra, steps = MODELS[MODEL]
    units = []
    for frames in FRAMES:
        out, todo = OUT / f"{MODEL}_f{frames}", _todo(frames)
        out.mkdir(parents=True, exist_ok=True)
        if todo:
            units.append((frames, out, todo))
        else:
            (out / f"done.r{REPS}").write_text("resumed with nothing left\n")
    if not units:
        return
    hooked = _hook_step_starts()
    if MERGED and MODEL.startswith("fasth3"):
        _read_merged()
    pipeline = cls.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        **extra,
    )
    rungs = getattr(pipeline, "base_timesteps", None)
    logger.info(f"t790 pipeline ready: model {MODEL}, bundle rungs {rungs}")
    est = {}

    def run(frames, out, rep, kind):
        need = est.get((frames, kind), 150.0 if kind == "cold" else 60.0)
        if time.time() + 1.4 * need > DEADLINE:
            raise _OutOfTime(f"f{frames} rep {rep} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
        video, rec = _gen(pipeline, rep, steps, frames)
        est[frames, "timed"] = rec["wall_s"] + 15  # and the export below
        rec.update(rep=rep, seed=rep, kind=kind, model=MODEL, frames=frames, forwards=len(rec["step_own_ms"]))
        rec.update(rungs=rungs, step_hooks=hooked, sol=os.environ.get("H3_SOL_ATTN", "0"), host=os.uname().nodename, utc=time.strftime("%F %T", time.gmtime()))
        if kind == "timed":
            export_video_audio_yuv(
                video.video,
                str(out / f"seed{rep}.mp4"),
                fps=video.fps,
                audio=Audio(waveform=video.audio[0], sampling_rate=video.sampling_rate),
            )
        with (out / "results.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t790 gen {json.dumps(rec)}")

    try:
        for i, (frames, out, todo) in enumerate(units):
            if i:
                # The audio decoder refuses a traced decode at a new shape while the last length's trace is live
                # (job 782: "audio CCL is not prepared for this decoder/shape"); a release makes the cold gen re-warm.
                pipeline.release_traces()
            run(frames, out, todo[0], "cold")
            for rep in todo:
                run(frames, out, rep, "timed")
            (out / f"done.r{REPS}").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
            logger.info(f"t790 done: {MODEL} f{frames}")
    except _OutOfTime as e:
        logger.warning(f"t790 out of time, a rerun resumes: {e}")
