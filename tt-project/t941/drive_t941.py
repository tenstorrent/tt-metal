# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t941 device driver (from t821/test_t821_len.py; copied into the source tree for one broker job, removed after;
never committed to the code branch). LightX2V (the 4-step adapter) with sulphur's settings: task t2va, yuv420,
1344x768, 5 schedule points (4 forwards). No Sol variable is set at start: the tree's own default decides.

T941_PLAN=a (the commit whose LightX2V default stops at 6 s): text and image jobs at 6 s run Sol-Attn by default, a
10 s clip (over the limit) runs every step dense, H3_SOL_ATTN=1 gives the default's own clip, H3_SOL_ATTN=0 is dense.
T941_PLAN=b (the commit whose default covers 10 s): text and image jobs at 10 s and a text job at 6 s run Sol-Attn
by default, an 11 s clip (over the limit) runs every step dense, H3_SOL_ATTN=0 is dense.
Every shape's first clip (untimed) runs before any audio trace exists, the longest first, as a server's warm-up does;
then the audio traces are captured and the timed clips run. Every unit is a line of T941_ROOT/results.jsonl.
T941_PLAN=c (the 10 s commit again, after job 035: with the audio decode traces of 6 s and 10 s both live, the Sol op
had no room for its circular buffers in L1 and threw on a 6 s clip's first sparse step): each length is timed with
only its own audio trace live (10 s, then 6 s), an 11 s clip runs dense, H3_SOL_ATTN=0 is dense; then, last and as
rows only, the two-trace state again: a dense clip, a Sol-Attn clip, and a Sol-Attn clip after the traces' release.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn
from loguru import logger
from PIL import Image

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.pipelines.minimax_h3.policy import SolSchedule, get_num_frames
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

PLAN = os.environ["T941_PLAN"]
LIMIT_S = {"a": 6, "b": 10, "c": 10}[PLAN]
OVER_S = LIMIT_S + (4 if PLAN == "a" else 1)  # a clip over the limit: 10 s for plan a, 11 s for plans b and c
DEADLINE = float(os.environ["T941_DEADLINE"])  # epoch: no gen starts that would run past it
OUT = Path(os.environ["T941_ROOT"])
KEYS = Path(os.environ["T941_KEYS"])
SOL_ENV = ("H3_SOL_ATTN", "H3_SOL_PRESET", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS")
SPARSE, DENSE, OFF = [True, True, False, False], [True] * 4, [False] * 4  # the dense flag of each forward
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
FLAGS: list[bool] = []
PROBLEMS: list[str] = []


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _rec(**row):
    with open(OUT / "results.jsonl", "a") as handle:
        handle.write(json.dumps(row) + "\n")
    logger.info(f"t941 {json.dumps(row)}")


def _digest(*parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, torch.Tensor):
            part = part.detach().cpu()
            part = (part.float() if part.is_floating_point() else part).numpy()
        part = np.ascontiguousarray(part)
        digest.update(f"{part.dtype}{part.shape}".encode())
        digest.update(part.tobytes())
    return digest.hexdigest()[:16]


def _record_dense_flags():
    inner = MiniMaxH3Transformer3DModel.set_sol_dense_step

    def recorded(self, dense):
        FLAGS.append(bool(dense))
        return inner(self, dense)

    MiniMaxH3Transformer3DModel.set_sol_dense_step = recorded


def _gen(pipeline, cell, seconds, keys, *, estimate, timed, flags, sol):
    """One clip of `cell`; checks the dense flag of each forward and whether a Sol-Attn request is in force."""
    if time.time() + estimate > DEADLINE:
        raise _OutOfTime(cell)
    marks = []

    def on_event(event):
        if type(event).__name__ == "DenoiseStep":
            marks.append(time.perf_counter())

    del FLAGS[:]
    load = os.getloadavg()[0]
    t = time.perf_counter()
    out = pipeline(
        PROMPT,
        seed=0,
        num_frames=get_num_frames(seconds),
        height=768,
        width=1344,
        num_inference_steps=5,
        on_event=on_event,
        **keys,
    )
    wall = time.perf_counter() - t
    row = {
        "kind": "gen",
        "cell": cell,
        "timed": timed,
        "seconds": seconds,
        "frames": get_num_frames(seconds),
        "sol_env": os.environ.get("H3_SOL_ATTN"),
        "wall_s": round(wall, 3),
        "to_step1_s": round(marks[0] - t, 3) if marks else None,
        "step_ms": [round((b - a) * 1000, 1) for a, b in zip(marks, marks[1:])],
        "after_denoise_s": round(t + wall - marks[-1], 3) if marks else None,
        "dense_flags": list(FLAGS),
        "sol_key": repr(pipeline._sol_key),
        "sol_schedule": repr(pipeline._sol_schedule),
        "misses": dict(pipeline.last_program_cache_misses),
        "digest": _digest(out.video, out.audio[0]),
        "load1": round(load, 1),
        "at_pst": time.strftime("%H:%M:%S", time.gmtime(time.time() - 8 * 3600)),
    }
    _rec(**row)
    if row["dense_flags"] != flags:
        PROBLEMS.append(f"{cell}: dense flags {row['dense_flags']}, expected {flags}")
    if (pipeline._sol_key is not None) != sol:
        PROBLEMS.append(f"{cell}: Sol-Attn request {row['sol_key']}, expected {'one' if sol else 'none'}")
    return row


def _sparse_ms(row) -> float:
    return sum(row["step_ms"][-2:]) / 2  # forwards 3 and 4: the two a 4-step Sol schedule runs sparse


def _capture_audio(pipeline, lengths):
    """The audio decode trace of each length, then one replay (its input copy is a program of its own), as the
    pipeline's `_capture_audio` does for every served duration (from t933's driver)."""
    decoder = pipeline._prepare_audio_decoder()
    channels = pipeline.audio_config["latent_channels"]
    for _ in range(2):
        for seconds in sorted(lengths):
            decoder(torch.zeros(2, channels, audio_latent_num_frames(get_num_frames(seconds))), traced=True)


def _plan(pipeline):
    text = {}
    image = {
        n: Image.open(KEYS / f"key_{f}.png").convert("RGB") for n, f in (("image", "first"), ("last_image", "last"))
    }
    limit = get_num_frames(LIMIT_S)
    schedule = pipeline._requested_sol_schedule()
    _rec(kind="default", schedule=repr(schedule), limit_frames=limit)
    assert schedule == SolSchedule(max_frames=limit), schedule

    default, over = f"t2v_{LIMIT_S}s_default", f"t2v_{OVER_S}s_over_limit"
    cells = [(over, OVER_S, text, DENSE), (default, LIMIT_S, text, SPARSE)]
    cells.append((f"fl2v_{LIMIT_S}s_default", LIMIT_S, image, SPARSE))
    if PLAN == "b":
        cells.append(("t2v_6s_default", 6, text, SPARSE))
    # An audio trace of one length live blocks the eager decode another length's capture needs (job 033 died on it):
    # first clips decode audio untraced and keep their buffers, the longest first (it needs the most DRAM).
    trace_audio = pipeline.trace_audio
    pipeline.trace_audio, pipeline._warming_audio_trace = False, True
    for cell, seconds, keys, flags in cells:
        _gen(pipeline, cell, seconds, keys, estimate=90, timed=False, flags=flags, sol=True)
    if trace_audio:
        _capture_audio(pipeline, {seconds for _, seconds, _, _ in cells})
    pipeline.trace_audio, pipeline._warming_audio_trace = trace_audio, False
    _rec(kind="audio_traces", traced=bool(trace_audio), lengths_s=sorted({seconds for _, seconds, _, _ in cells}))

    rows = {}
    for cell, seconds, keys, flags in cells[1:] + cells[:1]:
        for _ in range(2 if seconds == LIMIT_S else 1):
            row = _gen(pipeline, cell, seconds, keys, estimate=seconds + 10, timed=True, flags=flags, sol=True)
            rows.setdefault(cell, []).append(row)
    first, on = rows[default]
    repeatable = first["digest"] == on["digest"]

    if PLAN == "a":
        # The switch set to 1 is the setting task 821 measured: the default's clip must be that clip (checked only
        # when the two timed clips of the default are one clip themselves: the same seed gives the same bytes).
        os.environ["H3_SOL_ATTN"] = "1"
        forced = _gen(pipeline, "t2v_6s_sol1", 6, text, estimate=60, timed=False, flags=SPARSE, sol=True)
        same = forced["digest"] == on["digest"]
        _rec(kind="same_clip", default=on["digest"], sol1=forced["digest"], repeatable=repeatable, same=same)
        if repeatable and not same:
            PROBLEMS.append(f"the default's clip {on['digest']} is not the H3_SOL_ATTN=1 clip {forced['digest']}")

    os.environ["H3_SOL_ATTN"] = "0"
    cell = f"t2v_{LIMIT_S}s_off"
    off = _gen(pipeline, cell, LIMIT_S, text, estimate=60, timed=False, flags=OFF, sol=False)
    for _ in range(2 if PLAN == "a" else 1):
        off = _gen(pipeline, cell, LIMIT_S, text, estimate=LIMIT_S + 10, timed=True, flags=OFF, sol=False)
    if off["digest"] == on["digest"]:
        PROBLEMS.append("H3_SOL_ATTN=0 gave the default's clip")
    if not _sparse_ms(on) < 0.9 * _sparse_ms(off):
        PROBLEMS.append(f"the default's sparse forwards take {_sparse_ms(on)} ms against {_sparse_ms(off)} ms dense")
    _rec(
        kind="speed",
        cell=on["cell"],
        sol_wall_s=on["wall_s"],
        off_wall_s=off["wall_s"],
        sol_sparse_ms=_sparse_ms(on),
        off_sparse_ms=_sparse_ms(off),
    )


def _first(error) -> str:
    """An error's text before its backtrace, on one line."""
    text = str(error).split("backtrace")[0]
    return " | ".join(line.strip() for line in text.splitlines() if line.strip())[:500]


def _l1(pipeline, label):
    """Free L1 as the allocator reports it: a row only, it never fails the job."""
    try:
        device = pipeline.mesh_device
        view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
        fields = ("total_bytes_per_bank", "total_bytes_allocated_per_bank", "total_bytes_free_per_bank")
        row = {name: getattr(view, name, None) for name in fields + ("largest_contiguous_bytes_free_per_bank",)}
        _rec(kind="l1", label=label, programs=device.num_program_cache_entries(), **row)
    except Exception as error:  # noqa: BLE001
        _rec(kind="l1", label=label, error=_first(error))


def _audio_traces(pipeline, lengths):
    """Leaves the audio decode traces of exactly these lengths live: release all, decode each length untraced (a
    capture beside a live trace needs its length warmed before any capture), capture each, replay each once."""
    decoder = pipeline._prepare_audio_decoder()
    decoder.release_trace()
    channels = pipeline.audio_config["latent_channels"]
    for traced in (False, True, True):
        for seconds in sorted(lengths):
            decoder(torch.zeros(2, channels, audio_latent_num_frames(get_num_frames(seconds))), traced=traced)
    _rec(kind="audio_traces", traced=True, lengths_s=sorted(lengths))
    _l1(pipeline, f"audio traces of {sorted(lengths)} s")


def _timed(pipeline, rows, cell, seconds, keys, flags):
    """Two timed clips of a default cell. A device error (job 035's L1 clash) is a row and a problem, not the end."""
    try:
        for _ in range(2):
            row = _gen(pipeline, cell, seconds, keys, estimate=seconds + 10, timed=True, flags=flags, sol=True)
            rows.setdefault(cell, []).append(row)
    except RuntimeError as error:
        _rec(kind="error", cell=cell, error=_first(error))
        PROBLEMS.append(f"{cell}: {_first(error)}")


def _plan_c(pipeline):
    text = {}
    image = {
        n: Image.open(KEYS / f"key_{f}.png").convert("RGB") for n, f in (("image", "first"), ("last_image", "last"))
    }
    limit = get_num_frames(LIMIT_S)
    schedule = pipeline._requested_sol_schedule()
    _rec(kind="default", schedule=repr(schedule), limit_frames=limit)
    assert schedule == SolSchedule(max_frames=limit), schedule
    assert pipeline.trace_audio, "the audio decode is not traced: this plan would test nothing"

    cells = [
        (f"t2v_{OVER_S}s_over_limit", OVER_S, text, DENSE),
        ("t2v_10s_default", 10, text, SPARSE),
        ("fl2v_10s_default", 10, image, SPARSE),
        ("t2v_6s_default", 6, text, SPARSE),
        ("fl2v_6s_default", 6, image, SPARSE),
    ]
    _l1(pipeline, "loaded")
    pipeline.trace_audio, pipeline._warming_audio_trace = False, True
    for cell, seconds, keys, flags in cells:
        _gen(pipeline, cell, seconds, keys, estimate=90, timed=False, flags=flags, sol=True)
    pipeline.trace_audio, pipeline._warming_audio_trace = True, False
    _l1(pipeline, "first clips, no audio trace")

    rows = {}
    for length in (10, 6):  # each length with only its own audio trace live
        _audio_traces(pipeline, [length])
        for cell, seconds, keys, flags in cells[1:]:
            if seconds == length:
                _timed(pipeline, rows, cell, seconds, keys, flags)

    os.environ["H3_SOL_ATTN"] = "0"
    off = _gen(pipeline, "t2v_6s_off", 6, text, estimate=60, timed=False, flags=OFF, sol=False)
    off = _gen(pipeline, "t2v_6s_off", 6, text, estimate=16, timed=True, flags=OFF, sol=False)
    if len(rows.get("t2v_6s_default", [])) == 2:
        on = rows["t2v_6s_default"][-1]
        if off["digest"] == on["digest"]:
            PROBLEMS.append("H3_SOL_ATTN=0 gave the default's clip")
        if not _sparse_ms(on) < 0.9 * _sparse_ms(off):
            PROBLEMS.append(
                f"the default's sparse forwards take {_sparse_ms(on)} ms against {_sparse_ms(off)} ms dense"
            )
        _rec(
            kind="speed",
            cell=on["cell"],
            sol_wall_s=on["wall_s"],
            off_wall_s=off["wall_s"],
            sol_sparse_ms=_sparse_ms(on),
            off_sparse_ms=_sparse_ms(off),
        )
    _rec(kind="checks_end", problems=list(PROBLEMS))

    # Job 035's state, last, as rows only (no problem of this job's verdict): the audio traces of 6 s and 10 s both
    # live, which the pipeline's own warm-up and a server that alternates the two lengths reach.
    probe = {"kind": "probe", "audio_traces_s": [6, 10]}
    problems = list(PROBLEMS)
    try:
        if time.time() + 60 > DEADLINE:
            raise _OutOfTime("probe")
        _audio_traces(pipeline, [6, 10])
        dense = _gen(pipeline, "probe_t2v_6s_off_two_traces", 6, text, estimate=16, timed=True, flags=OFF, sol=False)
        probe.update(dense_ok=True, dense_wall_s=dense["wall_s"])
        del os.environ["H3_SOL_ATTN"]
        try:
            sol = _gen(
                pipeline, "probe_t2v_6s_default_two_traces", 6, text, estimate=30, timed=False, flags=SPARSE, sol=True
            )
            probe.update(sol_ok=True, sol_wall_s=sol["wall_s"])
        except RuntimeError as error:
            probe.update(sol_ok=False, sol_error=_first(error))
            _l1(pipeline, "after the Sol-Attn error")
            pipeline._prepare_audio_decoder().release_trace()
            _l1(pipeline, "audio traces released")
            again = _gen(
                pipeline, "probe_t2v_6s_default_released", 6, text, estimate=30, timed=False, flags=SPARSE, sol=True
            )
            probe.update(sol_after_release_ok=True, sol_after_release_wall_s=again["wall_s"])
    except (RuntimeError, _OutOfTime) as error:
        probe.update(stopped=_first(error) or type(error).__name__)
    probe["problems"] = PROBLEMS[len(problems) :]
    del PROBLEMS[len(problems) :]
    _rec(**probe)


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"), [GALAXY_MESHES[0]], indirect=["mesh_device", "device_params"]
)
def test_t941(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    assert not [name for name in SOL_ENV if name in os.environ], "a Sol variable is set"
    _record_dense_flags()
    t = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        lora_path=os.environ["T941_LORA"],
        lora_strength=1.0,
        video_shift=6.0,
        audio_shift=None,
    )
    _rec(kind="load", load_s=round(time.perf_counter() - t, 1), plan=PLAN, job=os.environ.get("T941_JOB"))
    try:
        (_plan_c if PLAN == "c" else _plan)(pipeline)
    except _OutOfTime as stop:
        _rec(kind="out_of_time", at=str(stop))
        pytest.fail(f"out of time before {stop}")
    _rec(kind="verdict", problems=PROBLEMS)
    assert not PROBLEMS, PROBLEMS
    (OUT / "done").touch()
