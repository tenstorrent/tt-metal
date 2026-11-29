# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t999 device driver (from t974's; copied into the job's tree snapshot, never committed to the code branch).

LightX2V (the 4-step fl2v adapter, sulphur's h3-fast) with sulphur's settings: MiniMaxH3TurboPipeline, task t2va,
yuv420, 1344x768, 4 forwards, video shift 6, warmup off, no Sol variable. One model load. A cell is a request kind at
a length: f<frames>_fl2v (first and last key frame) or _i2v (start frame only). Two arms run on the same code, as
blocks, each behind one untimed clip (fasth3_ab.plan), with one timed clip per seed of T999_SEEDS:
  base   the vision tower's kept position embeddings are dropped before every request, so each request interpolates
         them again, as the code before task 999 did
  head   the code as it lands: a request reuses them
Checks: a timed base clip interpolates once and a timed head clip never; every timed clip runs the default's 1 dense
and 3 sparse forwards; and for each seed both arms give the same decoded clip and audio (`digest`): the identity
check. `t974_same` says whether that digest is also the one task 974 recorded for the cell and seed on 869d9ab1b8d7.
Each clip's record splits its wall time: the pipeline's sections, each forward's start and end, and named stages
inside them (`parts`: label, start, seconds), timed around the pipeline's own calls with no change to them.

Every shape's first clip runs before any audio decode trace exists, the longest first; then each length is timed
with only its own audio trace live (t941's job 035: two live audio traces leave Sol-Attn no L1 for its buffers).
T999_CELLS: cells separated by ",". A cell's rows go to T999_ROOT/<cell>/results.jsonl; its `done` file ends it. A
rerun resumes after the timed clips recorded. No clip starts that would run past T999_DEADLINE, except the first of
the process.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

from models.tt_dit.encoders.qwen3vl import vision_qwen3vl
from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

ROOT = Path(os.environ["T999_ROOT"])
FORWARDS = 4
SEEDS = [int(s) for s in os.environ.get("T999_SEEDS", "0,1,2").split(",")]
DEADLINE = float(os.environ["T999_DEADLINE"])
KEYS = Path(os.environ["T999_KEYS"])
LORA = Path(os.environ["T999_LORA"])
CELLS = [c for c in os.environ["T999_CELLS"].split(",") if c]
ARMS = ("base", "head")
DENSE = 1  # dense forwards of the default on these cells (ltx-rt 1422dcc51df)
TASK_KEYS = {"fl2v": {"image": "first", "last_image": "last"}, "i2v": {"image": "first"}}
# Task 974's digests of the `def` arm on 869d9ab1b8d7 (plan k, job 155): the same request on the code before the cut.
T974 = {
    ("f243_fl2v", 0): "a1c90ffcfec75579",
    ("f243_fl2v", 1): "33198cc51905b9c5",
    ("f243_i2v", 0): "5a622cf2876b7539",
    ("f243_i2v", 1): "6ed624578ee9f723",
    ("f158_fl2v", 0): "17f2f5dccafbcbc3",
    ("f158_fl2v", 1): "8a823756c11e4f28",
}
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = ("denoise breakdown", "packed sequence", "program cache misses", "attention:", "does not apply to this request")
# Stages timed around the pipeline's own calls: module functions, pipeline methods, and methods of its parts.
MODULE_STAGES = (
    "prepare_keyframe_image",
    "pad_patches_for_sp",
    "bf16_tensor",
    "mrope_position_ids",
    "create_rope_tensors",
    "draw_request_latents",
    "build_packed_sequence",
    "build_slot_routing",
)
PIPELINE_STAGES = (
    "_build_presentation",
    "_prepare_text_encoder",
    "_prepare_vision_tower",
    "_encode_keyframes",
    "_build_schedulers",
    "_prepare_transformer",
    "_device_metadata",
    "_adaln_segment",
    "_set_sol_attention",
    "_decode_video",
    "_decode_audio",
)
PART_STAGES = (
    ("_vision_tower", ("prepare_rope", "prepare_pos_embeds", "forward")),
    ("_text_encoder", ("upload_inputs", "forward")),
    ("_transformer", ("prepare_static_sources",)),
    ("_vae", ("encode_clip",)),
    ("_tt_cond_video", ("update",)),
    ("_tt_video", ("update",)),
    ("_tt_audio", ("update",)),
)
FLAGS: list[tuple[bool, float]] = []  # each forward's dense flag and the time it was set (the forward's start)
PARTS: list[tuple[str, float, float]] = []
INTERPOLATIONS: list[float] = []  # each `vision_pos_embeds` call of the request
PROBLEMS: list[str] = []


def _cell(cell):
    frames, _, task = cell.partition("_")
    return int(frames[1:]), task


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _stage(owner, name, label):
    """Times `owner.name` into PARTS. Never fails the job: a part that cannot be wrapped is logged and left alone."""
    try:
        inner = getattr(owner, name)

        @functools.wraps(inner)
        def timed(*args, **kwargs):
            t = time.perf_counter()
            try:
                return inner(*args, **kwargs)
            finally:
                PARTS.append((label, t, time.perf_counter()))

        setattr(owner, name, timed)
    except Exception as error:  # noqa: BLE001
        logger.warning(f"t999 no timer on {label}: {error!r}")


def _record_dense_flags():
    inner = MiniMaxH3Transformer3DModel.set_sol_dense_step

    @functools.wraps(inner)
    def recorded(self, dense):
        FLAGS.append((bool(dense), time.perf_counter()))
        return inner(self, dense)

    MiniMaxH3Transformer3DModel.set_sol_dense_step = recorded


def _count_interpolations():
    inner = vision_qwen3vl.vision_pos_embeds

    @functools.wraps(inner)
    def counted(*args, **kwargs):
        INTERPOLATIONS.append(time.perf_counter())
        return inner(*args, **kwargs)

    vision_qwen3vl.vision_pos_embeds = counted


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


def _audio_trace(pipeline, frames):
    """Leaves the audio decode trace of exactly this length live: release all, decode it untraced, capture, replay."""
    decoder = pipeline._prepare_audio_decoder()
    decoder.release_trace()
    latent = torch.zeros(2, pipeline.audio_config["latent_channels"], audio_latent_num_frames(frames))
    for traced in (False, True, True):
        decoder(latent, traced=traced)


def _gen(pipeline, cell, seed, arm, kind):
    frames, task = _cell(cell)
    tower = pipeline._vision_tower
    if arm == "base" and tower is not None:
        tower._pos_embeds.clear()
    keys = {name: Image.open(KEYS / f"key_{f}.png").convert("RGB") for name, f in TASK_KEYS[task].items()}
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP),
    )
    del FLAGS[:], PARTS[:], INTERPOLATIONS[:]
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
            **keys,
        )
        t1 = time.perf_counter()
    finally:
        logger.remove(sink)
    open_, dur, start, steps = {}, {}, {}, []
    for event, name, t in ev:
        if event == "SectionStart":
            open_[name] = t
            start.setdefault(name, t)
        elif event == "SectionEnd" and name in open_:
            dur[name] = dur.get(name, 0.0) + t - open_.pop(name)
        elif event == "DenoiseStep":
            steps.append(t)
    den = start.get("denoising", t0)
    rec = {
        "wall_s": round(t1 - t0, 4),
        "sections_s": {key: round(v, 4) for key, v in dur.items()},
        "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
        "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
        "fwd_start_s": [round(t - den, 4) for _, t in FLAGS],
        "dense_flags": [flag for flag, _ in FLAGS],
        "interpolations": len(INTERPOLATIONS),
        "kept_grids": len(pipeline._vision_tower._pos_embeds),
        "parts": [[label, round(a - t0, 4), round(b - a, 4)] for label, a, b in PARTS],  # start from the call's start
        "sol_key": repr(pipeline._sol_key),
        "sol_schedule": repr(pipeline._sol_schedule),
        "log": lines,
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
        "digest": _digest(out.video, out.audio[0]),
    }
    if (cell, seed) in T974:
        rec["t974_same"] = rec["digest"] == T974[cell, seed]
    want = [i < DENSE for i in range(FORWARDS)]
    # An untimed clip may capture traces and run more forwards than the request has: its flags are only recorded.
    if kind == "timed" and rec["dense_flags"] != want:
        PROBLEMS.append(f"{cell} {arm} s{seed}: dense flags {rec['dense_flags']}, expected {want}")
    if kind == "timed" and rec["interpolations"] != (arm == "base"):
        PROBLEMS.append(f"{cell} {arm} s{seed}: {rec['interpolations']} position embedding interpolations")
    return rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t999(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    todo = [c for c in CELLS if not (ROOT / c / "done").exists()]
    if not todo:
        logger.info("t999: every cell is done already")
        return
    assert not [k for k in os.environ if k.startswith("H3_SOL_")], "a Sol variable is set"
    _record_dense_flags()
    _count_interpolations()
    t = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        lora_path=str(LORA),
        lora_strength=1.0,
        video_shift=6.0,
        audio_shift=None,
    )
    job = os.environ.get("T999_JOB", "")
    logger.info(f"t999 load {time.perf_counter() - t:.1f} s, default {pipeline._requested_sol_schedule()!r}")
    for name in MODULE_STAGES:
        _stage(pm, name, name)
    for name in PIPELINE_STAGES:
        _stage(pipeline, name, name)
    est = [3.0 * FORWARDS]  # seconds of the last clip that compiled nothing

    def timed(cell):
        rows = [json.loads(line) for line in (ROOT / cell / "results.jsonl").read_text().splitlines()]
        return [r for r in rows if r["kind"] == "timed"]

    first = [True]

    def run(cell, clip):
        need = est[0] + {"first": 80, "warm": 45}.get(clip["kind"], 0)  # an untimed clip compiles or recaptures
        if not first[0] and time.time() + need + 15 > DEADLINE:
            raise _OutOfTime(f"{cell} {clip}: {DEADLINE - time.time():.0f} s left, needs {need:.0f} s")
        first[0] = False
        out_dir = ROOT / cell
        out_dir.mkdir(parents=True, exist_ok=True)
        frames, task = _cell(cell)
        rec = _gen(pipeline, cell, clip["seed"], clip["arm"], clip["kind"])
        rec.update(clip, **fasth3_ab.host_state())
        rec.update(
            stage_steps=[DENSE, FORWARDS - DENSE],
            dense_steps=DENSE,
            forwards=FORWARDS,
            model="lightx2v",
            adapter=LORA.stem,
            frames=frames,
            cell=cell,
            task=task,
            job=job,
            host=os.uname().nodename,
            utc=time.strftime("%F %T", time.gmtime()),
        )
        if not sum((rec["cache_misses"] or {}).values()):
            est[0] = rec["wall_s"]
        with (out_dir / "results.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(
            f"t999 clip {cell} {clip['arm']} s{clip['seed']} {clip['kind']} wall {rec['wall_s']} "
            f"interpolations {rec['interpolations']} digest {rec['digest']} sections {rec['sections_s']} "
            f"misses {sum((rec['cache_misses'] or {}).values())}"
        )

    try:
        trace_audio = pipeline.trace_audio
        pipeline.trace_audio, pipeline._warming_audio_trace = False, True
        for cell in sorted(todo, key=lambda c: -_cell(c)[0]):
            run(cell, {"arm": ARMS[0], "seed": SEEDS[0], "kind": "first"})
        pipeline.trace_audio, pipeline._warming_audio_trace = trace_audio, False
        for attr, names in PART_STAGES:
            for name in names:
                _stage(getattr(pipeline, attr, None), name, f"{attr.lstrip('_')}.{name}")
        traced = None
        for cell in todo:
            frames = _cell(cell)[0]
            if trace_audio and traced != frames:
                _audio_trace(pipeline, frames)
                traced = frames

            # The process's first clips ran above, so an arm's block opens with one untimed clip, never two.
            for clip in fasth3_ab.plan({a: [1] for a in ARMS}, SEEDS, done=len(timed(cell)))[1:]:
                run(cell, clip)
            for seed in SEEDS:
                digests = {r["arm"]: r["digest"] for r in timed(cell) if r["seed"] == seed}
                if len(digests) != len(ARMS) or len(set(digests.values())) != 1:
                    PROBLEMS.append(f"{cell} s{seed}: the arms' clips differ: {digests}")
            (ROOT / cell / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC job {job}\n")
            logger.info(f"t999 cell {cell} done")
    except _OutOfTime as e:
        logger.warning(f"t999 out of time, a rerun resumes: {e}")
    finally:
        if PROBLEMS:
            with (ROOT / "problems.txt").open("a") as f:
                f.write("".join(f"job {job}: {p}\n" for p in PROBLEMS))
    assert not PROBLEMS, PROBLEMS
