# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t974 device driver (from t972's and t941's; copied into the job's tree snapshot, never committed to the code branch).

LightX2V (the 4-step fl2v adapter, sulphur's h3-fast) with sulphur's settings: MiniMaxH3TurboPipeline, task t2va,
yuv420, 1344x768, 4 forwards, video shift 6, warmup off. One model load. A cell is a request kind at a length:
f<frames>_fl2v (first and last key frame), _i2v (start frame only) or _t2v (text only). Its arms run as blocks, each
behind one untimed clip (fasth3_ab.plan); every timed clip is exported (mp4 and audio .npy). The arms:
  def    no Sol variable: the code's own default
  d1     H3_SOL_DENSE_STEPS=1 (1 dense + 3 sparse forwards)
  d2     H3_SOL_DENSE_STEPS=2
  dense  H3_SOL_ATTN=0
Every forward's dense flag is checked against the arm (T974_D1: the cells whose `def` runs 1 dense step on this code).
Each clip's record splits its wall time: the pipeline's sections, each forward's start and end, and named stages
inside them (`parts`: label, start, seconds), timed around the pipeline's own calls with no change to them. After a
cell's `def` clips one more clip (kind `split`, not exported) waits for the device after every stage, so a stage's
time there is its own device work and not what the next blocking read drains.

Every shape's first clip runs before any audio decode trace exists, the longest first; then each length is timed
with only its own audio trace live (t941's job 035: two live audio traces leave Sol-Attn no L1 for its buffers).
T974_PLAN: cells separated by ";", each "<cell>=<arm>,<arm>...". A cell's files go to T974_ROOT/<cell>/; its `done`
file ends it. A rerun resumes after the clips kept. No clip starts that would run past T974_DEADLINE, except the
first of the process.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

ROOT = Path(os.environ["T974_ROOT"])
FORWARDS = 4
SEEDS = [int(s) for s in os.environ.get("T974_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T974_DEADLINE"])
KEYS = Path(os.environ["T974_KEYS"])
LORA = Path(os.environ["T974_LORA"])
D1 = set(filter(None, os.environ.get("T974_D1", "").split(",")))  # cells whose `def` arm runs 1 dense step
ARM_ENV = {"def": {}, "d1": {"H3_SOL_DENSE_STEPS": "1"}, "d2": {"H3_SOL_DENSE_STEPS": "2"}, "dense": {"H3_SOL_ATTN": "0"}}
TASK_KEYS = {"fl2v": {"image": "first", "last_image": "last"}, "i2v": {"image": "first"}, "t2v": {}}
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
PROBLEMS: list[str] = []
MODE = {"sync": False, "mesh": None}


def _cell(cell):
    frames, _, task = cell.partition("_")
    return int(frames[1:]), task


def _dense_steps(arm, cell):
    """Dense forwards the arm must run in this cell; 0 is the Sol-Attn request off (every flag False)."""
    if arm == "dense":
        return 0
    return {"d1": 1, "d2": 2}.get(arm, 1 if cell in D1 else 2)


CELLS = []
for _spec in os.environ["T974_PLAN"].split(";"):
    if _spec.strip():
        _name, _, _arms = _spec.partition("=")
        CELLS.append((_name.strip(), [a for a in _arms.split(",") if a]))


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _wait_device():
    if MODE["sync"] and threading.current_thread() is threading.main_thread():
        ttnn.synchronize_device(MODE["mesh"])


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
                _wait_device()
                PARTS.append((label, t, time.perf_counter()))

        setattr(owner, name, timed)
    except Exception as error:  # noqa: BLE001
        logger.warning(f"t974 no timer on {label}: {error!r}")


def _record_dense_flags():
    inner = MiniMaxH3Transformer3DModel.set_sol_dense_step

    @functools.wraps(inner)
    def recorded(self, dense):
        FLAGS.append((bool(dense), time.perf_counter()))
        return inner(self, dense)

    MiniMaxH3Transformer3DModel.set_sol_dense_step = recorded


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


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _audio_trace(pipeline, frames):
    """Leaves the audio decode trace of exactly this length live: release all, decode it untraced, capture, replay."""
    decoder = pipeline._prepare_audio_decoder()
    decoder.release_trace()
    latent = torch.zeros(2, pipeline.audio_config["latent_channels"], audio_latent_num_frames(frames))
    for traced in (False, True, True):
        decoder(latent, traced=traced)


def _gen(pipeline, cell, seed, arm, kind):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    os.environ.update(ARM_ENV[arm])
    frames, task = _cell(cell)
    keys = {name: Image.open(KEYS / f"key_{f}.png").convert("RGB") for name, f in TASK_KEYS[task].items()}
    ev, lines = [], []

    def on_event(event):
        _wait_device()
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP),
    )
    del FLAGS[:], PARTS[:]
    MODE["sync"] = kind == "split"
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
        MODE["sync"] = False
        logger.remove(sink)
    open_, dur, start, steps = {}, {}, {}, []
    for kind, name, t in ev:
        if kind == "SectionStart":
            open_[name] = t
            start.setdefault(name, t)
        elif kind == "SectionEnd" and name in open_:
            dur[name] = dur.get(name, 0.0) + t - open_.pop(name)
        elif kind == "DenoiseStep":
            steps.append(t)
    den = start.get("denoising", t0)
    rec = {
        "wall_s": round(t1 - t0, 4),
        "sections_s": {key: round(v, 4) for key, v in dur.items()},
        "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
        "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
        "fwd_start_s": [round(t - den, 4) for _, t in FLAGS],
        "dense_flags": [flag for flag, _ in FLAGS],
        "parts": [[label, round(a - t0, 4), round(b - a, 4)] for label, a, b in PARTS],  # start from the call's start
        "sol_key": repr(pipeline._sol_key),
        "sol_schedule": repr(pipeline._sol_schedule),
        "log": lines,
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
        "digest": _digest(out.video, out.audio[0]),
    }
    dense = _dense_steps(arm, cell)
    want = [i < dense for i in range(FORWARDS)]
    # An untimed clip may capture traces and run more forwards than the request has: its flags are only recorded.
    if kind in ("timed", "split") and rec["dense_flags"] != want:
        PROBLEMS.append(f"{cell} {arm} s{seed} {kind}: dense flags {rec['dense_flags']}, expected {want}")
    if (pipeline._sol_key is None) != (arm == "dense"):
        PROBLEMS.append(f"{cell} {arm} s{seed} {kind}: Sol-Attn request {rec['sol_key']}")
    return out, rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t974(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    todo = [(c, arms) for c, arms in CELLS if not (ROOT / c / "done").exists()]
    if not todo:
        logger.info("t974: every cell is done already")
        return
    assert not [k for k in os.environ if k.startswith("H3_SOL_")], "a Sol variable is set"
    MODE["mesh"] = mesh_device
    _record_dense_flags()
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
    job = os.environ.get("T974_JOB", "")
    logger.info(f"t974 load {time.perf_counter() - t:.1f} s, default {pipeline._requested_sol_schedule()!r}")
    for name in MODULE_STAGES:
        _stage(pm, name, name)
    for name in PIPELINE_STAGES:
        _stage(pipeline, name, name)
    est = [3.0 * FORWARDS]  # seconds of the last clip that compiled nothing
    first = [True]

    def run(cell, clip):
        need = est[0] + {"first": 80, "warm": 45}.get(clip["kind"], 0)  # an untimed clip compiles or recaptures
        if not first[0] and time.time() + need + 15 > DEADLINE:
            raise _OutOfTime(f"{cell} {clip}: {DEADLINE - time.time():.0f} s left, needs {need:.0f} s")
        first[0] = False
        out_dir = ROOT / cell
        out_dir.mkdir(parents=True, exist_ok=True)
        frames, task = _cell(cell)
        out, rec = _gen(pipeline, cell, clip["seed"], clip["arm"], clip["kind"])
        dense = _dense_steps(clip["arm"], cell)
        rec.update(clip, **fasth3_ab.host_state())
        rec.update(
            env=ARM_ENV[clip["arm"]],
            stage_steps=[dense, FORWARDS - dense] if dense else [FORWARDS],
            dense_steps=dense or FORWARDS,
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
        if clip["kind"] == "timed":
            t0 = time.perf_counter()
            tag = f"{clip['arm']}_s{clip['seed']}"
            export_video_audio_yuv(
                out.video,
                str(out_dir / f"{tag}.tmp.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            np.save(out_dir / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            os.replace(out_dir / f"{tag}.tmp.mp4", out_dir / f"{tag}.mp4")  # the mp4 marks the clip as kept
            rec["sampling_rate"] = int(out.sampling_rate)
            rec["export_s"] = round(time.perf_counter() - t0, 3)
            rec["audio_md5"] = _md5(out_dir / f"{tag}.audio.npy")
            rec["mp4_md5"] = _md5(out_dir / f"{tag}.mp4")
        if not sum((rec["cache_misses"] or {}).values()) and clip["kind"] != "split":
            est[0] = rec["wall_s"] + rec.get("export_s", 0.0)
        with (out_dir / "results.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(
            f"t974 clip {cell} {clip['arm']} s{clip['seed']} {clip['kind']} wall {rec['wall_s']} "
            f"flags {rec['dense_flags']} sections {rec['sections_s']} misses {sum((rec['cache_misses'] or {}).values())}"
        )

    try:
        trace_audio = pipeline.trace_audio
        pipeline.trace_audio, pipeline._warming_audio_trace = False, True
        for cell in sorted({c for c, _ in todo}, key=lambda c: -_cell(c)[0]):
            run(cell, {"arm": "def", "seed": SEEDS[0], "kind": "first"})
        pipeline.trace_audio, pipeline._warming_audio_trace = trace_audio, False
        for attr, names in PART_STAGES:
            for name in names:
                _stage(getattr(pipeline, attr, None), name, f"{attr.lstrip('_')}.{name}")
        traced = None
        for cell, arms in todo:
            out_dir = ROOT / cell
            frames = _cell(cell)[0]
            if trace_audio and traced != frames:
                _audio_trace(pipeline, frames)
                traced = frames
            order = [(a, s) for a in arms for s in SEEDS]
            kept = [(a, s) for a, s in order if (out_dir / f"{a}_s{s}.mp4").exists()]
            if kept != order[: len(kept)]:
                raise RuntimeError(f"{cell}: kept clips are not a prefix of the plan: {kept}")
            rows = [json.loads(line) for line in (out_dir / "results.jsonl").read_text().splitlines()]
            split = any(r["kind"] == "split" for r in rows)
            # The process's first clips ran above, so an arm's block opens with one untimed clip, never two.
            clips = fasth3_ab.plan({a: [1] for a in arms}, SEEDS, done=len(kept))[1:]
            for i, clip in enumerate(clips):
                run(cell, clip)
                ends_def = clip["arm"] == "def" and (i + 1 == len(clips) or clips[i + 1]["arm"] != "def")
                if ends_def and not split:
                    run(cell, {"arm": "def", "seed": SEEDS[0], "kind": "split"})
            rows = [json.loads(line) for line in (out_dir / "results.jsonl").read_text().splitlines()]
            for seed in SEEDS:
                digests = {r["arm"]: r["digest"] for r in rows if r["kind"] == "timed" and r["seed"] == seed}
                if len(set(digests.values())) != len(digests):
                    PROBLEMS.append(f"{cell} s{seed}: two arms gave one clip: {digests}")
            (out_dir / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC job {job}\n")
            logger.info(f"t974 cell {cell} done")
    except _OutOfTime as e:
        logger.warning(f"t974 out of time, a rerun resumes: {e}")
    finally:
        if PROBLEMS:
            with (ROOT / "problems.txt").open("a") as f:
                f.write("".join(f"job {job}: {p}\n" for p in PROBLEMS))
    assert not PROBLEMS, PROBLEMS
