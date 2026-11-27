# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t793 batched device driver (copied into the tree for one job, removed after; never committed to the code branch).

One model load serves every cell of T793_CELLS: <frames>:<task>[:<arm>+<arm>], comma separated (default arms
dense+sol). Inside a cell both arms run in the same process, interleaved in mirrored order (cycle 0: a b, cycle 1:
b a, cycle 2: a b, ...), one timed traced gen per arm and cycle (seed = cycle). The pipeline drops its denoise traces
whenever the Sol schedule changes (pipeline_minimax_h3.py `_set_sol_attention`), so the first gen after a change of
arm runs eager and recaptures: that gen is recorded as kind "switch" and never counted. Mirroring halves the switches
and puts each arm equally early and late in the job.
Each gen is a line of <root>/<model>_f<frames>_<task>/<arms>/results.jsonl with its wall time and stage lines
(the method of test_t793_drive.py). A row uses the gens of one process only: `done` names the process (run) whose
cycles count; an unfinished cell is run again from its start by the next job. No picture compare is made.
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import pytest
from loguru import logger
from PIL import Image

import models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 as _tm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T793_ROOT"])
MODEL = os.environ["T793_MODEL"]
CELLS = os.environ["T793_CELLS"]
CYCLES = int(os.environ.get("T793_CYCLES", "3"))
MIN_CYCLES = int(os.environ.get("T793_MIN_CYCLES", str(CYCLES)))  # a cell out of time counts from this many cycles
SWITCH_STEPS = int(os.environ.get("T793_SWITCH_STEPS", "0"))  # steps of a switch gen; 0 = the model's own count
DEADLINE = float(os.environ["T793_DEADLINE"])  # epoch: no gen starts that would run past it
KEYS = Path(os.environ["T793_KEYS"])
LORA = os.environ.get("T793_LORA", "/home/smarton/models/lightx2v-h3-turbo")
BOX = os.environ.get("T793_BOX", "")
JOB = os.environ.get("SLURM_JOB_ID") or os.environ.get("TT_DEVICE_MCP_JOB_TAG", "").split("-")[0]
RUN = f"{JOB or 'nojob'}.{os.getpid()}"
# model -> (pipeline class, create_pipeline extras, num_inference_steps); the same table as test_t793_drive.py
MODELS = {
    "eros8": (MiniMaxH3Pipeline, {}, 9),
    "eros4": (MiniMaxH3Pipeline, {}, 5),
    "base": (MiniMaxH3Pipeline, {}, 50),
    "hyperflow": (
        MiniMaxH3TurboPipeline,
        dict(lora_path=f"{LORA}/minimax_h3_hyperflow_8step_v1.0.safetensors", lora_strength=1.0, video_shift=12.0, audio_shift=3.0),
        9,
    ),
    "lightx2v": (
        MiniMaxH3TurboPipeline,
        dict(lora_path=f"{LORA}/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", lora_strength=1.0, video_shift=6.0, audio_shift=None),
        5,
    ),
}
# arm -> the H3_SOL_* env of a request (everything else unset). sol: the hookup's defaults (forward 1 dense,
# 2 dense layers, tau 1, sinks); solall: every forward sparse, the measured value of the "dense first step" lever.
ARMS = {
    "dense": {},
    "sol": {"H3_SOL_ATTN": "1"},
    "solall": {"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "0"},
}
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
        "vae_encode_s": _r(dur.get("vae_encode")),
        "denoising_s": _r(dur.get("denoising")),
        "preamble_s": _r(first[0] - den[0]) if den and first[0] is not None else None,
        "step1_s": _r(first[1] - first[0]) if first[0] is not None else None,
        "to_step1_end_s": _r(ends[0] - t0) if ends else None,
        "step_ms": [round((b - a) * 1e3, 1) for a, b in zip(ends, ends[1:])],  # step i + 2, end to end
        "step_own_ms": [None if s is None else round((e - s) * 1e3, 1) for s, e in fwd],  # every step, start to end
        "denoise_tail_s": _r(den[1] - ends[-1]) if den and ends else None,
        "audio_s": _r(dur.get("audio")),
        "vae_s": _r(dur.get("vae")),
        "other_s": _r(t1 - t0 - covered),
        "sections": [(name, _r(a - t0), _r(b - t0)) for name, a, b in secs],
        "log": lines,
    }


def _gen(pipeline, task, frames, seed, steps):
    ev, lines = [], []
    STEP_STARTS.clear()

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: "denoise breakdown" in r["message"] or "VAE decode profile" in r["message"],
    )
    keys = {}
    if task == "fl2v":
        keys = {n: Image.open(KEYS / f"key_{f}.png").convert("RGB") for n, f in (("image", "first"), ("last_image", "last"))}
    load1 = os.getloadavg()[0]
    try:
        t0 = time.perf_counter()
        out = pipeline(
            PROMPT, seed=seed, num_frames=frames, height=768, width=1344, num_inference_steps=steps, on_event=on_event, **keys
        )
        t1 = time.perf_counter()
    finally:
        logger.remove(sink)
    rec = _stages(ev, list(STEP_STARTS), t0, t1, lines)
    rec["cache_misses"] = dict(getattr(pipeline, "last_program_cache_misses", None) or {})
    rec["load1"] = load1
    try:
        rec["frames_out"] = int(out.video.shape[0])
    except Exception:  # noqa: BLE001 - a sanity field only
        rec["frames_out"] = None
    return out, rec


def _set_arm(arm):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    os.environ.update(ARMS[arm])


def _force_cold(pipeline):
    """A new cell starts as a new process does: every trace released and each bucket cold, so the next gen runs
    eager and recaptures. The audio decoder's trace goes too: with only the denoise traces released, its trace of the
    last clip length stayed live and its warm for the new length refused (blx04 job 769: "audio CCL is not prepared
    for this decoder/shape; warm before capture")."""
    pipeline.release_traces()
    for state in (*pipeline._buckets.values(), pipeline._request_state):
        state.warm = False


def _plan():
    plan = []
    for cell in CELLS.split(","):
        parts = cell.split(":")
        frames, task = int(parts[0]), parts[1]
        arms = parts[2].split("+") if len(parts) > 2 else ["dense", "sol"]
        assert task in ("t2v", "fl2v") and len(arms) == 2 and all(a in ARMS for a in arms), f"bad cell {cell}"
        plan.append((frames, task, arms, ROOT / f"{MODEL}_f{frames}_{task}" / "+".join(arms)))
    return plan


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t793_alt(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    cls, extra, steps = MODELS[MODEL]
    plan = [p for p in _plan() if not (p[3] / "done").exists()]
    if not plan:
        logger.info("t793 every cell is done already")
        return
    hooked = _hook_step_starts()
    pipeline = cls.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        **extra,
    )
    gens = 0  # gens of this process
    last = None  # (frames, wall seconds of every gen) of the last cell this process finished

    for frames, task, arms, out in plan:
        out.mkdir(parents=True, exist_ok=True)
        log = out / "results.jsonl"
        left = DEADLINE - time.time()
        if last is not None and left < 0.9 * last[1] * frames / last[0]:
            logger.warning(f"t793 out of time before cell f{frames} {task} {'+'.join(arms)}: {left:.0f} s left, a rerun starts it")
            return
        if gens:
            _force_cold(pipeline)
        est = {"switch": 150.0 if not gens else 60.0, "timed": 30.0}
        spent, done_cycles, current, video = 0.0, 0, None, None

        def run(arm, cycle, kind, pos):
            nonlocal gens, spent
            n = SWITCH_STEPS if kind == "switch" and SWITCH_STEPS else steps
            output, rec = _gen(pipeline, task, frames, cycle, n)
            est[kind] = rec["wall_s"]
            spent += rec["wall_s"]
            sol = {k: v for k, v in os.environ.items() if k.startswith("H3_SOL_")}
            rec.update(task=task, cycle=cycle, seed=cycle, kind=kind, pos=pos, model=MODEL, arm=arm, arms=arms, frames=frames)
            rec.update(steps=n, sol=sol, sol_key=repr(getattr(pipeline, "_sol_key", "n/a")), step_hooks=hooked)
            rec.update(host=os.uname().nodename, box=BOX, utc=time.strftime("%F %T", time.gmtime()), job=JOB, pid=os.getpid())
            rec.update(run=RUN, gen_in_process=gens, cells=CELLS)
            gens += 1
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"t793 gen {json.dumps(rec)}")
            return output

        def mark(note):
            (out / "done").write_text(
                json.dumps(dict(run=RUN, cycles=done_cycles, box=BOX, utc=time.strftime("%F %T", time.gmtime()), note=note)) + "\n"
            )

        try:
            pos = 0
            for cycle in range(CYCLES):
                for arm in arms if cycle % 2 == 0 else arms[::-1]:
                    switch = arm != current
                    need = est["timed"] + (est["switch"] if switch else 0.0)
                    if time.time() + 1.25 * need + 10 > DEADLINE:
                        raise _OutOfTime(f"f{frames} {task} {arm} cycle {cycle}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                    if switch:
                        _set_arm(arm)
                        run(arm, cycle, "switch", pos)
                        current = arm
                    video = run(arm, cycle, "timed", pos)
                    pos += 1
                done_cycles = cycle + 1
        except _OutOfTime as e:
            if done_cycles >= MIN_CYCLES:
                mark(f"out of time after {done_cycles} of {CYCLES} cycles")
            logger.warning(f"t793 out of time, a rerun goes on: {e}")
            return
        mark("")
        last = (frames, spent)
        logger.info(f"t793 cell done f{frames} {task} {'+'.join(arms)} cycles={done_cycles} gens_s={spent:.0f}")
        # one clip per cell as evidence the gen is a real clip (speed rows only: nothing is compared)
        if time.time() + 45 < DEADLINE:
            try:
                export_video_audio_yuv(
                    video.video,
                    str(out / f"{task}_c{CYCLES - 1}_{current}.mp4"),
                    fps=video.fps,
                    audio=Audio(waveform=video.audio[0], sampling_rate=video.sampling_rate),
                )
            except Exception as e:  # noqa: BLE001 - the row does not depend on the clip file
                logger.warning(f"t793 clip export failed: {e}")
    logger.info("t793 done")
