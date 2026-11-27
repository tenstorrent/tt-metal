# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t847 stage-start driver (FastH3 #847, follow-up of #789; copied into the tree for one device job, never committed
to the code branch).

#789's timed loop (arms alternate gen by gen, seeds vary, an mp4 export after every gen) showed every stage start
0.2-1.5 s slower than gens of one arm repeated (no export, seed 0). This driver separates the three differences and
records where the time goes. 10Eros-Max as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, t2v),
T847_FRAMES frames, 4 forwards, one process, the setup of tt-project/t789/test_t789_drive.py.
Gens: #789's warm-ups (k=0 until two walls agree, then the low-res rung k=3, then one k=0), then the phases of PLAN
in order: the arm k (low-res first steps; 0 = the default schedule), the seed, whether an mp4 export follows the gen
and whether the call timeline is recorded.
Each gen is one line of results.jsonl: the wall time, the pipeline's sections, the end of every denoise step from
the start of the denoising section, the pipeline's own breakdown lines, and "calls": every Python or C call of the
main thread inside the denoising section that took CALL_MS or longer, as [name, called from, start s (from the
section's start), duration s, depth], from sys.setprofile. Read with sum847a.py. `done` marks the plan complete; no
gen starts that would run past T847_DEADLINE.
"""

from __future__ import annotations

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

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import LOWRES_SCALE_ENV, LOWRES_STEPS_ENV, MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["T847_OUT"])
FRAMES = int(os.environ.get("T847_FRAMES", "158"))
DEADLINE = float(os.environ["T847_DEADLINE"])  # epoch: no gen but the first starts that would run past it
FORWARDS, KLOW, MAX_WARM, CALL_MS, MAX_CALLS = 4, 3, 3, 3.0, 6000
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = ("denoise breakdown", "VAE decode profile", "packed sequence", "program cache misses", "attention:")
# (phase, [(k, seed)...], export after each gen, record the call timeline)
PLAN = [
    ("rep_k0", [(0, 0)] * 4, False, True),  # one arm repeated: #789's fast case
    ("rep_k3", [(KLOW, 0)] * 3, False, True),
    ("alt", [(0, 0), (KLOW, 0)] * 3, False, True),  # arms alternate, nothing else changes
    ("rep_k0_seeds", [(0, 1), (0, 2), (0, 3)], False, True),  # only the seed changes
    ("rep_k0_export", [(0, 0)] * 3, True, True),  # only an export between gens
    ("alt_seeds_export", [(k, s) for s in range(3) for k in (0, KLOW)], True, True),  # #789's timed loop
    ("rep_k0_again", [(0, 0)] * 2, False, True),  # does it go back?
    ("alt_export_plain", [(0, 0), (KLOW, 0)] * 2, True, False),  # no timeline: does recording it change the stamps?
    ("rep_k0_plain", [(0, 0)] * 2, False, False),
]


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # the job's time limit ends like Ctrl-C: fixtures close the mesh


class _Timeline:
    """sys.setprofile hook of the main thread: every call that took CALL_MS or longer, with its caller and depth."""

    def __init__(self):
        self.t0, self.stack, self.calls = time.perf_counter(), [], []

    def __call__(self, frame, event, arg):
        now = time.perf_counter()
        if event == "call":
            self.stack.append((frame, now))
        elif event == "c_call":
            self.stack.append((None, now))  # C calls nest strictly: the next c_return is this one's
        elif self.stack:
            key = frame if event == "return" else None
            if self.stack[-1][0] is not key:  # a frame entered before the hook was set
                return
            start = self.stack.pop()[1]
            if (now - start) * 1e3 >= CALL_MS and len(self.calls) < MAX_CALLS:
                if event == "return":
                    code, back = frame.f_code, frame.f_back
                    name = f"{code.co_name} ({os.path.basename(code.co_filename)}:{code.co_firstlineno})"
                else:
                    back = frame
                    name = getattr(arg, "__qualname__", None) or getattr(arg, "__name__", None) or type(arg).__name__
                where = f"{os.path.basename(back.f_code.co_filename)}:{back.f_lineno}" if back is not None else ""
                self.calls.append([name, where, round(start - self.t0, 4), round(now - start, 4), len(self.stack)])


def _gen(pipeline, seed, k, timeline):
    for key, value in ((LOWRES_STEPS_ENV, str(k) if k else ""), (LOWRES_SCALE_ENV, "")):
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)
    ev, lines, hook = [], [], [None]

    def on_event(event):
        kind, name = type(event).__name__, getattr(event, "name", None)
        if timeline and name == "denoising" and kind == "SectionEnd":
            sys.setprofile(None)
        ev.append((kind, name, time.perf_counter()))
        if timeline and name == "denoising" and kind == "SectionStart":
            hook[0] = _Timeline()
            sys.setprofile(hook[0])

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
            num_inference_steps=FORWARDS + 1,
            on_event=on_event,
        )
        t1 = time.perf_counter()
    finally:
        sys.setprofile(None)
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
        "log": lines,
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
        "calls": hook[0].calls if hook[0] else None,
    }
    return out, rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t847_start(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clips").mkdir(exist_ok=True)
    log, done = OUT / "results.jsonl", OUT / "done"
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    est, count = [0.0], [0]  # the first gen always starts

    def run(phase, k, seed, export, timeline):
        if time.time() + est[0] + 10 > DEADLINE:
            raise _OutOfTime(f"{phase} k{k} s{seed}: {DEADLINE - time.time():.0f} s left, needs {est[0]:.0f} s")
        out, rec = _gen(pipeline, seed, k, timeline)
        est[0] = rec["wall_s"]
        if export:
            t0 = time.perf_counter()
            tag = OUT / "clips" / f"g{count[0]:02d}_k{k}_s{seed}"
            export_video_audio_yuv(
                out.video, f"{tag}.mp4", fps=out.fps, audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
            )
            np.save(f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            rec["export_s"] = round(time.perf_counter() - t0, 3)
            est[0] += rec["export_s"]
        del out
        rec.update(n=count[0], phase=phase, k=k, seed=seed, export=export, timeline=timeline, frames=FRAMES)
        rec.update(forwards=FORWARDS, host=os.uname().nodename, utc=time.strftime("%F %T", time.gmtime()))
        count[0] += 1
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        short = {key: v for key, v in rec.items() if key not in ("calls", "log")}
        logger.info(f"t847 gen {json.dumps(short)}")
        return rec["wall_s"]

    def warm(k):
        prev = None
        for _ in range(MAX_WARM):
            wall = run(f"warm_k{k}", k, 0, False, False)
            if prev is not None and abs(wall - prev) <= 0.03 * prev:
                break
            prev = wall

    try:
        warm(0)
        warm(KLOW)
        run("warm_k0", 0, 0, False, False)
        for phase, gens, export, timeline in PLAN:
            for k, seed in gens:
                run(phase, k, seed, export, timeline)
    except _OutOfTime as e:
        logger.warning(f"t847 out of time: {e}")
        return
    done.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t847 done")
