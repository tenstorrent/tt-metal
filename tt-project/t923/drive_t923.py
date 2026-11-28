# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t923 device driver (from t916's and t790's; copied into the job's snapshot tree for one broker job, removed
after; never committed to the code branch).

FastH3 Preview v1 (base MiniMax-H3 with the bundle's dense-datafree adapter merged, strength 1.0, the bundle's own
rungs 999/749/500/250, video shift 12, audio shift 3, task t2va, yuv420, warmup off) at 243 frames, 1344x768,
4 forwards, one ring attention matmul fidelity per process: run923.sh leaves MINIMAX_H3_SDPA_MM_FIDELITY unset for
the hifi arm (the default, HiFi2) and sets it to LoFi for the lofi arm; the attention reads it when it is built.
Blocks: dense (no H3_SOL_* set) and sol = NVIDIA's Sol-H3 policy for t2v and i2v (Sol-H3 h3_runtime/engine.py:327-334:
tau 1.0, 1 dense step, blocks 0-1 dense, prefix sink), for the text job and the first-frame image job (NVIDIA's
I2V is first-frame conditioning: `image` alone). hifi: text dense, text sol, image dense, image sol; lofi: text sol,
image sol. The pipeline reads H3_SOL_* per request. Run order from fasth3_ab.plan: each block behind one untimed
clip (it runs eager and recaptures the traces), two at the start of the process. Each gen, untimed too, is a line
of results.jsonl in fasth3_ab's shape (wall_s, sections_s, step_end_s, stage_steps, log, host state). Timed clips
are written as <sol>/<task>_s<seed>.mp4 and .npy (the waveform), outside the timed call.
A rerun skips the timed gens already recorded.
The fill arm only builds the pipeline: with T923_MERGED set, the transformer's state dict is read from
merge923.py's merged file (the dict `_read_safetensors` would build), and the build writes the device weight cache.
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
from PIL import Image

sys.path.insert(0, os.environ["T923_DIR"])
import fasth3_ab  # noqa: E402

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ARM = os.environ["T923_ARM"]  # fill, or hifi / lofi: the label of this process's fidelity
SEEDS = [int(s) for s in os.environ.get("T923_SEEDS", "0,1,2,3,4").split(",")]
DEADLINE = float(os.environ["T923_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T923_ROOT"])
KEYS = Path(os.environ["T923_KEYS"])
MERGED = os.environ.get("T923_MERGED", "")
FRAMES = 243
FORWARDS = 4  # the bundle's rungs; num_inference_steps stays None, so the pipeline takes them
PROMPT = (  # the Sol sheet's (#828), as #790 and #916 ran it; key_first.png is this scene's first frame
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
SOL = {
    "dense": {},
    # Sol-H3 h3_runtime/engine.py:327-334 (t2v and i2v): tau=1.0, dense_steps=1, dense_layers=2, sink_mode="prefix"
    "sol": {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.0", "H3_SOL_DENSE_STEPS": "1", "H3_SOL_DENSE_LAYERS": "2", "H3_SOL_SINKS": "1"},
}
ORDER = {
    "hifi": [("t2v", "dense"), ("t2v", "sol"), ("i2v", "dense"), ("i2v", "sol")],
    "lofi": [("t2v", "sol"), ("i2v", "sol")],
}
# block -> forwards per stage (dense steps, then sparse)
STAGES = {f"{FRAMES}.{task}.{sol}": [1, 3] if sol == "sol" else [4] for task, sol in ORDER.get(ARM, [])}
# first guesses in seconds (#790's FastH3 jobs 789 and 840 on blx04): a block's first clip and a timed clip with
# its export; a gen replaces them
EST = dict(opens=40.0, timed=18.0)
FIRST = 60.0  # the process's first clip


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _set_arm(sol):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    os.environ.update(SOL[sol])


def _read_merged():
    """A cold fill reads merge923.py's file: the state dict `_read_safetensors` would build, already merged."""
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
        logger.info(f"t923 reading the merged transformer {MERGED} ({self.merged_targets} targets)")
        return load_file(MERGED)

    MiniMaxH3TurboPipeline._read_safetensors = read


def _gen(pipeline, task, seed):
    marks, steps, lines = {}, [], []

    def on_event(event):
        now = time.perf_counter()
        kind = type(event).__name__
        if kind == "DenoiseStep":
            steps.append(now)
        elif kind in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    keys = {"image": Image.open(KEYS / "key_first.png").convert("RGB")} if task == "i2v" else {}
    sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO", filter=lambda r: fasth3_ab.keep(r["message"]))
    t = time.perf_counter()
    try:
        out = pipeline(PROMPT, seed=seed, num_frames=FRAMES, height=768, width=1344, on_event=on_event, **keys)
    finally:
        end = time.perf_counter()
        logger.remove(sink)
    start = marks["denoising"][0]
    rec = {
        "wall_s": round(end - t, 4),
        # a section's start and end marks alternate: its time is the sum of the pairs
        "sections_s": {name: round(sum(m[1::2]) - sum(m[0::2]), 4) for name, m in marks.items()},
        "step_end_s": [round(s - start, 4) for s in steps],
        "log": lines,
    }
    return out, rec


def _write(output, stem):
    export_video_audio_yuv(
        output.video,
        f"{stem}.mp4",
        fps=output.fps,
        audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
    )
    np.save(f"{stem}.npy", torch.as_tensor(output.audio[0]).float().cpu().numpy())


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t923(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    log, mark = ROOT / "results.jsonl", ROOT / "done"
    todo = fasth3_ab.plan(STAGES, SEEDS, done=sum(r["kind"] == "timed" for r in _records()))
    if ARM != "fill" and not todo:
        mark.write_text("resumed with nothing left\n")
        return
    if MERGED:
        _read_merged()
    t_load = time.time()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        lora_path=os.environ["T923_LORA"],
        lora_strength=1.0,
        video_shift=12.0,
        audio_shift=3.0,
    )
    rungs = list(pipeline.base_timesteps or [])
    logger.info(f"t923 pipeline ready in {time.time() - t_load:.0f} s: arm {ARM}, bundle rungs {rungs}, merged file {MERGED or 'not used'}")
    assert len(rungs) == FORWARDS, f"the bundle gives {rungs}, not {FORWARDS} rungs"
    if ARM == "fill":
        return  # run923.sh checks the cache entry and writes the marker
    # the fidelity the built attention holds: the proof of which arm ran (None is the op's default, HiFi2)
    in_force = str(next(iter(pipeline._transformer.transformer_blocks)).attn.sdpa_matmul_fidelity)
    assert ("LoFi" in in_force) == (ARM == "lofi"), f"arm {ARM} but the attention holds {in_force}"
    est, ran = dict(EST), 0
    for i, clip in enumerate(todo):
        block, seed, kind = clip["arm"], clip["seed"], clip["kind"]
        _, task, sol = block.split(".")
        opens = kind == "warm" and (i + 1 == len(todo) or todo[i + 1]["kind"] == "timed")
        # a block's first clip starts only if a timed one fits behind it
        need = FIRST if ran == 0 else est["opens"] + est["timed"] if opens else est["timed"] * 1.3
        if time.time() + need > DEADLINE:
            logger.warning(f"t923 out of time, a rerun resumes: {block} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return
        _set_arm(sol)
        state = fasth3_ab.host_state()  # before the clip: the load its decode ran under
        t0 = time.time()
        output, rec = _gen(pipeline, task, seed)
        assert len(rec["step_end_s"]) == FORWARDS, f"{len(rec['step_end_s'])} forwards, not {FORWARDS}"
        if kind == "timed":
            stem = ROOT / sol / f"{task}_s{seed}"
            stem.parent.mkdir(parents=True, exist_ok=True)
            _write(output, stem)
        took = time.time() - t0
        if ran == 0:
            pass  # the process's first clip pays the first captures: no guide to the rest
        elif opens:
            est["opens"] = max(est["opens"], took)
        elif kind == "timed":
            est["timed"] = took
        ran += 1
        rec.update(clip, **state)
        rec.update(
            task=task, sol_arm=sol, frames=FRAMES, steps=FORWARDS + 1, rungs=rungs, stage_steps=STAGES[block],
            sol=SOL[sol], fidelity=ARM, fidelity_in_force=in_force, export_s=round(took - rec["wall_s"], 3),
            job=os.environ.get("T923_JOB", ""), utc=time.strftime("%F %T", time.gmtime()),
        )  # fmt: skip
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t923 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
    mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t923 done")
