# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t890 device driver (drive_t880.py's gen and record code with test_t773_drive.py's pre-pass modes; copied into the
task's own worktree for one broker job, removed after; never committed to the code branch).

10Eros-Max v1.0 Turbo as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, 8 forwards), 10 s (243 frames),
Sol-Attn as the card sets it at this commit (H3_SOL_ATTN=1 H3_SOL_TAU=1.13: every forward sparse). On 4x8 the denoise
runs eager, so the modes below (a patch of SolPrepass.forward) act on every call. Modes, each an arm:
  sol        the pre-pass as it is
  held       #773's mode: a layer returns the mask and pooled K/V of its first call of the clip (forward 1); forwards
             2-8 run no pre-pass work (no pool, gathers, route, and no barrier)
  hostdelay  sol plus 0.6 ms of host busy-wait in front of every pre-pass (no device work)
  pre2x      the whole pre-pass twice (the first result freed): #773's +30 ms a step, repeated here
  heldpre    held's outputs go to the sparse op, but the whole pre-pass still runs and its result is freed: the
             device and host work of sol with the inputs of held
  maskheld   only the mask is held from forward 1 (SolPrepass's own mask_reuse); pool and gathers run every call, so
             the correction term sees current block means: what a plan cache inside the op would need
  solsync / heldsync   one clip each with a device sync around every pre-pass stage and the sparse op
  dense      Sol off
Blocks run in PLAN order; a block with timed clips sits behind one untimed clip (two at process start, as
fasth3_ab.plan does). Every gen is a line of results.jsonl in fasth3_ab's shape plus the per-call host times of the
pre-pass and of the sparse op's dispatch, call counts and the md5 of the frames. Saved clips: <arm>/<prompt>_s<seed>
.mp4, .npy (waveform) and .y8.npy (luma of every 8th frame, for PSNR), written outside the timed call.
A rerun skips what is recorded.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

sys.path.insert(0, os.environ["T890_DIR"])
import fasth3_ab  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as attn_mod  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sol_mod  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

FRAMES = int(os.environ.get("T890_FRAMES", "243"))
DEADLINE = float(os.environ["T890_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T890_ROOT"])
TEXTS = {k: v["render"] for k, v in json.loads(Path(os.environ["T890_PROMPTS"]).read_text()).items()}
STEPS = 9  # 8 forwards
SOLENV = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13"}
HELD_MODES = ("held", "heldpre", "heldsync")
T = [("fox", s, "timed") for s in (0, 1, 2)]
TS = [(p, s, k, True) for p, s, k in T]  # saved
TN = [(p, s, k, False) for p, s, k in T]
SPEECH = [("ex5", 0, "clip", True)]
# (arm, [(prompt, seed, kind, save)]): the timing blocks first, then the clips for the quality check
PLAN = [
    ("sol", TS),
    ("held", TS),
    ("hostdelay", TN),
    ("pre2x", TN),
    ("heldpre", TN),
    ("sol", SPEECH),
    ("held", SPEECH),
    ("maskheld", [("fox", 0, "clip", True), ("fox", 1, "clip", True)] + SPEECH),
    ("solsync", [("fox", 0, "diag", False)]),
    ("heldsync", [("fox", 0, "diag", False)]),
    ("dense", [("fox", 0, "warm", True), ("fox", 1, "timed", True), ("fox", 2, "timed", True)] + SPEECH),
]
EST = dict(cold=100.0, timed=20.0)  # first guesses in seconds; a gen replaces them

ST = {"mode": "sol", "diag": False, "counts": Counter(), "host": {}, "sync": {}}
ORIG: dict = {}
HELD_OUT: dict[int, dict] = {}
KEEP: set[int] = set()
SEEN: dict[int, object] = {}


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _stem(arm, prompt, seed):
    return ROOT / arm / f"{prompt}_s{seed}"


def _plan(recs):
    """PLAN minus what is recorded. A block with timed clips left gets one untimed clip in front, two at process
    start. When timed clips of a patched arm are left and `sol` has none, `sol` is timed again first: an arm is
    compared with the `sol` block of its own process."""
    have = {(r["arm"], r["prompt"], r["seed"]) for r in recs if r["kind"] in ("timed", "clip", "diag")}

    def left(arm, items):
        out = []
        for prompt, seed, kind, save in items:
            saved = Path(f"{_stem(arm, prompt, seed)}.mp4").exists()
            done = saved if kind == "warm" else (arm, prompt, seed) in have and (saved or not save)
            if not done:
                out.append(dict(arm=arm, prompt=prompt, seed=seed, kind=kind, save=save))
        return out

    blocks = [(arm, left(arm, items)) for arm, items in PLAN]
    timed = {arm for arm, items in blocks if any(i["kind"] == "timed" for i in items)}
    if timed - {"sol", "dense"} and "sol" not in timed:
        blocks.insert(0, ("sol", [dict(arm="sol", prompt=p, seed=s, kind=k, save=False) for p, s, k in T]))
    out = []
    for arm, items in blocks:
        if not items:
            continue
        if any(i["kind"] == "timed" for i in items) and items[0]["kind"] != "warm":
            out += [dict(items[0], kind="warm", save=False) for _ in range(1 if out else 2)]
        out += items
    return out


class _Ttnn:
    """`ttnn` as the attention module sees it: deallocate() spares the tensors a held mode keeps."""

    def __getattr__(self, name):
        return getattr(ttnn, name)

    @staticmethod
    def deallocate(t, *args, **kwargs):
        if id(t) not in KEEP:
            ttnn.deallocate(t, *args, **kwargs)


def _stage(label, fn, host=False):
    """fn, counted; `host`: its host time per call kept; in a sync gen, timed between two device syncs."""

    def wrapper(*args, **kwargs):
        ST["counts"][label] += 1
        if ST["diag"]:
            ttnn.synchronize_device(ST["mesh"])
            t = time.perf_counter()
            out = fn(*args, **kwargs)
            ttnn.synchronize_device(ST["mesh"])
            ST["sync"].setdefault(label, []).append(round((time.perf_counter() - t) * 1e3, 3))
            return out
        if not host:
            return fn(*args, **kwargs)
        t = time.perf_counter()
        out = fn(*args, **kwargs)
        ST["host"].setdefault(label, []).append(round((time.perf_counter() - t) * 1e3, 3))
        return out

    return wrapper


def _release_held():
    """Free what the last held or maskheld clip kept; every layer routes afresh on its next call."""
    for held in HELD_OUT.values():
        for t in held.values():
            ttnn.deallocate(t)
    HELD_OUT.clear()
    for prepass in SEEN.values():
        mask = prepass._held_mask
        if mask is not None and mask.is_allocated():
            ttnn.deallocate(mask)
        prepass.mask_reuse = 1
        prepass.reset_mask_reuse()
    KEEP.clear()


def _install(mesh_device):
    ST["mesh"] = mesh_device
    cls = sol_mod.SolPrepass
    for name in ("_run_pool", "_gather", "_run_route", "forward"):
        ORIG[name] = getattr(cls, name)
    cls._run_pool = _stage("pool", ORIG["_run_pool"])
    cls._gather = _stage("gather", ORIG["_gather"])
    cls._run_route = _stage("route", ORIG["_run_route"])
    ttnn.transformer.sparse_ring_sdpa = _stage("sparse", ttnn.transformer.sparse_ring_sdpa, host=True)
    attn_mod.ttnn = _Ttnn()
    orig = ORIG["forward"]

    def patched(self, q, k, v, scale):
        mode = ST["mode"]
        SEEN.setdefault(id(self), self)
        if mode == "hostdelay":
            end = time.perf_counter() + 0.0006
            while time.perf_counter() < end:
                pass
        if mode in HELD_MODES:
            held = HELD_OUT.get(id(self))
            if held is None:
                held = HELD_OUT[id(self)] = orig(self, q, k, v, scale=scale)
                KEEP.update(id(t) for t in held.values())
            elif mode == "heldpre":
                for t in orig(self, q, k, v, scale=scale).values():
                    ttnn.deallocate(t)
            return held
        if mode == "maskheld":
            self.mask_reuse = 1 << 20  # the clip's first call routes, every later call of this layer reuses its mask
            out = orig(self, q, k, v, scale=scale)
            ST["counts"]["mask_reused"] += bool(self.last_mask_reused)
            KEEP.add(id(out["block_mask"]))  # the caller's free spares it; _release_held frees it
            return out
        if mode == "pre2x":
            for t in orig(self, q, k, v, scale=scale).values():
                ttnn.deallocate(t)
        return orig(self, q, k, v, scale=scale)

    def forward(self, q, k, v, *, scale, report_density=False):
        ST["counts"]["prepass"] += 1
        t = time.perf_counter()
        out = patched(self, q, k, v, scale)
        ST["host"].setdefault("prepass", []).append(round((time.perf_counter() - t) * 1e3, 3))
        return out

    cls.forward = forward


def _set_arm(arm):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    if arm != "dense":
        os.environ.update(SOLENV)
    _release_held()
    ST.update(mode=arm, diag=arm.endswith("sync"), counts=Counter(), host={}, sync={})


def _gen(pipeline, prompt, seed):
    marks, steps, lines = {}, [], []

    def on_event(event):
        now = time.perf_counter()
        kind = type(event).__name__
        if kind == "DenoiseStep":
            steps.append(now)
        elif kind in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    def wanted(r):
        m = r["message"]
        return fasth3_ab.keep(m) or "denoise breakdown" in m or m.startswith("attention:")

    sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO", filter=wanted)
    t = time.perf_counter()
    try:
        out = pipeline(TEXTS[prompt], seed=seed, num_frames=FRAMES, height=768, width=1344, num_inference_steps=STEPS, on_event=on_event)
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
        "counts": dict(ST["counts"]),
        "host_ms": ST["host"],
    }
    if ST["sync"]:
        rec["sync_ms"] = ST["sync"]
    return out, rec


def _write(output, stem):
    video = np.asarray(output.video)
    export_video_audio_yuv(
        output.video,
        f"{stem}.mp4",
        fps=output.fps,
        audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
    )
    np.save(f"{stem}.npy", torch.as_tensor(output.audio[0]).float().cpu().numpy())
    np.save(f"{stem}.y8.npy", np.ascontiguousarray(video[::8, : video.shape[1] * 2 // 3]))


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t890(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    log, mark = ROOT / "results.jsonl", ROOT / "done"
    todo = _plan(_records())
    logger.info(f"t890 plan: {[(c['arm'], c['prompt'], c['seed'], c['kind']) for c in todo]}")
    if not todo:
        mark.write_text("resumed with nothing left\n")
        return
    _install(mesh_device)
    os.environ.update(SOLENV)
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    est, prev = dict(EST), None
    try:
        for n, clip in enumerate(todo):
            arm, prompt, seed, kind = clip["arm"], clip["prompt"], clip["seed"], clip["kind"]
            cold = n == 0 or (arm == "dense") != (prev == "dense")  # first gen, or a change of the Sol request
            need = est["cold"] if cold else est["timed"] * (1.6 if arm.endswith("sync") else 1.25) + 6
            if time.time() + need > DEADLINE:
                logger.warning(f"t890 out of time, a rerun resumes: {arm} {prompt} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                return
            _set_arm(arm)
            state = fasth3_ab.host_state()  # before the clip: the load its decode ran under
            output, rec = _gen(pipeline, prompt, seed)
            prev = arm
            if not cold and not arm.endswith("sync"):
                est["timed"] = rec["wall_s"]
            t = time.perf_counter()
            rec["md5_video"] = hashlib.md5(np.ascontiguousarray(np.asarray(output.video))).hexdigest()
            stem = _stem(arm, prompt, seed)
            if clip["save"] and not Path(f"{stem}.mp4").exists():
                stem.parent.mkdir(parents=True, exist_ok=True)
                _write(output, stem)
            rec["after_s"] = round(time.perf_counter() - t, 2)
            rec.update(clip, **state)
            rec.update(frames=FRAMES, steps=STEPS, stage_steps=[8], cold=cold, sol={} if arm == "dense" else SOLENV, job=os.environ.get("T890_JOB", ""))
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            se = rec["step_end_s"]
            logger.info(
                f"t890 gen {arm} {prompt} s{seed} {kind}: wall {rec['wall_s']} s, first step {se[0]:.3f} s, "
                f"ms/step {[round(1000 * (b - a)) for a, b in zip(se, se[1:])]}, counts {rec['counts']}, "
                f"md5 {rec['md5_video'][:8]}, after {rec['after_s']} s"
            )
    finally:
        _release_held()
    mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t890 done")
