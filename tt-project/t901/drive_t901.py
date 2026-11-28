# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t901 clip-level A/B of the sparse ring attention plan cache: 10 s clip (243 frames, 1344x768, 8 forwards, tau 1.13).

Arms, each run as a block (fasth3 A/B rules, tt-project/t851/README.md):
- held:  H3_SOL_HOLD=1 with the plan cache patched out (the op gets no plan tensor): the mask is held, the op plans
         every call. The cache-off cell.
- cache: H3_SOL_HOLD=1 as coded: the mask is held, the plan is saved by a generation's first step and reused.
         The cache-on cell. Its video and audio must equal held's bit for bit (md5).
- sol:   no hold (today's default Sol-Attn): what turning H3_SOL_HOLD on buys in all.
held and cache are timed in one process (a pair cut by the job's end is run again); a block's first clip is untimed,
two at process start. Resumes from results.jsonl. Run by clip901.sh, which copies this file beside the H3 tests.
"""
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

sys.path.insert(0, os.environ["T901_DIR"])
import fasth3_ab  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as attn_mod  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402

FRAMES = 243
STEPS = 9  # 8 forwards
DEADLINE = float(os.environ["T901_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T901_ROOT"])
JOB = os.environ.get("T901_JOB", "")
PROMPT = "fox"
TEXT = json.loads(Path(os.environ["T901_PROMPTS"]).read_text())[PROMPT]["render"]
SOLENV = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13"}
ARMS = {"held": {"H3_SOL_HOLD": "1"}, "cache": {"H3_SOL_HOLD": "1"}, "sol": {}}
SEEDS = (0, 1, 2)
ST = {"arm": "sol", "counts": Counter()}


class _Transformer:
    """`ttnn.transformer` as the attention module sees it: counts the sparse calls; the held arm gets no plan."""

    def __getattr__(self, name):
        return getattr(ttnn.transformer, name)

    @staticmethod
    def sparse_ring_sdpa(*args, **kwargs):
        ST["counts"]["sparse"] += 1
        ST["counts"]["mask_held"] += bool(kwargs.get("plan_reuse"))
        if ST["arm"] == "held":
            kwargs.update(plan=None, plan_reuse=False)
        ST["counts"]["plan_given"] += kwargs.get("plan") is not None
        return ttnn.transformer.sparse_ring_sdpa(*args, **kwargs)


class _Ttnn:
    transformer = _Transformer()

    def __getattr__(self, name):
        return getattr(ttnn, name)


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _plan(recs):
    """held and cache until one job holds every timed clip of both, then sol until its timed clips are on record."""
    timed = {(r["arm"], r["seed"], r["job"]) for r in recs if r["kind"] == "timed"}
    pair = any(all((a, s, j) in timed for a in ("held", "cache") for s in SEEDS) for _, _, j in timed)
    sol = all(any((a, s) == ("sol", seed) for a, s, _ in timed) for seed in SEEDS)
    out = []
    for arm in ([] if pair else ["held", "cache"]) + ([] if sol else ["sol"]):
        clips = [dict(arm=arm, prompt=PROMPT, seed=s, kind="timed") for s in SEEDS]
        out += [dict(clips[0], kind="warm") for _ in range(1 if out else 2)] + clips
    return out


def _gen(pipeline, seed):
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
        out = pipeline(
            TEXT, seed=seed, num_frames=FRAMES, height=768, width=1344, num_inference_steps=STEPS, on_event=on_event
        )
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
        "md5_video": hashlib.md5(np.ascontiguousarray(np.asarray(out.video))).hexdigest(),
        "md5_audio": hashlib.md5(torch.as_tensor(out.audio[0]).float().cpu().numpy().tobytes()).hexdigest(),
    }
    return rec


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t901_clip(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    log, mark = ROOT / "results.jsonl", ROOT / "done"
    todo = _plan(_records())
    logger.info(f"t901 plan: {[(c['arm'], c['seed'], c['kind']) for c in todo]}")
    if not todo:
        mark.write_text("resumed with nothing left\n")
        return
    attn_mod.ttnn = _Ttnn()
    os.environ.update(SOLENV)
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    est, prev = dict(cold=100.0, timed=20.0), None
    for n, clip in enumerate(todo):
        arm, seed, kind = clip["arm"], clip["seed"], clip["kind"]
        opens = arm != prev  # a block's first clip: a change of the Sol request or a new program compiles here
        need = est["cold"] if n == 0 else est["timed"] * 1.25 + (60 if opens else 6)
        if time.time() + need > DEADLINE:
            logger.warning(f"t901 out of time, a rerun resumes: {arm} s{seed} {kind}: needs about {need:.0f} s")
            return
        for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
            del os.environ[key]
        os.environ.update(SOLENV, **ARMS[arm])
        ST.update(arm=arm, counts=Counter())
        state = fasth3_ab.host_state()  # before the clip: the load its decode ran under
        rec = _gen(pipeline, seed)
        prev = arm
        if not opens:
            est["timed"] = rec["wall_s"]
        rec.update(clip, **state)
        rec.update(
            frames=FRAMES,
            steps=STEPS,
            stage_steps=[8],
            cold=opens,
            sol=dict(SOLENV, **ARMS[arm]),
            job=JOB,
            pid=os.getpid(),
        )
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        se = rec["step_end_s"]
        logger.info(
            f"t901 gen {arm} s{seed} {kind}: wall {rec['wall_s']} s, first step {se[0]:.3f} s, "
            f"ms/step {[round(1000 * (b - a)) for a, b in zip(se, se[1:])]}, counts {rec['counts']}, "
            f"md5 {rec['md5_video'][:8]} {rec['md5_audio'][:8]}"
        )
    if not _plan(_records()):
        mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info("t901 clip A/B done")
