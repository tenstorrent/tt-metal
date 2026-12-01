# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1071 blx04 driver for the compile stall of a first-seen prompt length and a first-seen size rung (from t1070's
drive_t1070_reuse.py and t1065's drive_t1065.py): one t2va pipeline of Mystic 0.25 (v1tm025), loaded once with
sulphur's worker switches (set by run1071.sh before the load), yuv420, warmup=False, on serving's ladder (a rung every
2048 rows, sulphur's h3_dense_ladder), with the prompt reuse at its default (on).

One request shape: the start and last frame of T1071_CASE, 1344x768, 10 s (243 frames), 4 forwards, one seed. Only
the prompt changes: the tree's own filler prompt (`_filler_prompt`, one token a word) at a token count that picks the
encoder's 256-token bucket and the denoise rung. Before every clip the remembered requests are forgotten, so every
clip is a first-seen request and pays the whole prompt encode, as an answer with its own prompt does.

Blocks, in order (name, prompt tokens, clips):
  short  60   2   bucket 2304, rung 77824: the first clip is the process's cold clip
  long   350  2   bucket 2560, rung 77824: with `short`, what serving's load warm covers (its warm prompts: 49 and 379)
  fix    650  1   only with T1071_ARM=after: the proposed extra warm clip (bucket 2816 and rung 79872)
  rung   460  3   bucket 2560, rung 79872: the first clip is the first-seen rung (arm before)
  len    700  3   bucket 2816, rung 79872: the first clip is the first-seen prompt bucket (arm before)
Each clip records its wall and section times, step times, presentation tokens, packed rows and rung, programs added,
program cache misses by section, DRAM in use after it, and the sha256 of the decoded frames and of the audio.
measure1071.py reads both arms' rows. A preempted job starts over: the clips need one process.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

sys.path.insert(0, os.environ["T1071_DIR"])  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

import torch  # noqa: E402
import ttnn  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402

ROOT = Path(os.environ["T1071_ROOT"])
CASE = json.loads(Path(os.environ["T1071_CASE"]).read_text())
DEADLINE = float(os.environ["T1071_DEADLINE"])
ARM = os.environ["T1071_ARM"]
assert ARM in ("before", "after"), ARM
FORWARDS, SEED, HEIGHT, WIDTH, FRAMES = 4, 4243, 768, 1344, 243
#: serving's ladder extension (sulphur ltx-server worker.py, h3_dense_ladder): a rung every 2048 rows up to 131072
BUCKET_STEP, DENSE_TOP = 2048, 131072
#: block: (prompt tokens, clips, the encoder bucket and the rung it must land in)
BLOCKS = [("short", 60, 2, 2304, 77824), ("long", 350, 2, 2560, 77824), ("fix", 650, 1, 2816, 79872),
          ("rung", 460, 3, 2560, 79872), ("len", 700, 3, 2816, 79872)]
if ARM == "before":
    BLOCKS = [block for block in BLOCKS if block[0] != "fix"]
KEEP = ("packed sequence", "program cache misses", "denoise breakdown", "attention:", "captured", "adaLN tables",
        "prompt encode reused", "presentation tokens on device")
TOKENS = re.compile(r"encoding (\d+) presentation tokens")

FLAGS: list[bool] = []
_set_dense = MiniMaxH3Transformer3DModel.set_sol_dense_step


def _record_dense(self, dense):
    FLAGS.append(bool(dense))
    return _set_dense(self, dense)


MiniMaxH3Transformer3DModel.set_sol_dense_step = _record_dense


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _dram(mesh_device):
    """DRAM in use, as the device's allocator reports it (the numbers are recorded as given)."""
    try:
        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        return {name: int(getattr(view, name)) for name in (
            "num_banks", "total_bytes_per_bank", "total_bytes_allocated_per_bank", "total_bytes_free_per_bank",
            "largest_contiguous_bytes_free_per_bank") if hasattr(view, name)}
    except Exception as err:  # extra: its failure is recorded, the clip's row stands
        return {"error": f"{type(err).__name__}: {err}"[:200]}


def _gen(pipeline, mesh_device, prompt, frames):
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(lambda m: lines.append(m.record["message"][:400]), level="INFO",
                      filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP))
    del FLAGS[:]
    programs = mesh_device.num_program_cache_entries()
    pipeline._prompt_reuse.clear()  # a first-seen request: the encoder runs, nothing is read back
    try:
        t0 = time.perf_counter()
        out = pipeline(prompt, seed=SEED, num_frames=FRAMES, height=HEIGHT, width=WIDTH,
                       num_inference_steps=FORWARDS + 1, on_event=on_event, **frames)
        t1 = time.perf_counter()
    finally:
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
    ends = [round(t - den, 4) for t in steps]  # from the start of the denoising section
    tokens = [int(m.group(1)) for line in lines for m in [TOKENS.search(line)] if m]
    rows = pipeline.last_seq_len
    rec = {"wall_s": round(t1 - t0, 4), "sections_s": {key: round(v, 4) for key, v in dur.items()},
           "step_end_s": ends, "step_s": [round(b - a, 4) for a, b in zip([0.0, *ends], ends)],
           "flags": "".join("d" if flag else "s" for flag in FLAGS), "log": lines,
           "presentation_tokens": tokens[0] if tokens else None,
           "packed_rows": int(rows.logical), "rung": int(rows.padded),
           "reused": any("prompt encode reused" in line for line in lines),
           "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
           "programs_before": programs, "programs_after": mesh_device.num_program_cache_entries(),
           "dram": _dram(mesh_device)}
    return out, rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1071(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    os.environ.pop(pm._PROMPT_REUSE_ENV, None)  # the default: on
    frames = {"image": Image.open(CASE["first"]).convert("RGB"), "last_image": Image.open(CASE["last"]).convert("RGB")}
    t0 = time.perf_counter()
    pipeline = pm.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    # serving's ladder: 10 s with two keyframes pads to 77824 rows there, to 82688 on the tree's own 4x8 ladder
    tree_ladder, sp = tuple(pipeline.bucket_ladder), pipeline.sp_factor
    assert isinstance(sp, int) and not pipeline.trace_denoise and pipeline.bucket_denoise, "not a bucketed, untraced denoise"
    assert not getattr(pipeline, "dynamic_length", False) and BUCKET_STEP % (sp * 32) == 0
    top = min(DENSE_TOP, tree_ladder[-1])
    extra = set(range(BUCKET_STEP * -(-tree_ladder[0] // BUCKET_STEP), top + 1, BUCKET_STEP)) - set(tree_ladder)
    pipeline.bucket_ladder = tuple(sorted(set(tree_ladder) | extra))
    setup = {"arm": ARM, "up_s": round(time.perf_counter() - t0, 1), "file": str(pipeline.transformer_file),
             "trace_denoise": bool(pipeline.trace_denoise), "trace_audio": bool(pipeline.trace_audio),
             "sol": repr(pipeline._requested_sol_schedule()), "programs": mesh_device.num_program_cache_entries(),
             "tree_ladder": list(tree_ladder), "rungs": len(pipeline.bucket_ladder), "rungs_added": len(extra),
             "case": {key: CASE[key] for key in ("ex", "first", "last")}, "seed": SEED, "forwards": FORWARDS,
             "blocks": BLOCKS, "dram": _dram(mesh_device), "job": os.environ.get("T1071_JOB", ""),
             "kernel_cache": os.environ.get("TT_METAL_CACHE", ""), "utc": time.strftime("%F %T", time.gmtime())}
    logger.info(f"t1071 pipeline up {json.dumps(setup)}")
    (ROOT / "setup.json").write_text(json.dumps(setup) + "\n")
    stopped = None
    for block, tokens, clips, bucket, rung in BLOCKS:
        prompt = pipeline._filler_prompt(tokens)
        for n in range(clips):
            name = f"{block}{n + 1}"
            if time.time() + (75 if not n else 14) > DEADLINE:  # a clip that compiles may take a minute
                stopped = f"before {name}: {DEADLINE - time.time():.0f} s left"
                break
            state = fasth3_ab.host_state()
            logger.info(f"t1071 clip {name} starts")
            out, rec = _gen(pipeline, mesh_device, prompt, frames)
            rec.update(state, clip=name, block=block, arm=ARM, first=(n == 0), prompt_tokens=tokens,
                       job=os.environ.get("T1071_JOB", ""), host=os.uname().nodename,
                       utc=time.strftime("%F %T", time.gmtime()))
            clip = out.video.result() if hasattr(out.video, "result") else out.video
            clip = np.ascontiguousarray(clip)  # the decoded frames, raw, before any encode
            sound = torch.as_tensor(out.audio[0]).float().cpu().numpy()
            rec.update(frames_shape=list(clip.shape), frames_sha256=hashlib.sha256(clip.tobytes()).hexdigest(),
                       audio_sha256=hashlib.sha256(sound.tobytes()).hexdigest())
            del out, clip, sound
            # the block's premise: the prompt landed in the encoder bucket and the rung it was picked for
            padded = -(-(rec["presentation_tokens"] or 0) // 256) * 256
            rec.update(encoder_bucket=padded, as_planned=(padded, rec["rung"]) == (bucket, rung))
            with (ROOT / "results.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"t1071 clip {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
            if not rec["as_planned"]:
                logger.warning(f"t1071 clip {name}: bucket {padded}, rung {rec['rung']}, planned {bucket}, {rung}")
        if stopped:
            break
    if stopped:
        (ROOT / "stopped").write_text(stopped + "\n")
        logger.warning(f"t1071 out of time {stopped}: a rerun starts over")
        return
    (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
