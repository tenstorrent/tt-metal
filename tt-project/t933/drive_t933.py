# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t933 device proof (copied into the job's tree snapshot for one broker job, removed after; never committed to the
code branch).

One process, one model load: 10Eros-Max Mystic (v1tm) as sulphur serves it (yuv420, warmup off, 1344x768, the bucketed
path), Sol forced by H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 unless the plan names another setting. A plan
(T933_PLAN) is a pipeline task and a list of gens in order: (tag, phase, kind, frames, grid points).
  phase  warm: what a server's warm-up would run (a 4-forward gen per shape); seq: a served request, its clip written
  kind   text, image (a start frame), ref (one reference image)
Per gen, one line of results.jsonl: seconds from the request to the first step's end, the steps' times, the program
cache's entries before and after (a request that adds one compiled at request time), the pipeline's own miss
counts, its buckets, the attention / adaLN / capture log lines, host state. Nothing is asserted on the numbers: the
task reads the table. A rerun starts over: the order is the test. A gen that raises is recorded and the plan goes on
only where the plan marks it `try`; a warm gen that raises never ends the plan, and a served request of a shape
whose warm failed is skipped.

Audio: the decoder's traces are per length and coexist only when every length decoded untraced before the first
capture (the pipeline's own warm-up order: `_warm_audio_decode`, then `_capture_audio`). So the warm gens before
the first served request decode audio untraced and keep their CCL pairs, then each warmed length's trace is
captured and replayed once, and from there every gen decodes traced. A plan with audio="eager" never traces
(sulphur's ref2va warm captures no audio trace either).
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
from loguru import logger
from PIL import Image

sys.path.insert(0, os.environ["T933_DIR"])
import fasth3_ab  # noqa: E402

import torch  # noqa: E402
import ttnn  # noqa: E402

from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ROOT = Path(os.environ["T933_ROOT"])
KEYS = Path(os.environ["T933_KEYS"])
DEADLINE = float(os.environ["T933_DEADLINE"])
TEXT = json.loads(Path(os.environ["T933_PROMPTS"]).read_text())["fox"]["render"]
F4, F6, F10, F15 = 107, 158, 243, 362  # frames of the 4, 6, 10 and 15 s clips
W, S = "warm", "seq"
PLANS = {
    # the preset's landing e2e (10Eros-Max Turbo, v1t, no H3_SOL_* set): 6 s text at 8 forwards must run the default
    # (3 dense + 5 sparse); a 10 s clip must run every step dense and compile nothing once its shape is warm; a change
    # of length back and forth compiles nothing; H3_SOL_ATTN=0 runs the dense ring
    "preset": dict(task="t2va", env={}, gens=[
        ("p6.cold", W, "text", F6, 9), ("p10.cold", W, "text", F10, 9), ("p6.s0", S, "text", F6, 9),
        ("p10.s0", S, "text", F10, 9), ("p6.back", S, "text", F6, 9), ("p10.back", S, "text", F10, 9),
        ("off6.cold", W, "text", F6, 9, "off"), ("off6.s0", S, "text", F6, 9, "off"),
    ]),
    # text and start-frame jobs on the t2va pipeline: 15, 10, 6 and 4 s warmed by 4-forward gens (the longest first:
    # it needs the most DRAM), then a request sequence that changes step count or shape each time
    "t2va": dict(task="t2va", gens=[
        ("w15t", W, "text", F15, 5), ("w15i", W, "image", F15, 5), ("w10t", W, "text", F10, 5), ("w10i", W, "image", F10, 5),
        ("w6t", W, "text", F6, 5), ("w6i", W, "image", F6, 5), ("w4t", W, "text", F4, 5), ("w4i", W, "image", F4, 5),
        ("6t8", S, "text", F6, 9), ("6t4", S, "text", F6, 5), ("10i8", S, "image", F10, 9), ("10i4", S, "image", F10, 5),
        ("6t8b", S, "text", F6, 9), ("10t4", S, "text", F10, 5), ("6i8", S, "image", F6, 9), ("4i4", S, "image", F4, 5),
        ("15t8", S, "text", F15, 9, "try"), ("4t8", S, "text", F4, 9), ("15i4", S, "image", F15, 5, "try"),
        ("6t8c", S, "text", F6, 9),
    ]),
    # reference jobs, and text and start-frame jobs on the same ref2va pipeline (one worker, one pipeline)
    "ref2va": dict(task="ref2va", audio="eager", gens=[
        ("w10r", W, "ref", F10, 5), ("w6r", W, "ref", F6, 5), ("w6t", W, "text", F6, 5), ("w6i", W, "image", F6, 5),
        ("6r8", S, "ref", F6, 9), ("6r4", S, "ref", F6, 5), ("6t8", S, "text", F6, 9), ("10r8", S, "ref", F10, 9),
        ("6r8b", S, "ref", F6, 9), ("10r4", S, "ref", F10, 5), ("6t4", S, "text", F6, 5), ("6i8", S, "image", F6, 9, "try"),
        ("6r8c", S, "ref", F6, 9),
    ]),
    # (B): 10 s text and image, the default route (no H3_SOL_* set) against dense (H3_SOL_ATTN=0), arms as blocks,
    # seeds 0 and 1, each block behind its own untimed clip
    "default10": dict(task="t2va", env={}, gens=[
        ("def.w10t", W, "text", F10, 9), ("def.w10i", W, "image", F10, 9),
        ("def.10t.s0", S, "text", F10, 9, 0), ("def.10t.s1", S, "text", F10, 9, 1),
        ("def.10i.s0", S, "image", F10, 9, 0), ("def.10i.s1", S, "image", F10, 9, 1),
        ("dense.w10t", W, "text", F10, 9, "off"), ("dense.10t.s0", S, "text", F10, 9, 0, "off"),
        ("dense.10t.s1", S, "text", F10, 9, 1, "off"), ("dense.10i.s0", S, "image", F10, 9, 0, "off"),
        ("dense.10i.s1", S, "image", F10, 9, 1, "off"),
    ]),
    # the Sol L1 fix (one semaphore pool for every pre-pass): 10Eros-Max Turbo (v1t), Sol forced, six shapes in one
    # process (text and image at 10, 6 and 4 s), each warmed and then served at the other step count; job 014 threw
    # at the 4th padded length. Every record carries the L1 view after its gen.
    "l1fix": dict(task="t2va", gens=[
        ("w10t", W, "text", F10, 5), ("w10i", W, "image", F10, 5), ("w6t", W, "text", F6, 5), ("w6i", W, "image", F6, 5),
        ("w4t", W, "text", F4, 5), ("w4i", W, "image", F4, 5),
        ("10t8", S, "text", F10, 9), ("4i4", S, "image", F4, 5), ("6i8", S, "image", F6, 9), ("10i4", S, "image", F10, 5),
        ("4t8", S, "text", F4, 9), ("6t4", S, "text", F6, 5), ("10t8b", S, "text", F10, 9),
    ]),
}
PLAN = PLANS[os.environ["T933_PLAN"]]
FORCED = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3"}
KEEP = ("attention:", "adaLN tables", "program cache misses", "captur", "VAE decode profile")
# first guesses in seconds for a shape's first gen (it compiles) and a later one, by frames
COLD = {F4: 30, F6: 40, F10: 55, F15: 85}
WARM = {F4: 10, F6: 14, F10: 22, F15: 32}


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _l1(mesh_device):
    """The L1 view between gens (bytes per bank): what stays allocated then is held for good."""
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
    return {"allocated": view.total_bytes_allocated_per_bank, "free": view.total_bytes_free_per_bank,
            "largest_free": view.largest_contiguous_bytes_free_per_bank}


def _gen(pipeline, mesh_device, kind, frames, points, seed):
    marks, steps, lines = {}, [], []

    def on_event(event):
        now = time.perf_counter()
        name = type(event).__name__
        if name == "DenoiseStep":
            steps.append(now)
        elif name in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    key = Image.open(KEYS / "key_first.png").convert("RGB")
    kw = {"image": dict(image=key), "ref": dict(references=[MiniMaxH3Reference(image=key)])}.get(kind, {})
    sink = logger.add(
        lambda m: lines.append(m.record["message"][:300]),
        level="INFO",
        filter=lambda r: any(k in r["message"] for k in KEEP) or fasth3_ab.keep(r["message"]),
    )
    before = (mesh_device.num_program_cache_entries(), len(pipeline._buckets))
    out, error = None, None
    t = time.perf_counter()
    try:
        out = pipeline(TEXT, seed=seed, num_frames=frames, height=768, width=1344, num_inference_steps=points, on_event=on_event, **kw)
    except Exception as e:  # recorded; the caller decides whether the plan goes on
        error = e
    finally:
        end = time.perf_counter()
        logger.remove(sink)
    after = (mesh_device.num_program_cache_entries(), len(pipeline._buckets))
    start = marks.get("denoising", [t])[0]
    rec = {
        "wall_s": round(end - t, 3),
        "to_denoise_s": round(start - t, 3),  # the prompt (and image) encode before the first forward
        "to_first_step_s": round(steps[0] - t, 3) if steps else None,
        "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
        # a section's start and end marks alternate: its time is the sum of the pairs
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
        "programs": list((before[0], after[0])),
        "programs_added": after[0] - before[0],
        "buckets": list((before[1], after[1])),
        "misses": dict(pipeline.last_program_cache_misses),
        "l1": _l1(mesh_device),
        "log": lines[:60],
    }
    if error is not None:
        rec["error"] = f"{type(error).__name__}: {error}"[:600]
    return out, rec, error


def _capture_audio(pipeline, mesh_device, lengths):
    """The audio decode trace of each length, then one replay (its input copy is a program of its own), as the
    pipeline's `_capture_audio` does for every served duration."""
    decoder = pipeline._prepare_audio_decoder()
    channels = pipeline.audio_config["latent_channels"]
    t, before = time.perf_counter(), mesh_device.num_program_cache_entries()
    for _ in range(2):
        for frames in sorted(lengths):
            decoder(torch.zeros(2, channels, audio_latent_num_frames(frames)), traced=True)
    took, added = time.perf_counter() - t, mesh_device.num_program_cache_entries() - before
    logger.info(f"t933 audio traces captured for {sorted(lengths)} frames in {took:.1f} s, +{added} programs")
    return round(took, 3)


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t933(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "clips").mkdir(exist_ok=True)
    log, mark = ROOT / "results.jsonl", ROOT / "done"
    log.write_text("")
    base_env = PLAN.get("env", FORCED)
    for k in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[k]
    os.environ.update(base_env)
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task=PLAN["task"],
        vae_output_type="yuv420",
        warmup=False,
    )
    logger.info(f"t933 pipeline up in {time.perf_counter() - t0:.1f} s: task {PLAN['task']}, file {pipeline.transformer_file}, env {base_env}, L1 {_l1(mesh_device)}")
    # warm gens decode audio untraced and keep their CCL pairs; traces are captured before the first served request
    trace_audio = pipeline.trace_audio and PLAN.get("audio") != "eager"
    pipeline.trace_audio, pipeline._warming_audio_trace = False, True
    seen, warmed, stopped, capture_s = set(), set(), None, None
    for i, (tag, phase, kind, frames, points, *rest) in enumerate(PLAN["gens"]):
        seed = next((r for r in rest if isinstance(r, int)), 0)
        need = (WARM if (kind, frames) in seen else COLD)[frames] + (40 if not seen else 0)
        if time.time() + need > DEADLINE:
            stopped = f"out of time before {tag}: {DEADLINE - time.time():.0f} s left, needs about {need} s"
            logger.warning(f"t933 {stopped}")
            break
        os.environ.pop("H3_SOL_ATTN", None)
        os.environ.update(base_env)
        if "off" in rest:
            os.environ["H3_SOL_ATTN"] = "0"
        state = fasth3_ab.host_state()
        if phase == S and (kind, frames) not in warmed:
            with log.open("a") as f:
                f.write(json.dumps(dict(state, i=i, tag=tag, phase=phase, kind=kind, frames=frames, points=points, forwards=points - 1,
                                        skipped="the warm gen of this shape failed")) + "\n")
            continue
        if phase == S and trace_audio and capture_s is None:
            capture_s = _capture_audio(pipeline, mesh_device, {f for _, f in warmed})
            pipeline.trace_audio, pipeline._warming_audio_trace = True, False
        output, rec, error = _gen(pipeline, mesh_device, kind, frames, points, seed)
        seen.add((kind, frames))
        if error is None:
            warmed.add((kind, frames))
        if capture_s:
            rec["audio_capture_before_s"], capture_s = capture_s, 0  # before this request, outside its wall_s
        if phase == S and output is not None:
            stem = ROOT / "clips" / f"{i:02d}_{tag}"
            export_video_audio_yuv(output.video, f"{stem}.mp4", fps=output.fps, audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate))
            np.save(f"{stem}.npy", torch.as_tensor(output.audio[0]).float().cpu().numpy())  # the raw track, for the served export
            rec["clip"] = f"{stem}.mp4"
        del output
        rec.update(state, i=i, tag=tag, phase=phase, kind=kind, frames=frames, points=points, forwards=points - 1, seed=seed,
                   sol=os.environ.get("H3_SOL_ATTN", "unset"), task=PLAN["task"], job=os.environ.get("T933_JOB", ""))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t933 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        if error is not None and phase == S and "try" not in rest:
            raise error
    if stopped is None:
        mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info("t933 done")
    else:
        (ROOT / "stopped").write_text(stopped + "\n")
