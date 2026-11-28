# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t977 device check (from t933's drive_t933.py; copied into the job's tree snapshot for one broker job, removed
after; never committed to the code branch).

One process, one model load: 10Eros-Max (the file H3_TRANSFORMER_FILE names; run977.sh: v1t) as sulphur serves it (yuv420, warmup off, 1344x768, the bucketed
path). A plan (T977_PLAN) is a pipeline task, the H3_SOL_* settings of the process and a list of gens in order:
(tag, phase, kind, frames, grid points).
  phase  warm: what a server's warm-up would run (a 4-forward gen per shape); seq: a served request
  kind   text, image (a start frame), ref (one reference image)
Plans:
  one      the one-worker case of order o180: a ref2va pipeline serving reference, text and start-frame jobs at 15,
           10, 6 and 4 s (12 shapes), Sol by H3_SOL_ATTN=1 alone (the preset must come from the file name: tau 1.13,
           3 dense steps), each shape warmed, then each served at 8 and at 4 forwards, every request changing the
           shape and the step count. Audio decodes untraced, as t933's ref2va plan.
  one2     the same process with the two served rounds in the other order (the rest of `one` when 600 s end it)
  default  a t2va pipeline with no H3_SOL_* set (the 10 s default): text and start-frame jobs at 15, 10, 6 and 4 s,
           each warmed, the audio traces captured, then each served at 8 and at 4 forwards.
Per gen, one line of results.jsonl: seconds, the steps' times, the program cache's entries before and after (a request
that adds one compiled at request time), the denoise traces captured before and after (a request that adds one
captured at request time), the frames returned, the step rule's dense steps, the L1 view, the pipeline's own miss
counts, the attention / adaLN / capture log lines, host state. Nothing is asserted on the numbers: the task reads the
table. A gen that raises is recorded and the plan goes on; a served request of a shape whose warm gen failed is
skipped. A rerun starts over: the order in one process is the test.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
from loguru import logger
from PIL import Image

sys.path.insert(0, os.environ["T977_DIR"])
import fasth3_ab  # noqa: E402

import torch  # noqa: E402
import ttnn  # noqa: E402

from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames, video_latent_num_frames  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402

ROOT = Path(os.environ["T977_ROOT"])
KEYS = Path(os.environ["T977_KEYS"])
DEADLINE = float(os.environ["T977_DEADLINE"])
TEXT = json.loads(Path(os.environ["T977_PROMPTS"]).read_text())["fox"]["render"]
F4, F6, F10, F15 = 107, 158, 243, 362  # frames of the 4, 6, 10 and 15 s clips
W, S = "warm", "seq"
# the 12 shapes of one worker, the longest first (it needs the most DRAM), then two rounds of served requests: each
# round serves every shape once, every request changes the shape and the step count, and the second round gives each
# shape the other step count
_WARM12 = [
    ("w15r", W, "ref", F15, 5), ("w15t", W, "text", F15, 5), ("w15i", W, "image", F15, 5),
    ("w10r", W, "ref", F10, 5), ("w10t", W, "text", F10, 5), ("w10i", W, "image", F10, 5),
    ("w6r", W, "ref", F6, 5), ("w6t", W, "text", F6, 5), ("w6i", W, "image", F6, 5),
    ("w4r", W, "ref", F4, 5), ("w4t", W, "text", F4, 5), ("w4i", W, "image", F4, 5),
]
_R1 = [
    ("15r8", S, "ref", F15, 9), ("4t4", S, "text", F4, 5), ("10i8", S, "image", F10, 9), ("6r4", S, "ref", F6, 5),
    ("15t8", S, "text", F15, 9), ("4i4", S, "image", F4, 5), ("10r8", S, "ref", F10, 9), ("6t4", S, "text", F6, 5),
    ("15i8", S, "image", F15, 9), ("4r4", S, "ref", F4, 5), ("10t8", S, "text", F10, 9), ("6i4", S, "image", F6, 5),
]
_R2 = [
    ("15r4", S, "ref", F15, 5), ("4t8", S, "text", F4, 9), ("10i4", S, "image", F10, 5), ("6r8", S, "ref", F6, 9),
    ("15t4", S, "text", F15, 5), ("4i8", S, "image", F4, 9), ("10r4", S, "ref", F10, 5), ("6t8", S, "text", F6, 9),
    ("15i4", S, "image", F15, 5), ("4r8", S, "ref", F4, 9), ("10t4", S, "text", F10, 5), ("6i8", S, "image", F6, 9),
]
_ONE = dict(task="ref2va", env={"H3_SOL_ATTN": "1"}, audio="eager")
PLANS = {
    "one": dict(_ONE, gens=_WARM12 + _R1 + _R2),
    "one2": dict(_ONE, gens=_WARM12 + _R2 + _R1),  # the rest of `one` when 600 s did not hold both rounds
    "default": dict(task="t2va", env={}, gens=[
        ("w15t", W, "text", F15, 5), ("w15i", W, "image", F15, 5), ("w10t", W, "text", F10, 5), ("w10i", W, "image", F10, 5),
        ("w6t", W, "text", F6, 5), ("w6i", W, "image", F6, 5), ("w4t", W, "text", F4, 5), ("w4i", W, "image", F4, 5),
        ("10t8", S, "text", F10, 9), ("4i4", S, "image", F4, 5), ("15t8", S, "text", F15, 9), ("6i4", S, "image", F6, 5),
        ("10i8", S, "image", F10, 9), ("4t4", S, "text", F4, 5), ("15i8", S, "image", F15, 9), ("6t4", S, "text", F6, 5),
        ("10t4", S, "text", F10, 5), ("4i8", S, "image", F4, 9), ("15t4", S, "text", F15, 5), ("6i8", S, "image", F6, 9),
        ("10i4", S, "image", F10, 5), ("4t8", S, "text", F4, 9), ("15i4", S, "image", F15, 5), ("6t8", S, "text", F6, 9),
    ]),
}
# task 977: the shapes sulphur warms at these two rungs (a text and an image gen at 10 s, a text gen at 6 s), then the
# spec's four requests and one more round of the two other shapes. Warm gens also read back every 5th pre-pass mask.
PLANS["cell"] = dict(task="t2va", env={}, gens=[
    ("w10t", W, "text", F10, 5), ("w10i", W, "image", F10, 5), ("w6t", W, "text", F6, 5),
    ("10t8", S, "text", F10, 9), ("10i8", S, "image", F10, 9), ("6t8", S, "text", F6, 9), ("10t8b", S, "text", F10, 9),
    ("10i8b", S, "image", F10, 9), ("6t8b", S, "text", F6, 9),
])
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sol_mod  # noqa: E402

DIAG = {"on": False, "n": 0, "samples": [], "broken": None}


def _kept_share(prepass, mask):
    """Kept share of one layer's block mask over real (query block, key block) cells, heads included (from t946)."""
    geo = prepass.geo
    mesh_shape = tuple(prepass.mesh_device.shape)
    devs = ttnn.get_device_tensors(mask)
    ranks = [devs[s * mesh_shape[1]] if prepass.sp_axis == 0 else devs[s] for s in range(geo.shards)]
    cols = torch.cat([torch.arange(s * geo.nb_pad, s * geo.nb_pad + geo.nb) for s in range(geo.shards)])
    kept = total = 0
    for t in ranks:
        m = ttnn.to_torch(t)[0, :, : geo.nb][..., cols] != 0  # [H, nb, nb * shards]
        kept += int(m.sum())
        total += m.numel()
    return kept / total


def _install():
    orig_forward = sol_mod.SolPrepass.forward

    def forward(self, *args, **kwargs):
        out = orig_forward(self, *args, **kwargs)
        if DIAG["on"]:
            idx = DIAG["n"]
            DIAG["n"] += 1
            if idx % 5 == 0 and DIAG["broken"] is None:
                try:
                    DIAG["samples"].append(_kept_share(self, out["block_mask"]))
                except Exception as e:  # the read-out must never cost the gen
                    DIAG["broken"] = repr(e)[:300]
                    logger.warning(f"t977 mask read-back failed, off for this job: {DIAG['broken']}")
        return out

    sol_mod.SolPrepass.forward = forward


def _kept():
    """The mean kept share over the sampled pre-pass calls of the gen just run."""
    vals = DIAG["samples"]
    if not vals:
        return {"calls": DIAG["n"], "error": DIAG["broken"]}
    return {"calls": DIAG["n"], "samples": len(vals), "mean": round(sum(vals) / len(vals), 4),
            "min": round(min(vals), 4), "max": round(max(vals), 4)}


PLAN = PLANS[os.environ["T977_PLAN"]]
KEEP = ("attention:", "adaLN tables", "program cache misses", "captur", "VAE decode profile")
# first guesses in seconds for a shape's first gen (it compiles) and a later one, by frames
COLD = {F4: 20, F6: 25, F10: 35, F15: 50}
WARM = {F4: 8, F6: 12, F10: 18, F15: 30}


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _l1(mesh_device, kind=None):
    """The L1 view between gens (bytes per bank): what stays allocated then is held for good."""
    view = ttnn.get_memory_view(mesh_device, kind or ttnn.BufferType.L1)
    return {"allocated": view.total_bytes_allocated_per_bank, "free": view.total_bytes_free_per_bank,
            "largest_free": view.largest_contiguous_bytes_free_per_bank}


def _traces(pipeline):
    """The denoise traces captured so far (one per shape and attention mode)."""
    transformer = pipeline._transformer
    if transformer is None:
        return 0
    # the traced method is `block_stack` since the step cache landed (bc3430de84e); `run_blocks` before it
    traced = getattr(type(transformer), "block_stack", None) or type(transformer).run_blocks
    tracers = [getattr(traced, "_tracers", {}).get(transformer), *getattr(traced, "_tracers_keyed", {}).get(transformer, {}).values()]
    return sum(bool(tracer.trace_captured) for tracer in tracers if tracer is not None)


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
    before = (mesh_device.num_program_cache_entries(), len(pipeline._buckets), _traces(pipeline))
    out, error = None, None
    t = time.perf_counter()
    try:
        out = pipeline(TEXT, seed=seed, num_frames=frames, height=768, width=1344, num_inference_steps=points, on_event=on_event, **kw)
    except Exception as e:  # recorded; the plan goes on
        error = e
    finally:
        end = time.perf_counter()
        logger.remove(sink)
    after = (mesh_device.num_program_cache_entries(), len(pipeline._buckets), _traces(pipeline))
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
        "traces": list((before[2], after[2])),
        "traces_added": after[2] - before[2],
        "misses": dict(pipeline.last_program_cache_misses),
        "l1": _l1(mesh_device), "dram": _l1(mesh_device, ttnn.BufferType.DRAM),
        "log": lines[:60],
    }
    if out is not None:
        rec["frames_out"] = [int(out.num_frames), int(out.video.shape[0])]
        rec["audio_samples"] = int(out.audio.shape[-1])
    try:  # the step rule of this request: which forwards ran dense
        latent = video_latent_num_frames(frames)
        rec["dense"] = "".join(
            "d" if pipeline._sol_schedule is None or pipeline._is_sol_dense_step(step, num_latent_frames=latent, keyframes=kind == "image") else "s"
            for step in range(points - 1)
        )
    except Exception as e:
        rec["dense"] = f"{type(e).__name__}: {e}"[:200]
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
    logger.info(f"t977 audio traces captured for {sorted(lengths)} frames in {took:.1f} s, +{added} programs")
    return round(took, 3)


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t977(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    _install()
    ROOT.mkdir(parents=True, exist_ok=True)
    log, mark = ROOT / "results.jsonl", ROOT / "done"
    log.write_text("")
    base_env = PLAN["env"]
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
    up = {"up_s": round(time.perf_counter() - t0, 1), "task": PLAN["task"], "file": str(pipeline.transformer_file), "env": base_env,
          "l1": _l1(mesh_device), "dram": _l1(mesh_device, ttnn.BufferType.DRAM), "programs": mesh_device.num_program_cache_entries()}
    with log.open("a") as f:
        f.write(json.dumps(dict(up, tag="up", phase="up")) + "\n")
    logger.info(f"t977 pipeline up {json.dumps(up)}")
    # warm gens decode audio untraced and keep their CCL pairs; traces are captured before the first served request
    trace_audio = pipeline.trace_audio and PLAN.get("audio") != "eager"
    pipeline.trace_audio, pipeline._warming_audio_trace = False, True
    seen, warmed, stopped, capture_s = set(), set(), None, None
    for i, (tag, phase, kind, frames, points, *rest) in enumerate(PLAN["gens"]):
        seed = next((r for r in rest if isinstance(r, int)), 0)
        need = (WARM if (kind, frames) in seen else COLD)[frames] + (40 if not seen else 0)
        if time.time() + need > DEADLINE:
            stopped = f"out of time before {tag}: {DEADLINE - time.time():.0f} s left, needs about {need} s"
            logger.warning(f"t977 {stopped}")
            break
        state = fasth3_ab.host_state()
        if phase == S and (kind, frames) not in warmed:
            with log.open("a") as f:
                f.write(json.dumps(dict(state, i=i, tag=tag, phase=phase, kind=kind, frames=frames, points=points, forwards=points - 1,
                                        skipped="the warm gen of this shape failed")) + "\n")
            continue
        if phase == S and trace_audio and capture_s is None:
            capture_s = _capture_audio(pipeline, mesh_device, {f for _, f in warmed})
            pipeline.trace_audio, pipeline._warming_audio_trace = True, False
        DIAG.update(on=phase == W, n=0, samples=[])
        output, rec, error = _gen(pipeline, mesh_device, kind, frames, points, seed)
        DIAG["on"] = False
        if phase == W:
            rec["kept"] = _kept()
        # the (tau, pooled) this request ran its sparse steps on, as the pipeline and the transformer hold it
        rec["variant"] = [repr(getattr(pipeline, "_sol_key", (None, None))[1]), repr(getattr(pipeline._transformer, "_sol_variant", "?"))]
        seen.add((kind, frames))
        if error is None:
            warmed.add((kind, frames))
        if capture_s:
            rec["audio_capture_before_s"], capture_s = capture_s, 0  # before this request, outside its wall_s
        del output
        rec.update(state, i=i, tag=tag, phase=phase, kind=kind, frames=frames, points=points, forwards=points - 1, seed=seed,
                   sol=os.environ.get("H3_SOL_ATTN", "unset"), task=PLAN["task"], job=os.environ.get("T977_JOB", ""))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t977 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
    if stopped is None:
        mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info("t977 done")
    else:
        (ROOT / "stopped").write_text(stopped + "\n")
