# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t925 device driver (from t875's; copied into the job's tree snapshot, never committed to the code branch).

10Eros-Max as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, 243 frames), one model load. It times
the parts of a clip that the stage sections do not split, with host timestamps taken around the pipeline's own
calls (wrappers set from here: the pipeline's code is not changed):
  spans   [name, start s from the request's start, seconds, depth] for the text encode's parts, the set-up before
          step 1, every forward's dispatch, every device sync (the wait), the level uploads, the latents' way back
          to the host, the audio and video decodes;
  vae     the decoder's own profile of the clip (last_decode_profile).
A span without a sync inside it is host time only (ttnn dispatches ahead of the devices): the device time of
that work shows in the next `sync` span.

T925_PLAN: cells separated by ";", each "<cell>=<arm>,<arm>..." with an arm "forwards:k[@scale][+opt...]":
  k=0: the default; "4:2@2/3": the first 2 of 4 forwards at 2/3 size; +sol: H3_SOL_ATTN=1;
  +probe: one extra sync after the text encode and one before every forward (splits host dispatch from the
          devices' backlog), and the decode hands its frames out (first decoded frame);
  +new:   a prompt of another length on every clip (same encoder and denoise bucket), as a served request has.
A cell named switch* runs its arms once each in the order given (no untimed clips, kind "switch"): what a change
of the step count costs. Other cells run each arm as a block behind one untimed clip (two at the process start),
by fasth3_ab.plan. A cell's records go to T925_ROOT/<cell>/results.jsonl; its `done` file ends it; a rerun resumes
after the timed clips kept (a switch cell starts over: the AdaLN tables are per process).
No clip starts that would run past T925_DEADLINE, except the first of the process.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

import models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as pipeline_module
import ttnn
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import LOWRES_SCALE_ENV, LOWRES_STEPS_ENV, MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.tracing import StateTensor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

ROOT = Path(os.environ["T925_ROOT"])
FRAMES = int(os.environ.get("T925_FRAMES", "243"))
SEEDS = [int(s) for s in os.environ.get("T925_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T925_DEADLINE"])
# job 927's prompt (273 presentation tokens: the encoder pads it to 512)
PROMPT = json.load(open(os.environ["T925_CASES"]))["ex1"]["t2v"]
EXTRA = (
    " Soft film grain.",
    " Shallow depth of field, soft film grain, natural colours.",
    " Natural colours.",
    " Handheld camera, natural colours, gentle motion, warm evening light.",
    " Gentle motion.",
)
KEEP = (
    "denoise breakdown",
    "packed sequence",
    "presentation tokens",
    "program cache misses",
    "attention:",
    "low-res first stage",
    "does not apply to this request",
    "adaLN",
    "reusing the encoded prompt",
)
# what one clip records: None between clips
CLIP = {"spans": None, "t0": 0.0, "probe": False, "depth": 0}


def _span(name, fn):
    def timed(*args, **kwargs):
        spans = CLIP["spans"]
        if spans is None:
            return fn(*args, **kwargs)
        depth = CLIP["depth"]
        CLIP["depth"] = depth + 1
        t = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            CLIP["depth"] = depth
            spans.append([name, round(t - CLIP["t0"], 5), round(time.perf_counter() - t, 5), depth])

    return timed


def _hook(pipeline, mesh_device):
    """Host timestamps around the pipeline's own calls."""
    sync = ttnn.synchronize_device
    ttnn.synchronize_device = _span("sync", sync)
    probe_sync = {name: _span(name, sync) for name in ("probe_encode_drain", "probe_before_forward")}
    StateTensor.update = _span("state_update", StateTensor.update)
    for name in (
        "draw_request_latents",
        "build_packed_sequence",
        "create_rope_tensors",
        "build_slot_routing",
        "local_device_to_torch",
        "lowres_handoff_rows",
        "unpatchify_video_tokens",
        "unpack_audio_tokens",
    ):
        setattr(pipeline_module, name, _span(name, getattr(pipeline_module, name)))
    for name in (
        "_build_presentation",
        "_prepare_text_encoder",
        "_build_schedulers",
        "_prepare_transformer",
        "_device_metadata",
        "_set_sol_attention",
        "_adaln_segment",
        "_denoise_lowres",
        "_denoise",
        "_prepare_audio_decoder",
        "_decode_audio",
        "_decode_video",
    ):
        setattr(pipeline, name, _span(name.lstrip("_"), getattr(pipeline, name)))

    encode = _span("encode_prompt", pipeline.encode_prompt)

    def encode_prompt(*args, **kwargs):
        out = encode(*args, **kwargs)
        if CLIP["probe"]:
            probe_sync["probe_encode_drain"](mesh_device)
        return out

    pipeline.encode_prompt = encode_prompt

    transformer = pipeline._transformer
    forward = _span("forward", transformer.forward)

    def transformer_forward(*args, **kwargs):
        if CLIP["probe"]:
            probe_sync["probe_before_forward"](mesh_device)
        return forward(*args, **kwargs)

    transformer.forward = transformer_forward
    for name in ("prepare_static_sources", "write_adaln_tables"):
        setattr(transformer, name, _span(name, getattr(transformer, name)))
    encoder = pipeline._text_encoder
    encoder.upload_inputs = _span("encoder_upload_inputs", encoder.upload_inputs)
    encoder.forward = _span("encoder_forward", encoder.forward)
    vae = pipeline._vae
    vae.decode = _span("vae_decode", vae.decode)
    vae.reserve_decode_output = _span("reserve_decode_output", vae.reserve_decode_output)


def _arm(text):
    """"4:2@2/3+sol+probe" -> (name, dict)."""
    text, *opts = text.strip().split("+")
    unknown = set(opts) - {"sol", "probe", "new", "reuse"}
    assert not unknown, f"unknown arm option {unknown}"
    forwards, _, rest = text.partition(":")
    k, _, scale = rest.partition("@")
    forwards, k = int(forwards), int(k)
    name = f"f{forwards}_k{k}" + ("s" + scale.replace("/", "") if k and scale else "") + "".join("_" + o for o in opts)
    steps = [k, forwards - k] if k else [forwards]
    arm = dict(forwards=forwards, k=k, scale=scale if k else "", stage_steps=steps)
    return name, dict(arm, **{o: o in opts for o in ("sol", "probe", "new", "reuse")})


CELLS = []
for cell in os.environ["T925_PLAN"].split(";"):
    if cell.strip():
        cname, _, arms = cell.partition("=")
        CELLS.append((cname.strip(), [_arm(a) for a in arms.split(",") if a.strip()]))


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, float):
        return round(value, 5)
    return value if isinstance(value, (int, str, bool, type(None))) else str(value)


def _gen(pipeline, seed, arm, prompt, refs=None):
    want = {
        LOWRES_STEPS_ENV: str(arm["k"]) if arm["k"] else "",
        LOWRES_SCALE_ENV: arm["scale"] if arm["k"] else "",
        "H3_SOL_ATTN": "1" if arm["sol"] else "",
    }
    for key, value in want.items():
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)
    ev, lines, frames = [], [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    def on_video_frames(chunk):
        frames.append((time.perf_counter(), int(chunk.shape[0])))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP),
    )
    extra = {"on_video_frames": on_video_frames} if arm["probe"] else {}
    spans = []
    try:
        t0 = time.perf_counter()
        CLIP.update(spans=spans, t0=t0, probe=arm["probe"], depth=0)
        out = pipeline(
            prompt,
            seed=seed,
            num_frames=FRAMES,
            height=768,
            width=1344,
            num_inference_steps=arm["forwards"] + 1,
            on_event=on_event,
            **extra,
        )
        t1 = time.perf_counter()
    finally:
        CLIP.update(spans=None, probe=False)
        logger.remove(sink)
    open_, dur, start, end, steps = {}, {}, {}, {}, []
    for kind, name, t in ev:
        if kind == "SectionStart":
            open_[name] = t
            start.setdefault(name, t)
        elif kind == "SectionEnd" and name in open_:
            dur[name] = dur.get(name, 0.0) + t - open_.pop(name)
            end[name] = t
        elif kind == "DenoiseStep":
            steps.append(t)
    den = start.get("denoising", t0)
    rec = {
        "wall_s": round(t1 - t0, 4),
        "sections_s": {key: round(v, 4) for key, v in dur.items()},
        "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
        "section_end_s": {key: round(v - t0, 4) for key, v in end.items()},
        "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
        "frames_s": [[round(t - t0, 4), n] for t, n in frames],  # +probe: when each decoded chunk was handed out
        "spans": sorted(spans, key=lambda s: (s[1], s[3])),
        "vae": _json(getattr(pipeline._vae, "last_decode_profile", None)),
        "log": lines,
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
        "prompt_chars": len(prompt),
    }
    if refs is not None:  # the output against the cell's first clip of this seed
        video = np.ascontiguousarray(out.video)
        rec["digest"] = hashlib.sha1(video).hexdigest() + ":" + hashlib.sha1(out.audio.detach().cpu().numpy().tobytes()).hexdigest()
        digest, first = refs.setdefault(seed, (rec["digest"], video[::4].copy()))
        if rec["digest"] != digest:
            diff = video[::4].astype(np.int16) - first
            rec["max_abs_diff"] = int(np.abs(diff).max())
            rec["psnr_db"] = round(float(10 * np.log10(255.0**2 / np.mean(diff.astype(np.float64) ** 2))), 2)
    del out
    return rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t925(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    todo = [(c, arms) for c, arms in CELLS if not (ROOT / c / "done").exists()]
    if not todo:
        logger.info("t925: every cell is done already")
        return
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    _hook(pipeline, mesh_device)
    job = os.environ.get("T925_JOB", "")
    est = [1.9, 3.0]  # seconds a full-size forward and the rest of a clip, until a clip is measured
    count = [0]
    kept_prompts, refs = {}, {}  # +reuse: one arm's kept prompts; a `reuse*` cell's first output per seed

    def run(out_dir, cell, clip, arm):
        cost = sum(n * (0.45 if arm["k"] and i == 0 else 1.0) for i, n in enumerate(arm["stage_steps"]))
        need = est[0] * cost + est[1]
        if count[0] and time.time() + need + 10 > DEADLINE:
            raise _OutOfTime(f"{cell} {clip}: {DEADLINE - time.time():.0f} s left, needs {need:.0f} s")
        count[0] += 1
        prompt = PROMPT + (EXTRA[count[0] % len(EXTRA)] if arm["new"] else "")
        if hasattr(pipeline, "_prompt_reuse"):  # every other arm runs the encoder on each clip
            pipeline._prompt_reuse = kept_prompts.setdefault(clip["arm"], {}) if arm["reuse"] else None
        rec = _gen(pipeline, clip["seed"], arm, prompt, refs.setdefault(cell, {}) if cell.startswith("reuse") else None)
        compiled = sum((rec["cache_misses"] or {}).values()) > 0
        rec.update(clip, **fasth3_ab.host_state())
        rec.update(arm, frames=FRAMES, cell=cell, job=job, host=os.uname().nodename, n=count[0])
        rec["utc"] = time.strftime("%F %T", time.gmtime())
        if not compiled and not arm["k"] and not arm["sol"]:
            fixed = rec["wall_s"] - rec["sections_s"].get("denoising", 0.0)
            est[0], est[1] = rec["sections_s"].get("denoising", est[0] * cost) / cost, fixed
        with (out_dir / "results.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(
            f"t925 clip {cell} {clip['arm']} s{clip['seed']} {clip['kind']} wall {rec['wall_s']} "
            f"sections {rec['sections_s']} misses {sum((rec['cache_misses'] or {}).values())}"
        )

    try:
        for cell, arms in todo:
            out_dir = ROOT / cell
            out_dir.mkdir(parents=True, exist_ok=True)
            by_name = dict(arms)
            if cell.startswith("switch"):
                clips = [{"arm": name, "seed": SEEDS[0], "kind": "switch"} for name, _ in arms]
            else:
                kept = 0
                if (out_dir / "results.jsonl").exists():
                    kept = sum(json.loads(line)["kind"] == "timed" for line in (out_dir / "results.jsonl").open())
                steps = {name: arm["stage_steps"] for name, arm in arms}
                clips = fasth3_ab.plan(steps, SEEDS, done=kept)
                if count[0]:  # two untimed clips only open a process
                    clips = clips[1:]
            for clip in clips:
                run(out_dir, cell, clip, by_name[clip["arm"]])
            (out_dir / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC job {job}\n")
            logger.info(f"t925 cell {cell} done")
    except _OutOfTime as e:
        logger.warning(f"t925 out of time, a rerun resumes: {e}")
