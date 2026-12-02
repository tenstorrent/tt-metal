# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""drive_t1115.py: one blx04 broker job of task #1115 (run1115.sh copies it into the tree as a test and removes it).

One ref2va model load as sulphur's reference worker of the label's model makes it (run1115.sh; label lx: the Turbo
pipeline with the ref2v adapter), then the plan's clips: 6 s (158 frames), 1344x768, sound,
the prompt the served job sends (the case's 'Generated video:' half). Each clip is kept as lossless yuv420p frames
(<name>.yuv), its waveform (<name>.aud.npy) and a record (<name>.json, written last: a clip with a record is skipped
by a later job, so a stopped job resumes).

Plan token: <case>-f<forwards>-<kind>-s<seed>[-d]; the clip's name is <label>-<token>.
  r    the case's sheet only (today's reference job). Its frame 0 and last frame become the cell's START and LAST
       pictures: <frames>/<label>-<case>-f<forwards>-{first,last}.png, written once, never replaced.
  a1   sheet + START picture as MiniMaxH3Reference(image=..., anchor="first")                      (design A)
  a2   sheet + START (anchor "first") + LAST (anchor "last")                                       (design A)
  b1, b2   as a1, a2 with the official keyframe-completion prompt lines around the prompt (promptB1/2.txt, design B)
  -d   every forward dense for this request (H3_SOL_DENSE_JOB=1)
An anchored token on a tree whose MiniMaxH3Reference has no `anchor`, or before its cell's pictures exist, is left
out with its reason in `stopped` (the job then exits 7, resumable).
"""
# READY1115

import hashlib
import json
import os
import re
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1115_ROOT"])
DEADLINE = float(os.environ["T1115_DEADLINE"])
LABEL = os.environ.get("T1115_LABEL", "")
JOB = os.environ.get("T1115_JOB", "")
SHA = os.environ.get("T1115_SHA", "")
FRAMES = Path(os.environ.get("T1115_FRAMES", "."))
PROMPTS = Path(os.environ.get("T1115_PROMPTS", "."))
PLAN = [x for x in os.environ.get("T1115_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1115_OPT", "").split(",") if x]
WEIGHTS = {"m": "EROS_MAX_V1_TURBO_MYSTIC_025", "t": "EROS_MAX_V1_TURBO"}
SOL_ENV = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3", "MINIMAX_H3_ADALN_PRECOMPUTE_ROWS": "160"}
SERVED = SOL_ENV if LABEL == "m" else dict.fromkeys(SOL_ENV)  # h3.SOL_MODES: only the Mystic workers get the Sol settings
ADAPTER = os.environ.get("MINIMAX_H3_LORA_PATH")
HAS_ANCHOR = "anchor" in MiniMaxH3Reference.__dataclass_fields__
FORWARD_S = 1.4
WIDTH, HEIGHT, N = 1344, 768, 158
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "attention: ", "ref2va", "references=", "anchor", "T1115")


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, "tree": SHA[:12], **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _rgb(frame):
    """One yuv420p frame ([H * 3 // 2, W] uint8, BT.601, tv range) as an RGB picture."""
    y = 1.164383 * (frame[:HEIGHT].astype(np.float32) - 16.0)
    planes = frame[HEIGHT:].reshape(2, HEIGHT // 2, WIDTH // 2)
    u, v = (np.asarray(Image.fromarray(p).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32) - 128.0 for p in planes)
    rgb = np.stack([y + 1.596027 * v, y - 0.391762 * u - 0.812968 * v, y + 2.017232 * u], -1)
    return Image.fromarray(np.clip(rgb + 0.5, 0.0, 255.0).astype(np.uint8))


def clip_of(token):
    m = re.fullmatch(r"(ex\d+)-f(\d+)-(r|a1|a2|b1|b2)-s(\d+)(-d)?", token)
    assert m, f"plan token {token!r}"
    case, forwards, kind = m.group(1), int(m.group(2)), m.group(3)
    cell = FRAMES / f"{LABEL}-{case}-f{forwards}"
    anchors = {"r": (), "1": ("first",), "2": ("first", "last")}[kind[-1]]
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "forwards": forwards, "kind": kind, "seed": int(m.group(4)),
            "dense": bool(m.group(5)), "anchors": anchors, "pictures": {a: Path(f"{cell}-{a}.png") for a in anchors}, "cell": str(cell)}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1115(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1115_CASES"]))
    for k, v in SERVED.items():
        assert os.environ.get(k) == v, f"{k}={os.environ.get(k)!r}, sulphur's reference worker of this model runs with {v!r}"
    assert (ADAPTER is not None) == (LABEL == "lx"), f"adapter {ADAPTER} on label {LABEL}"
    for k in (policy.SOL_DENSE_JOB_ENV, "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_LOWRES_STEPS"):
        assert k not in os.environ, f"{k} is set"
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "empty plan"
    templates = {k: (PROMPTS / f"promptB{k[-1]}.txt").read_text().strip() for k in ("b1", "b2")}
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1115_"))}

    t0 = time.perf_counter()
    pipeline = (MiniMaxH3TurboPipeline if ADAPTER else MiniMaxH3Pipeline).create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
        vae_output_type="yuv420", warmup=False)
    pipeline.trace_audio, pipeline._warming_audio_trace = False, True  # the ref2va worker decodes audio eagerly
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "trace_denoise": pipeline.trace_denoise, "switches": switches, "requested_sol": str(requested), "has_anchor": HAS_ANCHOR,
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "load1": round(os.getloadavg()[0], 1),
    })
    logger.info(f"T1115 load {load_s} s, weights {str(weights)[:12]}, requested sol {requested}, tree {SHA[:12]}, anchor argument {HAS_ANCHOR}")
    assert LABEL not in WEIGHTS or weights == getattr(policy, WEIGHTS[LABEL]), weights
    assert LABEL != "m" or requested is not None, "H3_SOL_ATTN=1 but no sparse schedule is requested"

    req = {}
    draw0, dense0, pack0 = pm.draw_request_latents, pipeline._is_sol_dense_step, pm.build_ref2va_packed_sequence

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "condition_shapes": [list(s) for s in kw.get("condition_latent_shapes", ())]})
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        return out

    def pack(text_token_tags, references, *args, **kw):
        layout = pack0(text_token_tags, references, *args, **kw)
        pos, cursor, blocks = layout.position_ids, int(text_token_tags.shape[0]), []
        if all(r.kind == "image" for r in references):  # where each picture's rows sit: time, and the grid's corners
            for r in references:
                rows = pos[cursor : cursor + r.num_video_rows]
                blocks.append({"anchor": getattr(r, "anchor", None), "latent": [r.latent_height, r.latent_width], "rows": r.num_video_rows,
                               "time": sorted({round(float(x), 4) for x in rows[:, 0]}),
                               "hw": [round(float(x), 4) for x in (rows[0, 1], rows[0, 2], rows[-1, 1], rows[-1, 2])]})
                cursor += r.num_video_rows
        video = pos[layout.video_indices[layout.num_condition_video_rows :]]  # the generated video rows
        req["packed"] = {"text_tokens": int(text_token_tags.shape[0]), "sequence_length": int(layout.sequence_length), "pictures": blocks,
                         "target_time": [round(float(video[0, 0]), 4), round(float(video[-1, 0]), 4)],
                         "target_hw": [round(float(x), 4) for x in (video[0, 1], video[0, 2], video[-1, 1], video[-1, 2])]}
        return layout

    pm.draw_request_latents, pipeline._is_sol_dense_step, pm.build_ref2va_packed_sequence = draw, dense_step, pack
    compiled = set()

    def per_forward():
        best = 0.0
        try:
            for line in open(ROOT / "progress.jsonl"):
                r = json.loads(line)
                if r.get("job") == JOB and r.get("step", 0) > 1:
                    best = max(best, float(r["step_s"]))
        except OSError:
            pass
        return min(best, 2 * FORWARD_S) or FORWARD_S

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1115 out of time: {stopped[-1]}")
            return True
        return False

    def render(c):
        name, forwards, case = c["name"], c["forwards"], cases[c["case"]]
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        references = [MiniMaxH3Reference(image=Image.open(case["sheet"]).convert("RGB"))]
        references += [MiniMaxH3Reference(image=Image.open(c["pictures"][a]).convert("RGB"), anchor=a) for a in c["anchors"]]
        prompt = case["video_prompt"]
        if c["kind"] in templates:
            prompt = templates[c["kind"]].replace("{video}", prompt)
        os.environ.pop(policy.SOL_DENSE_JOB_ENV, None)
        if c["dense"]:
            os.environ[policy.SOL_DENSE_JOB_ENV] = "1"
        req.clear()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=forwards + 1, num_frames=N, height=HEIGHT,
                           width=WIDTH, references=references)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            os.environ.pop(policy.SOL_DENSE_JOB_ENV, None)
        start = marks.get("denoising", [t])[0]
        flags = req.get("dense_steps", [])
        dense_ran = flags[-forwards:]
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "seed": c["seed"], "forwards": forwards, "kind": c["kind"],
            "design": {"r": "reference only", "a": "A: anchored reference rows", "b": "B: A + keyframe-completion prompt lines"}[c["kind"][0]],
            "anchors": list(c["anchors"]), "pictures": {a: str(p) for a, p in c["pictures"].items()}, "sheet": case["sheet"],
            "size": f"{WIDTH}x{HEIGHT}", "frames": N, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12],
            "prompt_chars": len(prompt), "weights": weights,
            "pattern_ran": "".join("d" if f else "s" for f in dense_ran), "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            "pipeline": type(pipeline).__name__, "adapter": ADAPTER and Path(ADAPTER).name,
            "worker_env": {k: os.environ.get(k) for k in SERVED}, **req, "num_inference_steps": forwards + 1,
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)], "log": lines[:60],
        }
        rec["attention"] = ("dense by request (H3_SOL_DENSE_JOB=1)" if c["dense"]
                            else "sol (as sulphur's reference worker: tau 1.13, 3 dense steps)" if LABEL == "m"
                            else "dense (the tree's choice: this model's worker has no Sol setting)" if all(dense_ran)
                            else f"sol by the tree's default, pattern {rec['pattern_ran']} (this model's worker has no Sol setting)")
        checks = [
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (not c["dense"] or (len(dense_ran) == forwards and all(dense_ran)), f"a dense clip ran {rec['pattern_ran']}"),
            (len(req.get("packed", {}).get("pictures", [])) == len(references), f"packed pictures {req.get('packed')}"),
        ]
        if error is None:
            bad = [why for ok, why in checks if not ok]
            if bad:
                error = AssertionError(f"{name}: {bad[0]}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            _append("renders.jsonl", rec)
            raise error
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        assert frames.shape == (N, HEIGHT * 3 // 2, WIDTH) and frames.dtype == np.uint8, (frames.shape, frames.dtype)
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        if c["kind"] == "r" and c["seed"] == 42 and not c["dense"]:  # the cell's START and LAST pictures, written once
            for a, index in (("first", 0), ("last", N - 1)):
                picture = Path(f"{c['cell']}-{a}.png")
                if not picture.exists():
                    tmp = picture.with_suffix(".tmp.png")
                    _rgb(frames[index]).save(tmp)
                    os.replace(tmp, picture)
                    Path(f"{c['cell']}-{a}.json").write_text(json.dumps(
                        {"picture": str(picture), "clip": name, "frame": index, "clip_crc32": rec["crc32"], "job": JOB, "tree": SHA,
                         "sha256": hashlib.sha256(picture.read_bytes()).hexdigest()}) + "\n")
        rec["save_s"] = round(time.perf_counter() - end, 2)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, "tree": SHA, **kept}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1115 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {rec['pattern_ran']}, crc {rec['crc32']}, "
                    f"packed {json.dumps(req.get('packed'))}")

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            if c["anchors"] and not HAS_ANCHOR:
                stopped.append(f"{name}: the tree {SHA[:12]} has no anchor argument")
                continue
            lacking = [str(p) for p in c["pictures"].values() if not p.exists()]
            if lacking:
                stopped.append(f"{name}: no picture {lacking[0]} (its cell's reference-only clip comes first)")
                continue
            layout = (len(c["anchors"]), c["forwards"], c["dense"], c["kind"][0] == "b")
            need = 16.0 + c["forwards"] * per_forward() * 1.04 + (45.0 if layout not in compiled else 0.0)
            if out_of_time(name, need):
                break
            render(c)
            compiled.add(layout)
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1115 stopped by a signal: what is kept stays")
    finally:
        pm.draw_request_latents, pipeline._is_sol_dense_step, pm.build_ref2va_packed_sequence = draw0, dense0, pack0
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped[:3] or ["not rendered"]) + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1115 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
