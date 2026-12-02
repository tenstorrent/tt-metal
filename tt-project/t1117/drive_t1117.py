"""drive_t1109.py: task #1109's clips of one model (label) in one blx04 job, lossless frames out (run1109.sh starts it).

A clip is a plan token: f<forwards>-<d|s>-s<seed> = case ex4, start frame only, 10 s, 1344x768 (clip name
<label>-<token>); step0 = the relayer's case-1 clip (ex1's prompt, start + last frame, seed 42, 4 forwards; clip
name dddd-1344-c1-s42). T1109_PLAN is what the job must keep (all kept: the file `done`), T1109_OPT what it adds
while the time allows. A clip is kept when <name>.json exists (written last, after <name>.yuv and <name>.aud.npy);
a later job of the label skips kept clips. No warm-up clip and no in-job mp4: post1109.py exports on the CPU.

Model: the label's transformer file (run1109.sh). With T1109_STRENGTH set, the Turbo file is read and the LoRA is
fused into it in memory at that strength before the tree's converter runs (fuse1109.py install(): the plain add
proven bit-equal to the served 0.25 file), the device weights are built from that dict with no cache read or
written, and the sha of three fused tensors as handed to the loader goes to setup.jsonl.
Attention: `d` arms run with H3_SOL_ATTN=0 at load (no sparse attention is built: pipeline._sol_schedule is None);
`s` arms (labels ending in `sol`) run sulphur's worker settings and record the pattern as it ran.
Adapter labels (hf: HyperFlow, 8 forwards on its own grid; lx: LightX2V fl2v, 4 forwards): MiniMaxH3TurboPipeline
merges T1109_ADAPTER over the plain H3 transformer at strength 1 with the adapter's own shifts, as the tree runs it
with nothing set. H3_SOL_ATTN is unset, so the tree's default schedule for the adapter is in force: a `t` arm records
the pattern that ran, a `d` arm sets H3_SOL_DENSE_JOB=1 on its request (every step dense, same traces). The
adapter's converted weights are read from the cache and never written (create_cache off; a miss builds in memory).
"""
# READY1109
import hashlib
import importlib.util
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
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1109_ROOT"])
DEADLINE = float(os.environ["T1109_DEADLINE"])
LABEL = os.environ.get("T1109_LABEL", "")
JOB = os.environ.get("T1109_JOB", "")
STRENGTH = os.environ.get("T1109_STRENGTH", "")
PLAN = [x for x in os.environ.get("T1109_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1109_OPT", "").split(",") if x]
SOL = LABEL.endswith("sol")
ADAPTER = os.environ.get("T1109_ADAPTER", "")
# label -> the adapter's video shift, audio shift, forwards, num_inference_steps (None: its own grid), digest start
ADAPTERS = {"hf": (12.0, 3.0, 8, None, "9297f4505bfd"), "lx": (6.0, 3.0, 4, 5, "97b775707bb5")}
TREE = LABEL in ADAPTERS  # attention as the tree runs the adapter with nothing set

TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SERVED = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3"}
REUSE = "MINIMAX_H3_PROMPT_REUSE"
REQUEST_ENV = (policy.SOL_DENSE_JOB_ENV, policy.SOL_DENSE_STEPS_JOB_ENV, REUSE)
FORWARD_S = 1.95
WIDTH, HEIGHT, N = 1344, 768, 243
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1109", "low-res", "lowres", "LoFi", "fidelity", "hyperflow",
        "turbo adapter")


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemFree", "MemAvailable"):
                mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {"load1": round(os.getloadavg()[0], 1), **mem}


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def clip_of(token):
    """token -> the clip's name, prompt case, forwards, mode, seed and key-frame files."""
    if token == "step0":
        d = Path(os.environ["T1109_STEP0"])
        return {"name": "dddd-1344-c1-s42", "case": "ex1", "forwards": 4, "mode": "d", "seed": 42,
                "files": {"image": d / "c1-s42-f0.png", "last_image": d / "c1-s42-f242.png"}}
    m = re.fullmatch(r"f(\d+)-([dst])-s(\d+)", token)
    assert m, f"plan token {token!r}"
    assert (m.group(2) == "t") <= TREE, f"token {token} on label {LABEL}: `t` arms run on adapter labels only"
    assert not TREE or int(m.group(1)) == ADAPTERS[LABEL][2], f"token {token}: {LABEL} runs {ADAPTERS[LABEL][2]} forwards"
    assert (m.group(2) == "s") == SOL, f"token {token} on label {LABEL}: `s` arms run on labels ending in sol only"
    return {"name": f"{LABEL}-{token}", "case": os.environ.get("T1117_CASE", "ex4"), "forwards": int(m.group(1)), "mode": m.group(2), "seed": int(m.group(3)),
            "files": {"image": Path(os.environ["T1109_FRAME"])}}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1109(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1109_CASES"]))
    for k, v in SERVED.items():
        want = v if SOL else {"H3_SOL_ATTN": "0"}.get(k)
        if TREE:
            assert k not in os.environ, f"{k}={os.environ.get(k)!r}: an adapter label runs with the Sol switches unset"
            continue
        assert SOL is False and k != "H3_SOL_ATTN" or os.environ.get(k) == want, f"{k}={os.environ.get(k)!r}, this label runs with {want!r}"
    assert bool(ADAPTER) == TREE and not (TREE and STRENGTH), (LABEL, ADAPTER, STRENGTH)
    for k in ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert not TREE or k not in os.environ, f"{k} is set on an adapter label"
    assert os.environ.get("MINIMAX_H3_LOWRES_STEPS") == "0", "MINIMAX_H3_LOWRES_STEPS must be 0: every arm at full resolution only"
    for k in REQUEST_ENV:
        os.environ.pop(k, None)
    clips = [({**clip_of(t), "token": t}, True) for t in PLAN] + [({**clip_of(t), "token": t}, False) for t in OPT]
    assert clips, "empty plan"
    for c, _ in clips:
        for f in c["files"].values():
            with Image.open(f) as im:
                assert im.size == (WIDTH, HEIGHT), f"{f}: {im.size}"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1109_"))}

    fused, remove = {}, None
    if STRENGTH:
        spec = importlib.util.spec_from_file_location("fuse1109", os.environ["T1109_FUSE"])
        fuse = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fuse)
        remove = fuse.install(pm.comfy_h3, pm.cache, float(STRENGTH), os.environ["T1109_LORA"], fused, log=logger.info,
                              write_cache=os.environ.get("T1109_WRITE_CACHE") == "1")
    cached = []
    if TREE:  # the adapter's leaf is a link into another owner's cache: read it, never write there or beside it
        load0 = pm.cache.load_model

        def load(tt_model, **kw):
            sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
            if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
                return load0(tt_model, **kw)
            entry = {"subfolder": sub, "cache": "read"}

            def get():  # a miss: converting takes 280-450 s (task #1060's jobs 720 and 727), no clip would fit after it
                entry["cache"] = "miss"
                _append("setup.jsonl", {"kind": "adapter cache miss", **entry})
                raise RuntimeError(f"T1109 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

            kw["get_torch_state_dict"], kw["create_cache"] = get, False
            t1 = time.time()
            out = load0(tt_model, **kw)
            entry["load_s"] = round(time.time() - t1, 1)
            cached.append(entry)
            logger.info("T1109 adapter weights " + json.dumps(entry))
            return out

        pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                  task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)
    t0 = time.perf_counter()
    try:
        if TREE:
            pipeline = MiniMaxH3TurboPipeline.create_pipeline(
                **common, lora_path=ADAPTER, lora_strength=1.0, video_shift=ADAPTERS[LABEL][0], audio_shift=ADAPTERS[LABEL][1])
        else:
            pipeline = MiniMaxH3Pipeline.create_pipeline(**common)
    finally:
        if remove is not None:
            remove()
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    vae = pipeline._vae
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "strength": STRENGTH or "file as served", "fused": fused or None, "adapter": ADAPTER or None, "adapter_cache": cached or None,
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "dit_weight_mode": pipeline._dit_weight_mode(),
        "trace_denoise": pipeline.trace_denoise, "switches": switches, "requested_sol": str(requested),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": pipeline._sol_preset(),
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "host": _host(),
    })
    logger.info(f"T1109 load {load_s} s, weights {str(weights)[:12]}, strength {STRENGTH or 'file as served'}, requested sol {requested}, "
                f"fused {json.dumps(fused) if fused else 'no'}")
    if STRENGTH:
        assert fused.get("handed") and fused["fuses"][-1]["targets"] == 202 and len(fused["fuses"]) == 1, fused
        assert weights == policy.EROS_MAX_V1_TURBO, weights
    elif LABEL.startswith("s025"):
        assert weights == policy.EROS_MAX_V1_TURBO_MYSTIC_025, weights
    elif LABEL.startswith("s000"):
        assert weights == policy.EROS_MAX_V1_TURBO, weights
    elif TREE:
        assert str(weights).startswith(ADAPTERS[LABEL][4]) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
        assert (getattr(pipeline, "hyperflow", None) is not None) == (LABEL == "hf"), LABEL
        assert cached and all(e["cache"] == "read" for e in cached), cached
    shifts = ADAPTERS[LABEL][:2] if TREE else (12.0, 3.0)
    assert (pipeline.video_shift, pipeline.audio_shift) == shifts, (pipeline.video_shift, pipeline.audio_shift)
    assert SOL or TREE or requested is None, f"H3_SOL_ATTN=0 but a sparse schedule is requested: {requested}"
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["rows"] = rows
        req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture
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
            logger.warning(f"T1109 out of time: {stopped[-1]}")
            return True
        return False

    def render(c):
        name, forwards = c["name"], c["forwards"]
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
        keys = {k: Image.open(f).convert("RGB") for k, f in c["files"].items()}
        for k in REQUEST_ENV:
            os.environ.pop(k, None)
        os.environ[REUSE] = "0"
        if TREE and c["mode"] == "d":
            os.environ[policy.SOL_DENSE_JOB_ENV] = "1"
        asked = ADAPTERS[LABEL][3] if TREE else forwards + 1
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(cases[c["case"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=asked,
                           num_frames=N, height=HEIGHT, width=WIDTH, **keys)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            os.environ.pop(policy.SOL_DENSE_JOB_ENV, None)
        start = marks.get("denoising", [t])[0]
        schedule = getattr(pipeline, "_sol_schedule", None)
        try:  # whether the tree ran this job's ring attention matmuls at LoFi (its default for some adapter jobs)
            lofi = bool(pipeline._ring_matmul_lofi("image" if "last_image" not in c["files"] else "last-frame", pm.video_latent_num_frames(N)))
        except Exception as e:
            lofi = f"unknown: {type(e).__name__}"
        flags = req.get("dense_steps", [])
        dense_ran = [True] * forwards if schedule is None else flags[-forwards:]
        rec = {
            "name": name, "token": c.get("token"), "case": c["case"], "seed": c["seed"], "forwards": forwards, "mode": c["mode"],
            "size": f"{WIDTH}x{HEIGHT}", "frames": N, "frame_files": {k: str(f) for k, f in c["files"].items()},
            "prompt_sha256": cases[c["case"]]["sha256"][:12], "prompt_chars": cases[c["case"]]["chars"],
            "weights": weights, "strength": STRENGTH or "file as served", "handed": fused.get("handed"),
            "attention": "dense (H3_SOL_ATTN=0, no sparse schedule built)" if schedule is None
            else "tree default (H3_SOL_ATTN unset): the adapter's schedule as the tree applies it to this job" if c["mode"] == "t"
            else "dense by request (H3_SOL_DENSE_JOB=1; the tree's default schedule is loaded)" if TREE else "sol",
            "pattern_ran": "".join("d" if f else "s" for f in dense_ran), "sol_schedule": str(schedule),
            "worker_env": {k: os.environ.get(k) for k in SERVED}, **req,
            "num_inference_steps": asked or "the adapter's own grid", "adapter": ADAPTER or None, "ring_matmul_lofi": lofi,
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:60],
        }
        checks = [
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (not any(req.get("first_stage", [])), "a low-res first stage ran"),
            (c["mode"] in ("s", "t") or all(dense_ran), f"a dense arm ran {rec['pattern_ran']}"),
            (schedule is None or len(flags) >= forwards, f"{len(flags)} dense-step decisions for {forwards} forwards"),
            (not any("prompt encode reused" in x for x in lines), "the prompt encode was reused with MINIMAX_H3_PROMPT_REUSE=0"),
        ]
        if error is None:
            bad = [why for ok, why in checks if not ok]
            if bad:
                error = AssertionError(f"{name}: {bad[0]}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            rows = rows.detach().cpu()
            rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
            rec["latent_shape"], rec["latent_dtype"] = list(rows.shape), str(rows.dtype)
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
        rec["save_s"] = round(time.perf_counter() - end, 2)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **kept}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1109 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {rec['pattern_ran']}, noise {req.get('noise_sha256')}, "
                    f"latent {rec.get('latent_sha256')}, crc {rec['crc32']}")

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            layout = (len(c["files"]), c["forwards"])
            need = 16.0 + c["forwards"] * per_forward() * 1.04 + (45.0 if layout not in compiled else 0.0)
            if out_of_time(name, need):
                break
            render(c)
            compiled.add(layout)
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1109 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1109 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
