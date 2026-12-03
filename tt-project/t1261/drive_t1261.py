"""drive_t1123s.py: task #1123's clips of one model (label) in one blx04 job, lossless frames out (run1123s.sh starts it).
A copy of task #1140's driver (tt-project/t1140/drive_t1140.py) with task #1123's labels: the add-ons on Sulphur 3.
Same tokens, arms, start noise and records as #1140's, so a clip here and #1140's clip of the same token are a pair.

A clip is a plan token <case>-<seconds>-f<forwards>-<arm>-s<seed>, its name <model>-<token>:
  case     alley = the chat agent's alley prompt (text only; /home/smarton/chat-run/hf/alley.txt); c4 = task #1060's
           case 4 prompt (text only); ex4s = the text after 'Generated video:' of chat-int's
           mode_matrix_inputs/ex4/prompt.txt with the hedgehog start frame (image=)
  seconds  6 or 10 (policy.get_num_frames), 1344x768, sound
  forwards the transformer forwards: the request asks num_inference_steps = forwards + 1 (the scheduler's grid of N
           points gives N - 1 forwards on this tree and on tt-metal main: 50 steps = f49)
  arm      the request's switches, set in os.environ for that request alone and taken out after it
           a  nothing: the tree's defaults for the loaded weights
           d  H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0, in a job loaded with our speed defaults disabled
              (label <model>.d; run1123s.sh names the load switches)
The start noise depends only on the seed and the clip's shape: its sha256 is in each record, so the legs of a seed are
proven to start from the same noise. Each record carries what ran: the tree's 'attention:' and 'low-res' log lines,
the dense/sparse flag of every forward, whether the ring matmuls ran at LoFi, the sigmas, the shifts, the seconds of
each forward and section. A record's `warnings` lists what did not hold.
T1123S_PLAN is what the job must keep (all kept: the file `done`), T1123S_OPT what it adds while the time allows. A clip
is kept when <name>.json exists (written last); a later job of the label skips kept clips. No in-job mp4.
Labels: s3m100 / s3m025 = Sulphur 3 with the Mystic V5 LoRA merged at 1.0 / 0.25 (merge1123.py), a single file through
the tree's single-file loader (H3_TRANSFORMER_FILE, layout comfy_pruned). <base>lx / <base>hf =
MiniMaxH3TurboPipeline merges T1123S_ADAPTER (LightX2V, 4 forwards / HyperFlow, 8 forwards) at strength 1 with the
adapter's own shifts over <base> re-laid as a regular H3 folder (task #1140's hybrid1140.py: base H3's time embedder
and AdaLN projections, every other tensor the file's), <base> = s3m025, v1n (ErosMax) or v1nm025 (ErosMax + Mystic
0.25). So HyperFlow's 4 time-embedder targets are merged onto base H3's time embedder, not left out.
T1123S_LOAD_KEYS names the request switches run1123s.sh set at load: they hold for every request, under the arm's own.
T1123S_OWN_LEAF=1 (every label here): the converted transformer is our own. A job that misses it converts and
writes it by the tree's own load path (setup.jsonl says so, with the adapter's merged target count); any other label
reads its leaf through a link and never writes.
"""
# READY1123S
import dataclasses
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
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1123S_ROOT"])
DEADLINE = float(os.environ["T1123S_DEADLINE"])
LABEL = os.environ.get("T1123S_LABEL", "")
JOB = os.environ.get("T1123S_JOB", "")
COMMIT = os.environ.get("T1123S_COMMIT", "")  # the tree copy's commit, as run1123s.sh checked it
PLAN = [x for x in os.environ.get("T1123S_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1123S_OPT", "").split(",") if x]
ADAPTER = os.environ.get("T1123S_ADAPTER", "")
# label ending -> the adapter's video shift, audio shift, forwards, digest start
ADAPTERS = {"hf": (12.0, 3.0, 8, "9297f4505bfd"), "lx": (6.0, 3.0, 4, "97b775707bb5")}
MODEL = LABEL.split(".")[0]  # label = model[.variant]: the variant names the job's load-time settings
VARIANT = LABEL.split(".")[1] if "." in LABEL else ""
LOAD_KEYS = tuple(os.environ.get("T1123S_LOAD_KEYS", "").split())
OWN = os.environ.get("T1123S_OWN_LEAF") == "1"  # the converted transformer is our own: a miss converts and writes it
# The leaf job ends by itself (13:29 PST 12-03 steer: no job that runs on to the test's clock). DEADLINE is 25 s before
# that clock. The same stack's build (task 1197, blx04 job 440) is the measure for what the upload and the write need.
LEAF_NEED = 255  # after the state read: the upload to the device and the write of the leaf
LEAF_WRITE_NEED = 130  # before the write: the write alone


class LeafEnd(BaseException):
    """Our own leaf is published, or its write would not fit this job: the job ends here, by itself, and renders nothing."""


KIND = next((k for k in ADAPTERS if MODEL.endswith(k)), "")  # "": a single file, no step adapter
TREE = bool(KIND)
# tt-metal main's start noise (task #1108, blx04 job 053, results.jsonl): (case with frame, seconds, seed) -> video, audio
MAIN_NOISE = {("ex4s", 10, 44): {"video": "3cf73970d8b8d41b", "audio": "2661cf4b2d127018"}}

TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE",
            "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_REFINE_STEPS",
            "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE")
ARMS = {
    "a": {"env": {}, "sinks": None},
    "d": {"env": {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}, "sinks": None},
    # task #1261: the two-pass recipe on the adapter stack. b = 4 small + 2 full, c = 8 small + 3 full (the card's
    # counts), both LCM with the learned latent upscaler, every forward dense as in arm d.
    "b": {"env": {"H3_SOL_ATTN": "0", "MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "4",
                  "MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_LOWRES_UPSCALE": "learned",
                  "MINIMAX_H3_REFINE_STEPS": "2"}, "sinks": None, "small": 4, "refine": 2},
    "c": {"env": {"H3_SOL_ATTN": "0", "MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "8",
                  "MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_LOWRES_UPSCALE": "learned",
                  "MINIMAX_H3_REFINE_STEPS": "3"}, "sinks": None, "small": 8, "refine": 3},
    **json.loads(os.environ.get("T1123S_ARMS") or "{}"),
}

WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1123S", "low-res", "lowres", "LoFi", "fidelity", "hyperflow",
        "turbo adapter", "step cache", "skipped", "AdaLN stays", "merged", "transformer file", "comfy", "refine",
        "upscal", "sampler")


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, "commit": COMMIT, **rec}) + "\n")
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
    m = re.fullmatch(r"(alley|ex4sl|ex4s|ex4|c4)-(6|10)-f(\d+)-([a-z][a-z0-9]*)-s(\d+)", token)
    assert m, f"plan token {token!r}"
    case, dur, forwards, arm, seed = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4), int(m.group(5))
    # ex4s: case ex4 with its start frame (image= only), the hedgehog still-camera cell of the 23:17 PST 12-01 update
    # ex4sl: the same picture as first and as last frame (a first-and-last-frame job of the still-camera scene)
    frame = Path(os.environ["T1123S_FRAME"])
    files = {"ex4s": {"image": frame}, "ex4sl": {"image": frame, "last_image": frame}}.get(case, {})
    noise_key = (case, dur, seed)
    case = "ex4" if case.startswith("ex4") else case
    assert arm in ARMS, f"token {token}: no arm {arm!r}"
    # a two-pass arm's small forwards are the request's forwards (arm c asks 8 of the 4-forward adapter: its own arm)
    assert not TREE or forwards == ARMS[arm].get("small", ADAPTERS[KIND][2]), f"token {token}: {LABEL} arm {arm} forwards"
    return {"name": f"{MODEL}-{token}", "token": token, "case": case, "dur": dur, "frames": policy.get_num_frames(dur),
            "forwards": forwards, "mode": arm, "seed": seed, "noise_key": noise_key,
            "files": files}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1123s(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1123S_CASES"]))
    base = {k: os.environ[k] for k in SOL_KEYS if k in os.environ}
    for k in base:
        assert k in LOAD_KEYS, f"{k}={base[k]!r}: the job starts with every request switch unset but run1123s.sh's own ({LOAD_KEYS})"
    assert bool(ADAPTER) == TREE, (LABEL, ADAPTER)
    for k in ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert not TREE or k not in os.environ, f"{k} is set on an adapter label"
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "empty plan"
    for c, _ in clips:
        for f in c["files"].values():
            with Image.open(f) as im:
                assert im.size == (WIDTH, HEIGHT), f"{f}: {im.size}"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1123S_", "TT_DIT_"))}

    cached = []
    writing = []  # our own leaf is being converted and written in this load
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # a linked leaf is another owner's: read it, never write there; our own is written on a miss
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            if not OWN:  # a miss: converting takes minutes, and the leaf is not ours to write
                entry["cache"] = "miss"
                _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
                raise RuntimeError(f"T1123S the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")
            entry["cache"] = "written"
            _append("setup.jsonl", {"kind": "transformer cache miss: converting and writing our own leaf", **entry})
            t2 = time.time()
            state = get0()
            entry["read_s"] = round(time.time() - t2, 1)
            logger.info(f"T1123S transformer state read and converted in {entry['read_s']} s: {len(state)} tensors")
            if time.time() + LEAF_NEED > DEADLINE:  # the upload and the write would not end before the test's clock: begin neither
                logger.warning(f"T1123S leaf not written: {DEADLINE - time.time():.0f} s left to the job's own limit, {LEAF_NEED} s needed")
                raise LeafEnd("not written: out of time after the state read")
            writing.append(sub)
            return state

        kw["get_torch_state_dict"] = get
        if not OWN:
            kw["create_cache"] = False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1123S transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    publish0, place0 = pm.cache._publish_cache, pm.cache._place_like_a_cache_hit

    def publish(tt_model, cache_dir, *a, **kw):  # the write of our own leaf begins only with room to end before the test's clock
        if OWN and writing and time.time() + LEAF_WRITE_NEED > DEADLINE:
            logger.warning(f"T1123S leaf not written: {DEADLINE - time.time():.0f} s left to the job's own limit, {LEAF_WRITE_NEED} s needed")
            raise LeafEnd("not written: out of time before the write")
        return publish0(tt_model, cache_dir, *a, **kw)

    def place(tt_model, cache_dir, key, *a, **kw):  # our own leaf is published: this job ends here; the next job reads it as a cache hit
        if OWN and writing:
            if not pm.cache._cache_is_complete(cache_dir, tt_model, key):
                raise LeafEnd("not written: the published leaf does not read as complete")
            (ROOT / "leaf.written").write_text(json.dumps({"written": True, "cache_dir": str(cache_dir), "job": JOB}) + "\n")
            raise LeafEnd("written")
        return place0(tt_model, cache_dir, key, *a, **kw)

    pm.cache._publish_cache, pm.cache._place_like_a_cache_hit = publish, place

    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                  task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)
    t0 = time.perf_counter()
    try:
        if TREE:
            pipeline = MiniMaxH3TurboPipeline.create_pipeline(
                **common, lora_path=ADAPTER, lora_strength=1.0, video_shift=ADAPTERS[KIND][0], audio_shift=ADAPTERS[KIND][1])
        else:
            pipeline = MiniMaxH3Pipeline.create_pipeline(**common)
    except LeafEnd as e:  # the leaf job: nothing is rendered; the test returns, the fixture closes the device, python ends by itself
        (ROOT / "stopped").write_text(f"leaf job: {e}; nothing rendered\n")
        logger.info(f"T1123S leaf job over ({e}): this job ends by itself, the next job renders")
        return
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    preset = pipeline._sol_preset()
    vae = pipeline._vae
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "adapter": ADAPTER or None, "transformer_cache": cached or None, "merged_targets": getattr(pipeline, "merged_targets", None),
        "model_path": os.environ.get("MINIMAX_H3_MODEL_PATH"), "transformer_layout": str(getattr(pipeline, "transformer_layout", None)), "own_leaf": OWN,
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "dit_weight_mode": pipeline._dit_weight_mode(),
        "trace_denoise": pipeline.trace_denoise, "switches": switches, "requested_sol": str(requested),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "sol_presets": {k: str(v) for k, v in policy.SOL_PRESETS.items()},
        "sol_default_on": {k: v for k, v in policy.SOL_DEFAULT_ON.items()}, "sol_default_on_text": dict(getattr(policy, "SOL_DEFAULT_ON_TEXT", {})),
        "lowres_defaults": [[str(k[0])[:12], *k[1:], *v] for k, v in pm.LOWRES_DEFAULTS.items()],
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "host": _host(),
    })
    logger.info(f"T1123S load {load_s} s, weights {str(weights)[:12]}, preset {preset}, requested sol {requested}")
    if TREE:
        assert str(weights).startswith(ADAPTERS[KIND][3]) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
        assert (getattr(pipeline, "hyperflow", None) is not None) == (KIND == "hf"), LABEL
        assert (pipeline.video_shift, pipeline.audio_shift) == ADAPTERS[KIND][:2], (pipeline.video_shift, pipeline.audio_shift)
    else:
        assert str(pipeline.transformer_file) == os.environ["H3_TRANSFORMER_FILE"], pipeline.transformer_file
        assert Path(os.environ["H3_TRANSFORMER_FILE"]).stem == MODEL, (MODEL, os.environ["H3_TRANSFORMER_FILE"])
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    refine0 = pipeline._refine_schedulers

    def refine():  # task #1261: the refine pass's own grids, for the record
        got = refine0()
        if got is not None:
            req["refine_video_sigmas"] = [round(float(x), 5) for x in got[0].sigmas]
            req["refine_audio_sigmas"] = [round(float(x), 5) for x in got[1].sigmas]
        return got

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
    pipeline._refine_schedulers = refine
    compiled, last = set(), {"arm": None}

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1123S out of time: {stopped[-1]}")
            return True
        return False

    def render(c):
        name, forwards, arm = c["name"], c["forwards"], ARMS[c["mode"]]
        two, n_ref = "refine" in arm, ARMS[c["mode"]].get("refine", 0)  # a two-pass arm: small forwards, upscale, refine
        ran = forwards + n_ref
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last_t, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        keys = {k: Image.open(f).convert("RGB") for k, f in c["files"].items()}
        env = dict(arm["env"])
        for k in SOL_KEYS:
            os.environ.pop(k, None)
        os.environ.update(base)
        os.environ.update(env)
        presets0 = policy.SOL_PRESETS
        if arm.get("sinks") is not None:
            policy.SOL_PRESETS = {**presets0, preset: dataclasses.replace(presets0[preset], sinks=bool(arm["sinks"]))}
        asked = forwards + 1  # the grid of N points gives N - 1 forwards (serving asks an adapter's forwards plus one too)
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        asked_schedule = pipeline._requested_sol_schedule()
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(cases[c["case"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=asked,
                           num_frames=c["frames"], height=HEIGHT, width=WIDTH, **keys)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            schedule = getattr(pipeline, "_sol_schedule", None)
            try:  # the ring matmul fidelity the attention was built with (None: the op's HiFi2)
                built = str(pipeline._transformer.transformer_blocks[0].attn.sdpa_matmul_fidelity)
            except Exception as e:
                built = f"unknown: {type(e).__name__}"
            try:  # whether the tree ran this job's ring attention matmuls at LoFi (its default for some adapter jobs)
                lofi = bool(pipeline._ring_matmul_lofi("image" if keys else "text", pm.video_latent_num_frames(c["frames"])))
            except AttributeError:  # a tree without the per-request LoFi tables runs what the attention was built with
                lofi = built.endswith("LoFi") if not built.startswith("unknown") else built
            except Exception as e:
                lofi = f"unknown: {type(e).__name__}"
            for k in env:
                os.environ.pop(k, None)
            os.environ.update(base)
            policy.SOL_PRESETS = presets0
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines if "low-res first stage" in x), None)
        n_low = int(low.group(1)) if low else 0
        if schedule is None:
            pattern = "L" * n_low + "d" * (forwards - n_low) + "r" * n_ref
        else:
            pattern = "".join("L" if fs else "d" if f else "s" for f, fs in zip(flags[-ran:], first[-ran:]))
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": "first and last frame" if "last_image" in keys else "start frame" if keys else "text", "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "mode": c["mode"], "arm_env": env, "load_env": base, "variant": VARIANT, "arm_sinks": arm.get("sinks"),
            "size": f"{WIDTH}x{HEIGHT}", "frames": c["frames"], "frame_files": {k: str(f) for k, f in c["files"].items()},
            "prompt_sha256": cases[c["case"]]["sha256"][:12], "prompt_chars": cases[c["case"]]["chars"], "weights": weights,
            "pattern_ran": pattern, "lowres_forwards": n_low, "lowres_latent": low.group(3) if low else None,
            "refine_forwards": n_ref, "forwards_ran": len(steps),
            "two_pass_log": [x for x in lines if "low-res" in x or "upscale" in x or "refine" in x or "sampler" in x][:10],
            "sol_schedule": str(schedule), "sol_asked": str(asked_schedule), "sol_key": str(getattr(pipeline, "_sol_key", None)),
            **req, "num_inference_steps": asked, "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "adapter": ADAPTER or None, "ring_matmul_lofi": lofi, "sdpa_matmul_fidelity_built": built,
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
        }
        checks = [
            (len(steps) == ran, f"{len(steps)} forwards ran, not {ran}"),
            (len(req.get("noise_sha256", [])) == (2 if two else 1), f"noise draws {req.get('noise_sha256')}"),
            (not two or (low is not None and int(low.group(1)) == forwards and any("learned latent upscale" in x for x in lines)
                         and any("refine pass" in x for x in lines)),
             "the log does not show the low-res first stage on every small forward, the learned latent upscale and the refine pass"),
            (two or low is None, "a one-pass clip shows a low-res first stage"),
            (two == any("sampler: lcm" in x for x in lines), f"sampler lines {[x for x in lines if 'sampler' in x][:2]}"),
            (not (env.get("H3_SOL_ATTN") == "0" or env.get("H3_SOL_DENSE_JOB") == "1") or "s" not in pattern, f"a dense arm ran {pattern}"),
            (env.get("H3_SOL_ATTN") != "0" or schedule is None, f"H3_SOL_ATTN=0 but the schedule is {schedule}"),
            (env.get("MINIMAX_H3_LOWRES_STEPS") != "0" or n_low == 0, f"MINIMAX_H3_LOWRES_STEPS=0 but {n_low} low-res forwards ran"),
            (len(pattern) == ran, f"pattern {pattern!r} for {ran} forwards"),
            ("MINIMAX_H3_SDPA_MM_FIDELITY" not in env or lofi is False, f"MINIMAX_H3_SDPA_MM_FIDELITY={env.get('MINIMAX_H3_SDPA_MM_FIDELITY')} but LoFi is {lofi}"),
            (c["noise_key"] not in MAIN_NOISE or (req.get("noise_sha256") or [None])[0] == MAIN_NOISE[c["noise_key"]], f"start noise {req.get('noise_sha256')} is not main's {MAIN_NOISE.get(c['noise_key'])}"),
            ((c["mode"] in ("d", "b", "c")) == (VARIANT == "d"), f"arm {c['mode']} in a job of variant {VARIANT!r}"),
        ]
        rec["warnings"] = [why for ok, why in checks if not ok]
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
        kept["attention_log"] = [x for x in lines if "attention: " in x or "low-res" in x or "LoFi" in x][:8]
        if two:  # the upscale line carries a time: it stays in renders.jsonl's log, the kept record has it cut
            kept["two_pass_log"] = [x.split(": ")[0] if "learned latent upscale" in x else x for x in rec["two_pass_log"]]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, "commit": COMMIT, **kept}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1123S kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {pattern}, lofi {lofi}, schedule {schedule}, "
                    f"noise {req.get('noise_sha256')}, latent {rec.get('latent_sha256')}, warnings {rec['warnings'] or 'none'}")

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            shape = (c["case"], c["dur"], c["forwards"], c["mode"] if "refine" in ARMS[c["mode"]] else "")
            need = 20.0 + c["forwards"] * (3.7 if VARIANT else 2.5) * c["dur"] / 10 + (50.0 if shape not in compiled else 0.0) + (30.0 if last["arm"] != c["mode"] else 0.0)
            if "refine" in ARMS[c["mode"]]:  # small forwards, the upscale, the refine forwards, and the small shape's first run
                need = 20.0 + c["forwards"] * 2.0 + ARMS[c["mode"]]["refine"] * 3.7 + (110.0 if shape not in compiled else 0.0)
            if out_of_time(name, need):
                break
            render(c)
            compiled.add(shape)
            last["arm"] = c["mode"]
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1123S stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pipeline._refine_schedulers = refine0
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1123S job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
