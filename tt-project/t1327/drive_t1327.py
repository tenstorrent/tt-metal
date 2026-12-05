# READY1327
"""Task #1327 (user order o497, message id 3131): video decode tile overlap 32 against 64 on the open cells.

One model load, then the plan's cells. A cell is one model at one canvas and length; every clip is a first+last-frame
clip from the ex4 pictures at 4 Euler forwards, one pass, with MINIMAX_H3_PROMPT_REUSE=0 (the stream recipe). A plan
token is ex4fl-<seconds>-<width>x<height>-f4-o<64|32|D>-s<seed>[-w]:
  o64  the decode as the load built it with H3_VAE_TILE_OVERLAP unset (the VAE's overlap 64, no spare-column packing)
  o32  what H3_VAE_TILE_OVERLAP=32 sets at the pipeline build: overlap 32 and spare-column packing. The pipeline reads
       the env only when it builds the VAE, and the VAE reads its two fields only inside a decode, so the driver sets
       the fields between clips: both arms run in one process, from the same start noise, on the same warm programs.
  oD   the decode as the tree under test runs it: the driver leaves the VAE's fields alone (the default-path run of
       a head that changes the default; the fields the decode ran with are in the record)
  -w   the warm-up render of an arm (untimed; record and crc32 kept, no frames)
Labels:
  v1t  the low-step ErosMax file under serving's ErosMax load switches (H3_SOL_ATTN=0 and its fidelity switches)
  v1l  the same load, the label of the job that holds the 15 s cell (its own output folder)
  dfl  the same load on a head that changes the decode default: the build's fields are recorded, not asserted
  erd  old Eros (served as h3-10eros): the Q7 file with H3_TRANSFORMER_LAYOUT=comfy_pruned, MINIMAX_H3_DYNAMIC_LENGTH=0
       and the tree's other defaults (serving sets nothing else for it). Its weights leaf is built at load when
       T1327_BUILD=1 (no copy of it is left on the box); else the leaf must load as a cache hit.
A cell runs whole in one process or not at all: a cell whose clips do not all fit before the deadline is not started,
and a cell an earlier job left partial is moved aside and rendered again, so its two arms always share a process.
Kept per timed clip: lossless yuv420p frames (<name>.yuv), the waveform, the record <name>.json (start-noise sha256,
latent sha256, sigmas, time per step, sections, decode profile, host load, the log lines of KEEP).
A structure copy of task 1316's drive_t1316.py.
"""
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

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1327_ROOT"])
DEADLINE = float(os.environ["T1327_DEADLINE"])
LABEL = os.environ.get("T1327_LABEL", "v1t")
JOB = os.environ.get("T1327_JOB", "")
PLAN = [t for t in os.environ.get("T1327_PLAN", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1327_LOAD_KEYS", "").split())
BUILD = os.environ.get("T1327_BUILD") == "1"
# the transformer file's header sha256: ErosMax from policy; old Eros as task 1203's record of the same file has it
MODEL = {"v1t": "v1t", "v1l": "v1t", "dfl": "v1t", "sw": "v1t", "df2": "v1t", "erd": "erd", "ed2": "erd"}.get(LABEL)
WEIGHTS = {"v1t": policy.EROS_MAX_V1_TURBO, "erd": "d17bd72c3ed451da8bbb04b904d70121315efd4c4918e91c4858b1d7ee67c146"}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "H3_SOL_DENSE_STEPS_JOB", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE",
                "MINIMAX_H3_REFINE_STEPS", "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE")  # fmt: skip
REQUEST_ENV = {"MINIMAX_H3_SAMPLER": "euler", "MINIMAX_H3_PROMPT_REUSE": "0"}
SHAPES = {(10, 1344, 768), (10, 768, 1344), (10, 768, 768), (5, 1344, 768), (15, 1344, 768)}
# seconds per forward of earlier one-pass jobs (tasks 1253, 1318, 1316), rounded up: the clock's estimate only
PER_FORWARD = {(10, 1344, 768): 1.85, (10, 768, 1344): 1.85, (10, 768, 768): 0.8, (5, 1344, 768): 0.75, (15, 1344, 768): 3.9}
COLD = {5: 40.0, 10: 60.0, 15: 120.0}  # the first clip of a shape: traces, programs, the audio decode's
FIRST = 50.0  # the first clip of a process
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1327", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur")  # fmt: skip


def _applied(pipeline):
    out = {}
    try:
        b = pipeline._transformer.transformer_blocks[0]
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}
    for name, read in (
        ("ff1_pins", lambda: b._ff1_pins is not None),
        ("use_fused_agmm", lambda: bool(b.use_fused_agmm)),
        ("ff1_fidelity", lambda: str(b.ff1_compute_kernel_config.math_fidelity)),
        ("qkv_fidelity", lambda: str(b.attn.qkv_compute_kernel_config.math_fidelity)),
        ("sdpa_fidelity", lambda: str(b.attn.sdpa_matmul_fidelity)),
    ):
        try:
            out[name] = read()
        except Exception as e:  # noqa: BLE001
            out[name] = "unread: " + repr(e)[:120]
    return out


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemFree", "MemAvailable"):
            mem[k] = round(int(v.split()[0]) / 2**20, 1)
    return {**mem, "load1": os.getloadavg()[0]}


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def clip_of(token):
    m = re.fullmatch(r"ex4fl-(5|10|15)-(\d+)x(\d+)-f(4|6)-o(64|32|D)-s(\d+)(-w)?", token)
    assert m, f"bad plan token {token}"
    dur, width, height, seed = (int(m.group(i)) for i in (1, 2, 3, 6))
    overlap = None if m.group(5) == "D" else int(m.group(5))
    assert (dur, width, height) in SHAPES, f"{token}: not a cell of this task"
    fr = os.environ["T1327_FRAMES"]
    files = {"image": f"{fr}/ex4-first-{width}x{height}.png", "last_image": f"{fr}/ex4-last-{width}x{height}.png"}
    return {"name": f"{LABEL}-{token}", "token": token, "case": "ex4", "dur": dur, "width": width, "height": height,
            "cell": f"{dur}-{width}x{height}", "kind": "first+last", "frames": policy.get_num_frames(dur), "forwards": int(m.group(4)),
            "overlap": overlap, "seed": seed, "files": files, "warmup": bool(m.group(7))}  # fmt: skip


def need_of(c, shapes_run, arms_run, first):
    """The clock's estimate of one clip, with what its first clip of a shape, of an arm and of the process adds."""
    need = 3.0 + c["forwards"] * PER_FORWARD[(c["dur"], c["width"], c["height"])] + 0.25 * c["dur"]
    if c["cell"] not in shapes_run:
        need += COLD[c["dur"]]
    elif (c["cell"], c["overlap"]) not in arms_run:
        need += 25.0 + c["dur"]  # the decode programs of the other tile grid
    return need + (FIRST if first else 0.0)


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1327(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1327_CASES"]))
    clips = [clip_of(t) for t in PLAN]
    assert clips, "no plan"
    for c in clips:
        for k, f in c["files"].items():
            assert Path(f).exists(), f"{c['name']}: no picture for {k}"
            with Image.open(f) as im:
                assert im.size == (c["width"], c["height"]), (f, im.size)
    cells = list(dict.fromkeys(c["cell"] for c in clips))
    for cell in cells:  # a cell is a block of the plan, each of its arms a block that starts with its warm-up
        block = [c for c in clips if c["cell"] == cell]
        at = clips.index(block[0])
        assert clips[at:at + len(block)] == block, f"cell {cell} is not one block of the plan"
        arms = list(dict.fromkeys(c["overlap"] for c in block))
        assert [c["overlap"] for c in block] == [o for o in arms for c in block if c["overlap"] == o], f"cell {cell}: an arm is not one block"
        for overlap in arms:
            arm = [c["warmup"] for c in block if c["overlap"] == overlap]
            assert arm[0] and not any(arm[1:]), f"cell {cell}: arm o{overlap} needs its warm-up first, once"
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert MODEL in WEIGHTS, LABEL
    assert "H3_VAE_TILE_OVERLAP" not in os.environ, "the decode overlap is unset at load: the arms set the VAE's fields"
    if MODEL == "v1t":
        assert os.environ.get("H3_SOL_ATTN") == "0", "v1t: serving's H3_SOL_ATTN=0"
    else:
        for k in ("H3_SOL_ATTN", "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_AGMM_MODE", "MINIMAX_H3_FF_UP_MM_FIDELITY",
                  "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_LOWRES_UPSCALER"):  # fmt: skip
            assert k not in os.environ, f"erd: serving sets no {k} for old Eros"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1327_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit, or (T1327_BUILD=1) are built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1327 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        t1 = time.time()
        if BUILD:
            entry["cache"] = "built"
            out = load0(tt_model, **kw)
        else:
            kw["get_torch_state_dict"], kw["create_cache"] = get, False
            out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1327 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae

    def _try(read):
        try:
            return read()
        except Exception as e:  # noqa: BLE001
            return "unread: " + repr(e)[:120]

    built = (int(vae.decode_tile_overlap), bool(vae.pack_spare_columns))
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "task": "t2va", "build": BUILD,
        "transformer_file": str(getattr(pipeline, "transformer_file", None)), "transformer_cache": cached or None,
        "dit_weight_mode": _try(pipeline._dit_weight_mode), "trace_denoise": _try(lambda: pipeline.trace_denoise),
        "switches": switches, "load_keys": list(LOAD_KEYS), "vae_built": list(built),
        "requested_sol": _try(lambda: str(pipeline._requested_sol_schedule())),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
        "video_shift": _try(lambda: pipeline.video_shift), "audio_shift": _try(lambda: pipeline.audio_shift),
        "host": _host(), "applied": _applied(pipeline),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())),
        "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
    })  # fmt: skip
    if BUILD:
        (ROOT / "leaf-built").write_text(f"{JOB} {load_s}\n")
    assert weights == WEIGHTS[MODEL], weights
    assert LABEL in ("dfl", "sw", "df2", "ed2") or built == (64, False), f"the VAE was built with overlap and packing {built}, not (64, False)"

    req, held, clock = {}, {}, {"t0": 0.0}
    warm32 = []
    build0, draw0 = pipeline._build_schedulers, pm.draw_request_latents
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
        req.setdefault("noise_sha256", []).append({
            "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
            "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})  # fmt: skip
        return out

    def decode(vae_, rows, *args, **kw):
        held["rows"] = rows
        held["decode_fields"] = [int(vae.decode_tile_overlap), bool(vae.pack_spare_columns)]
        return decode0(vae_, rows, *args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents = build, draw
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture
    stopped, errors, ran = [], [], []

    def render(c):
        name, forwards = c["name"], c["forwards"]
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last_t, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO")  # fmt: skip
        keys = {k: Image.open(f).convert("RGB") for k, f in c["files"].items()}
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(REQUEST_ENV)
        # what H3_VAE_TILE_OVERLAP=<n> sets at the pipeline build; o64 is the build with the env unset
        if c["overlap"] is not None:
            vae.decode_tile_overlap, vae.pack_spare_columns = c["overlap"], c["overlap"] != 64
        asked = forwards + 1
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        prompt = cases[c["case"]]["video_prompt"]
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked, num_frames=c["frames"],
                           height=c["height"], width=c["width"], **keys)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        low = any("low-res first stage" in x for x in lines)
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": c["kind"], "seconds": c["dur"], "cell": c["cell"],
            "seed": c["seed"], "forwards": forwards, "arm": f"o{c['overlap'] or 'D'}", "overlap": c["overlap"],
            "decode_fields": held.get("decode_fields"), "sampler": "euler", "request_env": dict(REQUEST_ENV),
            "decode_fields_end": [int(vae.decode_tile_overlap), bool(vae.pack_spare_columns)],
            "warmup": c["warmup"], "timed": not c["warmup"], "process_clip": len(ran) + 1,
            "size": [c["width"], c["height"]], "frames": c["frames"], "pictures": c["files"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12], "weights": weights,
            "sampler_log": [x for x in lines if "sampler" in x][:4],
            "program_cache_misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
            **req, "num_inference_steps": asked, "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "host_end": _host(),
            "log": lines[:80],
        }  # fmt: skip
        warnings = []
        if len(steps) != forwards:
            warnings.append(f"{len(steps)} forwards ran, {forwards} asked")
        if low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if len(req.get("noise_sha256", [])) != 1:
            warnings.append(f"{len(req.get('noise_sha256', []))} noise draws")
        if any("sampler: lcm" in x for x in lines):
            warnings.append("the log's sampler line says lcm")
        if c["overlap"] is not None and held.get("decode_fields") != [c["overlap"], c["overlap"] != 64]:
            warnings.append(f"the decode ran with fields {held.get('decode_fields')}")
        if any("ignored" in x for x in lines):
            warnings.append("a request switch was ignored: " + next(x for x in lines if "ignored" in x)[:160])
        rec["warnings"] = warnings
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:600]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            try:
                rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
                rec["latent_shape"] = list(rows.shape)
            except Exception as e:  # noqa: BLE001
                rec["latent_sha256"] = "unread: " + repr(e)[:120]
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        if not c["warmup"]:  # a warm-up clip keeps its record and crc32 only
            frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        wave = out.audio[0].detach().cpu().float().numpy()
        rec["audio_md5"] = hashlib.md5(np.ascontiguousarray(wave).tobytes()).hexdigest()
        if not c["warmup"]:
            np.save(ROOT / f"{name}.aud.npy", wave)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps(kept, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1327 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}")

    # a cell an earlier job left partial runs again whole; a cell that failed twice is given up (its .error files stay)
    todo = []
    for cell in cells:
        block = [c for c in clips if c["cell"] == cell]
        have = [c for c in block if (ROOT / f"{c['name']}.json").exists()]
        fails = sum(len(list(ROOT.glob(f"{c['name']}.error*"))) for c in block)
        if len(have) == len(block):
            continue
        if fails >= 2:
            (ROOT / f"gave-up-{cell}").write_text(f"{JOB}: {fails} failed tries\n")
            continue
        if have or list(ROOT.glob(f"{LABEL}-ex4fl-{cell}-*.yuv")):
            aside = ROOT / f"aside-{JOB or 'x'}-{int(time.time())}"
            aside.mkdir(exist_ok=True)
            for c in block:
                for f in ROOT.glob(f"{c['name']}.*"):
                    if ".error" not in f.name:
                        os.replace(f, aside / f.name)
            _append("setup.jsonl", {"kind": "cell moved aside", "cell": cell, "to": aside.name, "had": [c["name"] for c in have]})
        todo.append((cell, block))
    shapes_run, arms_run = set(), set()
    try:
        for cell, block in todo:
            sim_shapes, sim_arms, need = set(shapes_run), set(arms_run), 0.0
            for i, c in enumerate(block):
                need += need_of(c, sim_shapes, sim_arms, first=not ran and i == 0)
                sim_shapes.add(c["cell"])
                sim_arms.add((c["cell"], c["overlap"]))
            if time.time() + need > DEADLINE:
                stopped.append(f"cell {cell}: {need:.0f} s needed, {DEADLINE - time.time():.0f} s left")
                break
            logger.info(f"T1327 cell {cell}: {need:.0f} s estimated, {DEADLINE - time.time():.0f} s left")
            failed = False
            for c in block:
                try:
                    render(c)
                    ran.append(c["name"])
                    if LABEL in ("dfl", "df2", "ed2") and c["name"].endswith("-w") and not warm32:
                        # the default-path run: the load-time warm decode of the listed job at 32 px, once, on the
                        # device (this process loads with warmup=False, so the pipeline's warm-up does not call it)
                        warm32.append({"kind": "warm32", "error": None})
                        w0 = time.perf_counter()
                        try:
                            pipeline._warm_vae_decode_overlap_32()
                        except Exception as e:  # noqa: BLE001
                            warm32[0]["error"] = f"{type(e).__name__}: {e}"[:300]
                        warm32[0].update(s=round(time.perf_counter() - w0, 3),
                                         vae_after=[int(vae.decode_tile_overlap), bool(vae.pack_spare_columns)])
                        _append("setup.jsonl", warm32[0])
                        logger.info("T1327 warm32 " + json.dumps(warm32[0]))
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{c['name']}: {type(e).__name__}: {e}"[:400])
                    logger.error(f"T1327 clip {c['name']} failed: {type(e).__name__}: {e}")
                    n = len(list(ROOT.glob(f"{c['name']}.error*")))
                    (ROOT / f"{c['name']}.error{n or ''}").write_text(errors[-1] + "\n")
                    failed = True
                    break
                shapes_run.add(c["cell"])
                arms_run.add((c["cell"], c["overlap"]))
            if failed:  # a fresh process renders what is left: the state after a failed clip is not trusted
                stopped.append(f"cell {cell}: a clip failed")
                break
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents = build0, draw0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        vae.decode_tile_overlap, vae.pack_spare_columns = built
    missing = [c["name"] for c in clips
               if not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"gave-up-{c['cell']}").exists()]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "stopped": stopped, "missing": missing})
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1327 end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
