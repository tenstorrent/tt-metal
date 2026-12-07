"""Task #1424 (order o569): old Eros (q7a) start-picture clips on an EARLIER ltx-rt python tree, same request as arm S.

The earlier tree's models/ and tests/ run on today's ttnn build (worktree t1140-land) and read today's converted
weights from a copy of today's cache (dit_cache_1115): only the python tree is from the earlier date. The request is
arm S's: ex4 start picture, 1344x768, 4 forwards (num_inference_steps 5), the same prompt, seeds and start noise; the
noise hashes and sigmas are checked against the values of today's S job (T1424_WANT) and a difference is a warning in
the record, never silent. The driver uses only what the 11-15 tree has: create_pipeline, draw_request_latents,
_build_schedulers, the pipeline call and its events.

Env: T1424_ROOT (output folder), T1424_DEADLINE (epoch s), T1424_LABEL, T1424_JOB, T1424_PLAN and T1424_OPT (tokens
ex4-<4|10>-srv-s<seed>, comma separated; OPT may be -), T1424_CASES, T1424_FRAMES, T1424_COMMIT, T1424_WANT (json file),
T1424_READONLY_CACHE=1 (exabox, exa-run1424.sh: no converted weights are saved).
A kept clip (its .json exists) is skipped, so a second job renders the rest. Ends cleanly on SIGTERM.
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
import torch
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ.get("T1424_ROOT", "."))
DEADLINE = float(os.environ.get("T1424_DEADLINE", "0"))
LABEL, JOB = os.environ.get("T1424_LABEL", "T"), os.environ.get("T1424_JOB", "")
PLAN = [t for t in os.environ.get("T1424_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1424_OPT", "-").split(",") if t and t != "-"]
WIDTH, HEIGHT = 1344, 768
# today's driver's ladder (drive_t1424.py LADDER), so the padded length is the same as arm S's
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {l.split(":")[0]: round(int(l.split()[1]) / 1048576, 1) for l in open("/proc/meminfo") if l.startswith(("MemFree", "MemAvailable"))}  # fmt: skip
    return {**mem, "load1": os.getloadavg()[0]}


def _try(f):
    try:
        v = f()
        return v if isinstance(v, (int, float, bool, str, type(None), list, dict)) else str(v)[:200]
    except Exception as e:  # noqa: BLE001
        return f"n/a: {type(e).__name__}"


def _sha(t):
    return hashlib.sha256(t.float().numpy().tobytes()).hexdigest()[:16]


def clip_of(token):
    m = re.fullmatch(r"(ex4)-(4|10)-(srv)-s(\d+)", token)
    assert m, f"T1424 bad token {token}"
    dur = int(m.group(2))
    return {"name": f"{LABEL}-{token}", "token": token, "case": m.group(1), "dur": dur, "seed": int(m.group(4)),
            "frames": policy.get_num_frames(dur), "forwards": 4, "arm": "srv"}  # fmt: skip


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1424(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1424_CASES"]))
    want = json.load(open(os.environ["T1424_WANT"])) if os.environ.get("T1424_WANT") else {}
    picture = Image.open(Path(os.environ["T1424_FRAMES"]) / "ex4-first.png").convert("RGB")
    clips = [clip_of(t) for t in PLAN + OPT]
    todo = [c for c in clips if not (ROOT / f"{c['name']}.json").exists()]
    logger.info(f"T1424 plan {[c['name'] for c in clips]}; to render {[c['name'] for c in todo]}")
    if not [c for c in todo if c["token"] in PLAN]:
        (ROOT / "done").write_text("0\n")
        return

    load0, cached = pm.cache.load_model, []

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            if os.environ.get("T1424_READONLY_CACHE") == "1":  # exabox: the shared cache is only read, nothing is saved
                kw["create_cache"] = False
            t1 = time.time()
            out = load0(tt_model, **kw)
            cached.append({"subfolder": sub, "load_s": round(time.time() - t1, 1)})
            return out
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1424 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1424 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va", dit_fsdp=False, vae_output_type="yuv420", video_shift=12.0, audio_shift=3.0, warmup=False,
        bucket_ladder=LADDER)  # fmt: skip
    trace_audio = _try(lambda: pipeline.trace_audio)
    if hasattr(pipeline, "trace_audio"):  # as today's driver: no audio trace capture in a 570 s job
        pipeline.trace_audio = False
    req = {}
    build0, draw0 = pipeline._build_schedulers, pm.draw_request_latents

    def build(n):
        got = build0(n)
        req["num_inference_steps"] = n
        req["video_sigmas"] = [round(float(x), 5) for x in got[0].sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in got[1].sigmas]
        req["pdd_nodes"] = _try(lambda: [int(i) for i in pipeline._pdd_active[0]])
        return got

    def draw(*a, **kw):
        out = draw0(*a, **kw)
        req["noise_sha256"] = {"video": _sha(out[1]), "audio": _sha(out[2]), "cond": None if out[0] is None else _sha(out[0])}  # fmt: skip
        req["latent_shape"] = list(out[1].shape)
        return out

    pipeline._build_schedulers, pm.draw_request_latents = build, draw
    _append("setup.jsonl", {
        "kind": "load", "commit": os.environ.get("T1424_COMMIT"), "load_s": round(time.perf_counter() - t0, 1),
        "host": _host(), "weights": cached, "ladder": {"rungs": len(LADDER), "top": LADDER[-1]},
        "trace_audio_default": trace_audio, "trace_denoise": _try(lambda: pipeline.trace_denoise),
        "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)), "dit_weight_mode": _try(pipeline._dit_weight_mode),
        "dit_fsdp": _try(lambda: pipeline.dit_fsdp), "transformer_cache": _try(pipeline._transformer_cache_name),
        "video_shift": _try(lambda: pipeline.video_shift), "audio_shift": _try(lambda: pipeline.audio_shift),
        "pdd": _try(lambda: {"shifts": pipeline._pdd["shifts"], "contract": str(pipeline._pdd["contract"])[:400]}),
        "keyframe_noise_aug": _try(lambda: pm.MINIMAX_H3_KEYFRAME_NOISE_AUG),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("H3_", "MINIMAX_H3_", "LTX_", "TT_DIT_"))}})  # fmt: skip

    ran, stopped, errors, last = [], [], [], None
    prompt = cases["ex4"]["video_prompt"]
    for c in todo:
        est = 200.0 if last is None or last["frames"] != c["frames"] else max(30.0, 1.5 * last["render_s"])
        if DEADLINE and time.time() + est > DEADLINE:
            stopped.append(c["name"])
            continue
        req.clear()
        marks, steps = [], []

        def on_event(ev):
            n = type(ev).__name__
            (steps if n == "DenoiseStep" else marks).append((n, getattr(ev, "name", None), time.perf_counter()))

        try:
            t1 = time.perf_counter()
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=c["forwards"] + 1,
                           num_frames=c["frames"], height=HEIGHT, width=WIDTH, image=picture)  # fmt: skip
            render_s = time.perf_counter() - t1
        except KeyboardInterrupt:
            stopped.append(c["name"])
            (ROOT / "stopped").write_text(f"SIGTERM during {c['name']}\n")
            break
        except Exception as e:  # noqa: BLE001
            logger.exception(f"T1424 {c['name']} failed")
            errors.append({"name": c["name"], "error": f"{type(e).__name__}: {str(e)[:600]}"})
            break
        frames = out.video if isinstance(out.video, np.ndarray) else out.video.numpy()
        audio = out.audio[0] if isinstance(out.audio, (list, tuple)) else out.audio
        audio = audio.float().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio)
        sections, open_ = {}, {}
        for n, name, t in marks:
            if n == "SectionStart":
                open_[name] = t
            elif n == "SectionEnd" and name in open_:
                sections[name] = round(sections.get(name, 0.0) + t - open_.pop(name), 3)
        ts = [t for _, _, t in steps]
        w = want.get(c["token"], {})
        warnings = [f"{k}: {req.get(k)} here, {w[k]} in today's S job" for k in ("noise_sha256", "video_sigmas", "audio_sigmas")
                    if k in w and req.get(k) != w[k]]  # fmt: skip
        tmp = ROOT / f"{c['name']}.yuv.tmp"
        frames.tofile(tmp)
        os.replace(tmp, ROOT / f"{c['name']}.yuv")
        np.save(ROOT / f"{c['name']}.aud.npy", audio)
        rec = {"name": c["name"], "token": c["token"], "case": c["case"], "kind": "start picture", "seconds": c["dur"],
               "seed": c["seed"], "forwards": c["forwards"], "arm": c["arm"], "size": [WIDTH, HEIGHT], "frames": c["frames"],
               **req, "render_s": round(render_s, 3), "to_denoise_s": round(ts[0] - t1, 3) if ts else None,
               "step_s": [round(b - a, 3) for a, b in zip(ts, ts[1:])], "ran_forwards": len(ts), "sections_s": sections,
               "host": _host(), "warnings": warnings, "sampling_rate": _try(lambda: int(out.sampling_rate)),
               "fps": _try(lambda: float(out.fps)), "raw": {"shape": list(frames.shape), "dtype": str(frames.dtype)},
               "crc32": zlib.crc32(frames.tobytes()), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12],
               "first_clip_of_process": last is None, "tree": os.environ.get("T1424_COMMIT")}  # fmt: skip
        _append("renders.jsonl", rec)
        (ROOT / f"{c['name']}.json").write_text(json.dumps(rec, indent=1))
        logger.info(f"T1424 kept {c['name']} render_s={rec['render_s']} steps={rec['step_s']} warnings={warnings}")
        ran.append(c["name"])
        last = {"frames": c["frames"], "render_s": render_s}
    need = [c["name"] for c in clips if c["token"] in PLAN and not (ROOT / f"{c['name']}.json").exists()]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "stopped": stopped, "missing": need})
    assert not errors, f"T1424 errors {errors}"
    if need:  # the test passes; the run script sees no `done` file and exits 7 (resumable)
        (ROOT / "stopped").write_text(f"kept {len(ran)} this job; left for the next job: {need}\n")
    else:
        (ROOT / "stopped").unlink(missing_ok=True)
        (ROOT / "done").write_text("0\n")
