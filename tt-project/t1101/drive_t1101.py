# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1101 device driver: the shortened two-pass recipe on the Mystic 0.25 file, one model load a job.

Every clip: 10 s (243 frames), a start + last frame job, every forward dense ring attention (H3_SOL_ATTN=0, the off
switch), no low-res stage, no step cache, the clean prompt (the case's video text), hedgehog (case 4, seed 42) and
alley (case a, seed 6). The job's group (T1101_GROUP) says what it renders:
  p1  the first passes, their video latents and sound rows saved, no video decode:
        p1-p4x896-<key>  896x512, 4 lcm forwards     p1-p4x736-<key>  736x416, 4 lcm forwards (update 08:30 PST 12-01)
        p1-p4x640-<key>  640x480, 4 lcm forwards     p1-p8x640-<key>  640x480, 8 lcm forwards
        (the pipeline's own schedule: "simple", shift 12 video, 3 audio, checked against sigmas.json's P4 / P8 lists)
      then, only with time left, a path check at 1024x768 (2s-..., nothing kept but its record: it puts that size's
      kernels on disk for the next job)
  b   the second passes on the plain (bicubic, host, plain1101.py) upscales  up-b-<arm>-<key>.safetensors
  l   the second passes on the learned (workflow's 2D upscaler, host, t1094/upscale1094.py) upscales  up-l-...
        2p-<b|l>-<arm>-s3-<key>  start = 0.813 noise + 0.187 upscaled latent, 3 lcm forwards on 0.813, 0.618, 0.347, 0
        2p-<b|l>-<arm>-s2-<key>  start = 0.861 noise + 0.139 upscaled latent, 2 lcm forwards on 0.861, 0.536, 0
      at 1344x768 for the 896x512 and 736x416 first passes and at 1024x768 for the 640x480 ones; p8x640 gets s3 only. The sound is
      the first pass's (its rows decoded again; the second pass's own sound rows start from them and are dropped).
The first render of each (size, schedule) in a job is its warm-up (recorded with "warmup", nothing of it saved), then
the same item is rendered again and kept. The sampler is the landed MINIMAX_H3_SAMPLER=lcm; the tail sigmas go in
through MiniMaxH3Scheduler.set_timesteps(sigmas=...), read from sigmas.json (sigmas1101.py). Glue from
t1094/drive_t1094.py and t1100/drive_t1100.py: no pipeline code changes. Resumable: a kept item is skipped.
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
from safetensors.torch import load_file, save_file

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1101_ROOT"])
DEADLINE = float(os.environ["T1101_DEADLINE"])
JOB = os.environ.get("T1101_JOB", "")
FILE = os.environ["T1101_FILE"]
CASES = json.loads(Path(os.environ["T1101_CASES"]).read_text())
# a start + last frame or text job carries no sheet: only the video half of a prompt is ever sent (update 06:25 PST 12-01)
assert not any(w in c["video_prompt"] for c in CASES.values() for w in ("Reference sheet", "Top Row", "Generated video:")), "sheet prompt"
FRAMES_DIR = Path(os.environ["T1101_FRAMES"])
GROUP = os.environ["T1101_GROUP"]
assert GROUP in ("p1", "b", "l"), GROUP
SIGMAS = json.loads(Path(os.environ["T1101_SIGMAS"]).read_text())

FRAMES, T = 243, 72
KEYS = {"fl-c4-s42": ("4", 42), "fl-ca-s6": ("a", 6)}  # hedgehog first
# arm: first-pass size, first-pass forwards, the second pass's size, the second passes it gets
ARMS = {"p4x896": ((896, 512), 4, (1344, 768), ("s3", "s2")), "p4x736": ((736, 416), 4, (1344, 768), ("s3", "s2")),
        "p4x640": ((640, 480), 4, (1024, 768), ("s3", "s2")), "p8x640": ((640, 480), 8, (1024, 768), ("s3",))}
UPSCALE = {"b": "bicubic, each frame (plain1101.py)", "l": "the workflow's learned 2D latent upscaler (t1094/upscale1094.py)"}
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
DIGEST = {"v1tm025": policy.EROS_MAX_V1_TURBO_MYSTIC_025}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REUSE, SAMPLER = "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_SAMPLER"
FORWARD_S = {1344: 2.0, 1024: 1.5, 896: 0.8, 736: 0.55, 640: 0.5}  # before this job has measured one
ON_DISK = (736, 896, 1344)  # sizes whose kernels the copied kernel cache holds (task 1094's); others leave a marker file
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "device (dispatch)", "blend  ", "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "sampler")


def card_tail(steps=3, denoise=0.3, threshold_noise=0.025):
    """ComfyUI's linear_quadratic schedule for int(steps / denoise) steps, its last steps + 1 values."""
    total = int(steps / denoise)
    linear_steps = total // 2
    linear = [i * threshold_noise / linear_steps for i in range(linear_steps)]
    diff = linear_steps - threshold_noise * total
    quadratic_steps = total - linear_steps
    coef = diff / (linear_steps * quadratic_steps**2)
    linear_coef = threshold_noise / linear_steps - 2 * diff / quadratic_steps**2
    const = coef * linear_steps**2
    quadratic = [coef * i**2 + linear_coef * i + const for i in range(linear_steps, total)]
    return [1.0 - x for x in linear + quadratic + [1.0]][-(steps + 1):]


def audio_sigma(s):
    base = s / (VIDEO_SHIFT - (VIDEO_SHIFT - 1.0) * s)
    return AUDIO_SHIFT * base / (1.0 + (AUDIO_SHIFT - 1.0) * base)


TAILS = {"s3": card_tail(3), "s2": card_tail(2)}
AUDIO_TAILS = {k: [audio_sigma(s) for s in v] for k, v in TAILS.items()}
for _k, _n in (("s3", "S3"), ("s2", "S2")):  # the lists written before the job (SIGMAS.txt) are the ones run
    assert np.allclose(TAILS[_k], SIGMAS[_n]["video"], atol=2e-6) and np.allclose(AUDIO_TAILS[_k], SIGMAS[_n]["audio"], atol=2e-6), _k


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "file": FILE, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _numbers(profile):
    return {k: round(float(v), 4) for k, v in (profile or {}).items() if isinstance(v, (int, float, np.floating))}


def _save(path, tensors):
    tmp = str(path) + ".tmp"
    save_file({k: v.contiguous() for k, v in tensors.items()}, tmp)
    os.replace(tmp, path)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()[:16]


def work():
    """The group's items, a block a (size, schedule): (mode, arm, key, kind, case, seed, tail, upscale kind).

    Group l ends with the second passes on the plain upscales that group b's job left unrendered (a preempt, the clock)."""
    keys = [(key, "fl", case, seed) for key, (case, seed) in KEYS.items()]
    if GROUP == "p1":
        return [("p1", arm, *k, "", "") for arm in ARMS for k in keys] + [("2s", "p4x640", *keys[0], "s3", "")]
    wide = [arm for arm in ARMS if ARMS[arm][2][0] == 1344]  # the 1344x768 blocks first: their kernels are on disk
    return [("2p", arm, *k, tail, g) for g in (("l",) + (() if os.environ.get("T1101_NO_B") else ("b",)) if GROUP == "l" else ("b",))
            for arms in (wide, [a for a in ARMS if a not in wide]) for tail in ("s3", "s2")
            for arm in arms if tail in ARMS[arm][3] for k in keys]


def name_of(item):
    mode, arm, key, tail = item[0], item[1], item[2], item[6]
    return f"p1-{arm}-{key}" if mode == "p1" else f"{mode}-{item[7] if mode == '2p' else 'tri'}-{arm}-{tail}-{key}"


def up_file(item):
    return ROOT / f"up-{item[7]}-{item[1]}-{item[2]}.safetensors"


def kept(item):
    n = name_of(item)
    if item[0] == "2s":
        return (ROOT / f"{n}.ok").exists() or (ROOT / f"{n}.skip").exists()
    return (ROOT / (f"{n}.safetensors" if item[0] == "p1" else f"{n}.ok")).exists()


def runnable(item):
    if item[0] == "p1":
        return True
    first = (ROOT / f"p1-{item[1]}-{item[2]}.safetensors").exists()
    return first if item[0] == "2s" else first and up_file(item).exists()


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1101(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for m in ("idle", "stopped", "done"):
        (ROOT / m).unlink(missing_ok=True)
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}
    sol = {k: v for k, v in switches.items() if k.startswith("H3_SOL_")}
    assert sol == {"H3_SOL_ATTN": "0"}, f"Sol switches other than the off switch: {sol}"
    errors_file = ROOT / "errors.json"
    errors = json.loads(errors_file.read_text()) if errors_file.exists() else {}

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    assert pipeline._lowres_weights() == DIGEST[FILE], pipeline._lowres_weights()
    assert (pipeline.video_shift, pipeline.audio_shift) == (VIDEO_SHIFT, AUDIO_SHIFT)
    assert pipeline._pdd is None, "a PDD file: the lcm step refuses it and its schedule would replace the simple one"
    assert pipeline._requested_sol_schedule() is None, "Sol attention is requested: these rows are dense"
    trace_audio = getattr(pipeline, "trace_audio", False)
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False  # audio decode untraced, as task 1086
    vae = pipeline._vae
    patch, channels = pipeline.patch_size, pipeline.vae_config.latent_channels
    _append("setup.jsonl", {"kind": "load", "load_s": round(time.perf_counter() - t0, 3),
                            "weights": pipeline._lowres_weights(), "transformer_file": str(pipeline.transformer_file),
                            "trace_denoise": pipeline.trace_denoise, "ladder": list(pipeline.bucket_ladder),
                            "switches": switches, "group": GROUP, "tails": TAILS, "audio_tails": AUDIO_TAILS,
                            "attention": "dense ring (H3_SOL_ATTN=0)"})

    req, plan, cap, clock, seen, warm, warmed = {}, {}, {}, {"t0": 0.0}, {}, set(), set()
    build0, draw0 = pipeline._build_schedulers, pm.draw_request_latents
    dec_v0, dec_a0 = pipeline._decode_video, pipeline._decode_audio
    capture0, lcm0 = ttnn.begin_trace_capture, pm.MiniMaxH3Scheduler.lcm_step
    pipeline._resolve_explicit_canvas = lambda h, w: (h, w)  # the first-pass sizes are not served sizes (as task 1094)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        if plan.get("tail"):
            scheduler.set_timesteps(sigmas=TAILS[plan["tail"]])
            audio_scheduler.set_timesteps(sigmas=AUDIO_TAILS[plan["tail"]])
        req["video_sigmas"] = [round(float(x), 6) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def lcm(self, i, sample, model_output, generator):
        req["lcm_steps"] = req.get("lcm_steps", 0) + 1
        return lcm0(self, i, sample, model_output, generator)

    def draw(generator, **kw):
        cond, v, a = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append(
            {"video": hashlib.sha256(v.float().numpy().tobytes()).hexdigest()[:16],
             "audio": hashlib.sha256(a.float().numpy().tobytes()).hexdigest()[:16]})
        if plan.get("start") is not None:
            up_rows, audio_rows = plan["start"]
            assert up_rows.shape == v.shape and audio_rows.shape == a.shape, (up_rows.shape, v.shape, audio_rows.shape, a.shape)
            sv, sa = float(TAILS[plan["tail"]][0]), float(AUDIO_TAILS[plan["tail"]][0])
            v = ((1.0 - sv) * up_rows.to(torch.float32) + sv * v.to(torch.float32)).to(v.dtype)
            a = ((1.0 - sa) * audio_rows.to(torch.float32) + sa * a.to(torch.float32)).to(a.dtype)
            req["start_mix"] = [round(sv, 6), round(sa, 6)]
        return cond, v, a

    def dec_v(vae_, rows, t, h, w, ncond, on_frames=None):
        cap["video_rows"] = rows[ncond:].detach().to(torch.float32).cpu().clone()
        cap["thw"] = [int(t), int(h), int(w)]
        if plan.get("skip_video_decode"):
            return np.zeros((FRAMES, 2, 2), np.uint8)
        return dec_v0(vae_, rows, t, h, w, ncond, on_frames=on_frames)

    def dec_a(decoder, rows, n, ncond=0):
        cap["audio_rows"] = rows[ncond:].detach().to(torch.float32).cpu().clone()
        if plan.get("audio_rows") is not None:
            return dec_a0(decoder, plan["audio_rows"].to(rows.dtype), n, 0)
        return dec_a0(decoder, rows, n, ncond)

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents = build, draw
    pipeline._decode_video, pipeline._decode_audio = dec_v, dec_a
    ttnn.begin_trace_capture, pm.MiniMaxH3Scheduler.lcm_step = capture, lcm

    def fits(name, width, kind, forwards):
        # a size's first render in a job: 26 s with its kernels on disk (task 1094, job 900), 252 s without (job 894)
        first = 0.0 if (width, kind) in warm else 45.0 if width in ON_DISK or (ROOT / f"kernels-{width}").exists() else 270.0
        need = 12.0 + forwards * seen.get(width, FORWARD_S[width]) * 1.04 + first
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return False
        return True

    def render(item, warmup=False):
        mode, arm, key, kind, case, seed, tail, _g = item
        name = name_of(item)
        small, p1_forwards, full, _ = ARMS[arm]
        width, height = small if mode == "p1" else full
        forwards = p1_forwards if mode == "p1" else len(TAILS[tail]) - 1
        if not fits(name, width, kind, forwards):
            if mode == "2s":  # the path check is only for spare time: its absence stops nothing
                stopped.clear()
                (ROOT / f"{name}.skip").write_text("no time left for the path check\n")
                return True
            return False
        plan.clear()
        cap.clear()
        p1_file = ROOT / f"p1-{arm}-{key}.safetensors"
        inputs = {}
        if mode == "p1":
            plan["skip_video_decode"] = True
        else:
            first = load_file(str(p1_file))
            assert list(first["latent"].shape) == [1, channels, T, small[1] // 16, small[0] // 16], first["latent"].shape
            if mode == "2p":
                up = load_file(str(up_file(item)))["latent"].to(torch.float32)
                inputs["upscaled"] = {"file": str(up_file(item)), "sha256": _sha(up_file(item)), "by": UPSCALE[item[7]]}
            else:
                up = torch.nn.functional.interpolate(first["latent"].to(torch.float32), mode="trilinear",
                                                     size=(T, full[1] // 16, full[0] // 16), align_corners=False)
                inputs["upscaled"] = {"by": "trilinear in the driver (path check only)"}
            assert list(up.shape) == [1, channels, T, full[1] // 16, full[0] // 16], up.shape
            inputs["first_pass"] = {"file": str(p1_file), "sha256": _sha(p1_file)}
            plan.update(tail=tail, start=(patchify_video_latents(up, patch), first["audio_rows"]),
                        audio_rows=first["audio_rows"])
        marks, steps, lines = {}, [], []

        def on_event(event):
            now, k = time.perf_counter(), type(event).__name__
            if k == "DenoiseStep":
                steps.append(now)
            elif k in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300])
                          if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        keys = {}
        if kind == "fl":
            for k, n in (("image", 0), ("last_image", FRAMES - 1)):
                keys[k] = Image.open(FRAMES_DIR / f"{width}x{height}" / f"c{case}-s{seed}-f{n}.png").convert("RGB")
                assert keys[k].size == (width, height), keys[k].size
        os.environ[REUSE] = "0"
        os.environ[SAMPLER] = "lcm"
        req.clear()
        vae.last_decode_profile = None
        load1 = round(os.getloadavg()[0], 1)
        error = out = None
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(CASES[case]["video_prompt"], seed=seed, on_event=on_event, num_inference_steps=forwards + 1,
                           num_frames=FRAMES, height=height, width=width, **keys)
        except Exception as e:  # noqa: BLE001 - recorded, the item is retried once in a later job
            error = e
        finally:
            end = time.perf_counter()
            os.environ.pop(SAMPLER, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        step_s = [round(y - x, 3) for x, y in zip([start, *steps], steps)]
        rec = {"name": name, "mode": mode, "arm": arm, "tail": tail, "key": key, "kind": kind, "case": case, "seed": seed,
               "group": item[7] or GROUP, **({"warmup": True} if warmup else {}), **inputs,
               "prompt_head": CASES[case]["video_prompt"][:80], "prompt_kind": "clean prompt",
               "prompt_sha256": hashlib.sha256(CASES[case]["video_prompt"].encode()).hexdigest()[:12],
               "width": width, "height": height, "forwards": forwards, "sampler": "lcm",
               "attention": "dense ring (H3_SOL_ATTN=0)", **req, "render_s": round(end - t, 3),
               "to_denoise_s": round(start - t, 3), "step_s": step_s,
               "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
               "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "load1": load1,
               "pst": time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600)), "log": lines[:60]}
        misses = [x.split("misses:", 1)[1] for x in lines if "program cache misses" in x and "misses:" in x]
        rec["cache_misses"] = sum(int(n) for n in re.findall(r": (\d+)", misses[-1])) if misses else None
        if rec.get("trace_captures") or rec["cache_misses"]:
            rec["not_steady"] = f"{len(rec.get('trace_captures', []))} trace captures, {rec['cache_misses']} cache misses"
        warm.add((width, kind))
        if error is None:
            lcm_steps = rec.get("lcm_steps", 0)
            want = SIGMAS[f"P{forwards}"] if mode == "p1" else SIGMAS[tail.upper()]
            if len(steps) != forwards:
                error = AssertionError(f"{len(steps)} forwards, wanted {forwards}")
            elif lcm_steps < forwards:
                error = AssertionError(f"sampler: {lcm_steps} lcm steps on a {rec['sampler']} request")
            elif (mode != "p1") != ("start_mix" in rec):
                error = AssertionError("the second pass did not start from the upscaled latent" if mode != "p1"
                                       else "a first pass started from a latent")
            elif not (np.allclose(rec["video_sigmas"], want["video"], atol=1e-5) and np.allclose(rec["audio_sigmas"], want["audio"], atol=1e-5)):
                error = AssertionError(f"sigmas {rec['video_sigmas']} / {rec['audio_sigmas']} are not SIGMAS.txt's {want}")
            elif len(rec["noise_sha256"]) != 1:
                error = AssertionError(f"{len(rec['noise_sha256'])} noise draws in one request")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            errors[name] = errors.get(name, 0) + 1
            errors_file.write_text(json.dumps(errors))
        else:
            if len(step_s) > 1:
                seen[width] = float(np.median(step_s[1:]))
            if width not in ON_DISK:
                (ROOT / f"kernels-{width}").write_text(JOB + "\n")
            if warmup:
                warmed.add((width, forwards, tail))
            elif mode == "2s":
                (ROOT / f"{name}.ok").write_text(JOB + "\n")
            elif mode == "p1":
                t_, h_, w_ = cap["thw"]
                latent = unpatchify_video_tokens(cap["video_rows"], t_, h_, w_, channels, patch)
                rec["latent"] = {"shape": list(latent.shape), "mean": round(float(latent.mean()), 4), "std": round(float(latent.std()), 4)}
                _save(ROOT / f"{name}.safetensors", {"latent": latent, "rows": cap["video_rows"], "audio_rows": cap["audio_rows"]})
                rec["kept"] = True
            else:
                rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
                frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
                frames.tofile(ROOT / f"{name}.yuv")
                rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
                rec["crc32"] = _crc(frames)
                np.save(ROOT / f"{name}.aud.npy", out.audio[0].detach().cpu().float().numpy())
                (ROOT / f"{name}.ok").write_text(JOB + "\n")
                rec["kept"] = True
        _append("renders.jsonl", rec)
        if rec.get("kept"):
            _append("results.jsonl", {k: v for k, v in rec.items() if k != "log"})
        what = "warm-up, not kept" if warmup and "error" not in rec else "kept" if rec.get("kept") else rec.get("error")
        logger.info(f"t1101 {name}: {what} render {rec['render_s']} s steps {step_s}")
        return True

    def todo(items):
        return [i for i in items if not kept(i) and errors.get(name_of(i), 0) < 2 and runnable(i)]

    try:
        while not stopped:
            item = next(iter(todo(work())), None)
            if item is None:
                break
            try:
                # the first render of a (size, schedule) in a job is its warm-up (not kept); the same item is then
                # rendered again and kept. The path check is one render, nothing of it kept.
                small, p1_forwards, full, _ = ARMS[item[1]]
                block = ((small if item[0] == "p1" else full)[0], p1_forwards if item[0] == "p1" else len(TAILS[item[6]]) - 1, item[6])
                if not render(item, warmup=item[0] != "2s" and block not in warmed):
                    break
            except Exception as e:  # noqa: BLE001 - an item's own set-up or saving failed: recorded, the job goes on
                errors[name_of(item)] = errors.get(name_of(item), 0) + 1
                errors_file.write_text(json.dumps(errors))
                _append("renders.jsonl", {"name": name_of(item), "error": f"outside the pipeline call: {type(e).__name__}: {e}"[:800]})
                logger.info(f"t1101 {name_of(item)}: {type(e).__name__}: {e}")
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents = build0, draw0
        pipeline._decode_video, pipeline._decode_audio = dec_v0, dec_a0
        ttnn.begin_trace_capture, pm.MiniMaxH3Scheduler.lcm_step = capture0, lcm0
    left = [name_of(i) for i in work() if not kept(i) and i[0] != "2s"]
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif left:
        (ROOT / "idle").write_text("not rendered (no input file, or two errors): " + " ".join(left) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    _append("setup.jsonl", {"kind": "end", "stopped": stopped[:1], "left": left, "errors": errors})
