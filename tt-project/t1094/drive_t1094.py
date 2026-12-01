# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1094 device driver: the 10Eros-Max card's two-pass recipe beside a one-pass control, one model load a job.

Requests, all 10 s (243 frames), every forward dense ring attention (H3_SOL_ATTN=0, the off switch), no low-res
stage, no step cache:
  p1-<arm>-<key>   first pass: 8 lcm forwards on the pipeline's own 9-point schedules (shift 12 video, 3 sound) at
                   896x512 (arm 046) or 736x416 (arm 030); the denoised latent is saved, nothing is decoded.
  (host)           upscale1094.py turns p1-<arm>-<key>.safetensors into up-<arm>-<key>.safetensors (48x84 latent).
  2p-<arm>-<key>   second pass at 1344x768: start = 0.813 noise + 0.187 upscaled latent (sound 0.5208 noise +
                   0.4792 first-pass sound rows), 3 lcm forwards on the linear_quadratic tail 0.813, 0.618, 0.347, 0;
                   the sound decoded is the first pass's.
  ctl-<key>        one pass, 8 Euler forwards at 1344x768: what we serve today with dense attention.
  d4-<key>         one pass, 4 Euler forwards at 1344x768 (dddd: the served stream clip with every forward dense).
<key> = <kind>-c<case>-s<seed>; kind fl = start + last frame job (task 1086's frames 0 and 242, scaled to each
pass's size), f = start-frame job, t = text job. Order (message id 2138): the alley start + last frame seed 6 first,
then the hedgehog seed 42, then the chat agent's ex1 (case x, t1094/ex1x.on; case 1 with ex1.on is our own older
case, off since the 06:25 PST update) once its frames exist (read before every item); a
second pass runs as soon as its upscaled latent exists, ahead of every first pass still waiting.
  2s-046-fl-ca-s6  path check, not a row: the second pass from a plain trilinear resize of the first pass's latent
                   (the host's learned upscale takes about 10 min, longer than a job), so that the second pass's
                   code has run on the device before the last job depends on it.
The sampler is the landed MINIMAX_H3_SAMPLER=lcm (step noise from the seed + 1 generator); the tail sigmas go in
through MiniMaxH3Scheduler.set_timesteps(sigmas=...). Everything else here is glue: no pipeline code changes.
Resumable: an item whose file exists is skipped; a second pass runs once its up- file exists.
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

ROOT = Path(os.environ["T1094_ROOT"])
DEADLINE = float(os.environ["T1094_DEADLINE"])
JOB = os.environ.get("T1094_JOB", "")
FILE = os.environ["T1094_FILE"]
CASES = json.loads(Path(os.environ["T1094_CASES"]).read_text())
# a start + last frame or text job carries no sheet: only the video half of a prompt is ever sent (update 06:25 PST 12-01)
assert not any(w in c["video_prompt"] for c in CASES.values() for w in ("Reference sheet", "Top Row", "Generated video:")), "sheet prompt"
FRAMES_DIR = Path(os.environ["T1094_FRAMES"])

FRAMES, T = 243, 72
FULL, SMALL = (1344, 768), {"046": (896, 512), "030": (736, 416)}
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
DIGEST = {"v1tm025": policy.EROS_MAX_V1_TURBO_MYSTIC_025, "v1t": policy.EROS_MAX_V1_TURBO}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REUSE, SAMPLER = "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_SAMPLER"
FORWARD_S = {1344: 1.95, 896: 0.8, 736: 0.55}  # before this job has measured one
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


TAIL = card_tail()
AUDIO_TAIL = [audio_sigma(s) for s in TAIL]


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


def work():
    if FILE == "v1t":
        keys, arms = [("t", "4", 42, ("ctl",))], ["046"]
    else:
        # the alley and the hedgehog start + last frame rows reuse task 1086's dddd clip and task 1066's 8-dense anchor
        keys = [("fl", "a", 6, ()), ("fl", "4", 42, ()), ("2s",)]
        ex1 = [FRAMES_DIR / f"{w}x{h}" / f"c1-s42-f{n}.png" for w, h in (FULL, *SMALL.values()) for n in (0, FRAMES - 1)]
        if Path(os.environ["T1094_CASES"]).with_name("ex1.on").exists() and all(f.exists() for f in ex1):
            keys.append(("fl", "1", 42, ("ctl", "d4")))
        # the chat agent's ex1 (update 06:25 PST 12-01): chat-int's first.jpg and last.jpg, fitted as the pipeline fits
        # keyframes, and the text after 'Generated video:' of its prompt.txt (case x); case 1 above is our own older case
        exx = [FRAMES_DIR / f"{w}x{h}" / f"cx-s42-f{n}.png" for w, h in (FULL, *SMALL.values()) for n in (0, FRAMES - 1)]
        if "x" in CASES and Path(os.environ["T1094_CASES"]).with_name("ex1x.on").exists() and all(f.exists() for f in exx):
            keys.append(("fl", "x", 42, ("ctl", "d4")))
        # the host's learned upscale takes about 10 min a first pass (4 threads), so rows beyond these wait for
        # t1094/more.on: without it their first passes would have no second pass in the last job
        if Path(os.environ["T1094_CASES"]).with_name("more.on").exists():
            keys += [("fl", "4", 43, ()), ("t", "4", 42, ("ctl",)), ("t", "1", 42, ("ctl",))]
        arms = ["046", "030"]
    first, second = [], []
    for row in keys:
        if row == ("2s",):
            first.append(("2s", "046", "fl-ca-s6", "fl", "a", 6))
            continue
        kind, case, seed, controls = row
        key = f"{kind}-c{case}-s{seed}"
        first += [("p1", arm, key, kind, case, seed) for arm in arms] + [(c, "", key, kind, case, seed) for c in controls]
        second += [("2p", arm, key, kind, case, seed) for arm in arms]
    return first, second


def name_of(item):
    mode, arm, key = item[:3]
    return f"{mode}-{key}" if mode in ("ctl", "d4") else f"{mode}-{arm}-{key}"


def kept(item):
    n = name_of(item)
    if item[0] == "2s" and (ROOT / f"2p-{item[1]}-{item[2]}.ok").exists():
        return True
    return (ROOT / (f"{n}.safetensors" if item[0] == "p1" else f"{n}.ok")).exists()


def runnable(item):
    if item[0] == "2s":
        return (ROOT / f"p1-{item[1]}-{item[2]}.safetensors").exists()
    if item[0] != "2p":
        return True
    return all((ROOT / f"{p}-{item[1]}-{item[2]}.safetensors").exists() for p in ("p1", "up"))


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1094(mesh_device):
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
                            "switches": switches, "tail": TAIL, "audio_tail": AUDIO_TAIL, "attention": "dense ring (H3_SOL_ATTN=0)"})

    req, plan, cap, clock, seen, warm = {}, {}, {}, {"t0": 0.0}, {}, set()
    build0, draw0 = pipeline._build_schedulers, pm.draw_request_latents
    dec_v0, dec_a0 = pipeline._decode_video, pipeline._decode_audio
    capture0, lcm0 = ttnn.begin_trace_capture, pm.MiniMaxH3Scheduler.lcm_step
    pipeline._resolve_explicit_canvas = lambda h, w: (h, w)  # the first-pass sizes are not served sizes

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        if plan.get("tail"):
            scheduler.set_timesteps(sigmas=TAIL)
            audio_scheduler.set_timesteps(sigmas=AUDIO_TAIL)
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
            sv, sa = float(TAIL[0]), float(AUDIO_TAIL[0])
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
        need = 12.0 + forwards * seen.get(width, FORWARD_S[width]) * 1.04 + (0.0 if (width, kind) in warm else 45.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return False
        return True

    def render(item):
        mode, arm, key, kind, case, seed = item
        name = name_of(item)
        width, height = SMALL[arm] if mode == "p1" else FULL
        forwards = {"2p": 3, "2s": 3, "d4": 4}.get(mode, 8)
        if not fits(name, width, kind, forwards):
            return False
        plan.clear()
        cap.clear()
        if mode == "p1":
            plan["skip_video_decode"] = True
        if mode in ("2p", "2s"):
            first = load_file(str(ROOT / f"p1-{arm}-{key}.safetensors"))
            if mode == "2p":
                up = load_file(str(ROOT / f"up-{arm}-{key}.safetensors"))["latent"].to(torch.float32)
            else:
                up = torch.nn.functional.interpolate(first["latent"].to(torch.float32), mode="trilinear",
                                                     size=(T, FULL[1] // 16, FULL[0] // 16), align_corners=False)
            assert list(up.shape) == [1, channels, T, FULL[1] // 16, FULL[0] // 16], up.shape
            plan.update(tail=True, start=(patchify_video_latents(up, patch), first["audio_rows"]),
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
        if kind == "f":
            keys["image"] = Image.open(FRAMES_DIR / f"{width}x{height}" / f"c{case}-s{seed}.png").convert("RGB")
        if kind == "fl":
            for k, n in (("image", 0), ("last_image", FRAMES - 1)):
                keys[k] = Image.open(FRAMES_DIR / f"{width}x{height}" / f"c{case}-s{seed}-f{n}.png").convert("RGB")
                assert keys[k].size == (width, height), keys[k].size
        os.environ[REUSE] = "0"
        os.environ.pop(SAMPLER, None)
        if mode in ("p1", "2p", "2s"):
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
        rec = {"name": name, "mode": mode, "arm": arm, "key": key, "kind": kind, "case": case, "seed": seed,
               "prompt_head": CASES[case]["video_prompt"][:80], "prompt_kind": "clean prompt",
               "prompt_sha256": hashlib.sha256(CASES[case]["video_prompt"].encode()).hexdigest()[:12],
               "width": width, "height": height, "forwards": forwards, "sampler": "lcm" if mode in ("p1", "2p", "2s") else "euler",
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
            if len(steps) != forwards:
                error = AssertionError(f"{len(steps)} forwards, wanted {forwards}")
            elif (mode in ("ctl", "d4")) != (lcm_steps == 0) or (mode in ("p1", "2p", "2s") and lcm_steps < forwards):
                error = AssertionError(f"sampler: {lcm_steps} lcm steps on a {rec['sampler']} request")
            elif mode in ("2p", "2s") and "start_mix" not in rec:
                error = AssertionError("the second pass did not start from the upscaled latent")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            errors[name] = errors.get(name, 0) + 1
            errors_file.write_text(json.dumps(errors))
        else:
            if len(step_s) > 2:
                seen[width] = float(np.median(step_s[1:]))
            if mode == "p1":
                t_, h_, w_ = cap["thw"]
                latent = unpatchify_video_tokens(cap["video_rows"], t_, h_, w_, channels, patch)
                rec["latent"] = {"shape": list(latent.shape), "mean": round(float(latent.mean()), 4), "std": round(float(latent.std()), 4)}
                _save(ROOT / f"{name}.safetensors", {"latent": latent, "rows": cap["video_rows"], "audio_rows": cap["audio_rows"]})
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
        logger.info(f"t1094 {name}: {'kept' if rec.get('kept') else rec.get('error')} render {rec['render_s']} s steps {step_s}")
        return True

    def todo(items):
        return [i for i in items if not kept(i) and errors.get(name_of(i), 0) < 2 and runnable(i)]

    first, second = work()
    try:
        while not stopped:
            first, second = work()
            item = next(iter(todo(second)), None) or next(iter(todo(first)), None)
            if item is None:
                break
            try:
                if not render(item):
                    break
            except Exception as e:  # noqa: BLE001 - an item's own set-up or saving failed: recorded, the job goes on
                errors[name_of(item)] = errors.get(name_of(item), 0) + 1
                errors_file.write_text(json.dumps(errors))
                _append("renders.jsonl", {"name": name_of(item), "error": f"outside the pipeline call: {type(e).__name__}: {e}"[:800]})
                logger.info(f"t1094 {name_of(item)}: {type(e).__name__}: {e}")
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents = build0, draw0
        pipeline._decode_video, pipeline._decode_audio = dec_v0, dec_a0
        ttnn.begin_trace_capture, pm.MiniMaxH3Scheduler.lcm_step = capture0, lcm0
    left = [name_of(i) for i in first + second if not kept(i) and errors.get(name_of(i), 0) < 2]
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif left:
        (ROOT / "idle").write_text("waits for the host upscale of: " + " ".join(left) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    _append("setup.jsonl", {"kind": "end", "stopped": stopped[:1], "left": left, "errors": errors})
