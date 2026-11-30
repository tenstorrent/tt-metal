# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1037 device job (from t1036's drive_t1036.py): the card workflow's two-pass in its real form on 10Eros-Max v1.0
Turbo, dense, served math, 10 s (243 frames) with sound, seeds 6, 15 and 7 of the 20-seed study (cases.json). The
learned latent upscale between the passes runs on the host, outside the device jobs (upscale1037.py), so the label
is the half of the two-pass this job runs. Copied into the job's own tree copy for one broker job, removed after;
never committed to a code branch.

  small: first pass, 8 forwards, lcm, simple schedule (linspace 1..0, shift 12 video / 3 audio), run to the end, at
         896x512 (latent 32x56; x1.5 a side gives 1344x768). The video decode is skipped; the final video latent, the
         audio rows and the decoded sound are saved per seed. After the three seeds: seed 6's small pass is decoded
         and exported at its own size (the coordinator's 23:15 PST update), errors recorded, never raised.
  full:  second pass at 1344x768 from <seed>-up.safetensors (the host's learned upscale of the small latent): fresh
         noise at the first sigma, x = (1 - s) up + s noise (ComfyUI KSAMPLER.sample / CONST.noise_scaling; the
         audio the same from the first pass's audio rows at the audio sigma), then 3 forwards, lcm, sigmas 0.813,
         0.618, 0.347, 0 (the workflow's linear_quadratic 3 steps at denoise 0.3; the audio's by the shift map).
         The sound decoded is the first pass's (its saved rows); the second pass's audio is dropped, as the workflow
         does. Exported in the pipeline's own preset (x264 ultrafast crf 20).

One process, one model load of the file sulphur serves (v1/v1t.safetensors), warmup=False, yuv420, the bucketed
path on the five-rung ladder; H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0 set after the load; the audio decoded
untraced. The lcm step is task 1030's guarded edit in the tree copy (x0 = x + sigma v, then x = (1 - sigma_next) x0
+ sigma_next fresh noise, its generator seeded seed + 1 as ComfyUI's default_noise_sampler). Untimed warm-up clips
of the same arm first (one in small; two in full, so the first two decodes of the process are dropped). A file on
disk is skipped, so a rerun resumes.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from safetensors.torch import load_file, save_file

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import EROS_MAX_V1_TURBO, MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1037_ROOT"])
DEADLINE = float(os.environ["T1037_DEADLINE"])
LABEL = os.environ["T1037_LABEL"]  # small | full
CASES = json.loads(Path(os.environ["T1037_CASES"]).read_text())
JOB = os.environ.get("T1037_JOB", "")
SEEDS = ("s6", "s15", "s7")
FRAMES, T = 243, 72
SIZE = {"small": (512, 896), "full": (768, 1344)}  # pixels (height, width); latent = / 16
FORWARDS = {"small": 8, "full": 3}
WARMUPS = {"small": 1, "full": 2}
FORWARD_S = {"small": 0.75, "full": 1.95}  # a forward before this label's jobs have measured one
LADDER = (21760, 33536, 48896, 76800, 120320)
DENSE = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "device (dispatch)", "blend  ", "canvas ")


def card_tail(steps=3, denoise=0.3, threshold_noise=0.025):
    """ComfyUI BasicScheduler("linear_quadratic", 3, denoise 0.3): the last 3 steps of linear_quadratic_schedule
    over int(3 / 0.3) = 10 steps (comfy/samplers.py, KSampler.set_steps and linear_quadratic_schedule)."""
    total = int(steps / denoise)
    linear_steps = total // 2
    linear = [i * threshold_noise / linear_steps for i in range(linear_steps)]
    diff = linear_steps - threshold_noise * total
    quadratic_steps = total - linear_steps
    coef = diff / (linear_steps * quadratic_steps**2)
    linear_coef = threshold_noise / linear_steps - 2 * diff / quadratic_steps**2
    const = coef * linear_steps**2
    quadratic = [coef * i**2 + linear_coef * i + const for i in range(linear_steps, total)]
    return [1.0 - x for x in linear + quadratic + [1.0]][-(steps + 1) :]


def audio_sigma(s):
    """The audio sigma beside a video sigma (comfy_extras/nodes_minimax_h3.py, MiniMaxH3SigmaShift /
    time_shift_sigma): undo the video shift, apply the audio shift."""
    base = s / (VIDEO_SHIFT - (VIDEO_SHIFT - 1.0) * s)
    return AUDIO_SHIFT * base / (1.0 + (AUDIO_SHIFT - 1.0) * base)


TAIL = card_tail()
AUDIO_TAIL = [audio_sigma(s) for s in TAIL]


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL)
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _forward_s():
    """Longest steady forward seen so far in this label's jobs (progress.jsonl is written step by step)."""
    best = 0.0
    p = ROOT / "progress.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("label") == LABEL and rec.get("step", 0) > 1:
                best = max(best, float(rec.get("step_s", 0.0)))
    return best


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:5]:
        k, v = line.split(":")
        mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {"load1": round(os.getloadavg()[0], 1), "mem_free_gb": mem.get("MemFree"), "mem_avail_gb": mem.get("MemAvailable")}


def _sha(t):
    return hashlib.sha256(t.detach().to(torch.float32).contiguous().numpy().tobytes()).hexdigest()[:16]


def _stats(t):
    t = t.detach().to(torch.float32)
    return {"mean": round(float(t.mean()), 4), "std": round(float(t.std()), 4), "sha256_16": _sha(t)}


def _save(path, tensors):
    tmp = Path(str(path) + ".tmp")
    save_file({k: v.detach().to(torch.float32).contiguous() for k, v in tensors.items()}, str(tmp))
    os.replace(tmp, path)


def _kept(key):
    """The file that marks a seed's clip of this label as done."""
    return ROOT / (f"{key}-small.safetensors" if LABEL == "small" else f"{key}-real.mp4")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1037(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    assert LABEL in SIZE, LABEL
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_"))]:
        del os.environ[k]
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}
    height, width = SIZE[LABEL]
    forwards = FORWARDS[LABEL]

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    assert pipeline._lowres_weights() == EROS_MAX_V1_TURBO, pipeline._lowres_weights()
    os.environ.update(DENSE)
    assert pipeline.lowres_default_requests() == [] and pipeline._requested_sol_schedule() is None
    assert pipeline._pdd is None, "a PDD schedule would replace the simple one"
    assert float(pipeline.video_shift) == VIDEO_SHIFT and float(pipeline.audio_shift) == AUDIO_SHIFT
    ratio, patch, channels = pipeline.vae_config.spatial_compression_ratio, pipeline.patch_size, pipeline.vae_config.latent_channels
    lat = {k: (v[0] // ratio, v[1] // ratio) for k, v in SIZE.items()}
    assert lat == {"small": (32, 56), "full": (48, 84)}, lat
    # the audio decode untraced for every clip, the flags of the standard job's own first clip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    _append("setup.jsonl", {
        "kind": "load", "load_s": round(time.perf_counter() - t0, 3), "weights": pipeline._lowres_weights(),
        "transformer_file": str(pipeline.transformer_file), "trace_denoise": pipeline.trace_denoise,
        "trace_audio_preset": trace_audio, "ladder": list(pipeline.bucket_ladder), "switches": switches,
        "dense": DENSE, "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift,
        "size": [height, width], "latent": list(lat[LABEL]), "forwards": forwards, "patch": list(patch),
        "tail": [round(x, 5) for x in TAIL], "audio_tail": [round(x, 5) for x in AUDIO_TAIL],
    })
    logger.info(f"t1037 {LABEL} loaded in {time.perf_counter() - t0:.1f} s")

    req, plan, cap = {}, {}, {}
    build0, draw0 = pipeline._build_schedulers, pm.draw_request_latents
    dec_v0, dec_a0 = pipeline._decode_video, pipeline._decode_audio
    if LABEL == "small":
        # an explicit canvas is snapped to its aspect's served size (896x512 would become 1344x768)
        pipeline._resolve_explicit_canvas = lambda h, w: (h, w)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        if plan.get("tail"):
            scheduler.set_timesteps(sigmas=TAIL)
            audio_scheduler.set_timesteps(sigmas=AUDIO_TAIL)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        cond, v, a = draw0(generator, **kw)
        req["noise_sha256"] = {"video": _sha(v), "audio": _sha(a)}
        req["noise_shape"] = {"video": list(v.shape), "audio": list(a.shape)}
        if plan.get("start") is not None:
            up_rows, audio_rows = plan["start"]
            assert up_rows.shape == v.shape, (up_rows.shape, v.shape)
            assert audio_rows.shape == a.shape, (audio_rows.shape, a.shape)
            sv, sa = float(TAIL[0]), float(AUDIO_TAIL[0])
            v = ((1.0 - sv) * up_rows.to(torch.float32) + sv * v.to(torch.float32)).to(v.dtype)
            a = ((1.0 - sa) * audio_rows.to(torch.float32) + sa * a.to(torch.float32)).to(a.dtype)
            req["start"] = {"video_sigma": round(sv, 5), "audio_sigma": round(sa, 5), "video": _stats(v), "audio": _stats(a)}
        return cond, v, a

    def dec_v(vae, rows, t, h, w, ncond, on_frames=None):
        cap["video_rows"] = rows[ncond:].detach().to(torch.float32).clone()
        cap["thw"] = [int(t), int(h), int(w)]
        if plan.get("skip_video_decode"):
            return np.zeros((FRAMES, 2, 2), np.uint8)  # the small pass is not decoded inside its request
        return dec_v0(vae, rows, t, h, w, ncond, on_frames=on_frames)

    def dec_a(decoder, rows, n, ncond=0):
        cap["audio_rows"] = rows[ncond:].detach().to(torch.float32).clone()
        cap["audio_n"] = int(n)
        if plan.get("audio_rows") is not None:  # the first pass's sound kept
            return dec_a0(decoder, plan["audio_rows"].to(rows.dtype), n, 0)
        return dec_a0(decoder, rows, n, ncond)

    pipeline._build_schedulers, pm.draw_request_latents = build, draw
    pipeline._decode_video, pipeline._decode_audio = dec_v, dec_a

    def fits(name, first):
        per = _forward_s() or FORWARD_S[LABEL]
        need = 12.0 + forwards * per * 1.04 + (45.0 if first else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                logger.warning(f"t1037 {stopped[0]}")
            return False
        return True

    def render(name, key, keep=True):
        case = CASES[key]
        marks, steps, lines = {}, [], []
        plan.clear()
        cap.pop("video_rows", None), cap.pop("audio_rows", None)
        extra = {}
        if LABEL == "small":
            plan.update(skip_video_decode=True)
        else:  # files read before the clock starts
            up = load_file(str(ROOT / f"{key}-up.safetensors"))["latent"].to(torch.float32)
            assert tuple(up.shape) == (1, channels, T, *lat["full"]), up.shape
            first = load_file(str(ROOT / f"{key}-small.safetensors"))
            plan.update(tail=True, start=(patchify_video_latents(up, patch), first["audio_rows"]), audio_rows=first["audio_rows"])
            extra["up"] = _stats(up)
            extra["small"] = _stats(first["latent"])

        def on_event(event):
            now = time.perf_counter()
            kind = type(event).__name__
            if kind == "DenoiseStep":
                last = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        pipeline._t1030_sampler = "lcm"
        req.clear()
        pipeline._t1030_gen = torch.Generator().manual_seed(case["seed"] + 1)
        host = _host()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(case["video_prompt"], seed=case["seed"], on_event=on_event, num_inference_steps=forwards + 1,
                           num_frames=FRAMES, height=height, width=width)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            pipeline._t1030_sampler = None
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        rec = {
            "name": name, "case": key, "seed": case["seed"], "pass": LABEL, "size": [height, width],
            "forwards": forwards, "sampler": "lcm (host, ComfyUI sample_lcm)", "math": "served",
            "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, **req, **extra,
            "num_inference_steps": forwards + 1, "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "thw": cap.get("thw"), "host": host, "log": lines[:40],
        }
        if not keep:
            rec["warm_up"] = True
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        else:
            cap["fps"], cap["sampling_rate"] = float(out.fps), int(out.sampling_rate)
            latent = unpatchify_video_tokens(cap["video_rows"], T, *lat[LABEL], channels, patch)
            rec.update(latent=_stats(latent), audio_rows=_stats(cap["audio_rows"]), fps=cap["fps"], sampling_rate=cap["sampling_rate"])
            wave = torch.as_tensor(out.audio[0]).float().cpu()
            if keep and LABEL == "small":
                np.save(ROOT / f"{key}-small.audio.npy", wave.numpy())
                _save(ROOT / f"{key}-small.safetensors", {"latent": latent, "rows": cap["video_rows"], "audio_rows": cap["audio_rows"]})
            elif keep:
                t = time.perf_counter()
                export_video_audio_yuv(out.video, str(ROOT / f"{key}-real.tmp.mp4"), fps=out.fps,
                                       audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
                rec["export_s"] = round(time.perf_counter() - t, 3)
                first_wave = torch.from_numpy(np.load(ROOT / f"{key}-small.audio.npy"))
                same = first_wave.shape == wave.shape
                rec["audio_kept"] = {"same_shape": bool(same), "max_abs_diff_vs_first_pass": round(float((first_wave - wave).abs().max()), 6) if same else None,
                                     "second_pass_audio_rows_dropped": _stats(cap["audio_rows"])}
                _save(ROOT / f"{key}-full.safetensors", {"latent": latent})
                os.replace(ROOT / f"{key}-real.tmp.mp4", ROOT / f"{key}-real.mp4")  # the mp4 marks the clip as kept
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1037 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    def small_clip(key="s6"):
        """Seed 6's finished small pass decoded and exported at its own size; one try over all jobs."""
        mp4, mark = ROOT / f"{key}-small.mp4", ROOT / f"{key}-small.decode-tried"
        src = ROOT / f"{key}-small.safetensors"
        if mp4.exists() or mark.exists() or not src.exists():
            return
        if DEADLINE - time.time() < 90:
            logger.warning(f"t1037 small clip of {key} skipped: {DEADLINE - time.time():.0f} s left")
            return
        mark.write_text(f"job {JOB} {time.strftime('%F %T %Z')}\n")
        rec = {"name": f"{key}-small-clip", "case": key, "size": list(SIZE["small"])}
        try:
            rows = load_file(str(src))["rows"]
            wave = torch.from_numpy(np.load(ROOT / f"{key}-small.audio.npy"))
            pipeline._vae.reserve_decode_output(T, *lat["small"])
            t = time.perf_counter()
            yuv = dec_v0(pipeline._vae, rows, T, *lat["small"], 0)
            rec["decode_s"] = round(time.perf_counter() - t, 3)
            export_video_audio_yuv(yuv, str(ROOT / f"{key}-small.tmp.mp4"), fps=cap.get("fps", float(pm.MINIMAX_H3_FPS)),
                                   audio=Audio(waveform=wave, sampling_rate=int(pipeline.audio_sampling_rate)))
            frames = np.asarray(yuv.result() if hasattr(yuv, "result") else yuv)
            np.save(ROOT / f"{key}-small.yuv.npy", frames)
            rec.update(shape=list(frames.shape), total_s=round(time.perf_counter() - t, 3))
            os.replace(ROOT / f"{key}-small.tmp.mp4", mp4)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:800]
        _append("results.jsonl", rec)
        logger.info(f"t1037 {json.dumps(rec)}")

    todo = [k for k in SEEDS if not _kept(k).exists()]
    try:
        if todo:
            for i in range(WARMUPS[LABEL]):
                if not fits("the warm-up clip", i == 0):
                    break
                error = render(f"warm{i}_{LABEL}_j{JOB or int(time.time())}", "s6", keep=False)
                if error is not None:
                    raise error
            for key in todo:
                if stopped or not fits(f"{key}-{LABEL}", False):
                    break
                error = render(f"{key}-{LABEL}", key)
                if error is not None:
                    raise error
        if not stopped and all(_kept(k).exists() for k in SEEDS):
            (ROOT / f"done-{LABEL}").write_text(time.strftime("%F %T %Z") + "\n")
            small_clip()
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1037 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / f"stopped-{LABEL}").write_text(stopped[0] + "\n")
