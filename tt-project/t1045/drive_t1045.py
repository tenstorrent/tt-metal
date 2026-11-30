# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1045 device job (from t1037's drive_t1037.py): a refine pass at the SAME resolution after the single pass, on
10Eros-Max v1.0 Turbo, 10 s (243 frames) with sound, 1344x768, text to video, three cases (cases.json: old cases 4
and 1 at seed 42 in the chat agent's slow-camera wording s4, and the alley prompt at seed 6). Copied into the job's
own tree copy for one broker job, removed after; never committed to a code branch.

  control <case>-<n>f-<sampler>:  the plain single pass of n = 8 or 6 forwards as served (simple schedule, shift 12
         video / 3 audio), decoded and exported; its final video rows, audio rows and sound are saved.
  arm     <case>-<n>p3-<sampler>: the control's final rows re-noised with fresh noise to the first sigma of the card
         workflow's refine pass, x = (1 - s) rows + s noise (ComfyUI CONST.noise_scaling; the audio rows the same
         at the audio sigma), then 3 forwards at the same 1344x768 on sigmas 0.813, 0.618, 0.347, 0 (the workflow's
         linear_quadratic 3 steps at denoise 0.3; the audio's by the shift map). No upscaler. The fresh noise is
         the pipeline's own draw at the case's refine seed (cases.json: refine_seed), the same for the Euler and
         the LCM arm of a case. The sound decoded is the control's (its saved rows); the refine pass's audio is
         dropped, as the workflow does.
  sampler euler: the served step on the device, in both passes. lcm: task 1030's guarded edit in the tree copy, in
         both passes (x0 = x + sigma v, then x = (1 - sigma_next) x0 + sigma_next fresh noise, none on the last
         step; its generator seeded request seed + 1 as ComfyUI's default_noise_sampler).

Order, so that step schedules change as rarely as possible (the adaLN tables hold 128 rows, 9 a step): two untimed
warm-up clips on the refine schedule (Euler, LCM: the first two decodes of the process are dropped), the six
8-forward controls, their six refines, the six 6-forward controls, their six refines. One process, one model load of
the file sulphur serves (v1/v1t.safetensors), warmup=False, yuv420, the bucketed path on the five-rung ladder; the
switches of T1045_SWITCHES set after the load (dense: H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0); the audio decoded
untraced. Exported in the pipeline's own preset (x264 ultrafast crf 20). A clip on disk is skipped: a rerun resumes.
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
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import EROS_MAX_V1_TURBO, MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1045_ROOT"])
DEADLINE = float(os.environ["T1045_DEADLINE"])
LABEL = os.environ["T1045_LABEL"]  # dense | served
CASES = json.loads(Path(os.environ["T1045_CASES"]).read_text())
JOB = os.environ.get("T1045_JOB", "")
DENSE = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}
SWITCHES = json.loads(os.environ.get("T1045_SWITCHES") or json.dumps(DENSE))
SFX = "" if LABEL == "dense" else "-srv"
FRAMES, T = 243, 72
HEIGHT, WIDTH = 768, 1344
REFINE = 3
FORWARD_S = 1.95  # a forward before this task's jobs have measured one
LADDER = (21760, 33536, 48896, 76800, 120320)
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "device (dispatch)", "blend  ", "canvas ")


def units():
    """(kind, case, first-pass forwards, sampler) in run order."""
    if LABEL == "served":  # the cross-check: one control and its 8+3 arm with serving's switches
        return [("control", "c4", 8, "euler"), ("arm", "c4", 8, "euler")]
    out = []
    for n in (8, 6):
        for kind in ("control", "arm"):
            out += [(kind, case, n, s) for case in ("c4", "c1", "alley") for s in ("euler", "lcm")]
    return out


def unit_name(kind, case, n, sampler):
    return f"{case}-{n}{'f' if kind == 'control' else 'p3'}-{sampler}{SFX}"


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


TAIL = card_tail(REFINE)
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
    """Longest steady forward seen so far in this task's jobs (progress.jsonl is written step by step)."""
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
    return min(best, 3.0)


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


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1045(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    assert LABEL in ("dense", "served"), LABEL
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_"))]:
        del os.environ[k]
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}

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
    os.environ.update(SWITCHES)
    if LABEL == "dense":
        assert pipeline.lowres_default_requests() == [] and pipeline._requested_sol_schedule() is None
    assert pipeline._pdd is None, "a PDD schedule would replace the simple one"
    assert float(pipeline.video_shift) == VIDEO_SHIFT and float(pipeline.audio_shift) == AUDIO_SHIFT
    ratio, patch = pipeline.vae_config.spatial_compression_ratio, pipeline.patch_size
    lat = (HEIGHT // ratio, WIDTH // ratio)
    assert lat == (48, 84), lat
    # the audio decode untraced for every clip, the flags of the standard job's own first clip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    _append("setup.jsonl", {
        "kind": "load", "load_s": round(time.perf_counter() - t0, 3), "weights": pipeline._lowres_weights(),
        "transformer_file": str(pipeline.transformer_file), "trace_denoise": pipeline.trace_denoise,
        "trace_audio_preset": trace_audio, "ladder": list(pipeline.bucket_ladder), "switches": switches,
        "set_after_load": SWITCHES, "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift,
        "size": [HEIGHT, WIDTH], "latent": list(lat), "patch": list(patch),
        "tail": [round(x, 5) for x in TAIL], "audio_tail": [round(x, 5) for x in AUDIO_TAIL],
    })
    logger.info(f"t1045 {LABEL} loaded in {time.perf_counter() - t0:.1f} s")

    req, plan, cap = {}, {}, {}
    build0, draw0 = pipeline._build_schedulers, pm.draw_request_latents
    dec_v0, dec_a0 = pipeline._decode_video, pipeline._decode_audio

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
            t = time.perf_counter()
            rows, audio_rows = plan["start"]
            assert rows.numel() == v.numel(), (rows.shape, v.shape)
            assert audio_rows.numel() == a.numel(), (audio_rows.shape, a.shape)
            sv, sa = float(TAIL[0]), float(AUDIO_TAIL[0])
            v = ((1.0 - sv) * rows.to(torch.float32).reshape(v.shape) + sv * v.to(torch.float32)).to(v.dtype)
            a = ((1.0 - sa) * audio_rows.to(torch.float32).reshape(a.shape) + sa * a.to(torch.float32)).to(a.dtype)
            req["start"] = {"video_sigma": round(sv, 5), "audio_sigma": round(sa, 5), "video": _stats(v), "audio": _stats(a)}
            req["renoise_s"] = round(time.perf_counter() - t, 4)
        return cond, v, a

    def dec_v(vae, rows, t, h, w, ncond, on_frames=None):
        cap["video_rows"] = rows[ncond:].detach().to(torch.float32).clone()
        cap["thw"] = [int(t), int(h), int(w)]
        return dec_v0(vae, rows, t, h, w, ncond, on_frames=on_frames)

    def dec_a(decoder, rows, n, ncond=0):
        cap["audio_rows"] = rows[ncond:].detach().to(torch.float32).clone()
        cap["audio_n"] = int(n)
        if plan.get("audio_rows") is not None:  # the first pass's sound kept
            return dec_a0(decoder, plan["audio_rows"].to(rows.dtype).reshape(-1, rows.shape[-1]), n, 0)
        return dec_a0(decoder, rows, n, ncond)

    pipeline._build_schedulers, pm.draw_request_latents = build, draw
    pipeline._decode_video, pipeline._decode_audio = dec_v, dec_a

    def fits(name, forwards, first=False):
        per = _forward_s() or FORWARD_S
        need = 12.0 + forwards * per * 1.04 + (45.0 if first else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                logger.warning(f"t1045 {stopped[0]}")
            return False
        return True

    def render(name, kind, key, n, sampler, keep=True):
        """kind: control | arm | warm (the refine schedule from pure noise, untimed)."""
        case = CASES[key]
        marks, steps, lines = {}, [], []
        plan.clear()
        cap.pop("video_rows", None), cap.pop("audio_rows", None)
        extra = {}
        first_name = unit_name("control", key, n, sampler)
        if kind == "arm":  # files read before the clock starts
            first = load_file(str(ROOT / f"{first_name}.safetensors"))
            plan.update(tail=True, start=(first["rows"], first["audio_rows"]), audio_rows=first["audio_rows"])
            extra["first_pass"] = {"name": first_name, "rows": _stats(first["rows"]), "audio_rows": _stats(first["audio_rows"])}
        elif kind == "warm":
            plan.update(tail=True)
        forwards = n if kind == "control" else REFINE
        seed = case["refine_seed"] if kind == "arm" else case["seed"]

        def on_event(event):
            now = time.perf_counter()
            ev = type(event).__name__
            if ev == "DenoiseStep":
                last = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last, 3)})
            elif ev in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        pipeline._t1030_sampler = "lcm" if sampler == "lcm" else None
        req.clear()
        pipeline._t1030_gen = torch.Generator().manual_seed(seed + 1)
        host = _host()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(case["video_prompt"], seed=seed, on_event=on_event, num_inference_steps=forwards + 1,
                           num_frames=FRAMES, height=HEIGHT, width=WIDTH)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            pipeline._t1030_sampler = None
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        rec = {
            "name": name, "kind": kind, "case": key, "first_pass_seed": case["seed"], "request_seed": seed,
            "first_pass_forwards": n, "forwards": forwards, "size": [HEIGHT, WIDTH],
            "sampler": "lcm (host, ComfyUI sample_lcm, noise generator seeded request seed + 1)" if sampler == "lcm" else "euler (served, on the device)",
            "math": "served", "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, **req, **extra,
            "num_inference_steps": forwards + 1, "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
            "sections_s": {k: round(sum(m[1::2]) - sum(m[0::2]), 3) for k, m in marks.items() if len(m) % 2 == 0},
            "thw": cap.get("thw"), "host": host, "log": lines[:40],
        }
        if not keep:
            rec["warm_up"] = True
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        else:
            rec.update(rows=_stats(cap["video_rows"]), audio_rows=_stats(cap["audio_rows"]), fps=float(out.fps),
                       sampling_rate=int(out.sampling_rate))
            wave = torch.as_tensor(out.audio[0]).float().cpu()
            if keep:
                if kind == "control":
                    np.save(ROOT / f"{name}.audio.npy", wave.numpy())
                    _save(ROOT / f"{name}.safetensors", {"rows": cap["video_rows"], "audio_rows": cap["audio_rows"]})
                else:
                    first_wave = torch.from_numpy(np.load(ROOT / f"{first_name}.audio.npy"))
                    same = first_wave.shape == wave.shape
                    rec["audio_kept"] = {"same_shape": bool(same), "max_abs_diff_vs_first_pass": round(float((first_wave - wave).abs().max()), 6) if same else None,
                                         "refine_audio_rows_dropped": _stats(cap["audio_rows"])}
                    _save(ROOT / f"{name}.safetensors", {"rows": cap["video_rows"]})
                t = time.perf_counter()
                export_video_audio_yuv(out.video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps,
                                       audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
                rec["export_s"] = round(time.perf_counter() - t, 3)
                os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1045 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    todo = [(u, unit_name(*u)) for u in units() if not (ROOT / f"{unit_name(*u)}.mp4").exists()]
    try:
        if todo:
            for i, sampler in enumerate(("euler", "lcm")):
                if not fits("the warm-up clip", REFINE, i == 0):
                    break
                error = render(f"warm{i}_{sampler}_j{JOB or int(time.time())}", "warm", "c4", 8, sampler, keep=False)
                if error is not None:
                    raise error
            for (kind, key, n, sampler), name in todo:
                if stopped or not fits(name, n if kind == "control" else REFINE):
                    break
                if kind == "arm" and not (ROOT / f"{unit_name('control', key, n, sampler)}.mp4").exists():
                    continue  # its control did not finish: the next job renders both
                error = render(name, kind, key, n, sampler)
                if error is not None:
                    raise error
        if not stopped and all((ROOT / f"{unit_name(*u)}.mp4").exists() for u in units()):
            (ROOT / f"done-{LABEL}").write_text(time.strftime("%F %T %Z") + "\n")
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1045 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / f"stopped-{LABEL}").write_text(stopped[0] + "\n")
