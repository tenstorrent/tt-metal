# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1062 device job (from task 1048's drive_lr1048.py, its row 4 part): the recipe-audit arms. 10Eros-Max v1.0 Turbo,
exact math (the five exactness switches, set by run1062.sh before the load), text jobs, 10 s (243 frames) with sound,
1344x768, 8 forwards, every step dense (H3_SOL_DENSE_JOB=1 per request), no refine, MINIMAX_H3_LOWRES_STEPS=0, the
hedgehog (case 4) at seeds 42 and 43. One process, one model load, warmup=False, yuv420, the bucketed path.

Arms (one difference each against the control; the pipeline file is not touched, the driver wraps two functions):
  ropefile  the RoPE tables from the 16 rope.inv_freq values stored in the model file (what ComfyUI loads,
            comfy/ldm/minimax/model.py rope_freqs) in place of the fp32 formula our converter keeps
            (convert_comfy_minimax_h3.py drops the key; packing.build_rope_tables computes 1 / theta^(i/16))
  ctl       the control: formula RoPE, Euler, our sigma list (= ComfyUI's simple list at 8 forwards)
  hfsig     the control under HyperFlow's sigma list: the raw 9-point grid in the HyperFlow file's metadata under
            shift 12 (video) and 3 (audio), as hyperflow_minimax_h3.modality_sigmas makes it
The RoPE tables are rebuilt before every request (the bucket state's shape key is cleared), so each arm's
frequencies are the ones its record names; the record carries the largest table difference to the formula.

Every kept clip leaves its decoded yuv420p frames raw in frames/<clip>.yuv (before any encode) and the pipeline's own
export as <clip>.mp4 (the sound; the mp4 marks the clip as kept, so a rerun resumes). The start noise of seeds 42 and
43 is saved in noise/ (fp32 .npy), its sha256 in results.jsonl. One untimed warm-up clip before the first clip in a
process (seed 1, case 4, not kept). Copied into the job's tree copy for one broker job, removed after; never on a
code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import struct
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.hyperflow_minimax_h3 import validate_sigmas
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.scheduler import shift_sigmas
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1062_ROOT"])
DEADLINE = float(os.environ["T1062_DEADLINE"])
LABEL = os.environ["T1062_LABEL"]
CASES = json.loads(Path(os.environ["T1062_CASES"]).read_text())
JOB = os.environ.get("T1062_JOB", "")
LADDER = (21760, 33536, 48896, 76800, 120320)
FILE, PART = LABEL.split("-")
assert PART == "ra", PART
WEIGHTS = {"turbo": policy.EROS_MAX_V1_TURBO, "mystic": policy.EROS_MAX_V1_TURBO_MYSTIC_025}[FILE]
MATH = "exact"
EXACT = {
    "MINIMAX_H3_AGMM_MODE": "accurate",
    "MINIMAX_H3_QKV_MM_FIDELITY": "hifi4",
    "MINIMAX_H3_FF_UP_MM_FIDELITY": "hifi4",
    "MINIMAX_H3_SDPA_MM_FIDELITY": "hifi4",
    "H3_VAE_DECODER_MM_FIDELITY": "HiFi4",
}
SIZES = {"896x512": (896, 512), "1024x576": (1024, 576), "1056x608": (1056, 608), "1344x768": (1344, 768)}
# a dense forward before this label's jobs have measured one at the size (896x512: 0.58 s in t1033)
FORWARD_S = {"896x512": 0.7, "1024x576": 1.1, "1056x608": 1.15, "1344x768": 1.95 if MATH == "served" else 3.6}
TAIL_S = {"896x512": 7.0, "1024x576": 8.0, "1056x608": 8.0, "1344x768": 12.0}  # text encode, decode, frames, export
FIVE = (("4", 42), ("1", 42), ("a", 6), ("4", 43), ("1", 43))


def _block(size, forwards, cases=FIVE):
    return [(size, forwards, c, s) for c, s in cases]


ARMS = {
    "ropefile": {"sampler": "euler", "rope": "file", "sigmas": "own"},
    "ctl": {"sampler": "euler", "rope": "formula", "sigmas": "own"},
    "hfsig": {"sampler": "euler", "rope": "formula", "sigmas": "hyperflow"},
}
CLIPS = [("1344x768", 8, "4", seed, arm) for arm in ARMS for seed in (42, 43)]


def _header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def _inv_freq_file(path):
    """The model file's rope.inv_freq (BF16 in the file), as fp32: the values ComfyUI loads into its buffer."""
    head, base = _header(path)
    entry = head["rope.inv_freq"]
    assert entry["dtype"] == "BF16" and entry["shape"] == [16], entry
    with open(path, "rb") as f:
        f.seek(base + entry["data_offsets"][0])
        raw = f.read(entry["data_offsets"][1] - entry["data_offsets"][0])
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return torch.from_numpy(bits.view(np.float32).copy())


def _rope_tables(position_ids, inv_freq):
    """packing.build_rope_tables op for op, with the frequencies given (checked against it at every call)."""
    position_ids = position_ids.to(torch.float32)
    freqs = position_ids.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    freqs_t, freqs_h, freqs_w = freqs.unbind(dim=1)
    freqs = torch.cat((freqs_t, freqs_h, freqs_w), dim=-1)
    freqs = torch.cat((freqs, freqs), dim=-1)
    return freqs.cos(), freqs.sin()


INV_FILE = _inv_freq_file(os.environ["H3_TRANSFORMER_FILE"])
_HF_RAW = json.loads(_header(os.environ["T1062_HF_FILE"])[0]["__metadata__"]["hyperflow_sigmas"])
assert len(_HF_RAW) == 9, _HF_RAW
HF_SIGMAS = {
    "video": [float(x) for x in shift_sigmas(validate_sigmas(_HF_RAW), 12.0)],
    "audio": [float(x) for x in shift_sigmas(validate_sigmas(_HF_RAW), 3.0)],
}
KEEP = (
    "packed sequence",
    "adaLN tables",
    "program cache misses",
    "denoise breakdown",
    "VAE decode profile",
    "device (dispatch)",
    "blend  ",
    "sampler: lcm",
    "low-res",
    "attention: ",
    "trace",
)


def name_of(size, forwards, case, seed, arm="ctl"):
    return f"{FILE}-exact-{forwards}f-{size}-dense-{arm}-c{case}-s{seed}"


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL)
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _forward_s(size):
    """Longest steady forward of a kept clip at this size seen so far in this label's jobs, at most twice the first
    guess: one stalled step must not end every later job early."""
    best = 0.0
    p = ROOT / "progress.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("size") == size and rec.get("step", 0) > 1 and not str(rec.get("name", "")).startswith("warm_"):
                best = max(best, float(rec.get("step_s", 0.0)))
    return min(best, 2 * FORWARD_S[size])


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:5]:
        k, v = line.split(":")
        mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {
        "load1": round(os.getloadavg()[0], 1),
        "mem_free_gb": mem.get("MemFree"),
        "mem_avail_gb": mem.get("MemAvailable"),
    }


def _settled(clip):
    name = name_of(*clip)
    return (
        (ROOT / f"{name}.mp4").exists()
        or (ROOT / f"failed-{name}.txt").exists()
        or (ROOT / f"size_stopped-{clip[0]}.txt").exists()
    )


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1062(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "frames").mkdir(exist_ok=True)
    (ROOT / "noise").mkdir(exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_")) or k == policy.SAMPLER_ENV]:
        del os.environ[k]
    os.environ[pm.LOWRES_STEPS_ENV] = "0"
    math_env = {k: os.environ.get(k) for k in EXACT}
    assert math_env == (EXACT if MATH == "exact" else dict.fromkeys(EXACT)), math_env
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
    assert pipeline._lowres_weights() == WEIGHTS, pipeline._lowres_weights()
    # The tree snaps an explicit height and width to the 768-short-edge canvas of their aspect ratio
    # (_resolve_explicit_canvas): job 703 rendered 1344x768 under every size name. The low-resolution row needs the
    # canvas as asked, so the snap is switched off on this pipeline object only (the pipeline file is not touched),
    # and every clip's video rows and frame size are checked against the size it is named by.
    pipeline._resolve_explicit_canvas = lambda height, width: (int(height), int(width))
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0), (pipeline.video_shift, pipeline.audio_shift)
    requested = pipeline._requested_sol_schedule()
    assert requested is not None, "the tree default for this pipeline is dense: the dense proof assumes Sol attention"
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    try:
        step_cache_serves = bool(pipeline._step_cache_serves())
    except Exception as e:  # recorded, never a reason to lose the job
        step_cache_serves = f"{type(e).__name__}: {e}"[:200]
    _append(
        "setup.jsonl",
        {
            "kind": "load",
            "rope_inv_freq_file": [float(x) for x in INV_FILE],
            "hf_sigmas": HF_SIGMAS,
            "arms": ARMS,
            "load_s": round(time.perf_counter() - t0, 3),
            "weights": pipeline._lowres_weights(),
            "transformer_file": str(pipeline.transformer_file),
            "trace_denoise": pipeline.trace_denoise,
            "trace_audio_preset": trace_audio,
            "ladder": list(pipeline.bucket_ladder),
            "switches": switches,
            "math": MATH,
            "requested_sol": str(requested),
            "sol_preset": pipeline._sol_preset(),
            "lowres_default_requests": [str(r) for r in pipeline.lowres_default_requests()],
            "step_cache_env": os.environ.get("MINIMAX_H3_STEP_CACHE"),
            "step_cache_serves": step_cache_serves,
            "video_shift": pipeline.video_shift,
            "audio_shift": pipeline.audio_shift,
            "clips": [name_of(*c) for c in CLIPS],
        },
    )
    logger.info(f"t1062 loaded in {time.perf_counter() - t0:.1f} s")

    # path proof for every request (driver side: the pipeline file is not touched)
    req, cur = {}, {}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        if cur["sigmas"] == "hyperflow":
            assert num_inference_steps == 9, num_inference_steps
            scheduler.set_timesteps(sigmas=HF_SIGMAS["video"])
            audio_scheduler.set_timesteps(sigmas=HF_SIGMAS["audio"])
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req["noise_sha256"] = {
            "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
            "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16],
        }
        req["noise_shape"] = list(out[1].shape)
        for part, rows in (("video", out[1]), ("audio", out[2])):
            path = ROOT / "noise" / f"s{cur['seed']}-{part}.npy"
            if cur["seed"] in (42, 43) and not path.exists():
                np.save(path, rows.float().numpy())
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("dense_step_args", []).append([step, bool(first_stage), bool(kw.get("after_lowres"))])
        return out

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    rope0 = pm.build_rope_tables

    def rope(position_ids, *, rope_freq_dim, rope_theta):
        cos, sin = rope0(position_ids, rope_freq_dim=rope_freq_dim, rope_theta=rope_theta)
        formula = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim)))
        mine = _rope_tables(position_ids, formula)
        assert torch.equal(mine[0], cos) and torch.equal(mine[1], sin), "the driver's RoPE body differs from the tree's"
        req["rope"] = cur["rope"]
        if cur["rope"] == "formula":
            return cos, sin
        assert INV_FILE.numel() == rope_freq_dim, (INV_FILE.numel(), rope_freq_dim)
        out = _rope_tables(position_ids, INV_FILE)
        req["rope_max_abs_diff"] = [round(float((out[0] - cos).abs().max()), 5), round(float((out[1] - sin).abs().max()), 5)]
        return out

    pm.build_rope_tables = rope

    def fits(name, size, forwards, first):
        per = _forward_s(size) or FORWARD_S[size]
        clip = TAIL_S[size] + forwards * per * 1.04
        need = clip + (clip + 60.0 if first else 0.0)  # a size's first clip: its warm-up clip and the trace capture
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1062 {stopped[0]}")
            return False
        return True

    def render(name, size, forwards, case, seed, arm="ctl", keep=True):
        marks, steps, lines = {}, [], []
        width, height = SIZES[size]

        def on_event(event):
            now = time.perf_counter()
            kind = type(event).__name__
            if kind == "DenoiseStep":
                last = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append(
                    "progress.jsonl", {"name": name, "size": size, "step": len(steps), "step_s": round(now - last, 3)}
                )
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO",
        )
        os.environ[policy.SAMPLER_ENV] = ARMS[arm]["sampler"]
        cur.clear()
        cur.update(ARMS[arm], seed=seed)
        # the RoPE tables are rebuilt for every request: the arm picks their frequencies
        for state in (*pipeline._buckets.values(), pipeline._request_state):
            state.shape_key = None
        os.environ[policy.SOL_DENSE_JOB_ENV] = "1"
        req.clear()
        host = _host()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(
                CASES[case]["video_prompt"],
                seed=seed,
                on_event=on_event,
                num_inference_steps=forwards + 1,
                num_frames=243,
                height=height,
                width=width,
            )
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            os.environ.pop(policy.SAMPLER_ENV, None)
            os.environ.pop(policy.SOL_DENSE_JOB_ENV, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        rec = {
            "name": name,
            "file": FILE,
            "math": MATH,
            "sampler": ARMS[arm]["sampler"],
            "arm": arm,
            "arm_def": ARMS[arm],
            "attention": "dense",
            "size": size,
            "case": case,
            "seed": seed,
            "forwards": forwards,
            "math_env": math_env,
            "lowres_steps_env": os.environ.get(pm.LOWRES_STEPS_ENV),
            "sampler_ran": "lcm" if any("sampler: lcm" in line for line in lines) else "euler",
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            "audio_shift": pipeline.audio_shift,
            "video_shift": pipeline.video_shift,
            **req,
            "num_inference_steps": forwards + 1,
            "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "host": host,
            "log": lines[:60],
        }
        if not keep:
            rec["warm_up"] = True
        if error is None and rec["sampler_ran"] != ARMS[arm]["sampler"]:
            error = AssertionError(f"{name}: asked for {ARMS[arm]['sampler']}, the pipeline ran {rec['sampler_ran']}")
        if error is None and req.get("rope") != ARMS[arm]["rope"]:
            error = AssertionError(f"{name}: RoPE tables built as {req.get('rope')}, the arm asks {ARMS[arm]['rope']}")
        if error is None and ARMS[arm]["rope"] == "file" and not max(req.get("rope_max_abs_diff", [0.0])) > 0.0:
            error = AssertionError(f"{name}: the file's frequencies gave the formula's tables")
        want = [round(x, 5) for x in HF_SIGMAS["video"]]
        if error is None and (req.get("video_sigmas") == want) != (ARMS[arm]["sigmas"] == "hyperflow"):
            error = AssertionError(f"{name}: video sigmas {req.get('video_sigmas')} for arm {arm}")
        if error is None and len(steps) != forwards:
            error = AssertionError(f"{name}: {len(steps)} forwards ran, not {forwards}")
        if error is None and req.get("dense_steps", [])[-forwards:] != [True] * forwards:
            error = AssertionError(f"{name}: dense flags {req.get('dense_steps')}")
        rows = 72576 * width * height // (1344 * 768)  # 18 latent frames of (height / 16) x (width / 16)
        if error is None and req.get("noise_shape", [None])[0] != rows:
            error = AssertionError(f"{name}: the pipeline drew {req.get('noise_shape')} video rows, {size} has {rows}")
        if error is None and keep:
            video = out.video
            video = video.result() if hasattr(video, "result") else video
            if tuple(video.shape[1:]) != (height * 3 // 2, width):
                error = AssertionError(f"{name}: frames {tuple(video.shape)}, not {size}")
        if error is None and any("low-res first stage" in line for line in lines):
            error = AssertionError(f"{name}: a low-res stage ran: {[x for x in lines if 'low-res' in x][:2]}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        elif keep:
            t = time.perf_counter()
            video = np.ascontiguousarray(video)  # the decoded frames, raw, before any encode
            video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
            os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
            rec.update(
                frames_shape=list(video.shape),
                frames_dtype=str(video.dtype),
                frames_sha256=hashlib.sha256(video.tobytes()).hexdigest()[:16],
                frames_s=round(time.perf_counter() - t, 3),
            )
            t = time.perf_counter()
            export_video_audio_yuv(
                video,
                str(ROOT / f"{name}.tmp.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec.update(
                sampling_rate=int(out.sampling_rate), fps=float(out.fps), export_s=round(time.perf_counter() - t, 3)
            )
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1062 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    warm, misses = set(), {}
    try:
        for clip in CLIPS:
            if _settled(clip):
                continue
            size, forwards, case, seed, arm = clip
            name = name_of(*clip)
            if not fits(name, size, forwards, size not in warm):
                break
            if size not in warm:
                error = render(f"warm_{size}_j{JOB or int(time.time())}", size, forwards, "4", 1, keep=False)
                if error is not None:
                    (ROOT / f"size_stopped-{size}.txt").write_text(f"warm-up: {type(error).__name__}: {error}"[:800] + "\n")
                    logger.warning(f"t1062 size {size} ends at its warm-up clip: {error}")
                    continue
                warm.add(size)
            error = render(name, *clip)
            if error is None:
                misses[size] = 0
                continue
            (ROOT / f"failed-{name}.txt").write_text(f"{type(error).__name__}: {error}"[:800] + "\n")
            logger.warning(f"t1062 {name} failed: {error}")
            misses[size] = misses.get(size, 0) + 1
            if misses[size] >= 2:
                (ROOT / f"size_stopped-{size}.txt").write_text(f"two failures in a row, last {name}\n")
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1062 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif all(_settled(c) for c in CLIPS):
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
