# Task 1967 box driver (from task 1957's drive1957.py): the 149632-row condition buffer allocated late in a process.
# One process, ErosMax fast (v1t) as served, task ref2va, 10 s 1344x768, 4 forwards, MINIMAX_H3_AUDIO_T_SHARD=1,
# serving's 2048-row ladder, the tree's defaults for the condition buffer (MINIMAX_H3_CONDITION_SHORT_ROWS never set).
# Steps, in this order:
#   w   the job's own inputs with short references [voice, first, last], not timed (warm, as job 022 of task 1957)
#   a   short references on inputs this process has not seen (seeds 42-44; the third is cut when time is short)
#   m   device memory: the tree's own report (models/tt_dit/utils/dram_probe.py) and the allocator's views
#   L   the first long reference: [voice, first, last, seven more 1344x768 pictures] = nine pictures, 9072 condition
#       rows, over the 8192 of the short buffer, so the 149632-row buffer is allocated here. If that form is refused
#       for another reason than memory, a 39-frame 1344x768 video clip as reference takes its place.
#   m   device memory again
#   e   the first `a` request again (same inputs and seed): the byte pair
#   L2  a long reference again on new inputs (the steady long seconds; cut first when time runs out)
#   m   device memory at the end, with the per-chip views where the tree gives them
# Every clip row has the sha of its pictures (sha) and of its sound (audio_sha), and the condition rows it uploaded.
import hashlib
import json
import os
import signal
import socket
import time
import traceback
from glob import glob
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401
from loguru import logger
from PIL import Image, ImageChops

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import dram_probe
from models.tt_dit.utils.test import ring_params

ROOT = Path(os.environ["T1967_ROOT"])
IN = Path(os.environ["T1967_IN"])
VOICE = Path(os.environ.get("T1967_VOICE") or "-")
DEADLINE = float(os.environ.get("T1967_DEADLINE") or 0)
FRAMES, H, W = 243, 768, 1344
FWD = 4

K = "MINIMAX_H3_"
SHORT_KEY = K + "CONDITION_SHORT_ROWS"
BASE = {K + "PROMPT_KEYFRAMES": "1"}  # the key of serving's reference job
# need: seconds that must be left before the step starts; optional steps are cut, the others stop the job
STEPS = [
    dict(letter="w", shift=0, seed=40, need=70),
    dict(letter="w", shift=0, seed=41, need=20),
    dict(letter="a", shift=2, seed=42, need=20),
    dict(letter="a", shift=3, seed=43, need=20),
    dict(letter="a", shift=4, seed=44, need=215, optional=True),
    dict(letter="m", label="before the long reference", need=150),
    dict(letter="L", shift=5, seed=45, need=140),
    dict(letter="m", label="after the long reference", need=15),
    dict(letter="e", shift=2, seed=42, need=20),
    dict(letter="L2", shift=6, seed=46, need=45, optional=True),
    dict(letter="m", label="end", need=12, optional=True, chips=True),
]
DECODES, BUFFER = [], []
KEEP = (
    "low-res first stage",
    "learned latent upscale",
    "refine pass",
    "denoise breakdown",
    "sampler:",
    "adaLN tables",
    "text-only prompt",
    "keyframe",
    "prompt encode",
    "presentation tokens",
    "program cache misses",
    "is ignored",
    "decod",
    "does not run",
    "audio",
    "voice",
    "reference",
    "encode",
    "trace",
    "(dispatch)",
    "blend",
    "VAE decode profile",
    "Out of Memory",
    "DRAM",
)


def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(), **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1967 ROW " + json.dumps(row)[:1500])


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def _host():
    clk = []
    for p in sorted(glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            clk.append(int(Path(p).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
    return {
        "load1": round(os.getloadavg()[0], 2),
        "aiclk": [min(clk), max(clk)] if clk else None,
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


def _left():
    return DEADLINE - time.time() if DEADLINE else 1e9


def _serve_ladder(pipeline):
    # what serving does after its load: 2048-row steps between the tree's buckets (untraced denoise only)
    try:
        ladder, sp = pipeline.bucket_ladder, pipeline.sp_factor
        step = 2048
        if (
            pipeline.bucket_denoise
            and not pipeline.trace_denoise
            and not pipeline.dynamic_length
            and not step % (sp * 32)
        ):
            top = min(131072, ladder[-1])
            pipeline.bucket_ladder = tuple(
                sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step)))
            )
        return list(pipeline.bucket_ladder)
    except AttributeError as exc:
        logger.warning(f"t1967: the tree's ladder is kept ({exc})")
        return None


def _refs(pictures, voice, form):
    """short: [voice, first, last]. pictures: seven more 1344x768 pictures after them (nine pictures, the tree's limit).
    video: a 39-frame 1344x768 clip after them (the first picture panning)."""
    wave, rate = voice
    first, last = pictures
    refs = [
        MiniMaxH3Reference(audio=wave, sample_rate=rate),
        MiniMaxH3Reference(image=first, anchor="first"),
        MiniMaxH3Reference(image=last, anchor="last"),
    ]
    if form == "pictures":
        refs += [
            MiniMaxH3Reference(image=ImageChops.offset(first if k % 2 else last, 96 * k, 48 * k)) for k in range(1, 8)
        ]
    elif form == "video":
        frames = np.stack([np.asarray(ImageChops.offset(first, 8 * t, 0)) for t in range(39)])
        refs.append(MiniMaxH3Reference(video=frames, fps=24.0))
    return refs


def _watch_buffer(pipeline):
    """Which condition buffer a request uploads: [its condition rows, the rows uploaded, its cap's rows]."""
    inner = pipeline._condition_video_buffer

    def watched(num_cond, cap):
        out = inner(num_cond, cap)
        BUFFER[:] = [int(num_cond), int(out[1]), int(cap)]
        return out

    pipeline._condition_video_buffer = watched


def _watch_decode(pipeline):
    """Around the sound decode: its seconds, compiled programs, bound rungs, bytes allocated per bank. Read only."""
    inner = pipeline._decode_audio

    def state():
        mesh = pipeline.mesh_device
        out = [int(mesh.num_program_cache_entries()), len(getattr(pipeline, "_buckets", None) or ())]
        for kind in ("DRAM", "L1"):
            try:
                view = ttnn.get_memory_view(mesh, getattr(ttnn.BufferType, kind))
                out.append(int(view.total_bytes_allocated_per_bank))
            except Exception:  # noqa: BLE001
                out.append(None)
        return out

    def decode(*args, **kwargs):
        before, t = state(), time.perf_counter()
        out = inner(*args, **kwargs)
        spent = round(time.perf_counter() - t, 3)
        DECODES.append({"before": before, "after": state(), "decode_s": spent, "traced": bool(pipeline.trace_audio)})
        return out

    pipeline._decode_audio = decode


def _view(device, kind):
    v = ttnn.get_memory_view(device, getattr(ttnn.BufferType, kind))
    return {
        "banks": int(v.num_banks),
        "bank_bytes": int(v.total_bytes_per_bank),
        "allocated": int(v.total_bytes_allocated_per_bank),
        "free": int(v.total_bytes_free_per_bank),
        "largest_free": int(v.largest_contiguous_bytes_free_per_bank),
    }


def _bound(state_tensor):
    try:
        value = state_tensor.value
        return None if value is None else [int(x) for x in value.shape]
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {str(exc)[:120]}"


def _buffers(pipeline):
    return {"large": _bound(pipeline._tt_cond_video), "short": _bound(pipeline._tt_cond_video_short)}


def _chips(mesh):
    """The DRAM view of each chip, where the tree gives one per chip (the mesh has one allocator: see `views`)."""
    try:
        devices = list(mesh.get_devices())
    except Exception as exc:  # noqa: BLE001
        return {"error": f"get_devices: {type(exc).__name__}: {str(exc)[:160]}"}
    rows = []
    for device in devices:
        try:
            v = _view(device, "DRAM")
            rows.append((v["allocated"], v["free"], v["largest_free"]))
        except Exception as exc:  # noqa: BLE001
            return {"chips": len(devices), "read": len(rows), "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    return {
        "chips": len(rows),
        "distinct": [list(x) for x in sorted(set(rows))[:8]],
        "worst_free": min(r[1] for r in rows) if rows else None,
        "worst_largest_free": min(r[2] for r in rows) if rows else None,
    }


def _memory(pipeline, label, chips=False):
    """The tree's own report (switched on only around this call, so no clip pays its walk) and the allocator's views."""
    mesh, lines, views = pipeline.mesh_device, [], {}
    for kind in ("DRAM", "L1", "L1_SMALL", "TRACE"):
        try:
            views[kind] = _view(mesh, kind)
        except Exception as exc:  # noqa: BLE001
            views[kind] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    def sink(message):
        text = message.record["message"]
        if text.startswith("DRAM probe"):
            lines.extend(x[:220] for x in text.split("\n")[:70])

    handle, was, t = logger.add(sink, level="INFO"), dram_probe.ENABLED, time.perf_counter()
    dram_probe.ENABLED = True
    try:
        dram_probe.report(f"t1967 {label}")
    finally:
        dram_probe.ENABLED = was
        logger.remove(handle)
    row = {
        "kind": "memory",
        "label": label,
        "views": views,
        "buffers": _buffers(pipeline),
        "programs": int(mesh.num_program_cache_entries()),
        "rungs": len(getattr(pipeline, "_buckets", None) or ()),
        "probe_s": round(time.perf_counter() - t, 3),
        "probe": lines,
    }
    if chips:
        row["chips"] = _chips(mesh)
    _append(row)
    return row


def _clip(pipeline, prompt, refs, seed):
    """One request. An exception does not leave here: its row has `error` (and `oom`), and the caller decides."""
    os.environ.pop(SHORT_KEY, None)
    os.environ.update(BASE)
    lines = []
    t0 = time.perf_counter()

    def sink(message):
        text = message.record["message"]
        if len(lines) < 90 and any(k in text for k in KEEP):
            lines.append([round(time.perf_counter() - t0, 3), text[:300]])

    sections, opened, step_end = {}, {}, []

    def on_event(ev):  # the pipeline's sections and step ends, for the set-up and forward split
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            opened[ev.name] = now
        elif kind == "SectionEnd":
            sections[ev.name] = round(sections.get(ev.name, 0.0) + now - opened.pop(ev.name, now), 3)
        elif kind == "DenoiseStep":
            step_end.append(round(now - opened.get("denoising", now), 3))

    before, buffers = _host(), _buffers(pipeline)
    DECODES.clear()
    BUFFER.clear()
    result, error = None, None
    handle = logger.add(sink, level="INFO")
    try:
        t0 = time.perf_counter()
        result = pipeline(
            prompt,
            seed=seed,
            num_inference_steps=FWD + 1,
            num_frames=FRAMES,
            height=H,
            width=W,
            on_event=on_event,
            references=refs,
        )
    except Exception as exc:  # noqa: BLE001
        error = {
            "error": f"{type(exc).__name__}: {str(exc)[:600]}",
            "oom": "Out of Memory" in str(exc),
            "trace": traceback.format_exc()[-1500:],
            "open_sections": sorted(opened),
        }
    finally:
        wall = time.perf_counter() - t0
        logger.remove(handle)
    seq = getattr(pipeline, "last_seq_len", None)
    row = {
        "seed": seed,
        "references": [("anchored " if r.anchor else "") + ("audio" if r.audio is not None else "image" if r.image is not None else "video") for r in refs],
        "env": {k: os.environ[k] for k in (SHORT_KEY, *BASE) if k in os.environ},
        "cond_rows": list(BUFFER),
        "buffers_before": buffers,
        "buffers_after": _buffers(pipeline),
        "wall_s": round(wall, 3),
        "sections_s": sections,
        "step_end_s": step_end,
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "audio_decode": list(DECODES),
        "before": before,
        "after": _host(),
        "lines": lines,
    }
    if error:
        return {**row, **error}
    frames = np.asarray(result.video)
    sound = result.audio[0]
    sound = sound.detach().cpu().float().numpy() if hasattr(sound, "detach") else np.asarray(sound, dtype=np.float32)
    return {**row, "frames": list(frames.shape), "sha": _sha(frames), "audio": list(sound.shape), "audio_sha": _sha(sound)}


def _new_inputs(picture, voice, n):
    """Inputs no kept encode of this process matches: the pictures shifted, the voice rolled (same length, so the
    same sequence length and warmed traces). Shift 0: the job's own inputs."""
    pictures = tuple(ImageChops.offset(p, 16 * n, 0) for p in picture)
    return pictures, (voice[0].roll(16000 * n, -1), voice[1])


def _steps(pipeline, prompt, picture, voice):
    short, want = pipeline.condition_video_short_rows, int(os.environ.get("T1967_RUNG") or 0)
    first_a, form, summary = None, "pictures", {"long_ok": None, "form": None, "pair": None}
    for i, step in enumerate(STEPS):
        letter = step["letter"]
        tag = f"{i:02d}-{letter}" + (f"-s{step['seed']}" if "seed" in step else "")
        stop = (ROOT / "stop").exists()
        if stop or _left() < step["need"]:
            if step.get("optional") and not stop:
                _append({"kind": "cut", "before": tag, "left_s": round(_left(), 1)})
                continue
            _append({"kind": "stopped", "before": tag, "left_s": round(_left(), 1)})
            (ROOT / "stopped").touch()
            return None
        if letter == "m":
            _memory(pipeline, step["label"], chips=step.get("chips", False))
            continue
        pictures, wave = _new_inputs(picture, voice, step["shift"])
        if letter in ("L", "L2"):
            if letter == "L2" and not summary["long_ok"]:
                _append({"kind": "cut", "before": tag, "why": "the first long reference did not render"})
                continue
            row = _clip(pipeline, prompt, _refs(pictures, wave, form), step["seed"])
            rows = row["cond_rows"]
            ok = "error" not in row and len(rows) == 3 and rows[1] == rows[2] and rows[0] > short
            _append({"kind": "clip", "tag": tag, "plan": letter, "shift": step["shift"], "form": form, "alloc_ok": ok, **row})
            if letter == "L" and not ok and not row.get("oom") and _left() > 120 and not (ROOT / "stop").exists():
                # refused or under the short buffer's rows for another reason than memory: the video form, once
                form = "video"
                row = _clip(pipeline, prompt, _refs(pictures, wave, form), step["seed"])
                rows = row["cond_rows"]
                ok = "error" not in row and len(rows) == 3 and rows[1] == rows[2] and rows[0] > short
                _append({"kind": "clip", "tag": tag + "-video", "plan": letter, "shift": step["shift"], "form": form, "alloc_ok": ok, **row})
            if letter == "L":
                summary.update(long_ok=ok, form=form, oom=bool(row.get("oom")))
            continue
        row = _clip(pipeline, prompt, _refs(pictures, wave, "short"), step["seed"])
        _append({"kind": "clip", "tag": tag, "plan": letter, "shift": step["shift"], "form": "short", **row})
        if "error" in row:
            raise RuntimeError(f"{tag}: {row['error']}")
        if want and row["seq"] and row["seq"][1] != want:  # the wrong padding: not the served request
            raise RuntimeError(f"{tag}: {row['seq']} rows packed/padded, not the {want} rung")
        num_cond, uploaded, cap = row["cond_rows"]
        if uploaded != short or not num_cond <= short < cap:  # not the short buffer
            raise RuntimeError(f"{tag}: uploaded {row['cond_rows']} condition rows (short buffer {short})")
        if letter == "a" and first_a is None:
            first_a = row
        if letter == "e":
            summary["pair"] = {
                "video_equal": row["sha"] == first_a["sha"],
                "audio_equal": row["audio_sha"] == first_a["audio_sha"],
                "sha": [first_a["sha"], row["sha"]],
                "audio_sha": [first_a["audio_sha"], row["audio_sha"]],
            }
            _append({"kind": "pair", **summary["pair"]})
    return summary


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae"),
        task="ref2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    ladder = _serve_ladder(pipeline)  # serving's ladder; the audio trace stays as the preset has it
    _watch_decode(pipeline)
    _watch_buffer(pipeline)
    load_s = round(time.perf_counter() - t0, 1)
    shard = bool(getattr(pipeline, "audio_t_shard", False))
    picture = tuple(Image.open(IN / n).convert("RGB") for n in ("first.jpg", "last.jpg"))
    assert all(x.size == (W, H) for x in picture), [x.size for x in picture]
    assert shard, os.environ.get("MINIMAX_H3_AUDIO_T_SHARD")  # the encoder split as served
    voice = decode_reference_audio(str(VOICE))
    assert int(voice[1]) == 32000, voice[1]
    prompt = Path(os.environ.get("T1967_PROMPT") or IN / "prompt.txt").read_text().strip()
    _append(
        {
            "kind": "load",
            "box": socket.gethostname().split(".")[0],
            "pipeline": type(pipeline).__name__,
            "mesh": [int(x) for x in tuple(mesh_device.shape)],
            "audio_t_shard": shard,
            "short_rows": pipeline.condition_video_short_rows,
            "short_key": os.environ.get(SHORT_KEY),
            "trace_denoise": bool(getattr(pipeline, "trace_denoise", False)),
            "trace_audio": bool(getattr(pipeline, "trace_audio", False)),
            "buffers": _buffers(pipeline),
            "load_s": load_s,
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "picture_sha": [_sha(np.asarray(x)) for x in picture],
            "ladder": ladder,
            "steps": STEPS,
            **_host(),
        }
    )
    summary = _steps(pipeline, prompt, picture, voice)
    if summary is None:
        return
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").touch()
    _append({"kind": "done", "total_s": round(time.perf_counter() - t0, 1), **summary})


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1967(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1967 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
