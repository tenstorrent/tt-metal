# Task 1957 box driver (from task 1949's drive1949.py): the short condition buffer of the base H3 pipeline, on against
# off in one process. The arm is a per-request key: off sets MINIMAX_H3_CONDITION_SHORT_ROWS=0, on leaves it unset.
# One process per model (run1957.sh starts them one after the other in one job), task ref2va, 10 s 1344x768, 4 forwards:
#   voice  ErosMax fast (v1t), references [voice, first picture, last picture], MINIMAX_H3_AUDIO_T_SHARD=1, serving's
#          2048-row ladder, the served-length prompt on the 79872 rung
#   lx     LightX2V (the Turbo class with the 4-step reference adapter), references [sheet, first, last]
# A step is (arm, letter, input shift, seed); the shift counts across arms, so no arm gets inputs another encoded:
#   w  the job's own inputs, not timed
#   a  pictures and a voice this process has not seen: the timed clips of an arm
#   f  the first request on the short buffer (the w inputs and seed again: its seconds, and a byte pair)
#   p  the off arm's a inputs and seeds again on the short buffer: the byte pairs (encodes kept, not timed)
#   r  the w inputs again with another seed (lx: the timed clips, on repeated inputs)
#   d  off again on new inputs after the on block (drift of the box; cut first when time runs out)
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
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.test import ring_params

ROOT = Path(os.environ["T1957_ROOT"])
IN = Path(os.environ["T1957_IN"])
PROC = os.environ["T1957_PROC"]  # voice | lx
VOICE = Path(os.environ.get("T1957_VOICE") or "-")
ADAPTER = os.environ.get("T1957_ADAPTER")
DEADLINE = float(os.environ.get("T1957_DEADLINE") or 0)
FRAMES, H, W = 243, 768, 1344
FWD = 4

K = "MINIMAX_H3_"
SHORT_KEY = K + "CONDITION_SHORT_ROWS"
# arm: the per-request keys; a key an arm does not name is removed before its clip. The voice form sends the key of
# serving's reference job (MINIMAX_H3_PROMPT_KEYFRAMES=1); LightX2V runs the tree's defaults.
BASE = {K + "PROMPT_KEYFRAMES": "1"} if PROC == "voice" else {}
ARMS = {"off": {**BASE, SHORT_KEY: "0"}, "on": BASE}
STEPS = {
    "voice": [("off", "w", 0, 40), ("off", "w", 0, 41)]
    + [("off", "a", 2 + i, 42 + i) for i in range(3)]
    + [("on", "f", 0, 41)]
    + [("on", "a", 5 + i, 42 + i) for i in range(3)]
    + [("on", "p", 2 + i, 42 + i) for i in range(3)]
    + [("off", "d", 8 + i, 42 + i) for i in range(3)],
    "lx": [("off", "w", 0, 41), ("off", "r", 0, 42), ("off", "r", 0, 43)]
    + [("on", "f", 0, 41), ("on", "r", 0, 42), ("on", "r", 0, 43)],
}[PROC]
DECODES, BUFFER = [], []
ARM_KEYS = sorted({k for env in ARMS.values() for k in env})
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
)


def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1957 ROW " + json.dumps(row)[:1500])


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
        logger.warning(f"t1957: the tree's ladder is kept ({exc})")
        return None


def _refs(pictures, voice):
    if PROC == "lx":  # a sheet first, then the anchored pictures (task 1873's request form)
        sheet, first, last = pictures
        return [
            MiniMaxH3Reference(image=sheet),
            MiniMaxH3Reference(image=first, anchor="first"),
            MiniMaxH3Reference(image=last, anchor="last"),
        ]
    wave, rate = voice
    return [MiniMaxH3Reference(audio=wave, sample_rate=rate)] + [
        MiniMaxH3Reference(image=p, anchor=a) for p, a in zip(pictures, ("first", "last"))
    ]


def _watch_buffer(pipeline):
    """Which condition buffer a request uploads: [its condition rows, the rows uploaded, its cap's rows]."""
    inner = pipeline._condition_video_buffer

    def watched(num_cond, cap):
        out = inner(num_cond, cap)
        BUFFER[:] = [int(num_cond), int(out[1]), int(cap)]
        return out

    pipeline._condition_video_buffer = watched


def _watch_decode(pipeline):
    """Around the sound decode: its seconds and what serving's audio-trace guard reads (worker.py _h3_device_state,
    _h3_allocated): compiled programs, bound rungs, bytes allocated per bank. Read only, nothing is dropped here."""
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


def _clip(pipeline, prompt, pictures, voice, arm, seed):
    for k in ARM_KEYS:
        os.environ.pop(k, None)
    os.environ.update(ARMS[arm])
    lines = []
    t0 = time.perf_counter()

    def sink(message):
        text = message.record["message"]
        if len(lines) < 80 and any(k in text for k in KEEP):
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

    before = _host()
    DECODES.clear()
    BUFFER.clear()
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
            references=_refs(pictures, voice),
        )
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
    after = _host()
    frames = np.asarray(result.video)
    sound = result.audio[0]
    sound = sound.detach().cpu().float().numpy() if hasattr(sound, "detach") else np.asarray(sound, dtype=np.float32)
    seq = getattr(pipeline, "last_seq_len", None)
    return {
        "arm": arm,
        "seed": seed,
        "proc": PROC,
        "env": {k: os.environ[k] for k in ARM_KEYS if k in os.environ},
        "cond_rows": list(BUFFER),
        "wall_s": round(wall, 3),
        "sections_s": sections,
        "step_end_s": step_end,
        "pid": os.getpid(),
        "frames": list(frames.shape),
        "sha": _sha(frames),
        "audio": list(sound.shape),
        "audio_sha": _sha(sound),
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "audio_decode": list(DECODES),
        "before": before,
        "after": after,
        "lines": lines,
    }


def _new_inputs(picture, voice, n):
    """Inputs no kept encode of this process matches: the pictures shifted, the voice rolled (same length, so the
    same sequence length and warmed traces). Shift 0: the job's own inputs."""
    pictures = tuple(ImageChops.offset(p, 16 * n, 0) for p in picture)
    return pictures, voice and (voice[0].roll(16000 * n, -1), voice[1])


def _steps(pipeline, prompt, picture, voice):
    """Every clip's row has its step letter. Out of time before a `d` step: the job ends there with what it has."""
    for i, (arm, letter, shift, seed) in enumerate(STEPS):
        tag = f"{i:02d}-{arm}-{letter}-s{seed}"
        if (ROOT / "stop").exists() or (DEADLINE and DEADLINE - time.time() < (70 if not i else 20)):
            left = round(DEADLINE - time.time(), 1)
            if letter == "d" and not (ROOT / "stop").exists():
                _append({"kind": "cut", "before": tag, "left_s": left})
                return True
            _append({"kind": "stopped", "before": tag, "left_s": left})
            (ROOT / "stopped").touch()
            return False
        pictures, wave = _new_inputs(picture, voice, shift)
        row = _clip(pipeline, prompt, pictures, wave, arm, seed)
        _append({"kind": "clip", "tag": tag, "plan": letter, "shift": shift, **row})
        want = int(os.environ.get("T1957_RUNG") or 0)
        if want and row["seq"] and row["seq"][1] != want:  # the wrong padding: no seconds row from this job
            raise RuntimeError(f"{tag}: {row['seq']} rows packed/padded, not the {want} rung")
        short = pipeline.condition_video_short_rows
        num_cond, uploaded, cap = row["cond_rows"]
        if uploaded != (short if arm == "on" else cap) or not num_cond <= short < cap:  # an arm that is not its name
            raise RuntimeError(f"{tag}: uploaded {row['cond_rows']} condition rows (short buffer {short})")
    return True


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    kw = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae"),
        task="ref2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    if PROC == "lx":  # the step adapters load only through the Turbo class
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(**kw, lora_path=ADAPTER, lora_strength=1.0, dit_fsdp=False)
    else:
        pipeline = pme.MiniMaxH3Pipeline.create_pipeline(**kw)
    ladder = _serve_ladder(pipeline)  # serving's ladder; the audio trace stays as the preset has it
    _watch_decode(pipeline)
    _watch_buffer(pipeline)
    load_s = round(time.perf_counter() - t0, 1)
    shard = bool(getattr(pipeline, "audio_t_shard", False))
    names = ("first.jpg", "last.jpg") if PROC == "voice" else ("sheet.png", "first.png", "last.png")
    picture = tuple(Image.open(IN / n).convert("RGB") for n in names)
    assert all(x.size == (W, H) for x in picture[-2:]), [x.size for x in picture]
    voice = None
    if PROC == "voice":  # the encoder split as the order names it: never time the other form
        assert shard, os.environ.get("MINIMAX_H3_AUDIO_T_SHARD")
        voice = decode_reference_audio(str(VOICE))
        assert int(voice[1]) == 32000, voice[1]
    prompt = Path(os.environ.get("T1957_PROMPT") or IN / "prompt.txt").read_text().strip()
    _append(
        {
            "kind": "load",
            "proc": PROC,
            "box": socket.gethostname().split(".")[0],
            "pipeline": type(pipeline).__name__,
            "audio_t_shard": shard,
            "short_rows": pipeline.condition_video_short_rows,
            "trace_denoise": bool(getattr(pipeline, "trace_denoise", False)),
            "trace_audio": bool(getattr(pipeline, "trace_audio", False)),
            "load_s": load_s,
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "picture_sha": [_sha(np.asarray(x)) for x in picture],
            "ladder": ladder,
            "steps": STEPS,
            **_host(),
        }
    )
    if not _steps(pipeline, prompt, picture, voice):
        return
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").touch()
    _append({"kind": "done", "total_s": round(time.perf_counter() - t0, 1)})


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1957(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1957 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
