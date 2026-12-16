# Task 1954 copy (from task 1942's kit): one plain process per floor arm, serving's 2048-row ladder for the plain
# process too, the block-table floor named for rungs 77824 and 79872 when T1954_FLOOR=1 (the base pipeline names none).
# Blocks (T1954_BLOCKS), each one untimed clip (seed 41) then the timed seeds, the same shifted pictures in both
# processes, so a floor-on clip has the noise and inputs of its floor-off twin:
#   long   the kit prompt plus a tail: the full forward packs past 77824 rows -> rung 79872 (a prompt of served length)
#   short  the kit prompt: 77722 rows -> rung 77824
#   fine   the long prompt with 256-row steps added to the ladder -> rung 78080 (same pictures and seeds as `long`, so
#          the pair is from the same noise; its kept picture encode is read from the stage split)
# T1954_SEEDS empty: the warm-up job (untimed clips only).
# Task 1942 box driver: ErosMax (v1t) first + last clips, 10 s 1344x768, every arm from the same start noise.
# Two processes (a pipeline's task is a load-time property, job1954c.sh starts one per PROC):
#   plain (task t2va, pictures as image/last_image, no voice):
#     p83  8 small + 3 full, LCM: the plain cell serving sends today (h3.py TWO_PASS_ENV, f302's 15.2 s)
#     p32  3 small + 2 full, LCM: the plain twin on the split recipe (h3.py split_recipe 3+2)
#   voice (task ref2va, first + last pictures as anchored references plus the voice clip):
#     v1   one pass, 8 full forwards, Euler (what a voice job runs today: lcm_job is off for ref2v)
#     vs   3 small + 2 full, LCM, the split keys exactly as h3.py sends them with SPLIT_VOICE on; the load carries
#          MINIMAX_H3_WARMUP_SPLIT_VOICE with the same keys and the driver calls warm_split_voice() as serving does
#     vs2  2 small + 2 full (the 2+2 split), when asked for
# Order: arm blocks (an arm's step schedule needs its own AdaLN rows: 117+ rows over all arms is over 128), each
# block seed 42, 43, 44; an arm's first clip of the process is not timed. A saved clip is skipped by a resend.
# T1954_PLAN (the timing job): one block per arm, a clip per letter, seeds 42 upward, so that a timed clip pays the
# input encodes a new request pays (the pipeline keeps the encodes of inputs it has seen):
#   w  the job's own picture and voice, not timed (the first two clips of a process)
#   a  first and last pictures and a voice this process has not seen
#   b  new pictures, the job's voice again from a new file with the same bytes (how serving stores the voice a
#      stream repeats on every clip)
#   r  the inputs of the clip before again
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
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
from models.tt_dit.utils.test import ring_params
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1954_ROOT"])
IN = Path(os.environ["T1954_IN"])
VOICE = Path(os.environ.get("T1954_VOICE") or "/nonexistent")
PROC = os.environ.get("T1954_PROC", "plain")  # plain | voice
DEADLINE = float(os.environ.get("T1954_DEADLINE") or 0)
SEEDS = [int(s) for s in os.environ.get("T1954_SEEDS", "42,43,44").split(",") if s]
ARMS_ON = os.environ.get("T1954_ARMS", "p32").split(",")
PLAN = [p for p in os.environ.get("T1954_PLAN", "").split(",") if p]
FRAMES, H, W = 243, 768, 1344

K = "MINIMAX_H3_"
# arm: (num_inference_steps, per-request keys); a key an arm does not name is removed before its clip.
SPLIT = {K + "SAMPLER": "lcm", K + "LOWRES_SCALE": "2/3", K + "LOWRES_UPSCALE": "learned", K + "REFINE_STEPS": "2"}
ARMS = {
    "p83": (
        9,
        {
            K + "PROMPT_KEYFRAMES": "1",
            K + "SAMPLER": "lcm",
            K + "LOWRES_SCALE": "2/3",
            K + "LOWRES_UPSCALE": "learned",
            K + "LOWRES_STEPS": "8",
            K + "REFINE_STEPS": "3",
        },
    ),
    "p32": (4, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "3"}),
    "v1": (9, {K + "PROMPT_KEYFRAMES": "1"}),
    "vs": (4, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "3"}),
    "vs2": (3, {K + "PROMPT_KEYFRAMES": "1", **SPLIT, K + "LOWRES_STEPS": "2"}),
}
# vs8: the keys of vs in a process whose voice encoder was built with its time split (MINIMAX_H3_AUDIO_T_SHARD=1, a
# load-time key, so job1954c.sh gives the arm a process of its own; vs runs with the key at 0, as serving pins it).
ARMS["vs8"] = ARMS["vs"]
QSH = os.environ.get("QUIET_SH")  # a timing job on a broker box (send.sh with BROKER_BOX_QUIET=1): the gate, then marks
ARM_KEYS = sorted({k for _, env in ARMS.values() for k in env})
KEEP = (
    "packed sequence",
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
    logger.info("T1954 ROW " + json.dumps(row)[:1500])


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
        logger.warning(f"t1954: the tree's ladder is kept ({exc})")
        return None


def _refs(pictures, voice):
    refs = [MiniMaxH3Reference(image=p, anchor=a) for p, a in zip(pictures, ("first", "last"))]
    wave, rate = voice
    refs.append(MiniMaxH3Reference(audio=wave, sample_rate=rate))
    return refs


def _clip(pipeline, prompt, pictures, voice, arm, seed, timed):
    steps, env = ARMS[arm]
    for k in ARM_KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    lines = []
    t0 = time.perf_counter()

    def sink(message):
        text = message.record["message"]
        if len(lines) < 80 and any(k in text for k in KEEP):
            lines.append([round(time.perf_counter() - t0, 3), text[:300]])

    sections, opened, step_end = {}, {}, []

    def on_event(ev):  # the pipeline's sections and step ends, for fasth3_ab.py's split
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            opened[ev.name] = now
        elif kind == "SectionEnd":
            sections[ev.name] = round(sections.get(ev.name, 0.0) + now - opened.pop(ev.name, now), 3)
        elif kind == "DenoiseStep":
            step_end.append(round(now - opened.get("denoising", now), 3))

    kw = dict(seed=seed, num_inference_steps=steps, num_frames=FRAMES, height=H, width=W, on_event=on_event)
    if PROC == "plain":
        kw.update(image=pictures[0], last_image=pictures[1])
    else:
        kw.update(references=_refs(pictures, voice))
    before = _host()
    handle = logger.add(sink, level="INFO")
    try:
        t0 = time.perf_counter()
        result = pipeline(prompt, **kw)
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
    after = _host()
    frames = np.asarray(result.video)
    seq = getattr(pipeline, "last_seq_len", None)
    row = {
        "arm": arm,
        "seed": seed,
        "timed": timed,
        "steps": steps,
        "proc": PROC,
        "env": {k: os.environ[k] for k in ARM_KEYS if k in os.environ},
        "wall_s": round(wall, 3),
        "sections_s": sections,
        "step_end_s": step_end,
        "pid": os.getpid(),
        "frames": list(frames.shape),
        "dtype": str(frames.dtype),
        "sha": _sha(frames),
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "before": before,
        "after": after,
        "lines": lines,
    }
    return frames, result, row


def _export(result, arm, seed):
    """The clip with its sound as an mp4 (timed apart: the stage split's export), and the waveform as .npy."""
    audio = getattr(result, "audio", None)
    if audio is None:
        return {"export_s": None, "audio": None}
    a = audio[0]
    a = a.detach().cpu().float().numpy() if hasattr(a, "detach") else np.asarray(a, dtype=np.float32)
    rate = int(result.sampling_rate)
    np.save(ROOT / f"audio-{arm}-s{seed}.npy", a)
    t1 = time.perf_counter()
    part = ROOT / f"clip-{arm}-s{seed}.part.mp4"
    export_video_audio_yuv(
        np.ascontiguousarray(np.asarray(result.video)),
        str(part),
        fps=24,
        audio=Audio(waveform=audio[0], sampling_rate=rate),
    )
    part.rename(ROOT / f"clip-{arm}-s{seed}.mp4")
    return {"export_s": round(time.perf_counter() - t1, 2), "audio": {"shape": list(a.shape), "rate": rate}}


def _new_inputs(picture, voice, n):
    """Inputs no kept encode of this process matches: the picture shifted (first and last differ), the voice rolled
    (same length, so the same sequence length and warmed traces)."""
    pictures = (ImageChops.offset(picture, 16 * n, 0), ImageChops.offset(picture, 16 * n + 8, 0))
    return pictures, voice and (voice[0].roll(16000 * n, -1), voice[1])


def _stored_again(i):
    """The job's voice as serving stores a repeated voice: a new file with the same bytes, decoded again."""
    copy = ROOT / f"voice-{i}{VOICE.suffix}"
    shutil.copyfile(VOICE, copy)
    return decode_reference_audio(str(copy))


def _quiet(*args):
    if QSH:
        subprocess.run(["bash", QSH, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


FLOOR = os.environ.get("T1954_FLOOR") == "1"
FLOOR_RUNGS = (77824, 79872)
BLOCKS = [b for b in os.environ.get("T1954_BLOCKS", "long,short").split(",") if b]
FIRST_S = float(os.environ.get("T1954_FIRST_S") or 60)
BLOCK_IX = {"long": 0, "short": 1, "fine": 0}  # fine reads long's pictures: the same noise, another rung
KEYS_AT = (0, 8, 24, 120, 242)
TAIL = (
    " The room behind her stays exactly as it is: the shelf with plush toys and figurines keeps every item in place,"
    " the string lights glow steadily without flickering, the posters on the wall stay sharp and readable, and the"
    " pastel bedding and pillows do not move. Her hair falls naturally over her shoulders and sways only slightly as"
    " she moves; individual strands stay crisp. Her oversized hoodie keeps its soft fabric texture and its folds"
    " follow her arms. Her face keeps the same features throughout: the same eyes, the same smile, natural skin"
    " texture with soft indoor lighting from the monitor in front of her and warm light from the lamps behind."
    " The camera does not move, zoom or refocus. Colors stay constant from the first frame to the last, with no"
    " brightness shifts, no added saturation and no flashes. Motion is smooth and natural at normal speed."
)
if FLOOR:
    # the base pipeline names no floor rungs; this process names the two rungs under test before the build reads them
    pme.MiniMaxH3Pipeline._table_floor_rungs = lambda self: FLOOR_RUNGS


def _left():
    return DEADLINE - time.time() if DEADLINE else 1e9


def _block(pipeline, label, prompt, picture, state):
    bi, done = BLOCK_IX[label], 0
    for i, (seed, timed) in enumerate([(41, False)] + [(s, True) for s in SEEDS]):
        need = 25 if i else (FIRST_S if state["first"] else 45)
        why = "stop file" if (ROOT / "stop").exists() else ("deadline" if _left() < need else "")
        if why:
            _append({"kind": "cut", "block": label, "why": why, "left_s": round(_left(), 1), "timed": done})
            return False
        shift = 10 * bi + (seed - 41)
        pictures, _ = _new_inputs(picture, None, shift)
        if timed and not state["gated"]:
            _quiet("gate")
            state["gated"] = True
        if timed:
            _quiet("mark", "start")
        frames, result, row = _clip(pipeline, prompt, pictures, None, "p32", seed, timed)
        if timed:
            _quiet("mark", "end")
        state["first"] = False
        row = {"kind": "clip", "block": label, "floor": FLOOR, "shift": shift, "prompt_chars": len(prompt), **row}
        if timed:
            keys = np.ascontiguousarray(np.asarray(frames)[list(KEYS_AT), :H, :])
            np.save(ROOT / f"ykeys-{label}-s{seed}.npy", keys)
            row.update(_export(result, label, seed))
            done += 1
        _append(row)
        del frames, result
    (ROOT / f"block-{label}.done").write_text(str(done))
    return True


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    parts = ("transformer", "text_encoder", "vae", "audio_vae")
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir(*parts), task="t2va", vae_output_type="yuv420", warmup=False
    )
    pipeline._prepare_transformer()
    ladder = _serve_ladder(pipeline)
    prompt = (IN / "prompt.txt").read_text().strip()
    picture = Image.open(IN / "home.png").convert("RGB")
    assert picture.size == (W, H), picture.size
    _append(
        {
            "kind": "load",
            "floor": FLOOR,
            "floor_rungs": list(pipeline._table_floor_rungs()),
            "floor_rows": sorted(pipeline._table_floor_rows()),
            "ladder_near": [r for r in (ladder or pipeline.bucket_ladder) if 75000 <= r <= 84000],
            "ladder_len": len(pipeline.bucket_ladder),
            "load_s": round(time.perf_counter() - t0, 2),
            "host": socket.gethostname(),
            "blocks": BLOCKS,
            "seeds": SEEDS,
            **_host(),
        }
    )
    state = {"first": True, "gated": False}
    for label in BLOCKS:
        text = prompt if label == "short" else prompt + TAIL
        if label == "fine":
            pipeline.bucket_ladder = tuple(sorted(set(pipeline.bucket_ladder) | set(range(77824, 79873, 256))))
        try:
            if not _block(pipeline, label, text, picture, state):
                break
        except Exception:
            if label != "fine":
                raise
            _append({"kind": "block-failed", "block": label, "error": traceback.format_exc()[-1500:]})
            break
    (ROOT / "done").touch()
    _append({"kind": "done", "total_s": round(time.perf_counter() - t0, 2), **_host()})


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1954(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception:
        _append({"kind": "failed", "error": traceback.format_exc()[-1500:]})
        logger.error("T1954 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
