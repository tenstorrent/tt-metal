# Task 1964: this is tt-project/t1956/drive1956.py (task 1949's box driver) plus T1964_CELLS, see _cells below.
# Task 1949 box driver: ErosMax fast (v1t) first + last clips, 10 s 1344x768, one pass 8 forwards (Euler), the scene
# and request form of task 1946's arm 1p-af (the form that follows the reference voice).
# One process per load-time value (run1949.sh starts them one after the other in one job):
#   plain  (task t2va, pictures as image/last_image, no voice): arm p1
#   voice  (task ref2va, references [voice, first picture, last picture]): arm v1 with MINIMAX_H3_AUDIO_T_SHARD=0,
#          arm v18 with =1 (the voice encoder's time split, a load-time key)
# Every process gets serving's padding ladder (ltx_server/worker.py h3_dense_ladder: a rung every 2048 rows), and
# every clip row carries the rows packed and the rows padded to (seq). The audio trace is left as the preset has
# it (on), as serving's ref2va worker runs: the first clip of a process captures it, later clips replay it. Each
# clip row has what serving's audio-trace guard reads before the decode (programs, rungs, bytes allocated).
# T1949_PLAN: one block per arm, a clip per letter, so that a timed clip pays the input encodes a new request pays:
#   w  the job's own pictures and voice, not timed (seeds 40, 41)
#   a  first and last pictures and a voice this process has not seen (seeds 42, 43, 44)
#   b  new pictures, the job's voice again from a new file with the same bytes (seed 45)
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

ROOT = Path(os.environ["T1949_ROOT"])
IN = Path(os.environ["T1949_IN"])
VOICE = Path(os.environ["T1949_VOICE"])
PROC = os.environ["T1949_PROC"]  # plain | voice
DEADLINE = float(os.environ.get("T1949_DEADLINE") or 0)
SEEDS = [int(s) for s in os.environ.get("T1949_SEEDS", "42,43,44").split(",")]
ARMS_ON = os.environ["T1949_ARMS"].split(",")
PLAN = [p for p in os.environ.get("T1949_PLAN", "").split(",") if p]
# task 1956: plan letter c takes the next T1956_CELLS entry kind:seed:n: pictures offset by 16 * n px, the voice
# rolled by n s (kind r, as plan letter a does) or as it is (kind u); exports carry the kind after the arm.
CELLS = [(k, int(sd), int(n)) for k, sd, n in (c.split(":") for c in os.environ.get("T1956_CELLS", "").split(",") if c)]
# task 1964: T1964_CELLS, entries prompt:seed:forwards rendered in that order in this one process, each with the job's
# pictures (not offset) and voice (as recorded); the prompt is T1964_PROMPTS/<prompt>.txt. No frames file is kept.
CELLS64 = [
    (n, int(sd), int(f)) for n, sd, f in (c.split(":") for c in os.environ.get("T1964_CELLS", "").split(",") if c)
]
PDIR = Path(os.environ.get("T1964_PROMPTS") or ".")
FRAMES, H, W = int(os.environ.get("T1966_FRAMES") or 243), 768, 1344  # task 1966 job C: 145 = a 6 s clip

K = "MINIMAX_H3_"
# arm: (num_inference_steps, per-request keys); a key an arm does not name is removed before its clip.
FWD = int(os.environ.get("T1949_FORWARDS") or 8)  # 8: task 1946's form; 4: serving's "high" recipe (order 6525)
assert FWD in (4, 8), FWD
ONE_PASS = (FWD + 1, {K + "PROMPT_KEYFRAMES": "1"})
# serving's request_env (sulphur ltx_server/h3.py: job_steps = forwards + 1; LOWRES_OFF_CELLS): a start-picture job
# (kind "image") at 4 forwards also sends MINIMAX_H3_LOWRES_STEPS=0; a reference job (kind "ref2v") does not.
PLAIN = (FWD + 1, {**ONE_PASS[1], **({K + "LOWRES_STEPS": "0"} if FWD == 4 else {})})
ARMS = {
    "p1": PLAIN,
    "p1s": PLAIN,
    "v1": ONE_PASS,
    "v18": ONE_PASS,
    "v18f4": (5, {K + "PROMPT_KEYFRAMES": "1"}),
    # task 1966, served recipe of quality 'fast' with pictures (serving 998618dae9 h3.py stream_two_pass_job): 3 small
    # forwards at 2/3 size, the learned upscaler, 1 full forward, Euler; num_inference_steps 4 as task 1971's cell e31
    "p31": (
        4,
        {
            K + "PROMPT_KEYFRAMES": "1",
            K + "SAMPLER": "euler",
            K + "LOWRES_SCALE": "2/3",
            K + "LOWRES_UPSCALE": "learned",
            K + "LOWRES_STEPS": "3",
            K + "REFINE_STEPS": "1",
        },
    ),
}  # p1s: the scene's own short prompt
RUNG = {"p1s": 77824}  # the padded rows an arm must land on; the others: T1949_RUNG (served prompts, 79872)
SEED0 = {"w": 40, "a": 42, "b": 52, "r": 56}  # six a clips take 42-47
DECODES, SHORT = [], []
QSH = os.environ.get("QUIET_SH")  # a timing job on a broker box (send.sh with BROKER_BOX_QUIET=1): the gate, then marks
ARM_KEYS = sorted({k for _, env in ARMS.values() for k in env})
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
    logger.info("T1949 ROW " + json.dumps(row)[:1500])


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
        logger.warning(f"t1949: the tree's ladder is kept ({exc})")
        return None


def _refs(pictures, voice):
    wave, rate = voice  # task 1946's order: the voice, then the anchored pictures
    return [MiniMaxH3Reference(audio=wave, sample_rate=rate)] + [
        MiniMaxH3Reference(image=p, anchor=a) for p, a in zip(pictures, ("first", "last"))
    ]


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
    DECODES.clear()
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
        "audio_decode": list(DECODES),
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
    """Inputs no kept encode of this process matches: both pictures shifted, the voice rolled (same length, so the
    same sequence length and warmed traces)."""
    pictures = tuple(ImageChops.offset(p, 16 * n, 0) for p in picture)
    return pictures, voice and (voice[0].roll(16000 * n, -1), voice[1])


def _stored_again(i):
    """The job's voice as serving stores a repeated voice: a new file with the same bytes, decoded again."""
    copy = ROOT / f"voice-{i}{VOICE.suffix}"
    shutil.copyfile(VOICE, copy)
    return decode_reference_audio(str(copy))


def _quiet(*args):
    if QSH:
        subprocess.run(["bash", QSH, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def _timing(pipeline, prompt, picture, voice):
    """The T1949_PLAN blocks: every clip's row has its plan letter; a resend starts in a folder of its own.
    Out of time with two timed new-input clips of the arm saved: the arm ends there (a `cut` row, repetitions cut)."""
    gated = False
    for arm in ARMS_ON:
        pictures, wave, timed_a, seen = picture, voice, 0, {}
        for i, letter in enumerate(PLAN):
            if (ROOT / "stop").exists() or (DEADLINE and DEADLINE - time.time() < (60 if not i else 25)):
                left = round(DEADLINE - time.time(), 1)
                if timed_a >= 2 and not (ROOT / "stop").exists():
                    _append({"kind": "cut", "before": f"{arm}-{i}{letter}", "left_s": left, "timed_a": timed_a})
                    break
                _append({"kind": "stopped", "before": f"{arm}-{i}{letter}", "left_s": left})
                (ROOT / "stopped").touch()
                return False
            if letter != "w" and not gated:
                _quiet("gate")
                gated = True
            if letter != "w":
                _quiet("mark", "start")
            heard = {}
            cell = CELLS[seen.get("c", 0)] if letter == "c" else None
            if cell:
                pictures, new_wave = _new_inputs(picture, voice, cell[2])
                wave = new_wave if cell[0] == "r" else voice
                heard = {"cell": "%s%dn%d" % cell}
            if letter in "ab":
                pictures, new_wave = _new_inputs(picture, voice, i)
                t0 = time.time()
                wave = new_wave if letter == "a" else voice and _stored_again(i)
                heard = {"voice_decode_s": round(time.time() - t0, 3)} if voice and letter == "b" else {}
            seed = cell[1] if cell else SEED0[letter] + seen.get(letter, 0)
            seen[letter] = seen.get(letter, 0) + 1
            text = SHORT[0] if arm.endswith("s") else prompt
            _, result, row = _clip(pipeline, text, pictures, wave, arm, seed, letter != "w")
            row["prompt_words"] = len(text.split())
            if letter != "w":
                _quiet("mark", "end")
            timed_a += letter == "a"
            heard |= {"voice_sha": _sha(wave[0])} if wave else {}
            _append(
                {
                    "kind": "clip",
                    "plan": letter,
                    **heard,
                    **row,
                    **(_export(result, arm + (cell[0] if cell else ""), seed) if i else {}),
                }
            )
            want = RUNG.get(arm) or int(os.environ.get("T1949_RUNG") or 0)
            if want and row["seq"] and row["seq"][1] != want:  # the wrong padding: no seconds row from this job
                raise RuntimeError(f"{arm}: {row['seq']} rows packed/padded, not the {want} rung")
    return True


def _cells(pipeline, picture, voice):
    """Task 1964: a clip per T1964_CELLS entry. Before the first one, that cell's clip once more, not saved (its
    hashes go in a `warm` row: the same request twice in one process). A resend skips the cells already saved."""
    assert PROC == "voice" and FWD == 8 and all(f in (4, 8) for _, _, f in CELLS64), (PROC, FWD, CELLS64)
    text = {n: (PDIR / f"{n}.txt").read_text().strip() for n, _, _ in CELLS64}
    vsha, warm = _sha(voice[0]), False
    for name, seed, fwd in CELLS64:
        tag, arm = f"{name}-f{fwd}", "v18" if fwd == 8 else "v18f4"
        done = ROOT / f"done-{tag}-s{seed}.json"
        if done.exists():
            continue
        if (ROOT / "stop").exists() or (DEADLINE and DEADLINE - time.time() < (95 if not warm else 30)):
            _append({"kind": "stopped", "before": f"{tag}-s{seed}", "left_s": round(DEADLINE - time.time(), 1)})
            (ROOT / "stopped").touch()
            return False
        about = {
            "cell": f"s{seed}-{name}" + ("" if fwd == 8 else "-f4"),
            "prompt": name,
            "forwards": fwd,
            "prompt_bytes": len(text[name].encode()),
            "prompt_words": len(text[name].split()),
            "prompt_sha": hashlib.sha256(text[name].encode()).hexdigest()[:16],
            "voice_sha": vsha,
        }
        if not warm:
            _, result, row = _clip(pipeline, text[name], picture, voice, arm, seed, False)
            row.pop("lines")
            audio = getattr(result, "audio", None)
            a = None if audio is None else audio[0]
            a = a.detach().cpu().float().numpy() if hasattr(a, "detach") else a
            _append({"kind": "warm", **about, **row, "audio_sha": None if a is None else _sha(np.asarray(a))})
            warm = True
        _, result, row = _clip(pipeline, text[name], picture, voice, arm, seed, False)
        out = _export(result, tag, seed)
        a = np.load(ROOT / f"audio-{tag}-s{seed}.npy") if out.get("audio") else None
        row = {"kind": "clip", **about, **row, **out, "audio_sha": None if a is None else _sha(a)}
        _append(row)
        done.write_text(json.dumps(row))
    return True


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    task = "t2va" if PROC == "plain" else "ref2va"
    parts = (
        ("transformer", "text_encoder", "vae", "audio_vae")
        if PROC == "plain"
        else ("transformer_ref", "text_encoder", "vae", "audio_vae")
    )
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir(*parts), task=task, vae_output_type="yuv420", warmup=False
    )
    if PROC == "plain":
        pipeline._prepare_transformer()
    ladder = _serve_ladder(pipeline)  # every arm on serving's ladder; the audio trace stays as the preset has it
    _watch_decode(pipeline)
    load_s = round(time.perf_counter() - t0, 1)
    shard = bool(getattr(pipeline, "audio_t_shard", False))
    if PROC == "voice":  # the arm's name says how the voice encoder is built: never time the other form under it
        assert shard == ("v18" in ARMS_ON) and len({a == "v18" for a in ARMS_ON}) == 1, (shard, ARMS_ON)
    prompt = Path(os.environ.get("T1949_PROMPT") or IN / "prompt.txt").read_text().strip()
    SHORT.append((IN / "prompt.txt").read_text().strip())
    picture = tuple(Image.open(IN / n).convert("RGB") for n in ("first.jpg", "last.jpg"))
    assert all(x.size == (W, H) for x in picture), [x.size for x in picture]
    voice = decode_reference_audio(str(VOICE)) if PROC == "voice" else None
    if voice is not None:
        assert int(voice[1]) == 32000, voice[1]
    warm_s = None
    warm_lines = []
    if PROC == "voice" and os.environ.get(pme.WARMUP_SPLIT_VOICE_ENV):
        handle = logger.add(
            lambda m: (
                warm_lines.append(m.record["message"][:300])
                if len(warm_lines) < 40 and any(k in m.record["message"] for k in KEEP)
                else None
            ),
            level="INFO",
        )
        t1 = time.perf_counter()
        try:
            pipeline.warm_split_voice()
        finally:
            logger.remove(handle)
        warm_s = round(time.perf_counter() - t1, 1)
    _append(
        {
            "kind": "load",
            "proc": PROC,
            "box": socket.gethostname().split(".")[0],
            "audio_t_shard_key": os.environ.get("MINIMAX_H3_AUDIO_T_SHARD"),
            "audio_t_shard": shard,
            "quiet": bool(QSH),
            "load_s": load_s,
            "warm_split_voice_s": warm_s,
            "warm_lines": warm_lines,
            "warm_key": os.environ.get(pme.WARMUP_SPLIT_VOICE_ENV),
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "picture_sha": [_sha(np.asarray(x)) for x in picture],
            "trace_audio": bool(getattr(pipeline, "trace_audio", False)),
            "ladder": ladder,
            "voice": str(VOICE),
            "seeds": SEEDS,
            "arms": ARMS_ON,
            "plan": PLAN,
            **_host(),
        }
    )
    if PLAN and not _timing(pipeline, prompt, picture, voice):
        return
    if CELLS64 and not _cells(pipeline, picture, voice):
        return
    warm = set()
    for arm in () if PLAN or CELLS64 else ARMS_ON:
        for seed in SEEDS:
            done = ROOT / f"done-{arm}-s{seed}.json"
            if done.exists():
                continue
            first = arm not in warm
            if (ROOT / "stop").exists() or (DEADLINE and DEADLINE - time.time() < (60 if first else 25)):
                _append({"kind": "stopped", "before": f"{arm}-s{seed}", "left_s": round(DEADLINE - time.time(), 1)})
                (ROOT / "stopped").touch()
                return
            if first and seed != SEEDS[0]:
                # a resend: the arm's first clip of this process is its seed-42 clip again, not saved
                saved = ROOT / f"done-{arm}-s{SEEDS[0]}.json"
                _, _, row = _clip(pipeline, prompt, picture, voice, arm, SEEDS[0], False)
                row.pop("lines")
                _append(
                    {
                        "kind": "warm",
                        **row,
                        "saved_sha": json.loads(saved.read_text())["sha"] if saved.exists() else None,
                    }
                )
                warm.add(arm)
                first = False
            frames, result, row = _clip(pipeline, prompt, picture, voice, arm, seed, not first)
            warm.add(arm)
            t1 = time.perf_counter()
            if not os.environ.get("T1966_NO_FRAMES"):  # the picture reads take the mp4; no raw frames file
                tmp = ROOT / f"frames-{arm}-s{seed}.tmp.npy"
                np.save(tmp, frames)
                tmp.rename(ROOT / f"frames-{arm}-s{seed}.npy")
            row = {"kind": "clip", **row, "save_s": round(time.perf_counter() - t1, 2), **_export(result, arm, seed)}
            _append(row)
            done.write_text(json.dumps(row))
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").touch()
    _append({"kind": "done", "total_s": round(time.perf_counter() - t0, 1)})


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1949(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1949 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
