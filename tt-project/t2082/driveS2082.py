# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Task 2082: task 2080's job A driver with the request inputs chosen per clip (see ARMS). Task 2080, job A: job 432's request (hedgehog first + last picture, 243 frames, 1344x768) on two other models,
the frames kept as the pipeline returns them (yuv420), to read the 17-frame flicker in raw frames.

  T2082_MODEL=hf : HyperFlow 8 forwards as served, task 1785's form (tt-project/t1785/drive1785.py, MODEL hf, MODE ref):
                   MiniMaxH3TurboPipeline, task ref2va (transformer_ref), adapter minimax_h3_hyperflow_8step_v1.0,
                   video_shift 12.0, audio_shift 3.0, dit_fsdp on. References in job 432's order: first picture
                   (anchor first), last picture (anchor last), voice.wav. Seeds T2082_SEEDS (42,43,44), each later seed
                   only if it fits. Kept: frames/hf8-s<seed>.yuv, sound/hf8-s<seed>-raw.wav (+ -raw.npy), a row.
  T2082_MODEL=lx : LightX2V 4 forwards as served (tt-project/t2065/drive2065.py, stack ours): MiniMaxH3TurboPipeline,
                   task t2va (it serves fl2va: image= and last_image=), adapter fl2v turbo 4step v1.3, dit_fsdp off,
                   no voice, seed 42. Kept: frames/lx4-s42.yuv, a row. No sound file.

No warm clip. A clip whose files and row are on disk is skipped, so a resend resumes. A weight leaf the cache lacks is
built into the task's own cache only (T2082_OWN), tensor by tensor, so a resend goes on with the build
(drive1785.py's `_publish_resumable`). Nothing is written into the tree. From tt-project/t2073/drive2073.py.
"""

import faulthandler
import hashlib
import json
import os
import shutil
import signal
import sys
import threading
import time
import wave as wavelib
from pathlib import Path

import _thread
import numpy as np
import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

MODEL = os.environ.get("T2082_MODEL", "hf")
assert MODEL == "hf", MODEL
OUT = Path(os.environ.get("T2082_OUT", "t2082-out"))
IN = Path(os.environ.get("T2082_IN", "/home/smarton/fasth3/data/t2082/in"))  # task 1785's inputs, the lowered voice
FX = Path("/home/smarton/fasth3/data/flash-fl-voice-packet/fixture")  # job 432's inputs
OWN = Path(os.environ.get("T2082_OWN", "/home/smarton/fasth3/data/t2082"))  # leaves are written under this folder only
ADAPTERS = "/home/smarton/models/lightx2v-h3-turbo/"
KIND = {
    "hf": dict(
        prefix="hf8",
        label="HyperFlow 8",
        forwards=8,
        task="ref2va",
        parts=("transformer_ref", "text_encoder", "vae", "audio_vae"),
        adapter=ADAPTERS + "minimax_h3_hyperflow_8step_v1.0.safetensors",
        build=dict(lora_strength=1.0, video_shift=12.0, audio_shift=3.0, dit_fsdp=True),
        shifts=(12.0, 3.0),
        refs=("first", "last", "voice"),
        seeds="42,43,44",
        sound=True,
    ),
    "lx": dict(
        prefix="lx4",
        label="LightX2V 4",
        forwards=4,
        task="t2va",
        parts=("transformer", "text_encoder", "vae", "audio_vae"),
        adapter=ADAPTERS + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
        build=dict(lora_strength=1.0, dit_fsdp=False),
        shifts=(6.0, 3.0),
        refs=("first", "last"),
        seeds="42",
        sound=False,
    ),
}[MODEL]
ADAPTER = os.environ.get("T2082_ADAPTER") or KIND["adapter"]
J432 = dict(first=FX / "anchor-first.png", last=FX / "anchor-last.png", voice=FX / "voice.wav", prompt=FX / "prompt-served.txt")
K1785 = dict(first=IN / "ex4-first.png", last=IN / "ex4-last.png", voice=IN / "voiceA.wav", prompt=IN / "prompt-1785.txt")
_PICS_1785 = dict(first=K1785["first"], last=K1785["last"])
_PICS_432 = dict(first=J432["first"], last=J432["last"])
ARMS = {  # one request input changed at a time, from each side
    "J": (J432, "job 432's request unchanged"),
    "K": (K1785, "task 1785's request as it was"),
    "P": ({**J432, "prompt": K1785["prompt"]}, "job 432's request, only the prompt swapped to task 1785's (one speaker)"),
    "L": ({**J432, "voice": IN / "voice-m6p4.wav"}, "job 432's request, only voice.wav lowered by 6.4 dB"),
    "V": ({**J432, "voice": K1785["voice"]}, "job 432's request, only the voice file swapped to task 1785's (voice A)"),
    "E": ({**J432, **_PICS_1785}, "job 432's request, only the two pictures swapped to task 1785's encode"),
    "Kp": ({**K1785, "prompt": J432["prompt"]}, "task 1785's request, only the prompt swapped to job 432's (two speakers)"),
    "Kl": ({**K1785, "voice": J432["voice"]}, "task 1785's request, only the voice swapped to job 432's voice.wav"),
    "Ke": ({**K1785, **_PICS_432}, "task 1785's request, only the two pictures swapped to job 432's encode"),
    # update of 16:56 PST: does our tree show the 17-frame step without the voice?
    "N": ({**J432, "voice": None}, "job 432's request with the voice removed (first + last pictures only)"),
    # spare job: what in the two-speaker prompt loses the voice (scratch/mkprompts.py); pictures and voice are job 432's
    "Q1": ({**J432, "prompt": IN / "prompt-432-hedgehog-only.txt"}, "job 432's request, its prompt with only the hedgehog's line (one speaker)"),
    "Q2": ({**J432, "prompt": IN / "prompt-432-rabbit-only.txt"}, "job 432's request, its prompt with only the rabbit's line (one speaker)"),
    "Q3": ({**J432, "prompt": IN / "prompt-432-calm.txt"}, "job 432's request, its prompt with both lines said 'clearly, in a calm voice'"),
    "Q4": ({**J432, "prompt": IN / "prompt-1785-two.txt"}, "job 432's request, task 1785's prompt with a second speaker added"),
    "Q5": ({**J432, "prompt": IN / "prompt-1785-cheerful.txt"}, "job 432's request, task 1785's prompt said 'cheerfully'"),
    # task 2088: one thing of arm Q4's prompt changed toward arm Q3's (../t2088/scratch/mkprompts2088.py)
    "R1": ({**J432, "prompt": IN / "prompt-split-scene.txt"}, "arm Q4 with job 432's long scene description"),
    "R1m": ({**J432, "prompt": IN / "prompt-split-scene-nomusic.txt"}, "arm R1 with arm Q4's closing sentence kept ('no music')"),
    "R2": ({**J432, "prompt": IN / "prompt-split-words.txt"}, "arm Q4 with both spoken lines longer (13 and 10 words)"),
    "R3": ({**J432, "prompt": IN / "prompt-split-order.txt"}, "arm Q4 with the two speakers in the other order"),
}
# a clip is (arm, seed); T2082_CLIPS = "K:42,P:42,..."
SEEDS = [(c.split(":")[0], int(c.split(":")[1])) for c in os.environ.get("T2082_CLIPS", "K:42").split(",") if c]
assert all(a in ARMS for a, _ in SEEDS), SEEDS
FRAMES = int(os.environ.get("T2082_FRAMES", "243"))
JOB = os.environ.get("T2082_JOB", "x")
DEADLINE = float(os.environ.get("T2082_DEADLINE", "0") or 0) or time.time() + 500
STOP_FILE = Path(os.environ.get("T2082_STOP_FILE") or (OUT / "stop-request"))
FIRST_NEED_S = float(os.environ.get("T2082_FIRST_NEED_S", "150"))  # the process's first clip is cold (kernels, programs)
AUDIO_EAGER = os.environ.get("T2082_AUDIO_EAGER", "0") == "1"  # drive1785.py's setting for its HyperFlow cells
WIDTH, HEIGHT, FPS, FORWARDS = 1344, 768, 24, KIND["forwards"]
V6_NOISE = {"cond_anchor": "d53b5df415da332cd106", "video": "86f4a49fd5b0211e64e8", "audio": "0373310fab9b8f55dd36"}
KEEP_LOG = ("low-res", "sampler:", "does not run", "Cache does not exist", "Writing cache", "dit_fsdp", "bucket")
KEY_PREFIXES = ("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_", "TT_METAL_", "T2082_")
_MESHES = GALAXY_MESHES[:1]
_STOP = {"armed": True, "why": None}
_DRAWS = []
_LEAVES = []


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    global DEADLINE
    DEADLINE = 0.0
    if _STOP["why"] is None:
        _STOP["why"] = f"signal {signum}"
    if _STOP["armed"]:
        raise KeyboardInterrupt(_STOP["why"])


def _watch_stop_file():
    while True:
        if _STOP["armed"] and STOP_FILE.exists():
            if _STOP["why"] is None:
                _STOP["why"] = "stop file"
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:
                _thread.interrupt_main()
            time.sleep(2.0)
        time.sleep(0.1)


def _left():
    return DEADLINE - time.time()


def _say(text):
    print(f"T2082 {time.strftime('%H:%M:%S')} {text}", flush=True)


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _file_pin(path):
    if not path:
        return {"path": None, "sha256": None}
    try:
        return {"path": str(path), "sha256": _sha256_file(path)}
    except OSError as e:
        return {"path": str(path), "sha256": None, "error": f"{type(e).__name__}: {e}"[:200]}


def _settings():  # the model's keys the request runs under, read by name at the request
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(KEY_PREFIXES)}


def _plain(v):
    if isinstance(v, (bool, int, float, str, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return repr(v)[:200]


def _sha20(t):  # the first render's rule (drive1842.py): the tensor's own bytes, 20 hex
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


def _hook_noise(pm):
    """Record the hashes of every start-noise draw (`draw_request_latents`): the draw itself is unchanged."""
    orig = pm.draw_request_latents
    if getattr(orig, "_t2082", False):
        return

    def draw(generator, *args, **kwargs):
        out = orig(generator, *args, **kwargs)
        rec = {"thread": threading.current_thread().name}
        try:
            rec["cond_anchor"] = _sha20(out[0]) if out[0] is not None else None
            rec["video"] = _sha20(out[1])
            rec["audio"] = _sha20(out[2])
            rec["shapes"] = [list(x.shape) if x is not None else None for x in out[:3]]
        except Exception as e:  # a hash that cannot be taken never fails a clip
            rec["error"] = f"{type(e).__name__}: {e}"[:200]
        _DRAWS.append(rec)
        return out

    draw._t2082 = True
    pm.draw_request_latents = draw


def _request_noise(draws):
    for rec in draws:
        if rec.get("cond_anchor"):
            return {k: rec.get(k) for k in ("cond_anchor", "video", "audio")}
    for rec in draws:
        return {k: rec.get(k) for k in ("cond_anchor", "video", "audio")}
    return {}


def _refs(first, last, voice):  # job 432's request (drive2073.py `_refs`, REFS_432)
    from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio

    pics = [MiniMaxH3Reference(image=first, anchor="first"), MiniMaxH3Reference(image=last, anchor="last")]
    if voice is None:  # arm N: the same ref2va pipeline, no voice reference (as drive2080.py arm nv)
        return pics
    wave_, rate = decode_reference_audio(str(voice))  # (channels, samples), the file's own rate
    return pics + [MiniMaxH3Reference(audio=wave_, sample_rate=rate)]


def _forget(pipeline):  # kept prompt and picture encodes are cleared before every clip (as drive2073.py)
    done = []
    for name in ("_prompt_reuse", "_keyframe_reuse", "_reference_rows"):
        store = getattr(pipeline, name, None)
        if hasattr(store, "clear"):
            store.clear()
            done.append(name)
    return done


def _serve_ladder(pipeline):  # serving's rung rule for a bucketed job (task 2052's), as drive2073.py has it
    try:
        ladder, sp, step = pipeline.bucket_ladder, pipeline.sp_factor, 2048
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
    except Exception as e:
        return f"not read: {type(e).__name__}: {e}"[:200]


# ---- a missing weight leaf: built in the task's own cache only, and a resend goes on (drive1785.py) --------------------

_PUBLISH_TREE = None


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    from models.tt_dit.utils import cache as c

    cache_dir = Path(cache_dir)
    own = OWN.resolve()
    parent = cache_dir.parent.resolve()
    if own != parent and own not in parent.parents:
        raise RuntimeError(f"t2082 writes no cache leaf outside {own}: {cache_dir}")
    if cache_dir.is_symlink():
        raise RuntimeError(f"t2082 writes no cache leaf through a link into another task's cache: {cache_dir}")
    t0 = time.time()
    if _save_overridden(tt_model):
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("build deadline: under 60 s left before a leaf the tree writes in one go")
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"event": "leaf_built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1)}
        _LEAVES.append(rec)
        _append(OUT / "build.jsonl", {"job": JOB, **rec})
        _say(f"build {rec}")
        return
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t2082-staging"
    part = staging / "_part"
    part.mkdir(parents=True, exist_ok=True)
    params = list(c._walk_parameters(tt_model))
    wrote, had, size = 0, 0, 0
    for name, p in params:
        f = staging / f"{name}.tensorbin"
        if f.exists():
            had += 1
            continue
        if time.time() + 10 > DEADLINE:
            rec = {"event": "build_stopped", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote}
            rec.update(gb=round(size / 1e9, 2), seconds=round(time.time() - t0, 1))
            _append(OUT / "build.jsonl", {"job": JOB, **rec})
            _say(f"build {rec}")
            raise KeyboardInterrupt(
                f"build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on"
            )
        tmp = part / f"{name}.tensorbin"
        tmp.unlink(missing_ok=True)
        p.save(tmp)
        size += tmp.stat().st_size
        os.rename(tmp, f)
        wrote += 1
    shutil.rmtree(part)
    manifest = {"format": c.CACHE_FORMAT}
    if key is not None:
        parameters = c._structure(tt_model)
        for name, spec in parameters.items():
            spec["bytes"] = (staging / f"{name}.tensorbin").stat().st_size
        manifest |= {"content_key": key, "parameters": parameters}
    (staging / c.CACHE_DICT_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    try:
        os.rename(staging, cache_dir)
    except OSError:  # an incomplete leaf sits there (load_model found it unusable): swap, as the tree does
        with c._leaf_lock(cache_dir):
            c._swap_into_place(staging, cache_dir)
        shutil.rmtree(staging, ignore_errors=True)
    rec = {"event": "leaf_built", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote}
    rec.update(gb=round(size / 1e9, 2), seconds=round(time.time() - t0, 1))
    _LEAVES.append(rec)
    _append(OUT / "build.jsonl", {"job": JOB, **rec})
    _say(f"build {rec}")


def _build(mesh_device):
    global _PUBLISH_TREE
    import ttnn  # noqa: F401  (before the pipeline modules, as the first render's driver)

    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
    from models.tt_dit.utils import cache

    if _PUBLISH_TREE is None:
        _PUBLISH_TREE = cache._publish_cache
        cache._publish_cache = _publish_resumable
    try:
        _hook_noise(pm)
    except Exception as e:  # the hashes are a record, never a reason to fail
        _say(f"noise hook not set: {type(e).__name__}: {e}")
    pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        vae_output_type="yuv420",
        warmup=False,
        weights_dir=weights_dir(*KIND["parts"]),
        task=KIND["task"],
        lora_path=str(ADAPTER),
        **KIND["build"],
    )
    hyperflow = getattr(pipeline, "hyperflow", None)
    if MODEL == "hf":
        assert hyperflow is not None, "the adapter was not taken as HyperFlow"
        if AUDIO_EAGER:  # drive1785.py (drive1663.py's setting): the sound decode runs untraced
            pipeline._warming_audio_trace, pipeline.trace_audio = True, False
    else:
        assert hyperflow is None, "the LightX2V adapter was taken as HyperFlow"
    tree = Path(pm.__file__).resolve().parents[4]
    try:
        commit = (tree / "TREE_COMMIT").read_text().strip()
    except OSError as e:
        commit = f"unread: {type(e).__name__}"
    shifts = (getattr(pipeline, "video_shift", None), getattr(pipeline, "audio_shift", None))
    pins = {
        "pm_file": pm.__file__,
        "ttnn_file": getattr(ttnn, "__file__", ""),
        "pipeline_class": f"{type(pipeline).__module__}.{type(pipeline).__qualname__}",
        "tree": str(tree),
        "tree_commit": commit,
        "tree_is_the_job_s": str(tree) == os.environ.get("T2082_TREE", ""),
        "create_kwargs": {"task": KIND["task"], "vae_output_type": "yuv420", "warmup": False, **KIND["build"]},
        "weights_parts": list(KIND["parts"]),
        "adapter": str(ADAPTER),
        "adapter_digest": _plain(getattr(pipeline, "_lora_digest", None)),
        "shifts": _plain(shifts),
        "shifts_expected": list(KIND["shifts"]),
        "shifts_ok": tuple(shifts) == tuple(KIND["shifts"]),
        "dit_fsdp": _plain(getattr(pipeline, "dit_fsdp", None)),
        "transformer_subfolder": _plain(getattr(pipeline, "transformer_subfolder", None)),
        "hyperflow": None
        if hyperflow is None
        else {k: _plain(getattr(hyperflow, k, None)) for k in ("version", "gate", "sigmas", "tasks", "subfolders")},
        "trace_audio": _plain(getattr(pipeline, "trace_audio", None)),
        "audio_eager_set_by_driver": bool(MODEL == "hf" and AUDIO_EAGER),
        "facts": {
            k: _plain(getattr(pipeline, k, None)) for k in ("trace_denoise", "bucket_denoise", "dynamic_length")
        },
    }
    return pipeline, pins, _serve_ladder(pipeline)


def _render(pipeline, prompt, pics, refs, seed):
    steps, lines = [], []

    def on_event(ev):
        if type(ev).__name__ == "DenoiseStep":
            steps.append({"step": ev.step, "total": ev.total, "sigma": round(float(ev.sigma), 5)})

    def sink(message):
        text = message.record["message"]
        if len(lines) < 40 and any(k in text for k in KEEP_LOG):
            lines.append(text[:500])

    forgot = _forget(pipeline)
    del _DRAWS[:]
    settings = _settings()
    kw = dict(seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES)
    kw.update(height=HEIGHT, width=WIDTH)
    handle = logger.add(sink, level="INFO")
    t0 = time.time()
    try:
        if MODEL == "hf":
            out = pipeline(prompt, references=refs, **kw)
        else:
            out = pipeline(prompt, image=pics[0], last_image=pics[1], **kw)
        video = out.video
        video = video.result() if hasattr(video, "result") else video
    finally:
        t1 = time.time()
        logger.remove(handle)
    draws = list(_DRAWS)
    seq = getattr(pipeline, "last_seq_len", None)
    return {
        "out": out,
        "video": np.ascontiguousarray(video),
        "call_s": round(t1 - t0, 3),
        "steps": steps,
        "forwards_seen": len(steps),
        "noise": _request_noise(draws),
        "noise_draws": draws,
        "log_lines": lines,
        "settings": settings,
        "forgot": forgot,
        "padded": getattr(seq, "padded", None),
        "logical": getattr(seq, "logical", None),
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
    }


def _pcm(audio):
    """The pipeline's sound as int16 (samples, channels): clip to [-1, 1] and scale, nothing else (drive2073.py)."""
    wave = audio[0] if isinstance(audio, (list, tuple)) or getattr(audio, "ndim", 0) == 3 else audio
    a = wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave, dtype=np.float32)
    a = np.atleast_2d(a)
    if a.shape[0] > 8:  # (samples, channels)
        a = a.T
    return a, (np.clip(np.nan_to_num(a), -1.0, 1.0) * 32767.0).astype("<i2").T


def _write_wav(pcm, rate, path):
    with wavelib.open(str(path), "wb") as f:
        f.setnchannels(pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(np.ascontiguousarray(pcm).tobytes())


def _name(seed):  # seed is a clip here: (arm, seed)
    return f"hf8-swap-{seed[0]}-s{seed[1]}"


def _raw_path(seed):
    return OUT / "frames" / f"{_name(seed)}.yuv"


def _wav_path(seed):
    return OUT / "sound" / f"{_name(seed)}-raw.wav"


def _has_row(seed):
    try:
        for line in (OUT / "rows.jsonl").read_text().splitlines():
            if line.strip() and json.loads(line).get("name") == _name(seed):
                return True
    except (OSError, ValueError):
        pass
    return False


def _on_disk(seed):
    raw = _raw_path(seed)
    ok = raw.exists() and raw.stat().st_size == FRAMES * (HEIGHT * 3 // 2) * WIDTH and _has_row(seed)
    if ok and KIND["sound"] and seed[0] != "N":  # arm N: the sound is kept when returned, never required
        ok = _wav_path(seed).exists() and _wav_path(seed).stat().st_size > 44
    return ok


def _save(seed, video, out):
    files, t = {}, time.time()
    (OUT / "frames").mkdir(exist_ok=True)
    raw = _raw_path(seed)
    video.tofile(str(raw) + ".tmp")
    os.replace(str(raw) + ".tmp", raw)
    files["raw"] = str(raw)
    files["raw_bytes"] = raw.stat().st_size
    files["raw_layout"] = f"yuv420 planar, {FRAMES} frames of {WIDTH}x{HEIGHT} ({HEIGHT * 3 // 2} rows a frame), uint8"
    if KIND["sound"] and (seed[0] != "N" or getattr(out, "audio", None) is not None):
        (OUT / "sound").mkdir(exist_ok=True)
        wav = _wav_path(seed)
        rate = int(out.sampling_rate)
        a, pcm = _pcm(out.audio)
        np.save(str(wav)[:-4] + ".npy", a)  # the float samples exactly as returned
        _write_wav(pcm, rate, str(wav) + ".tmp")
        os.replace(str(wav) + ".tmp", wav)
        files.update(
            wav=str(wav),
            wav_sha256=_sha256_file(wav),
            wav_is="the pipeline's samples, clipped to [-1, 1], as int16; no export, no level change",
            audio_npy=str(wav)[:-4] + ".npy",
            audio_shape=list(a.shape),
            audio_dtype=str(a.dtype),
            sampling_rate=rate,
            sound_s=round(a.shape[1] / rate, 4),
            sound_peak=round(float(np.abs(a).max()), 4) if a.size else None,
            sound_over_1=int((np.abs(a) > 1.0).sum()),
        )
    else:
        files["sound"] = "none returned by the pipeline (arm N)"
    files["save_s"] = round(time.time() - t, 3)
    return files


def _clip(pipeline, seed, prompt, pics, refs, ctx, state):
    name = _name(seed)
    need = (FIRST_NEED_S if state["calls"] == 0 else state["last_s"]) + 40.0
    if _left() < need:
        raise OutOfTime(f"{_left():.0f} s left, clip {name} needs {need:.0f} s")
    _say(f"clip {name} starts, {_left():.0f} s left")
    leaves_before = len(_LEAVES)
    r = _render(pipeline, prompt, pics, refs, seed[1])
    state["calls"] += 1
    video, out = r.pop("video"), r.pop("out")
    _STOP["armed"] = False  # a stop request now waits for the clip's files and row (seconds), then ends the job
    try:
        assert video.dtype == np.uint8 and video.shape == (FRAMES, HEIGHT * 3 // 2, WIDTH), (video.dtype, video.shape)
        files = _save(seed, video, out)
        row = {
            "name": name,
            "model": KIND["label"],
            "task": KIND["task"],
            "references": [r for r in KIND["refs"] if r != "voice" or seed[0] != "N"],
            "arm": seed[0],
            "request": ctx["request"],
            "seed": seed[1],
            "frames": FRAMES,
            "size": [WIDTH, HEIGHT],
            "fps": FPS,
            "fps_out": _plain(getattr(out, "fps", None)),
            "forwards": FORWARDS,
            "num_inference_steps": FORWARDS + 1,
            "job": JOB,
            "box": "blx04",
            "calls_before": state["calls"] - 1,
            "warm_clip": "none",
            "leaves_built_in_this_clip": _LEAVES[leaves_before:],
            "leaves_built_in_this_process": list(_LEAVES),
            **r,
            "noise_job_432": dict(V6_NOISE),
            "noise_matches_job_432": bool(r["noise"]) and all(r["noise"].get(k) == v for k, v in V6_NOISE.items()),
            "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
            "luma": [
                round(float(v), 3)
                for v in (lambda m: (m.min(), m.mean(), m.max()))(video[:, :HEIGHT, :].mean(axis=(1, 2)))
            ],
            **files,
            **ctx["pins"],
            "ladder_rungs": len(ctx["ladder"]) if isinstance(ctx["ladder"], list) else ctx["ladder"],
            "inputs": ctx["inputs"],
            "pictures": ctx["pictures"],
            "prompt_sha256": ctx["prompt_sha256"],
            "prompt_chars": ctx["prompt_chars"],
            "driver": ctx["driver"],
            "env_yaml": ctx["env_yaml"],
            "aiclk_line": os.environ.get("T2082_AICLK", ""),
            "load_s": ctx["load_s"],
        }
        _append(OUT / "rows.jsonl", row)
    finally:
        _STOP["armed"] = True
    state["last_s"] = r["call_s"] + files["save_s"]
    keys = "name arm seed job call_s forwards_seen steps padded logical noise noise_matches_job_432 frames_sha256 raw"
    keys += " wav wav_sha256 sampling_rate audio_shape sound_peak shifts dit_fsdp tree_commit save_s"
    print("T2082 ROW " + json.dumps({k: row.get(k) for k in keys.split()}), flush=True)
    if _STOP["why"]:
        raise OutOfTime(f"{_STOP['why']} during the save of {name}")


def _run(mesh_device):
    todo = [s for s in SEEDS if not _on_disk(s)]
    _say(f"model {MODEL} ({KIND['label']}), seeds {SEEDS}, to do {todo}, {_left():.0f} s left, job {JOB}")
    if not todo:
        (OUT / "done").write_text("all on disk\n")
        return
    inputs = {a: {k: _file_pin(v) for k, v in ARMS[a][0].items() if v is not None} for a in sorted({a for a, _ in SEEDS})}
    for a, pins_ in inputs.items():
        assert all(p["sha256"] for p in pins_.values()), (a, pins_)
    t0 = time.time()
    pipeline, pins, ladder = _build(mesh_device)
    load_s = round(time.time() - t0, 1)
    ctx = {
        "pins": pins,
        "ladder": ladder,
        "inputs": inputs,
        "pictures": {"size": [WIDTH, HEIGHT], "fit": "none: both are 1344x768 as stored"},
        "driver": _file_pin(Path(__file__).resolve()),
        "env_yaml": _file_pin(os.environ.get("T2082_ENV_YAML", "")),
        "load_s": load_s,
    }
    setup = {"job": JOB, "model": MODEL, "clips": [list(c) for c in SEEDS], "todo": [list(c) for c in todo], "load_s": load_s, **pins}
    setup.update(settings=_settings(), mesh=str(mesh_device.shape), driver=ctx["driver"], inputs=inputs)
    setup.update(leaves_built=list(_LEAVES), ladder=ladder)
    _append(OUT / "setup.jsonl", setup)
    _say(f"load {load_s} s, tree {pins['tree_commit'][:12]}, shifts {pins['shifts']} ok {pins['shifts_ok']}, "
         f"fsdp {pins['dit_fsdp']}, leaves built {len(_LEAVES)}, {_left():.0f} s left")
    state = {"calls": 0, "last_s": 60.0}
    for seed in todo:
        paths, what = ARMS[seed[0]]
        # both projects' prompt rule gives the same text here (no "Generated video:" marker in either file)
        prompt = Path(paths["prompt"]).read_text().split("Generated video:", 1)[-1].strip()
        first = Image.open(paths["first"]).convert("RGB")
        last = Image.open(paths["last"]).convert("RGB")
        # the pictures are 1344x768 already, so no fit runs (the pipeline's own fit would not change them)
        assert first.size == (WIDTH, HEIGHT) and last.size == (WIDTH, HEIGHT), (first.size, last.size)
        ctx.update(inputs=inputs[seed[0]], request=what, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        ctx["prompt_chars"] = len(prompt)
        refs = _refs(first, last, paths["voice"])  # the voice is decoded fresh for every clip (as drive1785.py)
        _clip(pipeline, seed, prompt, (first, last), refs, ctx, state)
    if all(_on_disk(s) for s in SEEDS):
        (OUT / "done").write_text(f"{JOB}\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_s2082(mesh_device, reset_seeds):
    for _s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(_s, _term)
    faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
    threading.Thread(target=_watch_stop_file, daemon=True).start()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stopped").unlink(missing_ok=True)
    (OUT / "done").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        _STOP["armed"] = False
        (OUT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        _say(f"stopped: {type(e).__name__}: {e}")
    finally:
        _STOP["armed"] = False
