# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Task 2073: the C2S pair on HyperFlow-Flash, first + last picture with a voice, both arms in one process.

  control : MINIMAX_H3_FLASH_C2S is not in the environment
  coarse  : MINIMAX_H3_FLASH_C2S=coarse is in os.environ around that arm's requests only, and removed afterwards

Task ref2va, 6 forwards (num_inference_steps 7), 1344x768, one model load, the same seed (so the same start noise)
for both arms. Arms run as blocks: an unsaved warm clip (seed T2073_WARM_SEED), then the seed T2073_SEED clip, saved
as <arm>-s<seed>.mp4 WITH SOUND (AAC), <arm>-s<seed>.wav (the raw sound, int16) and <arm>-s<seed>.json (the row).
A clip whose json exists is skipped, so a job resumes; an arm whose clip is on disk gets no warm clip.

Kept outside the tree (no file is written into it). From tt-project/t2058/drive2058.py (its Flash ref2va path) and
the first render's noise hook (flash-fl-voice-packet/kit/drive1842.py). Settings are read by name (T2073_*).
"""

import contextlib
import faulthandler
import hashlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import wave as wavelib
from glob import glob
from pathlib import Path

import _thread
import numpy as np
import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

OUT = Path(os.environ.get("T2073_OUT", "t2073-out"))
IN = Path(os.environ.get("T2073_IN", "/home/smarton/fasth3/data/flash-fl-voice-packet/fixture"))
ARMS = [a for a in os.environ.get("T2073_ARMS", "control,level,ownlen,clamp,bind").split(",") if a]
FRAMES = int(os.environ.get("T2073_FRAMES", "243"))
SEED = int(os.environ.get("T2073_SEED", "42"))
WARM_SEED = int(os.environ.get("T2073_WARM_SEED", "41"))
JOB = os.environ.get("T2073_JOB", "x")
DEADLINE = float(os.environ.get("T2073_DEADLINE", "0") or 0) or time.time() + 500
STOP_FILE = Path(os.environ.get("T2073_STOP_FILE") or (OUT / "stop-request"))
V6_META = os.environ.get("T2073_V6_META", "/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/meta.json")
WARM_NEED_S = float(os.environ.get("T2073_WARM_NEED_S", "150"))  # a cold clip of an arm (kernels, programs)
KEEP_RAW = os.environ.get("T2073_RAW", "1") == "1"  # the frames as the pipeline gave them (yuv420, 376 MB a clip)
WIDTH, HEIGHT, FPS, FORWARDS, TASK = 1344, 768, 24, 6, "ref2va"
SOUND_KEYS = (
    "MINIMAX_H3_FLASH_AUDIO_LEVEL",
    "MINIMAX_H3_FLASH_AUDIO_LIMIT",
    "MINIMAX_H3_FLASH_VOICE_OWN_LENGTH",
    "MINIMAX_H3_PROMPT_KEYFRAMES",  # phase voice1, arm nokf
)
LEVEL_DB = os.environ.get("T2073_LEVEL_DB", "-18.3")
ARM_KEYS = {
    "control": {},
    "ownlen": {"MINIMAX_H3_FLASH_VOICE_OWN_LENGTH": "1"},
    "level": {"MINIMAX_H3_FLASH_AUDIO_LEVEL": LEVEL_DB},
    "clamp": {"MINIMAX_H3_FLASH_AUDIO_LIMIT": "off"},  # the authors' hard clamp, no peak scale
    "bind": {},
    # phase voice1 (where the voice is lost): the arms differ in their reference list (ARM_REFS), not in a sound key
    "both": {},
    "plain": {},
    "first": {},
    "last": {},
    "plainboth": {},
    "nokf": {"MINIMAX_H3_PROMPT_KEYFRAMES": "0"},
    # phase f8 (step 4): job 432's request at the card's 8 forwards (ARM_FORWARDS), seeds 42-44, and its no-voice twin
    "f8": {},
    "f8nv": {},
    "f8b": {},
    "f8c": {},  # both anchors + voice, the anchors left out of the prompt encode
}  # the sound keys in os.environ for the arm's requests (every other sound key is out of it)
# The card's line that ties a voice to a speaker, added after the served prompt for the arm `bind`.
# The reference list of an arm, in request order: "first" / "last" are anchored pictures (job 432's form), "plain" is
# the first picture as a plain picture reference (the authors' supported voice form: picture + voice), "voice" the voice.
ARM_REFS = {
    "plain": ("plain", "voice"),
    "first": ("first", "voice"),
    "last": ("last", "voice"),
    "plainboth": ("plain", "first", "last", "voice"),
    "f8nv": ("first", "last"),
}
ARM_FORWARDS = {"f8": 8, "f8nv": 8, "f8b": 8, "f8c": 8}  # every other arm: FORWARDS
ARM_SEED = {"f8b": 43, "f8c": 44}  # every other arm: SEED
REFS_432 = ("first", "last", "voice")  # every other arm: job 432's request
ARM_KIND = {
    "plain": "plain picture (the first picture) with a voice: the authors' supported voice form on this scene",
    "first": "first picture (anchor) with a voice",
    "last": "last picture (anchor) with a voice",
    "plainboth": "plain picture (the first picture) + first + last picture with a voice",
    "nokf": "first + last picture with a voice, the pictures left out of the prompt encode",
}
ARM_PROMPT_TAIL = {"bind": " <Audio 1> is the voice-timbre reference for the hedgehog."}
# The first render's start-noise hashes (task 1870, v6/dump/meta.json), used when T2073_V6_META cannot be read.
V6_NOISE = {"cond_anchor": "d53b5df415da332cd106", "video": "86f4a49fd5b0211e64e8", "audio": "0373310fab9b8f55dd36"}
KEEP_LOG = ("low-res first stage", "C2S", "does not run")
# The settings a request runs under, read by name at the request.
NAMES = (
    "MINIMAX_H3_FLASH_C2S "
    + " ".join(SOUND_KEYS)
    + " MINIMAX_H3_FLASH_STEPS_JOB MINIMAX_H3_LOWRES_STEPS H3_SOL_ATTN MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED "
    "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_LORA_STRENGTH "
    "MINIMAX_H3_FLASH_PATH MINIMAX_H3_MODEL_PATH TT_METAL_HOME TT_DIT_CACHE_DIR TT_METAL_OPERATION_TIMEOUT_SECONDS"
).split()
INPUTS = {"first": "anchor-first.png", "last": "anchor-last.png", "voice": "voice.wav", "prompt": "prompt-served.txt"}
_MESHES = GALAXY_MESHES[:1]
_STOP = {"armed": True, "why": None}
_DRAWS = []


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


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:6]:
        key, _, rest = line.partition(":")
        mem[key] = int(rest.split()[0]) // 1024
    clk = []
    for p in glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            clk.append(int(Path(p).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return {
        "box": "blx04",
        "load1": os.getloadavg()[0],
        "mem_available_mb": mem.get("MemAvailable"),
        "mem_free_mb": mem.get("MemFree"),
        "aiclk_min": min(clk) if clk else None,
        "aiclk_max": max(clk) if clk else None,
    }


def _host_state():  # fasth3_ab.py, copied beside this file (load and free memory as the A/B tables have them)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import fasth3_ab

        return fasth3_ab.host_state()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    finally:
        sys.path.pop(0)


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _say(text):
    print(f"T2073 {time.strftime('%H:%M:%S')} {text}", flush=True)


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


def _settings():
    return {k: os.environ.get(k) for k in NAMES}


def _expected_noise():
    try:
        noise = json.loads(Path(V6_META).read_text())["noise"]
        return {k: noise[k] for k in ("cond_anchor", "video", "audio")}, V6_META
    except Exception as e:
        return dict(V6_NOISE), f"built-in (task 1870 v6; {V6_META} not read: {type(e).__name__})"


def _sha20(t):  # the first render's rule (drive1842.py): the tensor's own bytes, 20 hex
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()[:20]


def _hook_noise(pm):
    """Record the hashes of every start-noise draw (`draw_request_latents`): the draw itself is unchanged."""
    orig = pm.draw_request_latents
    if getattr(orig, "_t2073", False):
        return

    def draw(generator, *args, **kwargs):
        out = orig(generator, *args, **kwargs)
        t = time.perf_counter()
        rec = {"thread": threading.current_thread().name}
        try:
            rec["cond_anchor"] = _sha20(out[0]) if out[0] is not None else None
            rec["video"] = _sha20(out[1])
            rec["audio"] = _sha20(out[2])
            rec["shapes"] = [list(x.shape) if x is not None else None for x in out[:3]]
        except Exception as e:  # a hash that cannot be taken never fails a clip
            rec["error"] = f"{type(e).__name__}: {e}"[:200]
        rec["hash_s"] = round(time.perf_counter() - t, 3)
        _DRAWS.append(rec)
        return out

    draw._t2073 = True
    pm.draw_request_latents = draw


def _request_noise(draws):
    """The request's own draw among a call's draws: the one with the pictures' noise, else the first."""
    for rec in draws:
        if rec.get("cond_anchor"):
            return {k: rec.get(k) for k in ("cond_anchor", "video", "audio")}
    for rec in draws:
        return {k: rec.get(k) for k in ("cond_anchor", "video", "audio")}
    return {}


@contextlib.contextmanager
def _arm_env(arm):
    """The arm's sound keys in os.environ for the requests inside, and out of it afterwards (no arm inherits one)."""
    for k in SOUND_KEYS:
        os.environ.pop(k, None)
    os.environ.update(ARM_KEYS[arm])
    try:
        yield
    finally:
        for k in SOUND_KEYS:
            os.environ.pop(k, None)


def _refs(first, last, arm="control"):
    from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio

    wave_, rate = decode_reference_audio(str(IN / INPUTS["voice"]))  # (channels, samples), the file's own rate
    make = {
        "first": lambda: MiniMaxH3Reference(image=first, anchor="first"),
        "last": lambda: MiniMaxH3Reference(image=last, anchor="last"),
        "plain": lambda: MiniMaxH3Reference(image=first),
        "voice": lambda: MiniMaxH3Reference(audio=wave_, sample_rate=rate),
    }
    return [make[k]() for k in ARM_REFS.get(arm, REFS_432)]


def _forget(pipeline):  # kept prompt and picture encodes are cleared before every clip (as drive2058.py)
    done = []
    for name in ("_prompt_reuse", "_keyframe_reuse", "_reference_rows"):
        store = getattr(pipeline, name, None)
        if hasattr(store, "clear"):
            store.clear()
            done.append(name)
    return done


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t2073 writes no cache leaf into another task's cache: {cache_dir} lacks {key}")


def _serve_ladder(pipeline):  # serving's rung rule for a bucketed job (task 2052's), as drive2058.py has it
    ladder, sp, step = pipeline.bucket_ladder, pipeline.sp_factor, 2048
    if pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length and not step % (sp * 32):
        top = min(131072, ladder[-1])
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))
    return list(pipeline.bucket_ladder)


_AUDIO_LATENTS = {}


def _hook_audio_latents(pf):
    """Keep the audio rows the last decode got: the final audio latents of each clip (update 8443.8)."""
    import numpy

    cls = pf.MiniMaxH3FlashPipeline
    inner = cls._decode_audio

    def keep(self, *args, **kwargs):
        try:
            rows = kwargs["rows"] if "rows" in kwargs else args[1]
            counts = list(args[2:]) + [
                kwargs[k] for k in ("num_audio_latents", "num_condition_audio_rows") if k in kwargs
            ]
            _AUDIO_LATENTS.clear()
            _AUDIO_LATENTS["rows"] = rows.detach().float().cpu().numpy()
            _AUDIO_LATENTS["counts"] = numpy.asarray([int(v) for v in counts], dtype=numpy.int64)
        except Exception as error:  # the dump never breaks a render
            print(f"t2073: audio latents not kept: {error!r}", flush=True)
        return inner(self, *args, **kwargs)

    cls._decode_audio = keep


def _build(mesh_device):
    import ttnn  # noqa: F401  (before the pipeline modules, as the first render's driver)

    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
    from models.tt_dit.utils import cache

    if os.environ.get("T2073_NO_LEAF", "0") == "1":
        cache._publish_cache = _no_leaf
    _hook_noise(pm)
    _hook_audio_latents(pf)
    pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device,
        vae_output_type="yuv420",
        warmup=False,
        dit_fsdp=False,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task=TASK,
        flash_path=os.environ["T2073_FLASH"],
    )
    tree = Path(pm.__file__).resolve().parents[4]
    try:
        commit = (tree / "TREE_COMMIT").read_text().strip()
    except OSError as e:
        commit = f"unread: {type(e).__name__}"
    pins = {
        "pm_file": pm.__file__,
        "ttnn_file": getattr(ttnn, "__file__", ""),
        "pipeline_class": f"{type(pipeline).__module__}.{type(pipeline).__qualname__}",
        "tree": str(tree),
        "tree_commit": commit,
        "tree_is_the_job_s": str(tree) == os.environ.get("T2073_TREE", ""),
        "level_key_known": getattr(pf, "FLASH_AUDIO_LEVEL_ENV", None) == SOUND_KEYS[0],
    }
    return pipeline, pins, _serve_ladder(pipeline)


def _render(pipeline, prompt, refs, frames, seed, forwards=None):
    forwards = forwards or FORWARDS
    marks, steps, lines = {}, [], []

    def on_event(ev):
        now = time.time()
        what = type(ev).__name__
        if what == "DenoiseStep":
            steps.append({"step": ev.step, "total": ev.total, "sigma": float(ev.sigma), "t": now})
        elif hasattr(ev, "name"):
            marks.setdefault(f"{ev.name}:{'start' if what == 'SectionStart' else 'end'}", []).append(now)

    def sink(message):  # the pipeline's `_log` and the C2S lines are loguru INFO lines
        text = message.record["message"]
        if len(lines) < 40 and any(k in text for k in KEEP_LOG):
            lines.append(text[:500])

    forgot = _forget(pipeline)
    del _DRAWS[:]
    host, state, settings = _host(), _host_state(), _settings()
    handle = logger.add(sink, level="INFO")
    t0 = time.time()
    try:
        out = pipeline(
            prompt,
            on_event=on_event,
            references=refs,
            num_frames=frames,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=forwards + 1,
            seed=seed,
        )
        video = out.video
        video = video.result() if hasattr(video, "result") else video
    finally:
        t1 = time.time()
        logger.remove(handle)
    sections = {}
    for key, starts in marks.items():
        name, _, edge = key.rpartition(":")
        if edge == "start":
            ends = marks.get(f"{name}:end", [])
            sections[name] = [round(e - s, 3) for s, e in zip(starts, ends)]
    rel = [round(s["t"] - t0, 3) for s in steps]
    gaps = [round(b - a, 3) for a, b in zip(rel, rel[1:])]
    draws = list(_DRAWS)
    seq = getattr(pipeline, "last_seq_len", None)
    return {
        "out": out,
        "video": np.ascontiguousarray(video),
        "call_s": round(t1 - t0, 3),
        "t0": t0,
        "t1": t1,
        "sections": sections,
        "steps": [{"step": s["step"], "total": s["total"], "sigma": round(s["sigma"], 5)} for s in steps],
        "step_end_rel": rel,
        "step_gaps": gaps,
        "forward_s": round(statistics.median(gaps[1:] or gaps), 3) if gaps else None,
        "steps_seen": len(steps),
        "noise": _request_noise(draws),
        "noise_draws": draws,
        "log_lines": lines,
        "settings": settings,
        "host": host,
        "host_state": state,
        "forgot": forgot,
        "padded": getattr(seq, "padded", None),
        "logical": getattr(seq, "logical", None),
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
    }


def _write_mp4(video, path):  # the picture alone, as drive2058.py writes it (libx264 ultrafast, crf 20)
    import av

    container = av.open(str(path), mode="w", format="mp4")
    stream = container.add_stream("libx264", rate=FPS)
    stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
    stream.options = {"preset": "ultrafast", "crf": "20"}
    stream.thread_type = "AUTO"
    for plane in video:
        for packet in stream.encode(av.VideoFrame.from_ndarray(plane, format="yuv420p")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _pcm(audio):
    """The pipeline's sound as int16 (samples, channels), the first render's rule (drive1842.py `_sound`)."""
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


def _tool(name):
    return shutil.which(name, path="/usr/bin:/usr/local/bin:/bin")


def _tool_env():  # ffmpeg and ffprobe run with the system's libraries, not the build's
    return {"PATH": "/usr/bin:/usr/local/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "LC_ALL": "C"}


def _mux_ffmpeg(video_path, wav_path, path):
    """Picture stream copied, sound as AAC, the whole sound kept (no -shortest)."""
    exe = _tool("ffmpeg")
    if not exe:
        return {"tool": "ffmpeg", "ok": False, "error": "no ffmpeg on this host"}
    cmd = [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path), "-i", str(wav_path)]
    cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", "-f", "mp4", str(path)]
    t = time.time()
    try:
        done = subprocess.run(
            cmd, env=_tool_env(), capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL
        )
        ok = done.returncode == 0 and Path(path).exists() and Path(path).stat().st_size > 0
        return {
            "tool": "ffmpeg",
            "ok": ok,
            "rc": done.returncode,
            "cmd": cmd,
            "stderr": done.stderr[-400:],
            "s": round(time.time() - t, 3),
        }
    except Exception as e:
        return {"tool": "ffmpeg", "ok": False, "cmd": cmd, "error": f"{type(e).__name__}: {e}"[:300]}


def _mux_av(video_path, pcm, rate, path):
    """The same file with PyAV, when ffmpeg is not there or fails: picture packets copied, sound as AAC."""
    import av

    t = time.time()
    try:
        with av.open(str(video_path)) as src, av.open(str(path), mode="w", format="mp4") as dst:
            vin = src.streams.video[0]
            vout = dst.add_stream_from_template(vin)
            layout = "stereo" if pcm.shape[1] == 2 else "mono"
            aout = dst.add_stream("aac", rate=rate)
            aout.layout = layout
            aout.bit_rate = 192000
            for packet in src.demux(vin):
                if packet.dts is None:
                    continue
                packet.stream = vout
                dst.mux(packet)
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(pcm).reshape(1, -1), format="s16", layout=layout)
            frame.sample_rate = rate
            for packet in aout.encode(frame):
                dst.mux(packet)
            for packet in aout.encode():
                dst.mux(packet)
        return {"tool": "pyav", "ok": Path(path).stat().st_size > 0, "s": round(time.time() - t, 3)}
    except Exception as e:
        return {"tool": "pyav", "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}


def _probe(path):
    """The streams of the file: ffprobe where it is, else PyAV. ok = one picture stream and one sound stream."""
    streams, how = [], "ffprobe"
    exe = _tool("ffprobe")
    try:
        if exe:
            cmd = [exe, "-v", "error", "-show_entries"]
            cmd += ["stream=codec_type,codec_name,nb_frames,duration,sample_rate,channels,width,height,r_frame_rate"]
            cmd += ["-of", "json", str(path)]
            done = subprocess.run(
                cmd, env=_tool_env(), capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL
            )
            streams = json.loads(done.stdout).get("streams", [])
        else:
            import av

            how = "pyav"
            with av.open(str(path)) as c:
                streams = [
                    {"codec_type": s.type, "codec_name": s.codec_context.name, "nb_frames": s.frames} for s in c.streams
                ]
    except Exception as e:
        return {"how": how, "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    kinds = [s.get("codec_type") for s in streams]
    return {"how": how, "ok": kinds.count("video") == 1 and kinds.count("audio") == 1, "streams": streams}


def _save(name, video, out):
    """The clip's files in OUT: the MP4 with sound, the wav, the sound as the pipeline gave it, the raw frames."""
    files, t = {}, time.time()
    mp4, wav, silent = OUT / f"{name}.mp4", OUT / f"{name}.wav", OUT / f"{name}.video-only.mp4"
    _write_mp4(video, str(silent) + ".tmp")
    os.replace(str(silent) + ".tmp", silent)
    files["encode_s"] = round(time.time() - t, 3)
    sound = None
    try:
        rate = int(out.sampling_rate)
        a, pcm = _pcm(out.audio)
        np.save(OUT / f"{name}.audio.npy", a)
        if _AUDIO_LATENTS:
            np.savez(OUT / f"{name}.audio-latents.npz", **_AUDIO_LATENTS)
            _AUDIO_LATENTS.clear()
        _write_wav(pcm, rate, str(wav) + ".tmp")
        os.replace(str(wav) + ".tmp", wav)
        sound = (pcm, rate)
        files.update(
            wav=str(wav),
            wav_sha256=_sha256_file(wav),
            audio_shape=list(a.shape),
            sampling_rate=rate,
            sound_s=round(a.shape[1] / rate, 4),
            sound_peak=round(float(np.abs(a).max()), 4) if a.size else None,
        )
    except Exception as e:  # the picture is kept where the output has no sound in this form
        files["audio_error"] = f"{type(e).__name__}: {e}"[:300]
    mux = {"ok": False, "error": "no sound to mux"}
    if sound:
        tmp = OUT / f"{name}.mux.tmp"
        mux = _mux_ffmpeg(silent, wav, tmp)
        if not mux["ok"]:
            first = mux
            mux = _mux_av(silent, *sound, tmp)
            mux["ffmpeg_first"] = {k: first.get(k) for k in ("rc", "stderr", "error")}
        if mux["ok"]:
            os.replace(tmp, mp4)
            silent.unlink(missing_ok=True)
        else:
            tmp.unlink(missing_ok=True)
    if not mux["ok"]:  # no file with sound could be made: the picture alone takes the name, and the row says so
        os.replace(silent, mp4)
    probe = _probe(mp4)
    files.update(
        mp4=str(mp4),
        mp4_sha256=_sha256_file(mp4),
        mp4_bytes=mp4.stat().st_size,
        mux=mux,
        mp4_probe=probe,
        mp4_has_sound=bool(mux["ok"] and probe.get("ok")),
    )
    if KEEP_RAW:
        (OUT / "frames").mkdir(exist_ok=True)
        raw = OUT / "frames" / f"{name}.yuv"
        video.tofile(str(raw) + ".tmp")
        os.replace(str(raw) + ".tmp", raw)
        files["raw"] = str(raw)
    files["save_s"] = round(time.time() - t, 3)
    return files


def _row_path(arm):
    return OUT / f"{arm}-s{ARM_SEED.get(arm, SEED)}.json"


def _arm(pipeline, arm, prompt, refs, ctx, state):
    seed, fw = ARM_SEED.get(arm, SEED), ARM_FORWARDS.get(arm, FORWARDS)
    name = f"{arm}-s{seed}"
    if _row_path(arm).exists():
        _say(f"clip {name}: on disk, skipped (no warm clip for this arm)")
        return
    prompt = prompt + ARM_PROMPT_TAIL.get(arm, "")
    first_clip = (
        state["calls"] == 0
    )  # the process's first clip gets a warm clip before it (control keys), as job 432's did
    need = (WARM_NEED_S if first_clip else 0.0) + state.get("last_s", 30.0) + 40.0
    if _left() < need:
        raise OutOfTime(f"{_left():.0f} s left, arm {arm} needs {need:.0f} s")
    warm = None
    with _arm_env(arm if not first_clip else "control"):
        if first_clip:
            # the arm's warm clip: unsaved, no seconds row (its seconds go to results.jsonl as what the first clip costs)
            w = _render(pipeline, prompt, refs, FRAMES, WARM_SEED, fw)
            del w["out"], w["video"]
            state["calls"] += 1
            warm = {
                k: w[k] for k in ("call_s", "sections", "step_gaps", "forward_s", "cache_misses", "log_lines", "padded")
            }
            _append(
                OUT / "results.jsonl",
                {
                    "row": "warm",
                    "arm": arm,
                    "seed": WARM_SEED,
                    "job": JOB,
                    **warm,
                    "settings": w["settings"],
                    "noise": w["noise"],
                },
            )
            _say(f"warm clip {arm} seed {WARM_SEED}: call {w['call_s']} s, gaps {w['step_gaps']}, {_left():.0f} s left")
            if _left() < w["call_s"] + 40.0:
                raise OutOfTime(f"{_left():.0f} s left after the warm clip of {arm}")
    with _arm_env(arm):
        r = _render(pipeline, prompt, refs, FRAMES, seed, fw)
        state["calls"] += 1
    key_after = {k: os.environ.get(k) for k in SOUND_KEYS}
    video, out = r.pop("video"), r.pop("out")
    _STOP["armed"] = False  # a stop request now waits for the clip's files and row (seconds), then ends the job
    try:
        assert video.dtype == np.uint8 and video.shape == (FRAMES, HEIGHT * 3 // 2, WIDTH), (video.dtype, video.shape)
        files = _save(name, video, out)
        expected, expected_from = ctx["noise_expected"]
        lines = r["log_lines"]
        row = {
            "name": name,
            "arm": arm,
            "keys": ARM_KEYS[arm],
            "prompt_tail": ARM_PROMPT_TAIL.get(arm, ""),
            "weights": os.environ.get("T2073_FLASH", ""),
            "task": TASK,
            "model": "HyperFlow-Flash",
            "kind": ARM_KIND.get(arm, "first + last picture with a voice"),
            "references": list(ARM_REFS.get(arm, REFS_432)),
            "seed": seed,
            "frames": FRAMES,
            "size": [WIDTH, HEIGHT],
            "fps": FPS,
            "forwards": fw,
            "num_inference_steps": fw + 1,
            "job": JOB,
            "box": "blx04",
            "calls_before": state["calls"] - 1,
            "warm": warm,
            **r,
            "sound_keys_after_the_arm": key_after,
            "coarse_stage_ran": any(f"low-res first stage: 2 of {fw}" in line for line in lines),
            "noise_expected": expected,
            "noise_expected_from": expected_from,
            "noise_matches_v6": bool(r["noise"]) and all(r["noise"].get(k) == expected[k] for k in expected),
            "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
            "luma": [
                round(float(v), 3)
                for v in (lambda m: (m.min(), m.mean(), m.max()))(video[:, :HEIGHT, :].mean(axis=(1, 2)))
            ],
            **files,
            **ctx["pins"],
            "inputs": ctx["inputs"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "served_prompt_sha256": ctx["prompt_sha256"],
            "driver": ctx["driver"],
            "env_yaml": ctx["env_yaml"],
            "aiclk_line": os.environ.get("T2073_AICLK", ""),
            "load_s": ctx["load_s"],
        }
        tmp = str(_row_path(arm)) + ".tmp"
        Path(tmp).write_text(json.dumps(row) + "\n")
        os.replace(tmp, _row_path(arm))
    finally:
        _STOP["armed"] = True
    state["last_s"] = r["call_s"] + files["save_s"]
    short = {
        k: row[k]
        for k in (
            "name",
            "arm",
            "keys",
            "prompt_tail",
            "seed",
            "job",
            "call_s",
            "forward_s",
            "step_gaps",
            "sections",
            "steps_seen",
            "padded",
            "logical",
            "cache_misses",
            "noise",
            "noise_matches_v6",
            "coarse_stage_ran",
            "log_lines",
            "mp4",
            "mp4_has_sound",
            "mp4_sha256",
            "wav",
            "wav_sha256",
            "frames_sha256",
            "tree_commit",
            "save_s",
        )
    }
    _append(OUT / "results.jsonl", {"row": "clip", **short})
    print("T2073 ROW " + json.dumps(short), flush=True)
    if _STOP["why"]:
        raise OutOfTime(f"{_STOP['why']} during the save of {name}")


def _run(mesh_device):
    for arm in ARMS:
        assert arm in ARM_KEYS, f"unknown arm {arm}"
    todo = [a for a in ARMS if not _row_path(a).exists()]
    _say(f"arms {ARMS}, to do {todo}, {_left():.0f} s left, job {JOB}")
    if not todo:
        (OUT / "done").write_text("all on disk\n")
        return
    inputs = {k: _file_pin(IN / v) for k, v in INPUTS.items()}
    prompt = (IN / INPUTS["prompt"]).read_text().strip()
    first = Image.open(IN / INPUTS["first"]).convert("RGB")
    last = Image.open(IN / INPUTS["last"]).convert("RGB")
    assert first.size == (WIDTH, HEIGHT) and last.size == (WIDTH, HEIGHT), (first.size, last.size)
    for k in SOUND_KEYS:  # the model loads with the sound keys out of the environment
        os.environ.pop(k, None)
    t0 = time.time()
    pipeline, pins, ladder = _build(mesh_device)
    load_s = round(time.time() - t0, 1)
    ctx = {
        "pins": pins,
        "inputs": inputs,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "driver": _file_pin(Path(__file__).resolve()),
        "env_yaml": _file_pin(os.environ.get("T2073_ENV_YAML", "")),
        "noise_expected": _expected_noise(),
        "load_s": load_s,
    }
    _append(
        OUT / "setup.jsonl",
        {
            "job": JOB,
            "arms": ARMS,
            "todo": todo,
            "load_s": load_s,
            "ladder": ladder,
            **pins,
            "settings": _settings(),
            "mesh": str(mesh_device.shape),
            "host": _host(),
            "driver": ctx["driver"],
            "env_yaml": ctx["env_yaml"],
            "inputs": inputs,
        },
    )
    _say(
        f"load {load_s} s, tree {pins['tree_commit'][:12]}, level key known {pins['level_key_known']}, {_left():.0f} s left"
    )
    state = {"calls": 0}
    for arm in todo:
        try:
            _arm(pipeline, arm, prompt, _refs(first, last, arm), ctx, state)
        except ValueError as e:  # a request the tree refuses (its message is the row): the other arms still run
            (OUT / f"{arm}-s{ARM_SEED.get(arm, SEED)}.refused.txt").write_text(f"{JOB} {type(e).__name__}: {e}\n")
            print("T2073 REFUSED " + json.dumps({"arm": arm, "error": str(e)[:600]}), flush=True)
    rows = {a: json.loads(_row_path(a).read_text()) for a in ARMS if _row_path(a).exists()}
    if len(rows) == len(ARMS):
        pair = {
            a: {
                k: rows[a].get(k)
                for k in (
                    "job",
                    "call_s",
                    "forward_s",
                    "step_gaps",
                    "noise_matches_v6",
                    "coarse_stage_ran",
                    "mp4",
                    "mp4_has_sound",
                    "wav_sha256",
                    "frames_sha256",
                    "keys",
                )
            }
            for a in ARMS
        }
        pair["same_noise"] = len({json.dumps(rows[a].get("noise"), sort_keys=True) for a in ARMS}) == 1
        pair["same_frames"] = len({rows[a].get("frames_sha256") for a in ARMS}) == 1
        print("T2073 PAIR " + json.dumps(pair), flush=True)
        (OUT / "done").write_text(f"{JOB}\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2073(mesh_device, reset_seeds):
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
        for k in SOUND_KEYS:
            os.environ.pop(k, None)
        (OUT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        _say(f"stopped: {type(e).__name__}: {e}")
    finally:
        _STOP["armed"] = False
