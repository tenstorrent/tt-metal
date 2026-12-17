# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Task 2069: the C2S pair on HyperFlow-Flash, first + last picture with a voice, both arms in one process.

  control : MINIMAX_H3_FLASH_C2S is not in the environment
  coarse  : MINIMAX_H3_FLASH_C2S=coarse is in os.environ around that arm's requests only, and removed afterwards

Task ref2va, 6 forwards (num_inference_steps 7), 1344x768, one model load, the same seed (so the same start noise)
for both arms. Arms run as blocks: an unsaved warm clip (seed T2069_WARM_SEED), then the seed T2069_SEED clip, saved
as <arm>-s<seed>.mp4 WITH SOUND (AAC), <arm>-s<seed>.wav (the raw sound, int16) and <arm>-s<seed>.json (the row).
A clip whose json exists is skipped, so a job resumes; an arm whose clip is on disk gets no warm clip.

Kept outside the tree (no file is written into it). From tt-project/t2058/drive2058.py (its Flash ref2va path) and
the first render's noise hook (flash-fl-voice-packet/kit/drive1842.py). Settings are read by name (T2069_*).
"""

import contextlib
import faulthandler
from concurrent.futures import ThreadPoolExecutor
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

OUT = Path(os.environ.get("T2069_OUT", "t2069-out"))
IN = Path(os.environ.get("T2069_IN", "/home/smarton/fasth3/data/flash-fl-voice-packet/fixture"))
ARMS = [a for a in os.environ.get("T2069_ARMS", "control,coarse").split(",") if a]
FRAMES = int(os.environ.get("T2069_FRAMES", "243"))
SEED = int(os.environ.get("T2069_SEED", "42"))
WARM_SEED = int(os.environ.get("T2069_WARM_SEED", "41"))
# Step 2d: every arm renders these seeds after its one warm clip (T2069_SEEDS=42,43,44); unset: T2069_SEED alone.
SEEDS = [int(s) for s in os.environ.get("T2069_SEEDS", str(SEED)).split(",") if s]
JOB = os.environ.get("T2069_JOB", "x")
DEADLINE = float(os.environ.get("T2069_DEADLINE", "0") or 0) or time.time() + 500
STOP_FILE = Path(os.environ.get("T2069_STOP_FILE") or (OUT / "stop-request"))
V6_META = os.environ.get("T2069_V6_META", "/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/meta.json")
WARM_NEED_S = float(os.environ.get("T2069_WARM_NEED_S", "150"))  # a cold clip of an arm (kernels, programs)
PROF = None
if os.environ.get("T2069_PROF"):  # the op id recorder (prof2069.py), installed before the pipeline is built
    import importlib.util

    _ps = importlib.util.spec_from_file_location("prof2069", os.environ["T2069_PROF"])
    PROF = importlib.util.module_from_spec(_ps)
    _ps.loader.exec_module(PROF)
    PROF.install()
# step 3 (10 at once): each arm renders this many requests back to back; 0 = the pair mode
BATCH = int(os.environ.get("T2069_BATCH", "0"))
BATCH_EST = {"control": 17.3, "full": 13.1, "coarse": 14.5}  # seconds a call (jobs 432 and 442 of this task)
BATCH_WARM = {"control": 18.0, "full": 50.0, "coarse": 40.0}  # an arm's untimed first clip (job 442)
BATCH_REF = os.environ.get("T2069_BATCH_REF", "")  # the folder with the single clips' rows (<arm>-s42.json)
PROF_STOP = os.environ.get("T2069_PROF_STOP", "audio")
PROF_CLOSE = float(os.environ.get("T2069_PROF_CLOSE", "190"))  # the device close writes the op table
KEEP_RAW = os.environ.get("T2069_RAW", "1") == "1"  # the frames as the pipeline gave them (yuv420, 376 MB a clip)
WIDTH, HEIGHT, FPS, FORWARDS, TASK = 1344, 768, 24, 6, "ref2va"
C2S_KEY = "MINIMAX_H3_FLASH_C2S"
HOLD_KEY = "MINIMAX_H3_FLASH_C2S_SOUND_HOLD"
ARM_VALUE = {
    "control": None,
    "coarse": "coarse",
    "full": "full",
    "hold": "full",  # mode full with HOLD_KEY=1 (step 2d: the sound starts on the full grid)
    "fullprof": "full",  # mode full under tt-metal's streaming profiler (T2069_PROF): clips stopped before the decodes
}  # the key's value for the arm's requests (None: not set)
# The first render's start-noise hashes (task 1870, v6/dump/meta.json), used when T2069_V6_META cannot be read.
V6_NOISE = {"cond_anchor": "d53b5df415da332cd106", "video": "86f4a49fd5b0211e64e8", "audio": "0373310fab9b8f55dd36"}
KEEP_LOG = ("low-res first stage", "C2S", "does not run")
# The settings a request runs under, read by name at the request.
NAMES = (
    "MINIMAX_H3_FLASH_C2S MINIMAX_H3_FLASH_C2S_SOUND_HOLD MINIMAX_H3_LOWRES_STEPS H3_SOL_ATTN MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED "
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
    print(f"T2069 {time.strftime('%H:%M:%S')} {text}", flush=True)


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
    if getattr(orig, "_t2069", False):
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

    draw._t2069 = True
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
    """The arm's C2S key in os.environ for the requests inside, and out of it afterwards (neither arm inherits it)."""
    os.environ.pop(C2S_KEY, None)
    os.environ.pop(HOLD_KEY, None)
    if ARM_VALUE[arm] is not None:
        os.environ[C2S_KEY] = ARM_VALUE[arm]
    if arm == "hold":
        os.environ[HOLD_KEY] = "1"
    try:
        yield
    finally:
        os.environ.pop(C2S_KEY, None)
        os.environ.pop(HOLD_KEY, None)


def _refs(first, last):
    from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio

    wave_, rate = decode_reference_audio(str(IN / INPUTS["voice"]))  # (channels, samples), the file's own rate
    return [
        MiniMaxH3Reference(image=first, anchor="first"),
        MiniMaxH3Reference(image=last, anchor="last"),
        MiniMaxH3Reference(audio=wave_, sample_rate=rate),
    ]


def _forget(pipeline):  # kept prompt and picture encodes are cleared before every clip (as drive2058.py)
    done = []
    for name in ("_prompt_reuse", "_keyframe_reuse", "_reference_rows"):
        store = getattr(pipeline, name, None)
        if hasattr(store, "clear"):
            store.clear()
            done.append(name)
    return done


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t2069 writes no cache leaf into another task's cache: {cache_dir} lacks {key}")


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
            print(f"t2069: audio latents not kept: {error!r}", flush=True)
        return inner(self, *args, **kwargs)

    cls._decode_audio = keep


def _build(mesh_device):
    import ttnn  # noqa: F401  (before the pipeline modules, as the first render's driver)

    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
    from models.tt_dit.utils import cache

    if os.environ.get("T2069_NO_LEAF", "0") == "1":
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
        flash_path=os.environ["T2069_FLASH"],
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
        "tree_is_the_job_s": str(tree) == os.environ.get("T2069_TREE", ""),
        "c2s_key_known": hasattr(pf, "C2S_ENV") and pf.C2S_ENV == C2S_KEY,
    }
    return pipeline, pins, _serve_ladder(pipeline)


def _render(pipeline, prompt, refs, frames, seed, label=None, stop_at=None):
    marks, steps, lines = {}, [], []

    def on_event(ev):
        now = time.time()
        what = type(ev).__name__
        rec = {"kind": what, "t": round(now - t0, 3)}
        if what == "DenoiseStep":
            steps.append({"step": ev.step, "total": ev.total, "sigma": float(ev.sigma), "t": now})
            rec.update(step=ev.step, total=ev.total, sigma=float(ev.sigma))
        elif hasattr(ev, "name"):
            marks.setdefault(f"{ev.name}:{'start' if what == 'SectionStart' else 'end'}", []).append(now)
            rec["name"] = ev.name
        if PROF and label:
            PROF.mark(label, rec)
            if stop_at and what == "SectionStart" and rec.get("name") == stop_at:
                raise PROF.Stop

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
            num_inference_steps=FORWARDS + 1,
            seed=seed,
        )
        video = out.video
        video = video.result() if hasattr(video, "result") else video
    except BaseException as e:
        if PROF is None or not isinstance(e, PROF.Stop):
            raise
        out = video = None  # a profiled clip, stopped at the section it was asked to stop at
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
        "video": None if video is None else np.ascontiguousarray(video),
        "stopped": out is None,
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


def _row_path(arm, seed=None):
    return OUT / f"{arm}-s{SEED if seed is None else seed}.json"


def _prof_arm(pipeline, arm, prompt, refs, ctx, state):
    """Mode full under tt-metal's streaming profiler: a warm clip and one clip of the timed seed, each stopped at the
    audio section's start. The profiler keeps the newest forwards; the op table is written when the device closes."""
    assert PROF is not None, "arm fullprof needs T2069_PROF"
    row = None
    with _arm_env(arm):
        for label, seed in (("warm", WARM_SEED), ("prof", SEED)):
            if _left() < PROF_CLOSE + 60.0:
                raise OutOfTime(f"{label}: {_left():.0f} s left, the profiler's close needs {PROF_CLOSE:.0f} s")
            watch = threading.Timer(
                max(1.0, _left() - PROF_CLOSE),
                lambda: signal.pthread_kill(threading.main_thread().ident, signal.SIGTERM),
            )
            watch.daemon = True
            watch.start()
            path = OUT / f"prof.{JOB}.{label}.json"
            try:
                r = _render(pipeline, prompt, refs, FRAMES, seed, label=label, stop_at=PROF_STOP)
            except BaseException as e:
                PROF.dump(path, clip=label, ended=type(e).__name__)
                raise
            finally:
                watch.cancel()
            kept = PROF.dump(path, clip=label, ended="Stop" if r["stopped"] else "whole clip")
            state["calls"] += 1
            keys = (
                "call_s sections steps step_end_rel step_gaps forward_s cache_misses log_lines padded stopped".split()
            )
            row = {
                "row": "prof",
                "arm": arm,
                "clip": label,
                "seed": seed,
                "job": JOB,
                **{k: r[k] for k in keys},
                "settings": r["settings"],
                "noise": r["noise"],
                "host_state": r["host_state"],
                "prof_json": str(path),
                "prof_records": kept,
                "op_id": PROF.ops(),
                "profiler": {k: os.environ.get(k) for k in os.environ if k.startswith("TT_METAL_STREAMING_PROFILER")},
                "driver": ctx["driver"],
            }
            _append(OUT / "results.jsonl", row)
            _say(f"prof clip {label} seed {seed}: gaps {r['step_gaps']}, {kept} records, {_left():.0f} s left")
    _row_path(arm).write_text(json.dumps(row))


def _batch_cost(arms, n):
    return sum(BATCH_WARM[a] + 1.05 * n * BATCH_EST[a] + 5.0 for a in arms)


def _ready(video, out, name, b0, i):
    """A request's host work, on the one host thread behind the device: the frames' hash and the MP4 with its sound."""
    t = time.time()
    sha = hashlib.sha256(video.tobytes()).hexdigest()
    th = time.time()
    d = OUT / "batch"
    silent, wav, mp4 = d / f"{name}.video-only.mp4", d / f"{name}.wav", d / f"{name}.mp4"
    _write_mp4(video, str(silent))
    sound, err = False, None
    try:
        _, pcm = _pcm(out.audio)
        _write_wav(pcm, int(out.sampling_rate), str(wav))
        mux = _mux_ffmpeg(silent, wav, mp4)
        sound = bool(mux["ok"])
        err = None if sound else str({k: mux.get(k) for k in ("rc", "stderr", "error")})[:300]
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:300]
    if sound:
        silent.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)
    else:
        os.replace(silent, mp4)
    t1 = time.time()
    return {
        "i": i,
        "name": name,
        "frames_sha256": sha,
        "hash_s": round(th - t, 3),
        "export_s": round(t1 - th, 3),
        "host_s": round(t1 - t, 3),
        "ready_s": round(t1 - b0, 3),
        "mp4_has_sound": sound,
        "mux_error": err,
        "mp4_bytes": mp4.stat().st_size,
    }


def _batch_arm(pipeline, arm, prompt, refs, ctx, state):
    """Step 3: n requests of one arm at once. They are queued together and one worker calls the pipeline back to
    back; each clip's hash and export run on one host thread behind it. The clock starts at the first request."""
    n = state["batch_n"]
    if _left() < _batch_cost([arm], n):
        raise OutOfTime(f"{_left():.0f} s left, the batch of {arm} needs {_batch_cost([arm], n):.0f} s")
    (OUT / "batch").mkdir(exist_ok=True)
    results = OUT / "results.jsonl"
    ref = Path(BATCH_REF) / f"{arm}-s{SEED}.json" if BATCH_REF else None
    ref = json.loads(ref.read_text()).get("frames_sha256") if ref and ref.exists() else None
    with _arm_env(arm):
        w = _render(pipeline, prompt, refs, FRAMES, WARM_SEED)  # the arm's untimed first clip
        del w["out"], w["video"]
        _AUDIO_LATENTS.clear()
        state["calls"] += 1
        warm = {k: w[k] for k in ("call_s", "sections", "step_gaps", "forward_s", "cache_misses", "padded")}
        _append(results, {"row": "warm", "arm": arm, "seed": WARM_SEED, "job": JOB, **warm, "settings": w["settings"]})
        _say(f"warm clip {arm} seed {WARM_SEED}: call {w['call_s']} s, gaps {w['step_gaps']}, {_left():.0f} s left")
        if _left() < 1.05 * n * BATCH_EST[arm] + 20.0:
            raise OutOfTime(f"{_left():.0f} s left after the warm clip of {arm}, {n} requests do not fit")
        clips, futs = [], []
        with ThreadPoolExecutor(1) as host:
            b0 = time.time()
            for i in range(n):
                r = _render(pipeline, prompt, refs, FRAMES, SEED + i)
                video, out = r.pop("video"), r.pop("out")
                _AUDIO_LATENTS.clear()
                state["calls"] += 1
                futs.append(host.submit(_ready, video, out, f"{arm}-r{i:02d}-s{SEED + i}", b0, i))
                del video, out
                clip = {
                    "row": "clip",
                    "arm": arm,
                    "i": i,
                    "seed": SEED + i,
                    "job": JOB,
                    "start_s": round(r["t0"] - b0, 3),
                    "dev_end_s": round(r["t1"] - b0, 3),
                    **{k: r[k] for k in ("call_s", "forward_s", "step_gaps", "sections", "cache_misses", "noise")},
                    "host_state": r["host_state"],
                }
                clips.append(clip)
                _append(results, clip)
            ready = [f.result() for f in futs]
    for x in ready:
        _append(results, {"row": "ready", "arm": arm, "job": JOB, **x})
    calls = [c["call_s"] for c in clips]
    dev_s, ready_s = clips[-1]["dev_end_s"], max(x["ready_s"] for x in ready)
    row = {
        "row": "batch",
        "arm": arm,
        "job": JOB,
        "requests": n,
        "seeds": [SEED, SEED + n - 1],
        "dev_s": dev_s,
        "ready_s": ready_s,
        "dev_per_clip_s": round(dev_s / n, 3),
        "ready_per_clip_s": round(ready_s / n, 3),
        "call_mean_s": round(statistics.mean(calls), 3),
        "call_min_s": min(calls),
        "call_max_s": max(calls),
        "between_calls_s": round(sum(b["start_s"] - a["dev_end_s"] for a, b in zip(clips, clips[1:])), 3),
        "forward_s": round(statistics.median(c["forward_s"] for c in clips), 3),
        "sections_mean_s": {
            k: round(statistics.mean(sum(c["sections"].get(k, [])) for c in clips), 3) for k in clips[0]["sections"]
        },
        "hash_mean_s": round(statistics.mean(x["hash_s"] for x in ready), 3),
        "export_mean_s": round(statistics.mean(x["export_s"] for x in ready), 3),
        "host_mean_s": round(statistics.mean(x["host_s"] for x in ready), 3),
        "sound_in_every_mp4": all(x["mp4_has_sound"] for x in ready),
        "distinct_frames": len({x["frames_sha256"] for x in ready}),
        "first_request_frames_sha256": ready[0]["frames_sha256"],
        "single_clip_frames_sha256": ref,
        "first_request_same_frames_as_single_clip": (ready[0]["frames_sha256"] == ref) if ref else None,
        "first_request_noise": clips[0]["noise"],
        "settings": w["settings"],
        "warm_call_s": w["call_s"],
        "host_state": _host_state(),
        "driver": ctx["driver"],
        "path": "driver queue: the arm's requests are queued at once and one worker calls the pipeline back to back; "
        "hash and export (MP4 with sound) on one host thread behind it; no server",
    }
    _append(results, row)
    _row_path(arm).write_text(json.dumps(row))
    _say(
        f"batch {arm}: {n} requests, device {dev_s} s ({row['dev_per_clip_s']} a clip), ready {ready_s} s "
        f"({row['ready_per_clip_s']} a clip), call mean {row['call_mean_s']} s, {_left():.0f} s left"
    )
    if _STOP["why"]:
        raise OutOfTime(f"{_STOP['why']} during the batch of {arm}")


def _arm(pipeline, arm, prompt, refs, ctx, state):
    name = f"{arm}-s{SEED}"
    if _row_path(arm).exists():
        _say(f"clip {name}: on disk, skipped (no warm clip for this arm)")
        return
    warmed = state.get("warmed") == arm  # a later seed of the arm's block: its warm clip ran already
    need = (0.0 if warmed else WARM_NEED_S) + state.get("last_s", 30.0) + 40.0
    if _left() < need:
        raise OutOfTime(f"{_left():.0f} s left, arm {arm} needs {need:.0f} s (warm clip and clip)")
    with _arm_env(arm):
        if warmed:
            r = _render(pipeline, prompt, refs, FRAMES, SEED)
            state["calls"] += 1
    with _arm_env(arm) if not warmed else contextlib.nullcontext():
        if warmed:
            warm = state["warm"]
        else:
            # the arm's warm clip: unsaved, no seconds row (its seconds go to results.jsonl as what the first clip costs)
            w = _render(pipeline, prompt, refs, FRAMES, WARM_SEED)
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
            r = _render(pipeline, prompt, refs, FRAMES, SEED)
            state["calls"] += 1
            state["warmed"], state["warm"] = arm, warm
    key_after = os.environ.get(C2S_KEY)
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
            "c2s": ARM_VALUE[arm] or "off",
            "sound_hold": arm == "hold",
            "task": TASK,
            "model": "HyperFlow-Flash",
            "kind": "first + last picture with a voice",
            "seed": SEED,
            "frames": FRAMES,
            "size": [WIDTH, HEIGHT],
            "fps": FPS,
            "forwards": FORWARDS,
            "num_inference_steps": FORWARDS + 1,
            "job": JOB,
            "box": "blx04",
            "calls_before": state["calls"] - 1,
            "warm": warm,
            **r,
            "c2s_key_after_the_arm": key_after,
            "coarse_stage_ran": any(f"low-res first stage: 2 of {FORWARDS}" in line for line in lines),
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
            "prompt_sha256": ctx["prompt_sha256"],
            "driver": ctx["driver"],
            "env_yaml": ctx["env_yaml"],
            "aiclk_line": os.environ.get("T2069_AICLK", ""),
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
            "c2s",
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
    print("T2069 ROW " + json.dumps(short), flush=True)
    if _STOP["why"]:
        raise OutOfTime(f"{_STOP['why']} during the save of {name}")


def _run(mesh_device):
    for arm in ARMS:
        assert arm in ARM_VALUE, f"unknown arm {arm}"
    todo = [a for a in ARMS if not all(_row_path(a, s).exists() for s in SEEDS)]
    _say(f"arms {ARMS}, to do {todo}, {_left():.0f} s left, job {JOB}")
    if not todo:
        (OUT / "done").write_text("all on disk\n")
        return
    inputs = {k: _file_pin(IN / v) for k, v in INPUTS.items()}
    prompt = (IN / INPUTS["prompt"]).read_text().strip()
    first = Image.open(IN / INPUTS["first"]).convert("RGB")
    last = Image.open(IN / INPUTS["last"]).convert("RGB")
    assert first.size == (WIDTH, HEIGHT) and last.size == (WIDTH, HEIGHT), (first.size, last.size)
    os.environ.pop(C2S_KEY, None)  # the model loads with the key out of the environment
    t0 = time.time()
    pipeline, pins, ladder = _build(mesh_device)
    load_s = round(time.time() - t0, 1)
    ctx = {
        "pins": pins,
        "inputs": inputs,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "driver": _file_pin(Path(__file__).resolve()),
        "env_yaml": _file_pin(os.environ.get("T2069_ENV_YAML", "")),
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
        f"load {load_s} s, tree {pins['tree_commit'][:12]}, c2s key known {pins['c2s_key_known']}, {_left():.0f} s left"
    )
    refs = _refs(first, last)
    state = {"calls": 0}
    if BATCH:  # the same count for every arm; lowered (not under 5) until the job's time holds all of them
        state["batch_n"] = BATCH
        while state["batch_n"] > 5 and _batch_cost(todo, state["batch_n"]) + 15.0 > _left():
            state["batch_n"] -= 1
    for arm in todo:
        run_arm = _batch_arm if BATCH else _prof_arm if arm == "fullprof" else _arm
        if run_arm is _arm:
            for seed in SEEDS:  # the arm's block: one warm clip, then its seeds
                globals()["SEED"] = seed
                run_arm(pipeline, arm, prompt, refs, ctx, state)
            continue
        run_arm(pipeline, arm, prompt, refs, ctx, state)
    complete = True
    for seed in SEEDS:
        rows = {a: json.loads(_row_path(a, seed).read_text()) for a in ARMS if _row_path(a, seed).exists()}
        if len(rows) != len(ARMS):
            complete = False
            continue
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
                )
            }
            for a in ARMS
        }
        pair["same_noise"] = len({json.dumps(rows[a].get("noise"), sort_keys=True) for a in ARMS}) == 1
        pair["same_frames"] = len({rows[a].get("frames_sha256") for a in ARMS}) == 1
        pair["seed"] = seed
        print("T2069 PAIR " + json.dumps(pair), flush=True)
    if complete:
        (OUT / "done").write_text(f"{JOB}\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2069(mesh_device, reset_seeds):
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
        os.environ.pop(C2S_KEY, None)
        (OUT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        _say(f"stopped: {type(e).__name__}: {e}")
    finally:
        _STOP["armed"] = False
