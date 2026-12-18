# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Task 2083: the anchor fade key (MINIMAX_H3_ANCHOR_FADE) through the pipeline itself, on HyperFlow-Flash, from the
start noise and inputs of blx04 job 432.

  off : job 432's exact request with the key unset; the row says whether its frames_sha256 equals job 432's
  on  : the same request with MINIMAX_H3_ANCHOR_FADE=1 in os.environ around the request only

Task ref2va, 6 forwards (num_inference_steps 7), 1344x768, 243 frames, seed T2083_SEED, one model load. Before the
process's first clip one unsaved warm clip of job 432's request (seed T2083_WARM_SEED, key unset), as job 432 had.
Per clip: $OUT/frames/<arm>-s<seed>.yuv (the frames as the pipeline gave them), $OUT/sound/<arm>-s<seed>.npy (the
sound as the pipeline gave it), $OUT/lat/<arm>/vae-latent.npy and final-video.npy (the latents of its decode),
$OUT/<arm>-s<seed>.mp4 (picture only), a row in $OUT/rows.jsonl and $OUT/<arm>-s<seed>.json. No seconds are written
to a row (the optimization pause): the call time is kept in memory for the job's own time budget only.
An arm whose row, frames, sound and latent are on disk is skipped, so a job sent again resumes.

Kept outside the tree (no file is written into it). From tt-project/t2080/drive2080.py. Settings are read by name
(T2083_*).
"""

import contextlib
import faulthandler
import hashlib
import json
import os
import signal
import statistics
import sys
import threading
import time
from glob import glob
from pathlib import Path

import _thread
import numpy as np
import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

OUT = Path(os.environ.get("T2083_OUT", "t2083-out"))
IN = Path(os.environ.get("T2083_IN", "/home/smarton/fasth3/data/flash-fl-voice-packet/fixture"))
ARMS = [a for a in os.environ.get("T2083_ARMS", "off,on").split(",") if a]
FRAMES = int(os.environ.get("T2083_FRAMES", "243"))
SEED = int(os.environ.get("T2083_SEED", "42"))
WARM_SEED = int(os.environ.get("T2083_WARM_SEED", "41"))
WARM = os.environ.get("T2083_WARM", "1") == "1"
JOB = os.environ.get("T2083_JOB", "x")
DEADLINE = float(os.environ.get("T2083_DEADLINE", "0") or 0) or time.time() + 500
STOP_FILE = Path(os.environ.get("T2083_STOP_FILE") or (OUT / "stop-request"))
V6_META = os.environ.get("T2083_V6_META", "/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/meta.json")
WARM_NEED_S = float(os.environ.get("T2083_WARM_NEED_S", "150"))  # a cold clip (kernels, programs)
KEEP_RAW = os.environ.get("T2083_RAW", "1") == "1"  # the frames as the pipeline gave them (yuv420, 376 MB a clip)
WIDTH, HEIGHT, FPS, FORWARDS, TASK = 1344, 768, 24, 6, "ref2va"
# Job 432's frames (task 2069, arm control): /home/smarton/fasth3/data/t2069/out/coarse1/frames/control-s42.yuv
SHA_432 = os.environ.get("T2083_SHA_432", "3531904d5342147f01480f0e9645190002cecb8957edfaeaedf2c6264303eed4")
SOUND_KEYS = (
    "MINIMAX_H3_FLASH_AUDIO_LEVEL",
    "MINIMAX_H3_FLASH_AUDIO_LIMIT",
    "MINIMAX_H3_FLASH_VOICE_OWN_LENGTH",
    "MINIMAX_H3_PROMPT_KEYFRAMES",
)  # out of os.environ for every request (job 432's control arm had none of them)
REFS_432 = ("first", "last", "voice")  # job 432's request
ARM_REFS = {"off": REFS_432, "on": REFS_432}  # the reference list of an arm, in request order
ARM_ZERO_VOICE = set()  # no arm patches the request
ARM_KIND = {
    "off": "first + last picture with a voice: job 432's request, MINIMAX_H3_ANCHOR_FADE unset",
    "on": "first + last picture with a voice: job 432's request, MINIMAX_H3_ANCHOR_FADE=1",
}
KEY = "MINIMAX_H3_ANCHOR_FADE"  # in os.environ only around arm on's request
SECONDS = ("call_s", "sections", "step_gaps", "forward_s", "save_s", "load_s")  # never written to a row
# The first render's start-noise hashes (task 1870, v6/dump/meta.json; job 432's are the same), used when
# T2083_V6_META cannot be read.
V6_NOISE = {"cond_anchor": "d53b5df415da332cd106", "video": "86f4a49fd5b0211e64e8", "audio": "0373310fab9b8f55dd36"}
KEEP_LOG = ("low-res first stage", "C2S", "does not run", "ref2va")
# The settings a request runs under, read by name at the request.
NAMES = (
    "MINIMAX_H3_FLASH_C2S MINIMAX_H3_ANCHOR_FADE "
    + " ".join(SOUND_KEYS)
    + " MINIMAX_H3_FLASH_STEPS_JOB MINIMAX_H3_LOWRES_STEPS H3_SOL_ATTN MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED "
    "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_LORA_STRENGTH "
    "MINIMAX_H3_FLASH_PATH MINIMAX_H3_MODEL_PATH TT_METAL_HOME TT_DIT_CACHE_DIR TT_METAL_OPERATION_TIMEOUT_SECONDS"
).split()
INPUTS = {"first": "anchor-first.png", "last": "anchor-last.png", "voice": "voice.wav", "prompt": "prompt-served.txt"}
_MESHES = GALAXY_MESHES[:1]
_STOP = {"armed": True, "why": None}
_DRAWS = []
_LAT = {}  # the last decode's latents (the hook below), taken by the clip's save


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
    print(f"T2083 {time.strftime('%H:%M:%S')} {text}", flush=True)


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
    if getattr(orig, "_t2083", False):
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

    draw._t2083 = True
    pm.draw_request_latents = draw


def _request_noise(draws):
    """The request's own draw among a call's draws: the one with the pictures' noise, else the first."""
    for rec in draws:
        if rec.get("cond_anchor"):
            return {k: rec.get(k) for k in ("cond_anchor", "video", "audio")}
    for rec in draws:
        return {k: rec.get(k) for k in ("cond_anchor", "video", "audio")}
    return {}


def _hook_video_latents(pm, pf):
    """Keep what the last `_decode_video` got (drive1870.py's hook): the packed normalized rows the denoise returns
    (condition rows first) and the target latents as they enter vae.decode. The decode itself is unchanged."""
    cls = pf.MiniMaxH3FlashPipeline
    inner = cls._decode_video  # MiniMaxH3Pipeline's: the Flash class does not override it
    if getattr(inner, "_t2083", False):
        return

    def keep(self, vae, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *a, **kw):
        _LAT.clear()
        try:
            lat = pm.unpatchify_video_tokens(
                rows[num_condition_video_rows:],
                num_latent_frames,
                latent_height,
                latent_width,
                self.vae_config.latent_channels,
                self.patch_size,
            )
            lat = self._denormalize(lat, self.vae_config.latents_mean, self.vae_config.latents_std)
            _LAT["vae-latent"] = np.ascontiguousarray(lat.detach().float().cpu().numpy())
            _LAT["final-video"] = np.ascontiguousarray(rows.detach().float().cpu().numpy())
            _LAT["condition_rows"] = int(num_condition_video_rows)
            _LAT["latent_frames_h_w"] = [int(num_latent_frames), int(latent_height), int(latent_width)]
        except Exception as e:  # the dump never breaks a render; the clip's save then fails on the missing latent
            _LAT["error"] = f"{type(e).__name__}: {e}"[:300]
        return inner(
            self, vae, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *a, **kw
        )

    keep._t2083 = True
    cls._decode_video = keep


@contextlib.contextmanager
def _zero_voice(pm, rec, on):
    """Arm vz: `encode_references` in the pipeline module (its only caller is `_call_ref2va`) returns
    (condition_rows, audio_condition_rows); the audio rows are replaced by zeros of the same shape and dtype for the
    requests inside, and the module's own function is put back afterwards. `rec` gets what the wrap saw."""
    if not on:
        yield
        return
    import torch

    orig = pm.encode_references

    def wrapped(*args, **kwargs):
        out = orig(*args, **kwargs)
        if not (isinstance(out, tuple) and len(out) == 2 and out[1] is not None):
            raise RuntimeError(f"t2083 vz: encode_references returned no audio rows ({type(out).__name__})")
        video_rows, audio_rows = out
        zero = torch.zeros_like(audio_rows)
        call = {
            "shape": list(audio_rows.shape),
            "dtype": str(audio_rows.dtype),
            "absmax_before": float(audio_rows.abs().max()),
            "rms_before": float(audio_rows.float().pow(2).mean().sqrt()),
            "absmax_after": float(zero.abs().max()),
            "shape_after": list(zero.shape),
            "dtype_after": str(zero.dtype),
            "video_rows_shape": list(video_rows.shape) if video_rows is not None else None,
        }
        rec.setdefault("calls", []).append(call)
        print("T2083 VZ " + json.dumps(call), flush=True)
        return video_rows, zero

    pm.encode_references = wrapped
    try:
        yield
    finally:
        pm.encode_references = orig
        rec["restored"] = pm.encode_references is orig


@contextlib.contextmanager
def _no_sound_keys():
    """No sound key in os.environ for the requests inside (job 432's control arm), nor afterwards."""
    for k in SOUND_KEYS:
        os.environ.pop(k, None)
    try:
        yield
    finally:
        for k in SOUND_KEYS:
            os.environ.pop(k, None)


def _refs(first, last, kinds):
    from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio

    make = {
        "first": lambda: MiniMaxH3Reference(image=first, anchor="first"),
        "last": lambda: MiniMaxH3Reference(image=last, anchor="last"),
    }
    if "voice" in kinds:
        wave_, rate = decode_reference_audio(str(IN / INPUTS["voice"]))  # (channels, samples), the file's own rate
        make["voice"] = lambda: MiniMaxH3Reference(audio=wave_, sample_rate=rate)
    return [make[k]() for k in kinds]


def _forget(pipeline):  # kept prompt and picture encodes are cleared before every clip (as drive2058.py)
    done = []
    for name in ("_prompt_reuse", "_keyframe_reuse", "_reference_rows"):
        store = getattr(pipeline, name, None)
        if hasattr(store, "clear"):
            store.clear()
            done.append(name)
    return done


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t2083 writes no cache leaf into another task's cache: {cache_dir} lacks {key}")


def _serve_ladder(pipeline):  # serving's rung rule for a bucketed job (task 2052's), as drive2058.py has it
    ladder, sp, step = pipeline.bucket_ladder, pipeline.sp_factor, 2048
    if pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length and not step % (sp * 32):
        top = min(131072, ladder[-1])
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))
    return list(pipeline.bucket_ladder)


def _build(mesh_device):
    import ttnn  # noqa: F401  (before the pipeline modules, as the first render's driver)

    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
    from models.tt_dit.utils import cache

    if os.environ.get("T2083_NO_LEAF", "0") == "1":
        cache._publish_cache = _no_leaf
    _hook_noise(pm)
    _hook_video_latents(pm, pf)
    pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device,
        vae_output_type="yuv420",
        warmup=False,
        dit_fsdp=False,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task=TASK,
        flash_path=os.environ["T2083_FLASH"],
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
        "tree_is_the_job_s": str(tree) == os.environ.get("T2083_TREE", ""),
        "decode_video_overridden_by_flash": "_decode_video" in vars(pf.MiniMaxH3FlashPipeline)
        and not getattr(vars(pf.MiniMaxH3FlashPipeline)["_decode_video"], "_t2083", False),
        "no_leaf": os.environ.get("T2083_NO_LEAF", "0") == "1",
    }
    return pipeline, pm, pins, _serve_ladder(pipeline)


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
    _LAT.clear()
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
        audio = out.audio
        audio = audio.result() if hasattr(audio, "result") else audio
        if audio is None:
            raise RuntimeError("t2083: the pipeline returned no sound")
        audio = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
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
        "video": np.ascontiguousarray(video),
        "audio": np.ascontiguousarray(audio),
        "call_s": round(t1 - t0, 3),
        "sections": sections,
        "steps": [{"step": s["step"], "total": s["total"], "sigma": round(s["sigma"], 5)} for s in steps],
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


def _save_npy(path, array):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _raw_path(arm):
    return OUT / "frames" / f"{arm}-s{SEED}.yuv"


def _sound_path(arm):
    return OUT / "sound" / f"{arm}-s{SEED}.npy"


def _lat_dir(arm):
    return OUT / "lat" / arm


def _row_path(arm):
    return OUT / f"{arm}-s{SEED}.json"


def _have(arm):  # the arm's row, frames and latent are on disk (the row is written last)
    return (
        _row_path(arm).exists()
        and (not KEEP_RAW or _raw_path(arm).exists())
        and _sound_path(arm).exists()
        and (_lat_dir(arm) / "vae-latent.npy").exists()
    )


def _save(arm, name, video, audio):
    """The clip's files in OUT: the raw frames, the latents of its decode, the picture as an MP4 (no sound)."""
    files, t = {}, time.time()
    lat = dict(_LAT)
    _LAT.clear()
    if "vae-latent" not in lat:
        raise RuntimeError(f"t2083: no latent kept for {name}: {lat.get('error', 'the decode hook did not run')}")
    d = _lat_dir(arm)
    d.mkdir(parents=True, exist_ok=True)
    kept = {}
    for key in ("vae-latent", "final-video"):
        arr = lat[key]
        _save_npy(d / f"{key}.npy", arr)
        kept[key] = {
            "file": str(d / f"{key}.npy"),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "absmax": float(np.abs(arr).max()),
            "finite": bool(np.isfinite(arr).all()),
        }
    kept["vae-latent"]["what"] = (
        "the denoised target latents as they enter vae.decode: unpatchified, de-normalized with the VAE's "
        "latents_mean and latents_std (drive1870.py's vae-latent.npy)"
    )
    kept["final-video"]["what"] = "the packed normalized rows the denoise returns, [condition rows | target rows]"
    kept["condition_rows_dropped"] = lat["condition_rows"]
    kept["latent_frames_h_w"] = lat["latent_frames_h_w"]
    files["latents"] = kept
    _sound_path(arm).parent.mkdir(exist_ok=True)
    _save_npy(_sound_path(arm), audio)
    files.update(
        sound=str(_sound_path(arm)),
        sound_shape=list(audio.shape),
        sound_dtype=str(audio.dtype),
        sound_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
        sound_absmax=float(np.abs(audio).max()),
    )
    if KEEP_RAW:
        _raw_path(arm).parent.mkdir(exist_ok=True)
        raw = _raw_path(arm)
        video.tofile(str(raw) + ".tmp")
        os.replace(str(raw) + ".tmp", raw)
        files["raw"] = str(raw)
        files["raw_bytes"] = raw.stat().st_size
    try:
        mp4 = OUT / f"{name}.mp4"
        _write_mp4(video, str(mp4) + ".tmp")
        os.replace(str(mp4) + ".tmp", mp4)
        files.update(mp4=str(mp4), mp4_sha256=_sha256_file(mp4), mp4_has_sound=False)
    except Exception as e:  # the MP4 is for viewing only: the frames and the latents are the result
        files["mp4_error"] = f"{type(e).__name__}: {e}"[:300]
    files["save_s"] = round(time.time() - t, 3)
    return files


def _warm(pipeline, prompt, first, last, state):
    """The process's first clip gets an unsaved warm clip before it: job 432's request at seed WARM_SEED, unpatched,
    as job 432's own clip had."""
    if state["calls"] or not WARM:
        return None
    if _left() < WARM_NEED_S + 70.0:
        raise OutOfTime(f"{_left():.0f} s left, the warm clip needs {WARM_NEED_S + 70.0:.0f} s")
    with _no_sound_keys():
        w = _render(pipeline, prompt, _refs(first, last, REFS_432), FRAMES, WARM_SEED)
    del w["video"], w["audio"]
    _LAT.clear()
    state["calls"] += 1
    warm = {k: w[k] for k in ("cache_misses", "log_lines", "padded")}
    _append(
        OUT / "results.jsonl",
        {
            "row": "warm",
            "references": list(REFS_432),
            "seed": WARM_SEED,
            "job": JOB,
            **warm,
            "settings": w["settings"],
            "noise": w["noise"],
        },
    )
    _say(f"warm clip seed {WARM_SEED}: padded {w['padded']}, {_left():.0f} s left")
    state["last_s"] = w["call_s"]
    return warm


def _arm(pipeline, pm, arm, prompt, first, last, ctx, state):
    name = f"{arm}-s{SEED}"
    if _have(arm):
        _say(f"clip {name}: on disk, skipped")
        return
    warm = _warm(pipeline, prompt, first, last, state)
    need = (WARM_NEED_S if not state["calls"] else state.get("last_s", 30.0)) + 40.0
    if _left() < need:
        raise OutOfTime(f"{_left():.0f} s left, arm {arm} needs {need:.0f} s")
    kinds = ARM_REFS[arm]
    refs = _refs(first, last, kinds)
    patch = {}
    os.environ.pop(KEY, None)
    try:
        if arm == "on":
            os.environ[KEY] = "1"
        key = os.environ.get(KEY)
        with _no_sound_keys(), _zero_voice(pm, patch, arm in ARM_ZERO_VOICE):
            r = _render(pipeline, prompt, refs, FRAMES, SEED)
            state["calls"] += 1
    finally:
        os.environ.pop(KEY, None)
    patched = arm in ARM_ZERO_VOICE
    if patched:  # the row proves the patch ran: one call, audio rows seen, zeros returned, the function put back
        calls = patch.get("calls", [])
        ok = len(calls) == 1 and calls[0]["absmax_after"] == 0.0 and calls[0]["absmax_before"] > 0.0
        if not (ok and patch.get("restored")):
            raise RuntimeError(f"t2083 {arm}: the audio rows were not zeroed as planned: {json.dumps(patch)[:400]}")
    encode_is_the_tree_s = getattr(pm.encode_references, "__module__", "").endswith(".references")
    video, audio = r.pop("video"), r.pop("audio")
    _STOP["armed"] = False  # a stop request now waits for the clip's files and row (seconds), then ends the job
    try:
        assert video.dtype == np.uint8 and video.shape == (FRAMES, HEIGHT * 3 // 2, WIDTH), (video.dtype, video.shape)
        files = _save(arm, name, video, audio)
        expected, expected_from = ctx["noise_expected"]
        sha = hashlib.sha256(video.tobytes()).hexdigest()
        row = {
            "name": name,
            "arm": arm,
            "kind": ARM_KIND[arm],
            "anchor_fade_key": key,
            "references": list(kinds),
            "voice_rows_zeroed": patched,
            "voice_patch": patch if patched else None,
            "encode_references_is_the_tree_s_after": encode_is_the_tree_s,
            "frames_sha256": sha,
            "frames_sha256_job432": SHA_432,
            "frames_same_as_job432": sha == SHA_432,
            "noise": r["noise"],
            "noise_job432": expected,
            "noise_job432_from": expected_from,
            "noise_same_as_job432": bool(r["noise"]) and all(r["noise"].get(k) == expected[k] for k in expected),
            "padded": r["padded"],
            "logical": r["logical"],
            "keys": {k: os.environ.get(k) for k in SOUND_KEYS},
            "settings": r["settings"],
            "weights": os.environ.get("T2083_FLASH", ""),
            "task": TASK,
            "model": "HyperFlow-Flash",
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
            **{k: v for k, v in r.items() if k not in ("noise", "padded", "logical", "settings")},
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
            "aiclk_line": os.environ.get("T2083_AICLK", ""),
        }
        row = {k: v for k, v in row.items() if k not in SECONDS}
        _append(OUT / "rows.jsonl", row)
        tmp = str(_row_path(arm)) + ".tmp"
        Path(tmp).write_text(json.dumps(row) + "\n")
        os.replace(tmp, _row_path(arm))  # the row file last: the arm counts as done from here
    finally:
        _STOP["armed"] = True
    state["last_s"] = r["call_s"] + files["save_s"]
    short = {
        k: row.get(k)
        for k in (
            "name",
            "arm",
            "references",
            "voice_rows_zeroed",
            "voice_patch",
            "job",
            "steps_seen",
            "padded",
            "logical",
            "noise",
            "noise_same_as_job432",
            "frames_sha256",
            "frames_same_as_job432",
            "anchor_fade_key",
            "sound_sha256",
            "raw",
            "latents",
            "log_lines",
            "tree_commit",
        )
    }
    _append(OUT / "results.jsonl", {"row": "clip", **short})
    print("T2083 ROW " + json.dumps(short), flush=True)
    if _STOP["why"]:
        raise OutOfTime(f"{_STOP['why']} during the save of {name}")


def _run(mesh_device):
    for arm in ARMS:
        assert arm in ARM_REFS, f"unknown arm {arm}"
    todo = [a for a in ARMS if not _have(a)]
    _say(f"arms {ARMS}, to do {todo}, {_left():.0f} s left, job {JOB}")
    if not todo:
        (OUT / "done").write_text("all on disk\n")
        return
    inputs = {k: _file_pin(IN / v) for k, v in INPUTS.items()}
    prompt = (IN / INPUTS["prompt"]).read_text().strip()
    first = Image.open(IN / INPUTS["first"]).convert("RGB")
    last = Image.open(IN / INPUTS["last"]).convert("RGB")
    assert first.size == (WIDTH, HEIGHT) and last.size == (WIDTH, HEIGHT), (first.size, last.size)
    for k in SOUND_KEYS + (KEY,):  # the model loads with the sound keys and the fade key out of the environment
        os.environ.pop(k, None)
    t0 = time.time()
    pipeline, pm, pins, ladder = _build(mesh_device)
    load_s = round(time.time() - t0, 1)
    ctx = {
        "pins": pins,
        "inputs": inputs,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "driver": _file_pin(Path(__file__).resolve()),
        "env_yaml": _file_pin(os.environ.get("T2083_ENV_YAML", "")),
        "noise_expected": _expected_noise(),
    }
    _append(
        OUT / "setup.jsonl",
        {
            "job": JOB,
            "arms": ARMS,
            "todo": todo,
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
    _say(f"model loaded, tree {pins['tree_commit'][:12]}, no leaf {pins['no_leaf']}, {_left():.0f} s left")
    state = {"calls": 0}
    for arm in todo:
        _arm(pipeline, pm, arm, prompt, first, last, ctx, state)
    if all(_have(a) for a in ARMS):
        rows = {a: json.loads(_row_path(a).read_text()) for a in ARMS}
        keys = ("job", "anchor_fade_key", "padded", "noise_same_as_job432", "frames_sha256", "sound_sha256")
        table = {a: {k: rows[a].get(k) for k in keys + ("frames_same_as_job432",)} for a in ARMS}
        table["same_noise"] = len({json.dumps(rows[a].get("noise"), sort_keys=True) for a in ARMS}) == 1
        table["same_sound"] = len({rows[a].get("sound_sha256") for a in ARMS}) == 1
        table["same_latents"] = len({rows[a]["latents"]["vae-latent"]["sha256"] for a in ARMS}) == 1
        print("T2083 ARMS " + json.dumps(table), flush=True)
        (OUT / "done").write_text(f"{JOB}\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2083(mesh_device, reset_seeds):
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
