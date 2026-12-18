# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Task 2082, Flash job: HyperFlow-Flash (ref2va_bf16, 6 forwards, dense) with the request's inputs chosen per clip
from driveS2082.py's arm table (J, K, P, L, V, E, Kp, Kl, Ke; see ARMS).

Clips: T2082_CLIPS=arm:seed,... rendered in that order. Arm J is blx04 job 432's exact request (task 2080's arm `ctl`),
so J at seed 42 says in its row whether its frames_sha256 equals job 432's. The pipeline draws the start noise from the
seed alone; the driver only records the hashes of the draw. Task ref2va, 6 forwards (num_inference_steps 7), 1344x768,
243 frames, one model load. Before the process's first clip one unsaved warm clip of job 432's request (seed
T2082_WARM_SEED), as job 432 had (T2082_WARM=0 drops it). The prompt, the two pictures and the voice are read from the
arm's files for every clip, and the kept prompt, picture and reference encodes are cleared before every clip.

Per clip (name flash-swap-<arm>-s<seed>): $OUT/frames/<name>.yuv (the frames as the pipeline gave them),
$OUT/sound/<name>-raw.wav (the pipeline's samples as int16; -raw.npy has the float samples), $OUT/lat/<name>/
vae-latent.npy and final-video.npy (as drive2080.py keeps them), $OUT/<name>.mp4 (picture only), a row in
$OUT/rows.jsonl, printed as `T2082F ROW {json}`. A clip whose row is in rows.jsonl is skipped, so a job sent again
resumes; $OUT/done is written when every clip has a row.

Kept outside the tree (no file is written into it). Written by scratch/mkdriveF.py from tt-project/t2080/drive2080.py;
the arm table and the sound writer are driveS2082.py's. Settings are read by name (T2082_*).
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

OUT = Path(os.environ.get("T2082_OUT", "t2082-out"))
IN = Path(os.environ.get("T2082_IN", "/home/smarton/fasth3/data/t2082/in"))  # task 1785's inputs, the lowered voice
FX = Path("/home/smarton/fasth3/data/flash-fl-voice-packet/fixture")  # job 432's inputs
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
    # spare job: what in the two-speaker prompt loses the voice (scratch/mkprompts.py); pictures and voice are job 432's
    "Q1": ({**J432, "prompt": IN / "prompt-432-hedgehog-only.txt"}, "job 432's request, its prompt with only the hedgehog's line (one speaker)"),
    "Q2": ({**J432, "prompt": IN / "prompt-432-rabbit-only.txt"}, "job 432's request, its prompt with only the rabbit's line (one speaker)"),
    "Q3": ({**J432, "prompt": IN / "prompt-432-calm.txt"}, "job 432's request, its prompt with both lines said 'clearly, in a calm voice'"),
    "Q4": ({**J432, "prompt": IN / "prompt-1785-two.txt"}, "job 432's request, task 1785's prompt with a second speaker added"),
    "Q5": ({**J432, "prompt": IN / "prompt-1785-cheerful.txt"}, "job 432's request, task 1785's prompt said 'cheerfully'"),
}
# a clip is (arm, seed); T2082_CLIPS = "J:42,P:42,..."
CLIPS = [(c.split(":")[0], int(c.split(":")[1])) for c in os.environ.get("T2082_CLIPS", "J:42").split(",") if c]
assert all(a in ARMS for a, _ in CLIPS), CLIPS
FRAMES = int(os.environ.get("T2082_FRAMES", "243"))
WARM_SEED = int(os.environ.get("T2082_WARM_SEED", "41"))
WARM = os.environ.get("T2082_WARM", "1") == "1"
JOB = os.environ.get("T2082_JOB", "x")
DEADLINE = float(os.environ.get("T2082_DEADLINE", "0") or 0) or time.time() + 500
STOP_FILE = Path(os.environ.get("T2082_STOP_FILE") or (OUT / "stop-request"))
V6_META = os.environ.get("T2082_V6_META", "/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/meta.json")
WARM_NEED_S = float(os.environ.get("T2082_WARM_NEED_S", "150"))  # a cold clip (kernels, programs)
KEEP_RAW = os.environ.get("T2082_RAW", "1") == "1"  # the frames as the pipeline gave them (yuv420, 376 MB a clip)
WIDTH, HEIGHT, FPS, FORWARDS, TASK = 1344, 768, 24, 6, "ref2va"
# Job 432's frames (task 2069, arm control): /home/smarton/fasth3/data/t2069/out/coarse1/frames/control-s42.yuv
SHA_432 = os.environ.get("T2082_SHA_432", "3531904d5342147f01480f0e9645190002cecb8957edfaeaedf2c6264303eed4")
SOUND_KEYS = (
    "MINIMAX_H3_FLASH_AUDIO_LEVEL",
    "MINIMAX_H3_FLASH_AUDIO_LIMIT",
    "MINIMAX_H3_FLASH_VOICE_OWN_LENGTH",
    "MINIMAX_H3_PROMPT_KEYFRAMES",
)  # out of os.environ for every request (job 432's control arm had none of them)
REFS_432 = ("first", "last", "voice")  # job 432's reference order, the same for every arm
# The first render's start-noise hashes (task 1870, v6/dump/meta.json; job 432's are the same), used when
# T2082_V6_META cannot be read.
V6_NOISE = {"cond_anchor": "d53b5df415da332cd106", "video": "86f4a49fd5b0211e64e8", "audio": "0373310fab9b8f55dd36"}
KEEP_LOG = ("low-res first stage", "C2S", "does not run", "ref2va")
# The settings a request runs under, read by name at the request.
NAMES = (
    "MINIMAX_H3_FLASH_C2S "
    + " ".join(SOUND_KEYS)
    + " MINIMAX_H3_FLASH_STEPS_JOB MINIMAX_H3_LOWRES_STEPS H3_SOL_ATTN MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED "
    "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_LORA_STRENGTH "
    "MINIMAX_H3_FLASH_PATH MINIMAX_H3_MODEL_PATH TT_METAL_HOME TT_DIT_CACHE_DIR TT_METAL_OPERATION_TIMEOUT_SECONDS"
).split()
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


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _say(text):
    print(f"T2082F {time.strftime('%H:%M:%S')} {text}", flush=True)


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
    if getattr(orig, "_t2082", False):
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

    draw._t2082 = True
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
    if getattr(inner, "_t2082", False):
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

    keep._t2082 = True
    cls._decode_video = keep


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


def _refs(first, last, voice, kinds=REFS_432):  # the voice file is decoded at every call
    from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio

    make = {
        "first": lambda: MiniMaxH3Reference(image=first, anchor="first"),
        "last": lambda: MiniMaxH3Reference(image=last, anchor="last"),
    }
    if "voice" in kinds:
        wave_, rate = decode_reference_audio(str(voice))  # (channels, samples), the file's own rate
        make["voice"] = lambda: MiniMaxH3Reference(audio=wave_, sample_rate=rate)
    return [make[k]() for k in kinds]


def _load(paths):
    """A request's prompt and two pictures, read from its files at every call. The prompt rule is driveS2082.py's;
    neither prompt file has a "Generated video:" marker, so the text is drive2080.py's `.read_text().strip()`."""
    prompt = Path(paths["prompt"]).read_text().split("Generated video:", 1)[-1].strip()
    first = Image.open(paths["first"]).convert("RGB")
    last = Image.open(paths["last"]).convert("RGB")
    # the pictures are 1344x768 already, so no fit runs (the pipeline's own fit would not change them)
    assert first.size == (WIDTH, HEIGHT) and last.size == (WIDTH, HEIGHT), (first.size, last.size)
    return prompt, first, last


def _forget(pipeline):  # kept prompt and picture encodes are cleared before every clip (as drive2058.py)
    done = []
    for name in ("_prompt_reuse", "_keyframe_reuse", "_reference_rows"):
        store = getattr(pipeline, name, None)
        if hasattr(store, "clear"):
            store.clear()
            done.append(name)
    return done


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t2082 writes no cache leaf into another task's cache: {cache_dir} lacks {key}")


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

    if os.environ.get("T2082_NO_LEAF", "0") == "1":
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
        flash_path=os.environ["T2082_FLASH"],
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
        "tree_is_the_job_s": str(tree) == os.environ.get("T2082_TREE", ""),
        "decode_video_overridden_by_flash": "_decode_video" in vars(pf.MiniMaxH3FlashPipeline)
        and not getattr(vars(pf.MiniMaxH3FlashPipeline)["_decode_video"], "_t2082", False),
        "no_leaf": os.environ.get("T2082_NO_LEAF", "0") == "1",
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
    host, settings = _host(), _settings()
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


def _save_npy(path, array):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _name(clip):  # a clip is (arm, seed)
    return f"flash-swap-{clip[0]}-s{clip[1]}"


def _raw_path(clip):
    return OUT / "frames" / f"{_name(clip)}.yuv"


def _wav_path(clip):
    return OUT / "sound" / f"{_name(clip)}-raw.wav"


def _lat_dir(clip):
    return OUT / "lat" / _name(clip)


def _rows():  # rows.jsonl by clip name (a line that is no row is passed over)
    rows = {}
    try:
        lines = (OUT / "rows.jsonl").read_text().splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
            rows[row["name"]] = row
        except (ValueError, KeyError, TypeError):
            pass
    return rows


def _have(clip):  # the clip's row is in rows.jsonl (it is appended after the clip's files are written)
    return _name(clip) in _rows()


def _save(clip, name, video, out):
    """The clip's files in OUT: the raw frames, the raw sound, the latents of its decode, the picture as an MP4."""
    files, t = {}, time.time()
    lat = dict(_LAT)
    _LAT.clear()
    if "vae-latent" not in lat:
        raise RuntimeError(f"t2082: no latent kept for {name}: {lat.get('error', 'the decode hook did not run')}")
    d = _lat_dir(clip)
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
    if KEEP_RAW:
        _raw_path(clip).parent.mkdir(exist_ok=True)
        raw = _raw_path(clip)
        video.tofile(str(raw) + ".tmp")
        os.replace(str(raw) + ".tmp", raw)
        files["raw"] = str(raw)
        files["raw_bytes"] = raw.stat().st_size
        files["raw_layout"] = f"yuv420 planar, {FRAMES} frames of {WIDTH}x{HEIGHT} ({HEIGHT * 3 // 2} rows a frame), uint8"
    try:  # the sound as driveS2082.py keeps it; a failure is written into the row and the frames stay
        (OUT / "sound").mkdir(exist_ok=True)
        wav = _wav_path(clip)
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
    except Exception as e:
        files["wav_error"] = f"{type(e).__name__}: {e}"[:300]
    try:
        mp4 = OUT / f"{name}.mp4"
        _write_mp4(video, str(mp4) + ".tmp")
        os.replace(str(mp4) + ".tmp", mp4)
        files.update(mp4=str(mp4), mp4_sha256=_sha256_file(mp4), mp4_has_sound=False)
    except Exception as e:  # the MP4 is for viewing only: the frames and the latents are the result
        files["mp4_error"] = f"{type(e).__name__}: {e}"[:300]
    files["save_s"] = round(time.time() - t, 3)
    return files


def _warm(pipeline, state):
    """The process's first clip gets an unsaved warm clip before it: job 432's request at seed WARM_SEED, unpatched,
    as job 432's own clip had."""
    if state["calls"] or not WARM:
        return None
    if _left() < WARM_NEED_S + 70.0:
        raise OutOfTime(f"{_left():.0f} s left, the warm clip needs {WARM_NEED_S + 70.0:.0f} s")
    prompt, first, last = _load(J432)  # job 432's request, whatever the first clip's arm is
    with _no_sound_keys():
        w = _render(pipeline, prompt, _refs(first, last, J432["voice"]), FRAMES, WARM_SEED)
    del w["video"], w["out"]
    _LAT.clear()
    state["calls"] += 1
    warm = {k: w[k] for k in ("call_s", "sections", "step_gaps", "forward_s", "cache_misses", "log_lines", "padded")}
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
    _say(f"warm clip seed {WARM_SEED}: call {w['call_s']} s, padded {w['padded']}, {_left():.0f} s left")
    state["last_s"] = w["call_s"]
    return warm


def _clip(pipeline, clip, ctx, state):
    arm, seed = clip
    name = _name(clip)
    if _have(clip):
        _say(f"clip {name}: its row is in rows.jsonl, skipped")
        return
    warm = _warm(pipeline, state)
    need = (WARM_NEED_S if not state["calls"] else state.get("last_s", 30.0)) + 40.0
    if _left() < need:
        raise OutOfTime(f"{_left():.0f} s left, clip {name} needs {need:.0f} s")
    t_clip = time.time()
    paths, what = ARMS[arm]
    swapped = [k for k in ("prompt", "voice", "first", "last") if str(paths[k]) != str(J432[k])]
    inputs = {k: _file_pin(v) for k, v in paths.items()}
    prompt, first, last = _load(paths)  # the arm's prompt and pictures, read for this clip
    refs = _refs(first, last, paths["voice"])  # the arm's voice, decoded for this clip
    _say(f"clip {name} starts ({what}), {_left():.0f} s left")
    with _no_sound_keys():
        r = _render(pipeline, prompt, refs, FRAMES, seed)
        state["calls"] += 1
    video, out = r.pop("video"), r.pop("out")
    _STOP["armed"] = False  # a stop request now waits for the clip's files and row (seconds), then ends the job
    try:
        assert video.dtype == np.uint8 and video.shape == (FRAMES, HEIGHT * 3 // 2, WIDTH), (video.dtype, video.shape)
        files = _save(clip, name, video, out)
        expected, expected_from = ctx["noise_expected"]
        sha = hashlib.sha256(video.tobytes()).hexdigest()
        row = {
            "name": name,
            "arm": arm,
            "seed": seed,
            "request": what,
            "swapped": swapped,  # the inputs that are not job 432's
            "inputs": inputs,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_chars": len(prompt),
            "references": list(REFS_432),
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
            "weights": os.environ.get("T2082_FLASH", ""),
            "task": TASK,
            "model": "HyperFlow-Flash",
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
            "load_s": ctx["load_s"],
            "driver": ctx["driver"],
            "env_yaml": ctx["env_yaml"],
            "aiclk_line": os.environ.get("T2082_AICLK", ""),
            "clip_s": round(time.time() - t_clip, 3),  # this clip from its input read to its row: the cost of one more clip
        }
        _append(OUT / "rows.jsonl", row)  # the row last: the clip counts as done from here
    finally:
        _STOP["armed"] = True
    state["last_s"] = r["call_s"] + files["save_s"]
    short = {
        k: row.get(k)
        for k in (
            "name",
            "arm",
            "seed",
            "request",
            "swapped",
            "job",
            "frames_sha256",
            "frames_same_as_job432",
            "noise_same_as_job432",
            "noise",
            "call_s",
            "clip_s",
            "save_s",
            "steps_seen",
            "padded",
            "logical",
            "raw",
            "wav",
            "wav_sha256",
            "wav_error",
            "sound_peak",
            "sound_s",
            "tree_commit",
            "prompt_sha256",
            "inputs",
        )
    }
    _append(OUT / "results.jsonl", {"row": "clip", **short})
    print("T2082F ROW " + json.dumps(short), flush=True)
    if _STOP["why"]:
        raise OutOfTime(f"{_STOP['why']} during the save of {name}")


def _run(mesh_device):
    todo = [c for c in CLIPS if not _have(c)]
    _say(f"clips {CLIPS}, to do {todo}, {_left():.0f} s left, job {JOB}")
    if not todo:
        (OUT / "done").write_text("all on disk\n")
        return
    # every file the clips' arms and the warm clip (J) name is read once before the model loads
    inputs = {a: {k: _file_pin(v) for k, v in ARMS[a][0].items()} for a in sorted({"J"} | {a for a, _ in todo})}
    for a, pins_ in inputs.items():
        assert all(p["sha256"] for p in pins_.values()), (a, pins_)
        _load(ARMS[a][0])  # the prompt reads and both pictures are 1344x768, before the model loads
    for k in SOUND_KEYS:  # the model loads with the sound keys out of the environment
        os.environ.pop(k, None)
    t0 = time.time()
    pipeline, pm, pins, ladder = _build(mesh_device)
    load_s = round(time.time() - t0, 1)
    ctx = {
        "pins": pins,
        "load_s": load_s,
        "driver": _file_pin(Path(__file__).resolve()),
        "env_yaml": _file_pin(os.environ.get("T2082_ENV_YAML", "")),
        "noise_expected": _expected_noise(),
    }
    _append(
        OUT / "setup.jsonl",
        {
            "job": JOB,
            "clips": [list(c) for c in CLIPS],
            "todo": [list(c) for c in todo],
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
    _say(f"model loaded in {load_s} s, tree {pins['tree_commit'][:12]}, no leaf {pins['no_leaf']}, {_left():.0f} s left")
    state = {"calls": 0}
    for clip in todo:
        _clip(pipeline, clip, ctx, state)
    if all(_have(c) for c in CLIPS):
        (OUT / "done").write_text(f"{JOB}\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_f2082(mesh_device, reset_seeds):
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
