"""drive_t1216.py: task #1216's chain of start-frame HyperFlow clips on base H3 in blx04 jobs, lossless frames out
(run1216.sh starts it). Task #1203's driver (built on #1136's) with a start-frame-only chain of up to 8 links: a plan
token <clip 1's token>-k<1..8> is link k, seed + k - 1, and for k > 1 it starts from clip k-1's last frame taken the
way a stream client gets it (client_last_frame: serving's frame-0 pin, the served x264 encode, the last frame decoded).
The VAE encoder is float32 (the job fails at load if it is not).

A clip is a plan token ex4s-n<frames>-f<forwards>-a-s<seed>, its name <label>-<token>: case ex4 (the text after
'Generated video:' of chat-int's mode_matrix_inputs/ex4/prompt.txt) with serving's ex4 start frame, cover-cropped to
1344x768 (T1216_FRAME), sent as image=; 124 frames (the served 5 s clip) or 243 frames (10 s), 1344x768, sound. Only
arm a of task #1151's driver is left (its chained, lifted and end-frame arms cannot be asked for). The label's first
two letters name the adapter: hf HyperFlow 8 forwards, lx LightX2V 4 forwards. The load record and each clip record
carry what the loaded pipeline holds (attention schedule, low-res forwards, matmul fidelities, step cache default),
read by script, so a table row copies them and nobody types them.
Kept per clip: <name>.yuv (yuv420p frames), <name>.aud.npy, <name>.rows.npy (the final latent rows the decode got,
condition rows first), <name>.enc.npy (the rows the keyframe encode returned, before the noise is mixed in),
<name>.start.png and <name>.json (written last: a clip is kept when it exists; a later job skips kept clips).
The start noise of a one-keyframe request depends only on the seed and the clip's shape: its sha256 is in each
record and must be tt-metal main's (task #1108's record), so those arms start from one noise. Arm e has two
keyframes, so its conditioning noise and with it the start noise differ: recorded, not checked. T1216_PLAN is what
the job must keep (all kept: the file `done`), T1216_OPT what it adds while the time allows. The transformer's
converted weights are read from the cache, never written.
"""
# READY1216
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1216_ROOT"])
DEADLINE = float(os.environ["T1216_DEADLINE"])
LABEL = os.environ.get("T1216_LABEL", "")
JOB = os.environ.get("T1216_JOB", "")
COMMIT = os.environ.get("T1216_COMMIT", "")  # the tree copy's commit, as run1216.sh checked it
PLAN = [x for x in os.environ.get("T1216_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1216_OPT", "").split(",") if x]
ADAPTER = os.environ.get("T1216_ADAPTER", "")
FRAME = os.environ.get("T1216_FRAME", "")
END = os.environ.get("T1216_END", "")
SET = [x for x in os.environ.get("T1216_SET", "").split(",") if x]  # the switches the arm sets (run1216.sh), by name
# label -> the adapter's video shift, audio shift, forwards, digest start
ADAPTERS = {"hf": (12.0, 3.0, 8, "9297f4505bfd"), "lx": (6.0, 3.0, 4, "97b775707bb5")}
MODEL = LABEL[:2]
# tt-metal main's start noise (task #1108, blx04 job 053, results.jsonl): (seconds, seed) -> video, audio
MAIN_NOISE = {(10, 44): {"video": "3cf73970d8b8d41b", "audio": "2661cf4b2d127018"}}
FRAMES = {124: 5, 243: 10}  # frames of a clip: its seconds as served (124 frames is the served 5 s clip)
# arm -> levels added to every RGB value of the start picture ("shadow": more in the dark, see start_picture)
LIFT = {"a": 0, "b": 0, "e": 0, "c": 2, "d": 2, "g": 1, "h": 1, "s": "shadow", "t": "shadow"}
CHAIN = {"b": "a", "d": "c", "h": "g", "t": "s"}  # arm -> the arm whose clip's last frame is its start picture

TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 121620}))
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE",
            "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_FIRST_LATENT_HOLD")
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1216", "low-res", "lowres", "LoFi", "fidelity", "hyperflow",
        "turbo adapter", "step cache", "skipped")


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, "commit": COMMIT, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _write(name, rec):
    tmp = ROOT / f"{name}.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, "commit": COMMIT, **rec}, indent=1))
    os.replace(tmp, ROOT / name)


def _host():
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemFree", "MemAvailable"):
                mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {"load1": round(os.getloadavg()[0], 1), **mem}


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def last_frame_rgb(path):
    """The last stored frame of a kept clip as RGB uint8: the BT.601 limited-range inverse of its planar yuv420p frame
    (chroma planes resized bilinearly), rounded. Returns (rgb, frame index)."""
    size = HEIGHT * 3 // 2 * WIDTH
    m = np.memmap(path, np.uint8, "r")
    n = m.size // size
    assert n and m.size == n * size, f"{path}: {m.size} bytes is no whole number of {WIDTH}x{HEIGHT} yuv420p frames"
    f = np.array(m[(n - 1) * size:n * size]).reshape(HEIGHT * 3 // 2, WIDTH)
    q = HEIGHT // 4  # a chroma plane is HEIGHT/2 x WIDTH/2 bytes = HEIGHT/4 rows of the planar frame
    y = (f[:HEIGHT].astype(np.float32) - 16.0) * (255.0 / 219.0)
    u, v = ((np.asarray(Image.fromarray(f[HEIGHT + i * q:HEIGHT + (i + 1) * q].reshape(HEIGHT // 2, WIDTH // 2)).resize(
        (WIDTH, HEIGHT), Image.BILINEAR), np.float32) - 128.0) * (255.0 / 224.0) for i in (0, 1))
    rgb = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), n - 1


def _applied(pipeline):
    """The matmul fidelities and all-gather matmul mode the first transformer block holds after the load (best effort;
    task 1143's reader)."""
    out = {}
    try:
        b = pipeline._transformer.transformer_blocks[0]
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    for key, read in (
        ("agmm_pins", lambda: b._ff1_pins is not None),
        ("use_fused_agmm", lambda: b.use_fused_agmm),
        ("ff1_fidelity", lambda: b.ff1_compute_kernel_config.math_fidelity),
        ("ff1_pin_fidelity", lambda: next(iter(b._ff1_pins.values())).compute_kernel_config.math_fidelity if b._ff1_pins else None),
        ("qkv_fidelity", lambda: b.attn.qkv_compute_kernel_config.math_fidelity),
        ("sdpa_fidelity", lambda: b.attn.sdpa_matmul_fidelity),
    ):
        try:
            out[key] = str(read())[:80]
        except Exception as e:
            out[key] = f"unknown: {type(e).__name__}"
    return out


def _try(read):
    try:
        return read()
    except Exception as e:
        return f"unknown: {type(e).__name__}"


def clip_of(token):
    """ex4s-n<frames>-f<forwards>-a-s<seed>: arm a only (tree defaults, no switch set); 124 frames or 10 s (243)."""
    m = re.fullmatch(r"ex4s-n(\d+)-f(\d+)-([ae])-s(\d+)", token)
    assert m, f"plan token {token!r}"
    frames, forwards, mode, seed = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
    assert frames in FRAMES and policy.get_num_frames(FRAMES[frames]) == frames, f"token {token}: {frames} frames is not a clip of {FRAMES}"
    assert forwards == ADAPTERS[MODEL][2], f"token {token}: {LABEL} runs {ADAPTERS[MODEL][2]} forwards"
    return {"name": f"{LABEL}-{token}", "token": token, "case": "ex4", "dur": FRAMES[frames], "frames": frames,
            "forwards": forwards, "mode": mode, "seed": seed, "source": None}


_clip_of0 = clip_of


def clip_of(token):  # noqa: F811
    """<clip 1's token>-k<1..8>: link k of a start-frame chain (arm a: one keyframe, no end picture). Clip k takes
    seed + k - 1; clip k > 1 starts from clip k-1's last frame as a stream client gets it (client_last_frame)."""
    m = re.fullmatch(r"(ex4s-n\d+-f\d+-a-s)(\d+)-k([1-8])", token)
    assert m, f"plan token {token!r}: only chain links ex4s-n<frames>-f<forwards>-a-s<seed>-k<1..8>"
    k, seed0 = int(m.group(3)), int(m.group(2))
    c = _clip_of0(f"{m.group(1)}{seed0 + k - 1}")
    c.update(name=f"{LABEL}-{token}", token=token, link=k,
             source=f"{LABEL}-{m.group(1)}{seed0}-k{k - 1}" if k > 1 else None)
    return c


M601 = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]]) / 255.0
O601 = np.array([16.0, 128.0, 128.0])
PIN_HANDOFF_FRAMES = 8  # sulphur ltx_server/h3.py
X264 = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-r", "24"]  # h3.py X264_ARGS, no sound


def yuv420p_frame(rgb):
    """h3.py _yuv420p_frame: (H, W, 3) uint8 RGB -> one yuv420p planar frame, BT.601 limited, chroma the 2x2 mean."""
    yuv = np.asarray(rgb, dtype=np.float64) @ M601.T + O601
    y, cb, cr = yuv[..., 0], yuv[..., 1], yuv[..., 2]
    h, w = y.shape

    def sub(c):
        return c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    planes = [np.clip(np.rint(c), 0, 255).astype(np.uint8).ravel() for c in (y, sub(cb), sub(cr))]
    return np.concatenate(planes).reshape(h * 3 // 2, w)


def pin_first_frame(v, rgb):
    """h3.py pin_first_frame for yuv420p planar uint8 (T, H*3//2, W): frame 0 = the start picture, frames 1..7 take
    the difference over on a cosine fade."""
    frame = yuv420p_frame(rgb)
    res = frame.astype(np.float32) - v[0].astype(np.float32)
    v[0] = frame
    for i in range(1, min(PIN_HANDOFF_FRAMES, v.shape[0])):
        x = v[i].astype(np.float32) + 0.5 * (1.0 + math.cos(math.pi * i / PIN_HANDOFF_FRAMES)) * res
        v[i] = np.clip(np.rint(x), 0, 255)
    return v


def client_last_frame(source, root=None):
    """Kept clip `source`'s last frame the way a stream client gets it, as RGB uint8: serving's frame-0 pin on the
    lossless frames (its own start picture, <source>.start.png), the served encode (x264 veryfast crf 17) kept as
    <source>.served.mp4, and that file's last frame decoded by ffmpeg to <source>.last.png (chat-run/chain8.sh's
    command; that script takes frame 240 of 243, this one the last, 242). Host only. Returns (rgb, origin)."""
    root = Path(root) if root else ROOT
    size = HEIGHT * 3 // 2 * WIDTH
    m = np.memmap(root / f"{source}.yuv", np.uint8, "r")
    n = m.size // size
    assert n > PIN_HANDOFF_FRAMES and m.size == n * size, f"{source}.yuv: {m.size} bytes is no whole number of frames"
    v = m.reshape(n, HEIGHT * 3 // 2, WIDTH)
    with Image.open(root / f"{source}.start.png") as im:
        start = np.asarray(im.convert("RGB"), dtype=np.uint8)
    head = pin_first_frame(np.array(v[:PIN_HANDOFF_FRAMES]), start)
    mp4, png, t0 = root / f"{source}.served.mp4", root / f"{source}.last.png", time.perf_counter()
    tmp = root / f"{source}.served.tmp.mp4"
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{WIDTH}x{HEIGHT}",
                            "-r", "24", "-i", "-", *X264, str(tmp)], stdin=subprocess.PIPE)
    enc.stdin.write(head.tobytes())
    for i in range(PIN_HANDOFF_FRAMES, n, 16):
        enc.stdin.write(np.array(v[i:i + 16]).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0, f"{source}: the served encode failed"
    os.replace(tmp, mp4)
    png.unlink(missing_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf", f"select=eq(n\\,{n - 1})", "-vsync", "0",
                    "-frames:v", "1", str(png)], check=True, stdin=subprocess.DEVNULL)
    with Image.open(png) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    assert rgb.shape == (HEIGHT, WIDTH, 3), f"{png}: {rgb.shape}"
    return rgb, {"chained_from": source, "frame": n - 1, "frames": n, "served_mp4": mp4.name,
                 "taken": "frame-0 pin, x264 veryfast crf 17, last frame decoded by ffmpeg",
                 "served_mp4_sha256": hashlib.sha256(mp4.read_bytes()).hexdigest()[:16],
                 "client_frame_s": round(time.perf_counter() - t0, 2)}


def start_picture(c):
    """The arm's start picture as RGB uint8 (HEIGHT, WIDTH, 3), and where it came from."""
    if c["source"]:
        rgb, origin = client_last_frame(c["source"])
    else:
        with Image.open(FRAME) as im:
            rgb = np.asarray(im.convert("RGB"))
        origin = {"file": FRAME}
    lift = LIFT[c["mode"]]
    if lift == "shadow":
        y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        add = np.clip(np.rint(3.1 - 0.0115 * y), 0, None).astype(np.int16)[..., None]
        origin["lift_levels"] = {str(k): int((add == k).sum()) for k in np.unique(add)}
        rgb = np.clip(rgb.astype(np.int16) + add, 0, 255).astype(np.uint8)
    elif lift:
        rgb = np.clip(rgb.astype(np.int16) + lift, 0, 255).astype(np.uint8)
    return rgb, {**origin, "lift": lift}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1216(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1216_CASES"]))
    assert MODEL in ADAPTERS and ADAPTER, (LABEL, ADAPTER)
    for k in (*SOL_KEYS, "H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert k in SET or k not in os.environ, f"{k}={os.environ[k]!r}: a switch the arm (T1216_SET) does not name"
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "empty plan"
    with Image.open(FRAME) as im:
        assert im.size == (WIDTH, HEIGHT), f"{FRAME}: {im.size}"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1216_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's leaf is a link into another owner's cache: read it, never write there
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes 280-450 s, no clip would fit after it
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1216 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1216 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
        vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER,
        lora_path=ADAPTER, lora_strength=1.0, video_shift=ADAPTERS[MODEL][0], audio_shift=ADAPTERS[MODEL][1])
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    preset = pipeline._sol_preset()
    vae = pipeline._vae
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "adapter": ADAPTER, "transformer_cache": cached or None,
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "dit_weight_mode": pipeline._dit_weight_mode(),
        "trace_denoise": pipeline.trace_denoise, "switches": switches, "requested_sol": str(requested),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "sol_presets": {k: str(v) for k, v in policy.SOL_PRESETS.items()},
        "sol_default_on": {k: v for k, v in policy.SOL_DEFAULT_ON.items()}, "sol_default_on_text": dict(getattr(policy, "SOL_DEFAULT_ON_TEXT", {})),
        "lowres_defaults": [[str(k[0])[:12], *k[1:], *v] for k, v in pm.LOWRES_DEFAULTS.items()],
        "keyframe_noise_aug": str(getattr(pm, "MINIMAX_H3_KEYFRAME_NOISE_AUG", None)),
        "keyframe_encode_seed": str(getattr(pm, "MINIMAX_H3_KEYFRAME_ENCODE_SEED", None)),
        "vae_encoder_dtype": str(vae.dtype),
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "host": _host(),
        "applied": _applied(pipeline), "adaln_curve": _try(lambda: bool(getattr(pipeline._transformer, "adaln_curve", False))),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())), "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
    })
    logger.info(f"T1216 load {load_s} s, weights {str(weights)[:12]}, preset {preset}, requested sol {requested}")
    assert str(weights).startswith(ADAPTERS[MODEL][3]) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
    assert (getattr(pipeline, "hyperflow", None) is not None) == (MODEL == "hf"), LABEL
    assert preset == {"hf": "hyperflow", "lx": "lightx2v"}[MODEL], preset
    assert vae.dtype == ttnn.float32, f"the VAE encoder is {vae.dtype}, not float32: this is not the landed default"
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0, encode0 = pipeline._decode_video, ttnn.begin_trace_capture, pipeline._encode_keyframes

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def encode(*args, **kw):  # the start-frame encode: what went in (the prepared picture) and the rows that came out
        out = encode0(*args, **kw)
        try:
            keyframes = kw["keyframes"] if "keyframes" in kw else args[-1]
            held["keyframes"] = [np.asarray(k.convert("RGB") if hasattr(k, "convert") else k).copy() for k in keyframes]
            held["encoded"] = out.detach().cpu().float().numpy().copy()
        except Exception as e:
            req["encode_capture_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["decode_args"] = (vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows)
        req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture, pipeline._encode_keyframes = decode, capture, encode
    compiled = set()

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1216 out of time: {stopped[-1]}")
            return True
        return False

    def render(c):
        name, forwards = c["name"], c["forwards"]
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last_t, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        picture, origin = start_picture(c)
        Image.fromarray(picture).save(ROOT / f"{name}.start.png")
        pictures = {"image": Image.fromarray(picture)}
        if c["mode"] == "e":
            with Image.open(c.get("end", END)) as im:
                assert im.size == (WIDTH, HEIGHT), f"{END}: {im.size}"  # cover-cropped as serving does, before the call
                pictures["last_image"] = im.convert("RGB")
            origin["end_file"], origin["end_size"] = c.get("end", END), list(pictures["last_image"].size)
        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        asked = forwards + 1  # serving: an adapter's forwards plus one (h3.turbo_steps)
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        asked_schedule = pipeline._requested_sol_schedule()
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(cases[c["case"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=asked,
                           num_frames=c["frames"], height=HEIGHT, width=WIDTH, **pictures)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            schedule = getattr(pipeline, "_sol_schedule", None)
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines if "low-res first stage" in x), None)
        n_low = int(low.group(1)) if low else 0
        if schedule is None:
            pattern = "L" * n_low + "d" * (forwards - n_low)
        else:
            pattern = "".join("L" if fs else "d" if f else "s" for f, fs in zip(flags[-forwards:], first[-forwards:]))
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": "start and end frame" if c["mode"] == "e" else "start frame", "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "mode": c["mode"], "arm_env": {k: os.environ.get(k) for k in SET}, "start_picture": {**origin, "sha256": _sha(picture)},
            "size": f"{WIDTH}x{HEIGHT}", "frames": c["frames"],
            "prompt_sha256": cases[c["case"]]["sha256"][:12], "prompt_chars": cases[c["case"]]["chars"], "weights": weights,
            "pattern_ran": pattern, "lowres_forwards": n_low, "lowres_latent": low.group(3) if low else None,
            "sol_schedule": str(schedule), "sol_asked": str(asked_schedule), "sol_key": str(getattr(pipeline, "_sol_key", None)),
            **req, "num_inference_steps": asked, "adapter": ADAPTER, "vae_encoder_dtype": str(vae.dtype),
            "step_cache_default": _try(lambda: policy.step_cache_default(asked, pm.video_latent_num_frames(c["frames"]), weights, keyframe_anchors=("first",))),
            "step_cache_log": [x for x in lines if "step cache" in x][:4], "applied": _applied(pipeline),
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
        }
        keyframes = held.get("keyframes") or []
        checks = [
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (len(pattern) == forwards, f"pattern {pattern!r} for {forwards} forwards"),
            (req.get("noise_sha256") == [MAIN_NOISE[(c["dur"], c["seed"])]] if (c["dur"], c["seed"]) in MAIN_NOISE and len(pictures) == 1 else True,
             f"start noise {req.get('noise_sha256')} is not main's {MAIN_NOISE.get((c['dur'], c['seed']))}"),
            (len(keyframes) == len(pictures) and keyframes[0].shape == picture.shape and bool((keyframes[0] == picture).all()),
             f"the encoder's first picture is not the one sent ({[list(k.shape) for k in keyframes]})"),
        ]
        rec["warnings"] = [why for ok, why in checks if not ok]
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            _append("renders.jsonl", rec)
            raise error
        if "decode_args" in held:
            rows = held["decode_args"][1].detach().cpu().float().numpy()
            np.save(ROOT / f"{name}.rows.npy", rows)
            rec["latent_sha256"], rec["latent_shape"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16], list(rows.shape)
        if "encoded" in held:
            np.save(ROOT / f"{name}.enc.npy", held["encoded"])
            rec["encoded_sha256"], rec["encoded_shape"] = _sha(held["encoded"]), list(held["encoded"].shape)
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
        rec["save_s"] = round(time.perf_counter() - end, 2)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x or "low-res" in x or "LoFi" in x][:8]
        _write(f"{name}.json", kept)
        logger.info(f"T1216 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {pattern}, schedule {schedule}, "
                    f"noise {req.get('noise_sha256')}, latent {rec.get('latent_sha256')}, warnings {rec['warnings'] or 'none'}")

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            if c["source"] and not (ROOT / f"{c['source']}.json").exists():
                stopped.append(f"{name}: its source clip {c['source']} is not kept")
                continue
            two = c["mode"] == "e"  # a second keyframe is a new packed shape: its first clip traces again
            need = 25.0 + c["forwards"] * 2.5 + (50.0 if two not in compiled else 0.0)
            if out_of_time(name, need):
                break
            render(c)
            compiled.add(two)
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1216 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture, pipeline._encode_keyframes = decode0, capture0, encode0
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1216 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
