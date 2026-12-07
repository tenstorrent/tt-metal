# task 1429: a copy of t1419/drive_t1419.py with the fast-HyperFlow arms (ARMS1429, labels hff*) added: per-clip switches, a sub-grid of the file's nodes, small first forwards
"""drive_t1205.py: task #1205's start-frame clips of one model (label) in one blx04 job, lossless frames out
(run1205.sh starts it). Built on task #1136's driver; every clip runs the landed head's default path (no switch set),
so the VAE encoder is float32 (the job fails at load if it is not).

A clip is a plan token ex4s-n<frames>-f<forwards>-a-s<seed>, its name <label>-<token>: case ex4 (the text after
'Generated video:' of chat-int's mode_matrix_inputs/ex4/prompt.txt) with serving's ex4 start frame, cover-cropped to
1344x768 (T1205_FRAME), sent as image=; 124 frames (the served 5 s clip) or 243 frames (10 s), 1344x768, sound. Only
arm a of task #1151's driver is left (its chained, lifted and end-frame arms cannot be asked for). The label's first
two letters name the adapter: hf HyperFlow 8 forwards, lx LightX2V 4 forwards. The load record and each clip record
carry what the loaded pipeline holds (attention schedule, low-res forwards, matmul fidelities, step cache default),
read by script, so a table row copies them and nobody types them.
Kept per clip: <name>.yuv (yuv420p frames), <name>.aud.npy, <name>.rows.npy (the final latent rows the decode got,
condition rows first), <name>.enc.npy (the rows the keyframe encode returned, before the noise is mixed in),
<name>.start.png and <name>.json (written last: a clip is kept when it exists; a later job skips kept clips).
The start noise of a one-keyframe request depends only on the seed and the clip's shape: its sha256 is in each
record and must be tt-metal main's (task #1108's record), so those arms start from one noise. Arm e has two
keyframes, so its conditioning noise and with it the start noise differ: recorded, not checked. T1205_PLAN is what
the job must keep (all kept: the file `done`), T1205_OPT what it adds while the time allows. The transformer's
converted weights are read from the cache, never written.
"""
# READY1205
import dataclasses
import hashlib
import json
import os
import re
import math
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

ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
LABEL = os.environ.get("T1205_LABEL", "")
JOB = os.environ.get("T1205_JOB", "")
COMMIT = os.environ.get("T1205_COMMIT", "")  # the tree copy's commit, as run1205.sh checked it
PLAN = [x for x in os.environ.get("T1205_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1205_OPT", "").split(",") if x]
ADAPTER = os.environ.get("T1205_ADAPTER", "")
FRAME = os.environ.get("T1205_FRAME", "")
END = os.environ.get("T1205_END", "")
CASE1429 = os.environ.get("T1429_CASE", "ex4")  # task 1429: the scene of an hff* job; "mo" is the motion scene, sent as text alone (mode t)
SET = [x for x in os.environ.get("T1205_SET", "").split(",") if x]  # the switches the arm sets (run1205.sh), by name
# label -> the adapter's video shift, audio shift, forwards, digest start
ADAPTERS = {"hf": (12.0, 3.0, 8, "9297f4505bfd"), "lx": (6.0, 3.0, 4, os.environ.get("T1205_DIGEST", "97b775707bb5"))}
MODEL = LABEL[:2]
# tt-metal main's start noise (task #1108, blx04 job 053, results.jsonl): (seconds, seed) -> video, audio
MAIN_NOISE = {(10, 44): {"video": "3cf73970d8b8d41b", "audio": "2661cf4b2d127018"}}
FRAMES = {107: 4, 124: 5, 158: 6, 175: 7, 192: 8, 226: 9, 243: 10}  # frames of a clip: its seconds as served (124 frames is the served 5 s clip)
# arm -> levels added to every RGB value of the start picture ("shadow": more in the dark, see start_picture)
LIFT = {"a": 0, "b": 0, "e": 0, "c": 2, "d": 2, "g": 1, "h": 1, "s": "shadow", "t": "shadow"}
CHAIN = {"b": "a", "d": "c", "h": "g", "t": "s"}  # arm -> the arm whose clip's last frame is its start picture
# The chain of order o469 (a label lxhc*; rule: /home/smarton/fasth3/private/lx-fl-pops/repro/RULE-CHAIN.txt). A plan token is
# <arm>-k<clip number>: start frame only, 243 frames, seed 43 + k; clip k > 1 starts from the last frame of the arm's clip k-1
# as a client gets it (client_frame). arm -> what it changes: blur = Gaussian sigma (pixels) on every start picture before
# conditioning (fed_back_only: the arm has no clip 1, its clip 2 starts from arm a's clip 1); aug = the keyframe's
# conditioning strength (pm.MINIMAX_H3_KEYFRAME_NOISE_AUG, 0.999 in the tree) for the arm's clips; forwards; video_shift;
# level = the fed-back picture's detail brought down to this share of the first picture's (level_detail: task 1215's
# level.py, a closed loop on the measure, not a fixed blur), clip 2 on; match = the fed-back picture's luma mean and spread
# and its saturation brought to the first picture's (match_tone), before the levelling, clip 2 on.
ARMS = {"a": {}, "b06": {"blur": 0.6}, "b09": {"blur": 0.9}, "bf06": {"blur": 0.6, "fed_back_only": True},
        "lev085": {"level": 0.85, "fed_back_only": True},
        "mlev085": {"match": True, "level": 0.85, "fed_back_only": True}, "m": {"match": True, "fed_back_only": True},
        "c95": {"aug": 0.95}, "c85": {"aug": 0.85}, "d": {"forwards": 8}, "e9": {"video_shift": 9.0}, "e3": {"video_shift": 3.0}}
# task 1429's arms (labels hff*). nodes: the nodes of the file's 9-point grid a clip steps (fewer forwards on HyperFlow's
# own grid; the end points follow, each forward aims at the next node). low: that many first forwards at 2/3 size, then
# the learned upscaler and the grid's remaining forwards at full size. env: Sol attention keys of the request.
# tail_dense: the last forwards of a Sol clip run dense.
ARMS1429 = {
    "S": {},
    "B6": {"nodes": [0, 2, 4, 5, 6, 7, 8]}, "B5": {"nodes": [0, 2, 4, 6, 7, 8]}, "B4": {"nodes": [0, 2, 4, 6, 8]},
    "C62": {"low": 6}, "C42": {"nodes": [0, 2, 4, 5, 6, 7, 8], "low": 4},
    "C32": {"nodes": [0, 2, 4, 6, 7, 8], "low": 3}, "C31": {"nodes": [0, 2, 4, 6, 8], "low": 3},
    "C41": {"nodes": [0, 2, 4, 5, 6, 8], "low": 4}, "C51": {"nodes": [0, 2, 4, 5, 6, 7, 8], "low": 5},
    "A1": {"env": {"H3_SOL_ATTN": "1"}},
    "A2": {"env": {"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "2"}},
    "A3": {"env": {"H3_SOL_ATTN": "1"}, "tail_dense": 2},
    "E31": {"nodes": [0, 2, 4, 6, 8], "low": 3, "env": {"H3_SOL_ATTN": "1", "H3_SOL_COUNT_LOWRES": "1"}},
    "E32": {"nodes": [0, 2, 4, 6, 7, 8], "low": 3, "env": {"H3_SOL_ATTN": "1", "H3_SOL_COUNT_LOWRES": "1"}},
    "E42": {"nodes": [0, 2, 4, 5, 6, 7, 8], "low": 4, "env": {"H3_SOL_ATTN": "1", "H3_SOL_COUNT_LOWRES": "1"}},
    # wave 2 (06:15 PST 12-07), after C32/C42/C62 raised the still-background flicker by 14-30%: the full-size forwards
    # start one node higher (0.297: H32 2 of them, C33 3), E33 is C33 with Sol, K32 is C32 with a bicubic upscale (names: one capital + digits).
    "H32": {"nodes": [0, 2, 4, 5, 7, 8], "low": 3}, "C33": {"nodes": [0, 2, 4, 5, 6, 7, 8], "low": 3},
    "E33": {"nodes": [0, 2, 4, 5, 6, 7, 8], "low": 3, "env": {"H3_SOL_ATTN": "1", "H3_SOL_COUNT_LOWRES": "1"}},
    "K32": {"nodes": [0, 2, 4, 6, 7, 8], "low": 3, "env": {"MINIMAX_H3_LOWRES_UPSCALE": "bicubic"}},
    # 2 small forwards down to 0.297, then 2 full ones (0.297 -> 0.068 -> 0); E22 runs both full ones with Sol.
    "C22": {"nodes": [0, 3, 5, 7, 8], "low": 2},
    "E22": {"nodes": [0, 3, 5, 7, 8], "low": 2, "env": {"H3_SOL_ATTN": "1", "H3_SOL_COUNT_LOWRES": "1", "H3_SOL_DENSE_STEPS": "2"}},
    # wave 3 (06:40 PST 12-07), after B4 and C31 showed that one last step from 0.161 flickers 4x: the small stage runs
    # down to 0.068 and one dense full-size forward ends the clip (0.068 -> 0). C51 above has 5 small forwards, F41 4,
    # F31 3; K41 is F41 with a bicubic upscale.
    "F41": {"nodes": [0, 2, 4, 6, 7, 8], "low": 4}, "F31": {"nodes": [0, 2, 4, 7, 8], "low": 3},
    "K41": {"nodes": [0, 2, 4, 6, 7, 8], "low": 4, "env": {"MINIMAX_H3_LOWRES_UPSCALE": "bicubic"}},
    # wave 4 (08:30 PST 12-07), dense forwards on a re-spaced grid whose last two nodes are 0.297 and 0.068 (task 1432:
    # the still-pixel pulse is set by the first forwards' guess and falls when the last ones start low): R5 is B5 with
    # 0.297 for 0.161, R4 is 1.0 0.703 0.297 0.068 0 (B4 ended with one step from 0.161), R3 and R2 are the 3 and 2
    # forward ends of the same idea (R2 is the only dense arm inside 8.0 s).
    "R5": {"nodes": [0, 2, 4, 5, 7, 8]}, "R4": {"nodes": [0, 3, 5, 7, 8]}, "R3": {"nodes": [0, 4, 7, 8]}, "R2": {"nodes": [0, 5, 8]},
    # arm D, the tree's step cache (a forward reuses the last computed forward's blocks 1.. while its first block's
    # output moved less than the threshold): D1 at the base model's served value, D2 looser. Served grid, 8 forwards.
    "D1": {"env": {"MINIMAX_H3_STEP_CACHE": "0.06276"}}, "D2": {"env": {"MINIMAX_H3_STEP_CACHE": "0.15"}},
    # wave 5 (09:20 PST 12-07), after every arm that steps 1.0 -> 0.839 -> 0.5 showed a one-frame hitch each second on
    # the tracking shot (job 567; S and C62, on all 9 nodes, have none): which merged pair makes it. M1 merges the
    # first pair alone (1.0 -> 0.839), M2 the second alone (0.839 -> 0.5); 7 dense forwards each.
    "M1": {"nodes": [0, 2, 3, 4, 5, 6, 7, 8]}, "M2": {"nodes": [0, 1, 2, 4, 5, 6, 7, 8]},
    # wave 6 (10:50 PST 12-07; coordinator's update of 09:15 PST: rank next the arms that keep all 8 grid points).
    # C53, C44: small-first on all 9 nodes (5 small + 3 full, 4 small + 4 full); D3: the step cache at a loose
    # threshold (D1 and D2 reused no forward). X5, X4 (task #1432's ask): 5 and 4 dense forwards whose last forward
    # starts at shifted sigma 0.30 (a node off the adapter's grid: 0.30 / (12 - 11 * 0.30) = 0.034483 before the shift;
    # a float in `nodes` is such a value, an int an index into the grid). They merge the first grid pairs, so they
    # count only if their tracking-shot clip shows no hitch.
    "C53": {"low": 5}, "C44": {"low": 4}, "D3": {"env": {"MINIMAX_H3_STEP_CACHE": "0.5"}},
    "X5": {"nodes": [0, 2, 4, 6, 0.034483, 8]}, "X4": {"nodes": [0, 3, 6, 0.034483, 8]},
}
ARM_KEYS = ("MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_LOWRES_UPSCALE", "H3_SOL_ATTN", "H3_SOL_DENSE_STEPS", "H3_SOL_COUNT_LOWRES",
            "MINIMAX_H3_STEP_CACHE")
M601 = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]]) / 255.0
O601 = np.array([16.0, 128.0, 128.0])
PIN_HANDOFF_FRAMES = 8
X264 = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-r", "24"]
FFMPEG = "/usr/bin/ffmpeg"

TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE",
            "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_FIRST_LATENT_HOLD")
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1205", "low-res", "lowres", "LoFi", "fidelity", "hyperflow",
        "turbo adapter", "step cache", "skipped")


def _merged_state(folder):
    """Task 1321: the transformer state premerge1321.py merged on the CPU (base H3 + adapter), in the reader's key order."""
    from safetensors.torch import load_file

    meta = json.loads((Path(folder) / "merged.json").read_text())
    assert meta["adapter_sha256"].startswith(os.environ["T1205_DIGEST"]) and meta["strength"] == 1.0, meta["adapter_sha256"]
    t1, read = time.time(), {}
    for name in sorted(f["name"] for f in meta["files"]):
        read.update(load_file(str(Path(folder) / name)))
    assert len(read) == meta["keys"] == len(meta["order"]), (len(read), meta["keys"])
    state = {key: read[key] for key in meta["order"]}
    dtypes = {}
    for tensor in state.values():
        dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype), 0) + 1
    assert dtypes == meta["dtypes"], (dtypes, meta["dtypes"])
    logger.info(
        f"T1321 merged state: {len(state)} tensors from {len(meta['files'])} files in {time.time() - t1:.1f} s, "
        f"{meta['merged']} adapter targets, adapter {meta['adapter_sha256'][:12]}"
    )
    return state, meta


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


def soften(rgb, sigma):
    """Gaussian blur of an RGB uint8 picture, each channel alone: sigma in pixels, edges repeated, rounded to 8 bit."""
    from scipy.ndimage import gaussian_filter
    out = np.stack([gaussian_filter(rgb[..., i].astype(np.float64), sigma, mode="nearest", truncate=4.0) for i in range(3)], -1)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def level_detail(rgb, target, sigma=3.0):
    """Task 1215's level.py, mode one, on an RGB uint8 picture: its high band (the picture minus its Gaussian blur, sigma
    3 px, edges reflected) scaled by the gain g in 0..1 at which the detail measure (variance of the 4-neighbour Laplacian
    of the grey picture at 672x384, LANCZOS) is target x the first picture's (FRAME). g by 14 bisection steps; 1 when the
    picture is at or under the target already. Returns (RGB uint8, what was done)."""
    r = int(3 * sigma + 0.5)
    k = np.exp(-np.arange(-r, r + 1, dtype=np.float32) ** 2 / (2 * sigma * sigma))
    k /= k.sum()

    def detail(a):
        im = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8)).convert("L").resize((672, 384), Image.LANCZOS)
        f = np.asarray(im, np.float32)
        return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())

    a = rgb.astype(np.float32)
    p = np.pad(a, ((r, r), (0, 0), (0, 0)), mode="reflect")
    low = sum(k[i] * p[i:i + a.shape[0]] for i in range(len(k)))
    p = np.pad(low, ((0, 0), (r, r), (0, 0)), mode="reflect")
    low = sum(k[i] * p[:, i:i + a.shape[1]] for i in range(len(k)))
    with Image.open(FRAME) as im:
        dref = detail(np.asarray(im.convert("RGB"), np.float32))
    hi, want, before = a - low, target * dref, detail(a)
    g, res = 1.0, a
    if before > want:
        lo_g, hi_g = 0.0, 1.0
        for _ in range(14):
            g = (lo_g + hi_g) / 2
            if detail(low + g * hi) > want:
                hi_g = g
            else:
                lo_g = g
        g = (lo_g + hi_g) / 2
        res = low + g * hi
    out = np.clip(res + 0.5, 0, 255).astype(np.uint8)
    return out, {"target": target, "sigma": sigma, "gain": round(g, 4), "detail_before": round(before / dref, 3),
                 "detail_after": round(detail(out.astype(np.float32)) / dref, 3)}


def client_frame(source):
    """The last frame of the kept clip `source` as a client gets it (as task 1203's measure1203.py --pin): serving's frame-0
    pin with the clip's own start picture as it was before any softening (<source>.pin.png; ltx_server/h3.py
    pin_first_frame), x264 veryfast crf 17, the last frame decoded by ffmpeg to RGB. Made once: <source>.client.png."""
    png = ROOT / f"{source}.client.png"
    if not png.exists():
        size = HEIGHT * 3 // 2 * WIDTH
        v = np.fromfile(ROOT / f"{source}.yuv", np.uint8)
        n = v.size // size
        assert n == 243 and v.size == n * size, f"{source}.yuv: {v.size} bytes is not 243 {WIDTH}x{HEIGHT} yuv420p frames"
        v = v.reshape(n, HEIGHT * 3 // 2, WIDTH)
        with Image.open(ROOT / f"{source}.pin.png") as im:
            yuv = np.asarray(im.convert("RGB"), np.float64) @ M601.T + O601
        planes = [yuv[..., 0]] + [yuv[..., i].reshape(HEIGHT // 2, 2, WIDTH // 2, 2).mean(axis=(1, 3)) for i in (1, 2)]
        frame = np.concatenate([np.clip(np.rint(x), 0, 255).astype(np.uint8).ravel() for x in planes]).reshape(HEIGHT * 3 // 2, WIDTH)
        res = frame.astype(np.float32) - v[0].astype(np.float32)
        v[0] = frame
        for i in range(1, PIN_HANDOFF_FRAMES):
            v[i] = np.clip(np.rint(v[i].astype(np.float32) + 0.5 * (1.0 + math.cos(math.pi * i / PIN_HANDOFF_FRAMES)) * res), 0, 255)
        mp4, tmp = ROOT / f"{source}.client.mp4", ROOT / f"{source}.client.tmp.png"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-threads", "8", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{WIDTH}x{HEIGHT}",
                        "-r", "24", "-i", "-", *X264, str(mp4)], input=v.tobytes(), check=True, timeout=120)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-threads", "4", "-i", str(mp4), "-vf", f"select=eq(n\\,{n - 1})", "-vsync", "0",
                        "-frames:v", "1", str(tmp)], stdin=subprocess.DEVNULL, check=True, timeout=120)
        os.replace(tmp, png)
    with Image.open(png) as im:
        rgb = np.asarray(im.convert("RGB")).copy()
    assert rgb.shape == (HEIGHT, WIDTH, 3), f"{png}: {rgb.shape}"
    return rgb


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


def served_noise(c):
    """The start noise of arm S's clip of this label, picture mode and seed (task 1429), None when there is none to compare."""
    if not c.get("arm") or (c["arm"] == "S" and not c.get("repeat")):
        return None
    p = ROOT / f"{LABEL}-{c['case']}s-n{c['frames']}-S-{c['mode']}-s{c['seed']}.json"
    return json.loads(p.read_text()).get("noise_sha256") if p.exists() else "no arm S clip"


def clip_of(token):
    """ex4s-n<frames>-f<forwards>-a-s<seed>: arm a only (tree defaults, no switch set); 124 frames or 10 s (243)."""
    # a label lxhv (remedy candidates, head as served, one load) may add -lcm (the LCM sampler for this clip), -v<shift x 10>
    # (another video shift for this clip) and 8 forwards
    if LABEL.startswith("lxhc"):  # the chain of order o469: <arm>-k<clip number> (ARMS)
        m = re.fullmatch(r"([a-z]+\d*)-k([1-8])", token)
        assert m and m.group(1) in ARMS, f"plan token {token!r}: <arm>-k<1..8>, arms {sorted(ARMS)}"
        arm, k, what = m.group(1), int(m.group(2)), ARMS[m.group(1)]
        assert k > 1 or not what.get("fed_back_only"), f"token {token}: arm {arm} starts at clip 2 (from arm a's clip 1)"
        source = None if k == 1 else f"{LABEL}-{'a' if what.get('fed_back_only') and k == 2 else arm}-k{k - 1}"
        return {"name": f"{LABEL}-{token}", "token": token, "case": "ex4", "dur": 10, "frames": 243, "forwards": what.get("forwards", ADAPTERS[MODEL][2]),
                "mode": "a", "seed": 43 + k, "source": source, "variant": {"sampler": None, "video_shift": what.get("video_shift")},
                "chain": {"arm": arm, "k": k, **what}}
    if LABEL.startswith("hff"):  # task 1429: ex4s-n<frames>-<arm>-<a|e>-s<seed>[-r<k>], arm of ARMS1429
        m = re.fullmatch(rf"{CASE1429}s-n(\d+)-([A-Z]\d*)-([aet])-s(\d+)(?:-r(\d+))?", token)
        assert m and m.group(2) in ARMS1429, f"plan token {token!r}"
        frames, arm, spec = int(m.group(1)), m.group(2), ARMS1429[m.group(2)]
        assert frames in FRAMES and policy.get_num_frames(FRAMES[frames]) == frames, f"token {token}: {frames} frames is not a clip of {FRAMES}"
        return {"name": f"{LABEL}-{token}", "token": token, "case": CASE1429, "dur": FRAMES[frames], "frames": frames,
                "forwards": len(spec["nodes"]) - 1 if "nodes" in spec else ADAPTERS[MODEL][2], "mode": m.group(3), "seed": int(m.group(4)),
                "source": None, "arm": arm, "spec": spec, "repeat": int(m.group(5) or 0)}
    m = re.fullmatch(r"ex4s-n(\d+)-f(\d+)-([ae])-s(\d+)(?:-(lcm))?(?:-v(\d+))?", token)
    assert m, f"plan token {token!r}"
    frames, forwards, mode, seed = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
    variant = {"sampler": m.group(5), "video_shift": int(m.group(6)) / 10.0 if m.group(6) else None}
    assert frames in FRAMES and policy.get_num_frames(FRAMES[frames]) == frames, f"token {token}: {frames} frames is not a clip of {FRAMES}"
    if LABEL.startswith("lxhv"):
        assert forwards in (4, 8), f"token {token}: 4 or 8 forwards"
        return {"name": f"{LABEL}-{token}", "token": token, "case": "ex4", "dur": FRAMES[frames], "frames": frames,
                "forwards": forwards, "mode": mode, "seed": seed, "source": None, "variant": variant}
    assert not any(variant.values()), f"token {token}: variants only under a label lxhv"
    assert forwards == ADAPTERS[MODEL][2], f"token {token}: {LABEL} runs {ADAPTERS[MODEL][2]} forwards"
    return {"name": f"{LABEL}-{token}", "token": token, "case": "ex4", "dur": FRAMES[frames], "frames": frames,
            "forwards": forwards, "mode": mode, "seed": seed, "source": None}


def match_tone(rgb):
    """An RGB uint8 picture's luma mean and spread (PIL L) and its HSV saturation mean brought to the first picture's
    (FRAME): the luma by one gain about its mean and one offset, the colour by one gain on the colour difference (RGB
    minus luma), found by 12 bisection steps; three passes, because the 8-bit clip moves the luma a little. Returns
    (RGB uint8, what was done)."""
    def stats(a8):
        im = Image.fromarray(a8)
        y = np.asarray(im.convert("L"), np.float32)
        return float(y.mean()), float(y.std()), float(np.asarray(im.convert("HSV"), np.float32)[..., 1].mean())

    with Image.open(FRAME) as im:
        m0, s0, c0 = stats(np.asarray(im.convert("RGB")))
    before = stats(rgb)
    a = rgb.astype(np.float32)
    y = a @ np.array([0.299, 0.587, 0.114], np.float32)
    colour, ym = a - y[..., None], float(y.mean())
    to8 = lambda y2, g: np.clip(y2[..., None] + g * colour + 0.5, 0, 255).astype(np.uint8)
    k, off = 1.0, 0.0
    for n in range(3):
        y2 = (y - ym) * k + ym + off
        lo, hi = 0.0, 2.0
        for _ in range(12):
            g = (lo + hi) / 2
            if stats(to8(y2, g))[2] > c0:
                hi = g
            else:
                lo = g
        g = (lo + hi) / 2
        out = to8(y2, g)
        m, sp, c = stats(out)
        if n < 2:
            k, off = k * s0 / sp, off + m0 - m
    r = lambda t: [round(x, 2) for x in t]
    return out, {"to": r((m0, s0, c0)), "before": r(before), "after": r((m, sp, c)), "luma_gain": round(k, 4),
                 "luma_offset": round(off, 2), "colour_gain": round(g, 4)}


def start_picture(c):
    """The arm's start picture as RGB uint8 (HEIGHT, WIDTH, 3), and where it came from."""
    if c.get("chain"):  # the picture before any softening is kept as <name>.pin.png: the client's pin of this clip uses it
        if c["source"]:
            rgb = client_frame(c["source"])
            origin = {"chained_from": c["source"], "frame": 242, "taken": "pin, x264 veryfast crf 17, last frame decoded"}
        else:
            with Image.open(FRAME) as im:
                rgb = np.asarray(im.convert("RGB"))
            origin = {"file": FRAME}
        Image.fromarray(rgb).save(ROOT / f"{c['name']}.pin.png")
        origin["pin_sha256"], sigma = _sha(rgb), c["chain"].get("blur")
        if sigma:
            rgb = soften(rgb, sigma)
        if c["chain"].get("match") and c["source"]:
            rgb, origin["match"] = match_tone(rgb)
        if c["chain"].get("level") and c["source"]:  # the pin stays the picture as the client sent it
            rgb, origin["level"] = level_detail(rgb, c["chain"]["level"])
        return rgb, {**origin, "blur_sigma": sigma, "lift": 0}
    if c["source"]:
        rgb, index = last_frame_rgb(ROOT / f"{c['source']}.yuv")
        origin = {"chained_from": c["source"], "frame": index}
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
def test_t1205(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1205_CASES"]))
    assert MODEL in ADAPTERS and ADAPTER, (LABEL, ADAPTER)
    for k in (*SOL_KEYS, "H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert k in SET or k not in os.environ, f"{k}={os.environ[k]!r}: a switch the arm (T1205_SET) does not name"
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "empty plan"
    with Image.open(FRAME) as im:
        assert im.size == (WIDTH, HEIGHT), f"{FRAME}: {im.size}"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1205_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's leaf is a link into another owner's cache: read it, never write there
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}
        merged = os.environ.get("T1321_MERGED")
        if merged:  # task 1321: base + adapter merged on the CPU beforehand; converted from it, no leaf written
            def get_merged():
                state, meta = _merged_state(merged)
                own = getattr(get0, "__self__", None)
                if own is not None:
                    own.merged_targets, own.merged_dense, own.merged_sets = meta["merged"], meta["dense"], meta["sets"]
                return state

            kw["get_torch_state_dict"], kw["create_cache"] = get_merged, False
            t1 = time.time()
            out = load0(tt_model, **kw)
            entry.update(cache="converted from the CPU-merged state, no leaf written", load_s=round(time.time() - t1, 1))
            cached.append(entry)
            _append("setup.jsonl", {"kind": "transformer converted from merged state", **entry})
            logger.info("T1205 transformer weights " + json.dumps(entry))
            return out
        if os.environ.get("T1205_CONVERT") == "1":  # task 1321: our own leaf, converted and written when it is missing
            t1 = time.time()
            out = load0(tt_model, **kw)
            entry.update(cache="read or converted", load_s=round(time.time() - t1, 1))
            cached.append(entry)
            _append("setup.jsonl", {"kind": "transformer read or converted", **entry})
            logger.info("T1205 transformer weights " + json.dumps(entry))
            return out

        def get():  # a miss: converting takes 280-450 s, no clip would fit after it
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1205 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1205 transformer weights " + json.dumps(entry))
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
    logger.info(f"T1205 load {load_s} s, weights {str(weights)[:12]}, preset {preset}, requested sol {requested}")
    assert str(weights).startswith(ADAPTERS[MODEL][3]) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
    assert (getattr(pipeline, "hyperflow", None) is not None) == (MODEL == "hf"), LABEL
    assert preset == (None if os.environ.get("T1205_PRESET") == "none" else {"hf": "hyperflow", "lx": "lightx2v"}[MODEL]), preset
    # label lxhs is the served commit 9cf21b09f31b, from before the float32 encoder landed: its default is bfloat16
    want = ttnn.bfloat16 if LABEL == "lxhs" else ttnn.float32
    assert vae.dtype == want, f"the VAE encoder is {vae.dtype}, not {want}: this is not this commit's default"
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

    tail = {"n": 0, "last": 0}

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        if tail["n"] and not first_stage and step >= tail["last"] - tail["n"]:  # arm A3: the last forwards dense
            out = True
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
            logger.warning(f"T1205 out of time: {stopped[-1]}")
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

        if c["mode"] == "t":  # text alone: no picture is sent
            picture, origin, pictures = None, {"text_alone": True}, {}
        else:
            picture, origin = start_picture(c)
            Image.fromarray(picture).save(ROOT / f"{name}.start.png")
            pictures = {"image": Image.fromarray(picture)}
        if c["mode"] == "e":
            with Image.open(END) as im:
                assert im.size == (WIDTH, HEIGHT), f"{END}: {im.size}"  # cover-cropped as serving does, before the call
                pictures["last_image"] = im.convert("RGB")
            origin["end_file"], origin["end_size"] = END, list(pictures["last_image"].size)
        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        asked = forwards + 1  # serving: an adapter's forwards plus one (h3.turbo_steps)
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        spec, env0, contract0 = c.get("spec") or {}, {k: os.environ.get(k) for k in ARM_KEYS}, pipeline.hyperflow
        if c.get("arm"):  # task 1429: the arm's switches for this clip alone, put back after it
            want = {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0", **(spec.get("env") or {})}
            if spec.get("low"):
                want.update(MINIMAX_H3_LOWRES_STEPS=str(spec["low"]), MINIMAX_H3_LOWRES_SCALE="2/3", MINIMAX_H3_LOWRES_UPSCALE="learned")
                want.update(spec.get("env") or {})  # an arm's own upscale kind wins
            for k in ARM_KEYS:
                os.environ.pop(k, None)
            os.environ.update(want)
            if "nodes" in spec:
                pipeline.hyperflow = dataclasses.replace(contract0, sigmas=tuple(contract0.sigmas[n] if isinstance(n, int) else float(n) for n in spec["nodes"]))
            tail.update(n=int(spec.get("tail_dense", 0)), last=forwards)
        asked_schedule = pipeline._requested_sol_schedule()
        variant = c.get("variant") or {}
        shift0 = pipeline.video_shift
        if variant.get("video_shift"):
            pipeline.video_shift = variant["video_shift"]
        if variant.get("sampler"):
            os.environ["MINIMAX_H3_SAMPLER"] = variant["sampler"]
        chain, aug0 = c.get("chain") or {}, pm.MINIMAX_H3_KEYFRAME_NOISE_AUG
        if chain.get("aug"):  # the keyframe's conditioning strength for this clip (every use reads the module's name)
            pm.MINIMAX_H3_KEYFRAME_NOISE_AUG = chain["aug"]
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(cases[c["case"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=asked,
                           num_frames=c["frames"], height=HEIGHT, width=WIDTH, **pictures)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            ran_shift, pipeline.video_shift = pipeline.video_shift, shift0
            ran_aug, pm.MINIMAX_H3_KEYFRAME_NOISE_AUG = pm.MINIMAX_H3_KEYFRAME_NOISE_AUG, aug0
            os.environ.pop("MINIMAX_H3_SAMPLER", None) if variant.get("sampler") else None
            schedule = getattr(pipeline, "_sol_schedule", None)
            ran_env, ran_grid = {k: os.environ.get(k) for k in (*SET, *ARM_KEYS)}, [float(x) for x in pipeline.hyperflow.sigmas]
            if c.get("arm"):
                for k, v in env0.items():
                    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
                pipeline.hyperflow = contract0
                tail.update(n=0, last=0)
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines if "low-res first stage" in x), None)
        n_low = int(low.group(1)) if low else 0
        if schedule is None:
            pattern = "L" * n_low + "d" * (forwards - n_low)
        else:
            pattern = "".join("L" if fs else "d" if f else "s" for f, fs in zip(flags[-forwards:], first[-forwards:]))
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": {"e": "start and end frame", "t": "text alone"}.get(c["mode"], "start frame"), "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "mode": c["mode"], "variant": variant, "video_shift_ran": ran_shift, "chain": chain, "keyframe_noise_aug_ran": ran_aug, "arm_env": ran_env, "arm": c.get("arm"), "arm_spec": spec, "grid_ran": ran_grid, "repeat": c.get("repeat"), "start_picture": {**origin, "sha256": _sha(picture)},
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
            (n_low == int(spec.get("low", 0)), f"{n_low} small forwards ran, not {spec.get('low', 0)}: the stage was refused"),
            (served_noise(c) in (None, req.get("noise_sha256")), f"start noise {req.get('noise_sha256')} is not arm S's {served_noise(c)}"),
            (req.get("noise_sha256") == [MAIN_NOISE[(c["dur"], c["seed"])]] if (c["dur"], c["seed"]) in MAIN_NOISE and len(pictures) == 1 else True,
             f"start noise {req.get('noise_sha256')} is not main's {MAIN_NOISE.get((c['dur'], c['seed']))}"),
            (len(keyframes) == len(pictures) and (not pictures or (keyframes[0].shape == picture.shape and bool((keyframes[0] == picture).all()))),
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
        logger.info(f"T1205 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {pattern}, schedule {schedule}, "
                    f"noise {req.get('noise_sha256')}, latent {rec.get('latent_sha256')}, warnings {rec['warnings'] or 'none'}")

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            if c["source"] and not (ROOT / f"{c['source']}.json").exists():
                stopped.append(f"{name}: its source clip {c['source']} is not kept")
                continue
            spec = c.get("spec") or {}
            two = (c["mode"], c["frames"], bool(spec.get("low")), tuple(sorted((spec.get("env") or {}).items())))  # a second keyframe, another length, a small first stage or another Sol schedule: its first clip traces again
            need = 25.0 + c["forwards"] * 2.5 + ((80.0 if spec.get("low") else 50.0) if two not in compiled else 0.0)
            if c.get("chain"):  # the client path of the source clip (pin, x264, decode), and a changed arm's table writes
                need += (12.0 if c["source"] else 0.0) + (15.0 if len(c["chain"]) > 2 else 0.0)
            if out_of_time(name, need):
                break
            try:
                render(c)
            except ValueError as e:  # a variant the pipeline refuses before its denoise: recorded, the other clips go on
                if not (any((c.get("variant") or {}).values()) or c.get("chain") or c.get("arm") not in (None, "S")):
                    raise
                stopped.append(f"{name}: refused ({e})")
                continue
            compiled.add(two)
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1205 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture, pipeline._encode_keyframes = decode0, capture0, encode0
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1205 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
