# READY1472
"""Task #1472 (user msg 3815; obligation o569): one stream clip of arm R (ErosMax v1t, one pass of 3 full-size
Euler forwards) beside S (4 forwards, as served), for serving's stream export, the prompt-reuse key and the clip-start
luma. Rule: /home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt, block 'STREAM EXPORT, PROMPT REUSE,
CLIP-START LUMA'. A copy of task 1460's drive_t1460.py (names changed) with four additions:
  the token tail -pa, -pb, -pc: the same request sent with MINIMAX_H3_PROMPT_REUSE=1, three calls in a row (the tree
      keeps the prompt encode at the second call and uploads the copy from the third); every other clip sends 0;
      a group the clock cut is rendered again whole, since the count of calls restarts with the process;
  the final latent rows of every clip kept whole (<name>.lat.npy, full sha256, the decode's arguments);
  the encoded keyframe rows as the pipeline's own encode returned them (<name>.key.npy; no device work added);
  the 'prompt encode' log lines in the record, and a warning when the start noise is not task 1460's clip 1.
The chain tails -c1..-c4 are task 1460's (c1 starts from the case's first picture and ends on its last picture).

One model load per job under a label, then the plan's clips at 1344x768 from a case's pictures, every clip with
MINIMAX_H3_PROMPT_REUSE=0 (a stream sends a new prompt every clip). Labels (run1472.sh sets their load switches):
  srv  the low-step ErosMax file v1t under serving's load (github/main c2579e5c3216 ltx_server/h3.py).
  v1n  the full-steps ErosMax file v1n, the tree's own fidelity for it, decode overlap 32 as srv.
  off  v1t with every speed default of ours off (run1472.sh names each).
  bf / bs / ba / bv   srv with one switch off (FF-up, SDPA, AGMM, decode overlap 64); QKV is hifi2 under srv and off.
A plan token is <case><s|fl>-<seconds>-f<forwards>[r<full forwards>]-<arm>-s<seed>[-w]:
  case ex4 (hedgehog, still camera) or ex6 (woman and yak: the faces, eyes and hands column).
  shape fl = start and last pictures (a stream clip; MINIMAX_H3_PROMPT_KEYFRAMES=1 as serving sends on every stream
        job), s = start picture alone (MINIMAX_H3_PROMPT_KEYFRAMES=0 as serving sends for the web 8-forward job).
  arm eu   one pass, Euler: <forwards> forwards at full size, MINIMAX_H3_LOWRES_STEPS=0 (f4 = the served clip).
  arm 2e   two passes as one request, Euler: MINIMAX_H3_LOWRES_STEPS=<forwards> at 2/3 size, the learned upscaler,
           MINIMAX_H3_REFINE_STEPS=<full forwards> at full size. f3r1 = serving's stream recipe.
  arm 2p   the same with MINIMAX_H3_SAMPLER=lcm: f8r3 = serving's web recipe (the 4 s start-picture clips).
  -w   a warm-up render (untimed; record and crc32 kept, no frames).
Kept per timed clip: lossless yuv420p frames (<name>.yuv), the waveform, the record <name>.json (the full start-noise
sha256 of every draw, sigmas, time per step, sections, decode profile, the log lines of KEEP).
A copy of task 1351's drive_t1351.py (jobs of 12-05) with the labels, the seconds field, 5 and 49 forwards and
serving's per-request keys added; run on the ltx-rt tip 74d30a3909cd.
"""
import hashlib
import json
import os
import re
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.scheduler import shift_sigmas
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1472_ROOT"])
DEADLINE = float(os.environ["T1472_DEADLINE"])
LABEL = os.environ.get("T1472_LABEL", "v1t")
JOB = os.environ.get("T1472_JOB", "")
# task 1460's chained clip 1 (face scene, seed 44, first+last, 10 s): the sha256 of its start noise, S and R alike
NOISE_1460_C1 = {"video": "66c38c4a09d805dbf693459b62d5c1a1b7f0fde9a02b74da824bb4fd99fbbd42",
                 "audio": "71125d391cae036e3e98b3bb1a7f7beeec9a3630e8cb13942401ff9cd704165c"}  # fmt: skip
PLAN = [t for t in os.environ.get("T1472_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1472_OPT", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1472_LOAD_KEYS", "").split())
REF = LABEL.endswith("ref")
FACE_SRC = os.environ.get("T1472_FACE_SRC", "fat-10-f8r3-2p-s44")  # the text clip the face scene's pictures come from
MODEL = LABEL[:-3] if REF else LABEL
V1T_LABELS = ("srv", "off", "bf", "bs", "ba", "bv")
MODEL = "v1t" if MODEL in V1T_LABELS else MODEL  # the follow-up cells render the v1t file under their own label
FILES = {"v1t": "EROS_MAX_V1_TURBO", "v1n": "EROS_MAX_V1_NON_TURBO"}
# serving's per-request H3_SOL_DENSE_JOB=1 cells (h3.py 875cd5289): (kind, forwards) -> over this many seconds (None: any)
SERVED_DENSE = {
    "v1t": {("text", 6): 6, ("text", 8): 6},
    "v1tm025": {("image", 8): None, ("text", 8): 6, ("text", 4): 6},
}
ARMS = {"eu": "euler", "ga": "euler", "gb": "euler", "2p": "lcm", "2e": "euler", "d": "euler", "s1": "euler", "s2": "euler", "s3": "euler",
        "al": "euler", "ah": "euler", "bb": "euler", "e8": "euler", "f8": "euler",
        "lc": "lcm"}  # lc: one pass with the LCM step (the ladder arms K8 and K12 of RULE-addendum-ladder.txt)
# Task 1472: the two-pass arms, the request keys an arm adds to the 3 + 1 request, and the arms whose full forward
# starts at a level no value of MINIMAX_H3_REFINE_DENOISE gives (the refine schedule is patched in this driver).
TWO_ARMS = ("2p", "2e", "al", "ah", "bb", "e8", "f8")
ARM_ENV = {"al": {"MINIMAX_H3_REFINE_DENOISE": "0.2"}, "ah": {"MINIMAX_H3_REFINE_DENOISE": "0.4"},
           "bb": {"MINIMAX_H3_LOWRES_SCALE": "5/6"}}
REFINE_START = {"e8": 0.80, "f8": 0.875}
# Task 1472 cell regrid-4 (rule line D6): one pass, 4 Euler forwards on a grid that ends on a low-noise forward.
# The value is the video shift on u = 1, .75, .5, .25, 0: the last forward starts at 0.35 (ga) or 0.28 (gb).
GRID_SHIFT = {"ga": 1.6154, "gb": 1.1667}
SOL_ARMS = {"d": None, "s1": 1, "s2": 2, "s3": 3}  # dense forwards before the sparse ones (None: all dense)
REFINE = 3
# task 1106's L1344 (task 1104's request): the card's recipe as one request; MINIMAX_H3_LOWRES_STEPS = the forwards
TWO_PASS = {"MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_REFINE_STEPS": str(REFINE), "MINIMAX_H3_LOWRES_UPSCALE": "learned"}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "H3_SOL_DENSE_STEPS_JOB", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE",
                "MINIMAX_H3_REFINE_STEPS", "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_PROMPT_KEYFRAMES")
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1472", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale")  # fmt: skip


def served_env(c):
    # serving (github/main c2579e5c3216 ltx_server/h3.py request_env): every stream job sends
    # MINIMAX_H3_PROMPT_KEYFRAMES=1; the web start-picture job at 8 forwards and 1344x768 sends 0 (text alone); a
    # one-pass cell sends MINIMAX_H3_LOWRES_STEPS=0. ErosMax sends no H3_SOL_DENSE_JOB (H3_SOL_ATTN=0 at load).
    env = {"MINIMAX_H3_PROMPT_KEYFRAMES": "1" if c["kind"] == "first+last" else "0"}
    if c["arm"] not in TWO_ARMS:
        env["MINIMAX_H3_LOWRES_STEPS"] = "0"
    return env


def _applied(pipeline):
    out = {}
    try:
        b = pipeline._transformer.transformer_blocks[0]
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}
    for name, read in (
        ("ff1_pins", lambda: b._ff1_pins is not None),
        ("use_fused_agmm", lambda: bool(b.use_fused_agmm)),
        ("ff1_fidelity", lambda: str(b.ff1_compute_kernel_config.math_fidelity)),
        ("qkv_fidelity", lambda: str(b.attn.qkv_compute_kernel_config.math_fidelity)),
        ("sdpa_fidelity", lambda: str(b.attn.sdpa_matmul_fidelity)),
    ):
        try:
            out[name] = read()
        except Exception as e:  # noqa: BLE001
            out[name] = "unread: " + repr(e)[:120]
    return out


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemFree", "MemAvailable"):
            mem[k] = round(int(v.split()[0]) / 2**20, 1)
    return {**mem, "load1": os.getloadavg()[0]}


def sharpest_frame(path, lo, hi, step=4):
    """The frame in lo..hi (every step-th) whose centre half has the highest mean |Laplacian| of luma: least blurred."""
    size = HEIGHT * 3 // 2 * WIDTH
    m = np.memmap(path, np.uint8, "r")
    n = m.size // size
    assert n and m.size == n * size, f"{path}: {m.size} bytes is no whole number of {WIDTH}x{HEIGHT} yuv420p frames"
    best = (-1.0, max(0, min(lo, n - 1)))
    for i in range(best[1], min(hi, n - 1) + 1, step):
        y = np.array(m[i * size:i * size + HEIGHT * WIDTH]).reshape(HEIGHT, WIDTH)
        y = y[HEIGHT // 4:3 * HEIGHT // 4, WIDTH // 4:3 * WIDTH // 4].astype(np.float32)
        lap = 4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]
        best = max(best, (float(np.abs(lap).mean()), i))
    return best[1]


def face_pictures(src):
    """Task 1472 step 2 (spec of 12:21 PST 12-07): the face scene's start and last picture come from a text clip of
    this task's own, rendered earlier in the plan. Made once per label folder; the note file is written last."""
    first, last, note = ROOT / "fa-first.png", ROOT / "fa-last.png", ROOT / "fa-pictures.json"
    if not (first.exists() and last.exists() and note.exists()):
        y = ROOT / f"{src}.yuv"
        n = np.memmap(y, np.uint8, "r").size // (HEIGHT * 3 // 2 * WIDTH)
        i, j = sharpest_frame(y, 24, 120), sharpest_frame(y, n - 25, n - 1)
        for p, k in ((first, i), (last, j)):
            Image.fromarray(last_frame_rgb(y, k)[0]).save(p)
        why = ("a frame of our own text clip %s (the least blurred of frames %s by the mean |Laplacian| of luma in the "
               "centre half), from its lossless frames (BT.601 limited range to RGB, chroma bilinear, 8 bits)")
        tmp = ROOT / "fa-pictures.json.tmp"
        tmp.write_text(json.dumps({"image": {"from": f"frame {i} of {src}.yuv", "why": why % (src, "24-120")},
                                   "last_image": {"from": f"frame {j} of {src}.yuv", "why": why % (src, f"{n - 25}-{n - 1}")}}))
        os.replace(tmp, note)
    return json.loads(note.read_text())


def last_frame_rgb(path, index=None):
    """A frame (the last when index is None) of a planar yuv420p dump (BT.601, limited range) as 8-bit RGB: task 1205's function."""
    size = HEIGHT * 3 // 2 * WIDTH
    m = np.memmap(path, np.uint8, "r")
    n = m.size // size
    assert n and m.size == n * size, f"{path}: {m.size} bytes is no whole number of {WIDTH}x{HEIGHT} yuv420p frames"
    i = n - 1 if index is None else min(index, n - 1)
    f = np.array(m[i * size:(i + 1) * size]).reshape(HEIGHT * 3 // 2, WIDTH)
    q = HEIGHT // 4  # a chroma plane is HEIGHT/2 x WIDTH/2 bytes = HEIGHT/4 rows of the planar frame
    y = (f[:HEIGHT].astype(np.float32) - 16.0) * (255.0 / 219.0)
    u, v = ((np.asarray(Image.fromarray(f[HEIGHT + i * q:HEIGHT + (i + 1) * q].reshape(HEIGHT // 2, WIDTH // 2)).resize(
        (WIDTH, HEIGHT), Image.BILINEAR), np.float32) - 128.0) * (255.0 / 224.0) for i in (0, 1))
    rgb = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), i


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def clip_of(token):
    # task 1249: f<small forwards>r<full forwards> names a split of the two-pass arm (r2 or r3; no r = the card's 3)
    m = re.fullmatch(r"(ex4|ex1|ex6|ex2|mo|fa)(s|fl|t)-(4|6|10)-f(1|2|3|4|5|6|8|12|49)(?:r(1|2|3))?-(eu|lc|ga|gb|2p|2e|al|ah|bb|e8|f8|d|s1|s2|s3)-s(\d+)(-w|-b|-wb|-c[1-4])?(-p[abc])?", token)
    assert m, f"bad plan token {token}"
    case, shape, dur, forwards, arm, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(6), int(m.group(7))
    refine = int(m.group(5) or REFINE)
    assert arm in TWO_ARMS or not m.group(5), f"{token}: a refine count goes with the two-pass arm only"
    assert arm in TWO_ARMS or (arm in SOL_ARMS) == (LABEL == "sol"), f"{token}: arm {arm} does not run under label {LABEL}"
    fr = os.environ["T1472_FRAMES"]  # follow-up cells: the pictures of the token's case
    src = None
    if case == "fa" and shape != "t":  # the face scene: pictures from our own text clip of the same label folder
        fr, src = str(ROOT), f"{LABEL}-{FACE_SRC}"
    assert (shape == "r") == REF, f"{token}: a reference clip runs under a ...ref label only"
    files = {
        "s": {"image": f"{fr}/{case}-first.png"},
        "fl": {"image": f"{fr}/{case}-first.png", "last_image": f"{fr}/{case}-last.png"},
        "r": {"reference": os.environ.get("T1472_REFPIC")},
        "t": {},  # a text job (order of 08:07 PST 12-07: the motion scene mo): no picture
    }[shape]
    tail = m.group(8) or ""
    reuse = (m.group(9) or "")[2:]  # task 1472: a, b, c = the first, second and third call with prompt reuse on
    chain = int(tail[2:]) if tail.startswith("-c") else 0
    assert not reuse or chain <= 1, f"{token}: a reuse call is of the chain's first clip or of no chain"
    assert not chain or shape == "fl", f"{token}: a chain is of first+last-frame clips"
    prev = f"{LABEL}-{token[:-1]}{chain - 1}" if chain > 1 else None
    if prev:  # made from the previous clip's last frame when this clip's turn comes
        files["image"] = str(ROOT / f"{LABEL}-{token}.start.png")
    if chain and chain % 2 == 0:  # task 1472: end pictures in turn, so every clip of the chain has a head turn
        files["last_image"] = f"{fr}/{case}-first.png"  # c1 and c3 end on the last picture, c2 and c4 on the first
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "shape": shape, "dur": dur,
            "kind": {"s": "image", "fl": "first+last", "r": "reference", "t": "text"}[shape], "frames": policy.get_num_frames(dur),
            "forwards": forwards, "refine": refine, "arm": arm, "seed": seed, "files": files, "warmup": m.group(8) in ("-w", "-wb"), "repeat": m.group(8) in ("-b", "-wb"), "chain": chain, "prev": prev, "src": src, "reuse": reuse}  # fmt: skip


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1472(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1472_CASES"]))
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "no plan"
    for c, _ in clips:
        for k, f in c["files"].items():
            if c["prev"] and k == "image":
                continue  # a chain clip's start picture is made when its turn comes
            if c["src"] and not Path(f).exists():
                continue  # the face scene's pictures are made from the text clip when the first face clip's turn comes
            assert f and Path(f).exists(), f"{c['name']}: no picture for {k}"
            if k != "reference":
                with Image.open(f) as im:
                    assert im.size == (WIDTH, HEIGHT), (f, im.size)
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert LABEL in V1T_LABELS + ("v1n",), LABEL
    assert os.environ.get("H3_SOL_ATTN") == "0", "every label loads with H3_SOL_ATTN=0 (no Sol), as serving's ErosMax"
    assert os.environ.get("H3_VAE_TILE_OVERLAP") == ("64" if LABEL in ("off", "bv") else "32"), "decode overlap: 32 as serving, 64 (main's) under off and bv"
    UPSCALER = MODEL == "v1t"  # the full-steps file runs one pass only: no upscaler at its load
    assert ("MINIMAX_H3_LOWRES_UPSCALER" in os.environ) == UPSCALER, "the upscaler is loaded with the v1t file only"
    assert not UPSCALER or Path(os.environ["MINIMAX_H3_LOWRES_UPSCALER"]).exists(), "no upscaler file"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1472_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1472 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1472 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    if REF:
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
            vae_output_type="yuv420", warmup=False)  # fmt: skip
        pipeline.trace_audio, pipeline._warming_audio_trace = False, True  # the ref2va worker decodes audio eagerly
    else:
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
        trace_audio = pipeline.trace_audio
        pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    assert (pipeline._latent_upscaler is not None) == UPSCALER, "the learned latent upscaler: built at load with the v1t file only"
    try:
        preset = pipeline._sol_preset()
    except Exception as e:  # noqa: BLE001
        preset = "unread: " + repr(e)[:120]
    def _try(read):
        try:
            return read()
        except Exception as e:  # noqa: BLE001
            return "unread: " + repr(e)[:120]

    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "task": "ref2va" if REF else "t2va",
        "transformer_file": str(getattr(pipeline, "transformer_file", None)), "transformer_cache": cached or None,
        "dit_weight_mode": _try(pipeline._dit_weight_mode), "trace_denoise": _try(lambda: pipeline.trace_denoise),
        "switches": switches, "load_keys": list(LOAD_KEYS),
        "requested_sol": _try(lambda: str(pipeline._requested_sol_schedule())),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "sampler_lcm_default": _try(lambda: repr(dict(policy.SAMPLER_LCM_DEFAULT))[:400]),
        "lowres_defaults": _try(lambda: [[str(k[0])[:12], *k[1:]] for k in pm.LOWRES_DEFAULTS]),
        "video_shift": _try(lambda: pipeline.video_shift), "audio_shift": _try(lambda: pipeline.audio_shift),
        "host": _host(), "applied": _applied(pipeline),
        "adaln_curve": _try(lambda: bool(getattr(pipeline._transformer, "adaln_curve", False))),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())),
        "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
    })  # fmt: skip
    assert weights == getattr(policy, FILES[MODEL]), weights

    req, held, clock, cur = {}, {}, {"t0": 0.0}, {}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    refine0 = pipeline._refine_schedulers

    def refine():
        got = refine0()
        start = REFINE_START.get(cur.get("arm"))
        if got is not None and start is not None:  # one full forward from `start`; audio paired as the tree pairs it
            assert len(got[0].sigmas) == 2, list(got[0].sigmas)
            video = torch.tensor([start, 0.0], dtype=torch.float64)
            got[0].set_timesteps(sigmas=video)
            got[1].set_timesteps(sigmas=shift_sigmas(video, pipeline.audio_shift / pipeline.video_shift))
            req["refine_start"] = start
        if got is not None:
            req["refine_video_sigmas"] = [round(float(x), 5) for x in got[0].sigmas]
            req["refine_audio_sigmas"] = [round(float(x), 5) for x in got[1].sigmas]
        return got

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        grid = GRID_SHIFT.get(cur.get("arm"))
        if grid is not None:  # the explicit grid is used verbatim; audio paired as the tree's refine pass does
            assert len(scheduler.sigmas) == 5, list(scheduler.sigmas)
            video = shift_sigmas(torch.linspace(1.0, 0.0, 5), grid)
            scheduler.set_timesteps(sigmas=video)
            audio_scheduler.set_timesteps(sigmas=shift_sigmas(video, pipeline.audio_shift / pipeline.video_shift))
            req["grid_shift"] = grid
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({
            "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest(),
            "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()})  # fmt: skip
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def decode(vae_, rows, *args, **kw):
        held["rows"] = rows
        held["decode_args"] = [int(a) for a in args if isinstance(a, int)]
        return decode0(vae_, rows, *args, **kw)

    encode0 = pipeline._encode_keyframes

    def encode_keys(vae_, keyframes, *args, **kw):  # task 1472: the encoded pictures, as the request's own encode gave them
        out = encode0(vae_, keyframes, *args, **kw)
        held["key"] = out
        return out

    pipeline._encode_keyframes = encode_keys

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture
    pipeline._refine_schedulers = refine
    stopped, errors, ran = [], [], []

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: {need:.0f} s needed, {DEADLINE - time.time():.0f} s left")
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

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO")  # fmt: skip
        keys, notes = {}, {}
        if c["prev"]:
            rgb, last = last_frame_rgb(ROOT / f"{c['prev']}.yuv")
            Image.fromarray(rgb).save(c["files"]["image"])
            notes["image"] = {"from": f"frame {last} (the last) of {c['prev']}.yuv", "why": "clip %d of the chain starts "
                              "from the last frame of the same arm's clip %d, from its lossless frames (BT.601 limited "
                              "range to RGB, chroma bilinear, 8 bits)" % (c["chain"], c["chain"] - 1)}  # fmt: skip
        if c["src"]:
            made = face_pictures(c["src"])
            notes.update({k: v for k, v in made.items() if k in c["files"] and not (c["prev"] and k == "image")})
            if c["chain"] and c["chain"] % 2 == 0:  # task 1472: this clip ends on the scene's first picture
                notes["last_image"] = {**made["image"], "chain": "clip %d of the chain ends on the scene's first picture "
                                       "(end pictures in turn: c1 and c3 the last picture, c2 and c4 the first)" % c["chain"]}  # fmt: skip
        for k, f in c["files"].items():
            img = Image.open(f).convert("RGB")
            if k == "reference":
                keys["references"] = [MiniMaxH3Reference(image=img)]
            else:
                keys[k] = img
        env = {**served_env(c), "MINIMAX_H3_SAMPLER": ARMS[c["arm"]], "MINIMAX_H3_PROMPT_REUSE": "1" if c["reuse"] else "0"}
        if c["arm"] in SOL_ARMS:
            n = SOL_ARMS[c["arm"]]
            env.update({"H3_SOL_DENSE_JOB": "1"} if n is None else {"H3_SOL_DENSE_STEPS_JOB": str(n)})
        two = c["arm"] in TWO_ARMS
        if two:
            env.update(TWO_PASS, MINIMAX_H3_LOWRES_STEPS=str(forwards), MINIMAX_H3_REFINE_STEPS=str(c["refine"]))
            env.update(ARM_ENV.get(c["arm"], {}))
        ran_forwards = forwards + (c["refine"] if two else 0)
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        asked = forwards + 1
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        prompt = cases[c["case"]]["video_prompt"]
        cur["arm"] = c["arm"]
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked, num_frames=c["frames"],
                           height=HEIGHT, width=WIDTH, **keys)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines
                    if "low-res first stage" in x), None)  # fmt: skip
        schedule = getattr(pipeline, "_sol_schedule", None)
        anchors = {"image": ("first",), "first+last": ("first", "last"), "reference": (), "text": ()}[c["kind"]]
        try:
            step_cache_default = policy.step_cache_default(asked, pm.video_latent_num_frames(c["frames"]), weights,
                                                           keyframe_anchors=anchors)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            step_cache_default = "unread: " + repr(e)[:120]
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": c["kind"], "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "arm": c["arm"], "sampler": ARMS[c["arm"]], "request_env": env,
            "warmup": c["warmup"], "timed": not c["warmup"], "repeat": c["repeat"], "refine_forwards": c["refine"] if two else 0,
            "upscale_log": [x for x in lines if "upscale" in x or "refine" in x][:6],
            "size": [WIDTH, HEIGHT], "frames": c["frames"], "pictures": c["files"], "picture_notes": notes, "chain": c["chain"], "chain_prev": c["prev"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12], "weights": weights,
            "lowres_forwards": int(low.group(1)) if low else 0, "lowres_latent": low.group(3) if low else None,
            "sol_schedule": str(schedule), "dense_flags": flags[-ran_forwards:], "first_stage_flags": first[-ran_forwards:],
            "step_cache_default": step_cache_default,
            "sampler_log": [x for x in lines if "sampler" in x][:4],
            "program_cache_misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
            **req, "num_inference_steps": asked, "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
        }  # fmt: skip
        warnings = []
        if len(steps) != ran_forwards:
            warnings.append(f"{len(steps)} forwards ran, {ran_forwards} asked")
        if two and (not low or int(low.group(1)) != forwards or not any("learned latent upscale" in x for x in lines)
                    or not any("refine pass" in x for x in lines)):
            warnings.append("the log does not show the low-res stage, the learned upscale and the refine pass")
        if not two and low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if len(req.get("noise_sha256", [])) != (2 if two else 1):
            warnings.append(f"{len(req.get('noise_sha256', []))} noise draws")
        if (ARMS[c["arm"]] == "lcm") != any("sampler: lcm" in x for x in lines):
            warnings.append("the log's sampler line does not match the arm")
        if c["arm"] in SOL_ARMS:
            n = SOL_ARMS[c["arm"]]
            want = [True] * forwards if n is None else [i < n for i in range(forwards)]
            if rec["dense_flags"] != want:
                warnings.append(f"dense flags {rec['dense_flags']} are not the arm's {want}")
        if any("ignored" in x for x in lines):
            warnings.append("a request switch was ignored: " + next(x for x in lines if "ignored" in x)[:160])
        reused = any("prompt encode reused" in x for x in lines)
        if reused != (c["reuse"] == "c"):
            warnings.append(f"prompt reuse call '{c['reuse']}': the log {'shows' if reused else 'does not show'} an uploaded copy")
        if c["chain"] == 1 and req.get("noise_sha256") and req["noise_sha256"][0] != NOISE_1460_C1:
            warnings.append("the start noise is not that of task 1460's chained clip 1")
        rec["reuse"], rec["prompt_log"] = c["reuse"], [x for x in lines if "prompt encode" in x][:6]
        rec["warnings"] = warnings
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:600]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            try:
                lat = rows.float().numpy()
                full = hashlib.sha256(lat.tobytes()).hexdigest()
                rec["latent_sha256"], rec["latent_sha256_full"] = full[:16], full
                rec["latent_shape"], rec["latent_dtype"] = list(rows.shape), str(rows.dtype)
                rec["decode_args"] = held.get("decode_args")
                if not c["warmup"]:
                    np.save(ROOT / f"{name}.lat.npy", lat)
            except Exception as e:  # noqa: BLE001
                rec["latent_sha256"] = "unread: " + repr(e)[:120]
        key = held.get("key")
        if key is not None:
            try:
                k = key.float().numpy()
                rec["key_sha256"], rec["key_shape"], rec["key_dtype"] = hashlib.sha256(k.tobytes()).hexdigest(), list(k.shape), str(key.dtype)
                if not c["warmup"]:
                    np.save(ROOT / f"{name}.key.npy", k)
            except Exception as e:  # noqa: BLE001
                rec["key_sha256"] = "unread: " + repr(e)[:120]
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        if not c["warmup"]:  # a warm-up clip keeps its record and crc32 only
            frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        wave = out.audio[0].detach().cpu().float().numpy()
        if not c["warmup"]:
            np.save(ROOT / f"{name}.aud.npy", wave)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps(kept, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1472 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}")

    groups = {}
    for c, _ in clips:
        if c["reuse"]:
            groups.setdefault(c["name"][:-3], []).append(c["name"])
    for names in groups.values():  # task 1472: a reuse group the clock cut starts again: the calls are counted per process
        have = [n for n in names if (ROOT / f"{n}.json").exists()]
        if have and len(have) != len(names):
            for n in have:
                os.replace(ROOT / f"{n}.json", ROOT / f"{n}.json.cut-{JOB or 'x'}")
            logger.info(f"T1472 reuse group again from its first call: {names}")
    compiled = set()
    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            if c["src"] and not (ROOT / f"{c['src']}.yuv").exists() and not (ROOT / "fa-pictures.json").exists():
                errors.append(f"{name}: no frames of {c['src']}, the text clip the face pictures are made from")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                logger.error(f"T1472 clip skipped: {errors[-1]}")
                continue
            if c["prev"] and not (ROOT / f"{c['prev']}.yuv").exists():
                errors.append(f"{name}: no frames of {c['prev']}, the clip before it in the chain")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                logger.error(f"T1472 clip skipped: {errors[-1]}")
                continue
            # a split changes no tensor shape, only the count of forwards; the sparse arms share one trace
            # ex4 and ex6 share every shape; so do the two-pass arms at 2/3 size; arm bb has its own small size
            kind = "two56" if c["arm"] == "bb" else "two23" if c["arm"] in TWO_ARMS else "sparse" if SOL_ARMS.get(c["arm"]) else "one"
            shape = (c["shape"], c["dur"], kind)
            if c["arm"] in TWO_ARMS:  # low-res forwards, the upscaler, the refine forwards; two new shapes when cold
                cold = 0.0 if shape in compiled else 200.0 if kind == "two56" else 110.0
                need = 20.0 + c["forwards"] * 1.0 + c["refine"] * 2.5 + cold
            else:
                need = 16.0 + c["forwards"] * 2.5 + (0.0 if shape in compiled else 110.0 if kind == "sparse" else 45.0)
            if out_of_time(name, need):
                break
            try:
                render(c)
                ran.append(name)
            except Exception as e:  # noqa: BLE001  the next clip still runs: a refused two-pass clip is an answer
                errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1472 clip {name} failed: {type(e).__name__}: {e}")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                if len(errors) >= 3:
                    break
            compiled.add(shape)
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pipeline._refine_schedulers, pipeline._encode_keyframes = refine0, encode0
    # an optional clip the clock cut is not worth one more job (the task's cap is 4 jobs): only the plan's clips count
    missing = [c["name"] for c, needed in clips
               if needed and not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"{c['name']}.error").exists()]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "stopped": stopped, "missing": missing})
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1472 end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
