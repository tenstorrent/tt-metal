# READY1460
"""Task #1442 (user msgs 3552, 3613): ErosMax served from its 50-step file (v1n) under a step adapter, on the
first+last stream request of task 1422 (hedgehog ex4, 10 s = 243 frames, 1344x768), from the start noise of that
task's served clips.

One process is one model load of the tree's adapter pipeline (`MiniMaxH3TurboPipeline`) over the hybrid v1n folder
(task 1123's route: `hybrid1123.py`), the adapter at strength 1.0 with its own shifts:
  L   LightX2V 4-step adapter, 4 Euler forwards, the four speed defaults on by switch as serving builds ErosMax
  Lo  the same weights, the four speed defaults off as task 1422's arm O set them
  H   HyperFlow adapter, 8 forwards on its own grid, every forward dense, no matmul switch (as h3-hyperflow is served)
The rule the rows are read by was written first: /home/smarton/fasth3/private/eros-adapters/RULE.txt.

A token is `<case><shape>-10-f<forwards>-eu-s<seed>[-w]` (ex4fl-10-f4-eu-s44); `-w` is an untimed warm-up clip whose
record is kept and whose frames are not. A clip's files: <name>.yuv, <name>.aud.npy, <name>.json (start-noise
sha256 of every draw, sigmas, time per step, sections, decode profile); renders.jsonl and setup.jsonl for the job.
The transformer leaf is our own (`T1460_OWN_LEAF=1`): a job that misses it converts and writes it, then renders what
its clock still allows (each clip's record says `leaf`: read or written by its process); the next job of the same
label renders the rest. Every other leaf is linked from its owner and only read.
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
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: F401
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.pipelines.minimax_h3.scheduler import shift_sigmas
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1460_ROOT"])
DEADLINE = float(os.environ["T1460_DEADLINE"])
LABEL = os.environ.get("T1460_LABEL", "L")
JOB = os.environ.get("T1460_JOB", "")
PLAN = [t for t in os.environ.get("T1460_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1460_OPT", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1460_LOAD_KEYS", "").split())
REF = False
ADAPTER = os.environ.get("T1460_ADAPTER", "")
# video shift, audio shift, forwards, the adapter file's sha256 start (the adapters' own settings; task 1123's table)
ADAPTERS = {"hf": (12.0, 3.0, 8, "9297f4505bfd"), "lx": (6.0, 3.0, 4, "97b775707bb5")}
KIND = "hf" if LABEL == "H" else "lx"
OWN = os.environ.get("T1460_OWN_LEAF") == "1"
FACE_SRC = os.environ.get("T1460_FACE_SRC", "fat-10-f8r3-2p-s44")  # the text clip the face scene's pictures come from
# serving's per-request H3_SOL_DENSE_JOB=1 cells (h3.py 875cd5289): (kind, forwards) -> over this many seconds (None: any)
SERVED_DENSE = {
    "v1t": {("text", 6): 6, ("text", 8): 6},
    "v1tm025": {("image", 8): None, ("text", 8): 6, ("text", 4): 6},
}
ARMS = {"eu": "euler", "ga": "euler", "gb": "euler", "2p": "lcm", "2e": "euler", "d": "euler", "s1": "euler", "s2": "euler", "s3": "euler",
        "al": "euler", "ah": "euler", "bb": "euler", "e8": "euler", "f8": "euler",
        "lc": "lcm"}  # lc: one pass with the LCM step (the ladder arms K8 and K12 of RULE-addendum-ladder.txt)
# Task 1422: the two-pass arms, the request keys an arm adds to the 3 + 1 request, and the arms whose full forward
# starts at a level no value of MINIMAX_H3_REFINE_DENOISE gives (the refine schedule is patched in this driver).
TWO_ARMS = ("2p", "2e", "al", "ah", "bb", "e8", "f8")
ARM_ENV = {"al": {"MINIMAX_H3_REFINE_DENOISE": "0.2"}, "ah": {"MINIMAX_H3_REFINE_DENOISE": "0.4"},
           "bb": {"MINIMAX_H3_LOWRES_SCALE": "5/6"}}
REFINE_START = {"e8": 0.80, "f8": 0.875}
# Task 1422 cell regrid-4 (rule line D6): one pass, 4 Euler forwards on a grid that ends on a low-noise forward.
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
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1460", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale", "hyperflow",
        "turbo adapter", "AdaLN stays", "merged", "transformer file")  # fmt: skip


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
    """Task 1460 step 2 (spec of 12:21 PST 12-07): the face scene's start and last picture come from a text clip of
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
    m = re.fullmatch(r"(ex4|ex1|ex6|ex2|mo|fa)(s|fl|t)-(4|6|10)-f(2|3|4|5|6|8|12|49)(?:r(1|2|3))?-(eu|lc|ga|gb|2p|2e|al|ah|bb|e8|f8|d|s1|s2|s3)-s(\d+)(-w|-b|-wb|-c[1-4])?", token)
    assert m, f"bad plan token {token}"
    case, shape, dur, forwards, arm, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(6), int(m.group(7))
    refine = int(m.group(5) or REFINE)
    assert arm in TWO_ARMS or not m.group(5), f"{token}: a refine count goes with the two-pass arm only"
    assert arm in TWO_ARMS or (arm in SOL_ARMS) == (LABEL == "sol"), f"{token}: arm {arm} does not run under label {LABEL}"
    # task 1460: one load under label L runs both arms, f4 = arm L and f3 = arm L3 (the pipeline's own shift-6 grid at 3 forwards)
    own = (3, 4) if LABEL == "L" else (3,) if LABEL == "L3" else (ADAPTERS[KIND][2],)
    assert arm == "eu" and forwards in own, f"{token}: label {LABEL} runs {own} forwards in one pass"
    fr = os.environ["T1460_FRAMES"]  # follow-up cells: the pictures of the token's case
    src = None
    if case == "fa" and shape != "t":  # the face scene: pictures from our own text clip of the same label folder
        fr, src = str(ROOT), f"{LABEL}-{FACE_SRC}"
    assert (shape == "r") == REF, f"{token}: a reference clip runs under a ...ref label only"
    files = {
        "s": {"image": f"{fr}/{case}-first.png"},
        "fl": {"image": f"{fr}/{case}-first.png", "last_image": f"{fr}/{case}-last.png"},
        "r": {"reference": os.environ.get("T1460_REFPIC")},
        "t": {},  # a text job (order of 08:07 PST 12-07: the motion scene mo): no picture
    }[shape]
    tail = m.group(8) or ""
    chain = int(tail[2:]) if tail.startswith("-c") else 0
    assert not chain or shape == "fl", f"{token}: a chain is of first+last-frame clips"
    prev = f"{LABEL}-{token[:-1]}{chain - 1}" if chain > 1 else None
    if prev:  # made from the previous clip's last frame when this clip's turn comes
        files["image"] = str(ROOT / f"{LABEL}-{token}.start.png")
    if chain and chain % 2 == 0:  # task 1460: end pictures in turn, so every clip of the chain has a head turn
        files["last_image"] = f"{fr}/{case}-first.png"  # c1 and c3 end on the last picture, c2 and c4 on the first
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "shape": shape, "dur": dur,
            "kind": {"s": "image", "fl": "first+last", "r": "reference", "t": "text"}[shape], "frames": policy.get_num_frames(dur),
            "forwards": forwards, "refine": refine, "arm": arm, "seed": seed, "files": files, "warmup": m.group(8) in ("-w", "-wb"), "repeat": m.group(8) in ("-b", "-wb"),
            "chain": chain, "prev": prev, "src": src}  # fmt: skip


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1460(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1460_CASES"]))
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
    assert LABEL in ("L", "Lo", "H", "Ls", "Lf", "La", "Lv", "L3"), LABEL
    assert os.environ.get("H3_SOL_ATTN") == "0", "every label loads with H3_SOL_ATTN=0: every forward dense"
    assert os.environ.get("H3_VAE_TILE_OVERLAP") == {"Lo": "64", "Lv": "64", "H": None}.get(LABEL, "32"), \
        "decode overlap: 32 as serving's ErosMax (L and its one-switch arms), 64 set (Lo, Lv), the VAE's own (H)"
    assert "MINIMAX_H3_LOWRES_UPSCALER" not in os.environ, "one pass only: no upscaler at this load"
    for k in ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert k not in os.environ, f"{k} is set: the adapter is given to the pipeline, the base is the hybrid folder"
    assert Path(ADAPTER).is_file(), f"no adapter file {ADAPTER}"
    assert (Path(os.environ["MINIMAX_H3_MODEL_PATH"]) / "SOURCE.json").is_file(), "the base is not the hybrid v1n folder"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1460_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # a linked leaf is another owner's: read it, never write there; our own is written on a miss
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            if not OWN:  # a miss: converting takes minutes, and the leaf is not ours to write
                entry["cache"] = "miss"
                _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
                raise RuntimeError(f"T1460 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")
            entry["cache"] = "written"
            _append("setup.jsonl", {"kind": "transformer cache miss: converting and writing our own leaf", **entry})
            t2 = time.time()
            state = get0()
            entry["read_s"] = round(time.time() - t2, 1)
            logger.info(f"T1460 transformer state read and converted in {entry['read_s']} s: {len(state)} tensors")
            return state

        kw["get_torch_state_dict"] = get
        if not OWN:
            kw["create_cache"] = False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1460 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER,
        lora_path=ADAPTER, lora_strength=1.0, video_shift=ADAPTERS[KIND][0], audio_shift=ADAPTERS[KIND][1])  # fmt: skip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    assert pipeline._latent_upscaler is None, "no upscaler at this load"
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
        "adapter": ADAPTER, "merged_targets": _try(lambda: getattr(pipeline, "merged_targets", None)),
        "model_path": os.environ.get("MINIMAX_H3_MODEL_PATH"), "own_leaf": OWN,
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None,
        "adaln_curve": _try(lambda: bool(getattr(pipeline._transformer, "adaln_curve", False))),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())),
        "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
    })  # fmt: skip
    assert str(weights).startswith(ADAPTERS[KIND][3]) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
    assert (getattr(pipeline, "hyperflow", None) is not None) == (KIND == "hf"), LABEL
    assert (pipeline.video_shift, pipeline.audio_shift) == ADAPTERS[KIND][:2], (pipeline.video_shift, pipeline.audio_shift)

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
        return decode0(vae_, rows, *args, **kw)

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
            if c["chain"] and c["chain"] % 2 == 0:  # task 1460: this clip ends on the scene's first picture
                notes["last_image"] = {**made["image"], "chain": "clip %d of the chain ends on the scene's first picture "
                                       "(end pictures in turn: c1 and c3 the last picture, c2 and c4 the first)" % c["chain"]}  # fmt: skip
        for k, f in c["files"].items():
            img = Image.open(f).convert("RGB")
            if k == "reference":
                keys["references"] = [MiniMaxH3Reference(image=img)]
            else:
                keys[k] = img
        env = {**served_env(c), "MINIMAX_H3_SAMPLER": ARMS[c["arm"]], "MINIMAX_H3_PROMPT_REUSE": "0"}
        if KIND == "hf":  # HyperFlow steps on its own grid with its own endpoints: no sampler key, as it is served
            env.pop("MINIMAX_H3_SAMPLER")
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
            "adapter": ADAPTER, "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "leaf": [e.get("cache") for e in cached],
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
        rec["warnings"] = warnings
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:600]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            try:
                rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
                rec["latent_shape"] = list(rows.shape)
            except Exception as e:  # noqa: BLE001
                rec["latent_sha256"] = "unread: " + repr(e)[:120]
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
        logger.info(f"T1460 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}")

    compiled = set()
    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            if c["src"] and not (ROOT / f"{c['src']}.yuv").exists() and not (ROOT / "fa-pictures.json").exists():
                errors.append(f"{name}: no frames of {c['src']}, the text clip the face pictures are made from")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                logger.error(f"T1460 clip skipped: {errors[-1]}")
                continue
            if c["prev"] and not (ROOT / f"{c['prev']}.yuv").exists():
                errors.append(f"{name}: no frames of {c['prev']}, the clip before it in the chain")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                logger.error(f"T1460 clip skipped: {errors[-1]}")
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
                logger.error(f"T1460 clip {name} failed: {type(e).__name__}: {e}")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                if len(errors) >= 3:
                    break
            compiled.add(shape)
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pipeline._refine_schedulers = refine0
    # an optional clip the clock cut is not worth one more job (the task's cap is 4 jobs): only the plan's clips count
    missing = [c["name"] for c, needed in clips
               if needed and not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"{c['name']}.error").exists()]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "stopped": stopped, "missing": missing})
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1460 end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
