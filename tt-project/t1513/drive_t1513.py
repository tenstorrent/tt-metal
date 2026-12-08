# READY1513
"""Task #1437 (user msg 3552): Mystic 8 beside Chili on the still-camera hedgehog; a structure copy of task 1407's driver.

Task 1437's arms and their keys are in RULE-1437-ADDENDUM.txt (part B) and in the table under "task 1437's arms"
below: S / Sk as served (serving's h3_sampler.py res_multistep wrapper over the Euler loop), E / Ek the tree's Euler,
L the LCM step, KE / KEk / KL / KS / KSk the same at video shift 10 (pipeline.video_shift for that request). Labels: mys
(v1tm025, Mystic 0.25) and m75 (v1tm, Mystic 0.75). Cases: ex4 (start picture, image=) and ex4fl (first+last pictures,
image= and last_image=). A plan token is <case>-<10|4>-<arm>-s<seed>. What follows is task 1407's text; its arms stay
in the table but no case of this task lists them.


One model load of the served Mystic file v1tm025 (layout comfy_pruned, MiniMaxH3Pipeline) per job, then the plan's
clips: 10 s (243 frames) at 1344x768, num_inference_steps = forwards + 1. Tree ltx-rt f0920c13c067 with serving's
load switches (QKV hifi2, AGMM balanced, FF_UP lofi, SDPA lofi, H3_SOL_ATTN=0, H3_VAE_TILE_OVERLAP=32, the learned
upscaler built at load). A plan token is <case>-10-<arm>-s<seed>.
Cases: ex4 (the hedgehog start picture, called with image=) and alley (text alone, no picture, the chat's hf/alley.txt).
Request switches are set per clip and removed after it; MINIMAX_H3_PROMPT_REUSE=0 on every request.
TWO = MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned, MINIMAX_H3_REFINE_STEPS=3.
Arms of ex4 (K = MINIMAX_H3_PROMPT_KEYFRAMES):
  H1   one pass 8, no sampler key (Euler), K=0, H3_SOL_DENSE_JOB=1: what serving requests for the 8-forward job.
  H2   H1 with K=1.
  H3   TWO, MINIMAX_H3_LOWRES_STEPS=8, K=0, H3_SOL_DENSE_JOB=1: 8 small + 3 full LCM, text alone.
  H4p  TWO, MINIMAX_H3_LOWRES_STEPS=4, K=1: 4 small + 3 full LCM, the picture in the prompt (where sulphur saw the fault).
  H4t  H4p with K=0 (text alone), from the same noise.
  H14  one pass 4, no sampler key, MINIMAX_H3_LOWRES_STEPS=0, K=1: what serving requests for the 4-forward job.
  H4e  H4p with MINIMAX_H3_SAMPLER=euler (both passes Euler).
  H4x  H4t with MINIMAX_H3_SAMPLER=euler (both passes Euler, text alone).
Arms of alley:
  A1   one pass 4, no sampler key, MINIMAX_H3_LOWRES_STEPS=0, K=1, H3_SOL_DENSE_JOB=1: as served.
  A2   TWO, MINIMAX_H3_LOWRES_STEPS=4, K=1, H3_SOL_DENSE_JOB=1: 4 small + 3 full LCM.
  A3   one pass 8, no sampler key, K=1, H3_SOL_DENSE_JOB=1.
Fix arms, either case, the case's 4 + 3 LCM request (H4p or A2) with one key changed:
  Fe   MINIMAX_H3_SAMPLER=euler      Fr2  MINIMAX_H3_REFINE_STEPS=2
  Fd2  MINIMAX_H3_REFINE_DENOISE=0.2  Fb   MINIMAX_H3_LOWRES_UPSCALE=bicubic
The driver changes no call of the pipeline: its hooks only record. Equal noise: per clip the record holds the sha256
of each noise draw (the request's keyframe, video and audio rows at the seed, the refine draw), of the low-res noise
rows and hand-off noise, and of the LCM generator's state before each step, so two arms of a seed are compared draw
by draw. The first clip of a process and of an arm is its timing warm-up (kept and measured, marked untimed).
Kept per clip: lossless yuv420p frames (<name>.yuv), the waveform, the record <name>.json.
A structure copy of task 1402's drive_t1402.py (earlier tasks' arms and labels are left in, unused here).
"""
import hashlib
import importlib.util
import json
import os
import re
import signal
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1513_ROOT"])
DEADLINE = float(os.environ["T1513_DEADLINE"])
LABEL = os.environ.get("T1513_LABEL", "srv")
JOB = os.environ.get("T1513_JOB", "")
PLAN = [t for t in os.environ.get("T1513_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1513_OPT", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1513_LOAD_KEYS", "").split())
MODEL = {
    "mysacc": "v1tm025",
    "mys": "v1tm025",
    "m75": "v1tm",
    "lxf": "v1nm025lx",
    "s1": "v1t",
    "s2": "v1t",
    "srv": "v1t",
    "p2": "v1t",
    "p3": "v1tm025",
    "w2": "v1t",
    "w3": "v1tm025",
    "x2": "v1t",
    "x3": "v1tm025",
    "y2": "v1t",
    "y3": "v1tm025",
    "z2": "v1t",
    "z3": "v1tm025",
    "v2": "v1t",
    "v3": "v1tm025",
    "n2": "v1t",
    "c2": "v1t",
}[LABEL]
PDD = False
ADAPTER = os.environ.get("T1513_ADAPTER", "")  # label lxf: the LightX2V v1.3 file, merged at 1.0
LXF_DIGEST = "97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b"  # the adapter file's sha256
REFINE = 3
TWO_PASS = {"MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "8", "MINIMAX_H3_LOWRES_SCALE": "2/3",
            "MINIMAX_H3_LOWRES_UPSCALE": "learned", "MINIMAX_H3_REFINE_STEPS": str(REFINE),
            "MINIMAX_H3_PROMPT_REUSE": "0", **({"H3_SOL_DENSE_JOB": "1"} if LABEL in ("mys", "mysacc", "lxf", "p3", "w3", "x3", "y3", "z3", "v3") else {})}  # fmt: skip
# arm: (forwards asked, request switches, forwards that run, noise draws, PDD node the refine forward starts from)
ARMS = {
    "unset": (8, TWO_PASS, 8 + REFINE, 2, None),
    "one": (8, {**TWO_PASS, policy.PROMPT_KEYFRAMES_ENV: "1"}, 8 + REFINE, 2, None),
    "zero": (8, {**TWO_PASS, policy.PROMPT_KEYFRAMES_ENV: "0"}, 8 + REFINE, 2, None),
    "tree": (
        8,
        {**TWO_PASS, policy.PROMPT_KEYFRAMES_ENV: "1"},
        8 + REFINE,
        2,
        None,
    ),  # task 1402's arms: the key set in both
    "text": (8, {**TWO_PASS, policy.PROMPT_KEYFRAMES_ENV: "0"}, 8 + REFINE, 2, None),
    # the recipe (label lxf): 4 small + 3 full, the tree's request and the text-only one
    "r4tree": (4, {**TWO_PASS, "MINIMAX_H3_LOWRES_STEPS": "4", policy.PROMPT_KEYFRAMES_ENV: "1"}, 4 + REFINE, 2, None),
    "r4text": (4, {**TWO_PASS, "MINIMAX_H3_LOWRES_STEPS": "4", policy.PROMPT_KEYFRAMES_ENV: "0"}, 4 + REFINE, 2, None),
    # the cell's neighbours, key unset: their hashes on the piece 2 head equal the landed head's
    "fl": (8, TWO_PASS, 8 + REFINE, 2, None),
    "s6": (6, {**TWO_PASS, "MINIMAX_H3_LOWRES_STEPS": "6"}, 6 + REFINE, 2, None),
    "r2": (8, {**TWO_PASS, "MINIMAX_H3_REFINE_STEPS": "2"}, 8 + 2, 2, None),
    # the further recipes of the wider default (labels w2, w3), key unset, as task 1380 asked for them
    "e4u": (4, {**TWO_PASS, "MINIMAX_H3_LOWRES_STEPS": "4"}, 4 + REFINE, 2, None),
    "st31u": (
        3,
        {
            "MINIMAX_H3_SAMPLER": "euler",
            "MINIMAX_H3_PROMPT_REUSE": "0",
            "MINIMAX_H3_LOWRES_STEPS": "3",
            "MINIMAX_H3_LOWRES_SCALE": "2/3",
            "MINIMAX_H3_LOWRES_UPSCALE": "learned",
            "MINIMAX_H3_REFINE_STEPS": "1",
        },
        3 + 1,
        2,
        None,
    ),
    "st4u": (4, {"MINIMAX_H3_SAMPLER": "euler", "MINIMAX_H3_PROMPT_REUSE": "0"}, 4, 1, None),
    # the off switch on the first+last 3 + 1 job (label n2, where that job is text-only by default)
    "st31one": (
        3,
        {
            "MINIMAX_H3_SAMPLER": "euler",
            "MINIMAX_H3_PROMPT_REUSE": "0",
            "MINIMAX_H3_LOWRES_STEPS": "3",
            "MINIMAX_H3_LOWRES_SCALE": "2/3",
            "MINIMAX_H3_LOWRES_UPSCALE": "learned",
            "MINIMAX_H3_REFINE_STEPS": "1",
            policy.PROMPT_KEYFRAMES_ENV: "1",
        },
        3 + 1,
        2,
        None,
    ),
    # the off switch on the first+last one pass of 4 forwards (label c2, where that job is text-only by default)
    "st4one": (
        4,
        {"MINIMAX_H3_SAMPLER": "euler", "MINIMAX_H3_PROMPT_REUSE": "0", policy.PROMPT_KEYFRAMES_ENV: "1"},
        4,
        1,
        None,
    ),
    # the off switch on the start-picture 4 + 3 LCM job (label c2, where that job is text-only by default at 10 s 1344x768)
    "e4one": (4, {**TWO_PASS, "MINIMAX_H3_LOWRES_STEPS": "4", policy.PROMPT_KEYFRAMES_ENV: "1"}, 4 + REFINE, 2, None),
}
# task 1437's arms (see the docstring)
_K, _B, _DJ = policy.PROMPT_KEYFRAMES_ENV, {"MINIMAX_H3_PROMPT_REUSE": "0"}, {"H3_SOL_DENSE_JOB": "1"}
_TWO = {
    "MINIMAX_H3_SAMPLER": "lcm",
    "MINIMAX_H3_LOWRES_SCALE": "2/3",
    "MINIMAX_H3_LOWRES_UPSCALE": "learned",
    "MINIMAX_H3_REFINE_STEPS": str(REFINE),
    **_B,
}
_TP4 = {**_TWO, "MINIMAX_H3_LOWRES_STEPS": "4", _K: "1"}  # the case's 4 + 3 LCM request (the alley adds the dense key)
ARMS.update(
    {
        "H1": (8, {**_B, _K: "0", **_DJ}, 8, 1, None),
        "H2": (8, {**_B, _K: "1", **_DJ}, 8, 1, None),
        "H3": (8, {**_TWO, "MINIMAX_H3_LOWRES_STEPS": "8", _K: "0", **_DJ}, 8 + REFINE, 2, None),
        "H4p": (4, _TP4, 4 + REFINE, 2, None),
        "H4t": (4, {**_TP4, _K: "0"}, 4 + REFINE, 2, None),
        "H14": (4, {**_B, "MINIMAX_H3_LOWRES_STEPS": "0", _K: "1"}, 4, 1, None),
        "H4e": (4, {**_TP4, "MINIMAX_H3_SAMPLER": "euler"}, 4 + REFINE, 2, None),
        "H4x": (4, {**_TP4, _K: "0", "MINIMAX_H3_SAMPLER": "euler"}, 4 + REFINE, 2, None),
        "A1": (4, {**_B, "MINIMAX_H3_LOWRES_STEPS": "0", _K: "1", **_DJ}, 4, 1, None),
        "A2": (4, {**_TP4, **_DJ}, 4 + REFINE, 2, None),
        "A3": (8, {**_B, _K: "1", **_DJ}, 8, 1, None),
        "Fe": (4, {**_TP4, "MINIMAX_H3_SAMPLER": "euler"}, 4 + REFINE, 2, None),
        "Fr2": (4, {**_TP4, "MINIMAX_H3_REFINE_STEPS": "2"}, 4 + 2, 2, None),
        "Fd2": (4, {**_TP4, "MINIMAX_H3_REFINE_DENOISE": "0.2"}, 4 + REFINE, 2, None),
        "Fb": (4, {**_TP4, "MINIMAX_H3_LOWRES_UPSCALE": "bicubic"}, 4 + REFINE, 2, None),
    }
)
# task 1437's arms (RULE-1437-ADDENDUM.txt B): one pass of 8 forwards, each from the same start noise
_L = {"MINIMAX_H3_SAMPLER": "lcm"}
ARMS.update(
    {
        "S": (8, {**_B, _K: "0", **_DJ}, 8, 1, None),  # as served: serving's res_multistep wrapper over the Euler loop
        "Sk": (8, {**_B, _K: "1", **_DJ}, 8, 1, None),  # as served on the first+last job (pictures in the prompt)
        "E": (8, {**_B, _K: "0", **_DJ}, 8, 1, None),  # the tree's Euler step
        "Ek": (8, {**_B, _K: "1", **_DJ}, 8, 1, None),
        "L": (8, {**_B, _K: "0", **_DJ, **_L}, 8, 1, None),  # the LCM step, text alone
        "KE": (
            8,
            {**_B, _K: "0", **_DJ},
            8,
            1,
            None,
        ),  # Chili's record: 9-point grid, 8 forwards, video shift 10; Euler
        "KEk": (8, {**_B, _K: "1", **_DJ}, 8, 1, None),
        "KL": (8, {**_B, _K: "0", **_DJ, **_L}, 8, 1, None),  # the same grid with the LCM step
        "KS": (8, {**_B, _K: "0", **_DJ}, 8, 1, None),  # shift 10 under serving's res_multistep
        "KSk": (8, {**_B, _K: "1", **_DJ}, 8, 1, None),
    }
)
RES_ARMS = ("S", "Sk", "KS", "KSk")  # rendered inside h3_sampler.use(pipeline, RES_MULTISTEP)
SHIFT_OF = {"KE": 10.0, "KEk": 10.0, "KL": 10.0, "KS": 10.0, "KSk": 10.0}  # pipeline.video_shift for the request
CASE_ARMS = {
    "ex4": ("S", "E", "L", "KE", "KL", "KS", "H4x"),
    "ex4fl": ("Sk", "Ek", "S", "E", "L", "KEk", "KE", "KL", "KSk", "KS"),
}
# Prompt arms (task 1430 RULE-1430-ADDENDUM-PROMPTARMS): a case whose job is ex4's or ex4fl's and whose text alone differs.
JOB_OF = {
    "ex4": "ex4",
    "ex4nc": "ex4",
    "ex4st": "ex4",
    "ex4ncst": "ex4",
    "ex4fl": "ex4fl",
    "ex4fs": "ex4fl",
    "ex4lk": "ex4fl",
    "ex4lks": "ex4",
    "ex4lkn": "ex4",
}  # locked-camera text (task 1430 RULE-1430-ADDENDUM-LOCKED)
WEIGHTS = {
    "mysacc": policy.EROS_MAX_V1_TURBO_MYSTIC_025,
    "mys": policy.EROS_MAX_V1_TURBO_MYSTIC_025,
    "m75": policy.EROS_MAX_V1_TURBO_MYSTIC,
}
LAST_ARMS = ("fl", "st31u", "st4u", "st31one", "st4one")  # first+last requests
# shape: (seconds, width, height, start picture)
SHAPES = {"10": (10, 1344, 768, "first.png"), "4": (4, 1344, 768, "first.png")}
# the arms whose request, key unset, is text-only by default on the label's head
TEXT_DEFAULT = {
    "p2": ("unset",),
    "p3": ("unset",),
    "w2": ("unset", "e4u", "st31u", "st4u"),
    "w3": ("unset",),
    "x2": ("unset",),
    "x3": ("unset",),
    "y2": ("unset", "e4u", "st31u", "st4u"),
    "y3": ("unset",),
    "z2": ("unset",),
    "z3": ("unset",),
    "n2": ("unset", "st31u"),
    "c2": ("unset", "st31u", "st4u", "e4u"),
}
# the shapes a label's default holds at, where it is not every shape (z3: Mystic's cell is 10 s 1344x768 alone)
TEXT_SHAPES = {"z3": ("10", "5"), "n2": ("10", "5"), "c2": ("10", "5")}  # n2: ErosMax at 1344x768 alone too
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_REFINE_STEPS",
                "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_PROMPT_REUSE",
                policy.PROMPT_KEYFRAMES_ENV)  # fmt: skip
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1513", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale", "text-only prompt")  # fmt: skip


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


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {
        k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))
    }


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def clip_of(token):
    m = re.fullmatch(r"(%s)-(10|4)-(%s)-s(\d+)" % ("|".join(sorted(JOB_OF, key=len, reverse=True)), "|".join(sorted(ARMS, key=len, reverse=True))), token)  # fmt: skip
    assert m, f"bad plan token {token}"
    case, shape, arm, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
    job = JOB_OF[case]
    dur, width, height, picture = SHAPES[shape]
    assert LABEL in WEIGHTS and arm in CASE_ARMS[job], f"{token}: arm {arm} is not one of case {case}"
    forwards, env, ran, draws, node = ARMS[arm]
    env = dict(env)
    two = env.get("MINIMAX_H3_LOWRES_STEPS", "0") != "0"
    fr = os.environ["T1513_FRAMES"]
    files = {"image": f"{fr}/ex4-{picture}"}
    if job == "ex4fl":
        files["last_image"] = f"{fr}/ex4-last.png"
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "dur": dur, "kind": "first+last" if job == "ex4fl" else "start picture",
            "res": arm in RES_ARMS, "shift": SHIFT_OF.get(arm),
            "frames": policy.get_num_frames(dur), "forwards": forwards, "env": env, "ran": ran, "draws": draws,
            "node": node, "arm": arm, "seed": seed, "shape": shape, "width": width, "height": height, "warm": f"{case}-{shape}-{arm}",
            "group": f"{job}-{shape}-{'two' if two else 'one'}", "two": two, "files": files}  # fmt: skip


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1513(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1513_CASES"]))
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "no plan"
    for c, _ in clips:
        for k, f in c["files"].items():
            assert f and Path(f).exists(), f"{c['name']}: no picture for {k}"
            with Image.open(f) as im:
                assert im.size == (c["width"], c["height"]), (f, im.size)
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert os.environ.get("H3_SOL_ATTN") == "0", "serving loads these modes with H3_SOL_ATTN=0"
    two_pass = True
    if two_pass:
        assert Path(os.environ["MINIMAX_H3_LOWRES_UPSCALER"]).exists(), "no upscaler file"
    switches = {
        k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1513_", "TT_DIT_"))
    }

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if (
            not (sub.startswith("transformer") or sub.startswith("comfy_pruned"))
            or get0 is None
            or tt_model.is_loaded()
        ):
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(
                f"T1513 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written"
            )

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1513 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                  task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
    if LABEL == "lxf":
        for k in (
            "H3_TRANSFORMER_FILE",
            "H3_TRANSFORMER_LAYOUT",
            "MINIMAX_H3_LORA_PATH",
            "MINIMAX_H3_LORA_STRENGTH",
            "MINIMAX_H3_VIDEO_SHIFT",
            "MINIMAX_H3_AUDIO_SHIFT",
        ):
            assert (
                k not in os.environ
            ), f"{k} is set: label lxf loads the folder's own transformer with the adapter given here"
        assert ADAPTER and Path(ADAPTER).exists(), "no adapter file"
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            **common, lora_path=ADAPTER, lora_strength=1.0, video_shift=6.0, audio_shift=3.0
        )
    else:
        pipeline = MiniMaxH3Pipeline.create_pipeline(**common)
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    if two_pass:
        assert pipeline._latent_upscaler is not None, "the learned latent upscaler was not built at load"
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
        "kind": "load", "load_s": load_s, "weights": weights, "task": "t2va", "commit": os.environ.get("T1513_COMMIT"),
        "transformer_file": str(getattr(pipeline, "transformer_file", None)), "transformer_cache": cached or None,
        "adapter": ADAPTER or None, "model_path": os.environ.get("MINIMAX_H3_MODEL_PATH"),
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "merged_targets": getattr(pipeline, "merged_targets", None),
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
        "pdd": _try(lambda: {
            "pdd_steps": int(pipeline._pdd["contract"]["pdd_steps"]),
            "pdd_step_indices": [int(i) for i in pipeline._pdd["contract"].get("pdd_step_indices", [])],
            "grid_max_t": pipeline._pdd["contract"].get("grid_max_t"),
            "shifts": {k: float(v) for k, v in pipeline._pdd["shifts"].items()}}) if PDD else None,
    })  # fmt: skip
    assert cached and all(
        e["cache"] == "read" for e in cached
    ), f"T1513 the transformer's weights were not read from the cache: {cached}"
    if LABEL == "lxf":
        assert weights == LXF_DIGEST == pipeline._lora_digest, (weights, pipeline._lora_digest)
        assert pipeline.transformer_file is None and getattr(pipeline, "hyperflow", None) is None, LABEL
        assert (pipeline.video_shift, pipeline.audio_shift) == (6.0, 3.0), (pipeline.video_shift, pipeline.audio_shift)
    else:
        assert weights == WEIGHTS[LABEL], weights
    applied = _applied(pipeline)
    # task 1513: the arm (S, O, SS = S + SDPA HiFi2, SA = S + AGMM accurate, SF = S + FF-up HiFi2) names the matmul settings
    ARM = os.environ["T1513_ARM"]
    want = {"ff1_fidelity": "LoFi", "qkv_fidelity": "HiFi2", "sdpa_fidelity": "LoFi"}
    if ARM in ("O", "SF"):
        want["ff1_fidelity"] = "HiFi2"
    if ARM in ("O", "SS"):
        want["sdpa_fidelity"] = "HiFi2"
    assert (ARM == "O") == (LABEL == "mysacc"), (ARM, LABEL)
    # ff1_pins read True with AGMM balanced and False with accurate (task 1437's two jobs): asserted for S and O, recorded for the rest
    if ARM in ("S", "O"):
        want["ff1_pins"] = "True" if ARM == "S" else "False"
    assert os.environ.get("MINIMAX_H3_AGMM_MODE") == ("accurate" if ARM in ("O", "SA") else "balanced"), os.environ.get("MINIMAX_H3_AGMM_MODE")
    wrong = {k: applied.get(k) for k, v in want.items() if v.lower() not in str(applied.get(k)).lower()}
    _append("setup.jsonl", {"kind": "matmul check", "want": want, "applied": applied, "wrong": wrong, "arm": ARM, "agmm_mode": os.environ.get("MINIMAX_H3_AGMM_MODE")})
    assert not wrong, f"T1513 label {LABEL}: the first block's matmul settings are not the label's: {wrong}"

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    refine0, denoise_refine0 = pipeline._refine_schedulers, pipeline._denoise_refine
    low_noise0, handoff0, lcm0 = pm.lowres_noise_rows, pm.lowres_handoff_rows, pm.MiniMaxH3Scheduler.lcm_step
    encode_keyframes0, prompt0 = pipeline._encode_keyframes, pipeline._encode_request_prompt
    state, lock = {"node": None, "arm": None}, threading.Lock()

    def refine():
        node = state["node"]
        if node is None:
            got = refine0()
        else:  # the tree has no refine pass for a PDD file: one forward from this node of the file's grid to clean
            contract = pipeline._pdd["contract"]
            grid = int(contract["pdd_steps"])
            got = (pm.MiniMaxH3Scheduler(shift=pipeline.video_shift), pm.MiniMaxH3Scheduler(shift=pipeline.audio_shift))
            for modality, sched in zip(("video", "audio"), got):
                nodes, _ = comfy_h3.pdd_plan(contract, [node, grid], pipeline._pdd["shifts"][modality])
                sched.set_timesteps(sigmas=nodes.to(torch.float32))
        if got is not None:
            req["refine_video_sigmas"] = [round(float(x), 5) for x in got[0].sigmas]
            req["refine_audio_sigmas"] = [round(float(x), 5) for x in got[1].sigmas]
        return got

    def denoise_refine(*args, **kw):
        node = state["node"]
        if node is not None:  # the fused head of grid intervals [node, grid) for the one refine forward
            grid = int(pipeline._pdd["contract"]["pdd_steps"])
            pipeline._pdd_active = ({"video": [node, grid], "audio": [node, grid]}, pipeline._pdd_active[1])
            req["refine_pdd_nodes"] = [node, grid]
        return denoise_refine0(*args, **kw)

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def _h(x):  # sha256 of a tensor's values (fp32), or of each of a list's
        if x is None:
            return None
        if isinstance(x, (list, tuple)):
            return [_h(y) for y in x]
        return hashlib.sha256(x.detach().float().contiguous().numpy().tobytes()).hexdigest()

    def draw(generator, **kw):  # the refine draw runs on a host thread beside the first pass
        out = draw0(generator, **kw)
        entry = {"conditions": len(kw.get("condition_latent_shapes", ())),
                 "keyframe": _h(out[0]), "video": _h(out[1]), "audio": _h(out[2]),
                 "video_shape": list(out[1].shape), "audio_shape": list(out[2].shape)}  # fmt: skip
        with lock:
            entry["draw"] = "refine" if req.get("noise_sha256") else "request"
            req.setdefault("noise_sha256", []).append(entry)
        return out

    def low_noise(rows, *args, **kw):
        out = low_noise0(rows, *args, **kw)
        with lock:
            req.setdefault("lowres_noise_sha256", []).append({"in": _h(rows), "out": _h(out), "shape": list(out.shape)})
        return out

    def handoff(lowres_rows, noise_rows, sigma, *args, **kw):
        out = handoff0(lowres_rows, noise_rows, sigma, *args, **kw)
        with lock:
            req.setdefault("handoff", []).append({"noise": _h(noise_rows), "sigma": round(float(sigma), 6),
                                                  "rows_in": _h(lowres_rows), "rows_out": _h(out)})  # fmt: skip
        return out

    def lcm(self, i, sample, model_output, generator):  # the generator's state before the step: what it will draw
        entry = {"i": int(i), "sigma": round(float(self.sigmas[i]), 6), "shape": list(sample.shape),
                 "generator": hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest()}  # fmt: skip
        with lock:
            req.setdefault("lcm_steps", []).append(entry)
        return lcm0(self, i, sample, model_output, generator)

    def encode_keyframes(vae_, keyframes):
        t1 = time.perf_counter()
        out = encode_keyframes0(vae_, keyframes)
        with lock:
            req.setdefault("keyframe_encode", []).append({
                "pictures": [list(k.size) if hasattr(k, "size") and not callable(k.size) else None for k in keyframes],
                "rows": _h(out), "shape": list(out.shape), "s": round(time.perf_counter() - t1, 3)})  # fmt: skip
        return out

    def prompt_hook(flavor, prompt_, keyframes):
        # records what the pipeline asked the prompt encoder for; the call is the pipeline's own
        t1 = time.perf_counter()
        out = prompt0(flavor, prompt_, keyframes)
        entry = {"ran": flavor, "pictures_in_prompt": len(keyframes), "s": round(time.perf_counter() - t1, 3)}
        try:
            entry["rows"] = int(out[1].shape[0])
            entry["tags"] = {
                str(int(k)): int(v) for k, v in zip(*torch.unique(out[1].detach().cpu(), return_counts=True))
            }
        except Exception as e:  # noqa: BLE001
            entry["unread"] = type(e).__name__
        with lock:
            req.setdefault("prompt", []).append(entry)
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
    pipeline._refine_schedulers, pipeline._denoise_refine = refine, denoise_refine
    pm.lowres_noise_rows, pm.lowres_handoff_rows, pm.MiniMaxH3Scheduler.lcm_step = low_noise, handoff, lcm
    pipeline._encode_keyframes, pipeline._encode_request_prompt = encode_keyframes, prompt_hook
    stopped, errors, ran, warmed, failed_arms = [], [], [], {}, set()
    # serving's sampler file (ltx-server github/main 0baae6ce8, ltx_server/h3_sampler.py), loaded as it is
    spec = importlib.util.spec_from_file_location("h3_sampler", os.environ["T1513_SAMPLER"])
    h3_sampler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h3_sampler)
    res_step0, res = h3_sampler.step, {"steps": 0, "lines": []}

    def res_step(*args, **kw):
        res["steps"] += 1
        return res_step0(*args, **kw)

    def res_print(*args, **kw):
        res["lines"].append(" ".join(str(a) for a in args)[:300])
        print(*args, **kw)

    h3_sampler.step, h3_sampler.print = res_step, res_print
    shift0, sigmas_at = float(pipeline.video_shift), {}
    _append("setup.jsonl", {"kind": "sampler", "file": os.environ["T1513_SAMPLER"], "sha256": _sha(os.environ["T1513_SAMPLER"]),
                            "video_shift_at_load": shift0})  # fmt: skip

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
        for k, f in c["files"].items():
            notes[k] = {"from": Path(f).name, "sha256": _sha(f),
                        "why": f"the hedgehog ex4 {'last' if k == 'last_image' else 'start'} picture of the chat's chili set, fitted to the clip's size (task 1386's staged copy)"}  # fmt: skip
            keys[k] = Image.open(f).convert("RGB")
        env = dict(c["env"])
        two, ran_forwards = c["two"], c["ran"]
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        state["node"], state["arm"] = c["node"], c["arm"]
        asked = forwards + 1
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        prompt = cases[c["case"]]["video_prompt"]
        res["steps"], res["lines"] = 0, []
        pipeline.video_shift = float(c["shift"] or shift0)
        t = clock["t0"] = time.perf_counter()
        try:
            with h3_sampler.use(pipeline, h3_sampler.RES_MULTISTEP if c["res"] else h3_sampler.EULER):
                out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked, num_frames=c["frames"],
                               height=c["height"], width=c["width"], **keys)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            pipeline.video_shift = shift0
            logger.remove(sink)
            state["node"], state["arm"] = None, None
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines
                    if "low-res first stage" in x), None)  # fmt: skip
        schedule = getattr(pipeline, "_sol_schedule", None)
        anchors = ("first", "last")[: len(c["files"])]
        try:
            step_cache_default = policy.step_cache_default(asked, pm.video_latent_num_frames(c["frames"]), weights,
                                                           keyframe_anchors=anchors)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            step_cache_default = "unread: " + repr(e)[:120]
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": c["kind"], "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "arm": c["arm"], "request_env": env,
            "sampler": "res_multistep (serving's wrapper over the Euler loop)" if c["res"] else env.get("MINIMAX_H3_SAMPLER", "euler (no sampler key)"),
            "res_multistep_steps": res["steps"], "res_multistep_lines": list(res["lines"]),
            "video_shift": float(c["shift"] or shift0), "audio_shift": float(pipeline.audio_shift), "ran_forwards": ran_forwards,
            "timed": bool(ran) and c["group"] in groups, "refine_forwards": ran_forwards - forwards,
            "pdd_refine_node": c["node"], "first_clip_of_process": not ran,
            "upscale_log": [x for x in lines if "upscale" in x or "refine" in x][:6],
            "size": [c["width"], c["height"]], "shape": c["shape"], "group": c["group"], "two_passes": two, "frames": c["frames"], "pictures": c["files"], "picture_notes": notes,
            "arm_renders_before_in_process": warmed.get(c["warm"], 0),
            "prompt_encode": "reused" if any("prompt encode reused" in x for x in lines) else "paid",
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
        learned = env.get("MINIMAX_H3_LOWRES_UPSCALE") != "learned" or any("learned latent upscale" in x for x in lines)
        if two and (
            not low or int(low.group(1)) != forwards or not learned or not any("refine pass" in x for x in lines)
        ):
            warnings.append("the log does not show the low-res stage, the learned upscale and the refine pass")
        if not two and low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if len(req.get("noise_sha256", [])) != c["draws"]:
            warnings.append(f"{len(req.get('noise_sha256', []))} noise draws")
        got = req.get("prompt", [])
        text = env.get(policy.PROMPT_KEYFRAMES_ENV) == "0" or not c["files"]  # text alone, or a job with no picture
        want = ("t2va", 0) if text else ("fl2va", len(c["files"]))
        if len(got) != 1 or (got[0]["ran"], got[0]["pictures_in_prompt"]) != want:
            warnings.append(f"the prompt encode is not the arm's: {got}")
        lcm = env.get("MINIMAX_H3_SAMPLER") == "lcm"
        if lcm and len(req.get("lcm_steps", [])) < ran_forwards - 2:
            warnings.append(f"{len(req.get('lcm_steps', []))} LCM steps recorded")
        if lcm != any("sampler: lcm" in x for x in lines):
            warnings.append("the log's sampler line does not match the arm")
        # res_multistep rewrites steps 2..7 of 8 for video and for audio: 12 calls; none on any other arm
        if res["lines"] or res["steps"] != (2 * (ran_forwards - 2) if c["res"] else 0):
            warnings.append(f"res_multistep: {res['steps']} steps, lines {res['lines']}")
        sig = tuple(req.get("video_sigmas", ()))
        other = [k for k, v in sigmas_at.items() if v == sig and k != rec["video_shift"]]
        if other or sigmas_at.setdefault(rec["video_shift"], sig) != sig:
            warnings.append(f"the video sigmas at shift {rec['video_shift']} are not that shift's own: {sig}")
        if ran_forwards > forwards and not any("refine pass" in x for x in lines):
            warnings.append("no refine pass line in the log")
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
                np.save(ROOT / f"{name}.latent.npy", rows.float().numpy())  # task 1513: the final rows, float32, for the CPU decode
            except Exception as e:  # noqa: BLE001
                rec["latent_sha256"] = "unread: " + repr(e)[:120]
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps(kept, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(
            f"T1513 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}"
        )

    skipped = []

    groups = set()

    def need_of(c):  # a process's first clip and a case's first clip of each kind (one pass, two passes) cost more
        small = c["forwards"] if c["two"] else 0
        cold = 0.0 if ran or errors else 45.0 + 70.0  # the process's first clip: two sizes, traces, the upscaler
        return (
            10.0
            + (c["ran"] - small) * 1.8
            + small * 0.9
            + cold
            + (0.0 if c["group"] in groups else 40.0)
            + (4.0 if c["res"] else 0.0)
        )

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists() or (ROOT / f"{name}.error").exists():
                continue
            if c["warm"] in failed_arms:
                skipped.append(f"{name}: arm {c['arm']} failed on an earlier clip of this job")
                (ROOT / f"{name}.error").write_text(skipped[-1] + "\n")
                continue
            if out_of_time(name, need_of(c)):
                break
            try:
                render(c)
                ran.append(name)
                warmed[c["warm"]] = warmed.get(c["warm"], 0) + 1
                groups.add(c["group"])
            except Exception as e:  # noqa: BLE001  the next arm still runs: a refused arm is an answer
                errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1513 clip {name} failed: {type(e).__name__}: {e}")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                failed_arms.add(c["warm"])
                if len(errors) >= 3:
                    break
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pipeline._refine_schedulers, pipeline._denoise_refine = refine0, denoise_refine0
        pm.lowres_noise_rows, pm.lowres_handoff_rows, pm.MiniMaxH3Scheduler.lcm_step = low_noise0, handoff0, lcm0
        pipeline._encode_keyframes, pipeline._encode_request_prompt = encode_keyframes0, prompt0
        h3_sampler.step = res_step0
    # task 1513 (arm O only): the authors' final latent of seed 44 through OUR device decode (the decoder swap, direction 2).
    # Same decode call and tile overlap as the seed-44 clip just rendered; saved as raw yuv420p like a clip.
    if ARM == "O" and not stopped and (ROOT / f"{LABEL}-ex4-4-E-s44.json").exists() and time.time() < DEADLINE - 15:
        try:
            from models.tt_dit.pipelines.minimax_h3.packing import patchify_video_latents

            ref = torch.from_numpy(np.load(os.environ["T1513_REFLAT"])).float()
            assert tuple(ref.shape) == (1, 24, 32, 48, 84), ref.shape
            rows_ref = patchify_video_latents(ref, tuple(pipeline.patch_size))
            t_dec = time.time()
            vid = pipeline._decode_video(pipeline._vae, rows_ref, 32, 48, 84, 0)
            fr = vid.numpy() if hasattr(vid, "numpy") else np.asarray(vid)
            fr.tofile(ROOT / "reflat-decoded-ours.yuv")
            _append("setup.jsonl", {"kind": "ref latent through our decode", "shape": list(fr.shape), "seconds": round(time.time() - t_dec, 2),
                                    "crc32": _crc(fr), "rows_sha256": hashlib.sha256(rows_ref.float().numpy().tobytes()).hexdigest()[:16]})
        except Exception as e:  # noqa: BLE001
            _append("setup.jsonl", {"kind": "ref latent through our decode", "error": f"{type(e).__name__}: {e}"[:400]})
    # an optional clip the clock cut is not worth one more job: only the plan's clips count
    missing = [
        c["name"]
        for c, needed in clips
        if needed and not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"{c['name']}.error").exists()
    ]
    _append(
        "setup.jsonl",
        {"kind": "end", "ran": ran, "errors": errors, "skipped": skipped, "stopped": stopped, "missing": missing},
    )
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1513 end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
