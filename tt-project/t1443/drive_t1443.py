# READY1443
"""Task #1443 (order o569, message ids 3552 and 3556): old Eros (file q7a) with the card's two-pass recipe on the
device (label P, arms 2pL, 2pE, 2pEh below) beside one pass as served (arm srv). This driver is task 1424's
(drive_t1424.py) with the names changed, label P and those three arms added; the text below is task 1424's.
Task 1424: old Eros (file q7a) start-picture clips at 4 s (107 frames) 1344x768 from
case ex4's start picture, called as serving's start-picture job calls the pipeline (text, image=, num_inference_steps
= 5, MINIMAX_H3_PROMPT_KEYFRAMES=1 per request), one pass of 4 Euler forwards. A plan token is ex4-<4|10>-srv-s<seed> (10: the 10 s start-picture clip, 249 frames or what the tree gives).
Labels (run1443.sh sets the load switches; the part before a "-" names them, the rest names the tree):
  S     as served: the tree's pruned-file matmul defaults
  P     task 1443: S plus MINIMAX_H3_LOWRES_UPSCALER at load (the learned latent upscaler of the two-pass recipe)
  O     every matmul speed default of ours off: SDPA, QKV and FF-up matmuls hifi4, AGMM accurate, VAE decoder HiFi4
  sdpa, qkv, ffup, agmm, vaed   S with that one default off
The rest of this text is that of the driver this one copies (task 1388's, itself a copy of task 1357's and 1332's).

One model load per job, then the plan's clips: 10 s (243 frames) at 1344x768 from case ex4's first and last picture,
called as serving's stream job calls the pipeline (text, image=, last_image=, num_inference_steps = forwards + 1).
Labels (run1332.sh sets the load switches):
  v1t   the low-step ErosMax file with serving's four matmul settings (BASE_MATMUL_ENV), H3_SOL_ATTN=0, and the
        upscaler of the two-pass recipe built at load (used by arm 2p4 only)
  v1tm  the same file with the tree's own matmul defaults (none of serving's four settings)
  q7r   label R: serving's reference-picture job (h3-10eros-r2v): file q7r on the ref2va build, the picture
        through serving's own cut-out step, the prompt in the form of serving's tools/ltx_cases.py h3_prompt
  q7a   old Eros (PDD heads) as served: MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0, the tree's pruned-file defaults
  q7ah  old Eros with the pruned-file speed defaults off (the four matmul settings at their high-fidelity values)
  q7am  the q7al test on the landed head 71afe9c2c8b1 (ltx-rt c66a4ba22f62 plus the two commits as rebased)
  q7al  q7a on the landing head, where the plain 3-forward request (arm h3t) steps nodes 0 8 24 32 and decodes at
        32 px tile overlap by the tree's own tables
A plan token is ex4fl-10-<arm>-s<seed>. Arms (request switches are set per clip and removed after it):
  sv    4 Euler forwards, one pass: as served for streams (no sampler key; MINIMAX_H3_LOWRES_STEPS=0 for v1t)
  lcm4  4 forwards with MINIMAX_H3_SAMPLER=lcm
  e8    8 Euler forwards, one pass
  c8    8 forwards with MINIMAX_H3_SAMPLER=lcm (the card: LCM/simple, 8 steps)
  r347  sv plus one full-size refine forward: MINIMAX_H3_REFINE_STEPS=1, MINIMAX_H3_REFINE_DENOISE=0.1
  r533  the same with MINIMAX_H3_REFINE_DENOISE=0.2
  r3    sv plus the card's second pass at full size: MINIMAX_H3_REFINE_STEPS=3 (denoise 0.3)
  2p4   the two-pass recipe with 4 small forwards: MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_STEPS=4,
        MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned, MINIMAX_H3_REFINE_STEPS=3
  p30, p31, p28  old Eros only: sv plus one refine forward from node 30, 31 or 28 of the file's PDD grid to clean.
        The tree has no refine pass for PDD files, so this driver supplies the two schedules and the head plan
        (hooks on _refine_schedulers and _denoise_refine); the tree's own _denoise_refine re-noises and steps.
  g31, g30  old Eros only (task 1332): 4 Euler forwards, one pass, on other nodes of the file's grid, so the last
        forward starts at low noise: nodes 0, 12, 24, 31, 32 (g31) and 0, 12, 24, 30, 32 (g30) against the served
        0, 8, 16, 24, 32 (a hook on _build_schedulers plans them with the tree's own pdd_plan)
  p3031 old Eros only (task 1332): sv plus two refine forwards, from node 30 then node 31, to clean
Arms run as blocks; the first clip of an arm in a process is its timing warm-up (kept and measured for quality,
marked untimed). Kept per clip: lossless yuv420p frames (<name>.yuv), the waveform, the record <name>.json.
A structure copy of task 1280's drive_t1280.py.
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
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline, MiniMaxH3Reference
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1443_ROOT"])
DEADLINE = float(os.environ["T1443_DEADLINE"])
LABEL = os.environ.get("T1443_LABEL", "v1t")
JOB = os.environ.get("T1443_JOB", "")
PLAN = [t for t in os.environ.get("T1443_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1443_OPT", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1443_LOAD_KEYS", "").split())
DEFAULT_KEYS = tuple(os.environ.get("T1443_DEFAULT_KEYS", "").split())  # left at the tree's default by this label
KIND = LABEL.split("-")[0]
WANT = {"S": (), "O": ("ff1", "qkv", "sdpa"), "sdpa": ("sdpa",), "qkv": ("qkv",), "ffup": ("ff1",), "agmm": (), "vaed": (), "R": (), "sdpa2": (), "P": ()}[KIND]
HIFI2 = ("sdpa",) if KIND == "sdpa2" else ()  # arm sdpa2: the SDPA matmul alone at HiFi2
REF = KIND == "R"  # serving's reference-picture job (h3-10eros-r2v): file q7r, task ref2va, no PDD heads
MODEL = "q7r" if REF else "q7a"
PDD = MODEL == "q7a"
assert (os.environ.get("H3_TASK") == "ref2va") == REF, "H3_TASK is not the label's"


def _cond(c):  # the noise of a request's condition rows (reference pictures); None when it draws none
    try:
        if c is None:
            return None
        parts = c if isinstance(c, (list, tuple)) else [c]
        return hashlib.sha256(b"".join(p.float().numpy().tobytes() for p in parts)).hexdigest()[:16]
    except Exception as e:  # a record only
        return f"unread: {type(e).__name__}"


if REF:  # serving's picture step, prompt form and ladder, from T1443_SERVER (a read-only copy of its github/main)
    from ltx_server import h3 as srv_h3

    SERVER = Path(os.environ["T1443_SERVER"])
    LOCKLINE = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    assert LOCKLINE in (SERVER / "tools/ltx_cases.py").read_text(), "serving's reference prompt line changed"
    _worker = (SERVER / "ltx_server/worker.py").read_text()
    assert "H3_BUCKET_STEP = 2048" in _worker and "H3_DENSE_TOP = 131072" in _worker, "serving's ladder constants changed"

    def h3_prompt(text, cap=4000):  # tools/ltx_cases.py h3_prompt of that copy
        body = re.sub(r"\s+", " ", text.replace("**", "")).strip()
        t = f"{LOCKLINE} {body}"
        if len(t) > cap:
            t = re.sub(r"(Top|Bottom|Middle|Center) Row (Left|Right|Center|Middle) ?", "", t)
        return t[:cap]

    def dense_ladder(pipeline):  # ltx_server/worker.py h3_dense_ladder of that copy, with H3_BUCKET_STEP unset
        ladder, sp, step = getattr(pipeline, "bucket_ladder", None), getattr(pipeline, "sp_factor", None), 2048
        if (not ladder or not isinstance(sp, int) or getattr(pipeline, "trace_denoise", False)
                or not getattr(pipeline, "bucket_denoise", False) or getattr(pipeline, "dynamic_length", False)
                or step % (sp * 32)):  # fmt: skip
            return False
        top = min(131072, ladder[-1])
        extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
        if extra:
            pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
        return True
REFINE = 3
OLD_EROS_2P = {"MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_LOWRES_UPSCALE": "learned", "MINIMAX_H3_REFINE_STEPS": "1",
               "MINIMAX_H3_REFINE_DENOISE": "0.1"}  # fmt: skip
OLD_EROS_LOW = {"MINIMAX_H3_LOWRES_STEPS": "3", "MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_LOWRES_UPSCALE": "learned"}  # fmt: skip
TWO_PASS = {"MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "4", "MINIMAX_H3_LOWRES_SCALE": "2/3",
            "MINIMAX_H3_LOWRES_UPSCALE": "learned", "MINIMAX_H3_REFINE_STEPS": str(REFINE)}  # fmt: skip
CARD_2P = {"MINIMAX_H3_PROMPT_KEYFRAMES": "1", "MINIMAX_H3_LOWRES_STEPS": "8", "MINIMAX_H3_LOWRES_SCALE": "2/3",
           "MINIMAX_H3_LOWRES_UPSCALE": "learned", "MINIMAX_H3_REFINE_STEPS": str(REFINE)}  # fmt: skip
CARD_NODES = ([23, 28, 31, 32], [24, 28, 31, 32])  # the refine pass's nodes on the file's grid (0.813 lies between 23 and 24)
# arm: (forwards asked, request switches, forwards that run, noise draws, PDD node or nodes the refine forwards start from)
ARMS = {
    # as serving's start-picture job on old Eros: 4 Euler forwards, one pass, the prompt with the picture
    "srv": (4, {"MINIMAX_H3_PROMPT_KEYFRAMES": "1"}, 4, 1, None),
    "ref": (4, {"MINIMAX_H3_PROMPT_KEYFRAMES": "1"}, 4, 1, None),  # label R: serving's reference-picture request
    "sv": (4, {}, 4, 1, None),
    "lcm4": (4, {"MINIMAX_H3_SAMPLER": "lcm"}, 4, 1, None),
    "e8": (8, {}, 8, 1, None),
    "c8": (8, {"MINIMAX_H3_SAMPLER": "lcm"}, 8, 1, None),
    "r347": (4, {"MINIMAX_H3_REFINE_STEPS": "1", "MINIMAX_H3_REFINE_DENOISE": "0.1"}, 5, 2, None),
    "r533": (4, {"MINIMAX_H3_REFINE_STEPS": "1", "MINIMAX_H3_REFINE_DENOISE": "0.2"}, 5, 2, None),
    "r3": (4, {"MINIMAX_H3_REFINE_STEPS": str(REFINE)}, 4 + REFINE, 2, None),
    "2p4": (4, TWO_PASS, 4 + REFINE, 2, None),
    "p30": (4, {}, 5, 2, 30),
    "p31": (4, {}, 5, 2, 31),
    "p28": (4, {}, 5, 2, 28),
    # task 1332 (coordinator, 06:35 PST 12-05): 4 Euler forwards on another node list of the file's grid (MAIN), and
    # two refine forwards (nodes 30, 31: sigma 0.444 then 0.279) after the served 4
    "g31": (4, {}, 4, 1, None),
    "g30": (4, {}, 4, 1, None),
    # task 1443: the two grids of the same cost that keep served's opening steps and take the last step from node 31
    "g16": (4, {}, 4, 1, None),
    "g24": (4, {}, 4, 1, None),
    "p3031": (4, {}, 6, 2, (30, 31)),
    # task 1443: the two-pass recipe on old Eros with the tree's own refine pass (every forward of the request small
    # at 2/3, the learned upscale, one full-size forward from the file's node nearest the refine level: node 31,
    # sigma 0.279, at denoise 0.1), and served's one pass with the prompt as text alone
    "a31": (3, {**OLD_EROS_2P, "MINIMAX_H3_LOWRES_STEPS": "3"}, 4, 2, None),
    "b41": (4, {**OLD_EROS_2P, "MINIMAX_H3_LOWRES_STEPS": "4"}, 5, 2, None),
    "tx": (4, {"MINIMAX_H3_PROMPT_KEYFRAMES": "0"}, 4, 1, None),
    # the coordinator's arms of 21:55 PST 12-05. a31t: a31 with the prompt as text alone. f24: served's 4-forward
    # request with a low-res first stage of 3 and no refine pass: 3 small forwards on the file's nodes 0, 8, 16 (the
    # third fuses to clean), the learned upscale, re-noise to node 24 (sigma 0.799) with the request's own
    # full-size noise, one full-size forward 24 -> 32. f24t: f24 with the prompt as text alone.
    "a31t": (3, {**OLD_EROS_2P, "MINIMAX_H3_LOWRES_STEPS": "3", "MINIMAX_H3_PROMPT_KEYFRAMES": "0"}, 4, 2, None),
    "f24": (4, OLD_EROS_LOW, 4, 1, None),
    "f24t": (4, {**OLD_EROS_LOW, "MINIMAX_H3_PROMPT_KEYFRAMES": "0"}, 4, 1, None),
    # the coordinator's cut arm of 23:00 PST 12-05: old Eros one pass at 3 full-size forwards (no switch: the request
    # asks 3 forwards). svr: served, rendered again in the cut's own job for its seconds. h3t: the tree's own plan
    # for 3 forwards (nodes 0 10 21 32). h3a, h3b: 3 forwards on other nodes of the file's grid (MAIN).
    "svr": (4, {}, 4, 1, None),
    "h3t": (3, {}, 3, 1, None),
    "h3a": (3, {}, 3, 1, None),
    "h3b": (3, {}, 3, 1, None),
    # the coordinator's order of 01:06 PST 12-06 (the 10-seed job of h3t; RULE-2P.txt's block of 01:20 PST 12-06).
    # h3c: 3 forwards on nodes 0 8 24 32 (served's first and last step). h3o: h3t with the 32 px decode tile overlap
    # served old Eros has (the tree reads the key at every job). h3tt: h3t with the prompt as text alone.
    "h3c": (3, {}, 3, 1, None),
    "h3o": (3, {"H3_VAE_TILE_OVERLAP": "32"}, 3, 1, None),
    # h3c with the 32 px decode tile overlap (coordinator's word of 03:20 PST 12-06, RULE-H3C10.txt): the seam row
    "h3co": (3, {"H3_VAE_TILE_OVERLAP": "32"}, 3, 1, None),
    "h3tt": (3, {"MINIMAX_H3_PROMPT_KEYFRAMES": "0"}, 3, 1, None),
    # task 1443 (label P: old Eros as served plus the upscaler at load): the card's two-pass recipe in the form
    # ErosMax is served with: the request asks 8 forwards, all 8 run small at 2/3 (896x512), the learned upscale,
    # then the tree's own refine pass of 3 full-size forwards at denoise 0.3 (the file's nodes nearest sigma 0.813,
    # 0.618, 0.347). 2pL: with MINIMAX_H3_SAMPLER=lcm as ErosMax is served (the tree refuses LCM on a file with PDD
    # heads: the clip records that). 2pE: the Euler step. 2pEh: 2pE with MINIMAX_H3_FIRST_LATENT_HOLD=1.
    "2pL": (8, {**CARD_2P, "MINIMAX_H3_SAMPLER": "lcm"}, 8 + REFINE, 2, None),
    "2pE": (8, {**CARD_2P, "MINIMAX_H3_SAMPLER": "euler"}, 8 + REFINE, 2, None),
    "2pEh": (8, {**CARD_2P, "MINIMAX_H3_SAMPLER": "euler", "MINIMAX_H3_FIRST_LATENT_HOLD": "1"}, 8 + REFINE, 2, None),
}
TWO = {"2p4": ("v1t", "v1tb"), "a31": ("q7a",), "b41": ("q7a",), "a31t": ("q7a",), "2pL": ("P",), "2pE": ("P",), "2pEh": ("P",)}  # two-pass arms and the labels that load the upscaler
LOW = {"f24": ("q7a",), "f24t": ("q7a",)}  # arms with a low-res first stage and no refine pass (the upscaler is loaded)
OLD_EROS_ENV = ("srv", "a31", "b41", "tx", "a31t", "f24", "f24t", "h3o", "h3tt", "h3co", "2pL", "2pE", "2pEh")  # the old-Eros arms that set request switches
# main-pass nodes of the file's 32-interval grid for the re-grid arms (served: 0, 8, 16, 24, 32)
MAIN = {"g31": [0, 12, 24, 31, 32], "g30": [0, 12, 24, 30, 32], "g16": [0, 8, 16, 31, 32], "g24": [0, 8, 24, 31, 32],
        "h3a": [0, 12, 24, 32], "h3b": [0, 14, 28, 32], "h3c": [0, 8, 24, 32], "h3co": [0, 8, 24, 32]}  # fmt: skip
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
# MINIMAX_H3_LOWRES_STEPS is a load switch of the old-Eros modes (serving sets it to 0 at load) and a request one for v1t
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_REFINE_STEPS",
                "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_PROMPT_KEYFRAMES", "H3_VAE_TILE_OVERLAP", "MINIMAX_H3_FIRST_LATENT_HOLD") + (() if PDD or REF else ("MINIMAX_H3_LOWRES_STEPS",))  # fmt: skip
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1443", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale", "text-only")  # fmt: skip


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
        ("ff1_pins_text", lambda: repr(b._ff1_pins)[:400]),
        ("agmm_mode_env", lambda: os.environ.get("MINIMAX_H3_AGMM_MODE", "unset: the tree's default")),
        ("vae_decoder_fidelity_env", lambda: os.environ.get("H3_VAE_DECODER_MM_FIDELITY", "unset: the tree's default")),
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
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def clip_of(token):
    m = re.fullmatch(r"(ex4)-(4|10)-(%s)-s(\d+)" % "|".join(ARMS), token)
    assert m, f"bad plan token {token}"
    case, dur, arm, seed = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    forwards, env, ran, draws, node = ARMS[arm]
    assert (node is not None or arm in MAIN) <= PDD, f"{token}: a PDD-grid arm is for the old-Eros labels"
    assert not PDD or not env or arm in OLD_EROS_ENV, f"{token}: not an arm for a PDD file"
    assert (arm in OLD_EROS_ENV) <= PDD, f"{token}: an old-Eros arm"
    assert (arm == "ref") == REF, f"{token}: the reference-picture arm goes with label R alone"
    assert arm not in TWO or LABEL in TWO[arm], f"{token}: the two-pass arm runs under {TWO.get(arm)} (the upscaler is a load switch)"
    assert arm not in LOW or LABEL in LOW[arm], f"{token}: the low-res arm runs under {LOW.get(arm)} (the upscaler is a load switch)"
    fr = os.environ["T1443_FRAMES"]
    assert policy.get_num_frames(4) == 107, policy.get_num_frames(4)  # serving's frame count for 4 s
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "dur": dur, "kind": "reference picture" if REF else "start picture",
            "frames": policy.get_num_frames(dur), "forwards": forwards, "env": dict(env), "ran": ran, "draws": draws,
            "node": node, "main": MAIN.get(arm), "arm": arm, "seed": seed,
            "files": {"references": f"{fr}/{case}-ref-source.jpg"} if REF else {"image": f"{fr}/{case}-first.png"}}  # fmt: skip


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1443(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1443_CASES"]))
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "no plan"
    for c, _ in clips:
        for k, f in c["files"].items():
            assert f and Path(f).exists(), f"{c['name']}: no picture for {k}"
            with Image.open(f) as im:
                assert k == "references" or im.size == (WIDTH, HEIGHT), (f, im.size)
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    for k in DEFAULT_KEYS:
        assert k not in os.environ, f"{k} is set, and this label leaves it at the tree's default"
    assert os.environ.get("H3_SOL_ATTN") == "0", "serving loads these modes with H3_SOL_ATTN=0"
    two_pass = any(c["arm"] in TWO or c["arm"] in LOW for c, _ in clips)
    if two_pass:
        assert Path(os.environ["MINIMAX_H3_LOWRES_UPSCALER"]).exists(), "no upscaler file"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1443_", "TT_DIT_"))}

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
            raise RuntimeError(f"T1443 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1443 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer_ref" if REF else "transformer", "text_encoder", "vae", "audio_vae"),
        task="ref2va" if REF else "t2va", vae_output_type="yuv420", warmup=False, **({} if REF else {"bucket_ladder": LADDER}))  # fmt: skip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    dense = dense_ladder(pipeline) if REF else None  # serving adds its rungs after the build (worker.h3_dense_ladder)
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
        "kind": "load", "load_s": load_s, "weights": weights, "task": "ref2va" if REF else "t2va",
        "ladder": _try(lambda: {"rungs": len(pipeline.bucket_ladder), "top": pipeline.bucket_ladder[-1], "served_dense": dense}),
        "commit": os.environ.get("T1443_COMMIT"),
        "transformer_file": str(getattr(pipeline, "transformer_file", None)), "transformer_cache": cached or None,
        "dit_weight_mode": _try(pipeline._dit_weight_mode), "trace_denoise": _try(lambda: pipeline.trace_denoise),
        "switches": switches, "load_keys": list(LOAD_KEYS), "default_keys": list(DEFAULT_KEYS),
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
    if PDD:
        assert pipeline._pdd is not None, "the old-Eros file loaded without its PDD heads"
        assert weights == policy.EROS_MAX_BETA7_FIX1, weights
        applied = _applied(pipeline)
        want = {f"{k}_fidelity": ("HiFi4" if k in WANT else "HiFi2" if k in HIFI2 else "LoFi") for k in ("ff1", "qkv", "sdpa")}
        wrong = {k: applied.get(k) for k, v in want.items() if v.lower() not in str(applied.get(k)).lower()}
        _append("setup.jsonl", {"kind": "matmul check", "want": want, "applied": applied, "wrong": wrong})
        assert not wrong, f"T1443 label {LABEL}: the first block's matmul settings are not the label's: {wrong}"
    elif REF:
        assert getattr(pipeline, "_pdd", None) is None, "the reference-picture file loaded with PDD heads"
        assert str(weights).startswith("19bad2c0599b"), weights
        _append("setup.jsonl", {"kind": "matmul check", "want": "the tree's defaults for a pruned file", "applied": _try(lambda: _applied(pipeline))})  # fmt: skip
    else:
        assert weights == policy.EROS_MAX_V1_TURBO, weights

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    refine0, denoise_refine0 = pipeline._refine_schedulers, pipeline._denoise_refine
    state = {"node": None, "main": None}

    def tail(node, grid):  # the refine pass's nodes: one forward from a node, or one from each node of a tuple
        return [*node, grid] if isinstance(node, tuple) else [node, grid]

    def refine():
        node = state["node"]
        if node is None:
            got = refine0()
        else:  # the tree has no refine pass for a PDD file: one forward from this node of the file's grid to clean
            contract = pipeline._pdd["contract"]
            grid = int(contract["pdd_steps"])
            got = (pm.MiniMaxH3Scheduler(shift=pipeline.video_shift), pm.MiniMaxH3Scheduler(shift=pipeline.audio_shift))
            for modality, sched in zip(("video", "audio"), got):
                nodes, _ = comfy_h3.pdd_plan(contract, tail(node, grid), pipeline._pdd["shifts"][modality])
                sched.set_timesteps(sigmas=nodes.to(torch.float32))
        if got is not None:
            req["refine_video_sigmas"] = [round(float(x), 5) for x in got[0].sigmas]
            req["refine_audio_sigmas"] = [round(float(x), 5) for x in got[1].sigmas]
        return got

    def denoise_refine(*args, **kw):
        node = state["node"]
        if node is not None:  # the fused head of grid intervals [node, grid) for the one refine forward
            grid = int(pipeline._pdd["contract"]["pdd_steps"])
            nodes = tail(node, grid)
            pipeline._pdd_active = ({"video": nodes, "audio": list(nodes)}, pipeline._pdd_active[1])
            req["refine_pdd_nodes"] = nodes
        try:
            return denoise_refine0(*args, **kw)
        finally:  # the nodes the pass stepped through: the driver's own, or the tree's for a file with PDD heads
            if PDD and pipeline._pdd_active is not None:
                req["refine_pdd_nodes_ran"] = {m: [int(x) for x in v] for m, v in pipeline._pdd_active[0].items()}

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        main = state["main"]
        if main is not None:  # the same count of Euler forwards on other nodes of the file's grid, as build0 plans them
            contract = pipeline._pdd["contract"]
            assert len(main) == num_inference_steps and main[0] == 0 and main[-1] == int(contract["pdd_steps"]), main
            assert all(a < b for a, b in zip(main, main[1:])), main
            weights = {}
            for modality, sched in (("video", scheduler), ("audio", audio_scheduler)):
                nodes, weights[modality] = comfy_h3.pdd_plan(contract, main, pipeline._pdd["shifts"][modality])
                sched.set_timesteps(sigmas=nodes.to(torch.float32))
            pipeline._pdd_active = ({"video": list(main), "audio": list(main)}, weights)
            req["main_pdd_nodes"] = list(main)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({
            "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
            "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16], "cond": _cond(out[0])})  # fmt: skip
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
    stopped, errors, ran, warmed, failed_arms = [], [], [], {}, set()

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
                        "why": "case ex4's %s.jpg of the chat's mode_matrix_inputs, fitted to 1344x768" % k.replace("_image", "").replace("image", "first")}  # fmt: skip
            keys[k] = Image.open(f).convert("RGB")
        if REF:  # serving's worker: a picture framed like the output has its subject cut onto a plain backdrop
            source = keys["references"]
            served = srv_h3.sheet_reference(source, WIDTH, HEIGHT)
            served.save(ROOT / f"{name}.ref.png")
            notes["references"].update(
                why="case ex4's first.jpg as uploaded; the model gets serving's h3.sheet_reference(picture, 1344, 768) of it",
                source_size=list(source.size), served_size=list(served.size),
                served_rgb_sha256=hashlib.sha256(served.convert("RGB").tobytes()).hexdigest()[:16],
                changed=served.size != source.size or served.convert("RGB").tobytes() != source.tobytes())  # fmt: skip
            keys = {"references": [MiniMaxH3Reference(image=served)]}
        env = {**({} if PDD or REF else {"MINIMAX_H3_LOWRES_STEPS": "0"}), **c["env"]}
        two, lowonly, ran_forwards = c["arm"] in TWO, c["arm"] in LOW, c["ran"]
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        state["node"], state["main"] = c["node"], c["main"]
        asked = forwards + 1
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        prompt = h3_prompt(cases[c["case"]]["video_prompt"]) if REF else cases[c["case"]]["video_prompt"]
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked, num_frames=c["frames"],
                           height=HEIGHT, width=WIDTH, **keys)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            state["node"] = state["main"] = None
            if PDD and pipeline._pdd_active is not None:  # the nodes of the request's last stage
                req["pdd_nodes_last_stage"] = {m: [int(x) for x in v] for m, v in pipeline._pdd_active[0].items()}
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
            if PDD or REF:  # serving's load value, back after an arm that set it for its clip
                os.environ["MINIMAX_H3_LOWRES_STEPS"] = "0"
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines
                    if "low-res first stage" in x), None)  # fmt: skip
        schedule = getattr(pipeline, "_sol_schedule", None)
        anchors = ("first", "last")
        try:
            step_cache_default = policy.step_cache_default(asked, pm.video_latent_num_frames(c["frames"]), weights,
                                                           keyframe_anchors=anchors)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            step_cache_default = "unread: " + repr(e)[:120]
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": c["kind"], "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "arm": c["arm"], "request_env": env,
            "sampler": env.get("MINIMAX_H3_SAMPLER", "euler (no sampler key)"), "ran_forwards": ran_forwards,
            "timed": warmed.get(c["arm"], 0) > 0, "refine_forwards": ran_forwards - forwards,
            "pdd_refine_node": c["node"], "pdd_main_nodes": c["main"], "first_clip_of_process": not ran,
            "upscale_log": [x for x in lines if "upscale" in x or "refine" in x][:6],
            "size": [WIDTH, HEIGHT], "frames": c["frames"], "pictures": c["files"], "picture_notes": notes,
            "arm_renders_before_in_process": warmed.get(c["arm"], 0),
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
        if two and (not low or int(low.group(1)) != forwards or not any("learned latent upscale" in x for x in lines)
                    or not any("refine pass" in x for x in lines)):
            warnings.append("the log does not show the low-res stage, the learned upscale and the refine pass")
        if lowonly and (not low or (int(low.group(1)), int(low.group(2))) != (int(env["MINIMAX_H3_LOWRES_STEPS"]), forwards)
                        or not any("learned latent upscale" in x for x in lines) or any("refine pass" in x for x in lines)):
            warnings.append("the log does not show the low-res stage of the arm, the learned upscale and no refine pass")
        if lowonly and req.get("pdd_nodes_last_stage", {}).get("video") != [24, 32]:
            warnings.append(f"the full-size forward's nodes: {req.get('pdd_nodes_last_stage')}")
        if not two and not lowonly and low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if len(req.get("noise_sha256", [])) != c["draws"]:
            warnings.append(f"{len(req.get('noise_sha256', []))} noise draws")
        if (env.get("MINIMAX_H3_SAMPLER") == "lcm") != any("sampler: lcm" in x for x in lines):
            warnings.append("the log's sampler line does not match the arm")
        if (env.get("MINIMAX_H3_PROMPT_KEYFRAMES") == "0") != any("text-only prompt" in x for x in lines):
            warnings.append("the log's text-only prompt line does not match the arm")
        if two and PDD and c["arm"] in ("2pL", "2pE", "2pEh"):
            if req.get("refine_pdd_nodes_ran", {}).get("video") not in CARD_NODES:
                warnings.append(f"the refine pass's nodes: {req.get('refine_pdd_nodes_ran')}")
        elif two and PDD and req.get("refine_pdd_nodes_ran", {}).get("video") != [31, 32]:
            warnings.append(f"the refine forward's nodes: {req.get('refine_pdd_nodes_ran')}")
        if ran_forwards > forwards and not any("refine pass" in x for x in lines):
            warnings.append("no refine pass line in the log")
        if c["main"] is not None and req.get("main_pdd_nodes") != c["main"]:
            warnings.append("the re-grid arm's nodes were not planned")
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
        logger.info(f"T1443 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}")

    skipped = []

    def need_of(c):  # warm forwards about 2 s each; a process's first clip, an arm's first clip and new shapes cost more
        cold = (0.0 if ran or errors else 45.0) + (0.0 if warmed.get(c["arm"]) else 12.0)
        if c["arm"] in (*TWO, *LOW) and not any(warmed.get(a) for a in (*TWO, *LOW)):
            cold += 70.0  # the small shape's programs and traces, the upscaler's, the refine forward's
        if KIND not in ("S", "P") and not ran:
            cold += 60.0  # matmul programs this build's cache may not hold
        if REF and not ran:
            cold += 90.0  # the ref2va shape's programs and traces, unread on this build
        return 16.0 + c["ran"] * 2.5 + cold

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists() or (ROOT / f"{name}.error").exists():
                continue
            if c["arm"] in failed_arms:
                skipped.append(f"{name}: arm {c['arm']} failed on an earlier clip of this job")
                (ROOT / f"{name}.error").write_text(skipped[-1] + "\n")
                continue
            if out_of_time(name, need_of(c)):
                break
            try:
                render(c)
                ran.append(name)
                warmed[c["arm"]] = warmed.get(c["arm"], 0) + 1
            except Exception as e:  # noqa: BLE001  the next arm still runs: a refused arm is an answer
                errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1443 clip {name} failed: {type(e).__name__}: {e}")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                failed_arms.add(c["arm"])
                if len(errors) >= 3:
                    break
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pipeline._refine_schedulers, pipeline._denoise_refine = refine0, denoise_refine0
    # an optional clip the clock cut is not worth one more job: only the plan's clips count
    missing = [c["name"] for c, needed in clips
               if needed and not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"{c['name']}.error").exists()]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "skipped": skipped, "stopped": stopped, "missing": missing})
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1443 end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
