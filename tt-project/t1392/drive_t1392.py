# Task #1392 part B: a copy of tt-project/t1386/drive_t1386.py with arm AU added (label au; see KIND below).
# READY1386
# Task 1372 adds to the copy below: the adapter labels v1nm025hf and v1nm025lx (the regular H3 folder built from the
# full ErosMax + Mystic 0.25 file, with HyperFlow or LightX2V merged at load by the Turbo pipeline), whose first job
# converts and writes the label's own cached weights (T1392_OWN_LEAF=1) and whose later jobs read them.
# Task #1372: a copy of task #1352's drive_t1352.py with the env names (T1392_*), the log tag (T1392) and the test
# (test_t1392) renamed. No logic change. Label v1t = the ErosMax file (policy EROS_MAX_V1_TURBO), label v1tm025 = Mystic 0.25.
# T1392_KEPT (read only, arm sl under v1tm025 alone) still points at task #1334's kept small-pass latents.
"""Task #1352 (Mystic 0.25 start picture: where the still-pixel flicker of two passes is made, and arms against the
soft first second; rules /home/smarton/fasth3/private/blur-mystic/RULE-MYSTIC.txt, RULE-MYSTIC-ADD-1.txt and
/home/smarton/fasth3/private/blur-mystic-1352/RULE-MYSTIC-ADD-3.txt). A copy of task 1334's driver (job 750), itself a
copy of task 1324's drive_t1324p.py, with the env names and the test renamed. Task 1334's 8 + 3 clips are the control
and are not rendered here. Added, all on the same start noise as the control (same seeds, same draws):
  ex4s-10-f8-sl-s<seed>      step A: ONE pass of 8 LCM forwards at 896x512 (arm sl of task 1317, the small pass's own
                             inputs); at the decode its rows are replaced by the rows task 1334 kept beside the
                             control clip (<control>.small.npy), so the frames are the decode of the control's own
                             small pass. The record (kept_small) says whether the fresh rows equal the kept ones.
  ex4s-10-f4-2p-s<seed>      4 small + 3 full, the served keys with MINIMAX_H3_LOWRES_STEPS=4.
  ex4s-10-f8d40-2p-s<seed>   8 + 3 with MINIMAX_H3_REFINE_DENOISE=0.4 (d<hundredths>; no d = unset, the tree's 0.3).
                             These clips also decode the hand-off latent (the upscaler's output U, the same for every
                             refine start) as <name>.u.yuv; that decode is outside the timed parts (u_decode_s).
  ex4s-10-f8d50-2p-s<seed>   the same at 0.5 (the tree's highest), ex4s-10-f8d25-2p-s<seed> at 0.25.
  ex4s-10-f8-2m-s<seed>      arm 2m: the small pass under the Euler step, the refine under LCM. No request key asks
                             for this: the clip starts with MINIMAX_H3_SAMPLER=euler and the hand-off hook sets it to
                             lcm (the tree reads the key at each denoise call). A test arm, not a serving recipe.
  ex4s-10-f8-2e-s<seed>      arm 2e: the Euler step in both passes (task 1271), which keys alone can ask for.
Warm-up clips (-w) are byte-equal to their timed twins (job 750), so only the two blocks that compile new shapes have
one; an arm's seconds are read from its clips after the first.
Task #1324, start-picture arms of the head-dip rate (rule /home/smarton/fasth3/private/head-dip-rate/RULE-RATE.txt).
This file is task 1317's driver (tt-project/t1317/drive_t1317.py, job 723) with its number replaced, so every line below
that says "task 1324" about arms 2e, 2b, 2q, se and sl was written for task 1317. Added here:
  arm lc   ONE pass of 8 LCM forwards at 1344x768 (arm eu with MINIMAX_H3_SAMPLER=lcm): the rule's F-L.
  arm me   ONE pass of 8 Euler forwards at 1120x640 (latent 40x70), through arm se's three hooks at that size: M-E.
  arm ml   arm me under the LCM step: M-L.
  The small arms' final rows (<name>.rows.npy) are not kept here.
Task 1317's text follows (its rule: /home/smarton/fasth3/private/head-dip/RULE-DIP.txt): where the head
dip of the 8+3 recipe enters. A copy of task 1280's driver with these arms added (ex4s-10-f8-<arm>-s<seed>):
  arm 2e   the rule's C: 8 small + learned upscaler + 3 full, Euler (as task 1280's 2e).
  arm 2b   the rule's A: arm 2e with MINIMAX_H3_LOWRES_UPSCALE=bicubic.          arm 2q: arm 2p (LCM) with bicubic.
  arm se   the rule's B: ONE pass of 8 Euler forwards at 896x512 (latent 32x56) from the small pass's own inputs:
           the request is height=512, width=896 with the 1344x768 start picture (the pipeline resizes it with the
           same call the two-pass path uses for its small picture); three hooks, for this arm only, give it what the
           two-pass request's small pass gets: (1) the canvas snap is skipped (896x512 is not a served size);
           (2) the start noise is drawn at FULL size (latent 48x84, the same draw as the two-pass clip, hash kept)
           and cut with the pipeline's own lowres_noise_rows, conditioning noise included; (3) the prompt is encoded
           with the full-size picture as its keyframe, as the two-pass request does. No low-res or refine key is set.
  arm sl   arm se with MINIMAX_H3_SAMPLER=lcm (the pipeline's own seeded LCM noise).
  U        the rule's U cannot be asked by keys (MINIMAX_H3_REFINE_STEPS=0 with 8 low-res forwards of 8: the tree
           renders one pass at full size instead). It is made inside the learned two-pass clips (2e, 2p): the
           hand-off's return value (the upscaler's output; the hand-off sigma is recorded and is 0, so no noise is
           added) is decoded once more after the clip's own decode and kept as <name>.u.yuv (untimed part: u_decode_s).
Kept for the equality check of arm se/sl against the small pass: <name>.small.npy (two-pass clips: the small pass's
final video rows, the hand-off's first argument) and <name>.rows.npy (small arms: the rows handed to the decode).

Task #1236 (user order, message id 2802): ErosMax one pass against the card's two-pass recipe, from the same seed.

One model load of the low-step ErosMax file (label v1t) or of the Mystic fuse (v1tm025), then the plan's clips, 10 s
at 1344x768 from the ex4 start picture. A plan token is ex4s-10-f<forwards>-<arm>-s<seed>[-w]:
  arm eu   one pass as serving renders the mode: MINIMAX_H3_SAMPLER=euler, <forwards> forwards at full size, and the
           per-request switch serving sets for the cell (sulphur ltx_server/h3.py at 53b0d6c93: H3_SOL_DENSE_JOB=1
           for the Mystic 8-forward start-picture clip, nothing for ErosMax).
  arm 2p   the card's two-pass recipe as one request, the settings of task 1106's driver (its L1344, task 1104's
           request): MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_STEPS=<forwards>, MINIMAX_H3_LOWRES_SCALE=2/3 (896x512,
           latent 32x56), MINIMAX_H3_LOWRES_UPSCALE=learned (the 2D conv upscaler named at load by
           MINIMAX_H3_LOWRES_UPSCALER), MINIMAX_H3_REFINE_STEPS=3 at the default denoise 0.3. <forwards> + 3 forwards.
  -w       the warm-up render of the arm (kept, marked untimed): every arm is rendered twice, as a block.
The upscaler is built at load, so the one-pass clips of a job run in a process that also holds it.
Kept per clip: lossless yuv420p frames (<name>.yuv), the waveform, the record <name>.json (start-noise sha256 of
every draw, sigmas, time per step, sections, decode profile, the upscaler and refine lines of the log).
A structure copy of task 1230's drive_t1230.py with task 1106's two-pass request.

Task #1280: a copy of task 1271's driver with the label v1te and the case ex2 (cases1280.json); nothing else differs.
Task #1271 (the head dip of frames 2-6, tt-project/t1271/RULE-DIP.txt (4)): arm 2e = arm 2p's two-pass keys with
MINIMAX_H3_SAMPLER=euler (the Euler step in both passes; the same start noise and refine noise), label v1td.

Task #1260 (follow-up of message id 2848 part B): a chain of first+last-frame clips per arm. Token tails:
  -w, -w2  warm-up renders of the arm (kept, marked untimed, dropped from the read);
  -c1..-c4 the chain: c1 starts from the case's first picture; cK (K > 1) starts from the last frame of the same
           arm's c(K-1), taken from that clip's lossless frames (<name>.yuv) just before the request and saved as
           <name>.start.png; every clip gets the case's last picture as its last picture.
The record names each picture, where it came from and why (picture_notes). A chain clip whose previous clip left no
frames is skipped with an .error file. A process that has not yet rendered an arm (a job after a preempt) renders
that arm's warm-up again (<base>-wr, untimed) before its first chain clip, so the times stay warm ones.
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
from loguru import logger
import torch
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1392_ROOT"])
DEADLINE = float(os.environ["T1392_DEADLINE"])
LABEL = os.environ.get("T1392_LABEL", "v1t")
JOB = os.environ.get("T1392_JOB", "")
PLAN = [t for t in os.environ.get("T1392_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1392_OPT", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1392_LOAD_KEYS", "").split())
REF = LABEL.endswith("ref")
MODEL = LABEL[:-3] if REF else LABEL
MODEL = {"v1tf": "v1t", "v1ts": "v1t", "v1tc": "v1t", "v1td": "v1t", "v1te": "v1t"}.get(MODEL, MODEL)  # the follow-up cells render the v1t file under their own label
FILES = {"v1t": "EROS_MAX_V1_TURBO", "v1tm025": "EROS_MAX_V1_TURBO_MYSTIC_025"}
ADAPTER = os.environ.get("T1392_ADAPTER", "")
ADAPTERS = {"hf": (12.0, 3.0, 8), "lx": (6.0, 3.0, 4), "au": (12.0, 3.0, 12)}  # video shift, audio shift, the forwards the adapter was made for
KIND = {"v1nm025hf": "hf", "v1nm025lx": "lx", "v1nm025l75": "lx", "au": "au"}.get(MODEL, "")
LX_STRENGTH = {"v1nm025l75": 0.75}.get(MODEL, 1.0)  # task 1393 part D: blx04 job 175's recipe with the LightX2V adapter at 0.75
# task 1392 part B, arm AU (the Mystic author's setup as a reference): bf16 base H3 + LightX2V v1.3 at 0.75 (the tree's
# Turbo pipeline) + Mystic V5 at 1.0 (mystic1392.py, added to the weights the Turbo pipeline read), shifts 12 / 3, 12 forwards
# in one pass; its 4-forward clips (AU4) run on LightX2V's own grid, video shift 6
AU_STRENGTH, AU4_VIDEO_SHIFT, MYSTIC_STATE = 0.75, 6.0, {"merged": 0}
OWN = os.environ.get("T1392_OWN_LEAF") == "1"  # a cache miss converts and writes this label's own cached weights
# serving's per-request H3_SOL_DENSE_JOB=1 cells (h3.py 875cd5289): (kind, forwards) -> over this many seconds (None: any)
SERVED_DENSE = {
    "v1t": {("text", 6): 6, ("text", 8): 6},
    "v1tm025": {("image", 8): None, ("image", 4): None,  # task 1352: 4 + 3 carries the served 8 + 3 request's key
                ("text", 8): 6, ("text", 4): 6},
    # task 1372: the full-file Mystic arms are sent dense, as the served Mystic start-picture request is
    "v1nm025hf": {("image", 8): None},
    "v1nm025lx": {("image", 4): None},
    "v1nm025l75": {("image", 4): None},
    "au": {("image", 12): None, ("image", 4): None},
}
ARMS = {"eu": "euler", "2p": "lcm", "2e": "euler",  # task 1271: 2e = the two-pass keys under the Euler step
        "2b": "euler", "2q": "lcm", "se": "euler", "sl": "lcm",  # task 1317: bicubic two-pass arms, one-pass small arms
        "lc": "lcm", "me": "euler", "ml": "lcm",  # task 1324: one pass at full size under LCM; one pass at 1120x640
        "2m": "euler"}  # task 1352: the small pass under the Euler step, the refine under LCM (the hand-off hook)
TWO = ("2p", "2e", "2b", "2q", "2m")
SMALL = ("se", "sl", "me", "ml")  # one pass at a small pass's size from the small pass's inputs (task 1324: me, ml)
UPSCALE = {"2b": "bicubic", "2q": "bicubic"}  # the other two-pass arms: learned
USHOT = ()  # task 1352: the hand-off latent (the rule's U) is decoded on the d40 clips only (clip_of's "ushot")
# task 1352, step A: the small-pass latents task 1334 kept beside its 8 + 3 clips (the control C), decoded at 896x512
KEPT = Path(os.environ.get("T1392_KEPT", "/home/smarton/fasth3/data/t1334/out/v1tm025"))
SMALL_SIZE, SMALL_LATENT, FULL_LATENT = (896, 512), (32, 56), (48, 84)  # (width, height); latent (height, width)
MID_SIZE, MID_LATENT = (1120, 640), (40, 70)  # task 1324, rule addition A1: the candidate size, 5/6 of the full size
SIZE_OF = {"se": (SMALL_SIZE, SMALL_LATENT), "sl": (SMALL_SIZE, SMALL_LATENT), "me": (MID_SIZE, MID_LATENT), "ml": (MID_SIZE, MID_LATENT)}  # fmt: skip
FAMILY = {**{a: "two" for a in TWO}, "se": "small", "sl": "small", "me": "mid", "ml": "mid", "lc": "eu"}  # arms that share compiled shapes
REFINE = 3
# task 1106's L1344 (task 1104's request): the card's recipe as one request; MINIMAX_H3_LOWRES_STEPS = the forwards
TWO_PASS = {"MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_REFINE_STEPS": str(REFINE), "MINIMAX_H3_LOWRES_UPSCALE": "learned"}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE",
                "MINIMAX_H3_REFINE_STEPS", "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE")
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1392", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale", "does not run",
        "one pass")  # fmt: skip


def served_env(c):
    env = {}
    if c["kind"] in ("first+last", "reference"):  # serving sets no per-request switch for an ErosMax stream clip or reference job
        return env
    cells, cell = SERVED_DENSE.get(MODEL, {}), (c["kind"], c["forwards"])
    if cell in cells and (cells[cell] is None or c["dur"] > cells[cell]):
        env["H3_SOL_DENSE_JOB"] = "1"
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


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def last_frame_rgb(path):
    """The last frame of a planar yuv420p dump (BT.601, limited range) as 8-bit RGB: task 1205's function."""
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


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def clip_of(token):
    # task 1249: f<small forwards>r<full forwards> names a split of the two-pass arm (r2 or r3; no r = the card's 3)
    # task 1260: -w2 a second warm-up, -c1..-c4 the clips of a chain
    m = re.fullmatch(r"(ex4|ex1|ex2)(s|fl)-10-f(3|4|6|8|12)(?:r(2|3|4))?(?:d(25|40|50))?-(eu|2p|2e|2b|2q|2m|se|sl|lc|me|ml)-s(\d+)(-w2?|-wr|-c[1-4]|-x)?", token)  # fmt: skip
    assert m, f"bad plan token {token}"
    case, shape, forwards, arm, seed = m.group(1), m.group(2), int(m.group(3)), m.group(6), int(m.group(7))
    # task 1352: d<hundredths> = the refine's start (MINIMAX_H3_REFINE_DENOISE); no d = unset, the tree's 0.3
    denoise = int(m.group(5)) if m.group(5) else None
    assert arm in TWO or denoise is None, f"{token}: a refine start goes with a two-pass arm only"
    kept = None
    if arm == "sl" and MODEL == "v1tm025" and (case, shape, forwards) == ("ex4", "s", 8):
        kept = KEPT / f"{LABEL}-{case}{shape}-10-f8-2p-s{seed}.small.npy"
    refine = int(m.group(4) or REFINE)
    assert arm in TWO or not m.group(4), f"{token}: a refine count goes with the two-pass arm only"
    fr = os.environ["T1392_FRAMES"]  # follow-up cells: the pictures of the token's case
    assert (shape == "r") == REF, f"{token}: a reference clip runs under a ...ref label only"
    files = {
        "s": {"image": f"{fr}/{case}-first.png"},
        "fl": {"image": f"{fr}/{case}-first.png", "last_image": f"{fr}/{case}-last.png"},
        "r": {"reference": os.environ.get("T1392_REFPIC")},
    }[shape]
    tail = m.group(8) or ""
    chain = int(tail[2:]) if tail.startswith("-c") else 0
    base = token[:len(token) - len(tail)]
    assert not chain or shape == "fl", f"{token}: a chain is of first+last-frame clips"
    prev = f"{LABEL}-{base}-c{chain - 1}" if chain > 1 else None
    if prev:  # made from the previous clip's lossless frames just before the request
        files["image"] = str(ROOT / f"{LABEL}-{token}.start.png")
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "shape": shape, "dur": 10,
            "kind": {"s": "image", "fl": "first+last", "r": "reference"}[shape], "frames": policy.get_num_frames(10),
            "forwards": forwards, "refine": refine, "arm": arm, "seed": seed, "files": files,
            "warmup": tail.startswith("-w"), "chain": chain, "base": base, "prev": prev, "denoise": denoise,
            "ushot": denoise == 40 and arm == "2p", "mixed": arm == "2m", "kept": kept}  # fmt: skip


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1392(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1392_CASES"]))
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert bool(ADAPTER) == bool(KIND) and (OWN or not KIND), (LABEL, ADAPTER, OWN)
    for k in ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert not KIND or k not in os.environ, f"{k} is set on an adapter label"
    for c, _ in clips:  # in a two-pass clip the adapter's forwards are the small pass's
        assert not KIND or c["forwards"] in ((12, 4) if KIND == "au" else (ADAPTERS[KIND][2],)), f"{c['token']}: {LABEL} runs {ADAPTERS[KIND][2]} forwards"
        assert KIND != "au" or (c["arm"] == "eu" and c["token"].endswith("-x")), f"{c['token']}: arm AU is one pass, text-only prompt"
    assert clips, "no plan"
    for c, _ in clips:
        for k, f in c["files"].items():
            if k == "image" and c["prev"]:
                continue  # a chain clip's start picture is made when its turn comes
            assert f and Path(f).exists(), f"{c['name']}: no picture for {k}"
            if k != "reference":
                with Image.open(f) as im:
                    assert im.size == (WIDTH, HEIGHT), (f, im.size)
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert os.environ.get("H3_SOL_ATTN") == "0", "serving loads these modes with H3_SOL_ATTN=0"
    assert Path(os.environ["MINIMAX_H3_LOWRES_UPSCALER"]).exists(), "no upscaler file"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1392_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            if OWN:  # an adapter label: its cached weights are ours to convert and write, once
                entry["cache"] = "written"
                _append("setup.jsonl", {"kind": "transformer cache miss: converting and writing our own leaf", **entry})
                t2 = time.time()
                state = get0()
                entry["read_s"] = round(time.time() - t2, 1)
                logger.info(f"T1392 transformer state read and converted in {entry['read_s']} s: {len(state)} tensors")
                return state
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1392 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"] = get
        if not OWN:
            kw["create_cache"] = False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1392 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    if REF:
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
            vae_output_type="yuv420", warmup=False)  # fmt: skip
        pipeline.trace_audio, pipeline._warming_audio_trace = False, True  # the ref2va worker decodes audio eagerly
    else:
        common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                      task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
        if KIND == "au":  # Mystic V5 on top of what the Turbo pipeline read (base + LightX2V): a class-level hook, before the build
            import importlib.util

            spec = importlib.util.spec_from_file_location("mystic1392", os.environ["T1392_MYSTIC_MODULE"])
            my = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(my)
            read0, mode0 = MiniMaxH3TurboPipeline._read_transformer_state, MiniMaxH3TurboPipeline._dit_weight_mode

            def read_with_mystic(self):
                if os.environ.get("T1392_PREMERGED"):  # task 1393: the same read and merges, made on CPU before the job (premerge1392.py)
                    t0 = time.perf_counter()
                    state, index = my.load_premerged(os.environ["T1392_PREMERGED"], {
                        "adapter_digest": self._lora_digest, "adapter_strength": self.lora_strength, "mystic_sha256": my.MYSTIC_SHA256,
                        "mystic_strength": 1.0, "commit": os.environ["T1392_COMMIT"]})  # fmt: skip
                    got = index["merged"]
                    self.merged_targets, self.merged_dense, self.merged_sets = got["targets"], got["dense"], got["sets"]
                    MYSTIC_STATE.update(merged=got["mystic_keys"], premerged=os.environ["T1392_PREMERGED"], premerged_build_s=index["build_s"],
                                        load_s=round(time.perf_counter() - t0, 1))  # fmt: skip
                    logger.info(f"T1392 pre-merged state loaded: adapter {got['targets']} targets, {len(state)} tensors, {MYSTIC_STATE}")
                    return state
                state, generator, t0 = read0(self), torch.Generator().manual_seed(1), time.perf_counter()
                for key, delta in my.mystic_deltas(my.MYSTIC, 1.0):
                    self._add_delta(state, key, delta, generator)
                    MYSTIC_STATE["merged"] += 1
                MYSTIC_STATE["merge_s"] = round(time.perf_counter() - t0, 1)
                logger.info(f"T1392 Mystic V5 merged: {MYSTIC_STATE}")
                return state

            MiniMaxH3TurboPipeline._read_transformer_state = read_with_mystic
            MiniMaxH3TurboPipeline._dit_weight_mode = lambda self: mode0(self) + "_mysticV5_" + my.MYSTIC_SHA256[:12] + "_x1.0"
            MYSTIC_STATE.update(file=my.MYSTIC, sha256=my.MYSTIC_SHA256, strength=1.0, keys_expected=my.MYSTIC_KEYS)
        if KIND == "lx" and os.environ.get("T1392_PREMERGED"):  # task 1393 part D: the adapter merged at LX_STRENGTH on CPU before the job
            import importlib.util

            spec = importlib.util.spec_from_file_location("mystic1392", os.environ["T1392_MYSTIC_MODULE"])
            my = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(my)

            def read_premerged(self):  # premerge1392.py with T1393_MYSTIC=0: the tree's own read and adapter merge, nothing else
                t0 = time.perf_counter()
                state, index = my.load_premerged(os.environ["T1392_PREMERGED"], {
                    "adapter_digest": self._lora_digest, "adapter_strength": self.lora_strength, "mystic_sha256": None,
                    "base": str(Path(os.environ["MINIMAX_H3_MODEL_PATH"]) / "transformer"), "commit": os.environ["T1392_COMMIT"]})  # fmt: skip
                got = index["merged"]
                self.merged_targets, self.merged_dense, self.merged_sets = got["targets"], got["dense"], got["sets"]
                logger.info(f"T1392 pre-merged state loaded: adapter {got['targets']} targets at {self.lora_strength}, {len(state)} tensors, load_s {time.perf_counter() - t0:.1f}")
                return state

            MiniMaxH3TurboPipeline._read_transformer_state = read_premerged
        if KIND:
            pipeline = MiniMaxH3TurboPipeline.create_pipeline(
                **common, lora_path=ADAPTER, lora_strength=AU_STRENGTH if KIND == "au" else LX_STRENGTH, video_shift=ADAPTERS[KIND][0], audio_shift=ADAPTERS[KIND][1])  # fmt: skip
        else:
            pipeline = MiniMaxH3Pipeline.create_pipeline(**common)
        trace_audio = pipeline.trace_audio
        pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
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
        "transformer_file": str(getattr(pipeline, "transformer_file", None)), "transformer_cache": cached or None, "adapter": ADAPTER or None, "own_leaf": OWN, "mystic": MYSTIC_STATE if KIND == "au" else None,
        "lora_strength": _try(lambda: pipeline.lora_strength),
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "merged_targets": getattr(pipeline, "merged_targets", None),
        "model_path": os.environ.get("MINIMAX_H3_MODEL_PATH"),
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
    if KIND:  # the folder's weights with the adapter merged: the tree names them by the adapter's digest
        # arm AU runs the adapter at 0.75: the tree names low-res defaults only for an adapter at 1.0, so it has no weights name
        assert (weights is None if KIND == "au" or LX_STRENGTH != 1.0 else weights) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
        assert KIND != "lx" or (pipeline.lora_strength == LX_STRENGTH and pipeline._dit_weight_mode().endswith(f"_x{LX_STRENGTH!r}")), pipeline._dit_weight_mode()
        assert (getattr(pipeline, "hyperflow", None) is not None) == (KIND == "hf"), LABEL
        if KIND == "au":  # a cache read merges nothing: then the leaf is the one an earlier job of this label wrote
            assert pipeline.lora_strength == AU_STRENGTH and "_mysticV5_" in pipeline._dit_weight_mode(), pipeline._dit_weight_mode()
            assert MYSTIC_STATE["merged"] in (0, MYSTIC_STATE["keys_expected"]), MYSTIC_STATE
            assert (MYSTIC_STATE["merged"] == MYSTIC_STATE["keys_expected"]) == any(e["cache"] == "written" for e in cached), (MYSTIC_STATE, cached)
        assert (pipeline.video_shift, pipeline.audio_shift) == ADAPTERS[KIND][:2], (pipeline.video_shift, pipeline.audio_shift)
    else:
        assert weights == getattr(policy, FILES[MODEL]), weights

    req, held, clock = {}, {}, {"t0": 0.0}
    cur = {"small": False, "ushot": False, "name": "", "picture": None, "latent": SMALL_LATENT, "mixed": False, "kept": None}  # task 1324: the clip the hooks act for
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    refine0 = pipeline._refine_schedulers
    canvas0, prompt0, handoff0 = pipeline._resolve_explicit_canvas, pipeline._encode_request_prompt, pm.lowres_handoff_rows

    def canvas(height, width):  # task 1324: a small arm's 896x512 is not a served size; it is rendered as asked
        if cur["small"]:
            req["canvas_asked"] = [int(height), int(width)]
            return height, width
        return canvas0(height, width)

    def prompt_encode(flavor, prompt, keyframes):  # a small arm's prompt sees the full-size picture, as the two-pass request's does
        # task 1386: the card's request is a text-only prompt; the picture then conditions the clip as a VAE keyframe alone
        text = bool(cur.get("text"))
        req["prompt_arm"] = {"asked": flavor, "ran": "t2va (text only)" if text else flavor,
                             "pictures_in_prompt": 0 if text else len(keyframes)}
        if text:
            return prompt0("t2va", prompt, [])
        if cur["small"]:
            req["prompt_keyframe"] = [list(k.size) for k in keyframes] + [list(cur["picture"].size)]
            keyframes = [cur["picture"]] * len(keyframes)
        return prompt0(flavor, prompt, keyframes)

    def handoff(*args, **kw):  # the small pass's final rows are kept
        small = args[0].detach().float().cpu().numpy()
        np.save(ROOT / f"{cur['name']}.small.npy", small)
        req["small_latent"] = {"shape": list(small.shape), "sha256": hashlib.sha256(small.tobytes()).hexdigest()[:16]}
        req["handoff_sigma"] = float(args[2])
        req["handoff_mode"] = str(args[10]) if len(args) > 10 else str(kw.get("mode"))
        out = handoff0(*args, **kw)
        if cur["mixed"]:  # task 1352: the sampler is read at each denoise call, so the refine pass steps with LCM
            os.environ["MINIMAX_H3_SAMPLER"] = "lcm"
            req["refine_sampler_env"] = "lcm"
        # task 1352: the return value is the upscaler's output noised at the hand-off sigma. At sigma 0 (the served
        # recipe: the small pass ends clean, the refine draws its own noise) it is the rule's U as it stands; at any
        # other sigma U is made again at sigma 0 in the decode hook, outside the timed parts
        held["handoff"] = out.detach().clone() if float(args[2]) == 0.0 else None
        held["handoff_call"] = (args, kw)
        req["handoff_latent"] = {"shape": list(out.shape),
                                 "sha256": hashlib.sha256(out.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]}
        return out

    def refine():
        got = refine0()
        if got is not None:
            req["refine_video_sigmas"] = [round(float(x), 5) for x in got[0].sigmas]
            req["refine_audio_sigmas"] = [round(float(x), 5) for x in got[1].sigmas]
        return got

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        small = cur["small"] and (kw["latent_height"], kw["latent_width"]) == cur["latent"]
        if small:  # the two-pass request's own draw (full size), then the pipeline's cut to the small pass's size
            n, asked = len(kw["condition_latent_shapes"]), dict(kw)
            kw = {**kw, "condition_latent_shapes": ((1, *FULL_LATENT),) * n,
                  "latent_height": FULL_LATENT[0], "latent_width": FULL_LATENT[1]}
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({
            "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
            "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})  # fmt: skip
        if small:
            cut = (kw["latent_channels"], kw["patch_size"], *cur["latent"])
            cond = None if out[0] is None else pm.lowres_noise_rows(out[0], n, *FULL_LATENT, *cut)
            video = pm.lowres_noise_rows(out[1], kw["num_latent_frames"], *FULL_LATENT, *cut)
            req["small_noise"] = {"video_sha256": hashlib.sha256(video.float().numpy().tobytes()).hexdigest()[:16],
                                  "video_shape": list(video.shape), "cond_shape": None if cond is None else list(cond.shape),
                                  "asked_latent": [asked["latent_height"], asked["latent_width"]]}
            out = (cond, video, out[2])
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def decode(vae_, rows, *args, **kw):
        if cur["kept"] is not None:  # task 1352, step A: the control clip's own small-pass rows are what is decoded
            try:
                ncond = int(args[3])
                kept = np.load(cur["kept"])
                fresh = rows[ncond:].detach().float().cpu().numpy()
                same = kept.shape == fresh.shape
                req["kept_small"] = {
                    "file": str(cur["kept"]), "shape": list(kept.shape), "dtype": str(kept.dtype),
                    "kept_sha256": hashlib.sha256(kept.tobytes()).hexdigest()[:16],
                    "fresh_sha256": hashlib.sha256(fresh.tobytes()).hexdigest()[:16],
                    "equal": bool(same and np.array_equal(kept, fresh)),
                    "max_abs_diff": float(np.abs(kept - fresh).max()) if same else None}  # fmt: skip
                assert same, (list(kept.shape), list(fresh.shape), ncond)
                rows = torch.cat([rows[:ncond], torch.from_numpy(kept).to(rows.dtype)])
                req["kept_small"]["decoded"] = "kept"
            except Exception as e:  # noqa: BLE001  the fresh rows are decoded and the record says so
                req["kept_error"] = f"{type(e).__name__}: {e}"[:300]
        held["rows"] = rows
        out = decode0(vae_, rows, *args, **kw)
        if cur["ushot"] and held.get("handoff_call") is not None and "u" not in held:
            # the rule's U: the same decode of the hand-off latent (the upscaler's output), before any refine forward
            req["decode_profile_clip"] = _numbers(getattr(vae_, "last_decode_profile", None))
            t1 = time.perf_counter()
            try:
                ncond = int(args[3])
                a, k = held["handoff_call"]
                again = held.get("handoff") is None
                up = (handoff0(a[0], a[1], 0.0, *a[3:], **k).detach() if again else held["handoff"]).to(rows.dtype)
                req["u_latent"] = {"shape": list(up.shape), "source": "second upscale at sigma 0" if again else "hand-off rows",
                                   "sha256": hashlib.sha256(up.float().cpu().numpy().tobytes()).hexdigest()[:16]}
                assert up.shape == rows[ncond:].shape, (list(up.shape), list(rows.shape), ncond)
                u = decode0(vae_, torch.cat([rows[:ncond], up]), *args)
                held["u"] = (u.numpy() if hasattr(u, "numpy") else np.asarray(u)).copy()
            except Exception as e:  # noqa: BLE001  the clip itself is kept
                req["u_error"] = f"{type(e).__name__}: {e}"[:300]
            req["u_decode_s"] = round(time.perf_counter() - t1, 3)
        return out

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture
    pipeline._refine_schedulers = refine
    pipeline._resolve_explicit_canvas, pipeline._encode_request_prompt, pm.lowres_handoff_rows = canvas, prompt_encode, handoff
    stopped, errors, ran, warmed = [], [], [], {}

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
        elif "image" in c["files"]:
            notes["image"] = {"from": Path(c["files"]["image"]).name, "why": "the case's first picture (first.jpg fitted "
                              "to 1344x768)" + (": clip 1 of the chain" if c["chain"] else "")}  # fmt: skip
        if "last_image" in c["files"]:
            notes["last_image"] = {"from": Path(c["files"]["last_image"]).name, "why": "the case's last picture (last.jpg "
                                   "fitted to 1344x768) for every clip: sulphur's reference stream client sends the same "
                                   "request body with each chain clip (peer data, not checked)"}  # fmt: skip
        for k, f in c["files"].items():
            if k in notes:
                notes[k]["sha256"] = _sha(f)
            img = Image.open(f).convert("RGB")
            if k == "reference":
                keys["references"] = [MiniMaxH3Reference(image=img)]
            else:
                keys[k] = img
        env = {**served_env(c), "MINIMAX_H3_SAMPLER": ARMS[c["arm"]]}
        two, small_arm = c["arm"] in TWO, c["arm"] in SMALL
        upscale = UPSCALE.get(c["arm"], "learned") if two else None
        if two:
            env.update(TWO_PASS, MINIMAX_H3_LOWRES_STEPS=str(forwards), MINIMAX_H3_REFINE_STEPS=str(c["refine"]),
                       MINIMAX_H3_LOWRES_UPSCALE=upscale)  # fmt: skip
            if c["denoise"] is not None:
                env["MINIMAX_H3_REFINE_DENOISE"] = f"{c['denoise'] / 100:g}"
        (w, h), lat = SIZE_OF[c["arm"]] if small_arm else ((WIDTH, HEIGHT), FULL_LATENT)
        ran_forwards = forwards + (c["refine"] if two else 0)
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        asked = forwards + 1
        req.clear()
        cur["text"] = c["token"].endswith("-x")  # task 1386: a token ending in -x asks for the text-only prompt
        os.environ["MINIMAX_H3_PROMPT_REUSE"] = "0"  # task 1386: each clip pays its own prompt encode, so no kept copy crosses the two prompt arms
        held.clear()
        ushot = c["arm"] in USHOT or c["ushot"]
        cur.update(small=small_arm, ushot=ushot, name=name, picture=keys.get("image"), latent=lat, mixed=c["mixed"],
                   kept=c["kept"])
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        prompt = cases[c["case"]]["video_prompt"]
        t = clock["t0"] = time.perf_counter()
        shift0 = pipeline.video_shift
        if KIND == "au" and c["forwards"] == 4:
            pipeline.video_shift = AU4_VIDEO_SHIFT
        req["video_shift"], req["audio_shift"] = pipeline.video_shift, pipeline.audio_shift
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked, num_frames=c["frames"],
                           height=h, width=w, **keys)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            pipeline.video_shift = shift0
            logger.remove(sink)
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines
                    if "low-res first stage" in x), None)  # fmt: skip
        schedule = getattr(pipeline, "_sol_schedule", None)
        anchors = {"image": ("first",), "first+last": ("first", "last"), "reference": ()}[c["kind"]]
        try:
            step_cache_default = policy.step_cache_default(asked, pm.video_latent_num_frames(c["frames"]), weights,
                                                           keyframe_anchors=anchors)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            step_cache_default = "unread: " + repr(e)[:120]
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": c["kind"], "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "arm": c["arm"], "sampler": ARMS[c["arm"]], "request_env": env,
            "warmup": c["warmup"], "timed": not c["warmup"], "refine_forwards": c["refine"] if two else 0,
            "refine_denoise": (c["denoise"] / 100 if c["denoise"] is not None else 0.3) if two else None,
            "sampler_small": ARMS[c["arm"]], "sampler_refine": ("lcm" if c["mixed"] else ARMS[c["arm"]]) if two else None,
            "upscale_log": [x for x in lines if "upscale" in x or "refine" in x][:6],
            "size": [w, h], "upscale": upscale, "frames": c["frames"], "pictures": c["files"], "picture_notes": notes,
            "chain": c["chain"], "chain_prev": c["prev"], "arm_renders_before_in_process": warmed.get(c["arm"], 0),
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
        learned_ran = any("learned latent upscale" in x for x in lines)
        if two and (not low or int(low.group(1)) != forwards or not any("refine pass" in x for x in lines)):
            warnings.append("the log does not show the low-res stage and the refine pass")
        if two and learned_ran != (upscale == "learned"):
            warnings.append(f"the learned upscale ran: {learned_ran}; the arm's upscale is {upscale}")
        if two and (req.get("handoff_sigma") != 0.0 or req.get("handoff_mode") != upscale):
            warnings.append(f"hand-off at sigma {req.get('handoff_sigma')}, mode {req.get('handoff_mode')}")
        if small_arm and (req.get("canvas_asked") != [h, w] or "small_noise" not in req or "handoff_sigma" in req):
            warnings.append(f"small arm: canvas {req.get('canvas_asked')}, small noise {'small_noise' in req}, "
                            f"hand-off {'handoff_sigma' in req}")
        if ushot and (held.get("u") is None or "u_error" in req):
            warnings.append(f"no decode of the hand-off latent: {req.get('u_error')}")
        if not two and low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if len(req.get("noise_sha256", [])) != (2 if two else 1):
            warnings.append(f"{len(req.get('noise_sha256', []))} noise draws")
        lcm_lines = [x for x in lines if "sampler: lcm" in x]
        if c["mixed"]:  # one LCM line, the refine's; the small pass printed none
            if len(lcm_lines) != 1 or f"{c['refine']} steps" not in lcm_lines[0] or req.get("refine_sampler_env") != "lcm":
                warnings.append(f"mixed arm: the log's sampler lines are {lcm_lines}")
        elif (ARMS[c["arm"]] == "lcm") != bool(lcm_lines):
            warnings.append("the log's sampler line does not match the arm")
        if two and c["denoise"] is not None:
            want = policy.refine_denoise({"MINIMAX_H3_REFINE_DENOISE": env["MINIMAX_H3_REFINE_DENOISE"]}) if hasattr(policy, "refine_denoise") else None
            if not req.get("refine_video_sigmas") or req["refine_video_sigmas"] == [0.813, 0.618, 0.347, 0.0]:
                warnings.append(f"refine start {env['MINIMAX_H3_REFINE_DENOISE']} (policy: {want}): sigmas {req.get('refine_video_sigmas')}")
        if c["kept"] is not None and ("kept_error" in req or req.get("kept_small", {}).get("decoded") != "kept"):
            warnings.append(f"the kept small-pass rows were not decoded: {req.get('kept_error')}")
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
                if small_arm:  # task 1324: set beside the two-pass clip's small latent (<name>.small.npy)
                    if rec["latent_shape"][0] != 73 * (lat[0] * lat[1] // 4):  # task 1324: the rows are not kept
                        warnings.append(f"small arm: {rec['latent_shape']} rows at the decode")
            except Exception as e:  # noqa: BLE001
                rec["latent_sha256"] = "unread: " + repr(e)[:120]
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        if held.get("u") is not None:  # task 1324: the hand-off latent decoded (the rule's arm U), no refine
            held["u"].tofile(ROOT / f"{name}.u.yuv")
            rec["u_raw"] = {"shape": list(held["u"].shape), "dtype": str(held["u"].dtype)}
            rec["u_crc32"] = _crc(held["u"])
            if rec["u_crc32"] == rec["crc32"] or rec["u_raw"]["shape"] != rec["raw"]["shape"]:
                warnings.append("the decode of the hand-off latent equals the clip or differs in shape")
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps(kept, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1392 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}")

    compiled, skipped = set(), []

    def need_of(c):
        # task 1249: a split changes no tensor shape, only the count of forwards; task 1324: nor does the sampler or
        # the upscaler, so the two-pass arms share one compiled set and the small arms another
        shape = (c["shape"], FAMILY.get(c["arm"], c["arm"]))
        if c["arm"] in TWO:  # low-res forwards, the upscaler, the refine forwards; two new shapes when cold
            # task 1352: job 750's clips took 14.0 s (8 + 3) and 11.7 s (4 + 3) warm, 33.8 s cold after other clips
            return (6.5 + c["forwards"] * 0.9 + c["refine"] * 2.0 + (0.0 if shape in compiled else 40.0)
                    + (5.0 if c["arm"] in USHOT or c["ushot"] else 0.0))  # fmt: skip
        if c["arm"] in SMALL:  # the forwards of the small size; its decode is a new shape when cold
            per = 1.0 if FAMILY[c["arm"]] == "small" else 1.6  # task 1324: 1120x640 has 700 tokens a frame to 448
            # task 1352: task 1324's small clips took 7.0 to 7.8 s warm and 27 s as the process's first clip
            return 6.0 + c["forwards"] * per + (0.0 if shape in compiled else 40.0)
        return 16.0 + c["forwards"] * 2.5 + (0.0 if shape in compiled else 45.0)

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            if c["prev"] and not (ROOT / f"{c['prev']}.yuv").exists():
                skipped.append(f"{name}: no frames of {c['prev']}, the clip before it in the chain")
                (ROOT / f"{name}.error").write_text(skipped[-1] + "\n")
                logger.error(f"T1392 clip skipped: {skipped[-1]}")
                continue
            shape = (c["shape"], FAMILY.get(c["arm"], c["arm"]))
            if c["chain"] and not warmed.get(c["arm"]):  # a job after a preempt: the arm's warm-up again, untimed
                w = clip_of(c["base"] + "-wr")
                if out_of_time(name, need_of(w) + need_of(c) - (110.0 if c["arm"] in TWO else 45.0)):
                    break
                try:
                    render(w)
                    warmed[c["arm"]] = warmed.get(c["arm"], 0) + 1
                    compiled.add(shape)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{w['name']}: {type(e).__name__}: {e}"[:400])
                    logger.error(f"T1392 clip {w['name']} failed: {type(e).__name__}: {e}")
                    break
            if out_of_time(name, need_of(c)):
                break
            try:
                render(c)
                ran.append(name)
                warmed[c["arm"]] = warmed.get(c["arm"], 0) + 1
            except Exception as e:  # noqa: BLE001  the next clip still runs: a refused two-pass clip is an answer
                errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1392 clip {name} failed: {type(e).__name__}: {e}")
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
        pipeline._resolve_explicit_canvas, pipeline._encode_request_prompt, pm.lowres_handoff_rows = canvas0, prompt0, handoff0
    # an optional clip the clock cut is not worth one more job (the task's cap is 4 jobs): only the plan's clips count
    missing = [c["name"] for c, needed in clips
               if needed and not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"{c['name']}.error").exists()]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "skipped": skipped, "stopped": stopped, "missing": missing})
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1392 end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
