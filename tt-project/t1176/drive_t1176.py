"""drive_t1176.py: task #1176's copy of task #1162's drive_t1162.py (run by run1176.sh): arm x twice in one job, with the
hidden rows of forward 1 read back after every transformer block.
  tokens  c4r-r-f8-x-s42.1 and c4r-r-f8-x-s42.2: the same clip twice (the suffix only names the run), label v1t.rb
  blocks  MiniMaxH3TransformerBlock.forward is wrapped at class level, in this driver only (no model code changes): on
          the first pass of a clip's block stack (forward 1) it keeps <name>.blocks/in.all.pt (every row that enters
          block 1), b00.pt .. b49.pt (each block's output on the real rows, which lead the padded sequence) and
          b49.all.pt, in the dtype the device holds. The denoise must run untraced (asserted after the load).
  proof   after the load the driver prints the `load_switches=` line (the process's own environment at the load) and,
          for each clip, an `arm_switches=` line; both reach the broker's job log.
The names T1125_*, test_t1125 and READY1125 are kept from the copied driver.

drive_t1162.py: task #1162's copy of task #1125's drive_t1125.py (run by run1162.sh), with two more twin arms:
  arm x  every forward gets ComfyUI's own input: after forward n our LCM step is dropped and the reference's
         x-in-<n>-video/audio.npy (audio brought to our audio schedule's scale) is what forward n + 1 reads; the
         clean estimate of every forward (sample + sigma * model_output, <name>.fwd.pt) is then a check of the
         model on the same input, like forward 1
  arm y  arm x with ComfyUI's RoPE frequencies (arm p's tables)
The names T1125_*, test_t1125 and READY1125 are kept from the copied driver.

drive_t1125.py: task #1125's clips of one model file (label) in one blx04 job, lossless frames out (run1125.sh).

A clip is a plan token <case>-10-f<forwards>-<arm>-s<seed>, its name <label>-<token>:
  case     ex1, ex4 = text jobs: the text after 'Generated video:' of chat-int's mode_matrix_inputs/ex<N>/prompt.txt;
           ex4i = ex4's text with serving's start frame of ex4 (a start-frame job)
           alley = the alley text of order 2483 (/home/smarton/chat-run/hf/alley.txt, t1022's case of seed 6; a text job)
  10 s (243 frames), 1344x768, sound
  arm      every arm runs all dense at full resolution (H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0 on the request); the
           tree's other defaults stay and each record names them (LoFi ring matmuls, step cache, AdaLN tables, decode)
           e  Euler, the tree's default sampler, shift 12 / 3
           l  MINIMAX_H3_SAMPLER=lcm: ComfyUI's sample_lcm, the 10Eros-Max card's v1.0 sampler
           g  Euler on FastVideo's 8-Step V2 list: t = .999 .874 ... .125, shift 10 video / 3 audio (8 forwards only)
         proof arms (part c), from the same start noise as e:
           t  the tree's defaults: nothing set on the request (for the 10Eros-Max low-step file: Sol-Attn sparse forwards)
           k  the card's two passes, full attention: LCM, all forwards at 896x512 (MINIMAX_H3_LOWRES_STEPS=<forwards>,
              scale 2/3), the learned latent upscaler (loaded by run1125.sh), 3 LCM refine forwards at denoise 0.3
The start noise depends only on the seed and the clip's shape: its sha256 is in each record, so the arms of a seed
are proven to start from the same noise. Each record carries what ran: the sampler the tree chose, both sigma lists,
the dense flag of every forward, the seconds of each forward and section as the job has them (no timing run).
T1125_PLAN is what the job must keep (all kept: the file `done`), T1125_OPT what it adds while the time allows. A clip
is kept when <name>.json exists (written last); a later job of the label skips kept clips. No in-job mp4.
Labels: v1t = the served 10Eros-Max Turbo file, m025 = Mystic 0.25. Converted weights are read from the cache only.

Reference twins (labels <model>.r and <model>.rd): tokens <c4r|ex4r>-r-f<forwards>-<e|l|c>-s<seed>, 448x256, the shape of
the ComfyUI reference run of the same case (ref1125.py; c4r = text case c4, 107 frames; ex4r = ex4 with its 448x256 start
frame, 124 frames). The request's start noise is replaced by the reference's (noise-video.npy, noise-audio.npy mapped to
our rows) and, for a start-frame job, the condition noise by ComfyUI's (randn at the rows' shape, seeded with the seed).
  arm c  our LCM step with the reference's step noise (stepnoise<i>-video/audio.npy): the same sampler input as ComfyUI
  arm l  our LCM step with our own step noise; arm e  Euler
For l and c each forward's host fp32 input rows and model output are kept (<name>.fwd.pt); the start frame's encoded
rows are kept (<name>.kf.npy). .r = the tree's defaults with the dense request switches; .rd = also accurate matmuls
(EXACT below; AdaLN tables stay as the tree has them).

The four switched back (labels <model>.b for the 10 s arms e and t, <model>.rb for the twins): a ComfyUI-layout file loads
with AGMM balanced and LoFi to_qkv, FF-up and ring attention matmuls; these labels load it with the base models' values
(BASE4 below, set before the load). A label is one model load, so these clips never share a job with the default load.
"""
# READY1125
import dataclasses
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

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.pipelines.minimax_h3.scheduler import shift_sigmas
from models.tt_dit.models.transformers.minimax_h3.transformer_block_minimax_h3 import MiniMaxH3TransformerBlock
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1125_ROOT"])
DEADLINE = float(os.environ["T1125_DEADLINE"])
LABEL = os.environ.get("T1125_LABEL", "")
JOB = os.environ.get("T1125_JOB", "")
PLAN = [x for x in os.environ.get("T1125_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1125_OPT", "").split(",") if x]
ADAPTER = os.environ.get("T1125_ADAPTER", "")
# label -> the adapter's video shift, audio shift, forwards, digest start
ADAPTERS = {}
MODEL = LABEL.split(".")[0]  # label = model[.variant]: the variant names the job's load-time settings
TREE = MODEL in ADAPTERS
VARIANT = LABEL.partition(".")[2]
TWINS = VARIANT in ("r", "rd", "rb")
REF = Path(os.environ.get("T1125_REF", "/nonexistent"))
REF_CASES = {"c4r": ("c4", 107, "text-c4", None), "ex4r": ("ex4", 124, "ex4-s44", "T1125_FRAME448")}  # prompt, frames, reference, start frame
REF_SIZE = (448, 256)
EXACT = {"MINIMAX_H3_AGMM_MODE": "accurate", "MINIMAX_H3_QKV_MM_FIDELITY": "hifi4", "MINIMAX_H3_FF_UP_MM_FIDELITY": "hifi4",
         "MINIMAX_H3_SDPA_MM_FIDELITY": "hifi4", "MINIMAX_H3_STEP_CACHE": "0", "H3_VAE_DECODER_MM_FIDELITY": "HiFi4"} if VARIANT == "rd" else {}
# The four speed defaults a ComfyUI-layout file turns on at the model load (transformer_block_minimax_h3.py:96-102, :161), set
# back to what the base models run: fp32 AGMM accumulation, HiFi2 to_qkv, FF-up and ring attention matmuls.
BASE4 = {"MINIMAX_H3_AGMM_MODE": "accurate", "MINIMAX_H3_QKV_MM_FIDELITY": "hifi2", "MINIMAX_H3_FF_UP_MM_FIDELITY": "hifi2",
         "MINIMAX_H3_SDPA_MM_FIDELITY": "hifi2"} if VARIANT in ("b", "rb") else {}
JOB_ENV = {**EXACT, **BASE4, **({"MINIMAX_H3_PROMPT_REUSE": "0"} if TWINS else {})}  # set before the load and on every request

TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE",
            "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_REFINE_STEPS",
            "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE")
DENSE = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}
ARMS = {
    "e": {"env": dict(DENSE), "sinks": None},
    "l": {"env": {**DENSE, "MINIMAX_H3_SAMPLER": "lcm"}, "sinks": None},
    "g": {"env": dict(DENSE), "sinks": None},
    "c": {"env": {**DENSE, "MINIMAX_H3_SAMPLER": "lcm"}, "sinks": None},
    "n": {"env": {**DENSE, "MINIMAX_H3_SAMPLER": "lcm"}, "sinks": None},  # arm l with its step noise drawn from seed + 2
    "p": {"env": {**DENSE, "MINIMAX_H3_SAMPLER": "lcm"}, "sinks": None},  # arm c with ComfyUI's RoPE frequencies (the file's rope.inv_freq)
    "x": {"env": {**DENSE, "MINIMAX_H3_SAMPLER": "lcm"}, "sinks": None},  # every forward fed the reference's own input (x-in-<n>)
    "y": {"env": {**DENSE, "MINIMAX_H3_SAMPLER": "lcm"}, "sinks": None},  # arm x with ComfyUI's RoPE frequencies
    "t": {"env": {}, "sinks": None},  # the tree's defaults
    "k": {"env": {"H3_SOL_ATTN": "0", "MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_REFINE_STEPS": "3",
                  "MINIMAX_H3_LOWRES_UPSCALE": "learned"}, "sinks": None},  # + MINIMAX_H3_LOWRES_STEPS = the clip's forwards
}
REFINE, CARD_LATENT = 3, "32x56"
KIND = {"t": "tree", "k": "two-pass"}  # what compiles apart from the dense arms
DMD_T = (0.999, 0.874, 0.749, 0.624, 0.500, 0.375, 0.250, 0.125)  # FastVideo docs/inference/fasth3-distilled.md:110-114
DMD_SHIFT = (10.0, 3.0)
FILES = {"v1t": policy.EROS_MAX_V1_TURBO, "m025": policy.EROS_MAX_V1_TURBO_MYSTIC_025}
DENSE_ARMS = ("e", "l", "g", "c", "n", "p", "x", "y")
LCM_ARMS = ("l", "c", "k", "n", "p", "x", "y")
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1125", "low-res", "lowres", "LoFi", "fidelity", "hyperflow",
        "turbo adapter", "step cache", "skipped", "refine pass", "learned latent upscale")


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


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


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def _sha(x):
    return hashlib.sha256(x.detach().float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _ref_rows(path, stream, patch_size):
    """A reference latent or noise file in our row layout: video patchified, audio [1, 32, 2, T] as [2*T, 32]."""
    x = torch.from_numpy(np.load(path)).float()
    if stream == "video":
        return pm.patchify_video_latents(x, patch_size)
    return x[0].permute(1, 2, 0).reshape(-1, x.shape[1])


BLOCKS = 50
SWITCHES = r"(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|SAMPLER|PROMPT_REUSE)|H3_VAE_DECODER)"


def _rows(x, n=None):
    """A hidden-state tensor fractured on SP (rows) and TP (width) as one host tensor in the dtype the device holds:
    its first n rows (the real rows lead the padded sequence), or every row. Device index = tp * 8 + sp."""
    parts = ttnn.get_device_tensors(x)
    assert len(parts) == 32, f"{len(parts)} device tensors"
    per = int(parts[0].shape[-2])
    shards = 8 if n is None else min(8, -(-n // per))
    out = torch.cat([torch.cat([ttnn.to_torch(parts[tp * 8 + sp]).reshape(per, -1) for tp in range(4)], dim=-1) for sp in range(shards)])
    out = (out if n is None else out[:n]).detach().cpu()
    if out.dtype != torch.bfloat16 and torch.equal(out.to(torch.bfloat16).to(out.dtype), out):
        out = out.to(torch.bfloat16)  # bf16 values read back as fp32: kept at half the size
    return out.clone()


def _block_dumps(req, held, stack):
    """Class-level wrapper that keeps the block stack's first pass of each clip (forward 1): the rows that enter block 1
    and the last block's output on every row, each block's output on the real rows. Returns the undo."""
    block0 = MiniMaxH3TransformerBlock.forward
    order, index = {}, {id(b): i for i, b in enumerate(stack)}

    def state():
        return req.setdefault("blk", {"passes": 0, "kept": 0, "seconds": 0.0, "calls": 0, "order_is_stack": True})

    def keep(tag, tensor, n):
        t = time.perf_counter()
        st = state()
        try:
            d = ROOT / f"{held['name']}.blocks"
            d.mkdir(exist_ok=True)
            rows = _rows(tensor, n)
            torch.save(rows, d / f"{tag}.pt.part")
            os.replace(d / f"{tag}.pt.part", d / f"{tag}.pt")
            st["kept"] += 1
            st.setdefault("shapes", {})[tag] = [list(rows.shape), str(rows.dtype)] if tag in ("in.all", "b00", "b49", "b49.all") else None
            st["shapes"] = {k: v for k, v in st["shapes"].items() if v}
        except Exception as e:  # noqa: BLE001
            req.setdefault("blk_error", f"{tag}: {type(e).__name__}: {e}"[:300])
        st["seconds"] = round(st["seconds"] + time.perf_counter() - t, 3)

    def forward(self, spatial, logical_n, *args, **kw):
        if not held.get("name"):
            return block0(self, spatial, logical_n, *args, **kw)
        k = order.setdefault(id(self), len(order))
        st = state()
        st["calls"] += 1
        if index.get(id(self)) != k:
            st["order_is_stack"] = False
        if k == 0:
            st["passes"] += 1
        if st["passes"] != 1 or k >= BLOCKS:
            return block0(self, spatial, logical_n, *args, **kw)
        if k == 0:
            try:
                st["n"] = int(ttnn.to_torch(ttnn.get_device_tensors(logical_n)[0]).flatten()[0])
            except Exception as e:  # noqa: BLE001
                st["n"], st["n_error"] = None, f"{type(e).__name__}: {e}"[:200]  # every row is kept instead
            st["args"] = {"positional": len(args), "kw": sorted(k_ for k_, v in kw.items() if v is not None)}
            keep("in.all", spatial, None)
        out = block0(self, spatial, logical_n, *args, **kw)
        keep(f"b{k:02d}", out, st["n"])
        if k == BLOCKS - 1:
            keep(f"b{k:02d}.all", out, None)
        return out

    MiniMaxH3TransformerBlock.forward = forward

    def restore():
        MiniMaxH3TransformerBlock.forward = block0

    return restore


def clip_of(token):
    m = re.fullmatch(r"(ex1|ex4|ex4i|alley|c4r|ex4r)-(10|r)-f(\d+)-([elgctknpxy])-s(\d+)\.([12])", token)  # .1, .2: the same clip's two runs
    assert m, f"plan token {token!r}"
    case, forwards, arm, seed = m.group(1), int(m.group(3)), m.group(4), int(m.group(5))
    assert arm in ARMS, f"token {token}: no arm {arm!r}"
    assert arm != "g" or forwards == len(DMD_T), f"token {token}: arm g is the 8-forward list"
    assert (case in REF_CASES) == (m.group(2) == "r") == TWINS, f"token {token}: reference twins run under the .r labels only"
    assert arm not in ("c", "n", "p", "x", "y") or TWINS, f"token {token}: arms c, n, p, x and y run as reference twins"
    assert arm not in KIND or not TWINS, f"token {token}: the proof arms run under the model's own label"
    assert arm != "k" or not VARIANT, f"token {token}: run1125.sh loads the latent upscaler under the model's own label only"
    if TWINS:
        prompt, frames, ref, image = REF_CASES[case]
        return {"name": f"{LABEL}-{token}", "token": token, "case": case, "dur": None, "frames": frames, "forwards": forwards,
                "mode": arm, "seed": seed, "prompt": prompt, "size": REF_SIZE, "ref": REF / ref,
                "files": {"image": Path(os.environ[image])} if image else {}}
    dur = int(m.group(2))
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "dur": dur, "frames": policy.get_num_frames(dur),
            "forwards": forwards, "mode": arm, "seed": seed, "prompt": case if case == "alley" else case[:3], "size": (WIDTH, HEIGHT), "ref": None,
            "files": {"image": Path(os.environ["T1125_FRAME"])} if case == "ex4i" else {}}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1125(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1125_CASES"]))
    for k in SOL_KEYS:
        assert k not in os.environ, f"{k}={os.environ.get(k)!r}: the job starts with every request switch unset"
    assert bool(ADAPTER) == TREE, (LABEL, ADAPTER)
    assert VARIANT in ("", "r", "rd", "b", "rb", "L"), LABEL  # L: the landing head, nothing set at the load
    os.environ.update(JOB_ENV)
    for k in ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert not TREE or k not in os.environ, f"{k} is set on an adapter label"
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "empty plan"
    for c, _ in clips:
        for f in c["files"].values():
            with Image.open(f) as im:
                assert im.size == c["size"], f"{f}: {im.size}"
        if c["ref"] is not None:
            need = ["noise-video.npy", "noise-audio.npy"]
            if c["mode"] in ("c", "p"):
                need += [f"stepnoise{i}-{s}.npy" for i in range(c["forwards"] - 1) for s in ("video", "audio")]
            if c["mode"] in ("x", "y"):
                need += [f"x-in-{i}-{s}.npy" for i in range(1, c["forwards"]) for s in ("video", "audio")]
            gone = [n for n in need if not (c["ref"] / n).exists()]
            assert not gone, f"{c['name']}: the reference {c['ref']} lacks {gone}"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1125_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's leaf is a link into another owner's cache: read it, never write there
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes 280-450 s, no clip would fit after it
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1125 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1125 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                  task="t2va", vae_output_type="yuv420", warmup=False, **({} if TWINS else {"bucket_ladder": LADDER}))
    t0 = time.perf_counter()
    if TREE:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            **common, lora_path=ADAPTER, lora_strength=1.0, video_shift=ADAPTERS[MODEL][0], audio_shift=ADAPTERS[MODEL][1])
    else:
        pipeline = MiniMaxH3Pipeline.create_pipeline(**common)
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    preset = pipeline._sol_preset()
    vae = pipeline._vae
    try:  # what the first block really runs: the proof that a head's defaults reached the model
        b0 = pipeline._transformer.transformer_blocks[0]
        block0 = {"sdpa_mm": str(b0.attn.sdpa_matmul_fidelity), "ff1_mm": str(b0.ff1_compute_kernel_config.math_fidelity),
                  "qkv_mm": str(getattr(b0.attn, "qkv_matmul_fidelity", "?")), "ff1_pins": b0._ff1_pins is not None,
                  "agmm": str(getattr(b0.attn, "agmm_mode", "?"))}
    except Exception as e:  # a record field only: never fails the job
        block0 = {"error": repr(e)[:200]}
    _append("setup.jsonl", {
        "kind": "load", "block0": block0, "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "adapter": ADAPTER or None, "transformer_cache": cached or None,
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "dit_weight_mode": pipeline._dit_weight_mode(),
        "trace_denoise": pipeline.trace_denoise, "switches": switches, "requested_sol": str(requested),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "sol_presets": {k: str(v) for k, v in policy.SOL_PRESETS.items()},
        "sol_default_on": {k: v for k, v in policy.SOL_DEFAULT_ON.items()}, "sol_default_on_text": {str(k): str(v) for k, v in (getattr(policy, "SOL_DEFAULT_ON_TEXT", None) or getattr(policy, "SOL_DEFAULT_ON_T2VA", {})).items()},
        "sol_default_on_weights": {k: [d[:12] for d in v] for k, v in getattr(policy, "SOL_DEFAULT_ON_WEIGHTS", {}).items()},
        "lowres_defaults": [[str(k[0])[:12], *k[1:], *v] for k, v in pm.LOWRES_DEFAULTS.items()],
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "host": _host(),
        "latent_upscaler": os.environ.get("MINIMAX_H3_LOWRES_UPSCALER"), "latent_upscaler_loaded": getattr(pipeline, "_latent_upscaler", None) is not None,
    })
    logger.info(f"T1125 load {load_s} s, weights {str(weights)[:12]}, preset {preset}, requested sol {requested}")
    # the proof of the arm in the broker's job log: the process's own environment as the model was loaded, and what block 1 was built with
    print("load_switches=" + " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if re.match(SWITCHES, k))
          + " built:" + ",".join(f"{k}={v}" for k, v in block0.items()) + f" trace_denoise={pipeline.trace_denoise}", flush=True)
    assert pipeline.trace_denoise is False, "task 1176 reads every block back: the denoise must run untraced"
    assert len(pipeline._transformer.transformer_blocks) == BLOCKS, len(pipeline._transformer.transformer_blocks)
    if TREE:
        assert str(weights).startswith(ADAPTERS[MODEL][3]) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
        assert (getattr(pipeline, "hyperflow", None) is not None) == (MODEL == "hf"), LABEL
    assert weights == FILES[MODEL], (LABEL, weights)
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    sampler0, cache0 = pm.sampler, pm._step_cache_threshold
    kf0 = pipeline._encode_keyframes
    rope0 = pm.build_rope_tables

    def rope(position_ids, *, rope_freq_dim, rope_theta):  # arm p: ComfyUI's frequencies, the file's rope.inv_freq (bf16-rounded)
        if req.get("arm") not in ("p", "y"):
            return rope0(position_ids, rope_freq_dim=rope_freq_dim, rope_theta=rope_theta)
        inv = torch.from_numpy(np.load(REF / f"rope-inv-freq-{LABEL.partition('.')[0]}.npy")).to(torch.float32)
        assert inv.shape == (rope_freq_dim,), inv.shape
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv.view(1, 1, -1)
        freqs = torch.cat(freqs.unbind(dim=1), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        req["rope_inv_freq"] = "file"
        return freqs.cos(), freqs.sin()

    pm.build_rope_tables = rope
    if TWINS:
        pipeline._resolve_explicit_canvas = lambda height, width: (height, width)  # 448x256 as asked, as tasks 1110 and 1124

    def encode_kf(vae_, keyframes):
        out = kf0(vae_, keyframes)
        if isinstance(out, torch.Tensor):
            held["keyframe"] = out.detach().float().cpu().clone()
        return out

    def record_lcm(sched, stream, video_sched):
        step0 = sched.lcm_step

        def lcm_step(i, sample, model_output, generator):
            sigma, sigma_next = float(sched.sigmas[i]), float(sched.sigmas[i + 1])
            held["fwd"][stream].append({"i": int(i), "sigma": sigma, "sigma_next": sigma_next,
                                        "sample": sample.detach().float().clone(), "model_output": model_output.detach().float().clone()})
            if req.get("arm") == "n":  # the tree's own LCM step, its noise from another seed: does the picture follow the step noise?
                if int(i) == 0 and stream == "video":
                    held["ngen"] = torch.Generator().manual_seed(held["seed"] + 2)
                    req["step_noise_seed"] = held["seed"] + 2
                return step0(i, sample, model_output, held["ngen"])
            if req.get("arm") in ("x", "y"):  # task 1162: the next forward reads ComfyUI's own input, not our step
                if sigma_next <= 0.0:
                    return sample + sigma * model_output
                fed = _ref_rows(held["ref"] / f"x-in-{int(i) + 1}-{stream}.npy", stream, held["patch_size"]).to(sample.dtype)
                if stream == "audio":  # ComfyUI carries audio at the video schedule's scale (cmp1125.py)
                    fed = fed * (sigma_next / float(video_sched.sigmas[i + 1]))
                assert fed.shape == sample.shape, f"fed input {stream} {i + 1}: {tuple(fed.shape)} against rows {tuple(sample.shape)}"
                assert bool(torch.isfinite(fed).all()), f"fed input {stream} {i + 1} is not finite"
                req.setdefault("fed_inputs", []).append(f"{stream}{int(i) + 1}:{_sha(fed)}")
                return fed
            if req.get("arm") not in ("c", "p"):
                return step0(i, sample, model_output, generator)
            clean = sample + sigma * model_output  # scheduler.lcm_step with the reference's noise in place of its own draw
            if sigma_next <= 0.0:
                return clean
            noise = _ref_rows(held["ref"] / f"stepnoise{int(i)}-{stream}.npy", stream, held["patch_size"]).to(clean.dtype)
            assert noise.shape == clean.shape, f"step noise {stream} {i}: {tuple(noise.shape)} against rows {tuple(clean.shape)}"
            req.setdefault("step_noise", []).append(f"{stream}{int(i)}:{_sha(noise)}")
            return (1.0 - sigma_next) * clean + sigma_next * noise

        return lcm_step

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        if req.get("arm") == "g":  # explicit lists are used verbatim (scheduler.set_timesteps)
            assert num_inference_steps == len(DMD_T) + 1 and pipeline._pdd is None, num_inference_steps
            base = torch.tensor(DMD_T, dtype=torch.float64)
            for sched, shift in zip((scheduler, audio_scheduler), DMD_SHIFT):
                sched.set_timesteps(sigmas=torch.cat([shift_sigmas(base, shift), torch.zeros(1, dtype=torch.float64)]))
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        if held.get("ref") is not None:
            req["video_sigmas6"] = [round(float(x), 6) for x in scheduler.sigmas]
            req["audio_sigmas6"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
            if req.get("arm") in LCM_ARMS:
                scheduler.lcm_step, audio_scheduler.lcm_step = record_lcm(scheduler, "video", scheduler), record_lcm(audio_scheduler, "audio", scheduler)
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})
        ref = held.get("ref")
        if ref is None or len(req["noise_sha256"]) > 1:  # only the request's first draw is the start noise
            return out
        cond, video, audio = out
        held["patch_size"] = kw["patch_size"]
        rv, ra = _ref_rows(ref / "noise-video.npy", "video", kw["patch_size"]), _ref_rows(ref / "noise-audio.npy", "audio", kw["patch_size"])
        note = {"reference": ref.name, "ref_video": _sha(rv), "ref_audio": _sha(ra), "shapes": [list(rv.shape), list(video.shape), list(ra.shape), list(audio.shape)]}
        req["noise"] = note
        assert rv.shape == video.shape and ra.shape == audio.shape, f"T1125 the reference's noise does not fit our rows: {note['shapes']}"
        if isinstance(cond, torch.Tensor) and cond.numel():  # ComfyUI: randn at the condition rows' shape, seeded with the request's seed
            rc = torch.randn(tuple(cond.shape), generator=torch.Generator("cpu").manual_seed(held["seed"]), dtype=torch.float32)
            note["condition"] = {"ours": _sha(cond), "comfy": _sha(rc), "shape": list(cond.shape)}
            cond = rc.to(cond.dtype)
        note["result"] = "replaced"
        return cond, rv.to(video.dtype), ra.to(audio.dtype)

    def chosen(*args, **kw):
        out = sampler0(*args, **kw)
        req.setdefault("sampler", []).append(out)
        return out

    def cache_threshold(*args, **kw):
        out = cache0(*args, **kw)
        req.setdefault("step_cache", []).append(out)
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["rows"] = rows
        req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture
    pm.sampler, pm._step_cache_threshold = chosen, cache_threshold
    pipeline._encode_keyframes = encode_kf
    restore_blocks = _block_dumps(req, held, pipeline._transformer.transformer_blocks)
    compiled, last = set(), {"arm": None}

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1125 out of time: {stopped[-1]}")
            return True
        return False

    def render(c):
        name, forwards, arm, mode = c["name"], c["forwards"], ARMS[c["mode"]], c["mode"]
        env = {**arm["env"], **({"MINIMAX_H3_LOWRES_STEPS": str(forwards)} if mode == "k" else {})}
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last_t, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        keys = {k: Image.open(f).convert("RGB") for k, f in c["files"].items()}
        for k in SOL_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        os.environ.update(JOB_ENV)
        presets0 = policy.SOL_PRESETS
        if arm.get("sinks") is not None:
            policy.SOL_PRESETS = {**presets0, preset: dataclasses.replace(presets0[preset], sinks=bool(arm["sinks"]))}
        asked = forwards + 1  # serving: an adapter's forwards plus one (h3.turbo_steps), a file's H3_STEPS the same way
        req.clear()
        req["arm"] = c["mode"]
        held.clear()
        held.update(ref=c["ref"], seed=c["seed"], fwd={"video": [], "audio": []})
        print(f"arm_switches={name} " + " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if re.match(SWITCHES, k)), flush=True)
        if {"p", "y"} & {c["mode"], last["arm"]}:  # the RoPE tables on the devices are another arm's: write them again
            for state in (*pipeline._buckets.values(), pipeline._request_state):
                state.shape_key = None
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        asked_schedule = pipeline._requested_sol_schedule()
        t = clock["t0"] = time.perf_counter()
        held["name"] = name  # from here the block wrapper keeps this clip's first pass
        try:
            out = pipeline(cases[c["prompt"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=asked,
                           num_frames=c["frames"], height=c["size"][1], width=c["size"][0], **keys)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            held["name"] = None
            logger.remove(sink)
            schedule = getattr(pipeline, "_sol_schedule", None)
            try:  # whether the tree ran this job's ring attention matmuls at LoFi (its default for some adapter jobs)
                lofi = bool(pipeline._ring_matmul_lofi("image" if keys else "text", pm.video_latent_num_frames(c["frames"])))
            except Exception as e:
                lofi = f"unknown: {type(e).__name__}"
            for k in env:
                os.environ.pop(k, None)
            os.environ.update(JOB_ENV)
            policy.SOL_PRESETS = presets0
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines if "low-res first stage" in x), None)
        n_low = int(low.group(1)) if low else 0
        refine = next((re.search(r"refine pass: (\d+) forwards", x) for x in lines if "refine pass" in x), None)
        n_ref = int(refine.group(1)) if refine else 0
        ran = forwards + n_ref  # the refine pass's forwards come after the clip's own
        if schedule is None:
            pattern = "L" * n_low + "d" * (forwards - n_low) + "r" * n_ref
        else:
            pattern = "".join("L" if fs else "d" if f else "s" for f, fs in zip(flags[-forwards:], first[-forwards:]))
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": "start frame" if keys else "text", "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "mode": c["mode"], "arm_env": {**env, **JOB_ENV}, "arm_sinks": arm.get("sinks"),
            "size": f"{c['size'][0]}x{c['size'][1]}", "reference": str(c["ref"]) if c["ref"] else None, "frames": c["frames"], "frame_files": {k: str(f) for k, f in c["files"].items()},
            "prompt_sha256": cases[c["prompt"]]["sha256"][:12], "prompt_chars": cases[c["prompt"]]["chars"], "weights": weights,
            "pattern_ran": pattern, "lowres_forwards": n_low, "lowres_latent": low.group(3) if low else None,
            "sparse_forwards": pattern.count("s"), "refine_forwards": n_ref, "upscale_log": [x for x in lines if "learned latent upscale" in x][:2],
            "sol_schedule": str(schedule), "sol_asked": str(asked_schedule), "sol_key": str(getattr(pipeline, "_sol_key", None)),
            **req, "num_inference_steps": asked, "adapter": ADAPTER or None, "ring_matmul_lofi": lofi,
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
        }
        checks = [
            (len(steps) in (forwards, ran), f"{len(steps)} forwards ran, not {forwards} (+ {n_ref} refine)"),
            (len(req.get("noise_sha256", [])) == (2 if mode == "k" else 1), f"noise draws {req.get('noise_sha256')}"),
            (mode not in DENSE_ARMS or "s" not in pattern, f"a dense arm ran {pattern}"),
            (mode == "t" or schedule is None, f"H3_SOL_ATTN=0 but the schedule is {schedule}"),
            (mode == "t" or n_low == (forwards if mode == "k" else 0), f"{n_low} low-res forwards ran"),
            (mode != "k" or (n_ref == REFINE and low is not None and low.group(3) == CARD_LATENT and bool(rec["upscale_log"])),
             f"the card arm ran {n_ref} refine forwards, low-res {low.group(3) if low else None}, upscale {rec['upscale_log']}"),
            (set(req.get("sampler", [])) == {"lcm" if c["mode"] in LCM_ARMS else "euler"}, f"sampler {req.get('sampler')}"),
            (c["ref"] is None or req.get("noise", {}).get("result") == "replaced", f"start noise {req.get('noise')}"),
            (c["mode"] not in ("c", "p") or len(req.get("step_noise", [])) == 2 * (forwards - 1), f"step noise {req.get('step_noise')}"),
            ((c["mode"] in ("p", "y")) == (req.get("rope_inv_freq") == "file"), f"RoPE frequencies {req.get('rope_inv_freq')} in arm {c['mode']}"),
            (c["mode"] not in ("x", "y") or len(req.get("fed_inputs", [])) == 2 * (forwards - 1), f"fed inputs {req.get('fed_inputs')}"),
            (mode == "t" or not any(req.get("step_cache", [])), f"the step cache ran: {req.get('step_cache')}"),
            (len(pattern) == (ran if schedule is None else forwards), f"pattern {pattern!r} for {forwards} forwards"),
            (req.get("blk", {}).get("kept") == BLOCKS + 2 and "blk_error" not in req, f"block rows kept: {req.get('blk')}, error {req.get('blk_error')}"),
            (req.get("blk", {}).get("passes") == ran and req.get("blk", {}).get("calls") == ran * BLOCKS and req.get("blk", {}).get("order_is_stack") is True,
             f"block stack passes {req.get('blk')} for {ran} forwards"),
        ]
        rec["warnings"] = [why for ok, why in checks if not ok]
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            rows = rows.detach().cpu()
            rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
            rec["latent_shape"], rec["latent_dtype"] = list(rows.shape), str(rows.dtype)
            np.save(ROOT / f"{name}.lat.npy", rows.float().numpy())  # the rows the decode took: a CPU decode can be set beside the device's
        if held["fwd"]["video"]:
            torch.save(held["fwd"], ROOT / f"{name}.fwd.pt")  # host fp32 rows into and the model output of each forward
            rec["forwards_kept"] = [len(held["fwd"]["video"]), len(held["fwd"]["audio"])]
        if held.get("keyframe") is not None:
            np.save(ROOT / f"{name}.kf.npy", held["keyframe"].numpy())
            rec["keyframe_rows"] = {"shape": list(held["keyframe"].shape), "sha256": _sha(held["keyframe"])}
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
        kept["attention_log"] = [x for x in lines if any(k in x for k in ("attention: ", "low-res", "LoFi", "step cache", "adaLN tables", "refine pass", "learned latent upscale"))][:12]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **kept}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1125 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {pattern}, lofi {lofi}, schedule {schedule}, "
                    f"noise {req.get('noise_sha256')}, latent {rec.get('latent_sha256')}, warnings {rec['warnings'] or 'none'}")

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            shape = (c["case"], c["dur"], c["forwards"], KIND.get(c["mode"], "dense"))
            need = 22.0 + c["forwards"] * 2.5 + (50.0 if shape not in compiled else 0.0) + (8.0 if c["mode"] in LCM_ARMS else 0.0)
            if c["mode"] == "k":  # the low-res size, the upscaler and the refine pass compile on its first clip
                need += REFINE * 2.5 + (60.0 if shape not in compiled else 0.0)
            if TWINS:  # task 1124's clips of this size: 113 s the first of a process, 3-22 s after; + the read-back of 50 blocks
                need = ((110.0 if shape not in compiled else 30.0) if compiled else 120.0) + 90.0
            if out_of_time(name, need):
                break
            render(c)
            compiled.add(shape)
            last["arm"] = c["mode"]
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1125 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pm.sampler, pm._step_cache_threshold = sampler0, cache0
        pipeline._encode_keyframes = kf0
        restore_blocks()
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1125 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
