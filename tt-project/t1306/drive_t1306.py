"""task 1305's driver: task 1288's drive_t1288.py with four changes: the names (T1306_*, test_t1306), the text-embedding
save reads the device tensor back with the pipeline's own host read, the bracket clips (bm-d: 1344x768 x 141; bl-e, ap-e,
bm-e: seed 45 at 158, 124 and 141 frames), and a seed per clip. Below: the text of task 1288's driver.
drive_t1227.py: task #1227's arms in one blx04 job, one model load, lossless frames out (run1275.sh starts it).

Every clip is job 411's request (task 1205's lxhr-r-s44: serving's model h3-fast-r2v = base MiniMax H3, task ref2va,
transformer_ref, with the LightX2V ref2v 4-step adapter; seed 44, 6 s = 158 frames, 1344x768, sound, 4 forwards =
num_inference_steps 5, shifts 12.0 / 3.0, strength 1.0) with one thing changed, named <label>-<token>-s44:
  a-d    job 411 again: case ex4, its first and last pictures as anchored picture references, every forward dense
  a-s    the same with Sol attention on the last two forwards (pattern ddss)
  pa-d   a plain reference picture (chat-int's ex4 sheet) ahead of the two anchors (task 1115's a2 layout), dense
  pa-s   the same, ddss (task 1115's a2 layout and pattern)
  fa-d   the first picture itself as the plain reference ahead of the two anchors, dense
  x2a-d  anchors only, dense, on task 1115's ex2 case (its prompt, its two anchor pictures)
  p-d    serving's 12-02 packing (H3_ANCHORED_REFS False: the caller's plain reference only, the job's frames
         dropped): the plain sheet picture alone, no anchor, dense
  p-s    the same, ddss
  da-d   a-d with both ex4 pictures dimmed to the level p-d renders at (every value times 0.5854, picture luma 74), dense
  bx2a-d x2a-d with both ex2 pictures raised to ex4's level (one gamma curve, picture luma 127), dense
The process runs with H3_SOL_ATTN=1 (LightX2V's reference jobs are dense by default at 51a4e808fa4c); a dense clip
sets H3_SOL_DENSE_JOB=1 for its own request, which the pipeline reads per request.
Noise: an anchors-only clip draws job 411's noise by itself (same seed, same shapes). A clip with a plain picture
would draw that picture's conditioning noise first and shift every later draw, so its draw is held: the anchors',
video and audio noise are job 411's (drawn as an anchors-only request draws them), the plain picture's own noise
comes from a generator seeded SEED + 1000003. Both the native and the held hashes are recorded. A plain-only clip
(p-d, p-s) holds job 411's video and audio noise the same way (drawn after two anchors' noise, which is dropped).
Kept per clip: <name>.yuv (yuv420p frames as the pipeline returns them), <name>.aud.npy, <name>.rows.npy (the final
latent rows the decode got, condition rows first) and <name>.json (written last, temp file + rename). A kept clip is
not rendered again. The transformer's converted weights are read from the cache, never written.
The helpers are task 1205's (drive_ref1205.py).
"""
# READY1306
import hashlib
import json
import os
import queue
import re
import signal
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1306_ROOT"])
DEADLINE = float(os.environ["T1306_DEADLINE"])
LABEL = os.environ.get("T1306_LABEL", "")
JOB = os.environ.get("T1306_JOB", "")
COMMIT = os.environ.get("T1306_COMMIT", "")  # the tree copy's commit, as run1275.sh checked it
ADAPTER = os.environ.get("T1306_ADAPTER", "")
SET = [x for x in os.environ.get("T1306_SET", "").split(",") if x]  # the switches the runner sets, by name
PLAN = [x for x in os.environ.get("T1306_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1306_OPT", "").split(",") if x]  # rendered only if time is left
BLOCKS_DIR = Path(os.environ["T1306_BLOCKS"]) if os.environ.get("T1306_BLOCKS") else None  # task 1306: forward 1's block saves
RESERVE = float(os.environ.get("T1306_RESERVE", "90"))  # task 1306: kept for the rest of the request after forward 1 (feasibility only)
CPU_DIR = Path(os.environ.get("T1306_CPU_DIR", ""))  # task 1305: the CPU reference's rows and picture latents as .npy
CLIPS = {  # token -> (case, the plain reference picture ahead of the anchors or None, every forward dense)
    "a-d": ("ex4", None, True), "a-s": ("ex4", None, False), "pa-d": ("ex4", "sheet", True), "pa-s": ("ex4", "sheet", False),
    "fa-d": ("ex4", "first", True), "x2a-d": ("ex2", None, True), "p-d": ("ex4", "sheet", True), "p-s": ("ex4", "sheet", False),
    "da-d": ("ex4dim", None, True), "bx2a-d": ("ex2bright", None, True),
    "sa-d": ("ex4s", None, True), "sl-d": ("ex4s", None, True), "ha-d": ("ex4h", None, True), "f22a-d": ("ex4", None, True),
    "f124a-d": ("ex4", None, True),
    # "both": the first and the last picture as two plain references, no anchor (the layout of the CPU reference's arm `plain`)
    "sp-d": ("ex4s", "both", True), "fp-d": ("ex4", "both", True),
    "twin": ("ex4", "both", True), "cpu-text": ("ex4", "both", True), "cpu-both": ("ex4", "both", True),  # task 1305
    # task 1275: arm S (job 477's request with the request's video shift at SHIFTS), arm H (ex4's pictures at 896x512)
    "s6-d": ("ex4", "both", True), "hp-d": ("ex4h", "both", True),
    # task 1288: ex4's own pictures as two plain references at the authors' workflow shape and at 1152x640 x 158
    "ap-d": ("ex4", "both", True), "mp-d": ("ex4", "both", True),
    # task 1305: the one accepted length between 124 and 158 frames (141 = 42 latent frames), and seed 45 at 158, 124, 141
    "bm-d": ("ex4", "both", True), "bl-e": ("ex4", "both", True), "ap-e": ("ex4", "both", True), "bm-e": ("ex4", "both", True),
}
PLAIN_ONLY = ("p-d", "p-s", "sp-d", "fp-d", "s6-d", "hp-d", "ap-d", "mp-d", "bm-d", "bl-e", "ap-e", "bm-e",
              "twin", "cpu-text", "cpu-both")  # no anchored picture at all
ANCHOR_SHAPES = ((1, 48, 84), (1, 48, 84))  # job 411's two anchors' conditioning noise shapes (lxd-a-d-s44.json)
SEED, SECONDS, FRAMES, FORWARDS = 44, 6, 158, 4
JOB411 = {"condition": "bb5ae374fa281492", "video": "3a79a1344335e8ff", "audio": "8ec790e85d6999d8"}  # lxhr-r-s44.json
WIDTH, HEIGHT = 1344, 768
VIDEO_SHIFT, AUDIO_SHIFT, DIGEST = 12.0, 3.0, "e470d3043fb3"  # the adapter file's sha256 starts with DIGEST
SHIFTS = {"s6-d": 6.0}  # task 1275 arm S: this request's video shift (the schedulers are built per request)
MAIN = os.environ.get("T1306_MAIN") == "1"  # the twin: the pipeline built with job 514's kwargs (drive_main1257.py)
ATTRS = (
    "task video_shift audio_shift coresident vae_residency_mode trace_denoise bucket_denoise dynamic_length "
    "encoder_dynamic_length agmm_mode trace_audio bucket_ladder vae_output_type dit_fsdp max_sequence_length "
    "transformer_subfolder lora_strength"
).split()  # drive_main1257.py's list: the twin's values sit beside job 514's setup.jsonl key by key


def _plain(v):
    return v if isinstance(v, (str, int, float, bool, type(None))) else str(v)[:200]


def _sigmas(shift, n):  # the flow-match grid of n steps under a shift: k s / (1 + (k - 1) s)
    return [shift * x / (1 + (shift - 1) * x) for x in [1 - i / (n - 1) for i in range(n)]]
RAW = (FRAMES, HEIGHT * 3 // 2, WIDTH)  # the yuv420p frames of the whole clip
# width, height, frames of the clips that are not at job 411's: sa-d is the twin of the CPU reference (ref1227.py, the
# authors' code at 448x256, 124 frames, the same seed), sl-d its length at job 411's, ha-d a size between, f22a-d job
# 411's size at the shortest length (17n + 5 frames)
# f124a-d job 411's size at the CPU reference's length, sp-d the twin of the CPU reference's arm `plain`.
# The pipeline snaps every canvas to 768 on the short edge (job 456: 448x256 ran as 1344x768), so render() takes the
# snap out for these clips.
SIZES = {"sa-d": (448, 256, 124), "sl-d": (448, 256, 158), "ha-d": (896, 512, 124), "f22a-d": (1344, 768, 22),
         "f124a-d": (1344, 768, 124), "sp-d": (448, 256, 124), "hp-d": (896, 512, 158), "ap-d": (1344, 768, 124), "mp-d": (1152, 640, 158),
         "bm-d": (1344, 768, 141), "bl-e": (1344, 768, 158), "ap-e": (1344, 768, 124), "bm-e": (1344, 768, 141)}
SEEDS = {"bl-e": 45, "ap-e": 45, "bm-e": 45}  # task 1305: every other clip is seed 44


def _size(token):
    return SIZES.get(token, (WIDTH, HEIGHT, FRAMES))


def _seed(token):
    return SEEDS.get(token, SEED)


def _raw(token):
    w, h, f = _size(token)
    return (f, h * 3 // 2, w)


SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE",
            "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_FIRST_LATENT_HOLD")
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "references=", "keyframe", "prompt encode", "ignored", "T1306", "low-res", "lowres", "LoFi", "fidelity",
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


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _noise(x):
    return None if x is None else hashlib.sha256(x.float().numpy().tobytes()).hexdigest()[:16]


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def _try(read):
    try:
        return read()
    except Exception as e:
        return f"unknown: {type(e).__name__}"


def _applied(pipeline):  # what the loaded transformer's first block holds
    try:
        b = pipeline._transformer.transformer_blocks[0]
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    return {key: str(_try(read))[:80] for key, read in (
        ("agmm_pins", lambda: b._ff1_pins is not None),
        ("use_fused_agmm", lambda: b.use_fused_agmm),
        ("ff1_fidelity", lambda: b.ff1_compute_kernel_config.math_fidelity),
        ("qkv_fidelity", lambda: b.attn.qkv_compute_kernel_config.math_fidelity),
        ("sdpa_fidelity", lambda: b.attn.sdpa_matmul_fidelity),
    )}


_STAGES = []


def _np(x):  # a host copy as float32 (bf16 values are exact in float32); a real copy: _denoise writes into video_rows
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        parts = [v for v in (_np(v) for v in x) if v is not None]
        return np.concatenate([v.reshape(-1, v.shape[-1]) for v in parts]) if parts else None
    return np.array(x.detach().cpu().float().numpy(), dtype=np.float32, copy=True)


class Stages:  # task 1288 part B: reads at fixed points of one request; every wrapper calls the original unchanged
    KEYS = ("_denoise_and_decode", "_before_step")

    def __init__(self, pipeline):
        self.p, self.st, self.err, self.n = pipeline, {}, [], {}
        self.inst = {k: pipeline.__dict__[k] for k in self.KEYS if k in pipeline.__dict__}
        self.enc0, self.dd0, self.before0 = pm.encode_references, pipeline._denoise_and_decode, pipeline._before_step
        _STAGES.append(self)

    def keep(self, name, fn):
        try:
            x = fn()
            if x is not None and name not in self.st:
                self.st[name] = x
        except Exception as e:  # a failed read is recorded, never raised into the request
            self.err.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")

    def dev(self, name, attr, width, count):  # a device tensor read back the way _denoise's own final readback does
        def read():
            if not self.n.get(count) or not self.n.get(width):
                return None
            x = pm.local_device_to_torch(getattr(self.p, attr).value)
            return _np(x.reshape(-1, self.n[width])[: self.n[count]])

        self.keep(name, read)

    def noise(self, out):  # from the driver's draw wrapper: (condition noise, video rows, audio rows) of the first draw
        if "noise-video" not in self.st:
            for k, x in zip(("noise-condition", "noise-video", "noise-audio"), out):
                self.keep(k, lambda x=x: _np(x))

    def step(self, k):  # from the driver's on_event at DenoiseStep k: the latents on the device after forward k
        self.dev(f"fwd{k}-video", "_tt_video", "video_c", "v")
        self.dev(f"fwd{k}-audio", "_tt_audio", "audio_c", "a")

    def install(self):
        def enc(*a, **kw):  # the clean encode of the reference pictures
            out = self.enc0(*a, **kw)
            self.keep("enc-video", lambda: _np(out[0]))
            self.keep("enc-audio", lambda: _np(out[1]))
            return out

        def dd(*a, **kw):  # the host rows as they enter the denoise: condition rows first (after the noise-aug)
            def counts():
                lay, v, au = kw["layout"], kw["video_rows"], kw["audio_rows"]
                c, ca = int(lay.num_condition_video_rows), int(lay.num_condition_audio_rows)
                self.n.update(cond=c, cond_a=ca, v=int(v.shape[0]) - c, a=int(au.shape[0]) - ca)
                self.n.update(video_c=int(v.shape[-1]), audio_c=int(au.shape[-1]))

            self.keep("counts", counts)
            self.keep("in-video", lambda: _np(kw["video_rows"]))
            self.keep("in-audio", lambda: _np(kw["audio_rows"]))
            # task 1305: the embeddings are a device tensor here; read back the way the pipeline itself does (pipeline_minimax_h3.py:1930)
            self.keep("prompt", lambda: _np(kw["prompt_embeds"] if isinstance(kw["prompt_embeds"], torch.Tensor)
                                            else pm.local_device_to_torch(kw["prompt_embeds"])))
            return self.dd0(*a, **kw)

        def before(*a, **kw):  # ahead of forward 1: what sits on the device
            if (a[1] if len(a) > 1 else kw.get("step")) == 0:
                self.dev("dev0-cond-video", "_tt_cond_video", "video_c", "cond")
                self.dev("dev0-cond-audio", "_tt_cond_audio", "audio_c", "cond_a")
                self.dev("dev0-video", "_tt_video", "video_c", "v")
                self.dev("dev0-audio", "_tt_audio", "audio_c", "a")
            return self.before0(*a, **kw)

        pm.encode_references, self.p._denoise_and_decode, self.p._before_step = enc, dd, before

    def restore(self):
        pm.encode_references = self.enc0
        for k in self.KEYS:
            self.p.__dict__.pop(k, None)
        self.p.__dict__.update(self.inst)

    def write(self, root, name):
        info = {"counts": dict(self.n), "errors": list(self.err), "arrays": {}}
        for k, x in self.st.items():
            tmp = root / f"{name}.st-{k}.tmp.npy"
            np.save(tmp, x)
            os.replace(tmp, root / f"{name}.st-{k}.npy")
            info["arrays"][k] = {"shape": list(x.shape), "sha256": hashlib.sha256(x.tobytes()).hexdigest()[:16],
                                 "mean": float(x.mean()), "finite": bool(np.isfinite(x).all())}
        return info


ARMS5 = ("twin", "cpu-text", "cpu-both")  # task 1305


def _hc(x):  # a host copy that keeps integer types (ids, tags, grids); floats as float32
    if x is None:
        return None
    t = x.detach().cpu() if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))
    return np.array(t.float().numpy() if t.is_floating_point() else t.long().numpy(), copy=True)


def _sp_rows(x, sp_axis):  # an SP-sharded device tensor as host rows: one shard per SP position, in order
    parts = {}
    for coord, t in zip(x.tensor_topology().mesh_coords(), ttnn.get_device_tensors(x), strict=True):
        k = tuple(coord)[sp_axis]
        if k not in parts:
            parts[k] = ttnn.to_torch(t)
    return torch.cat([parts[k] for k in sorted(parts)], dim=-2)


class Blocks:  # task 1306: forward 1's input to block 0 and each block's output, read to the host as the blocks run
    """Host reads only: no device op is added, so the render is the one job 643 made (checked on the state after
    forward 1). A block's output is read right after the block returns: later blocks may write its buffer again.
    Whole rows (all SP shards, all TP parts) as the device's bf16 bit patterns (int16); files appear whole or not at all."""

    HIDDEN = 5376

    def __init__(self, pipeline, root):
        self.p, self.root, self.tp, self.sp = pipeline, root, int(pipeline.tp_axis), int(pipeline.sp_axis)
        self.tr = pipeline._transformer
        self.index = {id(b): i for i, b in enumerate(self.tr.transformer_blocks)}
        self.saved, self.calls, self.armed, self.keep, self.seen, self.per = {}, 0, False, [], set(), None
        self.want, self.got, self.before0, self.had = False, False, None, False  # want: the next prologue call is forward 1's
        self.meta = {"job": JOB, "dir": str(root), "kept": [], "skipped": {}, "errors": [], "files": {}, "blocks": len(self.index),
                     "prologue_calls_before_step_1": None, "block_classes": sorted({type(b).__name__ for b in self.tr.transformer_blocks})}
        self.q, self.thread = queue.Queue(), None
        root.mkdir(parents=True, exist_ok=True)

    def _err(self, what, e):
        self.meta["errors"].append(f"{what}: {type(e).__name__}: {e}"[:400])
        logger.warning(f"T1306 blocks: {self.meta['errors'][-1]}")

    def _writer(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            name, a = item
            try:
                tmp = self.root / f".{name}.{os.getpid()}.tmp"
                with open(tmp, "wb") as f:
                    np.save(f, a, allow_pickle=False)
                os.replace(tmp, self.root / name)
                self.meta["files"][name] = {"shape": list(a.shape), "dtype": str(a.dtype)}
            except Exception as e:
                self._err(f"save {name}", e)

    def _put(self, stem, a, fresh=False):  # fresh: a file an earlier job wrote stays, this job's goes beside it
        name = f"{stem}.npy" if not (fresh and (self.root / f"{stem}.npy").exists()) else f"{stem}-job{JOB or 'x'}.npy"
        if self.thread is None:
            self.thread = threading.Thread(target=self._writer, daemon=True)
            self.thread.start()
        self.q.put((name, a))

    def _hidden(self, x):  # rows by SP position, channels by TP position, as the device's own bits
        coords = [tuple(c) for c in x.tensor_topology().mesh_coords()]
        parts = ttnn.get_device_tensors(x)
        assert len(coords) == len(parts), (len(coords), len(parts))
        n_tp, n_sp = 1 + max(c[self.tp] for c in coords), 1 + max(c[self.sp] for c in coords)
        bits = x.dtype == ttnn.bfloat16
        out = info = None
        for c, t in zip(coords, parts):
            if info is not None and not info["tp_fractured"] and c[self.tp] != 0:
                continue  # replicated over TP: one copy
            h = ttnn.to_torch(t)
            if out is None:
                n, w = int(h.shape[-2]), int(h.shape[-1])
                frac = w * n_tp == self.HIDDEN
                info = {"device_shape": [int(v) for v in h.shape], "torch_dtype": str(h.dtype), "ttnn_dtype": str(x.dtype), "n_tp": n_tp,
                        "n_sp": n_sp, "tp_axis": self.tp, "sp_axis": self.sp, "tp_fractured": frac, "first_coord": list(c),
                        "saved_as": "bf16 bit patterns (int16)" if bits else "float32"}
                out = np.empty((n_sp * n, w * (n_tp if frac else 1)), dtype=np.int16 if bits else np.float32)
            h = h.reshape(n, w)
            a = h.to(torch.bfloat16).contiguous().view(torch.int16).numpy() if bits else h.float().numpy()
            i, j = c[self.sp], (c[self.tp] if info["tp_fractured"] else 0)
            out[i * n : (i + 1) * n, j * w : (j + 1) * w] = a
        return out, info

    def _sp_last(self, x):  # an SP-sharded index tensor, joined along its last axis
        parts = {}
        for c, t in zip(x.tensor_topology().mesh_coords(), ttnn.get_device_tensors(x), strict=True):
            k = tuple(c)[self.sp]
            if k not in parts:
                parts[k] = ttnn.to_torch(t).reshape(-1).long()
        return torch.cat([parts[k] for k in sorted(parts)]).numpy()

    def layout(self, layout, text_token_tags):  # the request's packed layout, from the host (pack's first call)
        if "layout" in self.meta:
            return
        try:
            self.meta["layout"] = {"sequence_length": int(layout.sequence_length), "text_tokens": int(text_token_tags.shape[0]),
                                   "num_condition_video_rows": int(layout.num_condition_video_rows),
                                   "num_condition_audio_rows": int(layout.num_condition_audio_rows)}
            for k in ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices"):
                self._put(f"layout-{k}", _hc(getattr(layout, k)), fresh=True)
        except Exception as e:
            self._err("layout", e)

    def _inputs(self, this, out):
        hidden, carry = out
        if this is not self.tr:
            self.tr, self.index = this, {id(b): i for i, b in enumerate(this.transformer_blocks)}
            self.meta["transformer_changed"] = True
        t0 = time.perf_counter()
        e, info = self._hidden(hidden)
        cost = time.perf_counter() - t0
        self._put("E", e, fresh=True)
        self.meta["hidden"] = info
        logical_n, temb, adaln, cos, sin = carry.stack_args[:5]
        f32 = lambda t: np.array(t.float().numpy(), dtype=np.float32, copy=True)
        small = {
            "T": lambda: f32(ttnn.to_torch(ttnn.get_device_tensors(temb)[0])),
            "T-last-device": lambda: f32(ttnn.to_torch(ttnn.get_device_tensors(temb)[-1])),
            "rope_cos": lambda: f32(_sp_rows(cos, self.sp)),
            "rope_sin": lambda: f32(_sp_rows(sin, self.sp)),
            "adaln_idx": lambda: self._sp_last(adaln),
            "logical_n": lambda: ttnn.to_torch(ttnn.get_device_tensors(logical_n)[0]).reshape(-1).long().numpy(),
            "timestep": lambda: f32(pm.local_device_to_torch(self.p._tt_timestep.value)),
        }
        for k, fn in small.items():
            try:
                self._put(k, np.ascontiguousarray(fn()), fresh=True)
            except Exception as e2:
                self._err(k, e2)
        self.meta["adaln_slot_roles"] = _try(lambda: list(self.p.adaln_slot_roles))
        self.meta["modality_num"] = _try(lambda: int(pm.MINIMAX_H3_MODALITY_NUM))
        self.meta["rope"] = _try(lambda: {"head_dim": int(self.tr.transformer_blocks[0].attn.head_dim)})
        # which blocks this job keeps: all that are not on disk yet if they fit, else an even spread of them (first and last in)
        missing = [k for k in range(len(self.index)) if not (self.root / f"B{k:02d}.npy").exists()]
        self.per = cost * 1.3 + 0.5
        n_fit, m = int((DEADLINE - time.time() - RESERVE) // self.per), len(missing)
        if n_fit >= m or m <= 2:
            keep = missing
        else:
            n = max(n_fit, 2)
            keep = sorted({missing[round(i * (m - 1) / (n - 1))] for i in range(n)})
        self.keep, self.armed = keep, bool(keep)
        self.meta.update(missing_at_start=missing, keep=keep, fit={"blocks_that_fit": n_fit, "missing": m})
        logger.info(f"T1306 blocks: E read {info['device_shape']} x {info['n_sp']} SP x {info['n_tp']} TP ({info['saved_as']}); "
                    f"{m} blocks not on disk, {n_fit} fit before the job's limit, keeping {len(keep)}")

    def _block(self, k, out):
        if k in self.seen:
            self.meta.setdefault("called_again", []).append(k)
            return
        self.seen.add(k)
        if k not in self.keep:
            return
        last = k == self.keep[-1]
        left = DEADLINE - time.time() - RESERVE
        if left < (self.per if last else 2 * self.per):  # an inner block gives way so the last one still fits
            self.meta["skipped"][str(k)] = "no time left before the job's limit"
        else:
            a, _ = self._hidden(out[0] if isinstance(out, (tuple, list)) else out)
            self._put(f"B{k:02d}", a)
            self.meta["kept"].append(k)
        if last:
            self.armed = False

    def install(self):
        me = self
        own = lambda obj, name: next(c for c in type(obj).__mro__ if name in c.__dict__)
        self.saved = {(own(self.tr, "prologue"), "prologue"): None}
        for b in self.tr.transformer_blocks:
            self.saved[(own(b, "forward"), "forward")] = None

        def wrap(cls, name, fn0):
            if name == "prologue":
                def prologue(this, *a, **kw):
                    out = fn0(this, *a, **kw)
                    me.calls += 1
                    if me.want:
                        me.want, me.got = False, True
                        me.meta["prologue_call_of_forward_1"] = me.calls
                        try:
                            me._inputs(this, out)
                        except Exception as e:
                            me._err("inputs", e)
                    return out
                return prologue

            def forward(this, *a, **kw):
                out = fn0(this, *a, **kw)
                k = me.index.get(id(this)) if me.armed else None
                if k is not None:
                    try:
                        me._block(k, out)
                    except Exception as e:
                        me._err(f"block {k}", e)
                return out
            return forward

        for cls, name in list(self.saved):
            self.saved[(cls, name)] = cls.__dict__[name]
            setattr(cls, name, wrap(cls, name, cls.__dict__[name]))
        self.meta["patched"] = sorted(f"{c.__name__}.{n}" for c, n in self.saved)
        self.had, self.before0 = "_before_step" in vars(self.p), self.p._before_step

        def before(transformer, step):  # the denoise loop calls this right before each forward: step 0 is forward 1
            if step == 0 and not me.got:
                me.want = True
            return me.before0(transformer, step)

        self.p._before_step = before

    def step(self, n):  # a denoise step ended: forward 1 is over at the first
        if n == 1:
            self.meta["prologue_calls_before_step_1"] = self.calls
            if self.armed:
                self.meta["armed_at_step_1"] = True
            self.armed = False

    def restore(self):
        for (cls, name), fn0 in self.saved.items():
            if fn0 is not None:
                setattr(cls, name, fn0)
        self.saved, self.armed, self.want = {}, False, False
        if self.before0 is not None:
            if self.had:
                self.p._before_step = self.before0
            else:
                vars(self.p).pop("_before_step", None)
            self.before0 = None

    def finish(self):  # every queued file is on disk (or its error recorded) before the clip's record is written
        if self.thread is not None:
            self.q.put(None)
            self.thread.join()
            self.thread = None
        self.meta["prologue_calls"], self.meta["forward_1_seen"] = self.calls, self.got
        self.meta["not_kept"] = [k for k in range(self.meta["blocks"]) if not (self.root / f"B{k:02d}.npy").exists()]
        try:
            _write_json = json.dumps(self.meta, indent=1, default=str)
            tmp = self.root / f".meta.{os.getpid()}.tmp"
            tmp.write_text(_write_json)
            os.replace(tmp, self.root / f"meta-job{JOB or 'x'}.json")
        except Exception as e:
            self._err("meta", e)
        logger.info(f"T1306 blocks: kept {len(self.meta['kept'])} this job, not on disk {self.meta['not_kept'] or 'none'}, "
                    f"prologue calls {self.calls} ({self.meta['prologue_calls_before_step_1']} before step 1), errors {len(self.meta['errors'])}")
        return self.meta


class Stages5(Stages):  # task 1305: arm twin saves each picture-conditioning stage; the cpu arms take the CPU's inputs
    KEYS2 = ("_build_ref2va_presentation", "encode_prompt", "_prepare_vision_tower", "_prepare_text_encoder")

    def __init__(self, pipeline, arm):
        super().__init__(pipeline)
        self.arm, self.swap, self.wrapped = arm, {}, []
        self.inst2 = {k: pipeline.__dict__[k] for k in self.KEYS2 if k in pipeline.__dict__}
        self.pres0, self.ep0 = pipeline._build_ref2va_presentation, pipeline.encode_prompt
        self.pvt0, self.pte0 = pipeline._prepare_vision_tower, pipeline._prepare_text_encoder
        self.pad0, self.mrope0, self.runs0 = pm.pad_patches_for_sp, pm.mrope_position_ids, pm.vision_token_runs

    def real(self, x):  # the rows of the presentation itself: the device pads it to a ladder rung
        n = len(self.st["pres-tags"]) if "pres-tags" in self.st else None
        x = x.reshape(-1, x.shape[-1])
        return x if n is None else x[:n]

    def install(self):
        super().install()
        arm = self.arm

        def ep(*a, **kw):  # the encode's own return; on the cpu arms the CPU's rows go in place of the device's
            out, tags = self.ep0(*a, **kw)
            self.keep("tags", lambda: _hc(tags))
            if arm == "twin":
                return out, tags
            # a failure from here on is raised: the clip fails and is recorded, never kept under the arm's name
            own = pm.local_device_to_torch(out).float()
            self.keep("prompt-own", lambda: _np(own))
            cpu = torch.from_numpy(np.load(CPU_DIR / "cpu-prompt.npy", allow_pickle=False))
            cpu_tags = torch.from_numpy(np.load(CPU_DIR / "cpu-tags.npy", allow_pickle=False))
            n, host = int(cpu.shape[0]), own.clone().reshape(-1, own.shape[-1])
            if int(tags.shape[0]) != n or host.shape[0] < n or host.shape[1] != cpu.shape[1]:
                raise RuntimeError(f"T1306 the CPU rows {tuple(cpu.shape)} do not fit: device tags {tuple(tags.shape)}, rows {tuple(own.shape)}")
            same = bool(torch.equal(tags.detach().cpu().long(), cpu_tags.long()))
            host[:n] = cpu.to(host.dtype)  # the padding rows past the presentation stay the device's own
            new = pm.bf16_tensor(host.reshape(tuple(out.shape)), device=self.p.mesh_device)
            ttnn.deallocate(out)
            self.swap["prompt"] = {"rows": n, "of": int(host.shape[0]), "shape": [int(v) for v in new.shape], "tags_equal": same}
            return new, (tags if same else cpu_tags.to(tags.dtype))

        self.p.encode_prompt = ep
        if arm == "cpu-both":
            inner = pm.encode_references  # the base wrapper: it still saves the device's own clean encode

            def enc2(*a, **kw):  # the CPU's clean picture latents in place of the device's
                out = inner(*a, **kw)
                cpu = torch.from_numpy(np.load(CPU_DIR / "cpu-enc.npy", allow_pickle=False))
                if not isinstance(out[0], torch.Tensor) or tuple(cpu.shape) != tuple(out[0].shape):
                    raise RuntimeError(f"T1306 the CPU picture latents {tuple(cpu.shape)} do not fit the device's {type(out[0]).__name__}")
                self.swap["enc"] = {"shape": [int(v) for v in cpu.shape], "dtype": str(out[0].dtype)}
                return (cpu.to(out[0].dtype), *out[1:])

            pm.encode_references = enc2
        if arm != "twin":
            return

        def pres(*a, **kw):  # token ids, tags, type ids, the pixels entering the tower and their grid
            out = self.pres0(*a, **kw)
            for k, x in zip(("pres-input-ids", "pres-tags", "pres-type-ids", "pixels", "grid-thw"), out):
                self.keep(k, lambda x=x: _hc(x))
            return out

        def pad(*a, **kw):  # patches, position embeds, rope and window bounds as they go to the tower (padded for SP)
            out = self.pad0(*a, **kw)
            self.keep("pad-patches", lambda: _hc(out[0]))
            self.keep("tower-pos", lambda: _hc(out[1]))
            self.keep("tower-pos-in", lambda: _hc(a[1]))
            self.keep("tower-rope-cos", lambda: _hc(out[2][0]))
            self.keep("tower-rope-sin", lambda: _hc(out[2][1]))
            self.keep("tower-cu", lambda: np.asarray([int(v) for v in out[3]], dtype=np.int64))
            self.keep("tower-cu-in", lambda: np.asarray([int(v) for v in a[3]], dtype=np.int64))
            self.keep("tower-logical", lambda: np.asarray([int(out[4]), int(kw.get("sp_factor") or 0), int(kw.get("pad_to") or 0)], dtype=np.int64))
            return out

        def mrope(*a, **kw):  # the decoder's position ids
            out = self.mrope0(*a, **kw)
            self.keep("pos-ids", lambda: _hc(out))
            return out

        def runs(*a, **kw):  # where the picture rows sit in the presentation: (start, length) per run
            out = self.runs0(*a, **kw)
            self.keep("runs", lambda: np.asarray([[int(v) for v in r] for r in out], dtype=np.int64))
            return out

        def pvt(*a, **kw):
            tower = self.pvt0(*a, **kw)
            if "forward" not in tower.__dict__:
                f0 = tower.forward

                def fwd(*fa, **fk):  # the tower's merged tokens and its three deepstack features (every device holds all tokens)
                    merged, deep = f0(*fa, **fk)
                    self.keep("tower-merged", lambda: _np(pm.local_device_to_torch(merged)))
                    for i, d in enumerate(deep):
                        self.keep(f"tower-deep{i}", lambda d=d: _np(pm.local_device_to_torch(d)))
                    return merged, deep

                tower.__dict__["forward"] = fwd
                self.wrapped.append((tower, "forward"))
            return tower

        def pte(*a, **kw):
            enc = self.pte0(*a, **kw)
            if "merge_vision" not in enc.__dict__:
                m0 = enc.merge_vision

                def mv(*ma, **mk):  # the decoder's input rows with the tower's tokens in place, and the rows added after layers 0 to 2
                    merged, deep = m0(*ma, **mk)
                    self.keep("merge-out", lambda: self.real(_np(_sp_rows(merged, self.p.sp_axis))))
                    for i, d in enumerate(deep):
                        self.keep(f"merge-deep{i}", lambda d=d: self.real(_np(_sp_rows(d, self.p.sp_axis))))
                    return merged, deep

                enc.__dict__["merge_vision"] = mv
                self.wrapped.append((enc, "merge_vision"))
            return enc

        self.p._build_ref2va_presentation, self.p._prepare_vision_tower, self.p._prepare_text_encoder = pres, pvt, pte
        pm.pad_patches_for_sp, pm.mrope_position_ids, pm.vision_token_runs = pad, mrope, runs

    def restore(self):
        super().restore()
        pm.pad_patches_for_sp, pm.mrope_position_ids, pm.vision_token_runs = self.pad0, self.mrope0, self.runs0
        for obj, name in self.wrapped:
            obj.__dict__.pop(name, None)
        self.wrapped = []
        for k in self.KEYS2:
            self.p.__dict__.pop(k, None)
        self.p.__dict__.update(self.inst2)

    def write(self, root, name):
        info = super().write(root, name)
        info["arm"], info["swap"] = self.arm, dict(self.swap)
        return info


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1306(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1306_CASES"]))
    assert PLAN and ADAPTER and all(t in CLIPS for t in PLAN + OPT), (PLAN, OPT, ADAPTER)
    for k in (*SOL_KEYS, "H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH",
              "MINIMAX_H3_VIDEO_SHIFT", "MINIMAX_H3_AUDIO_SHIFT"):
        assert k in SET or k not in os.environ, f"{k}={os.environ[k]!r}: a switch the runner (T1306_SET) does not name"

    def name_of(token):
        return f"{LABEL}-{token}-s{_seed(token)}"

    def kept(token):
        yuv, meta = ROOT / f"{name_of(token)}.yuv", ROOT / f"{name_of(token)}.json"
        return meta.exists() and yuv.exists() and yuv.stat().st_size == int(np.prod(_raw(token)))

    if all(kept(t) for t in PLAN):
        (ROOT / "done").write_text(f"{JOB}\n")
        logger.info(f"T1306 {PLAN} are kept already: nothing rendered")
        return
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1306_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's leaf is links into another owner's cache: read it, never write there
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes 280-450 s and would write a 63 G leaf
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1306 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1306 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae"), task="ref2va",
        vae_output_type="yuv420", warmup=False, lora_path=ADAPTER, lora_strength=1.0, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT,
        **({"bucket_denoise": False, "trace_audio": False, "dit_fsdp": None} if MAIN else {}))  # MAIN: job 514's kwargs
    if not MAIN:
        pipeline.trace_audio, pipeline._warming_audio_trace = False, True  # as task 1115's ref2va jobs: the audio decode runs eagerly
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    loaded = {
        "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "transformer_cache": cached or None, "dit_weight_mode": _try(pipeline._dit_weight_mode), "task": _try(lambda: pipeline.task),
        "trace_denoise": pipeline.trace_denoise, "requested_sol": str(pipeline._requested_sol_schedule()),
        "sol_preset": _try(pipeline._sol_preset), "keyframe_noise_aug": str(getattr(pm, "MINIMAX_H3_KEYFRAME_NOISE_AUG", None)),
        "vae_encoder_dtype": str(vae.dtype), "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift,
        "applied": _applied(pipeline), "adaln_curve": _try(lambda: bool(getattr(pipeline._transformer, "adaln_curve", False))),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())), "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
        "main_kwargs": MAIN, "attrs": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
    }
    _append("setup.jsonl", {"kind": "load", **loaded, "adapter": ADAPTER, "switches": switches, "host": _host()})
    logger.info(f"T1306 load {load_s} s, weights {str(weights)[:12]}, preset {loaded['sol_preset']}, requested sol {loaded['requested_sol']}")
    assert str(weights).startswith(DIGEST) and getattr(pipeline, "transformer_file", None) is None, (weights, DIGEST)
    assert (pipeline.video_shift, pipeline.audio_shift) == (VIDEO_SHIFT, AUDIO_SHIFT), (pipeline.video_shift, pipeline.audio_shift)

    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    pack0, decode0 = pm.build_ref2va_packed_sequence, pipeline._decode_video
    stopped, asked = [], FORWARDS + 1  # serving: an adapter's forwards plus one (h3.turbo_steps)
    need = 90.0  # one clip with its first-request compiles (job 411: 52 s)

    def render(token):
        NAME, (CASE, plain, dense), SEED = name_of(token), CLIPS[token], _seed(token)  # SEED: this clip's (task 1305)
        case = cases[CASE]
        (WIDTH, HEIGHT, FRAMES), RAW = _size(token), _raw(token)  # this clip's, in place of job 411's
        both = plain == "both"
        files = [(None, case["first"]), (None, case["last"])] if both else [(None, case[plain])] if plain else []
        anchored = token not in PLAIN_ONLY
        files += [(a, case[a]) for a in ("first", "last")] if anchored else []
        pictures = []
        for anchor, path in files:
            with Image.open(path) as im:
                # an anchor at the clip's size: the pipeline does not resample it
                assert anchor is None or im.size == (WIDTH, HEIGHT), f"{path}: {im.size}"
                pictures.append(im.convert("RGB"))
        n_plain = 2 if both else 1 if plain else 0
        req, held, steps, marks, lines = {}, {}, [], {}, []
        stages = Stages5(pipeline, token) if token in ARMS5 else (Stages(pipeline) if token == "fp-d" else None)
        saver = Blocks(pipeline, BLOCKS_DIR) if BLOCKS_DIR is not None and token == "cpu-both" else None  # task 1306

        def build(num_inference_steps):
            scheduler, audio_scheduler = build0(num_inference_steps)
            req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
            req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
            return scheduler, audio_scheduler

        def draw(generator, **kw):  # native order: every picture's conditioning noise first, then video, then audio
            shapes = [tuple(s) for s in kw.get("condition_latent_shapes", ())]
            out = draw0(generator, **kw)
            if stages:
                stages.noise(out)
            if token in SIZES:  # the draw itself, to set beside the CPU reference's (noisecpu1227.py)
                held["noise"] = [None if x is None else x.detach().cpu().float().numpy() for x in out[:2]]
            note = {"condition": _try(lambda: _noise(out[0])), "video": _noise(out[1]), "audio": _noise(out[2]),
                    "condition_shapes": [list(s) for s in shapes]}
            if n_plain and not both:  # held: job 411's draw for the anchors, video and audio; the plain picture's noise of its own
                base = draw0(torch.Generator().manual_seed(SEED),
                             **{**kw, "condition_latent_shapes": tuple(shapes[n_plain:]) if anchored else ANCHOR_SHAPES})
                extra = pm.keyframe_condition_noise(shapes[:n_plain], kw["latent_channels"], kw["patch_size"],
                                                    generator=torch.Generator().manual_seed(SEED + 1000003))
                held_out = (torch.cat([extra, base[0]]) if anchored else extra, base[1], base[2])
                assert all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(held_out, out)), "held noise shapes"
                note = {"native": note, "held": True, "anchors_used": anchored, "plain": _noise(extra), "condition": _noise(base[0]), "video": _noise(base[1]),
                        "audio": _noise(base[2]), "condition_shapes": note["condition_shapes"]}
                out = held_out
            req.setdefault("noise_sha256", []).append(note)
            return out

        def dense_step(step, first_stage=False, **kw):
            out = dense0(step, first_stage, **kw)
            req.setdefault("dense_steps", []).append(bool(out))
            req.setdefault("first_stage", []).append(bool(first_stage))
            return out

        def pack(text_token_tags, references, *args, **kw):  # where each picture's rows sit: time, and the grid's corners
            layout = pack0(text_token_tags, references, *args, **kw)
            if saver:
                saver.layout(layout, text_token_tags)
            try:
                pos, cursor, blocks = layout.position_ids, int(text_token_tags.shape[0]), []
                for r in references:
                    rows = pos[cursor : cursor + r.num_video_rows]
                    blocks.append({"anchor": getattr(r, "anchor", None), "latent": [r.latent_height, r.latent_width], "rows": r.num_video_rows,
                                   "time": sorted({round(float(x), 4) for x in rows[:, 0]}),
                                   "hw": [round(float(x), 4) for x in (rows[0, 1], rows[0, 2], rows[-1, 1], rows[-1, 2])]})
                    cursor += r.num_video_rows
                video = pos[layout.video_indices[layout.num_condition_video_rows :]]  # the generated video rows
                req["packed"] = {"text_tokens": int(text_token_tags.shape[0]), "sequence_length": int(layout.sequence_length), "pictures": blocks,
                                 "target_time": [round(float(video[0, 0]), 4), round(float(video[-1, 0]), 4)],
                                 "target_hw": [round(float(x), 4) for x in (video[0, 1], video[0, 2], video[-1, 1], video[-1, 2])]}
            except Exception as e:
                req["packed_error"] = f"{type(e).__name__}: {e}"[:300]
            return layout

        def decode(vae_, rows, *args, **kw):
            held["rows"] = rows
            req["decode_geometry"] = _try(lambda: [int(x) for x in args[:4]])  # latent frames, height, width, condition rows
            return decode0(vae_, rows, *args, **kw)

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                if stages:
                    stages.step(len(steps))
                if saver:
                    saver.step(len(steps))
                if stages and len(steps) == 1:  # forward 1's state on disk now: the check against job 643 survives a job cut later
                    early = _try(lambda: len(stages.write(ROOT, NAME)["arrays"]))
                    logger.info(f"T1306 stage files after forward 1: {early}")
                _append("progress.jsonl", {"name": NAME, "step": len(steps), "step_s": round(now - last_t, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
        pm.build_ref2va_packed_sequence, pipeline._decode_video = pack, decode
        if stages:
            stages.install()
        if saver:
            saver.install()
        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        vae.last_decode_profile = None
        host, asked_schedule = _host(), pipeline._requested_sol_schedule()
        references = [MiniMaxH3Reference(image=p) for p in pictures[:n_plain]]
        references += [MiniMaxH3Reference(image=p, anchor=a) for p, a in zip(pictures[n_plain:], ("first", "last"))]
        error = out = None
        if dense and not MAIN:
            os.environ[policy.SOL_DENSE_JOB_ENV] = "1"  # read per request (pipeline._is_sol_dense_step)
        if token in SIZES:  # this clip's own canvas, not the 768 one the pipeline would snap it to
            pipeline._resolve_explicit_canvas = lambda h, w: (h, w)
        if token in SHIFTS:  # read by _build_schedulers on each request; put back in the finally below
            pipeline.video_shift = SHIFTS[token]
        t = time.perf_counter()
        try:
            out = pipeline(case["video_prompt"], seed=SEED, on_event=on_event, num_inference_steps=asked,
                           num_frames=FRAMES, height=HEIGHT, width=WIDTH, references=references)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            os.environ.pop(policy.SOL_DENSE_JOB_ENV, None)
            pipeline.__dict__.pop("_resolve_explicit_canvas", None)
            pipeline.video_shift = VIDEO_SHIFT
            logger.remove(sink)
            schedule = getattr(pipeline, "_sol_schedule", None)
            pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
            pm.build_ref2va_packed_sequence, pipeline._decode_video = pack0, decode0
            if saver:  # installed last, put back first: its _before_step wraps the stages' one
                saver.restore()
                saver.finish()
            if stages:
                stages.restore()
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines if "low-res first stage" in x), None)
        n_low = int(low.group(1)) if low else 0
        if schedule is None:
            pattern = "L" * n_low + "d" * (FORWARDS - n_low)
        else:
            pattern = "".join("L" if fs else "d" if f else "s" for f, fs in zip(flags[-FORWARDS:], first[-FORWARDS:]))
        rec = {
            "name": NAME, "token": token, "case": CASE, "seconds": SECONDS if token not in SIZES else round(FRAMES / 24, 2), "seed": SEED, "forwards": FORWARDS, "num_inference_steps": asked,
            "kind": ("reference mode: " + ("the first and the last picture as two plain references, " if both else f"a plain reference picture ({plain}), then " if plain else "") + ("two anchored picture references (first, last)" if anchored else "no anchored picture (serving's 12-02 packing)") + ", no image= / last_image="),
            "model": "h3-fast-r2v: MiniMax H3 transformer_ref (task ref2va) + LightX2V ref2v 4-step adapter", "size": f"{WIDTH}x{HEIGHT}",
            "frames": FRAMES, "prompt_sha256": case["sha256"][:12], "prompt_chars": case["chars"],
            "adapter": ADAPTER, "adapter_sha256": str(weights)[:12], "adapter_strength": pipeline.lora_strength,
            "references": [{"anchor": a, "file": f, "size": list(p.size), "sha256": _sha(np.asarray(p))} for (a, f), p in zip(files, pictures)],
            "dense_job": dense, "arm_env": {**{k: os.environ.get(k) for k in SET}, **({policy.SOL_DENSE_JOB_ENV: "1 (this request)"} if dense and not MAIN else {})},
            "switches": switches, **loaded,
            "video_shift_request": SHIFTS.get(token, VIDEO_SHIFT), "audio_shift_request": AUDIO_SHIFT,
            "pattern_ran": pattern, "lowres_forwards": n_low, "lowres_latent": low.group(3) if low else None,
            "sol_schedule": str(schedule), "sol_asked": str(asked_schedule), "sol_key": str(getattr(pipeline, "_sol_key", None)),
            **req,
            "step_cache_log": [x for x in lines if "step cache" in x][:4],
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host,
            "first_frame_pin": "none: serving pins and fades only a job with image= (ltx_server/h3.py:1466, 1532-1533)",
            "log": lines[:80],
        }
        anchors = [b.get("anchor") for b in (req.get("packed") or {}).get("pictures", [])]
        noise = (req.get("noise_sha256") or [{}])[0]
        checks = [
            (len(steps) == FORWARDS, f"{len(steps)} forwards ran, not {FORWARDS}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (pattern == ("dddd" if dense else "ddss"), f"pattern {pattern!r}, wanted {'dddd' if dense else 'ddss'}"),
            (list(map(str, anchors)) == ["None"] * n_plain + (["first", "last"] if anchored else []), f"packed pictures' anchors {anchors} ({req.get('packed_error')})"),
            (token in SIZES or all(noise.get(k) == v for k, v in JOB411.items()), f"noise {noise} is not job 411's {JOB411}"),
            (len(req.get("video_sigmas", [])) == asked and all(abs(a - b) < 2e-4 for a, b in zip(req["video_sigmas"], _sigmas(SHIFTS.get(token, VIDEO_SHIFT), asked))),
             f"video sigmas {req.get('video_sigmas')} are not shift {SHIFTS.get(token, VIDEO_SHIFT)}'s {[round(x, 5) for x in _sigmas(SHIFTS.get(token, VIDEO_SHIFT), asked)]}"),
            (len(req.get("audio_sigmas", [])) == asked and all(abs(a - b) < 2e-4 for a, b in zip(req["audio_sigmas"], _sigmas(AUDIO_SHIFT, asked))),
             f"audio sigmas {req.get('audio_sigmas')} are not shift {AUDIO_SHIFT}'s"),
        ]
        rec["warnings"] = [why for ok, why in checks if not ok]
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            _append("renders.jsonl", rec)
            raise error
        if "rows" in held:
            rows = held["rows"].detach().cpu().float().numpy()
            np.save(ROOT / f"{NAME}.rows.npy", rows)
            for part, x in zip(("condition", "video"), held.get("noise", ())):
                if x is not None:
                    np.save(ROOT / f"{NAME}.noise-{part}.npy", x)
            rec["latent_sha256"], rec["latent_shape"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16], list(rows.shape)
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        assert frames.shape == RAW and frames.dtype == np.uint8, (frames.shape, frames.dtype)
        frames.tofile(ROOT / f"{NAME}.yuv.tmp")
        os.replace(ROOT / f"{NAME}.yuv.tmp", ROOT / f"{NAME}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype), "pix_fmt": "yuv420p"}
        rec["crc32"] = f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"
        luma = frames[:, :HEIGHT].reshape(FRAMES, -1).mean(axis=1)  # a first look only: the measure is luma1227.py's
        rec["luma_first_look"] = {"frame0": round(float(luma[0]), 2), "min": round(float(luma.min()), 2), "at": int(luma.argmin()),
                                  "last": round(float(luma[-1]), 2), "under_0.85": int((luma < 0.85 * luma[0]).sum())}
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{NAME}.aud.npy", wave)
        rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
        if stages:
            rec["stages"] = stages.write(ROOT, NAME)
        if saver:
            rec["blocks"] = saver.meta
        rec["save_s"] = round(time.perf_counter() - end, 2)
        _append("renders.jsonl", rec)
        keep = {k: v for k, v in rec.items() if k != "log"}
        keep["attention_log"] = [x for x in lines if "attention: " in x or "low-res" in x or "LoFi" in x][:8]
        _write(f"{NAME}.json", keep)
        logger.info(f"T1306 kept {NAME}: {rec['render_s']} s, steps {rec['step_s']}, pattern {pattern}, schedule {schedule}, "
                    f"noise {noise}, latent {rec.get('latent_sha256')}, luma {rec['luma_first_look']}, warnings {rec['warnings'] or 'none'}")

    failed = []  # a clip that fails is recorded (renders.jsonl) and the next one runs; a failed plan clip fails the test at its end
    try:
        for token in PLAN + OPT:
            if kept(token):
                continue
            if time.time() + need > DEADLINE:
                if token in PLAN:
                    stopped.append(f"{name_of(token)}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
                    logger.warning(f"T1306 out of time: {stopped[-1]}")
                break
            try:
                render(token)
            except Exception as e:
                failed.append((token, e))
                _append("setup.jsonl", {"kind": "clip failed", "token": token, "error": f"{type(e).__name__}: {e}"[:800]})
                logger.warning(f"T1306 clip {name_of(token)} failed, the next one runs: {type(e).__name__}: {str(e)[:300]}")
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1306 stopped by a signal: what is kept stays")
    missing = [name_of(t) for t in PLAN if not kept(t)]
    if not missing:
        (ROOT / "done").write_text(f"{JOB}\n")
    else:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {' '.join(missing)}\n")
    logger.info(f"T1306 job over: missing {missing or 'none'}, stopped {stopped or 'no'}, failed {[t for t, _ in failed] or 'none'}")
    for token, e in failed:
        if token in PLAN:
            raise e
