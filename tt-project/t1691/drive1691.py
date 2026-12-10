# READY1691
"""drive1678.py: task 1678's device run on lane yyz2-d30u08 (job1678.sh starts it; one arm = one process).
A copy of tt-project/t1663/drive1663.py (names T1663_* -> T1691_*) with these changes only:
  - one job (1663's j2: LightX2V ref2v, references + first + last, seed 44), one arm named by T1691_ARM
    (arm-S or arm-O); the name changes no number. Never converts weights: a cache miss stops the run.
  - the arm ends after forward 1: x00.pt and v00.pt are saved as 1663 saves them, then no forward, no decode.
  - twin.json: x00/v00 against the twin's (T1691_TWIN), bit for bit. Never fails the run.
  - blocks/: forward 1's joint stream entering block 0 and after each block (class Blocks, from task 1306's
    drive_t1306.py): host reads only. T1691_BLOCKS=0 switches it off; T1691_BLOCKS_BUDGET caps its seconds.
Below: task 1524's own description.


Question: where does frame 0 of a clip lose luma against its start picture when the clip has references or a first
and a last frame. Case ex4 (chat-int's mode matrix), seed 44, 10 s = 243 frames, 1344x768, base MiniMax H3 only.
  j1  LightX2V fl2v v1.3 (task t2va, transformer, shifts 6 / 3, 4 forwards):  lx-fl (first + last), lx-f (first only)
  j2  LightX2V ref2v v1.0 (task ref2va, transformer_ref, shifts 12 / 3, 4 forwards):
      lxr-rfl (sheet + first + last anchors), lxr-fl (the two anchors only), lxr-rf (sheet + first anchor)
  j3  HyperFlow 8 step v1.0 (task ref2va, transformer_ref, sharded weights, shifts 12 / 3, 8 forwards): hfr-rfl, hfr-fl
Pictures and prompts as serving's matrix sends them: j1 cover-crops first/last to 1344x768 and sends the text after
"Generated video:"; a sheet arm sends the whole pictures and the lock line + the whole text; an arm with anchors and no
sheet is not a serving cell: whole pictures, the text after "Generated video:".
Same noise: every arm's video and audio rows are the draw of seed 44 with no condition ahead of it (the pipeline draws
the conditions' noise first, which would shift the video noise with the layout); each condition's noise has its own
seed by name (first, last, sheet), so a picture has the same noise in every arm and job.
Each arm saves to <root>/<arm>/ (hooks on this side only, nothing under models/ is changed):
  anchors.pt / anchors.json   the encoded pictures' rows, clean (before the 0.999 noise mix), by name
  rows.pt                     the rows handed to _decode_video, with the count of condition rows
  frames.yuv                  the decode's frames, planar yuv420 (frames, height*3/2, width) uint8, written whole
  swap0.yuv                   frames 0-24 of a second decode whose target latent frame 0 is the first picture's clean rows
  arm.json                    written last: the arm is kept (a later run skips it)
Wall-clock per stage is logged for budgeting only. A SIGTERM ends the job cleanly (file `stopped`); the next run goes on.
"""
import hashlib
import json
import math
import os
import queue
import re
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401  (the build's library must load before the pipeline's modules)
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ.get("T1691_ROOT", "/mnt/raid/smarton/fasth3-d30u08/out/t1691"))
JOB = "j2"  # the key of JOBS below (task 1663's job 2: LightX2V ref2v), unchanged
ARM = os.environ.get("T1691_ARM", "arm-S")
assert ARM in ("arm-S", "arm-F", "arm-P", "arm-Pc", "arm-H1", "arm-H2", "arm-H3"), ARM
# t1691: the settings without a switch, patched on the built objects right before forward 1 (no tree change).
#   sdpa: fp32 accumulation in the attention product (the fidelity in force moves to the compute config, task 1196's way)
#   out:  the attention's to_out at HiFi4 without approx mode
#   ff:   ff2, the modulation projection and the modulation gathers at HiFi4 without approx mode
PATCH = [p for p in os.environ.get("T1691_PATCH", "").split(",") if p]
assert set(PATCH) <= {"sdpa", "out", "ff"}, PATCH
CHUNKS = tuple(int(c) for c in os.environ.get("T1691_CHUNKS", "").split(",") if c) or None  # the SDPA's (q, k), forced
assert CHUNKS is None or len(CHUNKS) == 2, CHUNKS
MEMORY = re.compile(r"out of memory|not enough|alloc|circular buffer|exceed|L1", re.I)
TWIN = Path(os.environ.get("T1691_TWIN", "/mnt/raid/smarton/fasth3-d30u08/out/t1663/lxr-fl"))  # read only
BLOCKS_ON = os.environ.get("T1691_BLOCKS", "1") != "0"
BLOCKS_BUDGET = float(os.environ.get("T1691_BLOCKS_BUDGET", "150") or 150)
BLOCKS_RESERVE = 30.0  # the block saver stops this long before the arm's deadline
DEADLINE = float(os.environ.get("T1691_DEADLINE", "0") or 0)
BROKER_JOB = os.environ.get("T1691_BROKER_JOB", "")
SHA = os.environ.get("T1691_SHA", "")
COLLECT = os.environ.get("T1691_COLLECT") == "1"
SWAP = os.environ.get("T1691_SWAP", "0") != "0"

EX = Path(os.environ.get("T1691_EX", "/mnt/raid/smarton/fasth3-d30u08/in/t1663"))  # task 1663's inputs, read only
A = os.environ.get("T1691_ADAPTERS", "/mnt/raid/smarton/fasth3-d30u08/models/lightx2v-h3-turbo/")
SEED, FRAMES, WIDTH, HEIGHT = 44, 243, 1344, 768
NOISE_SEEDS = {"first": SEED + 1000003, "last": SEED + 2000003, "sheet": SEED + 3000003}
LOCKLINE = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
BASE = ("text_encoder", "vae", "audio_vae")
ENC_ROWS = (34, 58, 62, 64)  # the reference's four huge rows of picture 1 (norms 15870 to 21631); ours has two (58, 64)
# arms: (name, layout, seconds that must be left before the deadline). layout letters: r sheet, f first, l last.
# steps None: the HyperFlow file's own grid (8 forwards), as task 1124's arm hf.
JOBS = {
    "j2": dict(model="LightX2V ref2v v1.0", task="ref2va", parts=("transformer_ref",) + BASE, fsdp=False, hyperflow=False,
               adapter=A + "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", video_shift=12.0, audio_shift=3.0,
               forwards=1, steps=5, arms=((ARM, "fl", 60),)),  # t1678: 1663's j2; the run ends after forward 1
}
ATTRS = ("task", "video_shift", "audio_shift", "coresident", "trace_denoise", "bucket_denoise", "dynamic_length",
         "trace_audio", "vae_output_type", "dit_fsdp", "max_sequence_length", "transformer_subfolder")
KEEP = ("text-only prompt", "anchors=", "canvas", "hyperflow", "turbo adapter", "chroma", "overlap", "Sol", "step cache",
        "skipped", "program cache misses", "keyframe", "reference", "resolved")


# Stop path (task 1663: the block of task 1588's drive_flash1588.py, proven on a galaxy by task 1639). A stop must
# end in the device close of the fixture's teardown, never in a kill: the handlers are set at import and only record
# until the test body arms them; the first stop also collapses the deadline; the job body's stop file is read by a
# thread and handed to the main thread without a kernel signal; SIGUSR1 dumps every thread's stack to the log.
_Term = KeyboardInterrupt
import _thread  # noqa: E402
import faulthandler  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

_STOP = {"why": None, "armed": False, "raised": 0.0, "at": []}
STOP_FILE = Path(os.environ.get("T1691_STOP_FILE") or (ROOT / "stop-request"))
RETRY_S = 0.5  # a stop that did not reach the test body is raised again after this long (job 464: 3 s lost 9 s)


def _term(signum, frame):
    global DEADLINE
    now = time.time()
    if _STOP["why"] is None:
        _STOP["why"] = f"signal {signum}"
        DEADLINE = 1.0  # t1678: 0 means `no deadline` in this driver; 1.0 leaves no time at every deadline check
    if _STOP["armed"] and now - _STOP["raised"] >= RETRY_S:
        _STOP["raised"] = now
        if frame is not None and len(_STOP["at"]) < 40:  # where each raise went in: the log names the ones that were lost
            _STOP["at"].append(f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}")
        raise KeyboardInterrupt(_STOP["why"])


def _watch_stop_file():
    while True:
        if STOP_FILE.exists() and (_STOP["why"] is None or _STOP["armed"]):
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:  # Python < 3.10: only SIGINT can be simulated
                _thread.interrupt_main()
            time.sleep(RETRY_S)
        time.sleep(0.1)


for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(_s, _term)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1})
faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
threading.Thread(target=_watch_stop_file, name="t1678-stop-file", daemon=True).start()


def _out():
    return ROOT / f"job-{ARM}"


def _append(name, rec):
    _out().mkdir(parents=True, exist_ok=True)
    with open(_out() / name, "a") as f:
        f.write(json.dumps({"t": time.strftime("%F %T"), "job": JOB, "broker_job": BROKER_JOB, **rec}) + "\n")


# Task 1663 (the block of task 1588's drive_flash1588.py, task 1467's resumable leaf writer). T1691_BUILD (on unless
# it is 0), for a lane whose weight cache has no transformer leaf: a missing leaf is converted and written here instead
# of refused. Each tensor goes to <leaf>.t1678-staging by a rename, a tensor already there is kept, and the write stops
# before the job's deadline (T1691_DEADLINE must be set), so the job ends by itself; the next job converts the weights
# again and goes on. The manifest and the leaf's rename are the tree's.
cache = pm.cache
BUILD = False  # t1678: never converts, never writes a leaf (as 1663 with its build switch off)
_PUBLISH_TREE = cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    import shutil

    if _save_overridden(tt_model):
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("T1691 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"kind": "leaf built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1), "job": JOB}
        _append("setup.jsonl", rec)
        logger.info(f"T1691 {rec}")
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1678-staging"
    part = staging / "_part"
    part.mkdir(parents=True, exist_ok=True)
    params = list(c._walk_parameters(tt_model))
    t0, wrote, had, size = time.time(), 0, 0, 0
    for name, p in params:
        f = staging / f"{name}.tensorbin"
        if f.exists():
            had += 1
            continue
        if time.time() + 10 > DEADLINE:
            rec = {"kind": "build stopped", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote,
                   "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1), "job": JOB}
            _append("setup.jsonl", rec)
            logger.info(f"T1691 {rec}")
            raise KeyboardInterrupt(f"T1691 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on")
        tmp = part / f"{name}.tensorbin"
        tmp.unlink(missing_ok=True)
        p.save(tmp)
        size += tmp.stat().st_size
        os.rename(tmp, f)
        wrote += 1
    shutil.rmtree(part)
    manifest = {"format": c.CACHE_FORMAT}
    if key is not None:
        parameters = c._structure(tt_model)
        for name, spec in parameters.items():
            spec["bytes"] = (staging / f"{name}.tensorbin").stat().st_size
        manifest |= {"content_key": key, "parameters": parameters}
    (staging / c.CACHE_DICT_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    try:
        os.rename(staging, cache_dir)
    except OSError:  # an incomplete leaf sits there (load_model found it unusable): swap, as the tree does
        with c._leaf_lock(cache_dir):
            c._swap_into_place(staging, cache_dir)
        shutil.rmtree(staging, ignore_errors=True)
    rec = {"kind": "leaf built", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote,
           "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1), "job": JOB}
    _append("setup.jsonl", rec)
    logger.info(f"T1691 {rec}")


if BUILD:
    assert callable(_PUBLISH_TREE) and cache.load_model.__module__ == cache.__name__
    cache._publish_cache = _publish_resumable


def _config(old, **changes):
    """A compute kernel config with `old`'s fields and the given ones changed (tt-project/t1196/drive_t1196.py)."""
    fields = ("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "packer_l1_acc", "dst_full_sync_en", "throttle_level")
    return ttnn.WormholeComputeKernelConfig(**({f: getattr(old, f) for f in fields} | changes))


def _seen(config, fields=("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "packer_l1_acc", "dst_full_sync_en")):
    return {} if config is None else {f: str(getattr(config, f, "no such field")) for f in fields}


class _Chunks(dict):
    """Stands in for the attention's measured chunk table: the same (q, k) at every length."""

    def get(self, key, default=None):
        return self["any"]


def _patch(tr, rec):
    """t1691: applies PATCH to the blocks of `tr` (nothing has run on them yet) and wraps the three ops, so `rec` holds
    what each was really given. With PATCH empty it only records (the calls go through unchanged). Returns restore()."""
    hifi4 = dict(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False)
    blocks = list(tr.transformer_blocks)
    attns = [b.attn for b in blocks]
    tags = {}
    for b in blocks:
        tags[id(b.attn.to_out)] = "to_out"
        tags[id(b.ff.ff2)] = "ff2"
        if getattr(b, "adaln_proj", None) is not None:
            tags[id(b.adaln_proj)] = "adaln_proj"
    group = {"to_out": "out", "ff2": "ff", "adaln_proj": "ff"}
    a0, b0 = attns[0], blocks[0]
    rec.update({
        "asked": list(PATCH), "chunks_asked": CHUNKS, "blocks": len(blocks),
        "classes": {"to_out": type(a0.to_out).__name__, "ff2": type(b0.ff.ff2).__name__,
                    "adaln_proj": type(getattr(b0, "adaln_proj", None)).__name__},
        "path": {"use_ring": bool(getattr(a0, "use_ring", None)), "use_exp_ring_sdpa": bool(getattr(a0, "use_exp_ring_sdpa", None)),
                 "sol_on": bool((getattr(a0, "_sol", None) or {}).get("on")), "ring_sdpa_configs_none": getattr(a0, "_ring_sdpa_configs", 0) is None,
                 "dynamic_length": str(getattr(a0, "dynamic_length", "no such field"))},
        "served": {"sdpa": _seen(a0.sdpa_compute_kernel_config), "sdpa_matmul_fidelity": str(a0.sdpa_matmul_fidelity),
                   "attn_mm": _seen(getattr(a0, "mm_compute_kernel_config", None)), "to_out_own": _seen(getattr(a0.to_out, "compute_config", None)),
                   "block_mm": _seen(b0.mm_compute_kernel_config), "ff2_own": _seen(b0.ff.ff2.compute_config),
                   "ff1": _seen(getattr(b0, "ff1_compute_kernel_config", None))},
        "calls": {"to_out": 0, "ff2": 0, "adaln_proj": 0, "sdpa": 0}, "given": {}, "applied": {}, "errors": []})
    saved, busy = [], [0]

    def swap(obj, name, new):
        saved.append((obj, name, name in vars(obj), getattr(obj, name)))
        setattr(obj, name, new)

    def wrap(cls, name):
        inner = getattr(cls, name)

        def wrapped(self, *args, **kw):
            tag = tags.get(id(self))
            if tag is None or busy[0]:
                return inner(self, *args, **kw)
            given = kw.get("compute_kernel_config")
            if group[tag] in PATCH and given is not None:
                kw["compute_kernel_config"] = _config(given, **hifi4)
            try:
                rec["calls"][tag] += 1
                if tag not in rec["given"]:
                    rec["given"][tag] = _seen(kw.get("compute_kernel_config") or self.compute_config) | {
                        "method": name, "passed": given is not None, "passed_was": _seen(given), "positional": len(args),
                        "kw": sorted(k for k, v in kw.items() if v is not None)[:24]}
            except Exception as e:  # the record never fails the forward
                rec["errors"].append(f"{tag}.{name}: {e!r}"[:300])
            busy[0] += 1
            try:
                return inner(self, *args, **kw)
            finally:
                busy[0] -= 1

        swap(cls, name, wrapped)

    for cls in {type(b.attn.to_out) for b in blocks} | {type(b.ff.ff2) for b in blocks} | {
            type(b.adaln_proj) for b in blocks if getattr(b, "adaln_proj", None) is not None}:
        for name in ("forward", "forward_fused_addcmul"):
            if callable(getattr(cls, name, None)):
                wrap(cls, name)

    sdpa0 = ttnn.transformer.ring_joint_scaled_dot_product_attention

    def sdpa(*args, **kw):
        try:
            rec["calls"]["sdpa"] += 1
            if "sdpa" not in rec["given"]:
                rec["given"]["sdpa"] = _seen(kw.get("compute_kernel_config")) | _seen(
                    kw.get("program_config"), ("matmul_math_fidelity", "q_chunk_size", "k_chunk_size", "exp_approx_mode")) | {
                    "positional": len(args), "logical_n": str(kw.get("logical_n")), "dynamic_local_n": str(kw.get("dynamic_local_n"))}
        except Exception as e:
            rec["errors"].append(f"sdpa: {e!r}"[:300])
        try:
            return sdpa0(*args, **kw)
        except Exception as e:
            rec.setdefault("sdpa_error", {"call": rec["calls"]["sdpa"], "text": f"{type(e).__name__}: {e}"[:3000]})
            raise

    try:
        swap(ttnn.transformer, "ring_joint_scaled_dot_product_attention", sdpa)
    except Exception as e:
        rec["errors"].append(f"sdpa wrapper not set: {e!r}"[:300])

    if "out" in PATCH:
        n = 0
        for a in attns:
            if getattr(a.to_out, "compute_config", None) is not None:
                swap(a.to_out, "compute_config", _config(a.to_out.compute_config, **hifi4))
                n += 1
        rec["applied"]["out"] = {"to_out_own_config": n, "passed_config": "swapped at each call"}
    if "ff" in PATCH:
        for b in blocks:
            swap(b.ff.ff2, "compute_config", _config(b.ff.ff2.compute_config, **hifi4))
            swap(b, "mm_compute_kernel_config", _config(b.mm_compute_kernel_config, **hifi4))
        rec["applied"]["ff"] = {"ff2_own_config": len(blocks), "block_mm_config": len(blocks),
                                "block_mm_now": _seen(b0.mm_compute_kernel_config), "ff2_own_now": _seen(b0.ff.ff2.compute_config)}
    if "sdpa" in PATCH:
        if not all(a.use_ring and a._ring_sdpa_configs is None and not a.use_exp_ring_sdpa and not a._sol["on"] for a in attns):
            raise RuntimeError(f"T1691: the blocks are not on the bucketed ring joint SDPA op: {rec['path']}")
        for a in attns:
            old, fid = a.sdpa_compute_kernel_config, a.sdpa_matmul_fidelity
            # with fp32_dest_acc_en the op takes its other compute path, which refuses a matmul fidelity in the program
            # config: the fidelity in force moves to the compute config
            swap(a, "sdpa_compute_kernel_config", _config(old, math_fidelity=old.math_fidelity if fid is None else fid, fp32_dest_acc_en=True))
            swap(a, "sdpa_matmul_fidelity", None)
            if CHUNKS:
                swap(a, "measured_sdpa_chunk_sizes", _Chunks(any=CHUNKS))
            a._sdpa_program_configs.clear()
        rec["applied"]["sdpa"] = {"attentions": len(attns), "config_now": _seen(a0.sdpa_compute_kernel_config), "chunks_forced": CHUNKS}

    def restore():
        while saved:
            obj, name, own, old = saved.pop()
            try:
                if own:
                    setattr(obj, name, old)
                else:
                    delattr(obj, name)
            except Exception as e:
                logger.warning(f"T1691 patch restore {name}: {e!r}")
        for a in attns:
            try:
                a._sdpa_program_configs.clear()
            except Exception:
                pass

    return restore


def _write_json(path, rec):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=str))
    os.replace(tmp, path)


def _save_pt(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _host_tensor(x):
    if not isinstance(x, torch.Tensor):
        x = pm.local_device_to_torch(x)
    return x.detach().float().cpu().clone()


def _sha(x):
    return hashlib.sha256(x.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def _plain(v):
    return v if isinstance(v, (bool, int, float, str, type(None))) else str(v)


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if re.match(r"H3_|MINIMAX_H3_|TT_DIT_|LTX_", k)}


def cover(img, w, h):
    """Serving's cover crop (and fit1524.py's): scale to fill, centre crop, LANCZOS."""
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def prompts():
    text = (EX / "prompt.txt").read_text()
    sheet = (LOCKLINE + " " + re.sub(r"\s+", " ", text.replace("**", "")).strip())[:4000]
    return {"sheet": sheet, "plain": text.split("Generated video:", 1)[-1].strip()}


def names_of(layout):
    return (["sheet"] if "r" in layout else []) + ["first"] + (["last"] if "l" in layout else [])


def arm_inputs(job, layout):
    """(prompt, prompt kind, the pipeline call's picture arguments) of one arm."""
    first, last = (Image.open(EX / n).convert("RGB") for n in ("first.jpg", "last.jpg"))
    sheet = Image.open(EX / "sheet.jpg").convert("RGB") if "r" in layout else None
    text = prompts()
    if job["task"] == "t2va":
        if "r" in layout:
            raise ValueError("a sheet needs the ref2va task")
        kw = {"image": cover(first, WIDTH, HEIGHT)}
        if "l" in layout:
            kw["last_image"] = cover(last, WIDTH, HEIGHT)
        return text["plain"], "plain", kw
    refs = [MiniMaxH3Reference(image=sheet)] if "r" in layout else []
    refs.append(MiniMaxH3Reference(image=first, anchor="first"))
    if "l" in layout:
        refs.append(MiniMaxH3Reference(image=last, anchor="last"))
    kind = "sheet" if "r" in layout else "plain"
    return text[kind], kind, {"references": refs}


def same_noise(draw0, names, kw):
    """(condition noise, video rows, audio rows, note): video and audio as seed 44 draws them with no condition ahead;
    each condition's noise from its own seed by name."""
    _, video, audio = draw0(torch.Generator().manual_seed(SEED), **{**kw, "condition_latent_shapes": ()})
    shapes = tuple(kw.get("condition_latent_shapes") or ())
    if not shapes:
        return None, video, audio, "no condition"
    channels, patch = kw["latent_channels"], kw["patch_size"]
    whole = pm.keyframe_condition_noise(shapes, channels, patch, generator=torch.Generator().manual_seed(SEED + 4000003))
    if len(shapes) != len(names) or any(n not in NOISE_SEEDS for n in names):
        return whole, video, audio, f"{len(shapes)} conditions for names {names}: one generator for all (not by name)"
    parts = [pm.keyframe_condition_noise((s,), channels, patch, generator=torch.Generator().manual_seed(NOISE_SEEDS[n]))
             for n, s in zip(names, shapes)]
    cond = torch.cat(parts)
    if cond.shape != whole.shape:
        return whole, video, audio, f"by-name noise is {tuple(cond.shape)}, the pipeline's {tuple(whole.shape)}: one generator"
    return cond, video, audio, "by name: " + ", ".join(f"{n} {tuple(s)}" for n, s in zip(names, shapes))


def _block(name, rows, latent=None, picture=None):
    return {"name": name, "rows": rows, "latent": latent, "picture": picture}


def save_anchors(arm_dir, blocks, source):
    """The clean encoded pictures by name: anchors.pt (rows), anchors.json (what they are), anchor-<name>.png."""
    listed = []
    for b in blocks:
        r = b["rows"]
        listed.append({"name": b["name"], "rows": list(r.shape), "latent": b["latent"], "mean": round(float(r.mean()), 6),
                       "std": round(float(r.std()), 6), "sha": _sha(r)})
        if b["picture"] is not None:
            try:
                picture = Image.fromarray(np.asarray(b["picture"]))
                picture.save(arm_dir / f"anchor-{b['name']}.png")
                listed[-1]["picture"] = [picture.width, picture.height]
            except Exception as e:  # the picture is a side file only
                listed[-1]["picture"] = f"not saved: {e!r}"
    _save_pt({"state": "clean", "blocks": [{k: b[k] for k in ("name", "rows", "latent")} for b in blocks]}, arm_dir / "anchors.pt")
    rec = {"file": "anchors.pt", "state": "clean",
           "meaning": "normalised latent rows as the encoder path returns them (a posterior sample with the encoder's own "
                      "fixed seed), patch rows (h/2 * w/2 a latent frame), BEFORE the noise mix scale_noise(rows, "
                      f"{getattr(pm, 'MINIMAX_H3_KEYFRAME_NOISE_AUG', '?')}, noise); not the noised rows the model reads",
           "source": source, "blocks": listed}
    _write_json(arm_dir / "anchors.json", rec)
    return rec


class _Forward1Done(BaseException):
    """t1678: forward 1 is over, the arm ends here (caught around the pipeline call)."""


def twin_check(arm_dir):
    """t1678: this arm's x00/v00 against the twin's, bit for bit. Never raises."""
    rec = {"twin": str(TWIN), "v00_equal": None, "x00_equal": None, "v00_max_abs_diff": None, "shapes": {}, "dtypes": {}}
    for q in ("v", "x"):
        try:
            mine = torch.load(arm_dir / f"{q}00.pt", map_location="cpu", weights_only=False)
            theirs = torch.load(TWIN / f"{q}00.pt", map_location="cpu", weights_only=False)
            for key in (q, q + "a"):  # video rows, then audio rows
                a, b, tag = mine[key], theirs[key], (f"{key}00" if key == q else key)
                rec["shapes"][tag], rec["dtypes"][tag] = [list(a.shape), list(b.shape)], [str(a.dtype), str(b.dtype)]
                same = a.dtype == b.dtype and a.shape == b.shape
                rec[f"{tag}_equal"] = bool(same and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
                rec[f"{tag}_max_abs_diff"] = float((a.float() - b.float()).abs().max()) if a.shape == b.shape else None
        except Exception as e:
            rec.setdefault("errors", []).append(f"{q}00: {type(e).__name__}: {e}"[:300])
    return rec


class Blocks:  # t1678, from tt-project/t1306/drive_t1306.py (class Blocks): host reads only, no device op is added
    """Forward 1's joint stream entering block 0 (E) and right after each block returns (Bkk; later blocks may write
    a block's buffer again). SAMPLE form: the device tensors of TP shard 0 only (channels [0, 1344) of 5376), rows in
    SP order, every 4th channel. bf16 is saved as its bit patterns (int16). Blocks in FULL_AT also get the whole
    tensor (Fkk) and its rows 0::16 (Rkk). Files appear whole or not at all. An error switches the saver off."""

    HIDDEN, PART, STEP, ROW_STEP, FULL_AT = 5376, 1344, 4, 16, (0, 12, 24, 36, 49)

    def __init__(self, pipeline, root):
        self.p, self.root, self.tp, self.sp = pipeline, root, int(pipeline.tp_axis), int(pipeline.sp_axis)
        self.tr, self.index, self.saved = None, {}, {}
        self.want = self.got = self.armed = self.ended = False
        self.calls, self.spent, self.seen = 0, 0.0, set()
        self.meta = {"arm": ARM, "dir": str(root), "sample": f"tp shard 0, channels 0:{self.PART}:{self.STEP}",
                     "row_order": "SP coord 0..n_sp-1, each shard's rows in order; rows from logical_n on are padding",
                     "full_at": list(self.FULL_AT), "full_files": "Fkk: all rows x 5376; Rkk: rows 0::16 x 5376",
                     "budget_s": BLOCKS_BUDGET, "budget_cut": False, "disabled": None, "blocks_saved": [], "full_saved": [],
                     "seconds": {}, "errors": [], "files": {}}
        self.q, self.thread = queue.Queue(maxsize=4), None
        root.mkdir(parents=True, exist_ok=True)

    def _err(self, what, e):
        self.meta["errors"].append(f"{what}: {type(e).__name__}: {e}"[:400])
        logger.warning(f"T1691 blocks: {self.meta['errors'][-1]}")

    def _off(self, what, e):  # the saver is off for the rest of the forward; the forward goes on
        self._err(what, e)
        self.armed = self.want = False
        self.meta["disabled"] = self.meta["errors"][-1]

    def _took(self, name, t0):
        dt = time.perf_counter() - t0
        self.spent += dt
        self.meta["seconds"][name] = round(dt, 3)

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
                self._off(f"save {name}", e)

    def _put(self, name, a, wait=60.0):
        if self.thread is None:
            self.thread = threading.Thread(target=self._writer, name="t1678-blocks", daemon=True)
            self.thread.start()
        t0 = time.time()
        while True:  # short waits: a stop reaches the main thread between them
            try:
                return self.q.put(None if name is None else (name, a), timeout=0.5)
            except queue.Full:
                if time.time() - t0 > wait:
                    raise RuntimeError(f"the writer did not take {name} in {wait:.0f} s")

    def _read(self, x, full=False):
        """(sample, whole tensor or None, what was read). Read-only: get_device_tensors and to_torch, as task 1306."""
        coords = [tuple(c) for c in x.tensor_topology().mesh_coords()]
        parts = ttnn.get_device_tensors(x)
        assert len(coords) == len(parts), (len(coords), len(parts))
        n_tp, n_sp = 1 + max(c[self.tp] for c in coords), 1 + max(c[self.sp] for c in coords)
        bits = x.dtype == ttnn.bfloat16
        host = lambda h: h.to(torch.bfloat16).contiguous().view(torch.int16).numpy() if bits else h.float().contiguous().numpy()
        sample = whole = info = None
        for k in sorted(range(len(coords)), key=lambda k: (coords[k][self.tp], coords[k][self.sp])):  # TP shard 0 first
            i, j = coords[k][self.sp], coords[k][self.tp]
            if j and not (full and info["tp_fractured"]):
                break  # the other TP shards: only for the whole tensor, and only if the channels are split over TP
            h = ttnn.to_torch(parts[k])
            if info is None:
                n, w = int(h.shape[-2]), int(h.shape[-1])
                if w * n_tp != self.HIDDEN and w != self.HIDDEN:
                    raise ValueError(f"a device tensor is {list(h.shape)}: not {self.HIDDEN} wide and not one of {n_tp} TP parts of it")
                info = {"device_shape": [int(v) for v in h.shape], "torch_dtype": str(h.dtype), "ttnn_dtype": str(x.dtype),
                        "n_tp": n_tp, "n_sp": n_sp, "tp_axis": self.tp, "sp_axis": self.sp, "tp_fractured": w * n_tp == self.HIDDEN,
                        "first_coord": list(coords[k]), "saved_as": "bf16 bit patterns (int16)" if bits else "float32"}
                kind = np.int16 if bits else np.float32
                sample = np.empty((n_sp * n, len(range(0, self.PART, self.STEP))), dtype=kind)
                whole = np.empty((n_sp * n, self.HIDDEN), dtype=kind) if full else None
            h = h.reshape(n, w)
            if j == 0:
                sample[i * n : (i + 1) * n] = host(h[:, 0 : self.PART : self.STEP])
            if full:
                whole[i * n : (i + 1) * n, j * w : (j + 1) * w] = host(h)
        return sample, whole, info

    def _sp_last(self, x):  # an SP-sharded index tensor, joined along its last axis
        parts = {}
        for c, t in zip(x.tensor_topology().mesh_coords(), ttnn.get_device_tensors(x), strict=True):
            k = tuple(c)[self.sp]
            if k not in parts:
                parts[k] = ttnn.to_torch(t).reshape(-1).long()
        return torch.cat([parts[k] for k in sorted(parts)])

    def layout(self, layout):  # the request's packed layout, from the host (the first pack call)
        if "layout" in self.meta:
            return
        self.meta["layout"] = {k: int(getattr(layout, k)) for k in ("sequence_length", "num_condition_video_rows", "num_condition_audio_rows")}
        for k in ("video_indices", "audio_indices", "text_indices", "token_tags"):
            self._put(f"layout-{k}.npy", np.array(getattr(layout, k).detach().cpu().long().numpy(), copy=True))

    def _enter(self, this, out):  # forward 1's prologue returned: the stream entering block 0, and the small inputs
        t0 = time.perf_counter()
        hidden, carry = out
        if this is not self.tr:
            self.tr, self.index = this, {id(b): i for i, b in enumerate(this.transformer_blocks)}
            self.meta["transformer_changed"] = True
        e, _, info = self._read(hidden)
        self._put("E.npy", e)
        self.meta.update(hidden=info, dtype=info["saved_as"], rows=int(e.shape[0]), blocks=len(self.index))
        self.armed = True
        logical_n, temb, adaln = carry.stack_args[:3]
        small = {  # each read on its own: one that fails is an error line, the block reads go on
            "logical_n": lambda: ttnn.to_torch(ttnn.get_device_tensors(logical_n)[0]).reshape(-1).long().clone(),
            "timestep": lambda: pm.local_device_to_torch(self.p._tt_timestep.value).detach().float().cpu().clone(),
            "adaln_idx": lambda: self._sp_last(adaln),
            "T": lambda: ttnn.to_torch(ttnn.get_device_tensors(temb)[0]).float().clone(),
        }
        inputs = {}
        for k, fn in small.items():
            try:
                inputs[k] = fn()
            except Exception as e2:
                self._err(k, e2)
        for k, read in (("adaln_slot_roles", lambda: [str(r) for r in self.p.adaln_slot_roles]), ("modality_num", lambda: int(pm.MINIMAX_H3_MODALITY_NUM))):
            try:
                inputs[k] = self.meta[k] = read()
            except Exception as e2:
                self.meta[k] = f"unknown: {type(e2).__name__}"
        if "logical_n" in inputs:
            self.meta["logical_n"] = int(inputs["logical_n"][0])
        try:
            _save_pt(inputs, self.root / "inputs.pt")
            self.meta["files"]["inputs.pt"] = {k: ([list(v.shape), str(v.dtype)] if isinstance(v, torch.Tensor) else "value") for k, v in inputs.items()}
        except Exception as e2:
            self._err("inputs.pt", e2)
        self._took("E", t0)
        logger.info(f"T1691 blocks: E read {info['device_shape']} x {info['n_sp']} SP, TP parts {info['tp_fractured']} ({info['saved_as']}), "
                    f"logical_n {self.meta.get('logical_n')}, {self.meta['seconds']['E']} s")

    def _block(self, k, out):
        if k in self.seen:
            self.meta.setdefault("called_again", []).append(k)
            return
        self.seen.add(k)
        why = None
        if self.spent > BLOCKS_BUDGET:
            why = f"the saver's {BLOCKS_BUDGET:.0f} s were used up"
        elif DEADLINE and DEADLINE - time.time() < BLOCKS_RESERVE:
            why = f"under {BLOCKS_RESERVE:.0f} s to the arm's deadline"
        if why:  # the time cut: no block from here on is saved
            self.armed = False
            self.meta["budget_cut"] = {"first_block_not_saved": k, "why": why, "spent_s": round(self.spent, 1)}
            logger.warning(f"T1691 blocks: time cut before block {k}: {why}")
            return
        t0 = time.perf_counter()
        b, whole, _ = self._read(out[0] if isinstance(out, (tuple, list)) else out, k in self.FULL_AT)
        self._put(f"B{k:02d}.npy", b)
        if whole is not None:
            self._put(f"R{k:02d}.npy", np.ascontiguousarray(whole[0 :: self.ROW_STEP]))
            self._put(f"F{k:02d}.npy", whole)
        self._took(f"B{k:02d}", t0)
        if k == len(self.index) - 1:
            self.armed = False

    def install(self, tr):  # class-level patches, taken off by restore(); the next prologue call is forward 1's
        me = self
        self.tr, self.index = tr, {id(b): i for i, b in enumerate(tr.transformer_blocks)}
        own = lambda obj, name: next(c for c in type(obj).__mro__ if name in c.__dict__)
        keys = [(own(tr, "prologue"), "prologue")] + [(own(b, "forward"), "forward") for b in tr.transformer_blocks]

        def wrap(name, fn0):
            if name == "prologue":
                def prologue(this, *a, **kw):
                    out = fn0(this, *a, **kw)
                    me.calls += 1
                    if me.want:
                        me.want, me.got = False, True
                        try:
                            me._enter(this, out)
                        except Exception as e:
                            me._off("E", e)
                    return out
                return prologue

            def forward(this, *a, **kw):
                out = fn0(this, *a, **kw)
                k = me.index.get(id(this)) if me.armed else None
                if k is not None:
                    try:
                        me._block(k, out)
                    except Exception as e:
                        me._off(f"block {k}", e)
                return out
            return forward

        for cls, name in dict.fromkeys(keys):
            fn0 = cls.__dict__[name]
            self.saved[(cls, name)] = fn0
            setattr(cls, name, wrap(name, fn0))
        self.meta["patched"] = sorted(f"{c.__name__}.{n}" for c, n in self.saved)
        self.want = True

    def restore(self):  # forward 1 is over (or the arm ends): the classes are as they were
        self.armed = self.want = False
        for key in list(self.saved):
            setattr(key[0], key[1], self.saved[key])
            del self.saved[key]

    def finish(self):  # the queued files are on disk (or the wait gave up), then meta.json
        if self.ended:
            return self.meta
        if self.thread is not None:
            wait = 5.0 if _STOP["why"] else (min(120.0, max(5.0, DEADLINE - time.time() - 10)) if DEADLINE else 120.0)
            end = time.time() + wait
            try:
                self._put(None, None, wait=wait)
                while self.thread.is_alive() and time.time() < end:
                    self.thread.join(0.5)
            except Exception as e:
                self._err("writer", e)
            if self.thread.is_alive():
                self.meta["writer_unfinished"] = True
        try:
            files = list(self.meta["files"])
            self.meta["blocks_saved"] = sorted(int(n[1:3]) for n in files if re.fullmatch(r"B\d\d\.npy", n))
            self.meta["full_saved"] = sorted(int(n[1:3]) for n in files if re.fullmatch(r"F\d\d\.npy", n))
            self.meta.update(spent_s=round(self.spent, 1), prologue_calls=self.calls, forward_1_seen=self.got,
                             E_saved="E.npy" in files, when=time.strftime("%F %T"))
            _write_json(self.root / "meta.json", self.meta)
        except Exception as e:
            self._err("meta", e)
        self.ended = True
        logger.info(f"T1691 blocks: E {'E.npy' in self.meta['files']}, blocks saved {len(self.meta['blocks_saved'])}, whole {self.meta['full_saved']}, "
                    f"{self.spent:.1f} s in the saver, cut {self.meta['budget_cut']}, disabled {self.meta['disabled']}")
        return self.meta


def _run(mesh_device):
    job, out = JOBS[JOB], _out()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("stopped", "done"):
        (out / name).unlink(missing_ok=True)
    kept = [a[0] for a in job["arms"] if (ROOT / a[0] / "arm.json").exists()]
    if len(kept) == len(job["arms"]):
        _append("arms.jsonl", {"kind": "nothing to do", "kept": kept})
        _write_json(out / "done", {"kept": kept, "skipped": [], "note": "every arm was kept already"})
        return
    for p in [job["adapter"]] + [str(EX / n) for n in ("first.jpg", "last.jpg", "prompt.txt")]:
        if not Path(p).is_file():
            raise FileNotFoundError(p)

    cached = []
    created = []  # t1678: not empty once create_pipeline has returned
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # task 1306's guard: the transformer loads as a cache hit or the job stops
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes 280-450 s and would write a 63 G leaf
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            if BUILD:  # t1678: convert; load_model then writes the leaf through the resumable writer
                return get0()
            raise RuntimeError(f"T1691 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"] = get
        if not BUILD:
            kw["create_cache"] = False
        t1 = time.time()
        res = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        if BUILD and created and entry["cache"] == "miss":  # t1678: converted by a load inside an arm
            raise KeyboardInterrupt(f"T1691 {sub} was converted and written inside an arm: nothing rendered, the next job loads it as a cache hit")
        return res

    pm.cache.load_model = load  # stays while the job runs (a later reload must not write either); test_t1691 puts it back
    t0 = time.time()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir(*job["parts"]), task=job["task"], vae_output_type="yuv420",
        warmup=False, lora_path=job["adapter"], lora_strength=1.0, video_shift=job["video_shift"],
        audio_shift=job["audio_shift"], dit_fsdp=job["fsdp"])
    created.append(True)
    pipeline._warming_audio_trace, pipeline.trace_audio = True, False  # the audio decode runs eagerly, as task 1109's 10 s clips
    setup = {"kind": "load", "load_s": round(time.time() - t0, 1), "model": job["model"], "adapter": job["adapter"],
             "transformer_cache": cached, "pipeline": type(pipeline).__name__, "tree": SHA,
             "hyperflow": getattr(pipeline, "hyperflow", None) is not None,
             "attrs": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS}, "switches": _switches()}
    try:
        setup["dit_weight_mode"] = str(pipeline._dit_weight_mode())
    except Exception as e:
        setup["dit_weight_mode"] = f"not read: {e!r}"
    _append("setup.jsonl", setup)
    logger.info("T1691 load " + json.dumps(setup, default=str)[:1500])
    wrong = [w for w, bad in (
        ("hyperflow contract", setup["hyperflow"] != job["hyperflow"]),
        ("video shift", float(pipeline.video_shift) != job["video_shift"]),
        ("audio shift", float(pipeline.audio_shift) != job["audio_shift"]),
        ("sharded weights", bool(pipeline.dit_fsdp) != job["fsdp"]),
        ("task", pipeline.task != job["task"])) if bad]
    if wrong:
        raise RuntimeError(f"T1691 the loaded pipeline is not {job['model']}: {wrong}")
    built = [c["subfolder"] for c in cached if c.get("cache") == "miss"]
    if built:  # t1678: a job that converted renders nothing; the clip is always made from a cache hit
        why = "the transformer leaf was converted and written in this job: nothing rendered, the next job loads it as a cache hit"
        _write_json(out / "stopped", {"when": time.strftime("%F %T"), "built": built, "load_s": setup["load_s"], "note": why})
        logger.warning(f"T1691 {JOB} stopped: {built} after {setup['load_s']} s: {why}")
        return

    st = {}  # the arm in flight
    lines = []
    sink = logger.add(lambda m: lines.append(str(m).rstrip()[-300:]) if any(k in str(m) for k in KEEP) and len(lines) < 80 else None)

    def note(text):
        st.setdefault("notes", []).append(text)
        logger.warning(f"T1691 {st.get('arm')}: {text}")

    draw0, encref0 = pm.draw_request_latents, pm.encode_references
    pack0 = getattr(pm, "build_ref2va_packed_sequence", None)

    def pack(*a, **kw):  # t1678: the packed layout's index tensors beside the block files (host only, same return)
        layout = pack0(*a, **kw)
        sv = st.get("saver")
        if sv is not None:
            try:
                sv.layout(layout)
            except Exception as e:
                sv._err("layout", e)
        return layout

    def saver_off():  # t1678: the block saver's patches come off (forward 1 is over, or the arm ends)
        sv = st.get("saver")
        if sv is not None:
            try:
                sv.restore()
            except Exception as e:
                note(f"block saver restore: {e!r}")
    enckf0, build0, dec0 = pipeline._encode_keyframes, pipeline._build_schedulers, pipeline._decode_video

    def draw(generator, **kw):
        cond, video, audio, how = same_noise(draw0, st.get("names") or names_of(st["layout"]), kw)
        st.setdefault("draws", []).append({
            "how": how, "video_sha": _sha(video), "audio_sha": _sha(audio), "video_rows": list(video.shape),
            "condition_sha": None if cond is None else _sha(cond), "condition_rows": None if cond is None else list(cond.shape),
            "condition_shapes": [list(s) for s in kw.get("condition_latent_shapes") or ()]})
        return cond, video, audio

    def encode_references(prepared, **kw):
        res = encref0(prepared, **kw)
        try:
            blocks, at, free = [], 0, 0
            host = None if res[0] is None else _host_tensor(res[0])
            for r in prepared:
                if r.kind == "audio" or host is None:
                    continue
                n = int(r.num_video_rows)
                free += r.anchor is None
                name = r.anchor or ("sheet" if free == 1 else f"sheet{free}")
                blocks.append(_block(name, host[at:at + n].clone(), [int(r.num_latent_frames), int(r.latent_height), int(r.latent_width)],
                                     r.image if r.kind == "image" else None))
                at += n
            if host is not None and at != host.shape[0]:
                note(f"reference rows: the blocks cover {at} of {host.shape[0]} rows")
            st["names"], st["blocks"] = [b["name"] for b in blocks], blocks
            st["anchors"] = save_anchors(st["dir"], blocks, "encode_references (clean rows, before scale_noise)")
        except Exception as e:
            note(f"anchors not saved: {e!r}")
        return res

    def encode_keyframes(vae_, keyframes, *a, **k):
        rows = enckf0(vae_, keyframes, *a, **k)
        try:
            host, names = _host_tensor(rows), names_of(st["layout"])
            if len(keyframes) != len(names) or host.shape[0] % len(keyframes):
                note(f"{len(keyframes)} keyframes, {host.shape[0]} rows for names {names}: blocks named by position")
                names = [f"k{i}" for i in range(len(keyframes))]
                names[0] = "first"
            n = host.shape[0] // len(keyframes)
            blocks = [_block(nm, host[i * n:(i + 1) * n].clone(), None, kf) for i, (nm, kf) in enumerate(zip(names, keyframes))]
            st["blocks"] = blocks
            st["anchors"] = save_anchors(st["dir"], blocks, "_encode_keyframes (clean rows, before hold and scale_noise)")
        except Exception as e:
            note(f"anchors not saved: {e!r}")
        return rows

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        try:
            st["video_sigmas"] = [round(float(x), 6) for x in scheduler.sigmas]
            st["audio_sigmas"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
        except Exception as e:
            note(f"sigmas not read: {e!r}")
        return scheduler, audio_scheduler

    def swap(vae_, rows, nlf, lh, lw, cond):
        """A second decode with target latent frame 0 = the first picture's clean rows; frames 0-24 to swap0.yuv."""
        marker = st["dir"] / "swap.started"
        first = next((b["rows"] for b in st.get("blocks", []) if b["name"] == "first"), None)
        patch = tuple(getattr(pipeline, "patch_size", (1, 2, 2)))
        per = (lh // patch[1]) * (lw // patch[2])
        why = None
        if not SWAP:
            why = "switched off (T1691_SWAP=0)"
        elif marker.exists():
            why = "an earlier run of this arm ended inside the swap decode"
        elif first is None:
            why = "no clean rows of the first picture were saved"
        elif not isinstance(rows, torch.Tensor):
            why = f"the decode's rows are a {type(rows).__name__}, not a host tensor"
        elif patch[0] != 1 or rows.dim() != 2 or tuple(first.shape) != (per, rows.shape[1]) or rows.shape[0] != cond + nlf * per:
            why = f"layouts do not line up: first {tuple(first.shape)}, rows {tuple(rows.shape)}, {cond} condition rows, {nlf} x {per} target rows"
        elif DEADLINE and DEADLINE - time.time() < 25:
            why = "under 25 s to the deadline"
        if why:
            st["swap"] = {"done": False, "why": why}
            logger.warning(f"T1691 {st['arm']}: swap decode skipped: {why}")
            return
        marker.write_text(time.strftime("%F %T"))
        t1 = time.time()
        try:
            rows2 = rows.clone()
            rows2[cond:cond + per] = first.to(rows2.dtype)
            video2 = dec0(vae_, rows2, nlf, lh, lw, cond)
            part = np.ascontiguousarray(np.asarray(video2)[:25])
            part.tofile(st["dir"] / "swap0.yuv")
        except _Term:
            marker.unlink(missing_ok=True)  # a stop by signal is not a failed swap: the next run tries again
            raise
        st["swap"] = {"done": True, "file": "swap0.yuv", "shape": list(part.shape), "dtype": str(part.dtype), "crc32": zlib.crc32(part.tobytes()),
                      "y_mean": [round(float(part[i, :lh * 16].mean()), 3) for i in (0, 8, 24) if i < len(part)], "swap_s": round(time.time() - t1, 2),
                      "what": "the same rows with target latent frame 0 replaced by the first picture's clean rows; no frames callback"}
        marker.unlink(missing_ok=True)

    def decode(vae_, rows, nlf, lh, lw, cond, *a, **k):
        nlf, lh, lw, cond = int(nlf), int(lh), int(lw), int(cond)
        t1 = time.time()
        d = st["decode"] = {"num_latent_frames": nlf, "latent_height": lh, "latent_width": lw, "num_condition_video_rows": cond,
                            "frames_callback": type(k.get("on_frames")).__name__, "rows_type": type(rows).__name__,
                            "to_decode_s": round(t1 - st["t0"], 2)}
        try:
            host = _host_tensor(rows)
            _save_pt({"rows": host, "num_condition_video_rows": cond, "num_latent_frames": nlf, "latent_height": lh, "latent_width": lw,
                      "note": "the rows handed to _decode_video: condition rows first, then the target rows (normalised latent patch rows)"},
                     st["dir"] / "rows.pt")
            d |= {"rows": list(host.shape), "rows_sha": _sha(host)}
            del host
        except Exception as e:
            note(f"rows not saved: {e!r}")
        t2 = time.time()
        video = dec0(vae_, rows, nlf, lh, lw, cond, *a, **k)
        t3 = time.time()
        try:  # written whole before the second decode, which may reuse the clip's host buffer
            frames = np.ascontiguousarray(np.asarray(video))
            frames.tofile(st["dir"] / "frames.yuv")
            picks = sorted({i for i in (0, 8, 24, 120, len(frames) - 1) if 0 <= i < len(frames)})
            st["frames"] = {"file": "frames.yuv", "shape": list(frames.shape), "dtype": str(frames.dtype), "crc32": zlib.crc32(frames.tobytes()),
                            "y_mean": {str(i): round(float(frames[i, :lh * 16].mean()), 3) for i in picks},
                            "layout": "planar yuv420: frame = height rows of Y, then height/2 rows holding U (left half) and V"}
            del frames
        except Exception as e:
            note(f"frames not saved: {e!r}")
        t4 = time.time()
        d |= {"rows_save_s": round(t2 - t1, 2), "decode_s": round(t3 - t2, 2), "frames_save_s": round(t4 - t3, 2)}
        try:
            swap(vae_, rows, nlf, lh, lw, cond)
        except _Term:
            raise
        except Exception as e:
            st["swap"] = {"done": False, "why": f"failed: {e!r}"}
            logger.warning(f"T1691 {st['arm']}: swap decode failed: {e!r}")
        d["swap_s"] = round(time.time() - t4, 2)
        return video

    def on_event(ev):
        kind = type(ev).__name__
        if kind == "DenoiseStep":
            st["forwards"] = st.get("forwards", 0) + 1
        elif hasattr(ev, "name"):
            st.setdefault("marks", []).append([str(ev.name), round(time.time() - st["t0"], 2)])

    pm.draw_request_latents, pm.encode_references = draw, encode_references
    if BLOCKS_ON and pack0 is not None:
        pm.build_ref2va_packed_sequence = pack
    pipeline._encode_keyframes, pipeline._build_schedulers, pipeline._decode_video = encode_keyframes, build, decode
    # --- task 1663: tensor dumps for the compare with the CPU reference (hooks on this side; taken off in the finally) ---
    #   text-state.pt   what encode_prompt returned: prompt_embeds, text_token_tags (a later call: text-state-2.pt, ...)
    #   xNN.pt          the state right before forward NN, read after _before_step: x (video rows), xa (audio rows)
    #   vNN.pt          what forward NN returned: v, va, read before the pipeline's in-place Euler step scales them; and
    #                   the forward's keyword inputs: shape and dtype, the host value of those up to 200k elements
    # Tensors are saved whole: bfloat16 where that holds every value exactly, else float32. A dump that fails is a note.
    hooked = []  # (object, attribute, the object's own instance attribute or _ABSENT)
    _ABSENT = object()

    def hook(obj, name, fn):
        hooked.append((obj, name, vars(obj).get(name, _ABSENT)))
        vars(obj)[name] = fn

    def unhook():
        while hooked:
            obj, name, own = hooked.pop()
            if own is _ABSENT:
                vars(obj).pop(name, None)
            else:
                vars(obj)[name] = own

    def raw(x):
        """Host copy in the tensor's own dtype."""
        if not isinstance(x, torch.Tensor):
            x = pm.local_device_to_torch(x)
        return x.detach().cpu().clone()

    def full(x):
        if x is None:
            return None
        h = _host_tensor(x)
        b = h.to(torch.bfloat16)
        return b if torch.equal(b.float(), h) else h

    def dump(name, obj):
        _save_pt(obj, st["dir"] / name)
        st.setdefault("dumps", []).append(name)
        shapes = {k: [list(v.shape), str(v.dtype).replace("torch.", "")] for k, v in obj.items() if isinstance(v, torch.Tensor)}
        logger.info(f"T1691 dump {st.get('arm')}/{name} {shapes}")

    def describe(val):
        if isinstance(val, (bool, int, float, str, type(None))):
            return {"value": val}
        if isinstance(val, (torch.Tensor, ttnn.Tensor)):
            d = {"kind": "torch" if isinstance(val, torch.Tensor) else "ttnn", "shape": [int(s) for s in val.shape], "dtype": str(val.dtype)}
            if math.prod(d["shape"]) <= 200_000:
                try:
                    d["value"] = raw(val)
                except Exception as e:
                    d["value_error"] = repr(e)
            return d
        if isinstance(val, (list, tuple)):
            return {"type": type(val).__name__, "len": len(val), "items": [describe(v) for v in val[:16]]}
        return {"type": type(val).__name__}

    encp0, before0 = pipeline.encode_prompt, pipeline._before_step

    def encode_prompt(*a, **k):
        res = encp0(*a, **k)
        try:
            n = st["text_calls"] = st.get("text_calls", 0) + 1
            tags = res[1]
            dump("text-state.pt" if n == 1 else f"text-state-{n}.pt",
                 {"prompt_embeds": full(res[0]), "text_token_tags": tags if tags is None else raw(tags), "call": n})
        except Exception as e:
            note(f"text state not dumped: {e!r}")
        mode = (job.get("enc") or {}).get(st.get("arm"))
        if mode:  # stage check: the reference's encoder output in place of ours; a failure here ends the arm
            ref = torch.load(EX / "ref-embeds.pt", map_location="cpu", weights_only=True)
            theirs, their_tags = ref["prompt_embeds"].float(), ref["text_token_tags"]
            tags = None if res[1] is None else raw(res[1])
            host = pm.local_device_to_torch(res[0]).detach().float().cpu().clone()
            if tags is None or tuple(tags.shape) != tuple(their_tags.shape) or not torch.equal(tags.cpu().long(), their_tags.long()):
                raise RuntimeError(f"T1691 {st.get('arm')}: the token tags differ from the reference's: no swap")
            if host.dim() != 3 or host.shape[0] != 1 or host.shape[1] < theirs.shape[0] or host.shape[2] != theirs.shape[1]:
                raise RuntimeError(f"T1691 {st.get('arm')}: encoder output {list(host.shape)} against {list(theirs.shape)}: no swap")
            rows = list(range(theirs.shape[0])) if mode == "ref" else list(ENC_ROWS)
            idx = torch.tensor(rows)
            ours_rows = host[0, idx].float()
            host[0, idx] = theirs[idx].to(host.dtype)
            new = pm.bf16_tensor(host, device=pipeline.mesh_device)
            back = _host_tensor(new)
            st["enc"] = {"mode": mode, "rows": len(rows), "first_rows": rows[:8], "shape": list(host.shape),
                         "host_dtype": str(host.dtype), "call": st.get("text_calls"),
                         "moved_rms": float((theirs[idx] - ours_rows).pow(2).mean().sqrt()),
                         "upload_max_abs_dev": float((back[0, idx] - theirs[idx]).abs().max()),
                         "upload_rel_rms": float((back[0, idx] - theirs[idx]).pow(2).mean().sqrt() / theirs[idx].pow(2).mean().sqrt())}
            dump("text-state-used.pt", {"prompt_embeds": full(new), "text_token_tags": tags, "rows": idx, "mode": mode})
            logger.info(f"T1691 {st.get('arm')}: encoder output swapped: {st['enc']}")
            res = (new,) + tuple(res[1:])
        return res

    def forward_hook(fwd0):
        def forward(*a, **kw):
            f = st.get("fwd")
            if f is None:  # not inside a step of an arm
                return fwd0(*a, **kw)
            inputs = {}
            for name, val in kw.items():  # read before the call
                try:
                    inputs[name] = describe(val)
                except Exception as e:
                    inputs[name] = {"error": repr(e)}
            try:
                res = fwd0(*a, **kw)
            finally:  # t1678: the block saver is on during forward 1 only
                saver_off()
            try:
                f["calls"] += 1
                name = f"v{f['step']:02d}.pt" if f["calls"] == 1 else f"v{f['step']:02d}-c{f['calls']}.pt"
                dump(name, {"v": full(res[0]), "va": full(res[1]), "step": f["step"], "call": f["calls"],
                            "traced": bool(kw.get("traced", False)), "inputs": inputs})
            except Exception as e:
                note(f"v of forward {f['step']} not dumped: {e!r}")
            return res

        return forward

    def before_step(transformer, step, *a, **k):
        if st.get("x_calls", 0) >= 1:  # t1678: forward 1 and its step are over: no second forward, no decode
            saver_off()
            raise _Forward1Done()
        res = before0(transformer, step, *a, **k)
        n = st["x_calls"] = st.get("x_calls", 0) + 1
        st["fwd"] = {"step": n - 1, "calls": 0}
        try:  # the pipeline calls transformer(**inputs); Module.__call__ goes to self.forward, an instance attribute here
            target = transformer
            while not hasattr(type(target), "forward") and vars(target).get("module") is not None:
                target = vars(target)["module"]  # an UnregisteredModule: its call goes to the module inside
            if not any(obj is target and name == "forward" for obj, name, _ in hooked):
                hook(target, "forward", forward_hook(target.forward))
        except Exception as e:
            note(f"forward hook not set at step {step}: {e!r}")
        try:
            dump(f"x{n - 1:02d}.pt", {"x": full(pipeline._tt_video.value), "xa": full(pipeline._tt_audio.value), "step": int(step)})
        except Exception as e:
            note(f"x before forward {n - 1} not dumped: {e!r}")
        if "patches" not in st:  # t1691: right before forward 1; nothing has run on the blocks yet
            st["patches"] = {}
            try:
                st["unpatch"] = _patch(target, st["patches"])
                logger.info(f"T1691 patches {ARM}: asked {PATCH} chunks {CHUNKS}: {json.dumps(st['patches'], default=str)[:1500]}")
            except Exception as e:
                st["patches"]["patch_error"] = repr(e)[:1500]
                note(f"patch {PATCH}: {e!r}")
                if PATCH:  # a patched arm never runs unpatched; arm-S goes on as served, without the record
                    raise
        sv = st.get("saver")
        if sv is not None:  # t1678: after x00 is saved, right before forward 1
            try:
                sv.install(target)
            except Exception as e:
                sv._off("install", e)
                saver_off()
        return res

    hook(pipeline, "encode_prompt", encode_prompt)
    hook(pipeline, "_before_step", before_step)
    skipped = []
    try:
        for arm, layout, need in job["arms"]:
            arm_dir = ROOT / arm
            if (arm_dir / "arm.json").exists():
                continue
            left = DEADLINE - time.time() if DEADLINE else None
            if left is not None and left < need:
                skipped.append(arm)
                _append("arms.jsonl", {"kind": "skipped", "arm": arm, "why": f"needs {need} s before the deadline, {left:.0f} s left"})
                logger.warning(f"T1691 arm {arm} skipped: needs {need} s, {left:.0f} s left")
                continue
            arm_dir.mkdir(parents=True, exist_ok=True)
            prompt, prompt_kind, pictures = arm_inputs(job, layout)
            st.clear()
            del lines[:]
            st |= {"arm": arm, "layout": layout, "dir": arm_dir, "t0": time.time()}
            logger.info(f"T1691 arm {arm} ({layout}) starts, {'no deadline' if left is None else f'{left:.0f} s left'}")
            call = dict(seed=SEED, on_event=on_event, num_frames=FRAMES, height=HEIGHT, width=WIDTH, **pictures)
            if job["steps"] is not None:
                call["num_inference_steps"] = job["steps"]
            if BLOCKS_ON:
                try:
                    st["saver"] = Blocks(pipeline, arm_dir / "blocks")
                except Exception as e:
                    note(f"block saver not made: {e!r}")
            try:
                result = pipeline(prompt, **call)
            except _Forward1Done:  # t1678: the arm ends after forward 1
                result = None
            except Exception as e:  # t1691: a refusal is a result: its text and the patch record are kept, the arm fails
                text = f"{type(e).__name__}: {e}"
                try:
                    _write_json(arm_dir / "refusal.json", {
                        "arm": arm, "patch": PATCH, "chunks": CHUNKS, "memory": bool(MEMORY.search(text)), "error": text[:8000],
                        "from_sdpa": bool((st.get("patches") or {}).get("sdpa_error")),
                        "retry_chunks": bool("sdpa" in PATCH and not CHUNKS and (MEMORY.search(text) or (st.get("patches") or {}).get("sdpa_error"))),
                        "forwards": st.get("forwards"), "patches": st.get("patches"), "tree": SHA, "when": time.strftime("%F %T")})
                    logger.warning(f"T1691 refused {arm}: memory={bool(MEMORY.search(text))}: {text[:1200]}")
                except Exception as e2:
                    logger.warning(f"T1691 refusal record: {e2!r}")
                raise
            saver_off()
            wall = round(time.time() - st["t0"], 2)
            blocks = st["saver"].finish() if st.get("saver") is not None else None
            twin = None
            try:  # t1678: never fails the run
                twin = twin_check(arm_dir)
                _write_json(arm_dir / "twin.json", twin)
                logger.info(f"T1691 twin {arm}: {json.dumps(twin, default=str)[:600]}")
            except Exception as e:
                note(f"twin check: {e!r}")
            if st.get("forwards") != job["forwards"]:
                note(f"{st.get('forwards')} forwards counted, {job['forwards']} expected")
            video = getattr(result, "video", None)
            rec = {"arm": arm, "job": JOB, "broker_job": BROKER_JOB, "model": job["model"], "task": job["task"], "layout": layout,
                   "names": st.get("names") or names_of(layout), "seed": SEED, "frames_asked": FRAMES, "size": [WIDTH, HEIGHT],
                   "prompt_kind": prompt_kind, "prompt_chars": len(prompt), "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                   "pictures": {k: ([[r.image.width, r.image.height, r.anchor] for r in v] if k == "references" else [v.width, v.height])
                                for k, v in pictures.items()},
                   "num_inference_steps": call.get("num_inference_steps"), "forwards": st.get("forwards"),
                   "video_sigmas": st.get("video_sigmas"), "audio_sigmas": st.get("audio_sigmas"), "noise": st.get("draws"),
                   "anchors": st.get("anchors"), "decode": st.get("decode"), "frames": st.get("frames"), "swap": st.get("swap"),
                   "enc": st.get("enc"), "stopped_after_forward": 1, "twin": twin,
                   "blocks": None if blocks is None else {k: blocks.get(k) for k in (
                       "sample", "dtype", "rows", "logical_n", "blocks_saved", "full_saved", "E_saved", "spent_s", "budget_s",
                       "budget_cut", "disabled", "errors", "writer_unfinished")},
                   "output": {"video": None if video is None else list(np.shape(video)), "video_format": getattr(result, "video_format", None),
                              "num_frames": getattr(result, "num_frames", None), "fps": getattr(result, "fps", None)},
                   "wall_s": wall, "wall_s_note": "includes dump time: not a timing", "dumps": list(st.get("dumps", [])),
                   "marks": st.get("marks"), "notes": st.get("notes", []), "log": list(lines), "tree": SHA,
                   "switches": _switches(), "patch": PATCH, "chunks": CHUNKS, "patches": st.get("patches"),
                   "when": time.strftime("%F %T")}
            del result, video
            _write_json(arm_dir / "arm.json", rec)
            if not (arm_dir / "v00.pt").exists() or not (arm_dir / "x00.pt").exists():  # t1678: the arm's result is x00 and v00
                raise RuntimeError(f"T1691 arm {arm}: x00.pt or v00.pt was not saved ({rec['notes']})")
            _append("arms.jsonl", {"kind": "kept", "arm": arm, "wall_s": wall, "decode": rec["decode"], "swap": rec["swap"], "notes": rec["notes"]})
            logger.info(f"T1691 arm {arm} kept in {wall} s")
    finally:
        sv = st.get("saver")
        for fn in (() if sv is None else (sv.restore, sv.restore)):  # t1678: twice, a stop may break into the first
            try:
                fn()
            except BaseException as e:
                logger.warning(f"T1691 blocks: restore: {e!r}")
        try:  # t1691: the patches and the op wrappers come off
            st.get("unpatch", lambda: None)()
        except BaseException as e:
            logger.warning(f"T1691 unpatch: {e!r}")
        pm.draw_request_latents, pm.encode_references = draw0, encref0
        if pack0 is not None:
            pm.build_ref2va_packed_sequence = pack0
        logger.remove(sink)
        unhook()
        if sv is not None:
            try:
                sv.finish()
            except BaseException as e:
                logger.warning(f"T1691 blocks: finish: {e!r}")
    kept = [a[0] for a in job["arms"] if (ROOT / a[0] / "arm.json").exists()]
    if job["arms"][0][0] not in kept:
        if BUILD and skipped:  # t1678: no time was left after the load
            why = "the first arm was skipped for lack of time: nothing rendered, send the job again"
            _write_json(out / "stopped", {"when": time.strftime("%F %T"), "skipped": skipped, "note": why})
            logger.warning(f"T1691 {JOB} stopped: {skipped}: {why}")
            return
        raise RuntimeError(f"T1691 {JOB}: the first arm {job['arms'][0][0]} was not kept (skipped: {skipped})")
    _write_json(out / "done", {"kept": kept, "skipped": skipped})


@pytest.fixture(autouse=True)
def _stop_gate():
    # set up before mesh_device (autouse fixtures come first in a scope): a stop that is already there ends the job
    # before the device open
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] if STOP_FILE.exists() else None)
    if why:
        _out().mkdir(parents=True, exist_ok=True)
        (_out() / "stopped").write_text(f"stop before the device open: {why}\n")
        logger.warning(f"T1691 stopped before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("T1691 gate: no stop, the device opens next")
    yield


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1691(mesh_device):
    if COLLECT:
        return
    _out().mkdir(parents=True, exist_ok=True)
    (_out() / "stopped").unlink(missing_ok=True)
    load_was = pm.cache.load_model
    logger.info("T1691 body: the device is open")
    try:
        try:
            _STOP["armed"] = True
            if _STOP["why"] is not None:
                raise KeyboardInterrupt(f"{_STOP['why']} before the test body")
            _run(mesh_device)
        except KeyboardInterrupt as e:
            _STOP["armed"] = False
            (_out() / "stopped").write_text(f"{type(e).__name__}: {e}\n")
            logger.warning(f"T1691 stopped: {type(e).__name__}: {e}")
        finally:
            _STOP["armed"] = False
            pm.cache.load_model = load_was
    except KeyboardInterrupt as e:  # a second raise that came in before the first one's disarm
        _STOP["armed"] = False
        (_out() / "stopped").write_text(f"KeyboardInterrupt: {e}\n")
        logger.warning(f"T1691 stopped: KeyboardInterrupt (second raise): {e}")
    if _STOP["at"]:
        logger.info(f"T1691 stop raised {len(_STOP['at'])} time(s), at: {' | '.join(_STOP['at'])}")
    logger.info("T1691 body ends: the fixture closes the device")
# END1691
