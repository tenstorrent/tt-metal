# t1843 device driver (from tt-project/t1842/drive1842.py and tt-project/t1792/drive1792.py).
# Where our HyperFlow H3 Flash port leaves the authors' code: the hidden state after every transformer block, and the
# points around the blocks, of forward 1 and forward 2, read back from the mesh into files named as the authors'
# recorder names them (tt-project/t1843/blk1843.py), for tt-project/t1843/cmpblk1843.py.
#   case: text prompt, seed 42, 107 frames, 1344x768, 6 forwards, no CFG, dense attention (H3_SOL_DENSE_JOB=1).
#   forward 1: from the start noise files of the authors' run (rows-video.pt, rows-audio.pt).
#   forward 2: our port on the AUTHORS' inputs of forward 2 (x, xa of forward01.pt), uploaded in place of our own
#              latents right before our second transformer call. Our own latents after forward 1 are kept as
#              blocks-f2/ours-x-after-f1.pt.
# Nothing in the tree is edited: the read-backs are class-level wrappers set by this file, live only inside the one
# denoise call of the request. The denoise runs untraced (the 4x8 preset has trace_denoise False; a traced forward is
# refused), so every wrapped call really executes. The loop is stopped after the last forward to read: no decode.
#
# Files, under T1843_OUT:
#   blocks-f1/, blocks-f2/   inputs.pt (a dict, the authors' key names), temb.pt, context_embedder.pt,
#       token_refiner.pt, proj_in.pt, audio_proj_in.pt, packed.pt (the blocks' input), blockNN.pt (NN = the AUTHORS'
#       slot 00..49; ours has 47 blocks, slots 6, 21, 22 are dropped), blockNN.mid.pt (T1843_MID only: the hidden state
#       after the attention half, residual + gate * attn), norm_out.pt, proj_out.pt, audio_proj_out.pt, v.pt, va.pt,
#       scalars.json
#   points.json              the slot map, the row layout, the switches, what each forward saved
#   DONE-f1, DONE-f2         a forward whose every point is on disk without an error; PARTIAL-fN otherwise
# Packed points are saved as [1, sequence length, C] in the device's row order [text | audio | video]; the padding rows
# up to the rung are not saved. Stream points are cut to their real rows. The dtype is the one read (bf16; temb fp32).
# The raw attn / ff outputs of a block are not saved: our block fuses each gated residual into the matmul before it.
#
# Env: T1843_OUT, T1843_MODE (f1 | f2 | both), T1843_PROMPT_FILE, T1843_NOISE, T1843_REF, T1843_FLASH,
#      T1843_DEADLINE (epoch s after which no read starts), T1843_STOP_FILE, T1843_SHA, T1843_BUILD,
#      T1843_MID (all, or authors' slots 0,1,...), T1843_SLOTS (read only these authors' slots: ends PARTIAL),
#      T1843_REDO=1 (read again what is on disk).
# A job that ends early is sent again: a mode whose DONE file is there is skipped, and so is a point whose file is
# there (the highest block on disk is read once more and compared: resume_check in points.json).
import hashlib
import inspect
import json
import os
import queue
import signal
import threading
import time
import traceback
from pathlib import Path

import pytest
import torch
import ttnn  # the build's library must load before the pipeline's modules
from loguru import logger

from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention
from models.tt_dit.models.transformers.minimax_h3.transformer_block_minimax_h3 import MiniMaxH3TransformerBlock
from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.tensor import bf16_tensor, local_device_to_torch, to_torch, typed_tensor_2dshard

OUT = Path(os.environ["T1843_OUT"])
HIFI4 = {"calls": 0}
if os.environ.get("T1843_HIFI4") == "1":  # arm: every compute config the models build is HiFi4 (device arithmetic)
    _ckc0 = ttnn.init_device_compute_kernel_config

    def _ckc(*args, **kw):
        if len(args) <= 1:
            kw["math_fidelity"] = ttnn.MathFidelity.HiFi4
            if os.environ.get("T1843_APPROX") == "0":  # and no approximate math mode
                kw["math_approx_mode"] = False
            HIFI4["calls"] += 1
        return _ckc0(*args, **kw)

    ttnn.init_device_compute_kernel_config = _ckc
MODE = os.environ.get("T1843_MODE", "both")
PROMPT_FILE = Path(os.environ["T1843_PROMPT_FILE"])
NOISE = Path(os.environ["T1843_NOISE"])
REF = Path(os.environ["T1843_REF"])
FLASH = os.environ.get("T1843_FLASH") or os.environ.get("MINIMAX_H3_FLASH_PATH") or ""
DEADLINE = float(os.environ.get("T1843_DEADLINE", "0") or 0)
STOP_FILE = Path(os.environ.get("T1843_STOP_FILE") or OUT / "stop")
REDO = os.environ.get("T1843_REDO") == "1"
_mid = os.environ.get("T1843_MID", "").strip()
MID = None if not _mid else "all" if _mid == "all" else {int(v) for v in _mid.split(",")}
_slots = os.environ.get("T1843_SLOTS", "").strip()
SLOTS = None if not _slots else {int(v) for v in _slots.split(",")}
# T1843_B0STEPS=1: every readable step inside the block of slot 0 (block00.s.*.pt), order 5751
B0STEPS = os.environ.get("T1843_B0STEPS") == "1"
# T1843_WREAD=1 (with T1843_B0STEPS=1): to_qkv and the norms' weights as the device holds them, order 5751 step 3
WREAD = os.environ.get("T1843_WREAD") == "1"
SEED, FRAMES, W, H = 42, 107, 1344, 768
FORWARDS = 6
READ_MARGIN_S = 6.0  # no read starts this close to the deadline

FILE_KEYS = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.25", "H3_SOL_DENSE_STEPS": "1", "H3_SOL_DENSE_LAYERS": "0"}
ABSENT_KEYS = ("H3_SOL_DENSE_JOB", "H3_SOL_SPARSE_STEPS_JOB", "H3_SOL_SPARSE_STEPS", "H3_SOL_DENSE_STEPS_JOB",
               "H3_SOL_POOLED", "MINIMAX_H3_REFINE_STEPS", "MINIMAX_H3_FLASH_STEPS_JOB", "MINIMAX_H3_SDPA_LOFI_FORWARDS",
               "MINIMAX_H3_SAMPLER", "MINIMAX_H3_AGMM_MODE", "H3_TRANSFORMER_FILE")
ZERO_KEYS = ("MINIMAX_H3_STEP_CACHE", "MINIMAX_H3_LOWRES_STEPS")  # "0" (off) or unset
RECORD_KEYS = ("MINIMAX_H3_AGMM_TABLE_FLOOR", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED", "TT_VISIBLE_DEVICES",
               "MINIMAX_H3_ADALN_PRECOMPUTE", "T1843_PRECOMP", "T1843_HIFI4", "T1843_APPROX", "T1843_FEED_PROMPT", "T1843_PROMPT_ROWS", "T1843_FEED_PACKED_DIR",
               "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY")

if MODE not in ("f1", "f2", "both"):
    raise RuntimeError(f"T1843 refused: T1843_MODE is f1, f2 or both, not {MODE!r}")
if not FLASH:
    raise RuntimeError("T1843 refused: no Flash folder (T1843_FLASH or MINIMAX_H3_FLASH_PATH)")
_bad = {k: os.environ.get(k) for k, v in FILE_KEYS.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1843 refused: the Sol keys of the dense arm are {FILE_KEYS}, the environment has {_bad}")
_bad = {k: os.environ[k] for k in ABSENT_KEYS if k in os.environ}
_bad.update({k: os.environ[k] for k in ZERO_KEYS if os.environ.get(k, "0").strip() != "0"})
if _bad:
    raise RuntimeError(f"T1843 refused: these keys change the forwards and must not be set: {_bad}")
if os.environ.get("MINIMAX_H3_DYNAMIC_LENGTH") != "0":
    raise RuntimeError("T1843 refused: MINIMAX_H3_DYNAMIC_LENGTH=0 (the served, bucketed path) is not set")

G = {"live": None, "armed": None, "calls": 0, "term": False, "facts": {}, "noise": {}, "patched": {}}


class Stop(Exception):
    pass


def _log(text):
    logger.info(f"T1843 {text}")


def _stop_asked():
    return G["term"] or STOP_FILE.exists()


def _load(path):
    try:
        return torch.load(path, map_location="cpu")
    except Exception:  # noqa: BLE001 (a file of ours that the weights-only reader turns down)
        return torch.load(path, map_location="cpu", weights_only=False)


def _write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _tensor_sha(t):
    return hashlib.sha256(t.detach().contiguous().float().numpy().tobytes()).hexdigest()


def _against(a, b):
    """Two tensors of the same element count: relative L2 |a - b| / |b|, PCC and max abs, in float64."""
    x, y = a.detach().reshape(-1).double(), b.detach().reshape(-1).double()
    if x.numel() != y.numel():
        return {"shapes": [list(a.shape), list(b.shape)]}
    d = x - y
    xc, yc = x - x.mean(), y - y.mean()
    den = float(xc.norm() * yc.norm())
    return {"rel_l2": float(d.norm() / y.norm().clamp_min(1e-30)), "pcc": float(xc @ yc) / den if den else None,
            "max_abs": float(d.abs().max())}


def _stats(t):
    x = t.reshape(-1, t.shape[-1])
    bad, ss = 0, 0.0
    for i in range(0, x.shape[0], 8192):
        c = x[i : i + 8192].float()
        norm = float(torch.linalg.vector_norm(c))
        if norm != norm or norm == float("inf"):  # the slow count only where something is not finite
            bad += c.numel() - int(torch.isfinite(c).sum())
            norm = float(torch.linalg.vector_norm(torch.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)))
        ss += norm * norm
    return {"nonfinite": bad, "rms": (ss / max(x.numel(), 1)) ** 0.5}


class Writer:
    """One thread that writes the points: temp name, then rename. At most 3 wait, so the reads cannot outrun the disk."""

    def __init__(self):
        self.q = queue.Queue(maxsize=3)
        self.errors = []
        threading.Thread(target=self._loop, daemon=True).start()

    def put(self, path, value, meta=None):
        self.q.put((path, value, meta))

    def _loop(self):
        while True:
            path, value, meta = self.q.get()
            try:
                t0 = time.time()
                if meta is not None and torch.is_tensor(value):
                    meta.update(_stats(value))
                tmp = path.with_name(path.name + ".tmp")
                torch.save(value, tmp)
                os.replace(tmp, path)
                if meta is not None:
                    meta.update(write_s=round(time.time() - t0, 2), bytes=path.stat().st_size)
            except BaseException as exc:  # noqa: BLE001 (kept for the forward's record: no DONE then)
                self.errors.append(f"{path.name}: {type(exc).__name__}: {str(exc)[:300]}")
            finally:
                self.q.task_done()

    def drain(self):
        self.q.join()
        errors, self.errors = self.errors, []
        return errors


WR = Writer()


# ---- the start noise: the files the authors' run started from ----
_orig_draw = pm.draw_request_latents


def _draw(generator, **kw):
    cond, video, audio = _orig_draw(generator, **kw)
    facts = {"folder": str(NOISE)}
    listed = {}
    try:
        listed = json.loads((NOISE / "noise.json").read_text()).get("tensors", {})
    except Exception as exc:  # noqa: BLE001
        facts["noise_json"] = f"not read: {type(exc).__name__}"
    rows = []
    for name, ours in (("rows-video", video), ("rows-audio", audio)):
        given = _load(NOISE / f"{name}.pt")
        if not torch.is_tensor(given) or given.numel() != ours.numel():
            raise RuntimeError(f"T1843 refused: {name}.pt is {tuple(getattr(given, 'shape', ()))}, this request "
                               f"draws {tuple(ours.shape)}")
        sha_file, sha_tensor = _file_sha(NOISE / f"{name}.pt"), _tensor_sha(given)
        facts[f"{name}_file_shape"] = list(given.shape)
        given = given.reshape(ours.shape)
        want = (listed.get(name) or {}).get("sha256")
        facts[name] = {"shape": list(given.shape), "dtype": str(given.dtype), "sha256_file": sha_file,
                       "sha256_tensor": sha_tensor, "noise_json_sha256": want,
                       "noise_json_names": "file" if want == sha_file else "tensor" if want == sha_tensor else None,
                       "equals_our_draw": bool(torch.equal(given.to(ours.dtype), ours)),
                       "max_abs_to_our_draw": float((given.to(ours.dtype) - ours).abs().max())}
        rows.append(given.to(ours.dtype).clone())
    G["noise"] = facts
    _log(f"noise: {json.dumps(facts)[:900]}")
    return cond, rows[0], rows[1]


pm.draw_request_latents = _draw


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t1843 writes no cache leaf: {cache_dir} is not on the box")


cache._publish_cache = _no_leaf


def _serve_ladder(pipeline):
    """The serving project's rung rule (from tt-project/t1761/drive_da1761.py): rungs every 2048 rows."""
    ladder, sp = pipeline.bucket_ladder, pipeline.sp_factor
    step = 2048
    if pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length and not step % (sp * 32):
        top = min(131072, ladder[-1])
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))
    return list(pipeline.bucket_ladder)


# ---- read-back ----
def _rd(x, kind, L):
    """A device tensor as one torch tensor. kind: rep (the same on every device), tp (hidden split over the TP axis),
    sp_tp (rows over the SP axis and hidden over the TP axis), sp (rows over the SP axis)."""
    if kind == "rep":
        return local_device_to_torch(x)
    rank = len(x.shape)
    sp, tp = L["sp_axis"], L["tp_axis"]
    if kind == "heads":  # [B, local heads, N, head_dim]: heads over the TP axis, rows over the SP axis -> [N, H * D]
        t = to_torch(x, mesh_axes=[None, tp, sp, None])
        return t[0].permute(1, 0, 2).reshape(t.shape[2], -1)
    axes = {"tp": [None] * (rank - 1) + [tp], "sp_tp": [None] * (rank - 2) + [sp, tp],
            "sp": [None] * (rank - 2) + [sp, None]}[kind]
    return to_torch(x, mesh_axes=axes)


def _rows(t, rows):
    """[.., R, C] as read -> [1, rows, C]: the real rows only. A copy when most of the buffer is padding."""
    flat = t.reshape(-1, t.shape[-1])
    if flat.shape[0] < rows:
        raise RuntimeError(f"read {tuple(t.shape)}: fewer than the {rows} rows expected")
    cut = flat[:rows]
    if rows < 0.9 * flat.shape[0]:
        cut = cut.clone()
    return cut.unsqueeze(0)


def _out_of_time():
    return _stop_asked() or (DEADLINE and time.time() > DEADLINE - READ_MARGIN_S)


def _guard(L, name, fn):
    """A hook body: its error goes on the forward's record (no DONE then) and the forward goes on."""
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        text = f"{name}: {type(exc).__name__}: {str(exc)[:400]}"
        (L["fwd"]["errors"] if L.get("fwd") else L["errors"]).append(text)
        _log(f"hook error {text}")


def _point(L, name, x, kind, rows, light=False):
    """Read one point of the forward at hand and queue its file. A name is taken once a forward."""
    f = L["fwd"]
    if name in f["points"]:
        return
    f["points"][name] = meta = {"kind": kind}
    path = f["dir"] / f"{name}.pt"
    recheck = name == f["recheck"]
    if path.exists() and not REDO and not light and not recheck:
        meta["resumed"] = True
        return
    if not light and _out_of_time():
        meta["skipped"] = True
        if not f["skipped"]:
            _log(f"forward {f['n']}: reads stop at {name} (stop asked or deadline)")
        f["skipped"].append(name)
        return
    t0 = time.time()
    raw = _rd(x, kind, L)
    value = _rows(raw, rows)
    meta.update(shape=list(value.shape), dtype=str(value.dtype), read_shape=list(raw.shape),
                read_s=round(time.time() - t0, 2))
    f["read_s"] += time.time() - t0
    if recheck and path.exists() and not REDO:
        old = _load(path)
        same = tuple(old.shape) == tuple(value.shape) and bool(torch.equal(old, value))
        f["resume_check"] = {"point": name, "equal": same,
                             **({} if tuple(old.shape) != tuple(value.shape) else _against(value.float(), old.float()))}
        meta["resumed"] = True
        _log(f"forward {f['n']} resume check: {json.dumps(f['resume_check'])}")
        return
    WR.put(path, value, meta)


def _static(L, role, out):
    L["static"][role] = _rows(_rd(out, "tp", L), L["prompt_len"])


def _after(L, role, out):
    """After a wrapped part returned: role names the point."""
    if role in ("context_embedder", "token_refiner"):
        if L["phase"] == "static":
            _guard(L, role, lambda: _static(L, role, out))
        return
    if not L["reading"]:
        return
    kind, rows = {"proj_in": ("tp", L["v"]), "audio_proj_in": ("tp", L["a"]), "norm_out": ("sp_tp", L["seq"]),
                  "proj_out": ("sp", L["seq"]), "audio_proj_out": ("sp", L["seq"])}[role]
    _guard(L, role, lambda: _point(L, role, out, kind, rows))


def _patch_after(cls):
    """Wrap cls.forward once: the parts named in the live denoise's role map are read after they return."""
    if cls in G["patched"]:
        return
    orig = cls.forward

    def forward(self, *args, **kw):
        out = orig(self, *args, **kw)
        L = G["live"]
        if L is not None:
            role = L["roles"].get(id(self))
            if role is not None:
                _after(L, role, out)
        return out

    G["patched"][cls] = orig
    cls.forward = forward


# ---- class-level wrappers of the transformer ----
_pss0 = MiniMaxH3Transformer3DModel.prepare_static_sources
_prologue0 = MiniMaxH3Transformer3DModel.prologue
_tr0 = MiniMaxH3Transformer3DModel.forward
_dense0 = MiniMaxH3Transformer3DModel.set_sol_dense_step
_block0 = MiniMaxH3TransformerBlock.forward
_attn0 = MiniMaxH3Attention.forward


def _mine(self):
    L = G["live"]
    return L if L is not None and id(self) == L["tr_id"] else None


def _pss(self, *args, **kw):
    L = _mine(self)
    if L is None:
        return _pss0(self, *args, **kw)
    L["phase"], L["prompt_len"] = "static", int(kw["prompt_len"])
    try:
        return _pss0(self, *args, **kw)
    finally:
        L["phase"] = None


def _feed_packed(self, L, hidden):
    """Arm T1843_FEED_PACKED_DIR (forward 1): the authors' block input of that run (their token_refiner, audio_proj_in
    and proj_in rows, cast to bf16) in place of ours, in the device's own row order and padding."""
    src = Path(os.environ["T1843_FEED_PACKED_DIR"])
    rank = len(hidden.shape)
    axes = [None] * (rank - 2) + [L["sp_axis"], L["tp_axis"]]
    host = to_torch(hidden, mesh_axes=axes)
    new = host.clone()
    flat = new.reshape(-1, new.shape[-1])
    ours = flat[: L["seq"]].float().clone()
    l, au, seq = L["l"], L["a"], L["seq"]
    facts = {"source": str(src), "buffer": list(host.shape), "dtype": str(host.dtype)}
    for name, lo, hi in (("token_refiner", 0, l), ("audio_proj_in", l, l + au), ("proj_in", l + au, seq)):
        t = _load(src / f"{name}.pt").detach()
        t = t.reshape(-1, t.shape[-1])
        if t.shape[0] < hi - lo or t.shape[1] != flat.shape[1]:
            raise RuntimeError(f"T1843 refused: {name} {tuple(t.shape)} does not fit rows {lo}:{hi} x {flat.shape[1]}")
        t = t[: hi - lo]
        facts[f"{name}_theirs_dtype"] = str(t.dtype)
        facts[f"{name}_ours_against_fed"] = _against(ours[lo:hi], t.float())
        flat[lo:hi] = t.to(torch.bfloat16).to(flat.dtype)
    fed = typed_tensor_2dshard(new.float(), self.mesh_device, {L["sp_axis"]: rank - 2, L["tp_axis"]: rank - 1},
                               layout=hidden.layout, dtype=hidden.dtype)
    back = to_torch(fed, mesh_axes=axes)
    facts["on_device_equals_fed"] = bool(torch.equal(back.float(), new.float()))
    facts["shape_kept"] = list(fed.shape) == list(hidden.shape)
    _write_json(OUT / "feed-packed.json", facts)
    _log(f"feed packed before block 0: {json.dumps(facts)[:900]}")
    if not (facts["on_device_equals_fed"] and facts["shape_kept"]):
        raise RuntimeError("T1843 refused: the fed block input is not on the device as given")
    return fed


def _prologue(self, *args, **kw):
    out = _prologue0(self, *args, **kw)
    L = _mine(self)
    if L is not None and L["reading"] and os.environ.get("T1843_FEED_PACKED_DIR") and L["fwd"]["n"] == 1:
        out = (_feed_packed(self, L, out[0]),) + tuple(out[1:])
    if L is not None and L["reading"]:
        _guard(L, "packed", lambda: _point(L, "packed", out[0], "sp_tp", L["seq"]))
    return out


def _dense(self, dense):
    L = _mine(self)
    if L is not None:
        L["dense_next"] = bool(dense)
    return _dense0(self, dense)


def _raw_point(L, name, value, **meta):
    """Queue a small host tensor as a point of the forward at hand (no row cut)."""
    f = L["fwd"]
    if name in f["points"]:
        return
    f["points"][name] = meta = {"kind": "raw", "shape": list(value.shape), "dtype": str(value.dtype), **meta}
    WR.put(f["dir"] / f"{name}.pt", value, meta)


def _b0_inputs(L, blk, args, kw):
    """Block 0's inputs as it gets them (order 5718): the six modulation tables, the RoPE tables, the table row a
    token takes, the tile-row selector of the norms and the norm weights folded into the scale tables. Reads only."""
    ba = inspect.signature(_block0).bind(blk, *args, **kw).arguments
    sp = L["sp_axis"]
    fold = getattr(blk, "_fold_norm_weight", None)
    tabs = ba.get("modulation_tables")
    _log(f"block 0 inputs: modulation_tables {'given' if tabs is not None else 'none'}, fold_norm_weight {fold}, "
         f"temb {'yes' if ba.get('temb') is not None else 'no'}, row indices "
         f"{'yes' if ba.get('modulation_row_indices') is not None else 'no'}, tilerow "
         f"{'yes' if ba.get('tilerow') is not None else 'no'}, onehot {'yes' if ba.get('onehot') is not None else 'no'}")
    for p, t in enumerate(tabs or []):
        _guard(L, f"block00.in.mod{p}",
               lambda p=p, t=t: _point(L, f"block00.in.mod{p}", t, "tp", int(t.shape[-2]), light=True))
    for nm in ("rope_cos", "rope_sin"):
        _guard(L, f"block00.in.{nm}", lambda nm=nm: _point(L, f"block00.in.{nm}", ba[nm], "sp", L["seq"], light=True))

    def idx():
        x = ba["adaln_indices"]
        _raw_point(L, "block00.in.adaln_indices", to_torch(x, mesh_axes=[None] * (len(x.shape) - 1) + [sp]))

    _guard(L, "block00.in.adaln_indices", idx)

    def tile():
        for k, x in enumerate(ba.get("tilerow") or ()):
            _raw_point(L, f"block00.in.tilerow{k}", to_torch(x, mesh_axes=[None] * (len(x.shape) - 2) + [sp, None]))

    _guard(L, "block00.in.tilerow", tile)
    for nm in ("norm1", "norm2"):
        def w(nm=nm):
            x = getattr(blk, nm).weight.data
            _raw_point(L, f"block00.in.{nm}_w", _rd(x, "tp", L), fold=fold)

        _guard(L, f"block00.in.{nm}_w", w)


def _block(self, *args, **kw):
    L = G["live"]
    index = None if L is None or not L["reading"] else L["blocks"].get(id(self))
    if index is None:
        return _block0(self, *args, **kw)
    L["in_block"] = index
    if L["kept"][index] == 0 and (SLOTS is None or 0 in SLOTS):
        _guard(L, "block00.in", lambda: _b0_inputs(L, self, args, kw))
        if B0STEPS:
            _guard(L, "block00.s", lambda: _b0_arm(L, self))
    try:
        out = _block0(self, *args, **kw)
    finally:
        L["in_block"] = None
        if L.get("b0roles"):
            _b0_disarm(L)
    slot = L["kept"][index]
    if SLOTS is None or slot in SLOTS:
        _guard(L, f"block{slot:02d}", lambda: _point(L, f"block{slot:02d}", out, "sp_tp", L["seq"]))
    f = L["fwd"]
    if index % 8 == 7 or index == len(L["kept"]) - 1:
        _log(f"forward {f['n']}: block {index + 1} of {len(L['kept'])} (slot {slot}) at {time.time() - f['t0']:.1f} s, "
             f"reads {f['read_s']:.1f} s, {len(f['skipped'])} skipped")
    return out


def _attn(self, *args, **kw):
    out = _attn0(self, *args, **kw)
    L = G["live"]
    if L is not None and L["reading"] and L.get("in_block") is not None and kw.get("addcmul_residual") is not None:
        slot = L["kept"][L["in_block"]]
        if (MID == "all" or slot in MID) and (SLOTS is None or slot in SLOTS):
            _guard(L, f"block{slot:02d}.mid", lambda: _point(L, f"block{slot:02d}.mid", out, "sp_tp", L["seq"]))
    return out


# ---- every readable step inside block 0 (T1843_B0STEPS=1) ----
def _cfg_facts(cfg):
    if cfg is None:
        return None
    out = {}
    for key in ("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "packer_l1_acc", "dst_full_sync_en"):
        try:
            out[key] = str(getattr(cfg, key))
        except Exception as exc:  # noqa: BLE001
            out[key] = f"unreadable: {type(exc).__name__}"
    return out


def _kw_facts(kw):
    out = {}
    for key, value in kw.items():
        if key.endswith("compute_kernel_config"):
            out[key] = _cfg_facts(value)
        elif isinstance(value, ttnn.Tensor):
            out[key] = f"tensor {list(value.shape)} {value.dtype}"
        elif isinstance(value, (list, tuple)) and value and isinstance(value[0], ttnn.Tensor):
            out[key] = [f"tensor {list(v.shape)} {v.dtype}" for v in value]
        else:
            out[key] = str(value)[:200]
    return out


def _b0_point(L, name, x, kind):
    _point(L, f"block00.s.{name}", x, kind, L["seq"])
    meta = L["fwd"]["points"].get(f"block00.s.{name}")
    if meta is not None:
        meta.update(dev_dtype=str(x.dtype), dev_shape=list(x.shape))


def _patch_b0(cls, attr):
    key = (cls, attr)
    if key in G["patched"]:
        return
    orig = getattr(cls, attr)

    def wrapped(self, *args, **kw):
        L = G["live"]
        role = None if L is None else (L.get("b0roles") or {}).get((id(self), attr))
        if role is None:
            return orig(self, *args, **kw)
        return _b0_step(L, role, orig, self, args, kw)

    G["patched"][key] = orig
    setattr(cls, attr, wrapped)


def _b0_weights(L, parts):
    """The weights and bias of to_qkv and of the block's norms as each device holds them: one file per distinct
    device copy, the sha1 of every copy in b0weights.json. Reads only."""
    import hashlib

    f = L["fwd"]
    out = {}
    for part, _a, role in parts:
        if role not in ("to_qkv", "norm1", "norm2", "norm_q", "norm_k"):
            continue
        for wname in ("weight", "bias"):
            w = getattr(part, wname, None)
            data = getattr(w, "data", None)
            rec = out[f"{role}.{wname}"] = {"present": data is not None}
            if data is None:
                rec["attr"] = "None" if w is None else type(w).__name__
                continue
            t0 = time.time()
            devs = ttnn.get_device_tensors(data)
            seen = {}
            rec.update(n_devices=len(devs), dtype=str(data.dtype), shape=list(data.shape), copies=[])
            for i, dt in enumerate(devs):
                raw = ttnn.to_torch(dt).cpu().contiguous()
                view = raw.view(torch.int16) if raw.dtype == torch.bfloat16 else raw.float()
                key = hashlib.sha1(view.numpy().tobytes()).hexdigest()
                if key not in seen:
                    seen[key] = i
                    torch.save(raw, f["dir"] / f"block00.w.{role}.{wname}.dev{i:02d}.pt")
                rec["copies"].append({"dev": i, "sha1": key[:16], "file_of": seen[key]})
            rec.update(torch_dtype=str(raw.dtype), torch_shape=list(raw.shape), read_s=round(time.time() - t0, 2))
            _log(f"block 0 weights: {role}.{wname} {rec['shape']} {rec['dtype']}: {len(devs)} copies, {len(seen)} distinct, "
                 f"{rec['read_s']} s")
    (f["dir"] / "b0weights.json").write_text(json.dumps(out, indent=1))


def _b0_arm(L, blk):
    attn, ff = blk.attn, blk.ff
    parts = [(blk.norm1, "forward", "norm1"), (blk.norm2, "forward", "norm2"), (attn.to_qkv, "forward", "to_qkv"),
             (attn.norm_q, "forward", "norm_q"), (attn.norm_k, "forward", "norm_k"), (attn.to_out, "forward", "to_out"),
             (ff.ff1, "forward", "ff1"), (ff.ff2, "forward_fused_addcmul", "ff2")]
    roles = {}
    for part, attr, role in parts:
        _patch_b0(type(part), attr)
        roles[(id(part), attr)] = role
    facts = {"classes": {role: type(part).__name__ for part, _a, role in parts},
             "use_exp_ring_sdpa": str(getattr(attn, "use_exp_ring_sdpa", "no such attribute")),
             "sdpa_matmul_fidelity": str(getattr(attn, "sdpa_matmul_fidelity", "no such attribute")),
             "sdpa_step_fidelity": str(getattr(attn, "_sdpa_step_fidelity", "no such attribute")),
             "attn.sdpa_compute_kernel_config": _cfg_facts(getattr(attn, "sdpa_compute_kernel_config", None)),
             "attn.mm_compute_kernel_config": _cfg_facts(getattr(attn, "mm_compute_kernel_config", None)),
             "attn.qkv_compute_kernel_config": _cfg_facts(getattr(attn, "qkv_compute_kernel_config", None)),
             "block.mm_compute_kernel_config": _cfg_facts(getattr(blk, "mm_compute_kernel_config", None)),
             "block.ff1_compute_kernel_config": _cfg_facts(getattr(blk, "ff1_compute_kernel_config", None)),
             "ff1_output_dtype": str(getattr(ff, "ff1_output_dtype", "no such attribute")),
             "ff2_output_dtype": str(getattr(ff, "ff2_output_dtype", "no such attribute")),
             "calls": {}, "sdpa_calls": []}
    for part, _a, role in parts:
        for wname in ("weight", "bias"):
            w = getattr(part, wname, None)
            data = getattr(w, "data", None)
            if data is not None:
                try:
                    facts.setdefault("params", {})[f"{role}.{wname}"] = f"{list(data.shape)} {data.dtype}"
                except Exception:  # noqa: BLE001
                    pass
    L["fwd"]["b0steps"] = facts
    L["b0roles"] = roles
    if WREAD:
        _guard(L, "block00.w", lambda: _b0_weights(L, parts))
    saved = {}
    for fname in ("exp_ring_joint_scaled_dot_product_attention", "ring_joint_scaled_dot_product_attention",
                  "scaled_dot_product_attention"):
        fn = getattr(ttnn.transformer, fname, None)
        if fn is None:
            continue

        def spy(*args, _fn=fn, _name=fname, **kw):
            facts["sdpa_calls"].append({"op": _name, "kw": _kw_facts(kw),
                                        "args": [f"tensor {list(a.shape)} {a.dtype}" if isinstance(a, ttnn.Tensor)
                                                 else str(a)[:80] for a in args]})
            return _fn(*args, **kw)

        try:
            setattr(ttnn.transformer, fname, spy)
            saved[fname] = fn
        except Exception as exc:  # noqa: BLE001
            facts["sdpa_calls"].append({"op": fname, "spy_error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    L["b0sdpa"] = saved


def _b0_disarm(L):
    L["b0roles"] = None
    for fname, fn in (L.pop("b0sdpa", None) or {}).items():
        setattr(ttnn.transformer, fname, fn)
    try:
        f = L["fwd"]
        _write_json(f["dir"] / "b0steps.json", {**f["b0steps"], "points": {
            k: {a: m.get(a) for a in ("shape", "dtype", "kind", "dev_dtype", "dev_shape", "read_s", "skipped")}
            for k, m in f["points"].items() if k.startswith("block00.")}, "errors": f["errors"]})
    except Exception as exc:  # noqa: BLE001
        _log(f"b0steps.json not written: {type(exc).__name__}: {str(exc)[:300]}")


def _b0_step(L, role, orig, self, args, kw):
    facts = L["fwd"]["b0steps"]
    facts["calls"][role] = {"kw": _kw_facts(kw), "x": _kw_facts({"x": args[0]})["x"] if args else None}

    def pt(name, x, kind="sp_tp"):
        _guard(L, f"block00.s.{name}", lambda: _b0_point(L, name, x, kind))

    if role == "to_out":  # its input is the SDPA output with the heads concatenated
        pt("sdpa", args[0])
        bare = {k: v for k, v in kw.items() if k not in ("addcmul_a", "addcmul_b", "addcmul_scalar")}
        if kw.get("addcmul_a") is not None:  # the gated add rides in the matmul: the projection alone, beside it

            def beside():
                raw = orig(self, *args, **bare)
                _b0_point(L, "to_out", raw, "sp_tp")

            pt_name = "block00.s.to_out"
            _guard(L, pt_name, beside)
            facts["calls"][role]["to_out_point"] = "beside call of the same layer without the addcmul arguments"
            return orig(self, *args, **kw)
        out = orig(self, *args, **kw)
        pt("to_out", out)
        facts["calls"][role]["to_out_point"] = "the real call (no fused gate)"
        return out
    if role == "ff2":  # forward_fused_addcmul: matmul + reduce-scatter + gated residual in one op

        def beside():
            raw = type(self).forward(self, args[0], compute_kernel_config=kw.get("compute_kernel_config"),
                                     dtype=kw.get("dtype"), use_persistent_buffer=False)
            try:
                _b0_point(L, "ff2", raw, "sp_tp")
            finally:
                ttnn.deallocate(raw)

        _guard(L, "block00.s.ff2", beside)
        return orig(self, *args, **kw)
    out = orig(self, *args, **kw)
    if role in ("norm1", "norm2"):
        pt(f"{role}mod", out)
    elif role == "to_qkv":
        for name, t in zip("qkv", out):
            pt(name, t)
    elif role in ("norm_q", "norm_k"):
        pt(f"{role[-1]}n", out, "heads")
    elif role == "ff1":
        pt("ff1", out)
    return out


def _begin(L, n, kw):
    """The record and the cheap points of forward n, before its blocks run."""
    i = n - 1
    d = OUT / f"blocks-f{n}"
    d.mkdir(parents=True, exist_ok=True)
    have = [s for s in L["kept"] if (d / f"block{s:02d}.pt").exists()]
    f = {"n": n, "dir": d, "points": {}, "errors": [], "skipped": [], "read_s": 0.0, "t0": time.time(),
         "recheck": f"block{have[-1]:02d}" if have and not REDO else None, "resume_check": None,
         "on_disk_before": len(have),
         "adaln_route": "resident schedule tables (adaln_step_selector)" if "adaln_step_selector" in kw
         else "tables of the whole denoise (prepare_modulation, modulation_row_indices)"
         if "modulation_row_indices" in kw else "projection of temb in every block",
         "tile_row_map": "adaln_tile_map" in kw, "endpoint_timestep_kw": "endpoint_timestep" in kw,
         "pad_to": int(kw.get("pad_to") or 0), "traced": bool(kw.get("traced", False)), "dense": L.get("dense_next"),
         "lofi": L["lofi"].get(i), "x_source": L["x_source"].get(n)}
    L["fwd"] = L["fwds"][n] = f
    if L["rung"] is None:
        seq_len = getattr(L["pipeline"], "last_seq_len", None)
        L["rung"] = None if seq_len is None else int(seq_len.padded)
    if L["rung"] is not None and f["pad_to"] != L["rung"]:
        f["errors"].append(f"pad_to {f['pad_to']} is not the rung {L['rung']} the denoise chose")
    if L["sol_schedule"] and f["dense"] is not True:
        f["errors"].append(f"forward {n} does not run dense (dense flag {f['dense']}): not the dense arm")

    def inputs():
        x = _rows(_rd(kw["video_1BVC"], "rep", L), L["v"])
        xa = _rows(_rd(kw["audio_1BAC"], "rep", L), L["a"])
        value = dict(L["inputs_host"], hidden_states=x, audio_hidden_states=xa,
                     timestep=torch.tensor(L["t"][i], dtype=torch.float32),
                     endpoint_timestep=None if L["r"] is None else torch.tensor(L["r"][i], dtype=torch.float32))
        f["points"]["inputs"] = meta = {"kind": "dict", "hidden_states": [list(x.shape), str(x.dtype)],
                                        "audio_hidden_states": [list(xa.shape), str(xa.dtype)]}
        ref = L["ref"].get(i)
        if ref is not None:  # the authors' inputs of this forward, in fp32
            f["inputs_against_authors"] = {"x": _against(x.float(), ref["x"].float()),
                                           "xa": _against(xa.float(), ref["xa"].float())}
        WR.put(d / "inputs.pt", value, meta)

    def temb():
        raw = _rd(kw["timestep"], "rep", L)
        value = raw.reshape(-1, raw.shape[-1]).clone()
        f["points"]["temb"] = meta = {"kind": "rep", "shape": list(value.shape), "dtype": str(value.dtype),
                                      "read_shape": list(raw.shape)}
        WR.put(d / "temb.pt", value, meta)

    _guard(L, "inputs", inputs)
    _guard(L, "temb", temb)
    for role in ("context_embedder", "token_refiner"):
        if role in L["static"]:
            value = L["static"][role]
            f["points"][role] = meta = {"kind": "tp", "shape": list(value.shape), "dtype": str(value.dtype),
                                        "read": "once, when the request's text was refined"}
            WR.put(d / f"{role}.pt", value, meta)
        else:
            f["errors"].append(f"{role}: not read (prepare_static_sources did not pass the wrapper?)")
    return f


def _forward(self, *args, **kw):
    L = _mine(self)
    if L is None:
        return _tr0(self, *args, **kw)
    L["nfwd"] += 1
    n = (L["step"] if L["step"] is not None else -1) + 1
    if L["nfwd"] != n:
        L["errors"].append(f"transformer call {L['nfwd']} at step index {L['step']}: the counts disagree")
    if bool(kw.get("traced", False)):
        raise RuntimeError("T1843 refused: a traced forward (the wrapped parts would not run on a replay)")
    t0 = time.time()
    if n not in L["read"]:
        out = _tr0(self, *args, **kw)
        ttnn.synchronize_device(self.mesh_device)
        L["plain_s"][n] = round(time.time() - t0, 2)
        _log(f"forward {n}: not read, {L['plain_s'][n]} s")
        return out
    f = _begin(L, n, kw)
    _log(f"forward {n}: read-back starts ({f['on_disk_before']} blocks on disk, route: {f['adaln_route']}, "
         f"dense {f['dense']}, x from {f['x_source']})")
    L["reading"] = True
    try:
        out = _tr0(self, *args, **kw)
        ttnn.synchronize_device(self.mesh_device)
    finally:
        L["reading"] = False

    def velocity():  # before the loop scales it in place for the step
        for name, value, rows, key in (("v", out[0], L["v"], "v"), ("va", out[1], L["a"], "va")):
            _point(L, name, value, "rep", rows, light=True)
        ref = L["ref"].get(n - 1)
        if ref is not None and "v" in ref:
            f["v_against_authors"] = {
                "v": _against(_rows(_rd(out[0], "rep", L), L["v"]).float(), ref["v"].float()),
                "va": _against(_rows(_rd(out[1], "rep", L), L["a"]).float(), ref["va"].float())}

    _guard(L, "v", velocity)
    f["seconds"] = round(time.time() - t0, 2)
    _log(f"forward {n}: {f['seconds']} s with reads ({f['read_s']:.1f} s reading), {len(f['skipped'])} skipped, "
         f"{len(f['errors'])} errors; v against the authors: {json.dumps(f.get('v_against_authors'))[:400]}")
    return out


MiniMaxH3Transformer3DModel.prepare_static_sources = _pss
MiniMaxH3Transformer3DModel.prologue = _prologue
MiniMaxH3Transformer3DModel.forward = _forward
MiniMaxH3Transformer3DModel.set_sol_dense_step = _dense
MiniMaxH3TransformerBlock.forward = _block
if MID is not None:
    MiniMaxH3Attention.forward = _attn


# ---- class-level wrappers of the pipeline ----
_tsr0 = pf.MiniMaxH3FlashPipeline._timestep_rows
_bs0 = pf.MiniMaxH3FlashPipeline._before_step
_denoise0 = pf.MiniMaxH3FlashPipeline._denoise
_SIG = inspect.signature(_denoise0)


def _tsr(self, timestep, endpoint):
    L = G["live"]
    if L is not None:
        try:
            L["tsr"].append({"after_step_index": L["step"],
                             "t": [float(v) for v in torch.as_tensor(timestep).flatten()],
                             "r": None if endpoint is None else [float(v) for v in torch.as_tensor(endpoint).flatten()]})
        except Exception:  # noqa: BLE001 (a record only)
            pass
    return _tsr0(self, timestep, endpoint)


def _feed(self, L):
    """Right before forward 2: keep our own latents, then put the authors' inputs of forward 2 in their place."""
    ref = L["ref"][1]
    caps = self.arena_caps
    d = OUT / "blocks-f2"
    d.mkdir(parents=True, exist_ok=True)
    ours_x = _rows(_rd(self._tt_video.value, "rep", L), L["v"]).clone()
    ours_xa = _rows(_rd(self._tt_audio.value, "rep", L), L["a"]).clone()
    WR.put(d / "ours-x-after-f1.pt", {"x": ours_x, "xa": ours_xa, "note": "our port's latents after its own forward 1 "
                                      "from the start noise, as read from the device, before the authors' were fed"})
    feed = {"ours_after_f1_against_authors": {"x": _against(ours_x.float(), ref["x"].float()),
                                              "xa": _against(ours_xa.float(), ref["xa"].float())}}
    for key, state, rows, cap in (("x", self._tt_video, L["v"], caps.video_rows),
                                  ("xa", self._tt_audio, L["a"], caps.audio_rows)):
        given = ref[key].reshape(rows, -1).float()
        state.update(self._pad_host_rows(given, cap).reshape(1, 1, cap, -1), traced=False, dtype=ttnn.bfloat16,
                     device=self.mesh_device)
        back = _rows(_rd(state.value, "rep", L), rows).reshape(rows, -1)
        feed[f"{key}_on_device_equals_bf16_of_authors"] = bool(torch.equal(back.float(), given.to(torch.bfloat16).float()))
        feed[f"{key}_bf16_rounding"] = _against(back.float(), given)
    ttnn.synchronize_device(self.mesh_device)
    L["feed_facts"] = feed
    L["x_source"][2] = f"the authors' x, xa of {REF / 'forward01.pt'}, uploaded as bf16"
    _log(f"feed before forward 2: {json.dumps(feed)[:900]}")
    if not (feed["x_on_device_equals_bf16_of_authors"] and feed["xa_on_device_equals_bf16_of_authors"]):
        raise RuntimeError("T1843 refused: the latents on the device are not the authors' inputs of forward 2")


def _before_step(self, transformer, step):
    _bs0(self, transformer, step)
    L = G["live"]
    if L is None:
        return
    L["step"] = int(step)
    L["lofi"][int(step)] = step in getattr(self, "_lofi_steps", ())
    if _stop_asked():
        raise Stop(f"stop asked before forward {step + 1}")
    if step + 1 > max(L["read"]):
        raise Stop(f"forward {step + 1} is past the last one to read")
    if step + 1 in L["read"] and _out_of_time():
        raise Stop(f"no time left to read forward {step + 1}: not started")
    if step == 1 and L["feed"]:
        _feed(self, L)


def _denoise(self, *args, **kw):
    armed = G["armed"]
    if getattr(self, "_warming", False) or armed is None:
        return _denoise0(self, *args, **kw)
    G["calls"] += 1
    if G["calls"] > 1:
        raise RuntimeError("T1843 refused: a second denoise call in the request (a low-res or refine stage)")
    bound = _SIG.bind(self, *args, **kw)
    bound.apply_defaults()
    a = bound.arguments
    tr, layout, sch, asch = a["transformer"], a["layout"], a["scheduler"], a["audio_scheduler"]
    if a["vsa_grid"] is not None or a["first_stage"] or a["after_lowres"]:
        raise RuntimeError("T1843 refused: a VSA or low-res denoise (the rows or the forwards are not the plain ones)")
    if layout.num_condition_video_rows or layout.num_condition_audio_rows:
        raise RuntimeError("T1843 refused: the request has condition rows; the case is text only")
    if pm._step_cache_threshold(a["step_cache_default"]) > 0:
        raise RuntimeError("T1843 refused: the step cache is on for this request; send with MINIMAX_H3_STEP_CACHE=0")
    l_len, v, au = int(layout.text_indices.shape[0]), int(a["video_rows"].shape[0]), int(a["audio_rows"].shape[0])
    seq = int(layout.sequence_length)
    if seq != l_len + v + au:
        raise RuntimeError(f"T1843 refused: packed length {seq} is not text {l_len} + audio {au} + video {v}")
    kept = tuple(int(s) for s in self.flash_layout.kept_blocks)
    if len(kept) != tr.num_blocks:
        raise RuntimeError(f"T1843 refused: {tr.num_blocks} blocks in the model, {len(kept)} kept slots in the layout")
    ranges = {"text": [0, l_len], "audio": [l_len, l_len + au], "video": [l_len + au, seq]}
    in_order = all(torch.equal(getattr(layout, f"{name}_indices").long(), torch.arange(lo, hi))
                   for name, (lo, hi) in ranges.items())
    endpoints = self._step_endpoints(sch, asch)
    t = [[float(sch.timesteps[i]), float(asch.timesteps[i])] for i in range(len(sch.timesteps))]
    r = None if endpoints is None else [[float(endpoints[0][i]), float(endpoints[1][i])] for i in range(len(t))]
    row_slot, roles = pm.build_slot_routing(layout, roles=self.adaln_slot_roles)
    ref, x_source = {}, {1: f"the start noise files of {NOISE}"}
    for i in sorted({n - 1 for n in armed["read"]} | ({1} if armed["feed"] else set())):
        path = REF / f"forward{i:02d}.pt"
        if path.exists():
            ref[i] = _load(path)
        elif i == 1 and armed["feed"]:
            raise RuntimeError(f"T1843 refused: {path} (the authors' inputs of forward 2) is not there")
    if armed["feed"]:
        got = [float(x) for x in torch.as_tensor(ref[1]["timestep"]).flatten()]
        if ref[1]["x"].numel() != v * a["video_rows"].shape[-1] or ref[1]["xa"].numel() != au * a["audio_rows"].shape[-1]:
            raise RuntimeError(f"T1843 refused: forward01.pt holds x {tuple(ref[1]['x'].shape)}, xa "
                               f"{tuple(ref[1]['xa'].shape)}; this request has {v} video and {au} audio rows")
        if len(got) != 2 or max(abs(got[k] - t[1][k]) for k in range(2)) > 2e-6:
            raise RuntimeError(f"T1843 refused: forward01.pt is at timestep {got}, our second forward at {t[1]}")
    prompt_host = None
    try:
        pe = a["prompt_embeds"]
        prompt_full = pe if torch.is_tensor(pe) else local_device_to_torch(pe)
        prompt_host = prompt_full.reshape(-1, prompt_full.shape[-1])[:l_len].clone().unsqueeze(0)
    except Exception as exc:  # noqa: BLE001 (inputs.pt then has no encoder_hidden_states)
        _log(f"prompt embeds not read: {type(exc).__name__}: {str(exc)[:200]}")
    prompt_fed = None
    if os.environ.get("T1843_FEED_PROMPT") == "1":  # arm: the authors' prompt rows in place of our text encoder's
        theirs = _load(Path(os.environ["T1843_PROMPT_ROWS"]))["encoder_hidden_states"].float()
        theirs = theirs.reshape(-1, theirs.shape[-1])
        if prompt_host is None or torch.is_tensor(pe) or tuple(theirs.shape) != tuple(prompt_host.shape[1:]):
            raise RuntimeError(f"T1843 refused: the authors' prompt rows {tuple(theirs.shape)} do not fit ours "
                               f"{None if prompt_host is None else tuple(prompt_host.shape)}")
        new = prompt_full.clone().float()
        new.reshape(-1, new.shape[-1])[:l_len] = theirs
        a["prompt_embeds"] = bf16_tensor(new, device=self.mesh_device)
        back = local_device_to_torch(a["prompt_embeds"]).float()
        if tuple(back.shape) != tuple(prompt_full.shape):
            raise RuntimeError(f"T1843 refused: the fed prompt rows came back as {tuple(back.shape)}, ours were "
                               f"{tuple(prompt_full.shape)}")
        prompt_fed = {"ours_against_authors": _against(prompt_host[0].float(), theirs),
                      "fed_against_authors": _against(back.reshape(-1, back.shape[-1])[:l_len], theirs),
                      "source": os.environ["T1843_PROMPT_ROWS"]}
        prompt_host = back.reshape(-1, back.shape[-1])[:l_len].clone().unsqueeze(0)
        _log(f"prompt rows fed: {json.dumps(prompt_fed)[:600]}")
    po, apo = tr._output_projections or (tr.proj_out, tr.audio_proj_out)
    roles_map = {id(tr.proj_in): "proj_in", id(tr.audio_proj_in): "audio_proj_in",
                 id(tr.context_embedder): "context_embedder", id(tr.token_refiner): "token_refiner",
                 id(tr.norm_out): "norm_out", id(po): "proj_out", id(apo): "audio_proj_out"}
    for part in (tr.proj_in, tr.audio_proj_in, tr.context_embedder, tr.token_refiner, tr.norm_out, po, apo):
        _patch_after(type(part))
    caps = self.arena_caps
    L = {
        "tr_id": id(tr), "roles": roles_map, "blocks": {id(b): i for i, b in enumerate(tr.transformer_blocks)},
        "kept": kept, "sp_axis": tr.sp_mesh_axis, "tp_axis": tr.tp_mesh_axis, "read": set(armed["read"]),
        "feed": armed["feed"], "seq": seq, "v": v, "a": au, "l": l_len, "rung": None, "phase": None, "reading": False,
        "in_block": None, "step": None, "nfwd": 0, "static": {}, "fwds": {}, "fwd": None, "errors": [], "tsr": [],
        "lofi": {}, "plain_s": {}, "ref": ref, "x_source": x_source, "t": t, "r": r, "dense_next": None,
        "sol_schedule": getattr(self, "_sol_schedule", None) is not None, "pipeline": self, "prompt_len": l_len,
        "sigmas": [[float(s) for s in sch.sigmas], [float(s) for s in asch.sigmas]],
        "dt": [[float(sch.step_coefficient(i)), float(asch.step_coefficient(i))] for i in range(len(t))],
        "roles_slots": list(roles),
        "inputs_host": {
            "encoder_hidden_states": prompt_host, "timestep_indices": row_slot.clone(),
            "token_tags": layout.token_tags.clone(), "position_ids": layout.position_ids.clone(),
            # the rows of each stream in the SAVED packed points (the device's order); the layout's own lists beside
            "text_indices": torch.arange(*ranges["text"]), "video_indices": torch.arange(*ranges["video"]),
            "audio_indices": torch.arange(*ranges["audio"]), "layout_text_indices": layout.text_indices.clone(),
            "layout_video_indices": layout.video_indices.clone(), "layout_audio_indices": layout.audio_indices.clone(),
            "layout_matches_device_order": in_order, "slot_roles": list(roles),
            "row_order": "the device's packed order: text | audio | video (padding rows not saved); token_tags, "
                         "position_ids and timestep_indices are in the layout's order"},
    }
    G["facts"].update(
        layout={"order": "text | audio | video | padding", **ranges, "sequence_length": seq,
                "layout_indices_match_device_order": in_order, "padding_saved": False,
                "streams": {"text_rows": l_len, "audio_rows": au, "video_rows": v,
                            "note": "proj_in, audio_proj_in, context_embedder and token_refiner run on separate "
                                    "streams (cap-sized buffers, real rows first); the blocks run on the packed rows"},
                "caps": {"prompt": int(caps.prompt), "video_rows": int(caps.video_rows),
                         "audio_rows": int(caps.audio_rows)}},
        slot_map={"kept": list(kept), "dropped": [int(s) for s in self.flash_layout.dropped_blocks],
                  "our_block_to_authors_slot": {str(i): s for i, s in enumerate(kept)}},
        mesh={"shape": str(getattr(self.mesh_device, "shape", None)), "sp_axis": tr.sp_mesh_axis,
              "tp_axis": tr.tp_mesh_axis, "sp_factor": int(self.sp_factor), "tp_factor": int(self.tp_factor)},
        schedule={"video_sigmas": L["sigmas"][0], "audio_sigmas": L["sigmas"][1], "timesteps": t, "endpoints": r,
                  "video_shift": float(self.video_shift), "audio_shift": float(self.audio_shift),
                  "gate": float(self.flash_layout.gate), "slot_roles": list(roles)},
        switches={"trace_denoise": bool(self.trace_denoise), "bucket_denoise": bool(self.bucket_denoise),
                  "dynamic_length": bool(self.dynamic_length), "sol_schedule": L["sol_schedule"],
                  "step_cache_default_of_the_request": a["step_cache_default"], "step_cache": "off",
                  "precompute_adaln_modulation": bool(getattr(self, "precompute_adaln_modulation", False)),
                  "temb_from_host": bool(getattr(tr, "temb_from_host", False)),
                  "output_projections_swapped": tr._output_projections is not None},
    )
    if not in_order:
        _log("WARNING: the layout's index lists are not the device's row order [text | audio | video]")
    G["live"] = L
    t0 = time.time()
    L["prompt_fed"] = prompt_fed
    if HIFI4["calls"]:
        _log(f"HiFi4 arm: {HIFI4['calls']} compute configs were built at HiFi4")
    try:
        return _denoise0(*bound.args, **bound.kwargs)
    finally:
        G["live"] = None
        G["last"] = L
        _log(f"denoise call left after {time.time() - t0:.1f} s, {L['nfwd']} forwards")


pf.MiniMaxH3FlashPipeline._timestep_rows = _tsr
pf.MiniMaxH3FlashPipeline._before_step = _before_step
pf.MiniMaxH3FlashPipeline._denoise = _denoise


# ---- per forward: scalars.json, points.json, DONE ----
def _expected(L):
    slots = [s for s in L["kept"] if SLOTS is None or s in SLOTS]
    names = ["inputs", "temb", "context_embedder", "token_refiner", "proj_in", "audio_proj_in", "packed"]
    for s in slots:
        if MID is not None and (MID == "all" or s in MID):
            names.append(f"block{s:02d}.mid")
        names.append(f"block{s:02d}")
    return names + ["norm_out", "proj_out", "audio_proj_out", "v", "va"]


def _slot_levels(L, i):
    """The per-slot levels of step i as the pipeline's rule sets them (t and r of each adaLN slot)."""
    aug = float(getattr(pm, "MINIMAX_H3_KEYFRAME_NOISE_AUG", 0.999))
    cond_audio = float(getattr(pm, "MINIMAX_H3_AUDIO_CONDITION_TIMESTEP", 1.0))
    tv, ta = L["t"][i]
    rv, ra = L["r"][i] if L["r"] is not None else (None, None)
    rule = {"video": (tv, rv), "audio": (ta, ra), "condition_video": (max(tv, aug), max(tv, aug)),
            "condition_audio": (cond_audio, cond_audio)}
    none = (None, None)
    return [rule.get(role, none)[0] for role in L["roles_slots"]], [rule.get(role, none)[1] for role in L["roles_slots"]]


def _finalize(L, n):
    f, i = L["fwds"][n], n - 1
    f["errors"] += WR.drain()
    names = _expected(L)
    missing = [name for name in names if not (f["dir"] / f"{name}.pt").exists()]
    lost = [name for name in missing if name not in f["skipped"]]
    if lost:  # neither on disk nor skipped for time: its wrapper never ran (sending again would not help)
        f["errors"].append(f"{len(lost)} points were never offered to the reader: {lost[:8]}")
    lt, lr, seen = [], [], None
    try:  # a record only: was a time embedding made for exactly this step's levels
        lt, lr = _slot_levels(L, i)
        seen = [c for c in L["tsr"] if len(c["t"]) == len(lt) and max(abs(x - y) for x, y in zip(c["t"], lt)) < 1e-6
                and (c["r"] is None or lr[0] is None or max(abs(x - y) for x, y in zip(c["r"], lr)) < 1e-6)]
    except Exception as exc:  # noqa: BLE001
        _log(f"slot levels not checked: {type(exc).__name__}: {str(exc)[:200]}")
    ref = L["ref"].get(i)
    authors = None
    if ref is not None:
        at = [float(x) for x in torch.as_tensor(ref["timestep"]).flatten()]
        ar = [float(x) for x in torch.as_tensor(ref["r"]).flatten()] if "r" in ref else None
        authors = {"file": str(REF / f"forward{i:02d}.pt"), "timestep": at, "r": ar,
                   "timestep_minus_ours": [at[k] - L["t"][i][k] for k in range(2)],
                   "r_minus_ours": None if ar is None or L["r"] is None else [ar[k] - L["r"][i][k] for k in range(2)]}
    pipe = L["pipeline"]
    scalars = {
        "forward": n, "step_index": i,
        "video": {"sigma": L["sigmas"][0][i], "timestep": L["t"][i][0], "r": None if L["r"] is None else L["r"][i][0],
                  "shift": float(pipe.video_shift), "dt": L["dt"][i][0]},
        "audio": {"sigma": L["sigmas"][1][i], "timestep": L["t"][i][1], "r": None if L["r"] is None else L["r"][i][1],
                  "shift": float(pipe.audio_shift), "dt": L["dt"][i][1]},
        "dt_note": "dt = r - t = sigma - sigma_next: the step is x + dt * v",
        "dt_forward1_to_forward2": {"video": L["dt"][0][0], "audio": L["dt"][0][1]},
        "timestep_handed_to_the_model": "temb.pt: the host time embedding of (t, r) of each adaLN slot "
                                        "(temb_from_host); the model gets no scalar timestep",
        "slot_roles": L["roles_slots"], "slot_levels_rule": {"t": lt, "r": lr},
        "slot_levels_embedded": None if seen is None else bool(seen), "timestep_rows_calls": L["tsr"][:24],
        "gate": float(pipe.flash_layout.gate), "authors": authors,
        "traced": f["traced"], "dense": f["dense"], "lofi": f["lofi"], "adaln_route": f["adaln_route"],
        "tile_row_map": f["tile_row_map"], "endpoint_timestep_kw": f["endpoint_timestep_kw"], "pad_to": f["pad_to"],
        "x_source": f["x_source"], "inputs_against_authors": f.get("inputs_against_authors"),
        "v_against_authors": f.get("v_against_authors"), "feed": L.get("feed_facts") if n == 2 else None,
        "seconds": f.get("seconds"), "read_s": round(f["read_s"], 1), "resume_check": f["resume_check"],
        "points": f["points"], "order": names, "missing": missing, "skipped": f["skipped"],
        "errors": f["errors"] + L["errors"],
    }
    _write_json(f["dir"] / "scalars.json", scalars)
    bad = [name for name, meta in f["points"].items() if meta.get("nonfinite")]
    ok = not missing and not scalars["errors"] and not f["skipped"] and SLOTS is None and f["traced"] is False
    marker = OUT / (f"DONE-f{n}" if ok else f"PARTIAL-f{n}")
    (OUT / f"PARTIAL-f{n}").unlink(missing_ok=True)
    marker.write_text(json.dumps({"forward": n, "points": len(names) - len(missing), "missing": missing[:60],
                                  "skipped": len(f["skipped"]), "errors": scalars["errors"][:8],
                                  "nonfinite_points": bad[:20], "slots_limited": SLOTS is not None,
                                  "at": time.strftime("%Y-%m-%d %H:%M:%S %Z")}) + "\n")
    f["done"] = ok
    if scalars["errors"]:  # the job script ends with 6 on this file, not with "send again"
        (OUT / "failed").write_text(f"forward {n}: " + "; ".join(scalars["errors"][:4])[:900] + "\n")
    _points_json(L)
    _log(f"forward {n}: {marker.name}; {len(names) - len(missing)} of {len(names)} points on disk, "
         f"{len(f['skipped'])} skipped, errors {scalars['errors'][:3]}, non-finite in {bad[:6]}, "
         f"levels embedded {None if seen is None else bool(seen)}")
    return ok


def _points_json(L=None):
    path = OUT / "points.json"
    doc = {}
    if path.exists():
        try:
            doc = json.loads(path.read_text())
        except Exception:  # noqa: BLE001
            doc = {}
    doc.update(task=1843, written_by="tt-project/t1843/drive1843.py", tree=os.environ.get("T1843_SHA"),
               build=os.environ.get("T1843_BUILD"),
               case={"seed": SEED, "frames": FRAMES, "width": W, "height": H, "forwards": FORWARDS, "task": "t2va"},
               noise=G["noise"], **G["facts"])
    doc.setdefault("forwards", {})
    doc.setdefault("jobs", [])
    if L is not None:
        doc["points"] = {"order": _expected(L),
                         "shapes": "packed points [1, sequence_length, C] in the layout's row order; stream points "
                                   "[1, rows, C]; temb [slots, width]; proj_out and audio_proj_out cover every packed row",
                         "mid": "blockNN.mid = residual + gate_msa * attn, the hidden state after the attention half"}
        doc["layout"]["rung"] = L["rung"]
        doc["layout"]["padding_rows"] = None if L["rung"] is None else L["rung"] - L["seq"]
        for n, f in L["fwds"].items():
            doc["forwards"][str(n)] = {
                "folder": f"blocks-f{n}", "done": f.get("done"), "seconds": f.get("seconds"),
                "read_s": round(f["read_s"], 1), "adaln_route": f["adaln_route"], "dense": f["dense"],
                "traced": f["traced"], "lofi": f["lofi"], "x_source": f["x_source"], "skipped": f["skipped"],
                "errors": f["errors"], "resume_check": f["resume_check"],
                "points": {name: {k: m.get(k) for k in ("shape", "dtype", "kind", "read_s", "resumed", "skipped", "dev_dtype",
                                                               "dev_shape")
                                  if m.get(k) is not None} for name, m in f["points"].items()}}
    _write_json(path, doc)


def _fail(where, exc):
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    (OUT / "error.txt").write_text(f"{where}\n{text}")
    (OUT / "failed").write_text(f"{where}: {type(exc).__name__}: {str(exc)[:600]}\n")
    _log(f"FAILED {where}: {type(exc).__name__}: {str(exc)[:600]}")
    _log("TRACE " + text[-3000:])


def _run(mesh_device):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("stopped", "failed", "error.txt"):
        (OUT / name).unlink(missing_ok=True)
    want = {"f1": [1], "f2": [2], "both": [1, 2]}[MODE]
    if REDO:
        for n in want:
            (OUT / f"DONE-f{n}").unlink(missing_ok=True)
    todo = [n for n in want if not (OUT / f"DONE-f{n}").exists()]
    if not todo:
        _log(f"mode {MODE}: every DONE file is there, nothing to do")
        return
    prompt = PROMPT_FILE.read_text()
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    record = {}
    try:
        record = json.loads((REF / "record.json").read_text())
    except Exception as exc:  # noqa: BLE001
        _log(f"record.json of the authors' run not read: {type(exc).__name__}")
    G["facts"]["prompt"] = {"file": str(PROMPT_FILE), "chars": len(prompt), "sha256": prompt_sha,
                            "authors_sha256": record.get("prompt_sha256"),
                            "same_as_authors": None if "prompt_sha256" not in record
                            else record["prompt_sha256"] == prompt_sha}
    if G["facts"]["prompt"]["same_as_authors"] is False:
        _log("WARNING: the prompt's sha256 is not the one in the authors' record.json")
    job = {"at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "mode": MODE, "todo": todo, "pid": os.getpid(),
           "mid": _mid or None, "slots": _slots or None, "redo": REDO,
           "env": {k: os.environ.get(k) for k in (*FILE_KEYS, *ABSENT_KEYS, *ZERO_KEYS, *RECORD_KEYS)}}
    t0 = time.time()
    try:
        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="t2va",
            dit_fsdp=False, vae_output_type="yuv420", warmup=False, flash_path=FLASH,
            # the arm with no AdaLN tables at all: T1843_PRECOMP=0 beside MINIMAX_H3_ADALN_PRECOMPUTE=0
            **({"precompute_adaln_modulation": False} if os.environ.get("T1843_PRECOMP") == "0" else {}))
        ladder = _serve_ladder(pipeline)
        if pipeline.trace_denoise:
            raise RuntimeError("T1843 refused: this preset traces its denoise (trace_denoise); the read-backs need "
                               "the untraced path")
    except Exception as exc:  # noqa: BLE001
        _fail("create_pipeline", exc)
        return
    job["load_s"] = round(time.time() - t0, 1)
    _log(f"loaded in {job['load_s']} s; mode {MODE}, forwards to read {todo}; ladder near the case "
         f"{[r for r in ladder if 30000 < r < 37000]}; {'deadline in %.0f s' % (DEADLINE - time.time()) if DEADLINE else 'no deadline'}")

    def leave(why):
        (OUT / "stopped").write_text(why + "\n")
        _log(f"stops: {why}")

    if _stop_asked() or (DEADLINE and DEADLINE - time.time() < 45):
        leave("before the request: stop asked or under 45 s left")
        return

    def on_event(ev):
        if type(ev).__name__ != "DenoiseStep":
            return
        L, n = G["live"], int(ev.step)
        if L is None:
            return
        if L["nfwd"] != n:
            L["errors"].append(f"after step {n} the transformer wrapper has seen {L['nfwd']} forwards "
                               "(a step cache or another path ran the model)")
        if L["rung"] is None:
            L["rung"] = int(pipeline.last_seq_len.padded)
        if n in L["read"]:
            _finalize(L, n)
        if n >= max(L["read"]):
            raise Stop(f"forward {n} is the last one to read: the denoise loop ends here, no decode")
        if _stop_asked():
            raise Stop(f"stop asked after forward {n}")
        if n == 1 and 1 in L["read"] and DEADLINE:
            left, need = DEADLINE - time.time(), 0.85 * (L["fwds"][1].get("seconds") or 0.0) + 15.0
            if left < need:
                raise Stop(f"after forward 1: {left:.0f} s left, forward 2 needs about {need:.0f} s; a second job does f2")

    G["armed"] = {"read": set(todo), "feed": 2 in todo}
    os.environ["H3_SOL_DENSE_JOB"] = "1"  # the dense arm of task 1792's kit: every forward dense
    job["env_at_call"] = {"H3_SOL_DENSE_JOB": "1"}
    t1 = time.time()
    try:
        pipeline(prompt, seed=SEED, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES,
                 height=H, width=W)
        raise RuntimeError("the request ran to its end: the denoise loop was not stopped after the last read forward")
    except Stop as stop:
        leave(str(stop))
    except Exception as exc:  # noqa: BLE001
        _fail("pipeline call", exc)
    finally:
        G["armed"] = None
        late = WR.drain()
        L = G.get("last")
        job.update(request_s=round(time.time() - t1, 1), writer_errors_late=late,
                   done={str(n): (OUT / f"DONE-f{n}").exists() for n in want},
                   plain_forward_s=None if L is None else L["plain_s"],
                   denoise_errors=None if L is None else L["errors"])
        if L is not None:
            for n in sorted(L["read"]):  # a forward that started and never reached its step's end
                if n in L["fwds"] and "done" not in L["fwds"][n]:
                    try:
                        _finalize(L, n)
                    except Exception as exc:  # noqa: BLE001
                        _log(f"forward {n} not closed: {type(exc).__name__}: {str(exc)[:300]}")
        try:
            _points_json(L)
            doc = json.loads((OUT / "points.json").read_text())
            doc["jobs"].append(job)
            _write_json(OUT / "points.json", doc)
        except Exception as exc:  # noqa: BLE001
            _log(f"points.json not written: {type(exc).__name__}: {str(exc)[:300]}")
        _log(f"job ends: {json.dumps(job, default=str)[:1500]}")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1843(mesh_device):
    def term(*_):
        G["term"] = True
        try:
            STOP_FILE.touch()
        except OSError:
            pass

    signal.signal(signal.SIGTERM, term)
    _run(mesh_device)
