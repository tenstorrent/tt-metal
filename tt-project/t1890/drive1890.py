# t1890 device driver: Q / K capture of the Flash sparse route on yyz2-d30u08 (design by ltx-rt-mac, notes
# 6efd183ceb90cfcc and 263fa0bcbce0a532 of 12-14). One arm = one route of the hedgehog case, seed 42, 243 frames,
# 1344x768, Flash at 6 forwards, run by the packet kit's drive1842.py itself (loaded as a module, T1890_BASE: same
# references, noise rule and call as the saved layouts v6 / t6), under schedule S: forwards 1-2 dense, the first two and
# the last two kept blocks dense on every forward (task 1882's driver patch, T1882_EDGE_LAST=2), all other calls sparse.
# One clip of seed 41 is rendered first and not kept. Nothing here changes the tree: every hook is a patch in this job.
#
# At forward T1890_FORWARD (3) of the seed-42 denoise, for kept blocks T1890_INTERIOR (2) and T1890_EDGE (45 on fl2va,
# 47 on ref2va: original block 48), files in $T1890_DUMP (kIII = kept index):
#   f3-kIII-{q,k}.u16.npy       Q / K as the attention gets them (output of norm_q / norm_k: per-head RMS norm, head
#                               split and rotary step are ONE fused op, so after-norm and after-rotary cannot be read
#                               apart), [1, 56 heads, padded rows, 128], bf16 bit patterns as uint16, pad rows included
#   f3-kIII-{q,k}-sum.f32.npy   host sums over the REAL rows of each 64-row block, [56, blocks, 128] (float64 sum -> f32)
#   f3-kIII-{q,k}-tail.u16.npy  the 64 rows of the block that holds logical_n (real rows first, then pad rows)
#   interior block only, read inside the device pre-pass of that very call:
#   f3-kIII-qbar.u16.npy        the device's Q block means [8 shards, 56, nb_pad, 128] (bf16 bits)
#   f3-kIII-kc.u16.npy          the device's gathered K block means [56, 8 * nb_pad, 128] (bf16 bits)
#   f3-kIII-mask.u8.npy         the mask words the pre-pass produced, one uint32 word (0 / 1) per (head, Q block,
#                               K block), [8, 56, nb_pad, 8 * nb_pad]; -mask.bits.npy = np.packbits(axis=-1) of it
#   f3-kIII-const-<name>.npy    the route constants on the device (const_or, valid_blocks, base, sink_cols, ...)
#   layout-<field>.npy          the packed layout the denoise got (text_indices, audio_indices, video_indices, tags)
#   calls.jsonl                 one row per attention call of the clip (forward, kept block, original block, ops seen)
#   meta.json, then DONE (only when every file is there, no dump error, and the clip itself is done)
# The edge block runs dense under schedule S: its row in calls.jsonl is the evidence; it has no device mask.
# A dump error is kept in meta.json and never raised: the clip goes on.
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

SEED = 42
BASE_FILE = os.environ["T1890_BASE"]
DUMP = Path(os.environ["T1890_DUMP"])
FWD = int(os.environ.get("T1890_FORWARD", "3"))
INTERIOR = int(os.environ.get("T1890_INTERIOR", "2"))
EDGE = int(os.environ["T1890_EDGE"])
ORIGINAL = {INTERIOR: 2, EDGE: 48}  # the original block each kept index must be; checked against kept_blocks
EDGE_LAST = int(os.environ.get("T1882_EDGE_LAST", "0") or 0)
BLOCK = 64
WANT_ENV = {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "1", "MINIMAX_H3_DYNAMIC_LENGTH": "0", "T1882_EDGE_LAST": "2"}
_bad = {k: os.environ.get(k) for k, v in WANT_ENV.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1890 refused: not this job's env: {_bad}")
PREFIXES = ("MINIMAX_H3_", "H3_", "LTX_", "T1809_", "T1882_", "T1890_")
ARM_DIR = Path(os.environ["T1809_ROOT"])  # drive1842.py keeps one root per arm
HAD_DONE = (DUMP / "DONE").exists()


def _prepare():
    """Before the device opens: a dump that is not DONE is taken again from an empty folder, and the clip with it."""
    DUMP.mkdir(parents=True, exist_ok=True)
    if HAD_DONE:
        return
    for p in DUMP.iterdir():
        if p.is_file() and (p.suffix in (".npy", ".tmp", ".jsonl") or p.name in ("meta.json", "INCOMPLETE")):
            p.unlink()
    for p in (ARM_DIR / "done", ARM_DIR / "stopped", ARM_DIR / f"s{SEED}" / "done"):
        p.unlink(missing_ok=True)


_prepare()
_spec = importlib.util.spec_from_file_location("drive1808_base", BASE_FILE)
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)  # its own asserts raise here, before the device opens
d.SEEDS = [SEED]
d.WARM = d.WARM[:1]  # one untimed clip of seed 41 ahead of the captured clip, as the packet's v6 / t6 jobs had
d.BASE = d.ROOT
signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())

import pytest  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from loguru import logger  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as am  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as spm  # noqa: E402
from models.tt_dit.models.transformers.minimax_h3 import transformer_minimax_h3 as tm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pfm  # noqa: E402

Attention = am.MiniMaxH3Attention
Transformer = tm.MiniMaxH3Transformer3DModel
Pipeline = pfm.MiniMaxH3FlashPipeline
ST = {"live": None, "fwd": 0, "cur": None, "path": [], "attn": {}, "norm": {}, "mesh": None, "patched": {}, "errors": [],
      "denoise": [], "files": {}, "ops_wrapped": [], "other_denoise": 0, "unknown_attn": 0, "requests": [], "t0": time.time(),
      "mask_obj": None}


def _err(e):
    return f"{type(e).__name__}: {str(e)[:400]}"


def _note_error(where, e):
    ST["errors"].append({"where": where, "error": _err(e)})
    logger.warning(f"T1890 dump error at {where}: {_err(e)}")


def _save(name, array):
    """np.save through a temp file; the file's sha256, shape and dtype go to meta.json."""
    path = DUMP / name
    tmp = DUMP / (name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    h = hashlib.sha256()
    with open(tmp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    os.replace(tmp, path)
    ST["files"][name] = {"shape": list(array.shape), "dtype": str(array.dtype), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def _composer(mesh, tp, sp, tp_dim, sp_dim):
    dims = [0, 0]
    dims[tp], dims[sp] = tp_dim, sp_dim
    return ttnn.ConcatMesh2dToTensor(mesh, dims=dims, mesh_shape=tuple(mesh.shape))


def _bf16_bits(host):
    """(uint16 bf16 bit patterns, exact): exact is False when a float32 read had bits below the bf16 mantissa."""
    if host.dtype == torch.bfloat16:
        return host.contiguous().view(torch.int16).numpy().view(np.uint16), True
    x = host.float().contiguous().numpy().view(np.uint32)
    flat = x.reshape(x.shape[0] * x.shape[1], -1) if x.ndim > 2 else x.reshape(1, -1)
    out = np.empty(flat.shape, np.uint16)
    exact = True
    for i in range(flat.shape[0]):
        exact = exact and not bool((flat[i] & 0xFFFF).any())
        out[i] = (flat[i] >> 16).astype(np.uint16)
    return out.reshape(x.shape), exact


def _floats(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _small(host):
    """A device constant as uint8 when it holds small whole numbers, else float32."""
    x = host.float().contiguous().numpy()
    if x.size and float(x.min()) >= 0 and float(x.max()) <= 255 and bool((x == np.floor(x)).all()):
        return x.astype(np.uint8)
    return x.astype(np.float32)


def _plain(v):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: _plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, torch.Tensor):
        return {"tensor": list(v.shape), "dtype": str(v.dtype)}
    return str(v)[:200]


def _grab_qk(L, role, tensor):
    idx, which = role
    name = f"f{FWD}-k{idx:03d}-{which}"
    t0 = time.time()
    try:
        mesh, tp, sp = ST["mesh"]
        host = ttnn.to_torch(tensor, mesh_composer=_composer(mesh, tp, sp, 1, 2))
        info = {"host_shape": list(host.shape), "torch_dtype": str(host.dtype), "device_dtype": str(tensor.dtype),
                "device_layout": str(tensor.layout), "per_device_shape": list(tensor.shape)}
        bits, exact = _bf16_bits(host)
        info["bf16_exact"] = exact
        try:  # the composer's orientation, against one device read alone: device (tp 1, sp 2)
            at = [0, 0]
            at[tp], at[sp] = 1, 2
            one = ttnn.to_torch(ttnn.get_device_tensors(tensor)[at[0] * tuple(mesh.shape)[1] + at[1]])
            ob, _ = _bf16_bits(one)
            heads, rows = ob.shape[1], ob.shape[2]
            info["orientation_ok"] = bool(np.array_equal(ob[0], bits[0, heads : 2 * heads, 2 * rows : 3 * rows]))
            info["heads_per_device"], info["rows_per_device"] = int(heads), int(rows)
        except Exception as e:  # noqa: BLE001
            info["orientation_error"] = _err(e)
        del host
        _save(f"{name}.u16.npy", bits)
        logical = int(L.get("logical_n") or L.get("layout_sequence_length") or 0)
        info["logical_n"] = logical
        if logical and bits.ndim == 4 and bits.shape[2] % BLOCK == 0:
            heads, rows, width = bits.shape[1:]
            nblocks = rows // BLOCK
            sums = np.empty((heads, nblocks, width), np.float32)
            for h0 in range(0, heads, 8):
                x = _floats(bits[0, h0 : h0 + 8]).astype(np.float64)
                x[:, logical:] = 0.0
                sums[h0 : h0 + 8] = x.reshape(x.shape[0], nblocks, BLOCK, width).sum(2)
            _save(f"{name}-sum.f32.npy", sums)
            tail = logical // BLOCK
            if logical % BLOCK and tail < nblocks:
                _save(f"{name}-tail.u16.npy", np.ascontiguousarray(bits[0, :, tail * BLOCK : (tail + 1) * BLOCK]))
                info["tail_block"], info["tail_real_rows"] = int(tail), int(logical % BLOCK)
        info["seconds"] = round(time.time() - t0, 2)
        L["qk"][name] = info
        logger.info(f"T1890 capture {name}: {info}")
    except Exception as e:  # noqa: BLE001
        _note_error(name, e)


def _patch_norm(cls):
    if cls in ST["patched"]:
        return
    orig = cls.forward

    def wrapped(self, *args, **kw):
        out = orig(self, *args, **kw)
        L = ST["live"]
        role = None if L is None else ST["norm"].get(id(self))
        if role is not None and ST["fwd"] == FWD and L["call"] == 0:
            _grab_qk(L, role, out)
        return out

    ST["patched"][cls] = orig
    cls.forward = wrapped


def _roles(tr, L):
    blocks = list(tr.transformer_blocks)
    ST["attn"] = {id(b.attn): i for i, b in enumerate(blocks)}
    ST["mesh"] = (tr.mesh_device, int(tr.tp_mesh_axis), int(tr.sp_mesh_axis))
    kept = L.get("kept_blocks") or []
    L["blocks_loaded"] = len(blocks)
    L["kept_matches_loaded"] = len(kept) == len(blocks)
    L["targets"] = {str(i): {"original_expected": o, "original": kept[i] if i < len(kept) else None} for i, o in ORIGINAL.items()}
    L["targets_ok"] = all(v["original"] == v["original_expected"] for v in L["targets"].values())
    L["request_held"] = [bool(b.attn._sol["on"]) for b in blocks]
    L["mesh_shape"], L["tp_axis"], L["sp_axis"] = list(tuple(tr.mesh_device.shape)), ST["mesh"][1], ST["mesh"][2]
    for i in ORIGINAL:
        a = blocks[i].attn
        ST["norm"][id(a.norm_q)], ST["norm"][id(a.norm_k)] = (i, "q"), (i, "k")
        _patch_norm(type(a.norm_q))
        _patch_norm(type(a.norm_k))
        L.setdefault("attn_info", {})[str(i)] = {"sdpa_scale": float(a.sdpa_scale), "norm_q": type(a.norm_q).__name__,
                                                 "use_ring": bool(getattr(a, "use_ring", False)), "sol": _plain({k: v for k, v in a._sol.items() if k != "prepass"}),
                                                 "prepass_rows": [int(k) for k in a._sol["prepass"]]}
    logger.info(f"T1890 roles: {len(blocks)} blocks loaded, kept_blocks {kept}, targets {L['targets']}, ok {L['targets_ok']}")


# --- schedule S: task 1882's driver patch (tt-project/t1882/drive1882.py), with the request kept for the record
_set_sol_request_tree = Transformer.set_sol_request


def _set_sol_request_1890(self, request, *, tau=1.0, dense_layers=0, pooled=True):
    count = len(self.transformer_blocks)
    if EDGE_LAST:
        constants = None if request is None else self._sol_route_constants(request)
        _dense = [i for i in range(count) if i < dense_layers or i >= count - EDGE_LAST]
        for index, block in enumerate(self.transformer_blocks):
            block.attn.set_sol_request(None if index in _dense else request, tau=tau, constants=constants, pooled=pooled)
    else:
        _set_sol_request_tree(self, request, tau=tau, dense_layers=dense_layers, pooled=pooled)
    _off = [i for i, b in enumerate(self.transformer_blocks) if not b.attn._sol["on"]]
    ST["requests"].append({"seed": d.NOW.get("seed"), "request": _plain(request), "tau": tau, "dense_layers": dense_layers,
                           "pooled": pooled, "blocks": count, "dense_blocks": _off})
    logger.info(f"T1890 sol request {request}: tau {tau}, {count} blocks, dense blocks {_off} (tree asked {dense_layers})")


Transformer.set_sol_request = _set_sol_request_1890
_set_dense_tree = Transformer.set_sol_dense_step


def _set_sol_dense_step_1890(self, dense):
    out = _set_dense_tree(self, dense)
    L = ST["live"]
    if L is not None:
        L["dense_step_flags"].append(bool(dense))
    _off = [i for i, b in enumerate(self.transformer_blocks) if not b.attn._sol["on"]]
    logger.info(f"T1890 forward: dense={bool(dense)}, {len(_off)} of {len(self.transformer_blocks)} blocks hold no request: {_off}")
    return out


Transformer.set_sol_dense_step = _set_sol_dense_step_1890

# --- the denoise of the seed-42 clip: the layout, the block map, the forward counter
_denoise0 = Pipeline._denoise  # the base pipeline's, found through the class
_SIG = inspect.signature(_denoise0)


def _layout(self, b, L):
    layout = b.get("layout")
    fields = {}
    names = [f.name for f in dataclasses.fields(layout)] if dataclasses.is_dataclass(layout) else list(vars(layout))
    for name in names:
        v = getattr(layout, name, None)
        if isinstance(v, torch.Tensor):
            arr = v.detach().cpu().numpy()
            _save(f"layout-{name}.npy", arr.astype(np.int32) if arr.dtype.kind in "iub" else arr)
            fields[name] = {"tensor": list(v.shape), "dtype": str(v.dtype)}
        else:
            fields[name] = _plain(v)
    L["layout"] = fields
    if SINK_MODE == "text_audio":
        try:
            rows = torch.cat([layout.text_indices.reshape(-1), layout.audio_indices.reshape(-1)]).detach().cpu().numpy()
            live = np.unique(rows.astype(np.int64) // BLOCK)
            L["sink"] = {"mode": SINK_MODE, "sink_rows": int(np.unique(rows).size), "sink_blocks": int(live.size),
                         "matches_file": bool(np.array_equal(live, SINK_BLOCKS))}
            if not L["sink"]["matches_file"]:
                _note_error("sink set", RuntimeError(f"layout gives {live.size} sink blocks, the file {SINK_BLOCKS.size}"))
        except Exception as e:  # noqa: BLE001
            _note_error("sink set", e)
    seq = getattr(layout, "sequence_length", None)
    L["layout_sequence_length"] = None if seq is None else int(seq)
    L["layout_type"] = type(layout).__name__
    for name in ("video_rows", "audio_rows"):
        if isinstance(b.get(name), torch.Tensor):
            L[name] = list(b[name].shape)
    fl = getattr(self, "flash_layout", None)
    L["kept_blocks"] = [int(x) for x in fl.kept_blocks]
    L["dropped_blocks"] = [int(x) for x in fl.dropped_blocks]
    L["flash"] = {k: _plain(getattr(self, k, None)) for k in ("flash_subfolder", "flash_dir", "_flash_digest")}
    L["trace_denoise"] = _plain(getattr(self, "trace_denoise", None))
    L["args"] = sorted(b)


def _denoise1890(self, *args, **kw):
    if HAD_DONE or d.NOW.get("seed") != SEED or getattr(self, "_warming", False):
        ST["other_denoise"] += 1
        return _denoise0(self, *args, **kw)
    L = {"call": len(ST["denoise"]), "forwards": [], "calls": [], "dense_step_flags": [], "qk": {}, "route": {}}
    ST["denoise"].append(L)
    try:
        _layout(self, _SIG.bind(self, *args, **kw).arguments, L)
        if ST["requests"]:
            req = ST["requests"][-1]["request"]
            if req:
                L["request"] = ST["requests"][-1]
                L["rows_per_device"], L["logical_n"], L["sink_tokens"] = int(req[0]), int(req[1]), int(req[2])
    except Exception as e:  # noqa: BLE001
        _note_error("layout", e)
    ST["live"], ST["fwd"] = L, 0
    try:
        return _denoise0(self, *args, **kw)
    finally:
        ST["live"] = None
        try:
            seq = getattr(self, "last_seq_len", None)
            L["seq"] = None if seq is None else [int(seq.logical), int(seq.padded)]
        except Exception as e:  # noqa: BLE001
            _note_error("seq", e)


Pipeline._denoise = _denoise1890
_forward0 = Transformer.forward


def _forward1890(self, *args, **kw):
    L = ST["live"]
    if L is None:
        return _forward0(self, *args, **kw)
    ST["fwd"] += 1
    if not L.get("logical_n"):  # the request may be set inside the denoise, after the wrapper read it
        try:
            if ST["requests"] and ST["requests"][-1]["request"]:
                L["request"] = ST["requests"][-1]
                req = L["request"]["request"]
                L["rows_per_device"], L["logical_n"], L["sink_tokens"] = int(req[0]), int(req[1]), int(req[2])
        except Exception as e:  # noqa: BLE001
            _note_error("request", e)
    if ST["fwd"] == 1:
        try:
            _roles(self, L)
        except Exception as e:  # noqa: BLE001
            _note_error("roles", e)
    t0 = time.time()
    try:
        return _forward0(self, *args, **kw)
    finally:
        L["forwards"].append({"n": ST["fwd"], "seconds": round(time.time() - t0, 3), "traced": bool(kw.get("traced", False))})


Transformer.forward = _forward1890

# --- every attention call of the clip: which ops it really called
_attn0 = Attention.forward
_sol_attn0 = Attention._sol_attention


def _attn1890(self, *args, **kw):
    L = ST["live"]
    idx = None if L is None else ST["attn"].get(id(self))
    if idx is None:
        if L is not None:
            ST["unknown_attn"] += 1
        return _attn0(self, *args, **kw)
    prev, ST["cur"], ST["path"] = ST["cur"], idx, []
    try:
        return _attn0(self, *args, **kw)
    finally:
        kept = L.get("kept_blocks") or []
        row = {"forward": ST["fwd"], "kept": idx, "original": kept[idx] if idx < len(kept) else None, "ops": list(ST["path"]),
               "sparse": "sol_attention" in ST["path"], "request_held": bool(self._sol["on"]), "dense_step": bool(self._sol["dense_step"])}
        L["calls"].append(row)
        logger.info(f"T1890 attn call: forward {row['forward']} kept {idx} (original {row['original']}): "
                    f"{'SPARSE' if row['sparse'] else 'DENSE'} ops {row['ops']}; request held {row['request_held']}, dense step {row['dense_step']}")
        ST["cur"] = prev


def _sol_attention1890(self, *args, **kw):
    if ST["cur"] is not None:
        ST["path"].append("sol_attention")
    return _sol_attn0(self, *args, **kw)


Attention.forward = _attn1890
Attention._sol_attention = _sol_attention1890


def _wrap_op(name):
    op = getattr(ttnn.transformer, name, None)
    if op is None:
        return

    def wrapped(*a, **k):
        if ST["cur"] is not None:
            ST["path"].append(name)
        return op(*a, **k)

    try:
        setattr(ttnn.transformer, name, wrapped)
        ST["ops_wrapped"].append(name)
    except Exception as e:  # noqa: BLE001
        _note_error(f"wrap {name}", e)


for _name in ("ring_joint_scaled_dot_product_attention", "exp_ring_joint_scaled_dot_product_attention", "sparse_ring_sdpa",
              "joint_scaled_dot_product_attention", "scaled_dot_product_attention"):
    _wrap_op(_name)

# --- the device pre-pass of the interior block's call: its block means, its mask words, its constants
# ---- sink control (task 1890 part C): NVIDIA's text_audio sink as a rig patch, off unless T1890_SINK=text_audio.
# The sink is a set of real 64-row blocks (global index, as a file made from the layout's text_indices and
# audio_indices); a block with any sink row is a sink block, forced as sink key and as dense query. It replaces the
# prefix sink in the factorized device constants (route_factors) and in the host constants (build_constants), and
# its digest is in the constants' cache identity (SolRouteConstants.set).
SINK_MODE = os.environ.get("T1890_SINK", "prefix")
if SINK_MODE not in ("prefix", "text_audio"):
    raise RuntimeError(f"T1890 refused: unknown T1890_SINK {SINK_MODE}")
if SINK_MODE == "text_audio":
    SINK_BLOCKS = np.unique(np.load(os.environ["T1890_SINK_FILE"]).astype(np.int64))
    SINK_DIGEST = hashlib.sha256(SINK_BLOCKS.tobytes()).hexdigest()[:16]
    _rf0, _bc0, _set0 = spm.route_factors, spm.build_constants, spm.SolRouteConstants.set
    ST["sink"] = {"mode": SINK_MODE, "digest": SINK_DIGEST, "blocks": int(SINK_BLOCKS.size), "sets": []}

    def _sink_pad(geo):
        """[S, nb_pad] bool: the sink blocks in the padded per-shard block grid."""
        assert geo.rows == geo.nb * geo.block, (geo.rows, geo.nb, geo.block)
        g = torch.from_numpy(SINK_BLOCKS)
        assert int(g.min()) >= 0 and int(g.max()) < geo.shards * geo.nb, (int(g.max()), geo.shards, geo.nb)
        m = torch.zeros(geo.shards, geo.nb_pad, dtype=torch.bool)
        m[g // geo.nb, g % geo.nb] = True
        assert bool((geo.block_lengths()[m] > 0).all()), "a sink block with no row"
        return m

    def _rf1890(geo, **kw):
        f = _rf0(geo, **kw)
        m = _sink_pad(geo)
        f["sink_cols"] = m.float().reshape(1, 1, 1, geo.n_blocks_pad)
        f["prefix_rows"] = (m & bool(kw["dense_prefix_queries"])).float().reshape(geo.shards, 1, geo.nb_pad, 1)
        return f

    def _bc1890(geo, **kw):
        c = _bc0(geo, **{**kw, "sink_tokens": 0})
        valid = c["valid_row"].reshape(-1)
        for s, b in torch.nonzero(_sink_pad(geo)).tolist():
            if kw.get("dense_prefix_queries", True):
                c["band"][s, 0, b] = valid
            c["sink_row"][0, 0, 0, s * geo.nb_pad + b] = 1.0
        return c

    def _set1890(self, geo, sink_tokens):
        ident = (SINK_MODE, SINK_DIGEST)
        if getattr(self, "_t1890_sink", None) != ident:
            self._request = None  # the sink set is part of the cache identity: a new set rewrites the vectors
            self._t1890_sink = ident
        out = _set0(self, geo, sink_tokens)
        key = (int(geo.logical_n), int(geo.rows), int(sink_tokens))
        if key not in [tuple(x["key"]) for x in ST["sink"]["sets"]]:
            row = {"key": list(key)}
            try:  # host constants against the factorized ones, both with this sink (host only, once per request)
                rule = dict(band=1, sink_tokens=int(sink_tokens), force_first_block=True, dense_prefix_queries=True)
                f = _rf1890(geo, **rule)
                c = _bc1890(geo, scale=128**-0.5, **rule)
                fac = ((f["base"] + f["sink_cols"] + f["prefix_rows"]) > 0.5).float() * f["q_full"] * f["full_cols"]
                host = ((c["band"] + c["sink_row"] + c["force_row"]) > 0.5).float() * c["full_row"] * c["q_row"]
                row.update(sink_key_blocks=int(f["sink_cols"].sum()), dense_query_blocks=int(f["prefix_rows"].sum()),
                           host_vs_factorized_differ=int((fac != host.expand_as(fac)).sum()), words=int(fac.numel()),
                           prefix_sink_tokens_asked=int(sink_tokens))
                if row["host_vs_factorized_differ"]:
                    _note_error("sink constants", RuntimeError(f"host and factorized constants differ: {row}"))
            except Exception as e:  # noqa: BLE001
                _note_error("sink constants", e)
            ST["sink"]["sets"].append(row)
            logger.info(f"T1890 sink set {SINK_MODE} {SINK_DIGEST}: {row}")
        return out

    spm.route_factors, spm.build_constants, spm.SolRouteConstants.set = _rf1890, _bc1890, _set1890


_route0 = spm.SolPrepass._run_route
_pp0 = spm.SolPrepass.forward


def _armed():
    L = ST["live"]
    return L if (L is not None and ST["fwd"] == FWD and ST["cur"] == INTERIOR and L["call"] == 0) else None


def _grab_means(L, pp, q_bar, kc):
    name = f"f{FWD}-k{INTERIOR:03d}"
    try:
        mesh, sp = pp.mesh_device, int(pp.sp_axis)
        comp = _composer(mesh, 1 - sp, sp, 1, 0)
        R = L["route"]
        host = ttnn.to_torch(q_bar, mesh_composer=comp)
        bits, exact = _bf16_bits(host)
        R["qbar"] = {"host_shape": list(host.shape), "device_dtype": str(q_bar.dtype), "per_device_shape": list(q_bar.shape), "bf16_exact": exact}
        _save(f"{name}-qbar.u16.npy", bits)
        host = ttnn.to_torch(kc, mesh_composer=comp)
        bits, exact = _bf16_bits(host)
        same = all(bool(np.array_equal(bits[0], bits[s])) for s in range(1, bits.shape[0]))
        R["kc"] = {"host_shape": list(host.shape), "device_dtype": str(kc.dtype), "per_device_shape": list(kc.shape), "bf16_exact": exact,
                   "same_on_every_shard": same}
        _save(f"{name}-kc.u16.npy", np.ascontiguousarray(bits[0]) if same else bits)
    except Exception as e:  # noqa: BLE001
        _note_error("means", e)


def _grab_mask(L, pp, mask, tag="mask"):
    name = f"f{FWD}-k{INTERIOR:03d}"
    R = L["route"]
    try:
        mesh, sp = pp.mesh_device, int(pp.sp_axis)
        comp = _composer(mesh, 1 - sp, sp, 1, 0)
        host = ttnn.to_torch(mask, mesh_composer=comp)
        x = (host.float() if host.is_floating_point() else host).contiguous().numpy()
        values = np.unique(x[:, :2])
        R[tag] = {"host_shape": list(host.shape), "torch_dtype": str(host.dtype), "device_dtype": str(mask.dtype),
                     "per_device_shape": list(mask.shape), "values": [float(v) for v in values[:8]], "ones": int((x != 0).sum())}
        m8 = (x != 0).astype(np.uint8)
        _save(f"{name}-{tag}.u8.npy", m8)
        _save(f"{name}-{tag}.bits.npy", np.packbits(m8, axis=-1))
    except Exception as e:  # noqa: BLE001
        _note_error(tag, e)
    if tag != "mask":
        return
    try:
        geo = pp.geo
        R["geo"] = _plain(geo)
        R["geo_derived"] = {"nb": int(geo.nb), "nb_pad": int(geo.nb_pad), "n_blocks_pad": int(geo.n_blocks_pad)}
        R["prepass"] = {k: _plain(getattr(pp, k, None)) for k in ("tau", "band", "force_first_block", "dense_prefix_queries",
                                                                   "mask_reuse", "last_mask_reused", "route_unit", "pooled_dtype", "sp_axis")}
        R["consts"] = {"VAR_EPS": _plain(getattr(spm, "VAR_EPS", None)), "LOG2E": _plain(getattr(spm, "LOG2E", None)), "BLOCK": _plain(getattr(spm, "BLOCK", None))}
        state = getattr(pp, "_state", None) or {}
        R["scale"] = _plain(state.get("scale"))
        c = state.get("constants")
        if c is not None:
            R["constants"] = {k: _plain(getattr(c, k, None)) for k in ("padded", "rule", "_request", "_trusted")}
            vec = getattr(c, "_vectors", None)
            items = vec.items() if isinstance(vec, dict) else enumerate(vec or ())
            for key, v in items:
                if isinstance(v, torch.Tensor):
                    _save(f"{name}-hostvec-{key}.npy", v.detach().float().cpu().numpy())
            comp = _composer(pp.mesh_device, 1 - int(pp.sp_axis), int(pp.sp_axis), 1, 0)
            for key, t in c.tensors.items():
                try:
                    host = ttnn.to_torch(t, mesh_composer=comp)
                    _save(f"{name}-const-{key}.npy", _small(host))
                    R.setdefault("const_shapes", {})[key] = {"per_device_shape": list(t.shape), "device_dtype": str(t.dtype)}
                except Exception as e:  # noqa: BLE001
                    _note_error(f"const {key}", e)
    except Exception as e:  # noqa: BLE001
        _note_error("route record", e)


def _route1890(self, q_bar, kc, *args, **kw):
    L = _armed()
    if L is not None:
        _grab_means(L, self, q_bar, kc)
    mask = _route0(self, q_bar, kc, *args, **kw)
    if L is not None:
        ST["mask_obj"] = mask
        _grab_mask(L, self, mask)
    return mask


def _pp1890(self, *args, **kw):
    out = _pp0(self, *args, **kw)
    L = _armed()
    if L is not None:
        try:
            L["route"]["call"] = {"kw": {k: _plain(v) for k, v in kw.items()}, "returns": sorted(out),
                                  "mask_is_the_one_read": out.get("block_mask") is ST["mask_obj"],
                                  "last_mask_reused": _plain(getattr(self, "last_mask_reused", None)),
                                  "shapes": {k: list(t.shape) for k, t in out.items()}, "dtypes": {k: str(t.dtype) for k, t in out.items()}}
        except Exception as e:  # noqa: BLE001
            _note_error("prepass call", e)
        if out.get("block_mask") is not None and out.get("block_mask") is not ST["mask_obj"]:
            _grab_mask(L, self, out["block_mask"], tag="maskout")  # the mask the attention gets, when it is another tensor
        ST["mask_obj"] = None
    return out


spm.SolPrepass._run_route = _route1890
spm.SolPrepass.forward = _pp1890


# --- identities
def _sha_file(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _inputs():
    out = {}
    try:
        for name in ("prompt.txt", "first.png", "last.png", "voice.wav"):
            f = d.IN / name
            if f.exists():
                raw = f.read_bytes()
                out[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        out["voice_used"] = d.MODE == "ref"
    except Exception as e:  # noqa: BLE001
        out["error"] = _err(e)
    return out


def _libs():
    """sha256 of the build's libraries this process really mapped (/proc/self/maps)."""
    out, home = {}, os.environ.get("TT_METAL_HOME", "")
    try:
        seen = set()
        with open("/proc/self/maps") as f:
            for line in f:
                path = line.split(None, 5)[-1].strip() if line.count(" ") >= 5 else ""
                if path.startswith("/") and ".so" in path and path not in seen and (path.startswith(home) or "ttnn" in path or "tt_metal" in path):
                    seen.add(path)
        for path in sorted(seen):
            out[path] = {"bytes": os.path.getsize(path), "sha256": _sha_file(path)}
    except Exception as e:  # noqa: BLE001
        out["error"] = _err(e)
    return out


def _sources():
    out = {}
    try:
        for mod in (am, spm, tm, pm, pfm, d):
            out[mod.__file__] = _sha_file(mod.__file__)
        out[__file__] = _sha_file(__file__)
        root = Path(am.__file__).parents[5]
        out["tree"] = str(root)
        commit = root / "COMMIT"
        out["tree_COMMIT_file"] = commit.read_text().strip() if commit.exists() else None
    except Exception as e:  # noqa: BLE001
        out["error"] = _err(e)
    return out


def _model():
    """The Flash weights folder: every file's size; sha256 of the files under 64 MB (the big ones: the packet's index)."""
    out = {}
    try:
        base = Path(os.environ["T1809_FLASH"])
        for sub in ("fl2va_bf16", "ref2va_bf16"):
            for p in sorted((base / sub).rglob("*")):
                if p.is_file():
                    size = p.stat().st_size
                    out[str(p.relative_to(base))] = {"bytes": size, "sha256": _sha_file(p) if size < (64 << 20) else None}
    except Exception as e:  # noqa: BLE001
        out["error"] = _err(e)
    return out


def _finish():
    meta = {"task": 1890, "arm": d.ARM, "mode": d.MODE, "seed": SEED, "forward": FWD, "interior_kept": INTERIOR, "edge_kept": EDGE,
            "schedule": "S: forwards 1-2 dense; first 2 and last 2 kept blocks dense on every forward; else sparse",
            "errors": ST["errors"], "files": ST["files"], "ops_wrapped": ST["ops_wrapped"], "other_denoise": ST["other_denoise"],
            "unknown_attn_calls": ST["unknown_attn"], "requests": ST["requests"], "wall_s": round(time.time() - ST["t0"], 1)}
    try:
        calls = [c for L in ST["denoise"] for c in L.get("calls", [])]
        with open(DUMP / "calls.jsonl.tmp", "w") as f:
            for c in calls:
                f.write(json.dumps(c) + "\n")
        os.replace(DUMP / "calls.jsonl.tmp", DUMP / "calls.jsonl")
        meta["calls"] = len(calls)
        meta["sparse_calls_by_forward"] = {str(n): sum(1 for c in calls if c["forward"] == n and c["sparse"]) for n in range(1, 8)}
        meta["dense_blocks_by_forward"] = {str(n): [c["kept"] for c in calls if c["forward"] == n and not c["sparse"]][:60] for n in range(1, 8)}
        meta["denoise"] = [{k: v for k, v in L.items() if k != "calls"} for L in ST["denoise"]]
        meta["switches"] = {k: os.environ[k] for k in sorted(os.environ) if k.startswith(PREFIXES)}
        meta["sink"] = ST.get("sink", {"mode": SINK_MODE})
        meta["box"] = {"host": d._host(), "aiclk_end": d._aiclk(), "job": os.environ.get("T1809_JOB")}
        meta["identity"] = {"source_commit": os.environ.get("T1890_SHA"), "build_key": os.environ.get("T1890_BUILD"),
                            "build_home": os.environ.get("TT_METAL_HOME"), "inputs": _inputs(), "sources": _sources(),
                            "libraries_loaded": _libs(), "model": _model(), "noise": _plain(getattr(d, "NOISE", None))}
        rows = ARM_DIR / "results.jsonl"
        meta["clip_row"] = json.loads(rows.read_text().strip().splitlines()[-1]) if rows.exists() and rows.stat().st_size else None
    except Exception as e:  # noqa: BLE001
        meta["errors"].append({"where": "finish", "error": _err(e)})
    want = [f"f{FWD}-k{i:03d}-{w}{s}" for i in ORIGINAL for w in "qk" for s in (".u16.npy", "-sum.f32.npy")]
    want += [f"f{FWD}-k{INTERIOR:03d}-{s}" for s in ("qbar.u16.npy", "kc.u16.npy", "mask.u8.npy", "mask.bits.npy")]
    missing = [w for w in want if not (DUMP / w).exists()]
    clip_done = (ARM_DIR / f"s{SEED}" / "done").exists()
    meta["missing"], meta["clip_done"] = missing, clip_done
    ok = not missing and not meta["errors"] and clip_done and len(ST["denoise"]) == 1
    meta["complete"] = ok
    with open(DUMP / "meta.json.tmp", "w") as f:
        json.dump(meta, f, indent=1, default=str)
    os.replace(DUMP / "meta.json.tmp", DUMP / "meta.json")
    (DUMP / ("DONE" if ok else "INCOMPLETE")).write_text(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    logger.info(f"T1890 finish: complete {ok}, missing {missing}, errors {len(meta['errors'])}, clip done {clip_done}")


@pytest.mark.parametrize(("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1890(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())
    if HAD_DONE:
        logger.info("T1890: the dump is DONE already; nothing rendered")
        return
    try:
        d._run(mesh_device)
    finally:
        _finish()
