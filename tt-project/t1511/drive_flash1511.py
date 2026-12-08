# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_flash1511.py: task #1511, run1511.sh's driver. One Flash clip, and the real inputs of the dense ring
attention op of that clip on disk (for CPU numerics of a lazy-rescale port of the dense ring SDPA kernel).

A cut-down copy of tt-project/t1488/drive_flash1488.py: the tree's own MiniMaxH3FlashPipeline (task t2va,
dit_fsdp=False, yuv420, warmup=False), weights from MINIMAX_H3_FLASH_PATH (fl2va_bf16), one clip per plan token
  (ex4|mo|cam)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44)
(e = start + last picture, a = start picture only, t = text alone). No adapters, no swaps, no warm-up clips. Kept
per clip: <clip>.mp4, <clip>.json, a row in results.jsonl (frames, latent and start-noise hashes; no raw frames).

The dump hook (only when T1511_DUMP_DIR is set; first clip of the plan only). It reads, it never changes what a
forward computes:
  * MiniMaxH3Transformer3DModel._block_range is wrapped to know which model runs its blocks and where the pass
    starts; the wrapper calls the tree's function with the same arguments.
  * ttnn.transformer.ring_joint_scaled_dot_product_attention and exp_ring_joint_scaled_dot_product_attention (the
    two dense ring branches of MiniMaxH3Attention.forward) are replaced by a stand-in that calls the real op once
    with the caller's own arguments and returns its result untouched. Each block calls its attention once, so the
    n-th ring call of a block pass belongs to block start + n.
  * For forward T1511_DUMP_FORWARDS (1,4; forward = denoise steps finished + 1) and block T1511_DUMP_BLOCKS
    (first,mid,last) the stand-in reads Q, K, V off the devices before the op and the op's output after it
    (ttnn.get_device_tensors + ttnn.to_torch, a blocking read) and saves them under
    T1511_DUMP_DIR/f<forward>_b<block>/: {q,k,v,out}_r<mesh row>c<mesh column>.pt (torch.save, the dtype
    ttnn.to_torch gives: bfloat16 for a bf16 tensor) and meta.json. If every device's tensors would pass
    T1511_DUMP_MAX_MB (300) it keeps one row of devices along the head (TP) axis, and if that still passes it, the
    first T1511_DUMP_HEADS (2) local heads. Heads attend alone, so the kept heads of one TP row over the whole ring
    are a complete attention problem.
  * A failure inside the hook is recorded and fails the test after the clip; the forward goes on.
T1511_DUMP_DIR/DONE.json is written after the clip: the dumps, what was skipped, errors, ring calls per block pass,
and the clip's hashes beside those of the same clip of task 1488 (T1511_REF), which the hook must not move.
"""
# READY1205

import hashlib
import itertools
import json
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SIGMA_GRIDS, MiniMaxH3FlashPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
MODEL = os.environ["T1205_LABEL"]
JOB = os.environ.get("T1205_JOB", "")
FLASH = os.environ["MINIMAX_H3_FLASH_PATH"]  # the folder that holds fl2va_bf16/
FRAME = os.environ["T1205_FRAME"]
END = os.environ.get("T1205_END", "")
PLAN = [x for x in os.environ.get("T1205_PLAN", "").split(",") if x]
CASES = json.loads(Path(os.environ["T1205_CASES"]).read_text())
REQUEST = dict(num_frames=243, height=768, width=1344)  # each clip sets num_frames from its plan token
DUMP = os.environ.get("T1511_DUMP_DIR", "")  # unset: no hook, a plain clip
DUMP_FORWARDS = tuple(int(x) for x in os.environ.get("T1511_DUMP_FORWARDS", "1,4").split(",") if x)
DUMP_BLOCKS = tuple(x for x in os.environ.get("T1511_DUMP_BLOCKS", "first,mid,last").split(",") if x)
DUMP_HEADS = int(os.environ.get("T1511_DUMP_HEADS", "2"))
DUMP_MAX_MB = float(os.environ.get("T1511_DUMP_MAX_MB", "300"))  # one dump
DUMP_TOTAL_MB = float(os.environ.get("T1511_DUMP_TOTAL_MB", "2800"))  # all dumps of the clip
DUMP_OUT = os.environ.get("T1511_DUMP_OUT", "1") == "1"  # the op's output beside its inputs
DUMP_MIN_LEFT = float(os.environ.get("T1511_DUMP_MIN_LEFT", "60"))  # s before the deadline: no dump after this
REF = os.environ.get("T1511_REF", "")  # results.jsonl of the same clip without the hook
CLIP_NEEDS_S = 150.0
ATTRS = (
    "task",
    "video_shift",
    "audio_shift",
    "coresident",
    "vae_residency_mode",
    "trace_denoise",
    "bucket_denoise",
    "dynamic_length",
    "encoder_dynamic_length",
    "agmm_mode",
    "trace_audio",
    "bucket_ladder",
    "vae_output_type",
    "dit_fsdp",
    "max_sequence_length",
    "transformer_subfolder",
)
TOKEN = re.compile(r"(ex4|mo|cam)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44)")
RING_OPS = {
    "ring_joint_scaled_dot_product_attention": "dense ring (MiniMaxH3Attention.forward, `elif self.use_ring`)",
    "exp_ring_joint_scaled_dot_product_attention": "exp ring (MiniMaxH3Attention.forward, `elif exp_program_config is not None`)",
}
PC_FIELDS = (
    "compute_with_storage_grid_size",
    "sub_core_grids",
    "q_chunk_size",
    "k_chunk_size",
    "exp_approx_mode",
    "max_cores_per_head_batch",
    "k_splits",
    "matmul_math_fidelity",
    "segmented_accumulation",
    "min_blocked_pack_tiles",
)
CK_FIELDS = (
    "math_fidelity",
    "math_approx_mode",
    "fp32_dest_acc_en",
    "packer_l1_acc",
    "dst_full_sync_en",
    "throttle_level",
)
ATTN_FIELDS = (
    "n_local_heads",
    "head_dim",
    "sdpa_scale",
    "tp_mesh_axis",
    "sp_mesh_axis",
    "use_ring",
    "dynamic_length",
    "kv_gather_capacity",
    "sdpa_worker_grid",
    "use_fused_agmm",
)


def _plan():
    """One dict per plan token."""
    todo = []
    for tok in PLAN:
        m = TOKEN.fullmatch(tok)
        assert m, f"unknown clip {tok}"
        c = dict(
            token=tok,
            scene=m.group(1),
            frames=int(m.group(2)),
            forwards=int(m.group(3)),
            mode=m.group(4),
            seed=int(m.group(5)),
            name=f"{MODEL}-{tok}",
        )
        assert c["forwards"] in FLASH_SIGMA_GRIDS, f"{tok}: no grid of {c['forwards']} forwards"
        assert (c["scene"] in ("mo", "cam")) == (
            c["mode"] == "t"
        ), f"{tok}: the tracking shot and the pan are text alone, the hedgehog has pictures"
        todo.append(c)
    return todo


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "model": MODEL, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _plain(v):
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    return str(v)


def _switches():
    return {
        k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_", "T1511_"))
    }


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        if k in ("MemAvailable", "MemFree"):
            mem[k] = int(v.split()[0]) // 1024
    return {"load1": os.getloadavg()[0], "mem_available_mb": mem.get("MemAvailable"), "mem_free_mb": mem.get("MemFree")}


# ---- the load ------------------------------------------------------------------------------------------------------

loads = []
_orig_load_model = cache.load_model


def _load_model(tt_model, **kw):
    sub = kw.get("subfolder", "")
    if (
        sub.startswith(("transformer", "text_encoder"))
        and kw.get("get_torch_state_dict") is not None
        and not tt_model.is_loaded()
    ):

        def refuse():
            raise RuntimeError(f"T1205 no converted leaf for '{sub}': this job converts and writes nothing large")

        kw = kw | {"get_torch_state_dict": refuse}
    t0 = time.perf_counter()
    out = _orig_load_model(tt_model, **kw)
    loads.append({"subfolder": sub, "seconds": round(time.perf_counter() - t0, 1)})
    logger.info(f"T1205 load '{sub}': {loads[-1]['seconds']} s ({_left():.0f} s left)")
    return out


# ---- the dump hook -------------------------------------------------------------------------------------------------


def _describe(v, depth=0):
    """A JSON value for one argument of the op: a tensor's shape and type, a plain value, or a short repr."""
    if isinstance(v, ttnn.Tensor):
        d = {"tensor": True}
        for key, read in (
            ("shape", lambda: [int(x) for x in v.shape]),
            ("dtype", lambda: str(v.dtype)),
            ("layout", lambda: str(v.layout)),
            ("storage", lambda: str(v.storage_type())),
            ("memory_config", lambda: str(v.memory_config())),
        ):
            try:
                d[key] = read()
            except Exception as e:  # noqa: BLE001 - a field that cannot be read is noted, not fatal
                d[key] = f"(unreadable: {type(e).__name__})"
        return d
    if isinstance(v, (bool, int, float, str, type(None))):
        return v
    if isinstance(v, (tuple, list)) and depth < 2:
        return [_describe(x, depth + 1) for x in v]
    return repr(v)[:400]


def _fields(obj, names):
    """A config object as JSON: its type, its repr, the named fields and every other public non-callable attribute."""
    if obj is None:
        return None
    out = {"type": type(obj).__name__, "repr": repr(obj)[:3000]}
    for name in (*names, *(n for n in dir(obj) if not n.startswith("_") and n not in names)):
        try:
            value = getattr(obj, name)
        except Exception:  # noqa: BLE001
            out[name] = "(no such field)"
            continue
        if callable(value):
            continue
        out[name] = value if isinstance(value, (bool, int, float, str, type(None))) else str(value)
    return out


def _shards(t, mesh_shape):
    """The per-device tensors of a mesh tensor and the mesh coordinate of each, in ttnn.get_device_tensors' order
    (the tree's own reader, tt_dit/utils/tensor.py `_concat_shards`, pairs them the same way)."""
    shards = list(ttnn.get_device_tensors(t))
    coords, source = None, "tensor_topology().mesh_coords()"
    try:
        coords = [tuple(int(x) for x in c) for c in t.tensor_topology().mesh_coords()]
    except Exception:  # noqa: BLE001
        coords = None
    if coords is None or len(coords) != len(shards):
        coords, source = (
            list(itertools.product(*[range(n) for n in mesh_shape])),
            "row-major over the mesh shape (the tensor's topology gave no usable list)",
        )
    assert len(coords) == len(shards), f"{len(shards)} device tensors on a mesh of shape {mesh_shape}"
    return coords, shards, source


def _to_torch(shard):
    return ttnn.to_torch(shard)


def _scalar(t):
    """The value of a one-element tensor (logical_n), read off its first device; a note if it cannot be read."""
    if not isinstance(t, ttnn.Tensor):
        return _describe(t)
    try:
        return int(_to_torch(list(ttnn.get_device_tensors(t))[0]).flatten()[0].item())
    except Exception as e:  # noqa: BLE001 - the dump is worth more than this one number
        return f"(unreadable: {type(e).__name__}: {e})"[:300]


def _block_index(tok, n):
    return {"first": 0, "mid": n // 2, "last": n - 1}[tok] if tok in ("first", "mid", "last") else int(tok)


class _Dump:
    """What the hook knows about the clip being rendered. `clip` None: every wrapper passes straight through."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.reset(None)

    def reset(self, clip, forwards=None):
        self.clip, self.forwards = clip, forwards
        self.model = None  # the transformer whose blocks are running; None outside a block pass
        self.block_start = self.calls_in_pass = 0
        self.steps_done = 0  # DenoiseStep events of the clip so far
        self.passes = 0  # block passes that start at block 0
        self.pass_log = []  # per block pass: forward, first block, end block, ring calls
        self.calls = 0  # ring calls inside block passes
        self.blocks = None
        self.rows_seen, self.ops_seen = {}, {}
        self.dumps, self.skipped, self.errors = [], [], []
        self.bytes, self.seconds = 0, 0.0

    def wanted(self, blocks):
        return sorted({_block_index(tok, blocks) for tok in DUMP_BLOCKS})

    def enter(self, model, start, end):
        self.model, self.block_start, self.calls_in_pass = model, int(start), 0
        self.passes += int(start) == 0
        self.pass_log.append({"forward": self.steps_done + 1, "start": int(start), "end": int(end), "ring_calls": 0})

    def leave(self):
        self.pass_log[-1]["ring_calls"] = self.calls_in_pass
        self.model = None

    def _save(self, tag, t, job):
        """Read `t` off the kept devices and save one file per device; returns the tensor's record for meta.json."""
        coords, shards, source = _shards(t, job["mesh_shape"])
        sp, tp, rows = job["sp_axis"], job["tp_axis"], job["tp_rows"]
        keep = sorted((c[tp], c[sp], i) for i, c in enumerate(coords) if rows is None or c[tp] in rows)
        rec = {
            "device_shape": [int(x) for x in t.shape],
            "ttnn_dtype": str(t.dtype),
            "layout": str(t.layout),
            "coords_from": source,
            "files": [],
        }
        for _, sp_index, i in keep:
            c = coords[i]
            x = _to_torch(shards[i])
            rec["read_shape"], rec["read_dtype"] = list(x.shape), str(x.dtype)
            if x.dtype == torch.float32 and "BFLOAT16" in rec["ttnn_dtype"]:
                y = x.to(torch.bfloat16)  # kept only if it is the same numbers
                x = y if torch.equal(y.float(), x) else x
            if job["heads"] is not None:
                x = x[:, : job["heads"]]
            x = x.clone()  # its own storage: torch.save writes the whole storage of a view
            name = f"{tag}_r{c[0]}c{c[1]}.pt" if len(c) == 2 else f"{tag}_m{'_'.join(str(v) for v in c)}.pt"
            torch.save(x, job["tmp"] / name)
            data = (job["tmp"] / name).read_bytes()
            rec["saved_shape"], rec["saved_dtype"] = list(x.shape), str(x.dtype)
            rec["files"].append(
                {
                    "file": name,
                    "mesh_coord": list(c),
                    "sp_index": sp_index,
                    "tp_index": c[tp],
                    "device_list_index": i,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
            del x, data
        return rec

    def before(self, name, args, kwargs, where):
        """Called just before the real op. Returns the open dump (Q, K, V already saved) or None."""
        t0 = time.perf_counter()
        model, index = self.model, self.calls_in_pass
        self.calls_in_pass += 1
        self.calls += 1
        self.ops_seen[name] = self.ops_seen.get(name, 0) + 1
        q, k, v = (kwargs.get(f"input_tensor_{x}", args[i] if len(args) > i else None) for i, x in enumerate("qkv"))
        rows = int(q.shape[2])
        self.rows_seen[rows] = self.rows_seen.get(rows, 0) + 1
        self.blocks = blocks = len(model.transformer_blocks)
        block, forward = self.block_start + index, self.steps_done + 1
        if forward not in DUMP_FORWARDS or block not in self.wanted(blocks):
            return None
        key = f"f{forward}_b{block:02d}"
        if any(d["key"] == key for d in self.dumps):
            key = f"{key}_pass{len(self.pass_log)}"
        if rows < max(self.rows_seen):
            self.skipped.append(
                {"key": key, "why": f"{rows} rows a device, not the longest sequence ({max(self.rows_seen)})"}
            )
            return None
        if _left() < DUMP_MIN_LEFT:
            self.skipped.append(
                {"key": key, "why": f"{_left():.0f} s left before the deadline, under {DUMP_MIN_LEFT:.0f}"}
            )
            return None
        if self.bytes > DUMP_TOTAL_MB * 1e6:
            self.skipped.append({"key": key, "why": f"{self.bytes} bytes dumped already, over {DUMP_TOTAL_MB:.0f} MB"})
            return None
        attn = getattr(model.transformer_blocks[block], "attn", None)
        mesh = kwargs.get("mesh_device")
        mesh = q.device() if mesh is None else mesh
        mesh_shape = tuple(int(x) for x in tuple(mesh.shape))
        sp_axis = kwargs.get("cluster_axis", getattr(attn, "sp_mesh_axis", None))
        tp_axis = getattr(attn, "tp_mesh_axis", None)
        assert sp_axis is not None, "no sequence (ring) mesh axis: neither cluster_axis nor the module's sp_mesh_axis"
        sp_axis = int(sp_axis)
        tp_axis = int(tp_axis) if tp_axis is not None else 1 - sp_axis
        # how much to keep: everything, one row of devices along the head axis, or that row's first heads
        heads_local = int(q.shape[1])
        item = 2 if "BFLOAT16" in str(q.dtype) else 4
        tensors = 3 + int(DUMP_OUT)
        per_device = int(np.prod([int(x) for x in q.shape])) * item
        devices = int(np.prod(mesh_shape))
        limit = DUMP_MAX_MB * 1e6
        tp_rows, heads, why = (
            None,
            None,
            f"all {devices} devices and all {heads_local} local heads fit {DUMP_MAX_MB:.0f} MB",
        )
        if per_device * devices * tensors > limit:
            tp_rows = [0]
            why = f"all {devices} devices would be {per_device * devices * tensors / 1e6:.0f} MB (limit {DUMP_MAX_MB:.0f}): one row of devices along the head axis (coordinate 0 on mesh axis {tp_axis})"
            one_row = per_device * mesh_shape[sp_axis] * tensors
            if one_row > limit and heads_local > DUMP_HEADS:
                heads = DUMP_HEADS
                why += f"; that row would be {one_row / 1e6:.0f} MB: its first {heads} of {heads_local} local heads"
        tmp = self.folder / f"{key}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        job = {
            "key": key,
            "tmp": tmp,
            "mesh_shape": mesh_shape,
            "sp_axis": sp_axis,
            "tp_axis": tp_axis,
            "tp_rows": tp_rows,
            "heads": heads,
            "forward": forward,
            "block": block,
        }
        logical_n = kwargs.get("logical_n")
        meta = {
            "task": "t1511",
            "job": JOB,
            "tree": os.environ.get("T1205_SHA"),
            "clip": self.clip,
            "key": key,
            "op": f"ttnn.transformer.{name}",
            "branch": RING_OPS[name],
            "called_from": where,
            "forward_index": forward,
            "forwards_of_clip": self.forwards,
            "denoise_steps_done_before": self.steps_done,
            "block_pass_in_clip": len(self.pass_log),
            "block_index": block,
            "blocks": blocks,
            "block_pass_start": self.block_start,
            "ring_call_in_block_pass": index,
            "ring_call_in_clip": self.calls - 1,
            "mesh_shape": list(mesh_shape),
            "sp_mesh_axis": sp_axis,
            "tp_mesh_axis": tp_axis,
            "ring_order": "files of a tensor are listed by sp_index, the device's coordinate on sp_mesh_axis; device j is taken to hold rows [j * rows, (j + 1) * rows) of the padded sequence (rows = per_device_rows), the pad at the end",
            "kept": {
                "tp_rows": "all" if tp_rows is None else tp_rows,
                "heads": "all" if heads is None else f"local heads 0..{heads - 1} of {heads_local}",
                "why": why,
            },
            "per_device_rows": rows,
            "padded_n": rows * mesh_shape[sp_axis],
            "logical_n": _scalar(logical_n),
            "scale": _describe(kwargs["scale"]) if "scale" in kwargs else "not passed to the op",
            "attention_module": {f: _plain(getattr(attn, f, "(no such attribute)")) for f in ATTN_FIELDS},
            "program_config": _fields(kwargs.get("program_config"), PC_FIELDS),
            "compute_kernel_config": _fields(kwargs.get("compute_kernel_config"), CK_FIELDS),
            "args": [_describe(a) for a in args],
            "kwargs": {str(key_): _describe(value) for key_, value in kwargs.items()},
            "tensors": {},
        }
        for tag, t in (("q", q), ("k", k), ("v", v)):
            meta["tensors"][tag] = self._save(tag, t, job)
        job["meta"], job["seconds"] = meta, time.perf_counter() - t0
        return job

    def after(self, job, result):
        """Called with the real op's result, before it goes back to the caller."""
        t0 = time.perf_counter()
        meta, tmp = job.pop("meta"), job["tmp"]
        meta["result"] = _describe(result)
        if DUMP_OUT:
            out = result[0] if isinstance(result, (tuple, list)) else result
            meta["tensors"]["out"] = self._save("out", out, job)
            del out
        nbytes = sum(f["bytes"] for t in meta["tensors"].values() for f in t["files"])
        seconds = job["seconds"] + time.perf_counter() - t0
        meta["bytes"], meta["hook_seconds"] = nbytes, round(seconds, 3)
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        final = self.folder / job["key"]
        os.replace(tmp, final)
        self.bytes += nbytes
        self.seconds += seconds
        self.dumps.append(
            {
                "key": job["key"],
                "forward": job["forward"],
                "block": job["block"],
                "bytes": nbytes,
                "seconds": round(seconds, 3),
                "folder": str(final),
            }
        )
        logger.info(
            f"T1511 dump {job['key']}: {nbytes / 1e6:.1f} MB in {seconds:.1f} s, {meta['kept']['why']} ({_left():.0f} s left)"
        )

    def summary(self):
        want = [f"f{f}_b{b:02d}" for f in DUMP_FORWARDS for b in (self.wanted(self.blocks) if self.blocks else [])]
        have = {d["key"] for d in self.dumps}
        return {
            "complete": bool(want) and all(w in have for w in want) and not self.errors and not self.skipped,
            "wanted": want,
            "missing": [w for w in want if w not in have],
            "dumps": self.dumps,
            "skipped": self.skipped,
            "errors": self.errors,
            "denoise_steps": self.steps_done,
            "block_passes_from_block_0": self.passes,
            "block_passes": self.pass_log,
            "ring_calls_in_block_passes": self.calls,
            "ring_ops": self.ops_seen,
            "blocks": self.blocks,
            "per_device_rows_seen": {str(k): v for k, v in sorted(self.rows_seen.items())},
            "bytes": self.bytes,
            "hook_seconds": round(self.seconds, 3),
        }


class _RingOp:
    """Stands in for one ttnn.transformer ring attention op: one call of the real op with the caller's own
    arguments, its result returned as it came. Everything else on it is the real op's."""

    def __init__(self, name, op, state):
        self.__dict__.update(_name=name, _op=op, _state=state)

    def __getattr__(self, key):
        return getattr(self._op, key)

    def __call__(self, *args, **kwargs):
        st = self._state
        if st.clip is None or st.model is None:
            return self._op(*args, **kwargs)
        job = None
        try:
            frame = sys._getframe(1)  # only its code name and line are read, never its locals
            where = {"file": frame.f_code.co_filename, "line": frame.f_lineno, "function": frame.f_code.co_name}
            del frame
            job = st.before(self._name, args, kwargs, where)
        except Exception as e:  # noqa: BLE001 - the forward goes on; the test fails after the clip
            st.errors.append(
                f"before ring call {st.calls} (forward {st.steps_done + 1}): {type(e).__name__}: {e}"[:600]
            )
            logger.warning(f"T1511 dump hook: {st.errors[-1]}")
        result = self._op(*args, **kwargs)
        if job is not None:
            try:
                st.after(job, result)
            except Exception as e:  # noqa: BLE001
                st.errors.append(f"after {job['key']}: {type(e).__name__}: {e}"[:600])
                logger.warning(f"T1511 dump hook: {st.errors[-1]}")
        return result


def _wrap_block_range(orig, state):
    def _block_range(self, start, end, *args, **kwargs):
        if state.clip is None or state.model is not None:
            return orig(self, start, end, *args, **kwargs)
        state.enter(self, start, end)
        try:
            return orig(self, start, end, *args, **kwargs)
        finally:
            state.leave()

    return _block_range


def _install(state):
    saved = {"_block_range": MiniMaxH3Transformer3DModel.__dict__["_block_range"], "ops": {}}
    MiniMaxH3Transformer3DModel._block_range = _wrap_block_range(saved["_block_range"], state)
    for name in RING_OPS:
        op = getattr(ttnn.transformer, name, None)
        if op is not None:
            saved["ops"][name] = op
            setattr(ttnn.transformer, name, _RingOp(name, op, state))
    return saved


def _remove(saved):
    MiniMaxH3Transformer3DModel._block_range = saved["_block_range"]
    for name, op in saved["ops"].items():
        setattr(ttnn.transformer, name, op)


def _clean(folder):
    """Dumps of an earlier, unfinished try of this clip (this task's own files) go before a new one starts."""
    folder.mkdir(parents=True, exist_ok=True)
    for p in folder.iterdir():
        if re.fullmatch(r"f\d+_b\d+(_pass\d+)?(\.tmp)?", p.name) and p.is_dir():
            shutil.rmtree(p)
        elif p.name == "DONE.json":
            p.unlink()


def _reference(token):
    """The same clip's row of the job without the hook (task 1488), or None."""
    if not REF or not Path(REF).is_file():
        return None
    for line in Path(REF).read_text().splitlines():
        r = json.loads(line)
        if r.get("clip", "").endswith(f"-{token}") and not r.get("warm_up_clip"):
            return {
                "file": REF,
                **{k: r.get(k) for k in ("clip", "job", "frames_sha256", "latent_sha256", "noise_sha256", "call_s")},
            }
    return None


def _kept(c, dump):
    """The clip is kept: its mp4 is there and, when the hook is on, DONE.json says every dump is."""
    if not (ROOT / f"{c['name']}.mp4").exists():
        return False
    if not dump:
        return True
    try:
        done = json.loads((Path(DUMP) / "DONE.json").read_text())
    except (OSError, ValueError):
        return False
    return done.get("clip") == c["name"] and done.get("complete") is True


# ---- the clips ---------------------------------------------------------------------------------------------------


def _render(pipeline, c, req, image, last, state):
    seed, name, mode, scene, forwards = c["seed"], c["name"], c["mode"], c["scene"], c["forwards"]
    req.clear()
    req["seed"] = seed
    steps, marks = [], {}
    t = time.perf_counter()

    def on_event(ev):
        kind = type(ev).__name__
        now = round(time.perf_counter() - t, 3)
        rec = {"clip": name, "kind": kind, "t": now}
        if kind == "DenoiseStep":
            rec.update(step=ev.step, total=ev.total, sigma=float(ev.sigma))
            steps.append({"step": ev.step, "total": ev.total, "sigma": float(ev.sigma), "t": now})
            if state is not None:
                state.steps_done += 1  # the next block pass is the forward of the step after this one
        elif hasattr(ev, "name"):
            rec["name"] = ev.name
            marks[f"{ev.name}:{'start' if kind == 'SectionStart' else 'end'}"] = now
        with open(ROOT / "progress.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    pics = {} if mode == "t" else {"image": image} if mode == "a" else {"image": image, "last_image": last}
    saved = None
    if state is not None:
        _clean(state.folder)
        state.reset(name, forwards)
        saved = _install(state)
    try:
        out = pipeline(
            CASES[scene]["video_prompt"],
            seed=seed,
            on_event=on_event,
            num_inference_steps=forwards + 1,
            **pics,
            **REQUEST,
        )
    finally:
        if state is not None:
            state.clip = None
            _remove(saved)
    call_s = time.perf_counter() - t
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    video = np.ascontiguousarray(video)
    wave = out.audio[0]
    rec = {
        "clip": name,
        "case": scene,
        "mode": {"t": "text alone", "a": "start frame only (image=)", "e": "start + last frame (image=, last_image=)"}[
            mode
        ],
        "end_picture": END if mode == "e" else None,
        "decode_geometry": req.get("decode_geometry"),
        "seed": seed,
        "forwards": forwards,
        "steps_passed": forwards + 1,
        "grid": _plain(FLASH_SIGMA_GRIDS[forwards]),
        "model": "flash",
        "rendered_by": type(pipeline).__name__,
        "dynamic_length": getattr(pipeline, "dynamic_length", None),
        "events_denoise": len(steps),
        "sigmas": [s["sigma"] for s in steps],
        "step_t": [s["t"] for s in steps],
        "marks": marks,
        "noise_sha256": req.get("noise_sha256") or {},
        "noise_error": req.get("noise_error"),
        "latent_sha256": req.get("latent_sha256"),
        "latent_shape": req.get("latent_shape"),
        "request": dict(REQUEST),
        "start_picture": FRAME if mode != "t" else None,
        "first_clip_of_process": c["first"],
        "dump_hook": state is not None,
        "call_s": round(call_s, 3),
        "fps": out.fps,
        "sampling_rate": out.sampling_rate,
        "video_format": out.video_format,
        "frames_shape": list(video.shape),
        "frames_dtype": str(video.dtype),
        "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
        "host": _host(),
    }
    done = None
    if state is not None:
        ref = _reference(c["token"])
        done = {
            "task": "t1511",
            "job": JOB,
            "tree": os.environ.get("T1205_SHA"),
            "clip": name,
            "folder": str(state.folder),
            **state.summary(),
        }
        done["clip_hashes"] = {k: rec[k] for k in ("frames_sha256", "latent_sha256", "noise_sha256", "call_s")}
        done["reference"] = ref
        if ref is not None:
            # the reference keeps the first 16 hex digits of the latent hash
            done["frames_match_reference"] = rec["frames_sha256"] == ref["frames_sha256"]
            done["latent_match_reference"] = (
                bool(ref["latent_sha256"]) and (rec["latent_sha256"] or "")[:16] == ref["latent_sha256"][:16]
            )
            done["noise_match_reference"] = rec["noise_sha256"] == ref["noise_sha256"]
        rec["dump"] = {
            k: done.get(k)
            for k in (
                "complete",
                "missing",
                "bytes",
                "hook_seconds",
                "frames_match_reference",
                "latent_match_reference",
                "noise_match_reference",
            )
        }
    t1 = time.perf_counter()
    export_video_audio_yuv(
        video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps, audio=Audio(waveform=wave, sampling_rate=out.sampling_rate)
    )
    rec["export_s"] = round(time.perf_counter() - t1, 3)
    _append("results.jsonl", rec)
    os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")
    (ROOT / f"{name}.json").write_text(
        json.dumps({"job": JOB, "tree": os.environ.get("T1205_SHA"), **rec}, indent=1) + "\n"
    )
    logger.info(f"T1205 clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    if done is not None:
        (state.folder / "DONE.json.tmp").write_text(json.dumps(done, indent=1) + "\n")
        os.replace(state.folder / "DONE.json.tmp", state.folder / "DONE.json")  # written last: the dumps are whole
        logger.info(f"T1511 dumps: {json.dumps({k: v for k, v in done.items() if k not in ('dumps', 'block_passes')})}")
    return done


def _run(mesh_device):
    todo = _plan()
    assert todo, "empty plan"
    if all(_kept(c, DUMP and i == 0) for i, c in enumerate(todo)):
        (ROOT / "done").write_text("all clips exist\n")
        return
    cache.load_model = _load_model  # stays for the whole run: residency may load a module at its first use
    t0 = time.perf_counter()
    pipeline = MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
        flash_path=FLASH,
    )
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "loads": list(loads),
        "tree": os.environ.get("T1205_SHA"),
        "flash_path": FLASH,
        "flash": {
            k: _plain(getattr(pipeline, k, "(no such attribute)"))
            for k in ("flash_subfolder", "flash_dir", "flash_layout", "_flash_digest")
        },
        "grids": {str(k): _plain(v) for k, v in FLASH_SIGMA_GRIDS.items()},
        "warm_up": "warmup=False; no warm-up clip",
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": pipeline._dit_weight_mode(),
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "dump": {
            "dir": DUMP,
            "forwards": DUMP_FORWARDS,
            "blocks": DUMP_BLOCKS,
            "heads": DUMP_HEADS,
            "max_mb": DUMP_MAX_MB,
            "total_mb": DUMP_TOTAL_MB,
            "out": DUMP_OUT,
            "min_left_s": DUMP_MIN_LEFT,
        },
        "switches": _switches(),
        "host": _host(),
    }
    _append("setup.jsonl", setup)
    logger.info(
        f"T1205 loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}"
    )

    image = Image.open(FRAME).convert("RGB")
    assert image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"
    last = None
    if any(c["mode"] == "e" for c in todo):
        last = Image.open(END).convert("RGB")
        assert last.size == (REQUEST["width"], REQUEST["height"]), f"{END}: {last.size}"
    req = {}
    draw0 = pm.draw_request_latents

    def draw(*args, **kw):
        out = draw0(*args, **kw)
        if "seed" in req and "noise_sha256" not in req:  # the request's own draw is the first one
            try:
                req["noise_sha256"] = {
                    part: hashlib.sha256(np.ascontiguousarray(rows.float().numpy()).tobytes()).hexdigest()
                    for part, rows in (("video", out[1]), ("audio", out[2]))
                }
            except Exception as e:  # noqa: BLE001 - the clip matters more than the hash
                req["noise_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    decode0 = pipeline._decode_video

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        req["decode_geometry"] = [
            int(num_latent_frames),
            int(latent_height),
            int(latent_width),
            int(num_condition_video_rows),
        ]
        a = rows.detach().cpu().float().numpy()
        req["latent_sha256"], req["latent_shape"] = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(), list(
            a.shape
        )
        return decode0(
            vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw
        )

    pipeline._decode_video = decode
    pm.draw_request_latents = draw
    state = _Dump(DUMP) if DUMP else None
    rendered = 0
    try:
        for i, c in enumerate(todo):
            hook = state if i == 0 else None
            if _kept(c, hook is not None):
                continue
            REQUEST["num_frames"] = c["frames"]
            if _left() < CLIP_NEEDS_S:
                raise OutOfTime(
                    f"{c['name']}: {_left():.0f} s left, the clip and its dumps need about {CLIP_NEEDS_S:.0f} s"
                )
            c["first"] = rendered == 0
            done = _render(pipeline, c, req, image, last, hook)
            rendered += 1
            if done is not None:
                assert not done["errors"], f"T1511 dump hook errors: {done['errors']}"
                if not done["complete"]:
                    if done["skipped"]:
                        raise OutOfTime(f"{c['name']}: dumps skipped: {done['skipped']}")
                    raise AssertionError(
                        f"T1511 dumps missing: {done['missing']} (block passes {done['block_passes_from_block_0']}, ring calls {done['ring_calls_in_block_passes']})"
                    )
    finally:
        pm.draw_request_latents = draw0
        pipeline._decode_video = decode0
        cache.load_model = _orig_load_model
    (ROOT / "done").write_text("all clips exist\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1205 stopped: {type(e).__name__}: {e}")
