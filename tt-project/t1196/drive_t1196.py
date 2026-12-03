"""Task #1196: forward 1 of the LightX2V text clip with attention's precision settings changed, on the device.

One blx04 broker job on the tree and switches of blx04 job 274 (task #1161's block read-back: ltx-rt 3159993419c8 with
every speed default of ours switched back, run1196.sh), one model load, clip c4 seed 42 at 448x256, 124 frames,
4 forwards, from the start noise of reference r3 (the authors' code on CPU) and with the authors' prompt_embeds, once
per arm. Plan tokens:
  c4-s42-arm0  as job 274
  c4-s42-arm1  attention's to_out matmul at HiFi4 with math_approx_mode False
  c4-s42-arm2  the ring joint SDPA op with fp32_dest_acc_en True. The op then takes its other compute path, which
               refuses a matmul fidelity in the program config, so that fidelity (hifi4 here) moves to the compute config
  c4-s42-arm3  both
The settings are changed on the loaded model's attention objects, between clips, and put back after each arm: nothing
in the tree changes. Every arm keeps job 274's rows of forward 1 (.blocks/): block 0's input and the last block's
output on every row (in.all.pt, b49.all.pt), each block's output on the real rows (bNN.pt), for the blocks in STAGES
the norm1 output, the rows after attention and the norm2 output (bNN.n1/.h1/.n2.pt), and the timestep embedding, AdaLN
row indices and RoPE tables the blocks were given (extras.pt). Arm 0 also keeps, for the blocks in EXTRA, q and k after
the fused norm with RoPE (bNN.q/.k.pt), the rows SDPA handed to to_out (bNN.sd.pt) and the gate to_out's fused step
multiplies by (bNN.gate.pt). An arm the device refuses (an exception) is recorded as <name>.refused.json and the next
arm runs, unless it holds the refused setting. An arm that does not return in HANG_S ends the process (faulthandler);
run1196.sh then records it as refused from its .started marker.
From tt-project/t1161/drive_t1161.py. Copied into a tree copy for one broker job and removed after; never on a code branch.
"""

from __future__ import annotations

import faulthandler
import hashlib
import json
import os
import re
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

import torch
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.minimax_h3.transformer_block_minimax_h3 import MiniMaxH3TransformerBlock
from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1196_ROOT"])
DEADLINE = float(os.environ["T1196_DEADLINE"])
LABEL = os.environ["T1196_LABEL"]
JOB = os.environ.get("T1196_JOB", "")
TREE = os.environ.get("T1196_SHA", "")
COLLECT = os.environ.get("T1196_COLLECT") == "1"
LORA = "/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
VIDEO_SHIFT, AUDIO_SHIFT, FORWARDS = 6.0, 3.0, 4
WIDTH, HEIGHT, FRAMES = 448, 256, 124
D = Path("/home/smarton/fasth3/data/t1124")
REF = D / "ref-r3"
TIMES = ROOT / "times.json"
KEEP = ("packed sequence", "adaLN tables", "attention: ", "ignored", "low-res", "lowres", "LoFi", "fidelity", "turbo adapter",
        "step cache", "skipped", "canvas", "Sol", "presentation tokens", "prompt encode")
ARMS = {"arm0": (), "arm1": ("to_out",), "arm2": ("sdpa",), "arm3": ("to_out", "sdpa")}  # the settings an arm changes
BLOCKS = 50
STAGES = (0, 1, 12, 24, 36, 48, 49)  # the blocks whose norm1 output, rows after attention and norm2 output are kept too
EXTRA = (0, 36)  # of STAGES: arm 0 keeps q, k, the rows before to_out and the gate too (blocks 1 and 37 counted from 1)
HANG_S = 200  # an arm with changed settings that has not returned by then ends the process
SMALL_CHUNKS = (128, 256)  # the SDPA q and k chunk of the one more try after a refusal that reads as out of memory
MEMORY = re.compile(r"out of memory|not enough|alloc|circular buffer|exceed|L1", re.I)
CUR = {}  # the block in hand, for the wrappers: a module's id -> its file tag, "n" -> the real rows


def clip_of(token):
    m = re.fullmatch(r"c4-s42-(arm[0-3])", token)
    assert m and LABEL == "lx.d", f"plan token {token!r} under {LABEL}"
    return {"name": f"{LABEL}-{token}", "token": token, "arm": m.group(1), "seed": 42, "case": "c4", "ref": REF,
            "prompt": (D / "c4-prompt.txt").read_text().strip(), "image": None}


def plan():
    out = [clip_of(t) for t in os.environ.get("T1196_PLAN", "").split(",") if t]
    assert out and len({c["name"] for c in out}) == len(out), "empty plan or a token twice"
    return out


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "label": LABEL, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _times():
    return json.loads(TIMES.read_text()) if TIMES.exists() else {}


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_"))}


def _host_tensor(x):
    if not isinstance(x, torch.Tensor):
        x = pm.local_device_to_torch(x)
    return x.detach().float().cpu().clone()


def _all_devices(x):
    """Every device's copy of a device tensor, equal copies kept once: the copies and each device's index into them."""
    unique, index = [], []
    for part in ttnn.get_device_tensors(x):
        part = ttnn.to_torch(part).detach().float().cpu()
        k = next((i for i, u in enumerate(unique) if u.shape == part.shape and torch.equal(u, part)), None)
        if k is None:
            unique.append(part.clone())
            k = len(unique) - 1
        index.append(k)
    return {"unique": unique, "index": index, "shape": list(x.shape)}


def _rows(x, n=None, heads=False):
    """A hidden-state tensor fractured on SP (rows) and TP (width) as one host tensor in the dtype the device holds:
    its first n rows (the real rows lead the padded sequence), or every row. Device index = tp * 8 + sp. `heads`: the
    device tensors are [1, local heads, rows, head_dim] (q and k after the fused norm); a row is then its heads side by
    side, in canonical order across TP, the layout of the rows to_qkv gives."""
    parts = ttnn.get_device_tensors(x)
    assert len(parts) == 32, f"{len(parts)} device tensors"
    per = int(parts[0].shape[-2])
    shards = 8 if n is None else -(-n // per)

    def one(part):
        t = ttnn.to_torch(part)
        return t.reshape(-1, per, t.shape[-1]).permute(1, 0, 2).reshape(per, -1) if heads else t.reshape(per, -1)

    out = torch.cat([torch.cat([one(parts[tp * 8 + sp]) for tp in range(4)], dim=-1) for sp in range(shards)])
    out = (out if n is None else out[:n]).detach().cpu()
    if out.dtype != torch.bfloat16 and torch.equal(out.to(torch.bfloat16).to(out.dtype), out):
        out = out.to(torch.bfloat16)  # bf16 values read back as fp32: kept at half the size
    return out.clone()


def _state(req):
    return req.setdefault("blk", {"passes": 0, "kept": 0, "seconds": 0.0})


def _keep(req, tag, tensor, n):
    t = time.perf_counter()
    st = _state(req)
    try:
        d = ROOT / f"{req['clip']['name']}.blocks"
        d.mkdir(exist_ok=True)
        torch.save(tensor if isinstance(tensor, dict) else _rows(tensor, n, heads=tag.endswith((".q", ".k"))), d / f"{tag}.pt")
        st["kept"] += 1
    except Exception as e:  # noqa: BLE001
        req.setdefault("blk_error", f"{tag}: {type(e).__name__}: {e}"[:300])
    st["seconds"] = round(st["seconds"] + time.perf_counter() - t, 3)


def _config(old, **changes):
    """A compute kernel config with `old`'s fields and the given ones changed (agmm_config._with_fp32_dest_acc's way)."""
    fields = ("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "packer_l1_acc", "dst_full_sync_en", "throttle_level")
    return ttnn.WormholeComputeKernelConfig(**({f: getattr(old, f) for f in fields} | changes))


def _seen(config, fields=("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "packer_l1_acc", "dst_full_sync_en")):
    return {} if config is None else {f: str(getattr(config, f, "no such field")) for f in fields}


class _Chunks(dict):
    """Stands in for the attention's measured chunk table: the same (q, k) at every length."""

    def get(self, key, default=None):
        return self["any"]


def _arms(pipeline, req):
    """The arms' setting changes on the 50 blocks' attention, and what its two ops were given, for the clip's record.
    to_out: a class-level wrapper swaps the compute config of the blocks' to_out matmul while a to_out arm renders (and
    keeps arm 0's rows before to_out, its gate and its residual for EXTRA). SDPA: the attention objects' own compute
    config and matmul fidelity. Returns (on, restore): on(arm, chunks) changes the SDPA settings and returns the undo."""
    attns = [b.attn for b in pipeline._transformer.transformer_blocks]
    linear = type(attns[0].to_out)
    assert len(attns) == BLOCKS and all(type(a.to_out) is linear for a in attns), f"{len(attns)} blocks, to_out {linear.__name__}"
    outs = {id(a.to_out) for a in attns}
    linear0, own, sdpa0 = linear.forward, linear.__dict__.get("forward"), ttnn.transformer.ring_joint_scaled_dot_product_attention

    def to_out(self, x, *args, **kw):
        if id(self) not in outs or "clip" not in req:
            return linear0(self, x, *args, **kw)
        config = kw.get("compute_kernel_config") or self.compute_config
        if "to_out" in ARMS[req["clip"]["arm"]]:
            assert not args, "to_out got positional arguments: its compute config cannot be swapped by keyword"
            config = kw["compute_kernel_config"] = _config(config, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False)
        if "to_out_seen" not in req:
            req["to_out_seen"] = _seen(config) | {"kw": sorted(k for k, v in kw.items() if v is not None), "positional": len(args),
                                                  "matmul_config": str(kw.get("matmul_config"))[:300]}
        tag = CUR.get(id(self))
        if tag:
            _keep(req, f"{tag}.sd", x, CUR["n"])
            for name, key in (("gate", "addcmul_b"), ("res", "addcmul_a")):
                v = kw.get(key)
                if v is not None:
                    try:
                        per_row = int(ttnn.get_device_tensors(v)[0].shape[-2]) == int(ttnn.get_device_tensors(x)[0].shape[-2])
                        v = v if per_row else _all_devices(v)
                    except Exception as e:  # noqa: BLE001
                        req.setdefault("blk_error", f"{tag}.{name}: {type(e).__name__}: {e}"[:300])
                        continue
                    _keep(req, f"{tag}.{name}", v, CUR["n"])
        return linear0(self, x, *args, **kw)

    def sdpa(*args, **kw):
        if "clip" in req and "sdpa_seen" not in req:
            req["sdpa_seen"] = _seen(kw.get("compute_kernel_config")) | _seen(
                kw.get("program_config"), ("matmul_math_fidelity", "q_chunk_size", "k_chunk_size", "exp_approx_mode"))
        return sdpa0(*args, **kw)

    linear.forward = to_out
    try:
        ttnn.transformer.ring_joint_scaled_dot_product_attention = sdpa
    except Exception as e:  # noqa: BLE001
        _append("setup.jsonl", {"kind": "sdpa wrapper not set", "error": f"{type(e).__name__}: {e}"[:300]})

    def on(arm, chunks=None):
        undo = []
        if "sdpa" in ARMS[arm]:
            assert all(a.use_ring and a._ring_sdpa_configs is None and not a.use_exp_ring_sdpa and not a._sol["on"] for a in attns), (
                "the blocks are not on the bucketed ring joint SDPA op")
            for a in attns:
                undo.append((a, a.sdpa_compute_kernel_config, a._ring_matmul_fidelity))
                # with fp32_dest_acc_en the op takes its other compute path, which refuses a matmul fidelity in the
                # program config: the fidelity in force moves to the compute config
                fidelity = a.sdpa_compute_kernel_config.math_fidelity if a._ring_matmul_fidelity is None else a._ring_matmul_fidelity
                a.sdpa_compute_kernel_config = _config(a.sdpa_compute_kernel_config, math_fidelity=fidelity, fp32_dest_acc_en=True)
                a._ring_matmul_fidelity = None
                a.set_ring_matmul_lofi = lambda lofi: None  # each request's own call would put the fidelity back
                if chunks:
                    a.measured_sdpa_chunk_sizes = _Chunks(any=chunks)
                a._sdpa_program_configs.clear()

        def off():
            for a, config, fidelity in undo:
                a.sdpa_compute_kernel_config, a._ring_matmul_fidelity = config, fidelity
                a.__dict__.pop("set_ring_matmul_lofi", None)
                a.__dict__.pop("measured_sdpa_chunk_sizes", None)
                a._sdpa_program_configs.clear()

        return off

    def restore():
        if own is None:
            del linear.forward
        else:
            linear.forward = own
        try:
            ttnn.transformer.ring_joint_scaled_dot_product_attention = sdpa0
        except Exception:  # noqa: BLE001
            pass

    return on, restore


def _block_dumps(req):
    """Class-level wrappers that keep the block stack's first pass of forward 1 of every clip: block 0's input and the
    last block's output on every row, each block's output on the real rows, for STAGES the norm1 output, the rows
    after attention and the norm2 output, and on arm 0 for EXTRA q and k after the fused norm with RoPE (the rows before
    to_out, the gate and the residual come from `_arms`' to_out wrapper). Returns the undo."""
    block0 = MiniMaxH3TransformerBlock.forward
    order, undo = {}, []

    def sub(orig):
        def forward(self, *args, **kw):
            out = orig(self, *args, **kw)
            tag = CUR.get(id(self))
            if tag:
                _keep(req, tag, out, CUR["n"])
            return out
        return forward

    def forward(self, spatial, logical_n, *args, **kw):
        k = order.setdefault(id(self), len(order))
        c, st = req.get("clip"), _state(req)
        if not c:
            return block0(self, spatial, logical_n, *args, **kw)
        if k == 0:
            st["passes"] += 1
            if not undo:  # the norm and attention classes, wrapped once; CUR picks the block in hand
                for cls in {type(self.norm1), type(self.norm2), type(self.attn), type(self.attn.norm_q), type(self.attn.norm_k)}:
                    undo.append((cls, cls.__dict__.get("forward")))
                    cls.forward = sub(cls.forward)
        if st["passes"] != 1 or req.get("steps_done", 0):
            return block0(self, spatial, logical_n, *args, **kw)
        if k == 0:
            try:
                st["n"] = int(ttnn.to_torch(ttnn.get_device_tensors(logical_n)[0]).flatten()[0])
            except Exception as e:  # noqa: BLE001
                st["n"], st["n_error"] = 4828, f"{type(e).__name__}: {e}"[:200]
            st["args"] = {"positional": len(args), "kw": sorted(k_ for k_, v in kw.items() if v is not None)}
            _keep(req, "in.all", spatial, None)
            _keep(req, "extras", {"logical_n": st["n"]} | {name: _all_devices(kw[name]) for name in ("temb", "adaln_indices", "rope_cos", "rope_sin")
                                                           if kw.get(name) is not None}, None)
        if k in STAGES:
            CUR.update({"n": st["n"], id(self.norm1): f"b{k:02d}.n1", id(self.attn): f"b{k:02d}.h1", id(self.norm2): f"b{k:02d}.n2"})
            if k in EXTRA and c["arm"] == "arm0":
                CUR.update({id(self.attn.norm_q): f"b{k:02d}.q", id(self.attn.norm_k): f"b{k:02d}.k", id(self.attn.to_out): f"b{k:02d}"})
        try:
            out = block0(self, spatial, logical_n, *args, **kw)
        finally:
            CUR.clear()
        _keep(req, f"b{k:02d}", out, st["n"])
        if k == BLOCKS - 1:
            _keep(req, f"b{k:02d}.all", out, None)
        return out

    MiniMaxH3TransformerBlock.forward = forward

    def restore():
        MiniMaxH3TransformerBlock.forward = block0
        for cls, own in undo:
            if own is None:
                del cls.forward
            else:
                cls.forward = own

    return restore


def _sha(x):
    return hashlib.sha256(x.float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _same_noise(out, patch_size, ref):
    """The request's start noise is the reference's saved one: checked, and replaced when it differs."""
    cond, video, audio = out
    rv = pm.patchify_video_latents(torch.load(ref / "noise-video.pt", weights_only=True).float(), patch_size)
    ra = torch.load(ref / "noise-audio.pt", weights_only=True).float()
    if rv.shape != video.shape or ra.shape != audio.shape:
        return out, {"reference": ref.name, "result": f"layouts differ {list(rv.shape)} {list(video.shape)} {list(ra.shape)} {list(audio.shape)}"}
    assert True, f"noise layouts {list(rv.shape)} {list(video.shape)} {list(ra.shape)} {list(audio.shape)}"
    equal = torch.equal(rv, video.float()) and torch.equal(ra, audio.float())
    note = {"reference": ref.name, "video": _sha(video), "audio": _sha(audio), "ref_video": _sha(rv), "ref_audio": _sha(ra),
            "result": "equal" if equal else "replaced by the reference's"}
    if (ref / "noise-condition.pt").exists():  # the start frame's noise, as task 1124's driver feeds it
        rc = pm.patchify_video_latents(torch.load(ref / "noise-condition.pt", weights_only=True).float(), patch_size)
        fits = isinstance(cond, torch.Tensor) and rc.numel() == cond.numel()
        note["condition"] = "no layout match" if not fits else "equal" if torch.equal(rc.reshape(cond.shape), cond.float()) else "replaced"
        if note["condition"] == "replaced":
            cond = rc.reshape(cond.shape).to(cond.dtype)
    return (cond, rv.to(video.dtype), ra.to(audio.dtype)), note


def _render(pipeline, c, req, chunks=None):
    name = c["name"]
    req.clear()
    req["clip"] = c
    steps, lines, dumps, adumps = [], [], [], []
    t = time.perf_counter()

    def on_event(ev):
        if type(ev).__name__ == "DenoiseStep":
            steps.append(time.perf_counter())
            req["steps_done"] = len(steps)
            _append("progress.jsonl", {"name": name, "step": len(steps), "sigma": float(getattr(ev, "sigma", float("nan")))})
            try:  # the rows after this forward, beside the reference's forwardNN.pt
                dumps.append(_host_tensor(pipeline._tt_video.value))
                adumps.append(_host_tensor(pipeline._tt_audio.value))
            except Exception as e:  # noqa: BLE001
                req["dump_error"] = f"{type(e).__name__}: {e}"[:300]

    sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
    try:
        image = {"image": Image.open(c["image"]).convert("RGB")} if c["image"] else {}
        out = pipeline(c["prompt"], seed=c["seed"], on_event=on_event, num_frames=FRAMES, height=HEIGHT, width=WIDTH, num_inference_steps=FORWARDS + 1, **image)
        video = out.video
        video = video.result() if hasattr(video, "result") else video
        frames = np.ascontiguousarray(video)
    finally:
        logger.remove(sink)
    end = time.perf_counter()
    noise = req.get("noise", {})
    rec = {
        "name": name, "token": c["token"], "arm": c["arm"], "case": c["case"], "kind": "start frame" if c["image"] else "text", "seed": c["seed"], "forwards": len(steps),
        "video_shift": VIDEO_SHIFT, "audio_shift": AUDIO_SHIFT, "size": f"{WIDTH}x{HEIGHT}", "frames": FRAMES,
        "prompt_sha256": hashlib.sha256(c["prompt"].encode()).hexdigest()[:12], "prompt_chars": len(c["prompt"]), "adapter": LORA,
        "noise": noise, "noise_draws": req.get("draws", 0), "video_sigmas": req.get("video_sigmas"), "audio_sigmas": req.get("audio_sigmas"),
        "prompt_encode": req.get("prompt"), "refined": req.get("refined"), "decode_geometry": req.get("decode_geometry"),
        "errors": {k: req[k] for k in ("dump_error", "rows_error", "prompt_error", "refined_error", "blk_error") if k in req},
        "blocks": req.get("blk"), "settings": list(ARMS[c["arm"]]), "to_out_seen": req.get("to_out_seen"), "sdpa_seen": req.get("sdpa_seen"),
        "sdpa_chunks_forced": chunks,
        "render_s": round(end - t, 3), "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "tree": TREE,
        "pipeline": type(pipeline).__name__, "switches": _switches(), "lines": lines[:60],
        "warnings": [w for w in (None if len(steps) == FORWARDS else f"{len(steps)} forwards",
                                 None if noise.get("result") in ("equal", "replaced by the reference's") else f"noise: {noise.get('result')}",
                                 None if (req.get("prompt") or {}).get("fed") else "the authors' embeddings were not fed",
                                 None if (req.get("blk") or {}).get("passes") == FORWARDS else f"block passes in Python: {(req.get('blk') or {}).get('passes')}",
                                 None if req.get("to_out_seen") and req.get("sdpa_seen") else "an attention op's settings were not seen",
                                 None if (req.get("blk") or {}).get("kept") == BLOCKS + 3 + 3 * len(STAGES) + (0 if ARMS[c["arm"]] else 5 * len(EXTRA))
                                 else f"block dumps kept: {(req.get('blk') or {}).get('kept')}") if w],
        "sampling_rate": int(out.sampling_rate), "fps": float(out.fps), "raw": {"shape": list(frames.shape), "dtype": str(frames.dtype)},
    }
    frames.tofile(ROOT / f"{name}.yuv")
    wave = out.audio[0]
    np.save(ROOT / f"{name}.aud.npy", wave.detach().cpu().float().numpy() if hasattr(wave, "detach") else np.asarray(wave, dtype=np.float32))
    torch.save(dumps, ROOT / f"{name}.fwd.pt")
    torch.save(adumps, ROOT / f"{name}.afwd.pt")
    _append("renders.jsonl", rec)
    tmp = ROOT / f"{name}.json.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **rec}, indent=1))
    os.replace(tmp, ROOT / f"{name}.json")  # the record marks the clip as kept
    logger.info(f"T1196 clip {name}: {rec['render_s']} s, {len(steps)} forwards, noise {noise.get('result')}, prompt {rec['prompt_encode']}, "
                f"to_out {rec['to_out_seen']}, sdpa {rec['sdpa_seen']}, warnings {rec['warnings'] or 'none'}, errors {rec['errors'] or 'none'}")
    return end - t


def _decided(name):
    return (ROOT / f"{name}.json").exists() or (ROOT / f"{name}.refused.json").exists()


def _refuse(c, why, **more):
    """The record of an arm that is not runnable: it marks the arm as decided, as a kept clip's record does."""
    rec = {"name": c["name"], "token": c["token"], "arm": c["arm"], "settings": list(ARMS[c["arm"]]), "why": why, "tree": TREE,
           "switches": _switches(), **more}
    _append("refused.jsonl", rec)
    tmp = ROOT / f"{c['name']}.refused.json.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **rec}, indent=1))
    os.replace(tmp, ROOT / f"{c['name']}.refused.json")
    logger.warning(f"T1196 arm {c['arm']} not runnable: {why}")


def _run(mesh_device):
    todo = [c for c in plan() if not _decided(c["name"])]
    for c in list(todo):  # an arm that holds a refused arm's setting is not run: decided before any load
        held = [a for a in ARMS if ARMS[a] and set(ARMS[a]) < set(ARMS[c["arm"]]) and (ROOT / f"{LABEL}-c4-s42-{a}.refused.json").exists()]
        if held:
            _refuse(c, f"not run: it holds the setting of {held[0]}, which the device refused")
            todo.remove(c)
    if not todo:
        return
    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
        vae_output_type="yuv420", warmup=False, lora_path=LORA, lora_strength=1.0, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT)
    _append("setup.jsonl", {"kind": "load", "load_s": round(time.perf_counter() - t0, 3), "tree": TREE, "pipeline": type(pipeline).__name__,
                            "dit_weight_mode": pipeline._dit_weight_mode(), "switches": _switches()})
    logger.info(f"T1196 loaded in {time.perf_counter() - t0:.1f} s ({_left():.0f} s left)")

    req = {}
    draw0, build0, decode0, encode0 = pm.draw_request_latents, pipeline._build_schedulers, pipeline._decode_video, pipeline._encode_request_prompt
    static0 = MiniMaxH3Transformer3DModel.prepare_static_sources

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req["draws"] = req.get("draws", 0) + 1
        if req["draws"] > 1 or "clip" not in req:  # only the request's first draw is the start noise
            return out
        out, req["noise"] = _same_noise(out, kw["patch_size"], req["clip"]["ref"])
        return out

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 6) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def encode(flavor, prompt, keyframes):
        embeds, tags = encode0(flavor, prompt, keyframes)
        if "clip" not in req or "prompt" in req:
            return embeds, tags
        c = req["clip"]
        keep = {"own": _all_devices(embeds), "tags": tags.detach().cpu().clone()}
        note = {"shape": list(embeds.shape), "tokens": int(tags.shape[0]), "copies": len(keep["own"]["unique"]), "fed": False}
        try:
            keep["input_ids"] = pipeline._build_presentation(prompt, keyframes)[0].detach().cpu().clone()
        except Exception as e:  # noqa: BLE001
            req["prompt_error"] = f"{type(e).__name__}: {e}"[:300]
        if c["arm"] in ARMS:  # every arm gets the authors' prompt_embeds, as job 274
            ref = torch.load(REF / "text-state.pt", weights_only=True)["values"]
            theirs, n = ref["prompt_embeds"], int(tags.shape[0])
            host = pm.local_device_to_torch(embeds)  # what the prompt-reuse path keeps and uploads again
            assert theirs.shape[-2] == n == ref["text_token_tags"].numel() and theirs.shape[-1] == host.shape[-1], (
                f"the authors' embeds {list(theirs.shape)} against ours {list(host.shape)} with {n} tokens")
            fed = host.clone()
            fed.reshape(-1, host.shape[-1])[:n] = theirs.reshape(n, -1).to(host.dtype)
            embeds = pm.bf16_tensor(fed, device=pipeline.mesh_device)
            keep["fed"] = _all_devices(embeds)
            note |= {"fed": True, "host_dtype": str(host.dtype), "tags_equal": bool(torch.equal(tags.long().flatten().cpu(), ref["text_token_tags"].long().flatten()))}
        torch.save(keep, ROOT / f"{c['name']}.emb.pt")
        req["prompt"] = note
        return embeds, tags

    def static(self, **kw):
        static0(self, **kw)
        if "clip" in req and "refined" not in req:
            try:
                rows = _all_devices(self._pending_prefix[0])
                torch.save({"prompt_len": int(kw["prompt_len"]), "prompt_cap": int(kw["prompt_cap"]), **rows}, ROOT / f"{req['clip']['name']}.refined.pt")
                req["refined"] = {"shape": rows["shape"], "copies": len(rows["unique"]), "prompt_len": int(kw["prompt_len"]), "prompt_cap": int(kw["prompt_cap"])}
            except Exception as e:  # noqa: BLE001
                req["refined_error"] = f"{type(e).__name__}: {e}"[:300]

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        try:
            req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
            torch.save({"rows": _host_tensor(rows), "geometry": req["decode_geometry"]}, ROOT / f"{req['clip']['name']}.rows.pt")
        except Exception as e:  # noqa: BLE001
            req["rows_error"] = f"{type(e).__name__}: {e}"[:300]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pm.draw_request_latents, pipeline._build_schedulers, pipeline._decode_video, pipeline._encode_request_prompt = draw, build, decode, encode
    MiniMaxH3Transformer3DModel.prepare_static_sources = static
    restore_blocks = _block_dumps(req)
    on, restore_arms = _arms(pipeline, req)
    pipeline._resolve_explicit_canvas = lambda height, width: (height, width)  # 448x256 as asked, as task 1110
    rendered = 0
    try:
        for c in todo:
            arm, name = c["arm"], c["name"]
            held = [a for a in ARMS if ARMS[a] and set(ARMS[a]) < set(ARMS[arm]) and (ROOT / f"{LABEL}-c4-s42-{a}.refused.json").exists()]
            if held:
                _refuse(c, f"not run: it holds the setting of {held[0]}, which the device refused")
                continue
            # the first clip of a process compiles or loads every program: it starts with whatever time is left; a later
            # arm 0 only when it fits (the last warm clip's time + 20 s), an arm with changed settings with 90 s (it
            # compiles its own programs)
            need = 40.0 if rendered == 0 else 90.0 if ARMS[arm] else _times().get("clip_s", 40.0) + 20
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            marker, hang = ROOT / f"{name}.started", ROOT / f"{name}.hang.txt"
            first = None
            for chunks in (None, SMALL_CHUNKS) if "sdpa" in ARMS[arm] else (None,):
                off = watch = None
                marker.write_text(f"{JOB}\n")
                again = False
                try:
                    off = on(arm, chunks)
                    if ARMS[arm] and _left() >= HANG_S + 15:  # with less time left the job's own clock ends it, resumable
                        watch = open(hang, "w")
                        faulthandler.dump_traceback_later(HANG_S, exit=True, file=watch)
                    clip_s = _render(pipeline, c, req, chunks)
                    rendered += 1
                    TIMES.write_text(json.dumps(_times() | {"clip_s" if rendered > 1 else "first_clip_s": round(clip_s, 1)}) + "\n")
                except Exception as e:  # noqa: BLE001
                    if not ARMS[arm]:
                        raise
                    text = f"{type(e).__name__}: {e}"
                    logger.warning(f"T1196 arm {arm} (chunks {chunks}): {text[:1500]}")
                    if chunks is None and "sdpa" in ARMS[arm] and MEMORY.search(text) and _left() >= 90:
                        first, again = text[:3000], True
                    else:
                        _refuse(c, "the device refused the arm's settings", error=text[:4000], traceback=traceback.format_exc()[-3000:],
                                first_try=first, sdpa_chunks_forced=chunks, to_out_seen=req.get("to_out_seen"), sdpa_seen=req.get("sdpa_seen"),
                                forwards_done=req.get("steps_done", 0))
                finally:
                    if watch is not None:
                        faulthandler.cancel_dump_traceback_later()
                        watch.close()
                        hang.unlink(missing_ok=True)
                    if off is not None:
                        off()
                    marker.unlink(missing_ok=True)
                if not again:
                    break
    finally:
        pm.draw_request_latents = draw0
        MiniMaxH3Transformer3DModel.prepare_static_sources = static0
        restore_blocks()
        restore_arms()


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1196(mesh_device):
    if COLLECT:
        logger.info(f"T1196 collect: {LABEL}, {[c['name'] for c in plan()]}")
        return
    signal.signal(signal.SIGTERM, _term)
    faulthandler.enable()  # a crash inside an arm names itself in the log ("Fatal Python error")
    ROOT.mkdir(parents=True, exist_ok=True)
    for c in plan():  # a marker a killed job left: the arm runs again
        (ROOT / f"{c['name']}.started").unlink(missing_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1196 stopped: {type(e).__name__}: {e}")
    missing = [c["name"] for c in plan() if not _decided(c["name"])]
    if not missing:
        (ROOT / "done").write_text("0\n")
    logger.info(f"T1196 end: arms not decided {missing or 'none'}")
