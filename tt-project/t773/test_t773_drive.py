# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t773 device driver (copied into the run worktree for one broker job, removed after; never on the code branch).

10Eros-Max as sulphur serves it (t2va, yuv420, warmup off, 9 steps = 8 forwards, 1344x768) with Sol-Attn on
(H3_SOL_ATTN=1), one length per job (T773_FRAMES: 158 = 6 s, 243 = 10 s). On 4x8 the denoise runs eager.

1. One cold gen with diagnostics: each pre-pass stage (pool, gather, route) and the sparse op between two device
   syncs; optional dumps under T773_DUMP_DIR: block masks of the SP ring of TP rank 0 as packed bits
   (T773_MASK_LAYERS, at most T773_MASK_S seconds) and, for T773_QK_LAYERS (at most T773_QK_S seconds), the K the
   attention op got (fp16) and Q at Q_OFFSETS of every 64-token block, for the attention mass on CPU.
2. Timed gens, T773_ROUNDS rounds over T773_PLAN, interleaved in this one process. The modes change no value the
   attention op gets, only how much pre-pass work runs, so every mode must give the md5 of `sol`:
     sol       the pre-pass as it is
     pre2x     the whole pre-pass twice (second result used): step time over `sol` = cost of one pre-pass
     pool2x / gather2x / route2x   that stage twice: its cost
   Then T773_HELD gens of `held`: every layer returns the mask and pooled K/V of its first call in this mode (no
   pre-pass work after the first forward; output differs): the step with all pre-pass work removed.
Results: $T773_OUT/result.json (per gen: mode, wall, first step, steady ms/step, md5, stage call counts).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as attn_mod
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sol_mod
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

PROMPTS = {
    "fox": "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly",
    "city": "A woman in a red coat walks through a rainy neon-lit city street at night, reflections on the wet "
    "pavement, the handheld camera follows from behind, she turns around and smiles",
    "kitchen": "Two chefs cook in a busy restaurant kitchen, flames rise from a pan, steam everywhere, the camera "
    "pans fast from left to right and ends on a close-up of hands chopping vegetables",
}


def _layers(name):
    v = os.environ.get(name, "")
    return None if v == "all" else {int(x) for x in v.split(",") if x}


OUT = Path(os.environ["T773_OUT"])
FRAMES = int(os.environ["T773_FRAMES"])
STEPS = int(os.environ.get("T773_STEPS", "9"))
PLAN = [m for m in os.environ.get("T773_PLAN", "sol,pre2x,route2x,pool2x,gather2x").split(",") if m]
ROUNDS = int(os.environ.get("T773_ROUNDS", "2"))
HELD = int(os.environ.get("T773_HELD", "2"))
# det units only: modes `dense` (Sol off for the gen) and `hostdelay` (0.6 ms of host busy-wait per attention call,
# no device work), and PSNR against the first dense gen and the previous gen of the same mode
EXTRA = os.environ.get("T773_EXTRA") == "1"
DEADLINE = float(os.environ["T773_DEADLINE"])  # epoch: no gen starts that would run past it
SEED = int(os.environ.get("T773_SEED", "0"))
PROMPT = PROMPTS[os.environ.get("T773_PROMPT", "fox")]
DUMP_DIR = Path(os.environ["T773_DUMP_DIR"]) if os.environ.get("T773_DUMP_DIR") else None
MASK_LAYERS = _layers("T773_MASK_LAYERS")
MASK_S = float(os.environ.get("T773_MASK_S", "0"))
QK_LAYERS = _layers("T773_QK_LAYERS")
QK_S = float(os.environ.get("T773_QK_S", "0"))
Q_OFFSETS = (13, 45)

ST = {"mode": "sol", "diag": False, "n": 0, "calls": {}, "counts": Counter(), "mask_s": 0.0, "qk_s": 0.0,
      "density": {}, "breakdown": None}
HELD_OUT: dict[int, dict] = {}
KEEP: set[int] = set()
ORIG = {}


class _Ttnn:
    """`ttnn` as the attention module sees it: deallocate() spares the tensors a `held` gen keeps."""

    def __getattr__(self, name):
        return getattr(ttnn, name)

    @staticmethod
    def deallocate(t, *args, **kwargs):
        if id(t) not in KEEP:
            ttnn.deallocate(t, *args, **kwargs)


def _stage(label, fn):
    """fn, counted per mode; in the diagnostic gen also timed between two device syncs."""

    def wrapper(*args, **kwargs):
        ST["counts"][label] += 1
        if not ST["diag"]:
            return fn(*args, **kwargs)
        ttnn.synchronize_device(ST["mesh"])
        t = time.perf_counter()
        out = fn(*args, **kwargs)
        ttnn.synchronize_device(ST["mesh"])
        ST["calls"].setdefault(label, []).append(round((time.perf_counter() - t) * 1e3, 3))
        return out

    return wrapper


def _ring(prepass, t):
    devs = ttnn.get_device_tensors(t)
    cols = tuple(prepass.mesh_device.shape)[1]
    return [devs[s * cols] if prepass.sp_axis == 0 else devs[s] for s in range(prepass.geo.shards)]


def _save(name, arr):
    tmp = DUMP_DIR / f".{name}.tmp.npy"
    np.save(tmp, arr)
    tmp.rename(DUMP_DIR / f"{name}.npy")


def _dump(prepass, out, q, k, step, layer):
    geo = prepass.geo
    if (MASK_LAYERS is None or layer in MASK_LAYERS) and ST["mask_s"] < MASK_S:
        t = time.perf_counter()
        cols = torch.cat([torch.arange(s * geo.nb_pad, s * geo.nb_pad + geo.nb) for s in range(geo.shards)])
        m = torch.stack([ttnn.to_torch(x)[0, :, : geo.nb][..., cols] != 0 for x in _ring(prepass, out["block_mask"])])
        ST["density"][f"{step}:{layer}"] = round(float(m.float().mean()), 5)
        _save(f"mask_s{step}_l{layer}", np.packbits(m.numpy(), axis=-1))  # [shards, H, nb, ceil(nb*shards/8)]
        ST["mask_s"] += time.perf_counter() - t
    if QK_LAYERS and layer in QK_LAYERS and ST["qk_s"] < QK_S:
        t = time.perf_counter()
        rows = torch.tensor([b * sol_mod.BLOCK + o for b in range(geo.nb) for o in Q_OFFSETS if b * sol_mod.BLOCK + o < geo.rows])
        qs = torch.stack([ttnn.to_torch(x)[0][:, rows].to(torch.float16) for x in _ring(prepass, q)])
        ks = torch.stack([ttnn.to_torch(x)[0].to(torch.float16) for x in _ring(prepass, k)])
        _save(f"q_s{step}_l{layer}", qs.numpy())  # [shards, H, len(rows), D]
        _save(f"k_s{step}_l{layer}", ks.numpy())  # [shards, H, rows, D]
        if not (DUMP_DIR / "q_rows.npy").exists():
            _save("q_rows", rows.numpy())
        ST["qk_s"] += time.perf_counter() - t
        if ST["counts"]["qk_dumps"] == 0:
            logger.info(f"t773 first qk dump q {tuple(qs.shape)} k {tuple(ks.shape)} {ST['qk_s']:.2f} s")
        ST["counts"]["qk_dumps"] += 1


def _install(mesh_device):
    ST["mesh"] = mesh_device
    cls = sol_mod.SolPrepass
    for name in ("_run_pool", "_gather", "_run_route", "forward"):
        ORIG[name] = getattr(cls, name)
    pool, gather, route = (_stage(n, ORIG[n]) for n in ("_run_pool", "_gather", "_run_route"))
    ttnn.transformer.sparse_ring_sdpa = _stage("sparse_ring_sdpa", ttnn.transformer.sparse_ring_sdpa)
    attn_mod.ttnn = _Ttnn()

    def run_pool(self, q, k, v, persistent=True):
        if ST["mode"] == "pool2x":
            pool(self, q, k, v, persistent)  # persistent outputs: the second run overwrites them
        return pool(self, q, k, v, persistent)

    def run_gather(self, t):
        if ST["mode"] == "gather2x":
            ttnn.deallocate(gather(self, t))
        return gather(self, t)

    def run_route(self, q_bar, kc):
        if ST["mode"] == "route2x":
            ttnn.deallocate(route(self, q_bar, kc))
        return route(self, q_bar, kc)

    def forward(self, q, k, v, *, scale, report_density=False):
        mode = ST["mode"]
        if mode == "held":
            held = HELD_OUT.get(id(self))
            if held is None:
                held = HELD_OUT[id(self)] = ORIG["forward"](self, q, k, v, scale=scale)
                KEEP.update(id(t) for t in held.values())
            return held
        if mode == "hostdelay":
            end = time.perf_counter() + 0.0006
            while time.perf_counter() < end:
                pass
        if mode == "pre2x":
            for t in ORIG["forward"](self, q, k, v, scale=scale).values():
                ttnn.deallocate(t)
        out = ORIG["forward"](self, q, k, v, scale=scale)
        if ST["diag"]:
            step, layer = divmod(ST["n"], ST["layers"])
            ST["n"] += 1
            if DUMP_DIR is not None:
                try:
                    _dump(self, out, q, k, step, layer)
                except Exception as e:  # a dump never fails the timing run
                    logger.warning(f"t773 dump failed at step {step} layer {layer}: {e!r}")
        return out

    cls._run_pool, cls._gather, cls._run_route, cls.forward = run_pool, run_gather, run_route, forward
    logger.add(lambda m: ST.update(breakdown=m.record["message"]) if "denoise breakdown" in m.record["message"] else None,
               level="INFO")


def _psnr(a, b):
    if b is None or a.shape != b.shape or np.array_equal(a, b):
        return None
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return round(10 * np.log10(255.0**2 / mse), 2)


def _gen(pipeline, request, mode):
    ST.update(mode=mode, breakdown=None, counts=Counter())
    if mode == "dense":
        os.environ.pop("H3_SOL_ATTN", None)
    t = time.perf_counter()
    try:
        out = pipeline(PROMPT, seed=SEED, **request)
    finally:
        os.environ["H3_SOL_ATTN"] = "1"
    wall = time.perf_counter() - t
    m = re.search(r"first step ([\d.]+)s \| steady ([\d.]+)s over (\d+) steps \((\d+) ms/step\)", ST["breakdown"] or "")
    video = np.ascontiguousarray(out.video)
    audio = out.audio.cpu().numpy() if hasattr(out.audio, "cpu") else np.asarray(out.audio)
    psnr = None
    if ST.get("ref") is None:
        ST["ref"] = video
    elif not np.array_equal(video, ST["ref"]):  # only `held` may differ from the first (cold, `sol`) gen
        mse = float(np.mean((video.astype(np.float32) - ST["ref"].astype(np.float32)) ** 2))
        psnr = round(10 * np.log10(255.0**2 / mse), 2)
    row = {
        "mode": mode,
        "psnr_vs_first_db": psnr,
        "wall_s": round(wall, 3),
        "first_step_s": float(m.group(1)) if m else None,
        "steady_steps": int(m.group(3)) if m else None,
        "ms_per_step": int(m.group(4)) if m else None,
        "md5_video": hashlib.md5(video).hexdigest(),
        "md5_audio": hashlib.md5(np.ascontiguousarray(audio).tobytes()).hexdigest(),
        "counts": dict(ST["counts"]),
    }
    if EXTRA:
        prev = ST.setdefault("prev", {})
        if mode != "dense":
            row["psnr_vs_dense_db"] = _psnr(video, ST.get("dense"))
        row["psnr_vs_prev_same_mode_db"] = _psnr(video, prev.get(mode))
        row["same_as_prev_same_mode"] = None if mode not in prev else bool(np.array_equal(video, prev[mode]))
        prev[mode] = video
        if mode == "dense":
            ST.setdefault("dense", video)
    logger.info(f"t773 gen {json.dumps(row)}")
    return row


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t773_eros(mesh_device):
    _install(mesh_device)
    os.environ["H3_SOL_ATTN"] = "1"
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    ST["layers"] = len(pipeline._transformer.transformer_blocks)
    request = dict(num_frames=FRAMES, height=768, width=1344, num_inference_steps=STEPS)
    OUT.mkdir(parents=True, exist_ok=True)
    if DUMP_DIR is not None:
        DUMP_DIR.mkdir(parents=True, exist_ok=True)
    results = {"frames": FRAMES, "steps": STEPS, "seed": SEED, "prompt": PROMPT, "layers": ST["layers"],
               "trace_denoise": bool(pipeline.trace_denoise), "gens": []}

    def flush():
        (OUT / "result.json").write_text(json.dumps(results, indent=1))

    ST["diag"] = True
    results["cold"] = _gen(pipeline, request, "sol")
    ST["diag"] = False
    prepass = pipeline._transformer.transformer_blocks[0].attn._sol["prepass"]
    prepass = prepass[0] if isinstance(prepass, (list, tuple)) else prepass
    geo = prepass.geo
    meta = dict(rows=geo.rows, logical_n=geo.logical_n, shards=geo.shards, nb=geo.nb, nb_pad=geo.nb_pad,
                sink_tokens=prepass._key[1], tau=prepass.tau, scale=prepass._key[2], block=sol_mod.BLOCK,
                frames=FRAMES, steps=STEPS, seed=SEED, prompt=PROMPT, layers=ST["layers"], q_offsets=Q_OFFSETS)
    results.update(meta=meta, diag_calls_ms=ST["calls"], density=ST["density"],
                   dump_s={"mask": round(ST["mask_s"], 1), "qk": round(ST["qk_s"], 1)})
    if DUMP_DIR is not None:
        (DUMP_DIR / "meta.json").write_text(json.dumps(meta))
    flush()
    logger.info(f"t773 cold gen {results['cold']['wall_s']} s, dumps {results['dump_s']}, {len(ST['density'])} masks")

    last = 0.0
    for mode in [m for _ in range(ROUNDS) for m in PLAN] + ["held"] * HELD:
        if time.time() + 1.3 * last + 15 > DEADLINE:
            logger.warning(f"t773 stopping before {mode}: {DEADLINE - time.time():.0f} s left")
            results["stopped_before"] = mode
            break
        try:
            row = _gen(pipeline, request, mode)
        except Exception as e:  # `held` keeps about 1 GB per device at 10 s: report, do not fail the measured gens
            if mode != "held":
                raise
            logger.warning(f"t773 held gen failed: {e!r}")
            results["held_error"] = repr(e)[:2000]
            break
        last = row["wall_s"]
        results["gens"].append(row)
        flush()
    ST["mode"] = "sol"
    for held in HELD_OUT.values():
        for t in held.values():
            ttnn.deallocate(t)
    KEEP.clear()
    flush()
    logger.info(f"t773 result {json.dumps({k: v for k, v in results.items() if k not in ('diag_calls_ms', 'density')})}")
