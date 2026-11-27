# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t764 device driver (copied into the worktree for one broker job, removed after; never committed to the code branch).

10Eros-Max as sulphur serves it (t2va, yuv420, warmup off, 9 steps = 8 forwards, 1344x768), one length per job
(T764_FRAMES: 158 = 6 s, 243 = 10 s), dense and Sol-Attn (H3_SOL_ATTN=1) in one pipeline:
  dense: a cold gen (eager, with the per-call diagnostics below), then T764_REPS timed traced gens at seed 0
  sol  : H3_SOL_ATTN=1 (the pipeline releases its traces and goes cold), a cold eager diagnostic gen, then T764_REPS
         timed traced gens at seed 0
Per-call diagnostics (cold eager gens only): each attention op and the Sol pre-pass between two device syncs, and,
for a few layers of forwards 2 and 6, the Sol block mask read back from the SP ring of TP rank 0 (density, per-device
and per-core kept blocks). Results: $T764_OUT/diag.json and the pipeline's "denoise breakdown" lines.
An arm "sol@<tau>" runs Sol at that H3_SOL_TAU. T764_MASK_DIR saves those masks (npz, bool [shards, H, nb, nb*shards]);
T764_DUMP_QK=1 also saves the Q and K the attention op got (fp16 [shards, H, rows, D]) for the same layers.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as attn_mod
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sol_mod
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["T764_OUT"])
FRAMES = int(os.environ["T764_FRAMES"])
REPS = int(os.environ.get("T764_REPS", "2"))
ARMS = os.environ.get("T764_ARMS", "dense,sol").split(",")
MASK_LAYERS = {0, 12, 24, 36, 48}
MASK_STEPS = {1, 5}
MASK_DIR = os.environ.get("T764_MASK_DIR")
DUMP_QK = os.environ.get("T764_DUMP_QK") == "1"
DEADLINE = float(os.environ.get("T764_DEADLINE", "0"))  # epoch; sweep mode (REPS 0) skips arms that would run past it
EROS_PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)

DIAG = {"on": False, "arm": None, "calls": {}, "masks": [], "n_prepass": 0}


def _timed(label, fn):
    def wrapper(*args, **kwargs):
        if not DIAG["on"]:
            return fn(*args, **kwargs)
        dev = DIAG["mesh"]
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        out = fn(*args, **kwargs)
        ttnn.synchronize_device(dev)
        DIAG["calls"].setdefault(f"{DIAG['arm']}:{label}", []).append((time.perf_counter() - t) * 1e3)
        return out

    return wrapper


def _mask_stats(prepass, mask, sdpa_grid):
    """Kept blocks of one layer's mask, from the 8 SP devices of TP rank 0."""
    geo = prepass.geo
    mesh_shape = tuple(prepass.mesh_device.shape)
    devs = ttnn.get_device_tensors(mask)
    sp_axis = prepass.sp_axis
    ranks = [devs[s * mesh_shape[1]] if sp_axis == 0 else devs[s] for s in range(geo.shards)]
    cols = torch.cat([torch.arange(s * geo.nb_pad, s * geo.nb_pad + geo.nb) for s in range(geo.shards)])
    per_dev = []
    for t in ranks:
        m = (ttnn.to_torch(t)[0, :, : geo.nb][..., cols] != 0).float()  # [H, nb, nb*shards]
        per_dev.append(m)
    heads = per_dev[0].shape[0]
    cores = sdpa_grid[0] * sdpa_grid[1]
    per_head = max(cores // heads, 1)
    chunk = math.ceil(geo.nb / per_head)
    sink_blocks = math.ceil(prepass._key[1] / sol_mod.BLOCK)  # _key = (geo, sink_tokens, scale)
    row_kept = torch.stack([m.sum(-1) for m in per_dev])  # [shards, H, nb]
    core_load = torch.stack(
        [row_kept[:, :, i : i + chunk].sum(-1) for i in range(0, geo.nb, chunk)], dim=-1
    )  # [shards, H, cores per head]
    total = sum(float(m.numel()) for m in per_dev)
    kept = sum(float(m.sum()) for m in per_dev)
    dev_load = row_kept.sum((1, 2))
    return torch.stack(per_dev).bool(), {
        "density": kept / total,
        "nb": geo.nb,
        "n_blocks": geo.nb * geo.shards,
        "heads": heads,
        "sink_blocks": sink_blocks,
        "row0_dense_frac": float(per_dev[0][:, 0].mean()),
        "kept_per_device": [float(x) for x in dev_load],
        "device_max_over_mean": float(dev_load.max() / dev_load.mean()),
        "core_chunk_rows": chunk,
        "core_max_over_mean": float(core_load.max() / core_load.mean()),
        "core_max": float(core_load.max()),
        "core_mean": float(core_load.mean()),
        "density_per_device": [float(m.mean()) for m in per_dev],
    }


def _ring(prepass, t):
    devs = ttnn.get_device_tensors(t)
    cols = tuple(prepass.mesh_device.shape)[1]
    return [devs[s * cols] if prepass.sp_axis == 0 else devs[s] for s in range(prepass.geo.shards)]


def _dump(prepass, mask, q, k, name, scale):
    import numpy as np

    d = Path(MASK_DIR)
    d.mkdir(parents=True, exist_ok=True)
    geo = prepass.geo
    meta = dict(rows=geo.rows, logical_n=geo.logical_n, shards=geo.shards, nb=geo.nb, sink_tokens=prepass._key[1],
                tau=prepass.tau, scale=scale, block=sol_mod.BLOCK)
    tmp = d / f".{name}.tmp.npz"
    np.savez_compressed(tmp, mask=mask.numpy(), **meta)
    tmp.rename(d / f"mask_{name}.npz")
    if DUMP_QK and DIAG["arm"] == "sol@1.0" and (not DEADLINE or time.time() + 150 < DEADLINE):
        t = time.perf_counter()
        qk = {n: torch.stack([ttnn.to_torch(x)[0].to(torch.float16) for x in _ring(prepass, src)]) for n, src in (("q", q), ("k", k))}
        tmp = d / f".{name}.tmp.pt"
        torch.save(dict(qk, **meta), tmp)
        tmp.rename(d / f"qk_{name}.pt")
        logger.info(f"t764 dumped qk {name} q {tuple(qk['q'].shape)} in {time.perf_counter() - t:.1f} s")


def _install(mesh_device):
    DIAG["mesh"] = mesh_device
    tr = ttnn.transformer
    for name in ("ring_joint_scaled_dot_product_attention", "exp_ring_joint_scaled_dot_product_attention", "sparse_ring_sdpa"):
        setattr(tr, name, _timed(name, getattr(tr, name)))
    orig_forward = sol_mod.SolPrepass.forward

    def forward(self, q, k, v, *, scale, report_density=False):
        if not DIAG["on"]:
            return orig_forward(self, q, k, v, scale=scale, report_density=report_density)
        out = _timed("sol_prepass", lambda: orig_forward(self, q, k, v, scale=scale))()
        idx = DIAG["n_prepass"]
        DIAG["n_prepass"] += 1
        layers = DIAG["layers_per_step"]
        step, layer = divmod(idx, layers) if layers else (0, -1)
        if step in MASK_STEPS and layer in MASK_LAYERS:
            mask, st = _mask_stats(self, out["block_mask"], DIAG["sdpa_grid"])
            st.update(arm=DIAG["arm"], step=step, layer=layer, tau=self.tau)
            DIAG["masks"].append(st)
            logger.info(f"t764 mask {json.dumps({k: v for k, v in st.items() if 'per_device' not in k})}")
            if MASK_DIR:
                try:
                    _dump(self, mask, q, k, f"{DIAG['arm'].replace('@', '_tau')}_step{step}_layer{layer}", scale)
                except Exception as e:  # a dump never fails the timing run
                    logger.warning(f"t764 dump failed: {e!r}")
        return out

    sol_mod.SolPrepass.forward = forward


def _write(output, name):
    OUT.mkdir(parents=True, exist_ok=True)
    mp4 = OUT / f"{name}.mp4"
    export_video_audio_yuv(
        output.video, str(mp4), fps=output.fps, audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate)
    )
    logger.info(f"t764 wrote {mp4}")


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t764_eros(mesh_device):
    _install(mesh_device)
    os.environ.pop("H3_SOL_ATTN", None)
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    blocks = pipeline._transformer.transformer_blocks
    DIAG["layers_per_step"] = len(blocks)
    DIAG["sdpa_grid"] = tuple(blocks[0].attn.sdpa_worker_grid)
    DIAG["fidelity"] = str(blocks[0].attn.sdpa_matmul_fidelity)
    logger.info(f"t764 layers {len(blocks)} sdpa grid {DIAG['sdpa_grid']} fidelity {DIAG['fidelity']}")
    request = dict(num_frames=FRAMES, height=768, width=1344, num_inference_steps=9)
    results = {"frames": FRAMES, "fidelity": DIAG["fidelity"], "sdpa_grid": DIAG["sdpa_grid"], "arms": {}}
    last = 120.0
    for arm in ARMS:
        if REPS == 0 and DEADLINE and time.time() + 1.3 * last > DEADLINE:
            logger.warning(f"t764 skipping arm {arm} and the rest: {DEADLINE - time.time():.0f} s left, last arm took {last:.0f} s")
            results["skipped_from"] = arm
            break
        os.environ.pop("H3_SOL_ATTN", None)
        os.environ.pop("H3_SOL_TAU", None)
        if arm.startswith("sol"):
            os.environ["H3_SOL_ATTN"] = "1"
            if "@" in arm:
                os.environ["H3_SOL_TAU"] = arm.split("@")[1]
        DIAG.update(on=True, arm=arm, n_prepass=0)
        t = time.perf_counter()
        out = pipeline(EROS_PROMPT, seed=0, **request)
        cold = last = time.perf_counter() - t
        DIAG["on"] = False
        walls = []
        for rep in range(REPS):
            logger.info(f"t764 timed gen arm={arm} rep={rep}")
            t = time.perf_counter()
            out = pipeline(EROS_PROMPT, seed=0, **request)
            walls.append(time.perf_counter() - t)
            logger.info(f"t764 gen wall arm={arm} rep={rep} {walls[-1]:.3f} s")
        _write(out, f"{arm.replace('@', '_tau')}_f{FRAMES}_s0")
        calls = {k: v for k, v in DIAG["calls"].items() if k.startswith(f"{arm}:")}
        results["arms"][arm] = {
            "cold_gen_s": cold,
            "gen_wall_s": walls,
            "calls_ms_median": {k: statistics.median(v[1:] or v) for k, v in calls.items()},
            "calls_n": {k: len(v) for k, v in calls.items()},
            "calls_ms": {k: [round(x, 3) for x in v] for k, v in calls.items()},
        }
        (OUT / "diag.json").write_text(json.dumps(dict(results, masks=DIAG["masks"]), indent=1))
    os.environ.pop("H3_SOL_ATTN", None)
    os.environ.pop("H3_SOL_TAU", None)
    for a in results["arms"].values():
        a.pop("calls_ms")
    logger.info(f"t764 diag {json.dumps(results)}")
