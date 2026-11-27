# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t792 batched device driver (copied into a snapshot for one job; never committed to the code branch).

VAE-only H3 decode on the 4x8 ring as the pipeline serves it (yuv420 strip stitch, bf16, 1344x768), every arm in
one model load, on seeded noise latents (14 chunks = 10 s, 9 = 6 s). Blocks, in order, each with a done marker so
a rerun resumes at the first one not done:
  overlap 64: per length, idle host then loaded host: T792_REPS x (clip assembled after the decode, beside it)
  overlap 32 (set on the same VAE, as MiniMaxH3Vae(decode_tile_overlap=32) does): per length, idle host only
The two assembly arms alternate inside a block, so they see the same host. "Loaded" is T792_HOGS processes of this
driver's own (default: half the cores it may use), half copying 32 MB arrays, half faulting in 256 MB of fresh
memory, each ending itself after 150 s. A timed decode is one line of results.jsonl: wall, the decode profile, the
time spent taking the output buffer, and the process's page faults, CPU time and forced switches over the decode.
T792_HOSTS=idle leaves the loaded blocks out (a box other people use is never loaded on purpose).
With T792_LATENTS=<folder of c<chunks>_s<seed>.pt real latents> it times nothing: it decodes each at overlap 64, then
at 32, and saves the planes as o64/planes/<name>.npy and o32/planes/<name>.npy for seam792.py (marker done.seam).
"""

from __future__ import annotations

import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.vae.minimax_h3 import temporal_minimax_h3 as tm
from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae, MiniMaxH3VaeConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.minimax_h3.common import weights_subdir
from models.tt_dit.tests.models.minimax_h3.test_performance_vae_minimax_h3 import (
    DECODE_STAGE_LATENT_HW,
    MESH_4X8_RING,
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    _decode_stage_state,
)

OUT = Path(os.environ["T792_OUT"])
DEADLINE = float(os.environ["T792_DEADLINE"])  # epoch: no block starts past it
CHUNKS = [int(c) for c in os.environ.get("T792_CHUNKS", "14,9").split(",")]
REPS = int(os.environ.get("T792_REPS", "4"))
HOGS = int(os.environ.get("T792_HOGS", str(len(os.sched_getaffinity(0)) // 2)))
HOSTS = os.environ.get("T792_HOSTS", "idle,loaded").split(",")
LATENTS = os.environ.get("T792_LATENTS")
HOG = """import sys, time, numpy as np
end = time.time() + 150
a = np.ones(32 << 20, dtype=np.uint8)
while time.time() < end:
    if sys.argv[1] == "copy":
        a.copy()
    else:
        x = np.empty(256 << 20, dtype=np.uint8)
        x[::4096] = 1
        del x
"""
TAKE = [0.0]


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _timed(vae, latents, beside: bool):
    vae.assemble_beside_decode = beside
    # as the pipeline does while it denoises: the clip assembly's host buffer is mapped before the decode
    vae.reserve_decode_output(*latents.shape[2:])
    time.sleep(2.0)
    TAKE[0] = 0.0
    before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    planes = vae.decode(latents, output_type="yuv420")
    wall = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_SELF)
    return planes, {
        "wall_s": round(wall, 4),
        "take_s": round(TAKE[0], 4),
        "minflt": after.ru_minflt - before.ru_minflt,
        "majflt": after.ru_majflt - before.ru_majflt,
        "forced_switches": after.ru_nivcsw - before.ru_nivcsw,
        "cpu_s": round(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime, 3),
        "load1": round(os.getloadavg()[0], 1),
        "profile": {k: round(v, 4) for k, v in vae.last_decode_profile.items() if isinstance(v, (int, float))},
    }


def _psnr(ref: np.ndarray, planes: np.ndarray) -> dict:
    if ref.shape != planes.shape:
        return {"identical": False, "shape": [list(ref.shape), list(planes.shape)]}
    if np.array_equal(ref, planes):
        return {"identical": True}
    per_frame = np.array([np.mean((planes[i].astype(np.float32) - ref[i]) ** 2) for i in range(len(ref))])
    return {
        "identical": False,
        "psnr_db": round(float(10 * np.log10(255.0**2 / per_frame.mean())), 2),
        "worst_frame_psnr_db": round(float(10 * np.log10(255.0**2 / per_frame.max())), 2),
    }


def _seam(vae, out: Path = OUT):
    files = sorted(Path(LATENTS).glob("c*_s*.pt"))
    assert files, f"no c*_s*.pt under {LATENTS}"
    for overlap in (64, 32):
        if overlap != 64:
            vae.decode_tile_overlap, vae.pack_spare_columns = overlap, True
        for path in files:
            planes_path = out / f"o{overlap}" / "planes" / f"{path.stem}.npy"
            if planes_path.exists():
                continue
            if time.time() > DEADLINE:
                logger.info(f"T792 out of time before seam overlap {overlap} {path.stem}")
                return
            planes = np.asarray(vae.decode(torch.load(path, map_location="cpu").float(), output_type="yuv420"))
            planes_path.parent.mkdir(parents=True, exist_ok=True)
            with open(planes_path.with_suffix(".tmp"), "wb") as f:
                np.save(f, planes)
            planes_path.with_suffix(".tmp").rename(planes_path)
            if overlap == 32:
                ref = np.load(out / "o64" / "planes" / planes_path.name, mmap_mode="r")
                logger.info(f"T792 row {json.dumps({'seam': path.stem, 'vs_overlap64': _psnr(ref, planes)})}")
            del planes
    (out / "done.seam").touch()


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_RING, indirect=["mesh_device", "device_params"])
def test_t792_host(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    take = tm.empty_uint8

    def timed_take(shape):
        started = time.perf_counter()
        try:
            return take(shape)
        finally:
            TAKE[0] += time.perf_counter() - started

    tm.empty_uint8 = timed_take
    weights_dir = weights_subdir("vae")
    assert weights_dir, "MINIMAX_H3_MODEL_PATH has no vae"
    config = MiniMaxH3VaeConfig.from_pretrained(weights_dir)
    vae = MiniMaxH3Vae(
        config,
        task="t2va",
        mesh_device=mesh_device,
        ccl_manager=CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Ring),
        dtype=ttnn.bfloat16,
        device_stitch=True,
        pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
    )
    vae.load_state(_decode_stage_state(weights_dir))
    vae.log_profile = True
    if LATENTS:
        _seam(vae)
        return
    latents = {
        chunks: torch.randn(
            1,
            config.latent_channels,
            config.tokens_chunk_size * (chunks + 1) - config.token_drop,
            *DECODE_STAGE_LATENT_HW,
            generator=torch.Generator().manual_seed(chunks),
        )
        for chunks in CHUNKS
    }
    blocks = [(64, chunks, host) for chunks in CHUNKS for host in HOSTS]
    blocks += [(32, chunks, "idle") for chunks in CHUNKS]
    ref, warmed, hogs = {}, set(), []
    try:
        for overlap, chunks, host in blocks:
            mark = OUT / f"done.o{overlap}.c{chunks}.{host}"
            if mark.exists():
                continue
            if time.time() > DEADLINE:
                logger.info(f"T792 out of time before overlap {overlap} c{chunks} {host}")
                return
            if overlap != vae.decode_tile_overlap:
                for c in CHUNKS:  # the overlap-64 planes the overlap-32 ones are compared with
                    if c not in ref:
                        ref[c] = vae.decode(latents[c], output_type="yuv420")
                vae.decode_tile_overlap, vae.pack_spare_columns = overlap, True
            if (overlap, chunks) not in warmed:
                started = time.perf_counter()
                vae.decode(latents[chunks], output_type="yuv420")
                logger.info(f"T792 warm overlap={overlap} c{chunks} {time.perf_counter() - started:.1f} s")
                warmed.add((overlap, chunks))
            if host == "loaded":
                hogs = [
                    subprocess.Popen([sys.executable, "-c", HOG, "copy" if i % 2 else "churn"]) for i in range(HOGS)
                ]
                time.sleep(3.0)
            rows, first = [], None
            for rep in range(REPS):
                for beside in (False, True):
                    planes, row = _timed(vae, latents[chunks], beside)
                    row = {
                        "overlap": overlap,
                        "chunks": chunks,
                        "host": host,
                        "assemble": "beside" if beside else "after",
                        "rep": rep,
                        **row,
                    }
                    if first is None:
                        first = planes
                    elif rep == 0:
                        row["same_as_after"] = bool(np.array_equal(first, planes))
                    rows.append(row)
                    del planes
            for hog in hogs:
                hog.terminate()
            hogs = []
            if overlap == 64:
                ref.setdefault(chunks, first)
            else:
                rows[0]["vs_overlap64"] = _psnr(ref[chunks], first)
            with open(OUT / "results.jsonl", "a") as f:
                for row in rows:
                    logger.info(f"T792 row {json.dumps({k: v for k, v in row.items() if k != 'profile'})}")
                    f.write(json.dumps(row) + "\n")
            mark.touch()
    finally:
        for hog in hogs:
            hog.terminate()
        tm.empty_uint8 = take
