# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t914 VAE-only device driver (from t792's test_t792_host.py; copied into the job's snapshot tree for one broker
job, removed after; never committed to the code branch).

The H3 VAE decode on the 4x8 ring as the pipeline serves it (yuv420 strip stitch, bf16, 1344x768, two waves per
device, the clip assembled beside the decode), on saved pipeline latents, in four arms:
  default  overlap 64, the decoder's own matmul fidelity
  o32      MiniMaxH3Vae(decode_tile_overlap=32)'s setting, on the default VAE
  lofi     MiniMaxH3Vae(decoder_matmul_fidelity=LoFi), overlap 64
  both     the LoFi VAE at overlap 32
Each VAE goes from 64 to 32 once and never back. Per arm: the planes of every clip (<arm>/planes/<clip>.npy;
eros10_s<n> = a 10 s 10Eros latent, eros6_s<n> = its first 9 chunks, hf10_s<n> and hf6_s<n> the same for
HyperFlow when its latents are there), then 3 timed decodes per length on eros seed 0 (a line of results.jsonl
each: wall, the decode profile, host state), behind the arm's planes decodes and one untimed decode, or two.
A rerun skips what is saved. No decode starts past T914_DEADLINE.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn

sys.path.insert(0, os.environ["T914_DIR"])
import fasth3_ab  # noqa: E402

from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae, MiniMaxH3VaeConfig  # noqa: E402
from models.tt_dit.parallel.manager import CCLManager  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import weights_subdir  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.test_performance_vae_minimax_h3 import (  # noqa: E402
    MESH_4X8_RING,
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    _decode_stage_state,
)

OUT = Path(os.environ["T914_OUT"])
DEADLINE = float(os.environ["T914_DEADLINE"])  # epoch: no decode starts past it
EROS = Path(os.environ["T914_EROS_LAT"])
HF = Path(os.environ["T914_HF_LAT"])
REPS = 3
LOFI = ttnn.MathFidelity.LoFi
ARMS = [("default", None, 64), ("o32", None, 32), ("lofi", LOFI, 64), ("both", LOFI, 32)]


class OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _decode(vae, latents):
    if time.time() > DEADLINE:
        raise OutOfTime
    return np.asarray(vae.decode(latents, output_type="yuv420"))


def _save(planes, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, planes)
        f.flush()
        os.fsync(f.fileno())  # written out here, not under a later timed decode
    tmp.rename(path)


def _timed(vae, latents):
    # as the pipeline does while it denoises: the clip assembly's host buffer is mapped before the decode
    vae.reserve_decode_output(*latents.shape[2:])
    time.sleep(2.0)
    state = fasth3_ab.host_state()
    if time.time() > DEADLINE:
        raise OutOfTime
    started = time.perf_counter()
    vae.decode(latents, output_type="yuv420")
    wall = time.perf_counter() - started
    profile = {k: round(v, 4) for k, v in vae.last_decode_profile.items() if isinstance(v, (int, float))}
    return {"wall_s": round(wall, 4), "profile": profile, **state}


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_RING, indirect=["mesh_device", "device_params"])
def test_t914_vae(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    weights_dir = weights_subdir("vae")
    assert weights_dir, "MINIMAX_H3_MODEL_PATH has no vae"
    config = MiniMaxH3VaeConfig.from_pretrained(weights_dir)
    short = config.tokens_chunk_size * (9 + 1) - config.token_drop  # latent frames of 9 chunks (6 s)

    eros = sorted(EROS.glob("c14_s*.pt"))
    assert len(eros) == 5, f"expected 5 10Eros latents under {EROS}, found {len(eros)}"
    hf = sorted(HF.glob("c14_s*.pt")) if (HF / "done").exists() else []
    clips = [(f"{model}{sec}_{p.stem.split('_')[1]}", p, cut) for model, paths in (("eros", eros), ("hf", hf))
             for p in paths for sec, cut in ((10, None), (6, short))]

    def load(path, cut):
        latents = torch.load(path, map_location="cpu").float()
        return latents if cut is None else latents[:, :, :cut].contiguous()

    state, ccl, vaes = None, CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Ring), {}

    def vae_for(fidelity, overlap):
        nonlocal state
        if fidelity not in vaes:
            if state is None:
                state = _decode_stage_state(weights_dir)
            started = time.perf_counter()
            vae = MiniMaxH3Vae(
                config,
                task="t2va",
                mesh_device=mesh_device,
                ccl_manager=ccl,
                dtype=ttnn.bfloat16,
                device_stitch=True,
                pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
                waves_per_device=2,
                decoder_matmul_fidelity=fidelity,
            )
            vae.load_state(state)
            vae.log_profile = True
            vaes[fidelity] = vae
            logger.info(f"t914 built the {fidelity or 'default'} VAE in {time.perf_counter() - started:.1f} s")
        vae = vaes[fidelity]
        if overlap != vae.decode_tile_overlap:
            assert overlap == 32, "a VAE only goes from 64 to 32"
            vae.decode_tile_overlap, vae.pack_spare_columns = overlap, True
        return vae

    try:
        for arm, fidelity, overlap in ARMS:
            mark = OUT / f"done.{arm}"
            if mark.exists():
                continue
            todo = [(name, p, cut) for name, p, cut in clips if not (OUT / arm / "planes" / f"{name}.npy").exists()]
            timed = (OUT / f"done.time.{arm}").exists()
            if not todo and timed:
                if hf:
                    mark.touch()
                continue
            vae = vae_for(fidelity, overlap)
            for name, path, cut in todo:
                started = time.perf_counter()
                planes = _decode(vae, load(path, cut))
                _save(planes, OUT / arm / "planes" / f"{name}.npy")
                logger.info(f"t914 planes {arm} {name} {planes.shape} {time.perf_counter() - started:.1f} s")
                del planes
            if not timed:
                rows = []
                for chunks, cut in ((14, None), (9, short)):
                    latents = load(eros[0], cut)
                    for _ in range(1 if todo else 2):  # a resumed arm has decoded nothing in this process yet
                        _decode(vae, latents)
                    for rep in range(REPS):
                        row = {"arm": arm, "chunks": chunks, "rep": rep, **_timed(vae, latents)}
                        row["job"] = os.environ.get("T914_JOB", "")
                        logger.info(f"t914 row {json.dumps({k: v for k, v in row.items() if k != 'profile'})}")
                        rows.append(row)
                with open(OUT / "results.jsonl", "a") as f:
                    f.writelines(json.dumps(row) + "\n" for row in rows)
                (OUT / f"done.time.{arm}").touch()
            if hf:
                mark.touch()
    except OutOfTime:
        logger.warning("t914 out of time, a rerun resumes")
        return
    if all((OUT / f"done.{arm}").exists() for arm, _, _ in ARMS):
        (OUT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info("t914 done")
    elif all((OUT / f"done.time.{arm}").exists() for arm, _, _ in ARMS):
        (OUT / "done.eros").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info("t914 10Eros done; HyperFlow latents not there")
