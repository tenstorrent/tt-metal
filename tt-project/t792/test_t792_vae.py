# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t792 device driver (copied into the worktree for one broker job, removed after; never committed to the code branch).

VAE-only H3 decode on the 4x8 ring as the pipeline serves it (yuv420 strip stitch, bf16, 1344x768), one arm per
process: T792_WPC waves per decoder call and T792_OVERLAP px of tile overlap. Latents per clip length (T792_CHUNKS
temporal chunks: 14 = 10 s, 9 = 6 s) are seeded noise, or every c<chunks>_*.pt under T792_LATENTS (real latents).
Per length: one warm decode, then T792_REPS timed decodes of the first latents and one of each other; each timed
decode is a line of results.jsonl (wall and the decode profile). The planes of each latent's first timed decode are
compared with <T792_REF>/planes/<name>.npy when T792_REF is set (identical bytes, or PSNR and max abs diff) and
saved under planes/ unless identical to it. A rerun skips lengths with a done marker.
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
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
WPC = int(os.environ.get("T792_WPC", "1"))
OVERLAP = int(os.environ.get("T792_OVERLAP", "64"))
CHUNKS = [int(c) for c in os.environ.get("T792_CHUNKS", "14,9").split(",")]
REPS = int(os.environ.get("T792_REPS", "3"))
LATENTS = os.environ.get("T792_LATENTS")
REF = os.environ.get("T792_REF")
DEADLINE = float(os.environ["T792_DEADLINE"])  # epoch: no length starts past it


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _latents(config, chunks: int) -> dict[str, torch.Tensor]:
    if LATENTS:
        found = {p.stem: torch.load(p, map_location="cpu").float() for p in sorted(Path(LATENTS).glob(f"c{chunks}_*.pt"))}
        assert found, f"no c{chunks}_*.pt under {LATENTS}"
        return found
    frames = config.tokens_chunk_size * (chunks + 1) - config.token_drop
    generator = torch.Generator().manual_seed(chunks)
    return {f"c{chunks}_noise": torch.randn(1, config.latent_channels, frames, *DECODE_STAGE_LATENT_HW, generator=generator)}


def _compare(name: str, planes: np.ndarray) -> dict:
    ref_path = Path(REF) / "planes" / f"{name}.npy" if REF else None
    if ref_path is None or not ref_path.exists():
        return {"ref": None}
    ref = np.load(ref_path, mmap_mode="r")
    if ref.shape != planes.shape:
        return {"ref": str(ref_path), "identical": False, "shape": [list(ref.shape), list(planes.shape)]}
    if np.array_equal(ref, planes):
        return {"ref": str(ref_path), "identical": True}
    diff = planes.astype(np.int16) - ref
    mse = float(np.mean(diff.astype(np.float32) ** 2))
    per_frame = np.mean(diff.astype(np.float32) ** 2, axis=(1, 2))
    return {
        "ref": str(ref_path),
        "identical": False,
        "psnr_db": round(10 * np.log10(255.0**2 / mse), 2),
        "worst_frame_psnr_db": round(10 * np.log10(255.0**2 / float(per_frame.max())), 2),
        "max_abs": int(np.abs(diff).max()),
    }


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_RING, indirect=["mesh_device", "device_params"])
def test_t792(mesh_device):
    signal.signal(signal.SIGTERM, _term)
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
        # each set only off its default: no commit under test has both options
        **({"waves_per_call": WPC} if WPC != 1 else {}),
        **({"decode_tile_overlap": OVERLAP} if OVERLAP != 64 else {}),
    )
    vae.load_state(_decode_stage_state(weights_dir))
    vae.log_profile = True
    (OUT / "planes").mkdir(parents=True, exist_ok=True)
    for chunks in CHUNKS:
        mark = OUT / f"done.c{chunks}.r{REPS}"
        if mark.exists():
            continue
        if time.time() > DEADLINE:
            logger.info(f"T792 out of time before c{chunks}")
            return
        first = True
        for name, latents in _latents(config, chunks).items():
            if first:
                started = time.perf_counter()
                vae.decode(latents, output_type="yuv420")
                logger.info(f"T792 warm c{chunks} wpc={WPC} overlap={OVERLAP} {time.perf_counter() - started:.1f} s")
            rows = []
            for rep in range(REPS if first else 1):
                # as the pipeline does while it denoises: the clip assembly's host buffer is mapped before the decode
                vae.reserve_decode_output(*latents.shape[2:])
                time.sleep(2.0)
                started = time.perf_counter()
                planes = vae.decode(latents, output_type="yuv420")
                wall = time.perf_counter() - started
                profile = {k: round(v, 4) for k, v in vae.last_decode_profile.items() if isinstance(v, (int, float))}
                row = {"name": name, "chunks": chunks, "wpc": WPC, "overlap": OVERLAP, "rep": rep, "wall_s": round(wall, 4)}
                if rep == 0:
                    first_planes = np.asarray(planes)
                    row["shape"] = list(first_planes.shape)
                elif rep == 1:
                    row["same_as_rep0"] = bool(np.array_equal(first_planes, np.asarray(planes)))
                row["profile"] = profile
                rows.append(row)
                del planes
            # compared and saved after the timed decodes: a 376 MB write between them slows the next one's host part
            rows[0]["cmp"] = _compare(name, first_planes)
            if not rows[0]["cmp"].get("identical"):
                with open(OUT / "planes" / f"{name}.npy", "wb") as f:
                    np.save(f, first_planes)
                    f.flush()
                    os.fsync(f.fileno())
            del first_planes
            with open(OUT / "results.jsonl", "a") as f:
                for row in rows:
                    logger.info(f"T792 row {json.dumps({k: v for k, v in row.items() if k != 'profile'})}")
                    f.write(json.dumps(row) + "\n")
            first = False
        mark.touch()
