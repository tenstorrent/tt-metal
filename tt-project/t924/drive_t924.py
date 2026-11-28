"""t924 device driver (copied into the job's snapshot tree for one broker job, removed after; never committed to
the code branch). Sol-H3-VAE's decoder on the 4x8 ring, in resumable stages:

  pcc    a latent crop decoded layer by layer: PCC of the tokens and the globals after every layer against the
         official decoder's (ref924.py), and of the decoded pixels -> pcc.json (pcc.partial.json while it runs)
  sol    the 10 s latents of 2 seeds decoded whole, as served (pixel de-normalization folded, uint8 read-back):
         frames saved as sol/c14_s<n>.npy (frames, 768, 1344, 3) uint8
  today  today's decoder as the pipeline serves it (yuv420 strip stitch, two waves per device) on the same
         latents: planes saved as today/c14_s<n>.npy
  time   both decoders in this one process, each as a block of 4 decodes of seed 0 (the first two are warm-up):
         a line of results.jsonl each (wall, the decode's own profile, host load and memory)
A rerun skips what is saved. No step starts unless its estimate fits before T924_DEADLINE.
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
from safetensors.torch import load_file

import ttnn

sys.path.insert(0, os.environ["T924_DIR"])
import fasth3_ab  # noqa: E402

from models.tt_dit.models.vae.minimax_h3.decoder_minimax_h3 import unpatchify  # noqa: E402
from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae, MiniMaxH3VaeConfig  # noqa: E402
from models.tt_dit.models.vae.sol_h3.decoder_sol_h3 import SolH3Vae, _on_mesh  # noqa: E402
from models.tt_dit.models.vae.sol_h3.layout_sol_h3 import (  # noqa: E402
    WINDOW_TOKENS,
    SolLayout,
    frame_keep,
    gather_tokens,
    scatter_tokens,
)
from models.tt_dit.parallel.manager import CCLManager  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import weights_subdir  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.test_performance_vae_minimax_h3 import (  # noqa: E402
    MESH_4X8_RING,
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    _decode_stage_state,
)

OUT = Path(os.environ["T924_OUT"])
REF = Path(os.environ["T924_REF"])
LAT = Path(os.environ["T924_LAT"])
WEIGHTS = os.environ["T924_SOL_WEIGHTS"]
DEADLINE = float(os.environ["T924_DEADLINE"])  # epoch: no step ends past it by its estimate
JOB = os.environ.get("T924_JOB", "")
SEEDS = (0, 1)
REPS = 4


class OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _room(seconds):
    if time.time() + seconds > DEADLINE:
        raise OutOfTime


def _save(array, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
        f.flush()
        os.fsync(f.fileno())  # written out here, not under a later timed decode
    tmp.rename(path)


def _pcc(got, want):
    got, want = got.double().flatten(), want.double().flatten()
    got, want = got - got.mean(), want - want.mean()
    return float(got @ want / (got.norm() * want.norm() + 1e-30))


def _latents(seed):
    return torch.load(LAT / f"c14_s{seed}.pt", map_location="cpu").float()


def _record(line):
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps({**line, "job": JOB}) + "\n")


def _timed(arm, vae, latents, output_type):
    for rep in range(REPS):
        time.sleep(2.0)
        state = fasth3_ab.host_state()
        _room(40)
        started = time.perf_counter()
        vae.decode(latents, output_type=output_type)
        wall = time.perf_counter() - started
        profile = {k: round(v, 4) for k, v in vae.last_decode_profile.items() if isinstance(v, (int, float))}
        _record({"arm": arm, "clip": "c14_s0", "rep": rep, "wall_s": round(wall, 4), "profile": profile, **state})


def _stage_pcc(vae, mesh_device):
    meta = json.loads((REF / "meta.json").read_text())
    frames, height, width = meta["crop"]
    latents = _latents(0)[:, :, :frames, :height, :width]
    dec = vae.decoder
    rows, cols = tuple(mesh_device.shape)
    layout = SolLayout(frames, height, width, mesh_rows=rows, mesh_cols=cols)
    count = frames * height * width
    result = {"crop": [frames, height, width], "job": JOB, "layers": []}

    def read(x, parity):
        slots = ttnn.to_torch(x, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).float()
        slots = slots.view(layout.chips, layout.num_windows, WINDOW_TOKENS, -1)
        return scatter_tokens(slots, layout.token_index(parity), count)

    tables = dec.device_tables(layout)
    tokens = latents[0].permute(1, 2, 3, 0).reshape(-1, latents.shape[1])
    tokens = gather_tokens(tokens, layout.token_index(0)).flatten(0, 1)
    x = dec.proj_in(_on_mesh(tokens, mesh_device, shard=True))
    g = ttnn.embedding(tables["globals"], dec.register_tokens.data, layout=ttnn.TILE_LAYOUT)
    g = ttnn.reshape(g, (1, 1, layout.num_globals, dec.dim))
    for number, block in enumerate(dec.transformer_blocks):
        _room(90 if number < 2 else 20)
        started = time.perf_counter()
        grid = tables[number % 2]
        if number:
            x = dec.exchange(x, layout, grid["exchange"], number % 2)
        x, g = dec.layer(block, x, g, grid)
        ref = torch.load(REF / f"layer{number:02d}.pt")
        got_g = ttnn.to_torch(ttnn.get_device_tensors(g)[0]).float().reshape(-1, dec.dim)[: ref["g"].shape[0]]
        entry = {
            "layer": number,
            "x": round(_pcc(read(x, number % 2), ref["x"]), 6),
            "g": round(_pcc(got_g, ref["g"]), 6),
            "seconds": round(time.perf_counter() - started, 2),
        }
        result["layers"].append(entry)
        logger.info(f"t924 pcc {entry}")
        (OUT / "pcc.partial.json").write_text(json.dumps(result))
    out = read(dec.proj_out(dec.norm_out(x)), (len(dec.transformer_blocks) - 1) % 2)
    video = unpatchify(out[None], num_frames=frames, height=height, width=width)[0, :, frame_keep(frames)]
    want = torch.load(REF / "pixels.pt").float()
    got = (video + 1) / 2  # the folded de-normalization leaves pixels in [-1, 1]
    result["pixels"] = round(_pcc(got, want), 6)
    mse = float((got.clamp(0, 1) - want.clamp(0, 1)).double().pow(2).mean())
    result["pixels_psnr_db"] = round(-10 * float(np.log10(mse + 1e-20)), 2)
    result["worst_x"] = min(result["layers"], key=lambda e: e["x"])
    result["worst_g"] = min(result["layers"], key=lambda e: e["g"])
    logger.info(f"t924 pcc pixels {result['pixels']} psnr {result['pixels_psnr_db']} dB, worst {result['worst_x']}")
    (OUT / "pcc.json").write_text(json.dumps(result, indent=1))


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_RING, indirect=["mesh_device", "device_params"])
def test_t924_sol(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    ccl = CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    todo = {
        "pcc": not (OUT / "pcc.json").exists(),
        "sol": [s for s in SEEDS if not (OUT / "sol" / f"c14_s{s}.npy").exists()],
        "today": [s for s in SEEDS if not (OUT / "today" / f"c14_s{s}.npy").exists()],
        "time": not (OUT / "done.time").exists(),
    }
    logger.info(f"t924 job {JOB}: to do {todo}")
    try:
        sol = today = None
        if todo["pcc"] or todo["sol"] or todo["time"]:
            started = time.perf_counter()
            sol = SolH3Vae(
                mesh_device=mesh_device,
                ccl_manager=ccl,
                pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
                readback_uint8=True,
            )
            sol.load_state(load_file(WEIGHTS))
            logger.info(f"t924 built and loaded Sol-H3-VAE in {time.perf_counter() - started:.1f} s")
            _record({"arm": "sol", "load_s": round(time.perf_counter() - started, 1)})
        if todo["pcc"]:
            _stage_pcc(sol, mesh_device)
        for seed in todo["sol"]:
            _room(200 if seed == SEEDS[0] else 60)  # the first whole clip also builds the tables and programs
            started = time.perf_counter()
            video = sol.decode(_latents(seed))
            logger.info(f"t924 sol seed {seed}: {tuple(video.shape)} {video.dtype} in {time.perf_counter() - started:.1f} s")
            _save(video[0].permute(1, 2, 3, 0).contiguous().numpy(), OUT / "sol" / f"c14_s{seed}.npy")
        if todo["today"] or todo["time"]:
            _room(200)
            started = time.perf_counter()
            weights_dir = weights_subdir("vae")
            assert weights_dir, "MINIMAX_H3_MODEL_PATH has no vae"
            today = MiniMaxH3Vae(
                MiniMaxH3VaeConfig.from_pretrained(weights_dir),
                task="t2va",
                mesh_device=mesh_device,
                ccl_manager=ccl,
                dtype=ttnn.bfloat16,
                device_stitch=True,
                pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
                waves_per_device=2,
            )
            today.load_state(_decode_stage_state(weights_dir))
            today.log_profile = True
            logger.info(f"t924 built today's VAE in {time.perf_counter() - started:.1f} s")
        for seed in todo["today"]:
            _room(90)
            latents = _latents(seed)
            today.reserve_decode_output(*latents.shape[2:])
            _save(np.asarray(today.decode(latents, output_type="yuv420")), OUT / "today" / f"c14_s{seed}.npy")
        if todo["time"]:
            _room(REPS * 2 * 12 + 60)
            latents = _latents(0)
            _timed("sol", sol, latents, "float")
            today.reserve_decode_output(*latents.shape[2:])
            _timed("today", today, latents, "yuv420")
            (OUT / "done.time").touch()
        (OUT / "done").touch()
    except OutOfTime:
        logger.info("t924 out of time: the next job goes on from what is saved")
