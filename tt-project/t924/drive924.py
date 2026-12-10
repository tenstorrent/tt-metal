"""t924 device driver, lane version (copied into the staged tree for one lane job, removed after; never on the
code branch). Sol-H3-VAE's decoder on the 4x8 ring, in resumable stages named by T924_STAGES:

  pcc    a latent crop decoded layer by layer: PCC of the tokens and the globals after every layer against the
         official decoder's (ref924.py, reduced by reduce924.py to a fixed sample of tokens), and of the decoded
         pixels -> pcc.json (pcc.partial.json while it runs)
  sol    the 10 s latents of seeds 44 and 42 (the Flash arm's rows) decoded whole, pixel de-normalization
         folded, uint8 read-back: frames saved as sol/s<seed>.npy (243, 768, 1344, 3)
  time   both decoders in this one process on those latents: each decoder's first two decodes are left out,
         then blocks of 3 decodes alternate (today, sol) x 4: a line of results.jsonl each (wall, the decode's
         own profile, host load and memory). Today's decoder is built as the pipeline serves it.
A rerun skips a finished stage. No step starts unless its estimate fits before T924_DEADLINE.
"""

from __future__ import annotations

import faulthandler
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

from models.tt_dit.models.vae.minimax_h3.decoder_minimax_h3 import ATTENTION_HIFI4, unpatchify  # noqa: E402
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
from models.tt_dit.pipelines.minimax_h3.packing import unpatchify_video_tokens  # noqa: E402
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
ROWS = [Path(p) for p in os.environ["T924_ROWS"].split(":") if p]
WEIGHTS = os.environ["T924_SOL_WEIGHTS"]
DEADLINE = float(os.environ["T924_DEADLINE"])  # epoch: no step ends past it by its estimate
JOB = os.environ.get("T924_JOB", "")
STOP = os.environ.get("T924_STOP_FILE", "")
STAGES = [s for s in os.environ["T924_STAGES"].split(",") if s]
SEEDS = (44, 42)
PATCH = (1, 2, 2)
BLOCKS = 4
ORDER = (44, 42, 44)  # the decodes of one block


class OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("signal")  # a stop ends like Ctrl-C: the fixtures close the mesh


def _room(seconds):
    if STOP and os.path.exists(STOP):
        raise KeyboardInterrupt("stop file")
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


def _record(line):
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps({**line, "job": JOB}) + "\n")


def _clip(seed, config):
    """The Flash arm's final rows of one seed as the de-normalized latents both decoders take, with the clip's
    own record (tile overlap of today's decoder)."""
    for folder in ROWS:
        hits = sorted(folder.glob(f"*-ex4s-n243-f6-t-s{seed}.rows.npy"))
        if hits:
            break
    else:
        raise FileNotFoundError(f"no Flash rows of seed {seed} in {ROWS}")
    rows = torch.from_numpy(np.load(hits[-1])).float()
    record = json.loads(hits[-1].with_name(hits[-1].name[: -len(".rows.npy")] + ".json").read_text())
    frames, height, width, condition = record["decode_geometry"]
    channels = config.latent_channels
    assert rows.shape[1] == channels * 4 and (rows.shape[0] - condition) * 4 == frames * height * width, rows.shape
    latents = unpatchify_video_tokens(rows[condition:], frames, height, width, channels, PATCH)
    mean = torch.tensor(config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(config.latents_std).view(1, -1, 1, 1, 1)
    latents = (latents * std + mean).contiguous()
    assert tuple(latents.shape) == (1, channels, frames, height, width), latents.shape
    return latents, record, hits[-1].name


def _stage_pcc(vae, mesh_device):
    meta = json.loads((REF / "meta.json").read_text())
    frames, height, width = meta["crop"]
    latents = torch.load(LAT / "c14_s0.pt", map_location="cpu").float()[:, :, :frames, :height, :width]
    index = torch.load(REF / "idx.pt")  # the sample of tokens the reduced reference keeps
    dec = vae.decoder
    rows, cols = tuple(mesh_device.shape)
    layout = SolLayout(frames, height, width, mesh_rows=rows, mesh_cols=cols)
    count = frames * height * width
    result = {"crop": [frames, height, width], "tokens_compared": int(index.numel()), "job": JOB, "layers": []}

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
        want_g = ref["g"].float()
        got_g = ttnn.to_torch(ttnn.get_device_tensors(g)[0]).float().reshape(-1, dec.dim)[: want_g.shape[0]]
        entry = {
            "layer": number,
            "x": round(_pcc(read(x, number % 2)[index], ref["x"].float()), 6),
            "g": round(_pcc(got_g, want_g), 6),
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
    (OUT / "done.pcc").touch()


def _decode(arm, vae, latents, output_type, clip, block, rep, timed):
    time.sleep(0.5)
    state = fasth3_ab.host_state()
    _room(30)
    started = time.perf_counter()
    video = vae.decode(latents, output_type=output_type)
    wall = time.perf_counter() - started
    profile = {k: round(v, 4) for k, v in vae.last_decode_profile.items() if isinstance(v, (int, float))}
    line = {"arm": arm, "clip": clip, "block": block, "rep": rep, "timed": timed, "wall_s": round(wall, 4)}
    _record({**line, "out": [str(getattr(video, "dtype", "")), *getattr(video, "shape", ())], "profile": profile, **state})
    logger.info(f"t924 time {line} {profile}")


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH_4X8_RING, indirect=["mesh_device", "device_params"])
def test_t924(mesh_device):
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, _term)
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    OUT.mkdir(parents=True, exist_ok=True)
    weights_dir = weights_subdir("vae")
    assert weights_dir, "MINIMAX_H3_MODEL_PATH has no vae"
    config = MiniMaxH3VaeConfig.from_pretrained(weights_dir)
    ccl = CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    todo = [s for s in STAGES if not (OUT / f"done.{s}").exists()]
    logger.info(f"t924 job {JOB}: stages {STAGES}, to do {todo}")
    try:
        if todo:
            _room(150)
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
        if "pcc" in todo:
            _stage_pcc(sol, mesh_device)
        if "sol" in todo:
            for seed in SEEDS:
                if (OUT / "sol" / f"s{seed}.npy").exists():
                    continue
                _room(150 if seed == SEEDS[0] else 60)  # the first whole clip also builds the tables and programs
                latents, _, name = _clip(seed, config)
                started = time.perf_counter()
                video = sol.decode(latents)
                seconds = round(time.perf_counter() - started, 2)
                profile = {k: round(v, 4) for k, v in sol.last_decode_profile.items() if isinstance(v, (int, float))}
                logger.info(f"t924 sol seed {seed}: {tuple(video.shape)} {video.dtype} in {seconds} s {profile}")
                _record({"arm": "sol", "stage": "sol", "seed": seed, "rows": name, "wall_s": seconds,
                         "out": [str(video.dtype), *video.shape], "profile": profile})
                _save(video[0].permute(1, 2, 3, 0).contiguous().numpy(), OUT / "sol" / f"s{seed}.npy")
            (OUT / "done.sol").touch()
        if "time" in todo:
            _room(200)
            clips = {seed: _clip(seed, config) for seed in SEEDS}
            overlap = clips[SEEDS[0]][1].get("decode_tile_overlap")
            started = time.perf_counter()
            today = MiniMaxH3Vae(  # the pipeline's own build of the decoder for yuv420 serving
                config,
                task="t2va",
                mesh_device=mesh_device,
                ccl_manager=ccl,
                dtype=ttnn.float32,
                device_stitch=True,
                pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
                pixel_norm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
                readback_uint8=False,
                waves_per_device=2,
                assemble_beside_decode=True,
                decoder_matmul_fidelity=ATTENTION_HIFI4,
            )
            today.load_state(_decode_stage_state(weights_dir))
            today.log_profile = True
            today.set_decode_tile_overlap(overlap)
            today.reserve_decode_output(*clips[SEEDS[0]][0].shape[2:])
            logger.info(f"t924 built today's VAE in {time.perf_counter() - started:.1f} s, tile overlap {overlap}")
            run = f"{JOB}-{int(time.time())}"  # a rerun's lines are told apart: the table takes the last run
            _record({"arm": "today", "load_s": round(time.perf_counter() - started, 1), "run": run, "overlap": overlap})
            arms = (("today", today, "yuv420"), ("sol", sol, "float"))
            for arm, vae, output_type in arms:  # each decoder's first two decodes: programs, tables, buffers
                for rep, seed in enumerate(SEEDS):
                    _room(150 if rep == 0 else 40)
                    _decode(arm, vae, clips[seed][0], output_type, f"s{seed}", -1, rep, False)
            for block in range(BLOCKS):
                for arm, vae, output_type in arms:
                    for rep, seed in enumerate(ORDER):
                        _decode(arm, vae, clips[seed][0], output_type, f"s{seed}", block, rep, True)
            _record({"run": run, "time_done": True})
            (OUT / "done.time").touch()
        if all((OUT / f"done.{s}").exists() for s in STAGES):
            (OUT / "done").touch()
    except OutOfTime:
        logger.info("t924 out of time: the next job goes on from what is saved")
