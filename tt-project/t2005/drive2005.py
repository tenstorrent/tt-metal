# Task 2005 box driver: one device-op profile of the H3 VAE decode of ErosMax two-pass 10 s 1344x768 clips (task 1995's
# cells es10 = stream 3 + 1, fl10 = web 8 + 3; the saved latents lat-<cell>-s44.pt, no re-render).
# Reuses drive1971's setup (as drive1995.py does). tt-metal's streaming profiler (TT_METAL_STREAMING_PROFILER=1, set by the
# run script) writes the ops CSV at mesh close, with no op names. Names: prof1637.install() (hooks on Module and ttnn
# operation calls, before the pipeline is built) and range records of the decode's small-op groups:
#   read_canvas = MiniMaxH3Vae._read_canvas_yuv (mesh_partition, clamp, typecast, to_layout)
#   unpatchify = MiniMaxH3Vae._unpatchify, stitch_column / stitch_row = StripTileStitcher.column / .row.
# Each decode is bracketed by device op ids (decs). Per cell: T2005_WARM untimed decodes, then T2005_REPS decodes; vae.profile
# stays off (the decode as served). prof.<job>.json (names, ranges, decs) is written after each cell. rows.jsonl as 1995.
import hashlib
import importlib.util
import json
import os
import signal
import socket
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import drive1971 as d  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from loguru import logger  # noqa: E402
from PIL import Image  # noqa: E402

_ps = importlib.util.spec_from_file_location("prof1637", os.environ["T2005_PROF"])
P = importlib.util.module_from_spec(_ps)
_ps.loader.exec_module(P)
P.install()

from models.tt_dit.models.vae.minimax_h3 import stitch_device_minimax_h3 as _stitch  # noqa: E402
from models.tt_dit.models.vae.minimax_h3 import vae_minimax_h3 as _vae  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.test import ring_params  # noqa: E402

ROOT = d.ROOT
IN = d.IN
SEED = int(os.environ.get("T2005_SEED") or 44)
CELLS = [c for c in (os.environ.get("T2005_CELLS") or "es10,fl10").split(",") if c]
REPS = int(os.environ.get("T2005_REPS") or 1)
WARM = int(os.environ.get("T2005_WARM") or 1)
JOB = os.environ.get("T1971_JOB", "x")
RANGES = []  # [group, op id before, op id after]
DECS = []  # one per decode: cell, i, timed, op ids, wall


def _range(cls, attr, name):
    f = getattr(cls, attr)

    def w(*a, **k):
        i0 = P._opid()
        try:
            return f(*a, **k)
        finally:
            RANGES.append([name, i0, P._opid()])

    setattr(cls, attr, w)


_range(_vae.MiniMaxH3Vae, "_read_canvas_yuv", "read_canvas")
_range(_vae.MiniMaxH3Vae, "_unpatchify", "unpatchify")
_range(_stitch.StripTileStitcher, "column", "stitch_column")
_range(_stitch.StripTileStitcher, "row", "stitch_row")


def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": d.TAG, **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T2005 ROW " + json.dumps(row)[:1200])
    return row


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _dump(extra=None):
    return P.dump(ROOT / f"prof.{JOB}.json", ranges=RANGES, decs=DECS, **(extra or {}))


def _decode(vae, z, cell, i, timed):
    o0 = P._opid()
    t0 = time.perf_counter()
    out = vae.decode(z, output_type="yuv420", on_frames=None)
    t1 = time.perf_counter()
    o1 = P._opid()
    frames = np.asarray(out)
    DECS.append({"cell": cell, "i": i, "timed": timed, "op0": o0, "op1": o1, "wall_s": round(t1 - t0, 4)})
    row = {
        "row": "decode",
        "cell": cell,
        "i": i,
        "timed": timed,
        "wall_s": round(t1 - t0, 4),
        "ops": o1 - o0,
        "op0": o0,
        "op1": o1,
        "shape": list(frames.shape),
        "sha": _sha(frames),
        **d._host(),
    }
    del out, frames
    return _append(row)


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    pipeline._prepare_transformer()
    d._serve_ladder(pipeline)
    vae = pipeline._vae
    vae.profile = False
    _append(
        {
            "row": "load",
            "cells": CELLS,
            "load_s": round(time.perf_counter() - t0, 2),
            "host": socket.gethostname(),
            "prime": os.environ.get("T2005_PRIME") == "1",
            "opid_after_load": P._opid(),
            "tile_overlap_env": os.environ.get("H3_VAE_TILE_OVERLAP"),
            **d._host(),
        }
    )
    d._side("off")
    for key in d.REQUEST_KEYS:
        os.environ.pop(key, None)
    for cell in CELLS:
        z = torch.load(ROOT.parent / f"lat-{cell}-s{SEED}.pt")
        for w in range(WARM):
            if d._left() < 40:
                _append({"row": "cut", "why": "out of time", "cell": cell})
                return
            _decode(vae, z, cell, w, False)
        for i in range(REPS):
            if d._left() < 25:
                _append({"row": "cut", "why": "out of time", "cell": cell})
                return
            _decode(vae, z, cell, WARM + i, True)
        _dump({"cell": cell})
    (ROOT / "done").touch()
    _append(
        {
            "row": "done",
            "n_dump": _dump({"final": True}),
            "decodes": len(DECS),
            "total_s": round(time.perf_counter() - t0, 2),
            **d._host(),
        }
    )


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2005(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception:
        _append({"row": "failed", "error": traceback.format_exc()[-1500:]})
        logger.error("T2005 FAILED\n" + traceback.format_exc()[-3000:])
        try:
            _dump({"failed": True})
        except Exception:  # noqa: BLE001
            pass
        (ROOT / "failed").touch()
        raise
