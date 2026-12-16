# Task 1995 box driver: the decode of ErosMax two-pass 10 s 1344x768 clips, host part against device part.
# One process: load the pipeline (drive1971's setup), render the clips of the cells below once to capture the latents the
# VAE decodes (vae.decode's input, a CPU tensor), then run decode-only blocks on them: vae.decode(z, "yuv420") as the
# pipeline calls it, with the buckets of vae.last_decode_profile plus a driver-side split of the YUV finish pool's work
# (the callable's whole run, the chip wait in it = ttnn.event_synchronize, the host scatter = the rest).
# Blocks (T1995_BLOCKS, default "u,p,u"): u = vae.profile off (as served), p = vae.profile on (synchronized: device time
# is the chip's, readback_join is then host work; wall(p) - wall(u) is the profiler's own overhead bucket).
# T1995_CUT: "" (the tree's default), "0" or "1" sets H3_VAE_HOST_CUT per block when the tree reads such a key; the
# byte check compares each decode's sha256 across blocks.
# Rows: rows.jsonl (row: load | capture | decode | summary | done | failed).
import hashlib
import json
import os
import signal
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import drive1971 as d  # noqa: E402  (reads T1971_* env; the cells and recipes are its)
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402
from loguru import logger  # noqa: E402
from PIL import Image  # noqa: E402

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.test import ring_params  # noqa: E402

ROOT = d.ROOT
IN = d.IN
SEED = int(os.environ.get("T1995_SEED") or 44)
CELLS = [c for c in (os.environ.get("T1995_CELLS") or "es10,fl10").split(",") if c]
BLOCKS = [b for b in (os.environ.get("T1995_BLOCKS") or "u,p,u").split(",") if b]
REPS = int(os.environ.get("T1995_REPS") or 3)  # timed decodes a block, after WARM untimed ones in the first block
WARM = int(os.environ.get("T1995_WARM") or 2)
CUT_KEY = os.environ.get("T1995_CUT_KEY", "")  # an env key the tree's cut reads per decode (empty: none)
CUT_ARMS = [a for a in (os.environ.get("T1995_CUT_ARMS") or "").split(",")]  # e.g. "0,1": block pairs per arm
CELL_DEFS = {
    "es10": d._cell("es10", 10, "e31", "fl", "0", pair=False, export=False),  # the stream 3 + 1 clip
    "fl10": d._cell("fl10", 10, "l83", "fl", "1", pair=False, export=False),  # the web default 8 + 3 clip
}
TAG = d.TAG

_FIN_LOCK = threading.Lock()
_FIN: list[dict] = []
_REAL_EVENT_SYNC = ttnn.event_synchronize
_TLS = threading.local()


def _event_sync(*a, **k):
    t = time.perf_counter()
    try:
        return _REAL_EVENT_SYNC(*a, **k)
    finally:
        if getattr(_TLS, "fin", None) is not None:
            _TLS.fin["wait"] += time.perf_counter() - t


ttnn.event_synchronize = _event_sync


class _TimedPool(ThreadPoolExecutor):
    """The VAE's one-worker YUV finish pool, each callable timed: whole run, chip wait inside it, queue wait."""

    def submit(self, fn, *a, **k):
        queued = time.perf_counter()

        def run():
            rec = {"wait": 0.0, "queued": queued, "start": time.perf_counter()}
            _TLS.fin = rec
            try:
                return fn(*a, **k)
            finally:
                rec["end"] = time.perf_counter()
                _TLS.fin = None
                with _FIN_LOCK:
                    _FIN.append(rec)

        return super().submit(run)


def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": TAG, **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1995 ROW " + json.dumps(row)[:1500])
    return row


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _fin_summary(t0, t1):
    with _FIN_LOCK:
        recs = [r for r in _FIN if r["start"] >= t0 - 1e-3]
        _FIN.clear()
    if not recs:
        return {"fin_n": 0}
    tot = sum(r["end"] - r["start"] for r in recs)
    wait = sum(r["wait"] for r in recs)
    return {
        "fin_n": len(recs),
        "fin_total_s": round(tot, 4),
        "fin_chip_wait_s": round(wait, 4),
        "fin_scatter_s": round(tot - wait, 4),  # host work in the callable: shard pull-out + planar concat
        "fin_each_ms": [round((r["end"] - r["start"]) * 1000) for r in recs],
        "fin_wait_each_ms": [round(r["wait"] * 1000) for r in recs],
        "fin_last_end_to_decode_end_ms": round((t1 - max(r["end"] for r in recs)) * 1000, 1),
        "fin_first_start_s": round(min(r["start"] for r in recs) - t0, 4),
    }


def _decode(vae, z, label, cell, block, i, timed, cut):
    t0 = time.perf_counter()
    before = d._host()
    out = vae.decode(z, output_type="yuv420", on_frames=None)
    t1 = time.perf_counter()
    prof = vae.last_decode_profile
    frames = np.asarray(out)
    keep = {
        k: round(float(v), 4)
        for k, v in prof.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("shape",)
    }
    row = {
        "row": "decode",
        "cell": cell,
        "block": block,
        "profile": bool(vae.profile),
        "cut": cut,
        "i": i,
        "timed": timed,
        "wall_s": round(t1 - t0, 4),
        "buckets": keep,
        "readback_each_ms": [round(x * 1000) for x in prof.get("readback_each", [])],
        "device_each_ms": [round(x * 1000) for x in prof.get("device_each", [])],
        "shape": list(frames.shape),
        "sha": _sha(frames),
        "before": before,
        **_fin_summary(t0, t1),
        **d._host(),
    }
    del out, frames
    return _append(row)


def _env_cut(cut):
    if CUT_KEY:
        if cut in (None, ""):
            os.environ.pop(CUT_KEY, None)
        else:
            os.environ[CUT_KEY] = cut


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    lat_files = {c: ROOT.parent / f"lat-{c}-s{SEED}.pt" for c in CELLS}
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
    vae._yuv_pool = _TimedPool(max_workers=1, thread_name_prefix="h3_yuv_finish")
    _append(
        {
            "row": "load",
            "cells": CELLS,
            "blocks": BLOCKS,
            "cut_arms": CUT_ARMS,
            "load_s": round(time.perf_counter() - t0, 2),
            "host": socket.gethostname(),
            "profile_default": bool(vae.profile),
            "assemble_beside": bool(vae.assemble_beside_decode),
            "tile_overlap_env": os.environ.get("H3_VAE_TILE_OVERLAP"),
            **d._host(),
        }
    )
    prompt = (IN / "prompt.txt").read_text().strip() + d.TAIL
    picture = Image.open(IN / "home.png").convert("RGB")
    latents = {}
    box = {}
    real_decode = vae.decode

    def grab(z, **kw):
        box["z"] = z.detach().clone()
        return real_decode(z, **kw)

    for cell_name in CELLS:
        f = lat_files[cell_name]
        if f.exists():
            latents[cell_name] = torch.load(f)
            _append({"row": "capture", "cell": cell_name, "from": str(f), "shape": list(latents[cell_name].shape)})
            continue
        if d._left() < 120:
            _append({"row": "cut", "why": f"no time to render {cell_name}", "left_s": round(d._left())})
            break
        cell = CELL_DEFS[cell_name]
        clip = {"side": "off", "arm": "cap", "kind": "warm", "seed": SEED, "round": 1, "shift": 0}
        d._forget(pipeline)
        vae.decode = grab
        try:
            frames, audio, result, row = d._clip(pipeline, prompt, d._pictures(picture, 0), cell, clip)
        finally:
            vae.decode = real_decode
        z = box.pop("z")
        torch.save(z, f)
        latents[cell_name] = z
        _append(
            {
                "row": "capture",
                "cell": cell_name,
                "wall_s": row["wall_s"],
                "sections_s": row["sections_s"],
                "latent_shape": list(z.shape),
                "clip_sha": row["sha"],
                "clip_sha_vs_decode": _sha(frames),
            }
        )
        del frames, audio, result
    d._side("off")
    for key in d.REQUEST_KEYS:
        os.environ.pop(key, None)
    n_done = 0
    for cell_name, z in latents.items():
        vae.decode(z, output_type="yuv420", on_frames=None)  # warm: the decode shape's programs and the host buffers
        for w in range(WARM):
            if d._left() < 40:
                break
            vae.profile = False
            _decode(vae, z, "warm", cell_name, "warm", w, False, None)
        arms = CUT_ARMS if CUT_KEY and any(CUT_ARMS) else [None]
        for bi, b in enumerate(BLOCKS):
            for arm in arms:
                _env_cut(arm)
                vae.profile = b.startswith("p")
                for i in range(REPS):
                    if d._left() < 12:
                        _append({"row": "cut", "why": "out of time", "cell": cell_name, "block": f"{b}{bi}", "i": i})
                        return
                    _decode(vae, z, "timed", cell_name, f"{b}{bi}", i, True, arm)
                    n_done += 1
        vae.profile = False
        _env_cut(None)
    (ROOT / "done").touch()
    _append({"row": "done", "decodes": n_done, "total_s": round(time.perf_counter() - t0, 2), **d._host()})


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1995(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception:
        _append({"row": "failed", "error": traceback.format_exc()[-1500:]})
        logger.error("T1995 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
    finally:
        vae = None  # noqa: F841
