# T1952_BUILD_DRIVER
# Task 1946, yyz2-c21u08 fallback kit: the leaf build for the voice (ref2va) process of drive1946.py. Loads the
# ErosMax (v1t) transformer once with the resumable leaf writer of task 1588 (copied unchanged from
# tt-project/t1936/box/drive_flash1936.py) and ends. A leaf that is missing is converted and written tensor by tensor into
# <leaf>.t1588-staging; the write stops 10 s before T1952_DEADLINE (KeyboardInterrupt from the writer, caught here, the
# fixture then closes the chips) and the next job goes on. Markers in T1952_ROOT: built | stopped | failed.
import json
import os
import signal
import threading
import time
import traceback
from pathlib import Path

import pytest
import ttnn  # noqa: F401
from loguru import logger

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.test import ring_params

ROOT = Path(os.environ["T1952_ROOT"])
DEADLINE = float(os.environ["T1952_DEADLINE"])
JOB = os.environ.get("T1952_JOB", "")
STOP_FILE = Path(os.environ.get("T1952_STOP_FILE") or (ROOT / "stop"))


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _stop_now(*_):
    # a stop only collapses the deadline: the writer ends after the tensor it is writing, never in a kill
    global DEADLINE
    DEADLINE = 0.0


def _watch_stop_file():
    while True:
        if STOP_FILE.exists():
            _stop_now()
        time.sleep(0.5)


for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(_s, _stop_now)
threading.Thread(target=_watch_stop_file, name="t1952-stop-file", daemon=True).start()

# --- task 1588 (task 1467's resumable leaf writer; the only change against tt-project/t1526/drive_flash1526.py, with the `not BUILD` below) -------------
# T1588_BUILD=1, for a box whose weight cache is empty: a leaf that is missing is converted and written here instead of
# refused. The writer is task 1452's (drive1452.py): each tensor goes to <leaf>.t1588-staging by a rename, a tensor
# already there is kept, and the write stops before the job's deadline, so the job ends by itself; the next job
# converts the weights again and goes on. The manifest and the leaf's rename are the tree's.
BUILD = os.environ.get("T1588_BUILD") == "1"
_PUBLISH_TREE = cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    import shutil

    if _save_overridden(tt_model):
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("T1588 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {
            "kind": "leaf built",
            "leaf": str(cache_dir),
            "writer": "tree",
            "seconds": round(time.time() - t0, 1),
            "job": JOB,
        }
        _append("setup.jsonl", rec)
        logger.info(f"T1588 {rec}")
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1588-staging"
    part = staging / "_part"
    part.mkdir(parents=True, exist_ok=True)
    params = list(c._walk_parameters(tt_model))
    t0, wrote, had, size = time.time(), 0, 0, 0
    for name, p in params:
        f = staging / f"{name}.tensorbin"
        if f.exists():
            had += 1
            continue
        if time.time() + 10 > DEADLINE:
            rec = {
                "kind": "build stopped",
                "leaf": str(cache_dir),
                "tensors": len(params),
                "had": had,
                "wrote": wrote,
                "gb": round(size / 1e9, 2),
                "seconds": round(time.time() - t0, 1),
                "job": JOB,
            }
            _append("setup.jsonl", rec)
            logger.info(f"T1588 {rec}")
            raise KeyboardInterrupt(
                f"T1588 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on"
            )
        tmp = part / f"{name}.tensorbin"
        tmp.unlink(missing_ok=True)
        p.save(tmp)
        size += tmp.stat().st_size
        os.rename(tmp, f)
        wrote += 1
    shutil.rmtree(part)
    manifest = {"format": c.CACHE_FORMAT}
    if key is not None:
        parameters = c._structure(tt_model)
        for name, spec in parameters.items():
            spec["bytes"] = (staging / f"{name}.tensorbin").stat().st_size
        manifest |= {"content_key": key, "parameters": parameters}
    (staging / c.CACHE_DICT_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    try:
        os.rename(staging, cache_dir)
    except OSError:  # an incomplete leaf sits there (load_model found it unusable): swap, as the tree does
        with c._leaf_lock(cache_dir):
            c._swap_into_place(staging, cache_dir)
        shutil.rmtree(staging, ignore_errors=True)
    rec = {
        "kind": "leaf built",
        "leaf": str(cache_dir),
        "tensors": len(params),
        "had": had,
        "wrote": wrote,
        "gb": round(size / 1e9, 2),
        "seconds": round(time.time() - t0, 1),
        "job": JOB,
    }
    _append("setup.jsonl", rec)
    logger.info(f"T1588 {rec}")


if BUILD:
    assert callable(_PUBLISH_TREE) and cache.load_model.__module__ == cache.__name__
    cache._publish_cache = _publish_resumable
# --- end of task 1588's change ---------------------------------------------------------------------------------------


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae"),
        task="ref2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    t1 = time.perf_counter()
    pipeline._prepare_transformer()
    _append(
        "setup.jsonl",
        {"kind": "loaded", "create_s": round(t1 - t0, 1), "transformer_s": round(time.perf_counter() - t1, 1)},
    )
    (ROOT / "built").write_text(json.dumps({"job": JOB, "total_s": round(time.perf_counter() - t0, 1)}) + "\n")
    (ROOT / "stopped").unlink(missing_ok=True)


_MESHES = [
    pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1952b(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    try:
        _run(mesh_device)
    except (
        KeyboardInterrupt
    ) as exc:  # the writer's own stop (or a signal that got through): a clean end, the fixture closes the chips
        (ROOT / "stopped").write_text(f"KeyboardInterrupt: {str(exc)[:300]}\n")
        logger.warning(f"T1952 build stopped: {exc}")
    except Exception as exc:  # noqa: BLE001
        _append("setup.jsonl", {"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1952 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / "failed").touch()
        raise
