# Task 1916, step 3d: what the 32-row prepare of a job's AdaLN table costs a steady clip.
#
# One process, the capture-first set-up (audio decode traces before the first forward), LightX2V. Two arms that
# alternate inside the process, switched on the block class before each clip:
#   N  the tree's prepare_modulation (a tile row a call, the landing change)
#   O  the body it replaces (the whole 256-row table in one call)
# Clips: N, O, N untimed (the process's first clip and each arm's first), then timed pairs in ABBA order, then
# "sync" clips whose prepare call sits between two device synchronizes (the prepare's own device seconds; their
# wall is not a timing row). With the set-up `tabfirst` (resident tables before the traces) there is one arm, T.
import glob
import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn
from loguru import logger
from PIL import Image

from models.tt_dit.models.transformers.minimax_h3.transformer_block_minimax_h3 import MiniMaxH3TransformerBlock
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1908_ROOT"])
IN = Path(os.environ["T1908_IN"])
LORA = os.environ["T1908_LORA"]
ARM = os.environ["T1908_ARM"]
SETUP = os.environ.get("T1908_SETUP", "first")
REQ = os.environ.get("T1908_REQ", "fl")
DEADLINE = float(os.environ.get("T1916_DEADLINE") or time.time() + 400)
PAIRS = int(os.environ.get("T1916_PAIRS") or 4)
QSH = os.environ.get("QUIET_SH")
# the same clip with the DiT weights sharded (what dynamic-length ref2va runs): each projection call gathers its weight
FSDP = os.environ.get("T1916_FSDP") == "1"
FRAMES, H, W = 243, 768, 1344
STEPS = 5

NEW = MiniMaxH3TransformerBlock.prepare_modulation


def OLD(self, temb_steps):
    self.release_modulation()
    projected = self._compute_adaln_projection(temb_steps)
    self._precomputed_adaln_projections = ttnn.reshape(projected, (projected.shape[2], projected.shape[3]))


def _append(row):
    row = {"arm_job": ARM, "setup": SETUP, "req": REQ, "t": round(time.time(), 1), **row}
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1908 ROW " + json.dumps(row)[:900])


def _aiclk():
    v = []
    for f in glob.glob("/sys/class/tenstorrent/*/tt_aiclk"):
        try:
            v.append(int(open(f).read().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return [min(v), max(v), len(v)] if v else None


def _host():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {
        "load1": round(os.getloadavg()[0], 1),
        "aiclk": _aiclk(),
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


def _quiet(*args):
    if not QSH:
        return None
    try:
        return subprocess.Popen(["bash", QSH, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


def _wait(p, seconds):
    if p is not None:
        try:
            p.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            pass


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


class WarmStop(BaseException):
    """The arm's own time limit (T1908_SELFSTOP, an epoch second). The tracer ends and releases an open capture on it."""


T_START = time.time()


def _arm_self_stop():
    at = float(os.environ.get("T1908_SELFSTOP") or 0)
    if not at:
        return

    def _raise(*_):
        raise WarmStop

    signal.signal(signal.SIGALRM, _raise)
    signal.alarm(max(1, int(at - time.time())))


def _run(mesh_device):
    t0 = time.perf_counter()
    pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
        lora_path=LORA,
        lora_strength=1.0,
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        dit_fsdp=FSDP,
    )
    transformer = pipeline._prepare_transformer()
    st = {"sync": False, "prep": []}
    prepare = transformer.prepare_modulation

    def timed_prepare(*a, **k):
        if st["sync"]:
            ttnn.synchronize_device(mesh_device)
        t = time.perf_counter()
        out = prepare(*a, **k)
        if st["sync"]:
            ttnn.synchronize_device(mesh_device)
        st["prep"].append(round(time.perf_counter() - t, 4))
        return out

    transformer.prepare_modulation = timed_prepare
    _append(
        {
            "kind": "pipeline",
            "trace_audio": pipeline.trace_audio,
            "trace_denoise": pipeline.trace_denoise,
            "adaln_precompute": getattr(pipeline, "_adaln_precompute", None),
            "adaln_curve": getattr(transformer, "adaln_curve", None),
            "load_s": round(time.perf_counter() - t0, 1),
            "quiet": bool(QSH),
            "dit_fsdp": bool(getattr(pipeline, "dit_fsdp", None)),
        }
    )
    gate = _quiet("gate")
    if SETUP == "tabfirst":
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

        capacity = pm.adaln_capacity_rows()
        transformer.allocate_adaln_tables(capacity)
        pipeline._adaln_plan = pm.AdalnRowPlan(capacity, pipeline.adaln_slot_roles)
        pipeline._adaln_plan_owner = transformer
        _append({"kind": "tabfirst", "capacity": int(capacity)})
    if SETUP in ("first", "tabfirst") and pipeline.trace_audio:
        trace_audio = pipeline.trace_audio
        pipeline._warming_audio_trace = True
        pipeline.trace_audio = False
        try:
            pipeline._warm_audio_decode()
            pipeline._capture_audio(True)
        finally:
            pipeline.trace_audio = trace_audio
            pipeline._warming_audio_trace = False
        _append({"kind": "traces", "at_s": round(time.perf_counter() - t0, 1)})
    prompt = (IN / "prompt.txt").read_text().strip()
    kwargs = {}
    if REQ == "fl":
        kwargs = {
            "image": Image.open(IN / "first.jpg").convert("RGB"),
            "last_image": Image.open(IN / "last.jpg").convert("RGB"),
        }

    # units run whole or not at all, so each arm keeps as many timed clips as the other
    if os.environ.get("T1908_ARM") in ("tip", "tab"):
        # task 1925: each arm is a tree of its own, so its process runs one plain plan
        units = [[("T", "first")], [("T", "drop")]] + [[("T", "timed")]] * PAIRS
    else:
        pairs = [[("N", "timed"), ("O", "timed")], [("O", "timed"), ("N", "timed")]]
        units = [[("N", "first")], [("O", "drop")], [("N", "drop")]]
        units += [pairs[i % 2] for i in range(min(PAIRS, 3))]
        units += [[("N", "sync")], [("O", "sync")]]
        units += [pairs[i % 2] for i in range(3, PAIRS)]
        units += [[("O", "sync")], [("N", "sync")]]

    need, gated, n = 60.0, False, 0
    todo = []
    while units or todo:
        if not todo:
            unit = units.pop(0)
            if (ROOT / "stop").exists() or time.time() + need * len(unit) > DEADLINE:
                _append({"kind": "plan_cut", "done": n, "left_s": round(DEADLINE - time.time(), 1)})
                break
            todo = list(unit)
        arm, role = todo.pop(0)
        MiniMaxH3TransformerBlock.prepare_modulation = OLD if arm == "O" else NEW
        st["sync"], st["prep"] = role == "sync", []
        ev = {"sec": {}, "open": {}, "steps": [], "t1": 0.0}

        def on_event(e, ev=ev):
            now, kind = time.perf_counter(), type(e).__name__
            if kind == "SectionStart":
                ev["open"][e.name] = now
            elif kind == "SectionEnd":
                ev["sec"][e.name] = ev["sec"].get(e.name, 0.0) + now - ev["open"].pop(e.name, now)
            elif kind == "DenoiseStep":
                ev["steps"].append(now - ev["t1"])

        if role == "timed":
            if not gated:
                _wait(gate, 45)
                gated = True
            _wait(_quiet("mark", "start"), 20)
        host = _host()
        ev["t1"] = t1 = time.perf_counter()
        result = pipeline(
            prompt,
            seed=42,
            on_event=on_event,
            num_inference_steps=STEPS,
            num_frames=FRAMES,
            height=H,
            width=W,
            **kwargs,
        )
        wall = time.perf_counter() - t1
        load_end = round(os.getloadavg()[0], 1)
        if role == "timed":
            _wait(_quiet("mark", "end"), 20)
        frames = np.asarray(result.video)
        sound = np.asarray(result.audio.float().cpu() if torch.is_tensor(result.audio) else result.audio)
        try:
            seq = pipeline.last_seq_len
            seq = [int(seq.logical), int(seq.padded)]
        except Exception as exc:  # noqa: BLE001
            seq = repr(exc)[:80]
        _append(
            {
                "kind": "clip",
                "n": n,
                "arm": arm,
                "role": role,
                "wall_s": round(wall, 3),
                "gap_s": round(wall - 8.0, 3),
                "sections_s": {k: round(v, 3) for k, v in ev["sec"].items()},
                "step_end_s": [round(v, 3) for v in ev["steps"]],
                "prep_s": list(st["prep"]),
                "sha": _sha(frames),
                "sound_sha": _sha(sound),
                "seq": seq,
                "frames": list(frames.shape),
                **host,
                "load_end": load_end,
            }
        )
        del result, frames, sound
        need = wall * 1.25 + 8.0 if n else 30.0
        n += 1
    MiniMaxH3TransformerBlock.prepare_modulation = NEW
    (ROOT / f"done-{ARM}").touch()


_MESHES = GALAXY_MESHES[:1]
if os.environ.get("T1908_MESH") == "serving":
    # The serving worker's device parameters as the spec names them: ring, the fabric's default 4352 B payload,
    # l1_small_size 32768, a 640 MiB trace region (the tree's row: 8192 B, 65536).
    from models.tt_dit.utils.test import ring_params

    _MESHES = [
        pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
    ]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1925(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _arm_self_stop()
    try:
        try:
            _run(mesh_device)
        finally:
            signal.alarm(0)
    except WarmStop:
        _append({"kind": "warm_stop", "after_s": round(time.time() - T_START, 1)})
        logger.warning(f"T1908 ROW warm_stop after {time.time() - T_START:.0f} s")
        (ROOT / f"warmstop-{ARM}").touch()
        (ROOT / f"done-{ARM}").touch()
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1908 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / f"failed-{ARM}").touch()
        raise
