# t697 driver (FastH3 task #697, user #796 phase 1). Measurement only; copied into the tree's
# models/tt_dit/tests/models/minimax_h3/ for one job and removed after it.
#
# test_t697_eros: 10Eros H3 as sulphur serves it (ltx_server/worker.py open_mesh + build_h3_pipeline):
#   4x8 ring mesh, l1_small 32768, 640 MiB trace region, t2va, yuv420, dense denoise ladder,
#   243 frames 1344x768, 5-point grid. Each gen writes one JSON with wall time, per-stage times and the
#   device operation id at every pipeline event (the id is the streaming OPS CSV's GLOBAL CALL COUNT).
# test_t697_smoke: a few matmul+add ops on the same mesh, to try the streaming profiler's consumers.
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import ttnn
from models.tt_dit.pipelines.events import DenoiseStep, SectionEnd, SectionStart
from models.tt_dit.utils.test import create_fabric_router_config, ring_params

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T697_OUT", "/tmp/t697"))
SEEDS = [int(s) for s in os.environ.get("T697_SEEDS", "0,1,2").split(",") if s.strip()]
WARM = int(os.environ.get("T697_WARM", "1"))
END = float(os.environ.get("T697_END", "0"))  # epoch by which the job must have ended (0: no guard)
FRAMES, HEIGHT, WIDTH, STEPS = 243, 768, 1344, 5
EROS_PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)

# sulphur's open_mesh: ring_params (default fabric router config, 4352-byte packets) + these two.
_params = {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}
if os.environ.get("T697_ROUTER") == "8k":  # A/B arm: the tree's own H3 4x8 test row uses 8192-byte packets
    _params["fabric_router_config"] = create_fabric_router_config()
MESH = [pytest.param((4, 8), _params, id="4x8")]


def _opid():
    return int(ttnn._ttnn.get_device_operation_id())


def _digest(obj):
    h = hashlib.sha256()
    if isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu().numpy()
    h.update(np.ascontiguousarray(obj).tobytes())
    return h.hexdigest()


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py:785-812): a denoise bucket every 2048 rows."""
    ladder = getattr(pipeline, "bucket_ladder", None)
    sp = getattr(pipeline, "sp_factor", None)
    step = 2048
    if not ladder or not sp or step % (sp * 32):
        print(f"[t697] dense ladder skipped (ladder {ladder}, sp {sp})", flush=True)
        return
    top = min(131072, ladder[-1])
    extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t697] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


def _gen(pipeline, seed, tag):
    ev = []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), getattr(e, "step", None), time.perf_counter(), _opid()))

    op0, t0 = _opid(), time.perf_counter()
    out = pipeline(
        EROS_PROMPT,
        num_frames=FRAMES,
        height=HEIGHT,
        width=WIDTH,
        seed=seed,
        num_inference_steps=STEPS,
        on_event=on_event,
    )
    t1, op1 = time.perf_counter(), _opid()

    sections, open_, steps, last = {}, {}, [], None
    for kind, name, step, t, op in ev:
        if kind == SectionStart.__name__:
            open_[name] = (t, op)
            if name == "denoising":
                last = (t, op)
        elif kind == SectionEnd.__name__ and name in open_:
            ts, ops = open_.pop(name)
            sections[name] = {"s": round(t - ts, 4), "t0": round(ts - t0, 4), "op0": ops, "op1": op}
        elif kind == DenoiseStep.__name__ and last is not None:
            steps.append({"step": step, "s": round(t - last[0], 4), "op0": last[1], "op1": op})
            last = (t, op)
    wall = t1 - t0
    rec = {
        "tag": tag,
        "seed": seed,
        "wall_s": round(wall, 4),
        "op0": op0,
        "op1": op1,
        "sections": sections,
        "steps": steps,  # steps[0] includes the denoise preamble
        "other_s": round(wall - sum(v["s"] for v in sections.values()), 4),
        "video_sha256": _digest(out.video),
        "audio_sha256": _digest(out.audio),
        "video_shape": list(out.video.shape),
        "unix_end": time.time(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(
        f"[t697] gen {tag} seed {seed}: wall {wall:.2f}s | "
        + " ".join(f"{k} {v['s']:.2f}" for k, v in sections.items())
        + " | steps "
        + " ".join(f"{s['s']:.2f}" for s in steps)
        + f" | ops {op1 - op0}",
        flush=True,
    )
    return rec, out


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t697_eros(mesh_device):
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"
    submesh = mesh_device.create_submesh(ttnn.MeshShape(4, 8))
    t = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=submesh,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    _dense_ladder(pipeline)
    load_s = time.perf_counter() - t
    print(f"[t697] pipeline built in {load_s:.1f}s; op id {_opid()}", flush=True)

    done, last_wall, stopped = [], None, None
    plan = [(100 + i, f"warm{i}") for i in range(WARM)] + [(s, f"seed{s}") for s in SEEDS]
    try:
        for seed, tag in plan:
            need = 240 if last_wall is None else 1.5 * last_wall + 45
            if not _room(need):
                stopped = f"no room for {tag}: need {need:.0f}s, {END - time.time():.0f}s left"
                print(f"[t697] {stopped}", flush=True)
                break
            rec, out = _gen(pipeline, seed, tag)
            last_wall = rec["wall_s"]
            done.append(tag)
            if tag == "seed0" and os.environ.get("T697_MP4") == "1":
                try:  # an artifact for the eye, outside every timed region
                    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

                    export_video_audio_yuv(
                        out.video,
                        str(OUT / "seed0.mp4"),
                        fps=out.fps,
                        audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"[t697] mp4 export failed: {e!r}", flush=True)
            del out
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    (OUT / "summary.json").write_text(
        json.dumps({"load_s": round(load_s, 1), "done": done, "planned": [p[1] for p in plan], "stopped": stopped})
    )
    if stopped is None:
        (OUT / "complete").write_text("ok\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t697_smoke(mesh_device):
    OUT.mkdir(parents=True, exist_ok=True)
    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"
    submesh = mesh_device.create_submesh(ttnn.MeshShape(4, 8))
    torch.manual_seed(0)
    a = ttnn.from_torch(
        torch.randn(1, 1, 1024, 1024), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=submesh
    )
    marks = [("start", _opid(), time.perf_counter())]
    for i in range(5):
        b = ttnn.matmul(a, a)
        marks.append((f"matmul{i}", _opid(), time.perf_counter()))
        c = ttnn.add(b, a)
        marks.append((f"add{i}", _opid(), time.perf_counter()))
        ttnn.synchronize_device(submesh)
        marks.append((f"sync{i}", _opid(), time.perf_counter()))
    try:
        val = ttnn.to_torch(ttnn.get_device_tensors(c)[0]).float().abs().mean().item()
    except Exception as e:  # noqa: BLE001
        print(f"[t697] smoke readback failed: {e!r}", flush=True)
        val = float("nan")
    tag = os.environ.get("T697_SMOKE_TAG", "smoke")
    (OUT / f"marks_{tag}.json").write_text(json.dumps({"marks": marks, "mean_abs": val}))
    print(f"[t697] smoke {tag}: marks {[(m[0], m[1]) for m in marks]} mean_abs {val:.4f}", flush=True)
