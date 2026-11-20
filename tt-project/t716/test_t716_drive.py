# t716 driver (FastH3 task #716, user #796): 10Eros H3 as sulphur serves it, one job that alternates
# the control call (type(pipeline).__call__.__wrapped__: no thread cap) with the fix (the decorated
# call: torch capped at 8 threads) on the same (shape, seed) pairs. Shapes A and B alternate, so every
# request rebuilds the denoise preamble. Copied into the tree's models/tt_dit/tests/models/minimax_h3/
# for one job and removed after it (adapted from tt-project/t701/test_t701_drive.py).
#
# Each gen writes one JSON: wall time, per-stage times, sha256 of the video and audio, the preamble's
# sub-step times, and around the preamble /proc/loadavg, the /proc/stat cpu line and each thread's
# schedstat. The stamps are wrappers installed here, not in the tree.
import hashlib
import inspect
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
from models.tt_dit.utils.test import ring_params

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T716_OUT", "/tmp/t716"))
END = float(os.environ.get("T716_END", "0"))  # epoch by which the job must have ended (0: no guard)
HEIGHT, WIDTH, STEPS = 768, 1344, 5
EROS_PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
# A: the served request. B: same canvas and rung, a longer prompt (another layout).
SHAPES = {
    "A": (EROS_PROMPT, 243),
    "B": (EROS_PROMPT + ", snowflakes drifting through the air", 243),
}
# tag:shape:seed:mode, mode c = control (no cap), f = fix (cap), w = warm-up (control, not scored)
PLAN = [(t, sh, int(seed), m) for t, sh, seed, m in (p.split(":") for p in os.environ["T716_PLAN"].split(","))]

# sulphur's open_mesh: ring_params (default fabric router config, 4352-byte packets) + these two.
_params = {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}
MESH = [pytest.param((4, 8), _params, id="4x8")]

# Preamble stamps: on from `_denoise`'s entry to its first `_adaln_segment` call (the line after the
# pipeline's own `t_preamble` stamp). Times are inclusive: `_device_metadata` contains the two rope
# builders and `_row_indices`, `_assembly_indices`, `_output_indices` contain their uploads.
S = {"on": False, "t0": 0.0, "pre": None, "t": {}, "n": {}, "snap0": None, "snap1": None}


def _snap():
    """Host state at one instant: load, the machine's cpu jiffies, every thread's schedstat, torch's count."""
    threads = {}
    for tid in os.listdir("/proc/self/task"):
        try:
            run, wait, slices = Path(f"/proc/self/task/{tid}/schedstat").read_text().split()
        except (OSError, ValueError):  # the thread ended while we listed
            continue
        threads[tid] = (int(run), int(wait), int(slices))
    return {
        "loadavg": Path("/proc/loadavg").read_text().strip(),
        "stat_cpu": Path("/proc/stat").read_text().split("\n", 1)[0],
        "threads": threads,
        "torch_threads": torch.get_num_threads(),
        "grad": torch.is_grad_enabled(),
        "t": time.perf_counter(),
    }


def _sched(snap0, snap1):
    """What the process's threads did between two snapshots: run and runqueue-wait time, in ms."""
    a, b = snap0["threads"], snap1["threads"]
    rows = []
    for tid in a.keys() & b.keys():
        run, wait, slices = (y - x for x, y in zip(a[tid], b[tid]))
        if run or wait:
            rows.append((wait / 1e6, run / 1e6, slices, tid))
    rows.sort(reverse=True)
    top = []
    for wait, run, slices, tid in rows[:5]:
        try:
            comm = Path(f"/proc/self/task/{tid}/comm").read_text().strip()
        except OSError:
            comm = "?"
        top.append({"tid": int(tid), "comm": comm, "wait_ms": round(wait, 3), "run_ms": round(run, 3), "n": slices})
    c0, c1 = (list(map(int, s["stat_cpu"].split()[1:])) for s in (snap0, snap1))
    busy = sum(c1[i] - c0[i] for i in (0, 1, 2, 5, 6))  # user nice system irq softirq, in jiffies
    return {
        "span_s": round(snap1["t"] - snap0["t"], 5),
        "threads_before": len(a),
        "threads_after": len(b),
        "threads_born": len(b.keys() - a.keys()),
        "threads_gone": len(a.keys() - b.keys()),
        "threads_ran": len(rows),
        "run_ms": round(sum(r[1] for r in rows), 3),
        "wait_ms": round(sum(r[0] for r in rows), 3),
        "max_wait_ms": round(rows[0][0], 3) if rows else 0.0,
        "top_wait": top,
        "machine_busy_jiffies": busy,
        "loadavg_before": snap0["loadavg"],
        "loadavg_after": snap1["loadavg"],
        "stat_cpu_before": snap0["stat_cpu"],
        "stat_cpu_after": snap1["stat_cpu"],
        "torch_threads_in_call": snap0["torch_threads"],
        "grad_in_call": snap0["grad"],
    }


def _set(owner, name, new):
    static = inspect.getattr_static(owner, name)
    setattr(owner, name, staticmethod(new) if isinstance(static, (staticmethod, classmethod)) else new)


def _wrap(owner, name):
    if inspect.getattr_static(owner, name, None) is None:
        return
    fn = getattr(owner, name)

    def timed(*args, **kwargs):
        if not S["on"]:
            return fn(*args, **kwargs)
        t = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            S["t"][name] = S["t"].get(name, 0.0) + time.perf_counter() - t
            S["n"][name] = S["n"].get(name, 0) + 1

    _set(owner, name, timed)


def _install_stamps(pm, pipeline):
    cls = pm.MiniMaxH3Pipeline
    for name in ("build_slot_routing", "adaln_indices", "tilerow_remap", "build_rope_tables", "prepare_rope_tables"):
        _wrap(pm, name)
    for name in (
        "_device_metadata",
        "_row_indices",
        "_assembly_indices",
        "_output_indices",
        "_logical_length",
        "_pad_host_rows",
    ):
        _wrap(cls, name)
    _wrap(pm.StateTensor, "update")
    _wrap(type(pipeline._transformer), "prepare_static_sources")
    _wrap(pm.MiniMaxH3PackedSequence, "digest")

    denoise, segment = cls._denoise, cls._adaln_segment

    def timed_denoise(*args, **kwargs):
        snap0 = _snap()  # before t0: the snapshot's own cost stays out of the preamble time
        S.update(on=True, pre=None, t={}, n={}, snap0=snap0, snap1=None, t0=time.perf_counter())
        try:
            return denoise(*args, **kwargs)
        finally:
            S["on"] = False

    def timed_segment(*args, **kwargs):
        if S["on"]:
            S["pre"] = time.perf_counter() - S["t0"]
            S["on"] = False
            S["snap1"] = _snap()
        return segment(*args, **kwargs)

    _set(cls, "_denoise", timed_denoise)
    _set(cls, "_adaln_segment", timed_segment)


def _digest(obj):
    h = hashlib.sha256()
    if isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu().numpy()
    h.update(np.ascontiguousarray(obj).tobytes())
    return h.hexdigest()


def _serving_guard(pipeline):
    """sulphur's audio trace guard, which build_h3_pipeline installs on every build it serves (worker.py:742).
    FastH3 #704: without it a later clip of another length replays the first clip's audio trace."""
    import importlib.util

    path = os.environ.get("T716_GUARD", "/home/smarton/fasth3/tt-metal/tt-project/t701/h3_serving_guard.py")
    spec = importlib.util.spec_from_file_location("h3_serving_guard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._h3_guard_audio_trace(pipeline)
    assert getattr(pipeline._decode_audio, "_h3_guarded", False), "the audio trace guard did not install"
    print(f"[t716] audio trace guard installed from {path}", flush=True)


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py:785-812): a denoise bucket every 2048 rows."""
    ladder = getattr(pipeline, "bucket_ladder", None)
    sp = getattr(pipeline, "sp_factor", None)
    step = 2048
    if not ladder or not sp or step % (sp * 32):
        print(f"[t716] dense ladder skipped (ladder {ladder}, sp {sp})", flush=True)
        return
    top = min(131072, ladder[-1])
    extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t716] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


def _gen(pipeline, calls, tag, shape, seed, mode):
    prompt, frames = SHAPES[shape]
    ev = []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), getattr(e, "step", None), time.perf_counter()))

    S.update(pre=None, t={}, n={}, snap0=None, snap1=None)
    threads_before = torch.get_num_threads()
    t0 = time.perf_counter()
    out = calls[mode](
        pipeline,
        prompt,
        num_frames=frames,
        height=HEIGHT,
        width=WIDTH,
        seed=seed,
        num_inference_steps=STEPS,
        on_event=on_event,
    )
    wall = time.perf_counter() - t0

    sections, open_, steps, last = {}, {}, [], None
    for kind, name, step, t in ev:
        if kind == SectionStart.__name__:
            open_[name] = t
            if name == "denoising":
                last = t
        elif kind == SectionEnd.__name__ and name in open_:
            sections[name] = round(t - open_.pop(name), 4)
        elif kind == DenoiseStep.__name__ and last is not None:
            steps.append(round(t - last, 4))
            last = t
    stamps = {k: [S["n"][k], round(v, 5)] for k, v in sorted(S["t"].items(), key=lambda kv: -kv[1])}
    sched = _sched(S["snap0"], S["snap1"]) if S["snap0"] and S["snap1"] else None
    rec = {
        "tag": tag,
        "shape": shape,
        "seed": seed,
        "mode": mode,
        "wall_s": round(wall, 4),
        "sections": sections,
        "steps": steps,  # steps[0] includes the denoise preamble
        "preamble_s": None if S["pre"] is None else round(S["pre"], 5),
        "stamps": stamps,  # name: [calls, seconds] inside the preamble
        "rung_rebuilt": S["n"].get("_device_metadata", 0),
        "index_rebuilt": S["n"].get("_output_indices", 0),
        "torch_threads_before": threads_before,
        "torch_threads_after": torch.get_num_threads(),
        "sched": sched,  # the process's threads and the machine between the preamble's start and end
        "video_sha256": _digest(out.video),
        "audio_sha256": _digest(out.audio),
        "video_shape": list(out.video.shape),
        "unix_end": time.time(),
    }
    (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(
        f"[t716] gen {tag} {shape} seed {seed} mode {mode}: wall {wall:.2f}s | "
        + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
        + " | steps "
        + " ".join(f"{s:.2f}" for s in steps)
        + f" | sha v {rec['video_sha256'][:12]} a {rec['audio_sha256'][:12]}",
        flush=True,
    )
    if sched:
        print(
            f"[t716] preamble {tag} mode {mode}: {rec['preamble_s']} s on {sched['torch_threads_in_call']} torch "
            f"threads | rebuilt {rec['rung_rebuilt']}/{rec['index_rebuilt']} | threads ran {sched['threads_ran']} "
            f"run {sched['run_ms']:.1f} ms wait {sched['wait_ms']:.1f} ms (max {sched['max_wait_ms']:.1f}) | "
            f"load {sched['loadavg_before'].split()[0]} | "
            + " | ".join(f"{k} {n}x {t:.4f}" for k, (n, t) in list(stamps.items())[:6]),
            flush=True,
        )
    return rec


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t716_eros(mesh_device):
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"

    # sulphur's worker runs on one hardware thread per core (the job script sets that mask) and leaves
    # torch at its default, one thread per allowed CPU. models/tt_dit/tests/conftest.py set
    # os.cpu_count() threads, which no worker runs, so put the worker's count back.
    cpus = len(os.sched_getaffinity(0))
    conftest_threads = torch.get_num_threads()
    torch.set_num_threads(cpus)
    fix = pm.MiniMaxH3Pipeline.__call__
    control = fix.__wrapped__  # under the cap: the @torch.no_grad() call
    assert pm._CALL_TORCH_THREADS == 8 and hasattr(control, "__wrapped__"), "the tree does not carry the cap"
    calls = {"w": control, "c": control, "f": fix}
    host = {
        "cpus_allowed": cpus,
        "cpu_count": os.cpu_count(),
        "conftest_torch_threads": conftest_threads,
        "torch_threads": torch.get_num_threads(),
        "parallel_info": torch.__config__.parallel_info(),
        "omp_env": {k: v for k, v in os.environ.items() if k.startswith(("OMP_", "MKL_", "GOMP_", "KMP_"))},
    }
    print(f"[t716] host: {cpus} of {os.cpu_count()} CPUs allowed, torch threads {host['torch_threads']}", flush=True)

    submesh = mesh_device.create_submesh(ttnn.MeshShape(4, 8))
    t = time.perf_counter()
    pipeline = pm.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=submesh,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    _serving_guard(pipeline)
    _dense_ladder(pipeline)
    _install_stamps(pm, pipeline)
    load_s = time.perf_counter() - t
    print(f"[t716] pipeline built in {load_s:.1f}s", flush=True)

    done, last_wall, stopped = [], None, None
    try:
        for tag, shape, seed, mode in PLAN:
            need = 90 if last_wall is None else 1.5 * last_wall + 45
            if END > 0 and time.time() + need > END:
                stopped = f"no room for {tag}: need {need:.0f}s, {END - time.time():.0f}s left"
                print(f"[t716] {stopped}", flush=True)
                break
            rec = _gen(pipeline, calls, tag, shape, seed, mode)
            last_wall = rec["wall_s"]
            done.append(tag)
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "load_s": round(load_s, 1),
                "done": done,
                "planned": [p[0] for p in PLAN],
                "stopped": stopped,
                "host": host,
            },
            indent=1,
        )
    )
    if stopped is None:
        (OUT / "complete").write_text("ok\n")
