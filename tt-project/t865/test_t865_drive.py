# t865 device driver (FastH3 task #865). Copied into models/tt_dit/tests/models/minimax_h3/ for one job, removed after.
#
# 10Eros-Max ref2va as sulphur serves it (tt-project/t731/test_t731_drive.py: 4x8 ring mesh, l1_small 32768, 640 MiB
# trace region, task ref2va, yuv420, dense ladder, audio trace guard, 1344x768), one model load. Phases, each
# written to its own file so a second job skips what is done:
#   A (no trace live)  the base writer (98bac7b10f3: base/*.txt, base/adaln_schedule_base.py, run verbatim) and the
#                      new one write the warm-up, 4-forward and 8-forward schedules, with 4 roles (ref2va) and with
#                      3 (t2va and fl2va pipelines); round 0 compiles every program of both, round 1 is timed. The
#                      tables are read back to the host after each write and compared.
#   B_old, B_new       real ref2va clips (6 s, seed 0) through the switches sulphur makes: a fresh plan and the
#                      warm-up schedule (weights or task swap), then 4, 4, 8, 8, 4 forwards. Write time, set-up
#                      time, tables and output hashes per clip.
#   C_158, C_243       ref2va 4-forward clips at 6 s and 10 s, 3 each (the first is dropped by the reader), with a
#                      timer and a device sync around each part of the set-up before the first forward.
import hashlib
import importlib.util
import json
import os
import signal
import sys
import time
import types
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

OUT = Path(os.environ["T865_OUT"])
BASE = Path(os.environ["T865_BASE"])
CASES_DIR = Path(os.environ.get("T865_CASES", "/home/smarton/fasth3/data/t731/cases"))
GUARD = os.environ.get("T865_GUARD", "/home/smarton/fasth3/tt-metal/tt-project/t702/h3_serving_guard.py")
END = float(os.environ["T865_END"])  # epoch: no clip starts that would run past it
HEIGHT, WIDTH = 768, 1344
DIAG = (0, 9, 18, 27)  # one device per mesh row and column
ROLES3 = ("video", "audio", "condition_video")
SWITCHES = [("swap4", 5), ("same4", 5), ("to8", 9), ("same8", 9), ("back4", 5)]
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]
REC = {"adaln": [], "parts": {}}


class _OutOfTime(Exception):
    pass


def say(msg):
    print(f"[t865] {msg}", flush=True)


def _room(need_s, what):
    if time.time() + need_s >= END:
        raise _OutOfTime(f"no room for {what}: need {need_s:.0f}s, {END - time.time():.0f}s left")


def _np(x):
    x = x.result() if hasattr(x, "result") else x
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


class _Patch:
    """Instance-level stand-ins (the instance's own dict shadows the class attribute), undone in reverse."""

    def __init__(self):
        self.undo = []

    def set(self, obj, name, value):
        d = vars(obj)
        self.undo.append((d, name, name in d, d.get(name)))
        d[name] = value

    def restore(self):
        for d, name, had, old in reversed(self.undo):
            if had:
                d[name] = old
            else:
                d.pop(name, None)
        self.undo = []


def _base_writer():
    """The base commit's AdalnRowPlan module, _adaln_segment and write_adaln_tables, verbatim from git."""
    from models.tt_dit.models.transformers.minimax_h3 import transformer_minimax_h3 as tm
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

    name = "models.tt_dit.models.transformers.minimax_h3.adaln_schedule_base_t865"
    spec = importlib.util.spec_from_file_location(name, BASE / "adaln_schedule_base.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    out = {"plan": mod.AdalnRowPlan}
    for module, fn in ((pm, "_adaln_segment"), (tm, "write_adaln_tables")):
        ns = dict(vars(module))
        ns.update(AdalnRowPlan=mod.AdalnRowPlan, AdalnSchedule=mod.AdalnSchedule, AdalnSegment=mod.AdalnSegment)
        exec(compile("from __future__ import annotations\n" + (BASE / f"{fn}.txt").read_text(), f"base:{fn}", "exec"), ns)
        out[fn] = ns[fn]
    return out


def _levels(pipeline, steps, roles):
    """Each forward's (levels, endpoints) for `steps` sigma points, as _denoise's step_levels builds them."""
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm

    scheduler, audio_scheduler = pipeline._build_schedulers(steps)
    endpoints = pipeline._step_endpoints(scheduler, audio_scheduler)
    out = []
    for i in range(len(scheduler.timesteps)):
        t = float(scheduler.timesteps[i])
        kw = {"video_timestep": t, "audio_timestep": float(audio_scheduler.timesteps[i])}
        if "condition_video" in roles:
            kw["condition_video_timestep"] = max(t, pm.MINIMAX_H3_KEYFRAME_NOISE_AUG)
        if "condition_audio" in roles:
            kw["condition_audio_timestep"] = pm.MINIMAX_H3_AUDIO_CONDITION_TIMESTEP
        if endpoints is None:
            out.append((pm.slot_levels(roles, **kw), None))
        else:
            ends = {**kw, "video_timestep": float(endpoints[0][i]), "audio_timestep": float(endpoints[1][i])}
            out.append((pm.slot_levels(roles, **kw), pm.slot_levels(roles, **ends)))
    return out


def _arm(pipeline, transformer, arm, roles, patch, old):
    """A fresh plan of that writer (as sulphur's task swap makes one) and a timer around its _adaln_segment."""
    from models.tt_dit.models.transformers.minimax_h3.adaln_schedule_minimax_h3 import AdalnRowPlan

    patch.restore()
    mesh, capacity = pipeline.mesh_device, pipeline._adaln_plan.capacity
    pipeline.adaln_slot_roles = roles
    if arm == "old":
        patch.set(pipeline, "_adaln_segment", types.MethodType(old["_adaln_segment"], pipeline))
        patch.set(transformer, "write_adaln_tables", types.MethodType(old["write_adaln_tables"], transformer))
        pipeline._adaln_plan = old["plan"](capacity, roles)
    else:
        pipeline._adaln_plan = AdalnRowPlan(capacity, roles)
    inner = pipeline._adaln_segment

    def timed(tr, slot_roles, levels):
        plan = pipeline._adaln_plan
        ttnn.synchronize_device(mesh)
        held, programs, t = plan.segments, mesh.num_program_cache_entries(), time.perf_counter()
        segment = inner(tr, slot_roles, levels)
        ttnn.synchronize_device(mesh)
        s = time.perf_counter() - t
        assert segment is not None, "the resident tables were not used"
        wrote = plan.segments is not held
        rows = (sum(seg.rows for seg in plan.segments) if arm == "old" else plan.segments[-1].rows) if wrote else 0
        REC["adaln"].append(
            {
                "arm": arm,
                "roles": len(roles),
                "forwards": len(levels),
                "t_enter": t,
                "write_s": round(s, 4),
                "rows_written": rows,
                "resident": [(seg.offset, seg.rows) for seg in plan.segments],
                "programs_added": mesh.num_program_cache_entries() - programs,
            }
        )
        return segment

    patch.set(pipeline, "_adaln_segment", timed)


def _snapshot(transformer, plan, full):
    """One digest of the resident tables read back to the host: blocks 0, 24 and 49 on the DIAG devices, or with
    `full` every block on them and those three on all devices. Block 0 on device 0 must be zero exactly outside
    the plan's resident rows."""
    t = time.perf_counter()
    resident = torch.zeros(plan.capacity, dtype=torch.bool)
    for seg in plan.segments:
        resident[seg.offset : seg.offset + seg.rows] = True
    digest, count = hashlib.sha256(), 0
    for b in range(len(transformer._adaln_tables)) if full else (0, 24, 49):
        for p, table in enumerate(transformer._adaln_tables[b]):
            shards = ttnn.get_device_tensors(table)
            for d in range(len(shards)) if full and b in (0, 24, 49) else DIAG:
                rows = ttnn.to_torch(shards[d]).float()
                rows = rows.reshape(-1, rows.shape[-1])
                if (b, d) == (0, 0):
                    assert not rows[~resident].any(), f"block 0 table {p}: a row outside the resident rows is not zero"
                digest.update(f"{b}.{p}.{d}:".encode() + rows.numpy().tobytes())
                count += 1
    return {"sha256": digest.hexdigest(), "tables_read": count, "read_s": round(time.perf_counter() - t, 2)}


def _write(pipeline, transformer, steps, full=False):
    roles = pipeline.adaln_slot_roles
    pipeline._adaln_segment(transformer, roles, _levels(pipeline, steps, roles))
    return {**REC["adaln"][-1], "tables": _snapshot(transformer, pipeline._adaln_plan, full)}


def _gen(pipeline, prompt, kw, frames, steps, tag):
    ev = []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), time.perf_counter()))

    REC["adaln"], REC["parts"] = [], {}
    t0 = time.perf_counter()
    out = pipeline(
        prompt, num_frames=frames, height=HEIGHT, width=WIDTH, seed=0, num_inference_steps=steps, on_event=on_event, **kw
    )
    wall = time.perf_counter() - t0
    sections, open_, step_ends, denoise_start = {}, {}, [], None
    for kind, name, t in ev:
        if kind == SectionStart.__name__:
            open_[name] = t
            if name == "denoising":
                denoise_start = t
        elif kind == SectionEnd.__name__ and name in open_:
            sections[name] = round(t - open_.pop(name), 4)
        elif kind == DenoiseStep.__name__:
            step_ends.append(t)
    adaln = REC["adaln"][-1]
    video, audio = _np(out.video), _np(out.audio)
    rec = {
        "tag": tag,
        "frames": frames,
        "forwards": steps - 1,
        "wall_s": round(wall, 4),
        "sections": sections,
        "steps": [round(b - a, 4) for a, b in zip([denoise_start, *step_ends], step_ends)],  # steps[0] has the set-up
        "preamble_s": round(adaln["t_enter"] - denoise_start, 4),  # denoise start to the table lookup
        "adaln": {k: v for k, v in adaln.items() if k != "t_enter"},
        "parts": {k: [round(x, 4) for x in v] for k, v in REC["parts"].items()},
        "video_sha256": _sha(video),
        "audio_sha256": _sha(audio),
    }
    say(
        f"gen {tag}: wall {wall:.2f}s | "
        + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
        + f" | preamble {rec['preamble_s']:.3f} write {adaln['write_s']:.3f} ({adaln['rows_written']} rows) | steps "
        + " ".join(f"{s:.3f}" for s in rec["steps"])
        + f" | video {rec['video_sha256'][:10]}"
    )
    del out, video, audio
    return rec


def _phase_a(pipeline, transformer, patch, old):
    from models.tt_dit.utils.tracing import Tracer

    mesh, roles4 = pipeline.mesh_device, pipeline.adaln_slot_roles
    assert not Tracer._traces_live.get(mesh.id(), 0), "phase A must run before any trace is live"
    rows = []
    for roles in (roles4, ROLES3):
        for rnd in (0, 1):
            for arm in ("old", "new"):
                _arm(pipeline, transformer, arm, roles, patch, old)
                for steps in (3, 5, 9):
                    rec = {"round": rnd, **_write(pipeline, transformer, steps, full=rnd == 1 and steps == 9)}
                    del rec["t_enter"]
                    rows.append(rec)
                    say(f"A {json.dumps(rec)}")
    timed = [r for r in rows if r["round"] == 1]
    pairs = list(zip(timed[0:3] + timed[6:9], timed[3:6] + timed[9:12]))
    equal = [o["tables"]["sha256"] == n["tables"]["sha256"] and o["resident"] == n["resident"] for o, n in pairs]
    say(f"A tables equal old vs new: {equal}")
    pipeline.adaln_slot_roles = roles4
    (OUT / "A.json").write_text(json.dumps({"writes": rows, "equal": equal}, indent=1))
    assert all(equal), "the new writer's tables differ from the base writer's"


def _phase_b(pipeline, transformer, patch, old, arm, conditioning):
    _arm(pipeline, transformer, arm, pipeline.adaln_slot_roles, patch, old)
    warm = _write(pipeline, transformer, 3)  # what the worker's warm-up leaves after a weights or task swap
    del warm["t_enter"]
    clips, last = [], 20
    for name, steps in SWITCHES:
        _room(1.6 * last + 25, f"B_{arm} {name}")
        rec = _gen(pipeline, *conditioning, 158, steps, f"B_{arm}_{name}")
        rec["tables"] = _snapshot(transformer, pipeline._adaln_plan, full=name == SWITCHES[-1][0])
        clips.append(rec)
        last = rec["wall_s"] * (2 if steps == 5 else 1)
    (OUT / f"B_{arm}.json").write_text(json.dumps({"warm_write": warm, "clips": clips}, indent=1))


def _phase_c(pipeline, transformer, frames, conditioning, first_need):
    """Three 4-forward clips with a timer and a device sync around each part of the ref2va set-up."""
    mesh, patch = pipeline.mesh_device, _Patch()

    def part(name, fn, describe=None):
        def call(*a, **k):
            note = describe(*a, **k) if describe else None
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            out = fn(*a, **k)
            host = time.perf_counter() - t
            ttnn.synchronize_device(mesh)
            REC["parts"][name] = [host, time.perf_counter() - t - host]  # [host call, wait for the devices]
            if note:
                REC.setdefault("notes", {})[name] = note
            return out

        return call

    def rows_note(value, *a, **k):  # outside the timers: how many rows are real, and a hash to compare requests
        t = time.perf_counter()
        flat = value.reshape(-1, value.shape[-1])
        used = int((flat.abs().sum(-1) > 0).nonzero().max()) + 1 if flat.any() else 0
        note = {"cap_rows": flat.shape[0], "used_rows": used, "width": flat.shape[1], "sha256": _sha(flat.numpy())}
        REC["hash_s"] = REC.get("hash_s", 0) + time.perf_counter() - t
        return note

    pad = pipeline._pad_host_rows

    def timed_pad(rows, capacity):
        t = time.perf_counter()
        out = pad(rows, capacity)
        key = f"pad_host_{capacity}"
        REC["parts"][key] = [REC["parts"].get(key, [0])[0] + time.perf_counter() - t, 0]
        return out

    patch.set(pipeline, "_pad_host_rows", timed_pad)
    for name in ("_tt_cond_video", "_tt_cond_audio", "_tt_video", "_tt_audio"):
        state = getattr(pipeline, name)
        patch.set(state, "update", part(f"upload{name[3:]}", state.update, rows_note if "cond" in name else None))
    patch.set(transformer, "prepare_static_sources", part("prepare_static_sources", transformer.prepare_static_sources))
    for name in ("context_embedder", "token_refiner", "proj_in", "audio_proj_in"):
        patch.set(transformer, name, part(name, getattr(transformer, name)))
    clips, need = [], first_need
    try:
        for i in range(3):
            _room(need, f"C_{frames} clip {i}")
            REC.pop("notes", None)
            REC["hash_s"] = 0
            rec = _gen(pipeline, *conditioning, frames, 5, f"C_{frames}_{i}")
            rec["notes"], rec["hash_s"] = REC.get("notes", {}), round(REC["hash_s"], 4)
            say(f"C parts {json.dumps(rec['parts'])} notes {json.dumps(rec['notes'])} hash_s {rec['hash_s']}")
            clips.append(rec)
            need = 1.6 * rec["wall_s"] + 25
    finally:
        patch.restore()
    (OUT / f"C_{frames}.json").write_text(json.dumps({"clips": clips}, indent=1))


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t865(mesh_device):
    from PIL import Image

    from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    done = lambda name: (OUT / f"{name}.json").is_file()  # noqa: E731
    case = json.loads((CASES_DIR / "cases.json").read_text())["ex1"]
    conditioning = (
        case["ref2v"],
        {"references": [MiniMaxH3Reference(image=Image.open(CASES_DIR / case["sheet"]).convert("RGB"))]},
    )
    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"
    submesh = mesh_device.create_submesh(ttnn.MeshShape(4, 8))
    t = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=submesh,
        weights_dir=weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae"),
        task="ref2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    spec = importlib.util.spec_from_file_location("h3_serving_guard", GUARD)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    guard._h3_guard_audio_trace(pipeline)
    ladder, step = pipeline.bucket_ladder, 2048  # sulphur's h3_dense_ladder
    pipeline.bucket_ladder = tuple(
        sorted(set(ladder) | set(range(step * -(-ladder[0] // step), min(131072, ladder[-1]) + 1, step)))
    )
    say(f"pipeline built in {time.perf_counter() - t:.1f}s; roles {pipeline.adaln_slot_roles}")
    transformer, patch, old, stopped = pipeline._transformer, _Patch(), _base_writer(), None
    try:
        # The first lookup allocates the tables and compiles the new writer, before any trace is live.
        t = time.perf_counter()
        roles = pipeline.adaln_slot_roles
        assert pipeline._adaln_segment(transformer, roles, _levels(pipeline, 3, roles)) is not None, "tables are off"
        ttnn.synchronize_device(submesh)
        say(f"first write (allocation and compile): {time.perf_counter() - t:.2f}s")
        if not done("B_old"):
            _phase_a(pipeline, transformer, patch, old)
        _arm(pipeline, transformer, "new", roles, patch, old)
        warmed = not (done("B_old") and done("B_new"))
        if warmed:
            _room(150, "the warm clip")
            warm = _gen(pipeline, *conditioning, 158, 5, "warm_158")  # first of its shape: traces and kernels
            (OUT / "warm_158.json").write_text(json.dumps(warm, indent=1))
        for arm in ("old", "new"):
            if not done(f"B_{arm}"):
                _phase_b(pipeline, transformer, patch, old, arm, conditioning)
        _arm(pipeline, transformer, "new", roles, patch, old)
        for frames in (158, 243):
            if not done(f"C_{frames}"):
                first = 45 if frames == 158 and warmed else 150  # a shape's first clip in a process captures traces
                _phase_c(pipeline, transformer, frames, conditioning, first)
    except _OutOfTime as err:
        stopped = str(err)
        say(stopped)
    finally:
        patch.restore()
        pipeline.release_traces()
    ttnn.synchronize_device(submesh)
    if stopped is None:
        (OUT / "complete").write_text("ok\n")
