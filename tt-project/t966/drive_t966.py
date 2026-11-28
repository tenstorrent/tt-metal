# t966 device driver (FastH3 task #966), from t906/test_t906_drive.py. Copied into
# models/tt_dit/tests/models/minimax_h3/ of the job's tree snapshot for one job, removed after.
#
# 10Eros-Max ref2va as sulphur serves it (4x8 ring mesh, l1_small 32768, 640 MiB trace region, task ref2va, yuv420,
# dense ladder, audio trace guard, 1344x768, 4 forwards), one model load. Per clip length (158 and 243 frames, each
# written to its own file after every clip, so a second job skips a length that is done) two arms as blocks:
#   new  the head's `prompt_window_bounds` (the prompt padding in 64 windows): a warm clip (dropped by the reader:
#        the shape's traces and programs), 3 timed clips of prompt A, 1 of prompt B (another prompt length)
#   old  the padding as one window (`[0, len, cap]`, what ltx-rt has): the control for the outputs and the set-up
#        time before the change: a warm clip (the arm's program), 2 timed clips of prompt A, 1 of prompt B
# Per clip: set-up = first step minus the median later step, the token refiner's call time (a plain timer, no device
# sync), programs added, the video's shape, video and audio sha256, host state.
import hashlib
import importlib.util
import json
import os
import signal
import statistics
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

OUT = Path(os.environ["T966_OUT"])
CASES_DIR = Path(os.environ["T966_CASES"])
GUARD = os.environ.get("T966_GUARD", "/home/smarton/fasth3/tt-metal/tt-project/t702/h3_serving_guard.py")
END = float(os.environ["T966_END"])  # epoch: no clip starts that would run past it
HEIGHT, WIDTH = 768, 1344
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]
REC = {"parts": {}, "bounds": None}
CLIPS = {
    "new": [("warm", 0)] + [("timed", 0)] * 3 + [("other", 1)],
    "old": [("warm", 0)] + [("timed", 0)] * 2 + [("other", 1)],
}


class _OutOfTime(Exception):
    pass


def say(msg):
    print(f"[t966] {msg}", flush=True)


def _room(need_s, what):
    if time.time() + need_s >= END:
        raise _OutOfTime(f"no room for {what}: need {need_s:.0f}s, {END - time.time():.0f}s left")


def _np(x):
    x = x.result() if hasattr(x, "result") else x
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _host():
    mem = {
        l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith(("MemAvailable", "MemFree"))
    }
    return {"load1": os.getloadavg()[0], "mem_available_gb": round(mem["MemAvailable"] / 2**20, 1)}


def _timed(name, fn):
    def call(*a, **k):
        t = time.perf_counter()
        out = fn(*a, **k)
        REC["parts"][name] = round(time.perf_counter() - t, 4)
        return out

    return call


def _gen(pipeline, prompt, kw, frames, tag):
    ev, mesh = [], pipeline.mesh_device

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), time.perf_counter()))

    REC["parts"], REC["bounds"] = {}, None
    programs, host = mesh.num_program_cache_entries(), _host()
    t0 = time.perf_counter()
    out = pipeline(
        prompt, num_frames=frames, height=HEIGHT, width=WIDTH, seed=0, num_inference_steps=5, on_event=on_event, **kw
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
    steps = [b - a for a, b in zip([denoise_start, *step_ends], step_ends)]
    video, audio = _np(out.video), _np(out.audio)
    rec = {
        "tag": tag,
        "frames": frames,
        "wall_s": round(wall, 4),
        "sections": sections,
        "steps": [round(s, 4) for s in steps],
        "setup_s": round(steps[0] - statistics.median(steps[1:]), 4),  # the first step carries the set-up
        "parts": dict(REC["parts"]),
        "bounds": REC["bounds"],
        "programs_added": mesh.num_program_cache_entries() - programs,
        "video_shape": list(video.shape),
        "video_sha256": _sha(video),
        "audio_sha256": _sha(audio),
        "host": host,
    }
    say(
        f"gen {tag}: wall {wall:.2f}s | set-up {rec['setup_s']:.3f} | steps "
        + " ".join(f"{s:.3f}" for s in rec["steps"])
        + f" | parts {json.dumps(rec['parts'])} | windows {rec['bounds']} | programs +{rec['programs_added']}"
        + f" | video {rec['video_shape']} {rec['video_sha256'][:10]} audio {rec['audio_sha256'][:10]}"
    )
    del out, video, audio
    return rec


def _phase(pipeline, transformer, tm, arms, frames, prompts, kw, first_need):
    clips, need, was = [], first_need, {}
    for name in ("prepare_static_sources", "token_refiner"):  # instance-level stand-ins, put back at the end
        was[name] = vars(transformer).get(name, was)  # `was` itself: a class attribute, nothing to put back
        vars(transformer)[name] = _timed(name, getattr(transformer, name))
    try:
        for arm, bounds in arms:

            def recorded(prompt_len, prompt_cap, bounds=bounds):
                out = bounds(prompt_len, prompt_cap)
                REC["bounds"] = {"len": prompt_len, "cap": prompt_cap, "windows": len(out) - 1}
                return out

            tm.prompt_window_bounds = recorded
            transformer._prompt_windows_state.release()  # the arms' windows tensors differ in size
            for kind, prompt in CLIPS[arm]:
                _room(need, f"{frames} {arm} {kind}")
                rec = _gen(pipeline, prompts[prompt], kw, frames, f"{frames}_{arm}_{kind}")
                clips.append({**rec, "arm": arm, "kind": kind, "prompt": "AB"[prompt]})
                (OUT / f"P_{frames}.json").write_text(json.dumps({"done": False, "clips": clips}, indent=1))
                need = 1.6 * rec["wall_s"] + 25
        (OUT / f"P_{frames}.json").write_text(json.dumps({"done": True, "clips": clips}, indent=1))
    finally:
        for name, old in was.items():
            if old is was:
                del vars(transformer)[name]
            else:
                vars(transformer)[name] = old  # token_refiner is the instance's own submodule


def _done(frames):
    f = OUT / f"P_{frames}.json"
    return f.is_file() and json.loads(f.read_text()).get("done") is True


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t966(mesh_device):
    from PIL import Image

    from models.tt_dit.models.transformers.minimax_h3 import transformer_minimax_h3 as tm
    from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    case = json.loads((CASES_DIR / "cases.json").read_text())["ex1"]
    kw = {"references": [MiniMaxH3Reference(image=Image.open(CASES_DIR / case["sheet"]).convert("RGB"))]}
    prompts = (case["ref2v"], case["ref2v"].split(". ")[0] + ".")  # B: the first sentence only, another length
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
    say(f"pipeline built in {time.perf_counter() - t:.1f}s")
    transformer, new, stopped = pipeline._transformer, tm.prompt_window_bounds, None
    arms = (("new", new), ("old", lambda prompt_len, prompt_cap: [0, prompt_len, prompt_cap]))
    try:
        first_need = 150  # the process's first clip builds most programs (145 s in #906's job); a later length 19 s
        for frames in (158, 243):
            if not _done(frames):
                _phase(pipeline, transformer, tm, arms, frames, prompts, kw, first_need)
                first_need = 75
    except _OutOfTime as err:
        stopped = str(err)
        say(stopped)
    finally:
        tm.prompt_window_bounds = new
        pipeline.release_traces()
    ttnn.synchronize_device(submesh)
    if stopped is None:
        (OUT / "complete").write_text("ok\n")
