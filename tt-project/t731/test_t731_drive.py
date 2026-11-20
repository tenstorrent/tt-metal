# t731 driver (FastH3 task #731, user #796): one arm of the ring-SDPA matmul fidelity A/B per process, on ref2v.
# tt-project/t702/test_t702_drive.py with the clip changed to what sulphur's h3-10eros-r2v serves. Copied into the
# overlay's models/tt_dit/tests/models/minimax_h3/ for one job and removed after it.
#
# 10Eros H3 ref2v as sulphur serves it (ltx_server/worker.py open_mesh + build_h3_pipeline, H3_TASK=ref2va):
# 4x8 ring mesh, l1_small 32768, 640 MiB trace region, ref2va, yuv420, dense denoise ladder, 1344x768, 5-point grid,
# 158 frames (the 6 s label: what every r2v clip in sulphur's job log used). Clips: sulphur's cases ex1 and ex2 as
# its mode matrix's "refs" row renders them: the case's sheet.jpg as the one image reference
# (worker._h3_reference_loader: MiniMaxH3Reference(image=RGB)) and tools/ltx_cases.h3_prompt (the <Picture 1> line).
# Each clip writes a JSON record, the raw yuv420 frames and the audio. A job that runs out of time is run again and
# skips the clips already on disk (a clip depends on its seed alone). Prints keep #702's "[t702]" prefix: cmp702.py
# reads them.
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
from models.tt_dit.utils.test import ring_params

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T702_OUT", "/tmp/t731"))
CASES_DIR = Path(os.environ.get("T702_CASES", "/home/smarton/fasth3/data/t731/cases"))
CASES = [c for c in os.environ.get("T702_CASE_NAMES", "ex1,ex2").split(",") if c.strip()]
SEEDS = [int(s) for s in os.environ.get("T702_SEEDS", "0,1,2,3,4").split(",") if s.strip()]
END = float(os.environ.get("T702_END", "0"))  # epoch by which the job must have ended (0: no guard)
FRAMES, HEIGHT, WIDTH, STEPS = 158, 768, 1344, 5

# sulphur's open_mesh: ring_params (default fabric router config) + these two.
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]


def _digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _np(x):
    x = x.result() if hasattr(x, "result") else x
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _serving_guard(pipeline):
    """sulphur's audio trace guard, which build_h3_pipeline installs on every build it serves (worker.py:742).
    Without it the audio trace of the first clip is replayed over what a later clip of another mode or length
    allocated: fl2v after t2v failed 'video conditioning rows changed' (blx06 job 760) and a second length
    raised 'audio CCL is not prepared for this decoder/shape' (job 757). FastH3 #704."""
    import importlib.util

    path = os.environ.get("T702_GUARD", "/home/smarton/fasth3/tt-metal/tt-project/t702/h3_serving_guard.py")
    spec = importlib.util.spec_from_file_location("h3_serving_guard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._h3_guard_audio_trace(pipeline)
    assert getattr(pipeline._decode_audio, "_h3_guarded", False), "the audio trace guard did not install"
    print(f"[t702] audio trace guard installed from {path}", flush=True)


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py): a denoise bucket every 2048 rows."""
    ladder, sp, step = getattr(pipeline, "bucket_ladder", None), getattr(pipeline, "sp_factor", None), 2048
    if not ladder or not sp or step % (sp * 32):
        print(f"[t702] dense ladder skipped (ladder {ladder}, sp {sp})", flush=True)
        return
    top = min(131072, ladder[-1])
    extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t702] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


def _conditioning(case):
    """(prompt, pipeline kwargs) for one ref2v clip, as sulphur's H3 generate() builds them."""
    from PIL import Image

    from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference

    return case["ref2v"], {"references": [MiniMaxH3Reference(image=Image.open(CASES_DIR / case["sheet"]).convert("RGB"))]}


def _saved(tag):
    """A clip an earlier job of this arm finished: its record, frames and audio are all on disk."""
    return all((OUT / n).is_file() for n in (f"gen_{tag}.json", f"{tag}.video.npy", f"{tag}.audio.npy"))


def _gen(pipeline, prompt, kw, seed, tag, save):
    ev = []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), getattr(e, "step", None), time.perf_counter()))

    t0 = time.perf_counter()
    out = pipeline(
        prompt, num_frames=FRAMES, height=HEIGHT, width=WIDTH, seed=seed, num_inference_steps=STEPS, on_event=on_event, **kw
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
    video, audio = _np(out.video), _np(out.audio)
    rec = {
        "tag": tag,
        "seed": seed,
        "wall_s": round(wall, 4),
        "sections": sections,
        "steps": steps,  # steps[0] includes the denoise preamble
        "video_sha256": _digest(video),
        "audio_sha256": _digest(audio),
        "video_shape": list(video.shape),
        "video_dtype": str(video.dtype),
        "fps": getattr(out, "fps", None),
        "sampling_rate": getattr(out, "sampling_rate", None),
    }
    if save:  # outside every timed region; the record goes last, so a killed job leaves none without its frames
        np.save(OUT / f"{tag}.video.npy", video)
        np.save(OUT / f"{tag}.audio.npy", audio)
        (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(
        f"[t702] gen {tag}: wall {wall:.2f}s | "
        + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
        + " | steps "
        + " ".join(f"{s:.3f}" for s in steps)
        + f" | video {rec['video_sha256'][:10]}",
        flush=True,
    )
    del out, video, audio
    return rec


def _ring_fidelities(module):
    out = {module.sdpa_matmul_fidelity} if hasattr(module, "sdpa_matmul_fidelity") else set()
    for _, child in module.named_children():
        out |= _ring_fidelities(child)
    return out


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t731_arm(mesh_device):
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
    from models.tt_dit.utils.tensor import math_fidelity_from_env

    OUT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    env = "MINIMAX_H3_SDPA_MM_FIDELITY"
    want = math_fidelity_from_env(env)
    print(f"[t702] {env}={os.environ.get(env)!r} -> {want}", flush=True)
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
    _serving_guard(pipeline)
    _dense_ladder(pipeline)
    load_s = time.perf_counter() - t
    print(f"[t702] pipeline built in {load_s:.1f}s", flush=True)

    # every ring attention of the built model must hold the arm's fidelity (the flag is read at construction)
    got = _ring_fidelities(pipeline._transformer)
    print(f"[t702] ring SDPA matmul fidelity on the built model: {sorted(map(str, got))}", flush=True)
    assert got <= {want}, f"built model has {got}, the arm wants {want}"

    # one warm clip (first of its shape: traces and kernels), then every case and seed not yet on disk
    plan = [(CASES[0], 100, "ref2v_warm", False)]
    plan += [(c, s, f"ref2v_{c}_s{s}", True) for c in CASES for s in SEEDS]
    skipped = [p[2] for p in plan if p[3] and _saved(p[2])]
    plan = [p for p in plan if p[2] not in skipped]
    print(f"[t702] {len(skipped)} clips already on disk, {len(plan) - 1} to render", flush=True)
    done, last_wall, stopped = [], None, None
    try:
        for case, seed, tag, save in plan:
            need = 150 if not save else 1.5 * (last_wall or 12) + 45
            if not _room(need):
                stopped = f"no room for {tag}: need {need:.0f}s, {END - time.time():.0f}s left"
                print(f"[t702] {stopped}", flush=True)
                break
            prompt, kw = _conditioning(cases[case])
            rec = _gen(pipeline, prompt, kw, seed, tag, save)
            last_wall = rec["wall_s"] if save else None
            done.append(tag)
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    (OUT / "summary.json").write_text(
        json.dumps({"load_s": round(load_s, 1), "done": done, "skipped": skipped, "stopped": stopped})
    )
    if stopped is None:
        (OUT / "complete").write_text("ok\n")
