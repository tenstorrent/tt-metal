# t701 driver (FastH3 task #701, user #796): 10Eros H3 as sulphur serves it, the same request sequence
# on the base tree and on the tree with the per-shape preamble reuse. Copied into the tree's
# models/tt_dit/tests/models/minimax_h3/ for one job and removed after it (adapted from t697's driver).
#
# Each gen writes one JSON: wall time, per-stage times, sha256 of the video and audio, and the
# denoise preamble's sub-step times. The sub-step stamps are wrappers installed here, not in the tree.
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

OUT = Path(os.environ.get("T701_OUT", "/tmp/t701"))
END = float(os.environ.get("T701_END", "0"))  # epoch by which the job must have ended (0: no guard)
COLD = os.environ.get("T701_COLD") == "1"
MP4 = os.environ.get("T701_MP4", "")
HEIGHT, WIDTH, STEPS = 768, 1344, 5
EROS_PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
# A: the served request. B: same canvas and rung, a longer prompt (another layout). C: another rung.
SHAPES = {
    "A": (EROS_PROMPT, 243),
    "B": (EROS_PROMPT + ", snowflakes drifting through the air", 243),
    "C": (EROS_PROMPT, 209),
}
PLAN = [(tag, shape, int(seed)) for tag, shape, seed in (p.split(":") for p in os.environ["T701_PLAN"].split(","))]

# sulphur's open_mesh: ring_params (default fabric router config, 4352-byte packets) + these two.
_params = {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}
MESH = [pytest.param((4, 8), _params, id="4x8")]

# Preamble stamps: on from `_denoise`'s entry to its first `_adaln_segment` call (the line after the
# pipeline's own `t_preamble` stamp). Times are inclusive: `_device_metadata` contains the two rope
# builders and `_row_indices`, `_assembly_indices`, `_output_indices` contain their uploads.
S = {"on": False, "t0": 0.0, "pre": None, "t": {}, "n": {}}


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
    _wrap(pm.MiniMaxH3PackedSequence, "digest")  # absent on the base tree

    denoise, segment = cls._denoise, cls._adaln_segment

    def timed_denoise(*args, **kwargs):
        S.update(on=True, t0=time.perf_counter(), pre=None, t={}, n={})
        try:
            return denoise(*args, **kwargs)
        finally:
            S["on"] = False

    def timed_segment(*args, **kwargs):
        if S["on"]:
            S["pre"] = time.perf_counter() - S["t0"]
            S["on"] = False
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
    Without it the audio trace of the first clip is replayed over what a later clip of another mode or length
    allocated: fl2v after t2v failed 'video conditioning rows changed' (blx06 job 760) and a second length
    raised 'audio CCL is not prepared for this decoder/shape' (job 757). FastH3 #704."""
    import importlib.util

    path = os.environ.get("T701_GUARD", "/home/smarton/fasth3/tt-metal/tt-project/t701/h3_serving_guard.py")
    spec = importlib.util.spec_from_file_location("h3_serving_guard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._h3_guard_audio_trace(pipeline)
    assert getattr(pipeline._decode_audio, "_h3_guarded", False), "the audio trace guard did not install"
    print(f"[t701] audio trace guard installed from {path}", flush=True)


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py:785-812): a denoise bucket every 2048 rows."""
    ladder = getattr(pipeline, "bucket_ladder", None)
    sp = getattr(pipeline, "sp_factor", None)
    step = 2048
    if not ladder or not sp or step % (sp * 32):
        print(f"[t701] dense ladder skipped (ladder {ladder}, sp {sp})", flush=True)
        return
    top = min(131072, ladder[-1])
    extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t701] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


def _gen(pipeline, tag, shape, seed):
    prompt, frames = SHAPES[shape]
    ev = []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), getattr(e, "step", None), time.perf_counter()))

    S.update(pre=None, t={}, n={})
    t0 = time.perf_counter()
    out = pipeline(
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
    rec = {
        "tag": tag,
        "shape": shape,
        "seed": seed,
        "wall_s": round(wall, 4),
        "sections": sections,
        "steps": steps,  # steps[0] includes the denoise preamble
        "preamble_s": None if S["pre"] is None else round(S["pre"], 5),
        "stamps": stamps,  # name: [calls, seconds] inside the preamble
        "rung_rebuilt": S["n"].get("_device_metadata", 0),
        "index_rebuilt": S["n"].get("_output_indices", 0),
        "video_sha256": _digest(out.video),
        "audio_sha256": _digest(out.audio),
        "video_shape": list(out.video.shape),
        "unix_end": time.time(),
    }
    (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(
        f"[t701] gen {tag} {shape} seed {seed}: wall {wall:.2f}s | "
        + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
        + " | steps "
        + " ".join(f"{s:.2f}" for s in steps)
        + f" | sha v {rec['video_sha256'][:12]} a {rec['audio_sha256'][:12]}",
        flush=True,
    )
    print(
        f"[t701] stamps {tag}: preamble {rec['preamble_s']} rung_rebuilt {rec['rung_rebuilt']} "
        f"index_rebuilt {rec['index_rebuilt']} | " + " | ".join(f"{k} {n}x {t:.4f}" for k, (n, t) in stamps.items()),
        flush=True,
    )
    return rec, out


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t701_eros(mesh_device):
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"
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
    print(f"[t701] pipeline built in {load_s:.1f}s; reuse in tree: {hasattr(pm._BucketState, 'holds')}", flush=True)

    done, last_wall, stopped, seen = [], None, None, set()
    try:
        for tag, shape, seed in PLAN:
            first = shape not in seen and SHAPES[shape][1] not in {SHAPES[s][1] for s in seen}
            need = (300 if COLD else 90) if first else 1.5 * last_wall + 45
            if END > 0 and time.time() + need > END:
                stopped = f"no room for {tag}: need {need:.0f}s, {END - time.time():.0f}s left"
                print(f"[t701] {stopped}", flush=True)
                break
            rec, out = _gen(pipeline, tag, shape, seed)
            last_wall = rec["wall_s"]
            seen.add(shape)
            done.append(tag)
            if tag == MP4:
                try:  # an artifact for the eye, outside every timed region
                    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

                    export_video_audio_yuv(
                        out.video,
                        str(OUT / f"{tag}.mp4"),
                        fps=out.fps,
                        audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"[t701] mp4 export failed: {e!r}", flush=True)
            del out
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    (OUT / "summary.json").write_text(
        json.dumps({"load_s": round(load_s, 1), "done": done, "planned": [p[0] for p in PLAN], "stopped": stopped})
    )
    if stopped is None:
        (OUT / "complete").write_text("ok\n")
