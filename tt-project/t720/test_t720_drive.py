# t720 driver (FastH3 #720 and #721, user #796): 10Eros H3 clips on the branch that makes LoFi ring matmuls the 10Eros
# default (#720) and adds the FF up and to_qkv fidelity flags (#721). It is tt-project/t709/test_t709_drive.py with
# the names t709 -> t720; the fidelity line is read from the built pipeline's first block, since the default now
# depends on the checkpoint. Copied into the staged tree's models/tt_dit/tests/models/minimax_h3/ for one job and
# removed after it.
#
# 10Eros H3 as sulphur serves it (ltx_server/worker.py open_mesh + build_h3_pipeline; same setup as t697):
# 4x8 ring mesh, l1_small 32768, 640 MiB trace region, t2va, yuv420, dense denoise ladder, 243 frames 1344x768,
# 5-point grid. Clips: sulphur's cases ex1 and ex2, as t2v and fl2v. Each clip writes a JSON record with the sha256
# of its frames and audio, the raw yuv420 frames and the audio.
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

OUT = Path(os.environ.get("T720_OUT", "/tmp/t720"))
CASES_DIR = Path(os.environ.get("T720_CASES", "/home/smarton/fasth3/data/t720/cases"))
MODES = [m for m in os.environ.get("T720_MODES", "t2v,fl2v").split(",") if m.strip()]
CASES = [c for c in os.environ.get("T720_CASE_NAMES", "ex1,ex2").split(",") if c.strip()]
SEEDS = [int(s) for s in os.environ.get("T720_SEEDS", "0,1,2").split(",") if s.strip()]
END = float(os.environ.get("T720_END", "0"))  # epoch by which the job must have ended (0: no guard)
FRAMES, HEIGHT, WIDTH, STEPS = 243, 768, 1344, 5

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

    path = os.environ.get("T720_GUARD", "/home/smarton/fasth3/tt-metal/tt-project/t720/h3_serving_guard.py")
    spec = importlib.util.spec_from_file_location("h3_serving_guard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._h3_guard_audio_trace(pipeline)
    assert getattr(pipeline._decode_audio, "_h3_guarded", False), "the audio trace guard did not install"
    print(f"[t720] audio trace guard installed from {path}", flush=True)


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py): a denoise bucket every 2048 rows."""
    ladder, sp, step = getattr(pipeline, "bucket_ladder", None), getattr(pipeline, "sp_factor", None), 2048
    if not ladder or not sp or step % (sp * 32):
        print(f"[t720] dense ladder skipped (ladder {ladder}, sp {sp})", flush=True)
        return
    top = min(131072, ladder[-1])
    extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t720] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


def _cover_crop(img):
    """sulphur ltx_server/h3.py cover_crop: scale to cover the canvas, then centre-crop."""
    import math

    from PIL import Image

    if img.size == (WIDTH, HEIGHT):
        return img
    scale = max(WIDTH / img.width, HEIGHT / img.height)
    new_w, new_h = max(WIDTH, math.ceil(img.width * scale)), max(HEIGHT, math.ceil(img.height * scale))
    x, y = (new_w - WIDTH) // 2, (new_h - HEIGHT) // 2
    return img.resize((new_w, new_h), Image.LANCZOS).crop((x, y, x + WIDTH, y + HEIGHT))


def _conditioning(case, mode):
    """(prompt, pipeline kwargs) for one clip, as sulphur's H3 generate() builds them."""
    from PIL import Image

    if mode == "t2v":
        return case["t2v"], {}
    kw = {k: _cover_crop(Image.open(CASES_DIR / case[role]).convert("RGB")) for k, role in (("image", "first"), ("last_image", "last"))}
    return case["fl2v"], kw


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
    if save:  # outside every timed region
        np.save(OUT / f"{tag}.video.npy", video)
        np.save(OUT / f"{tag}.audio.npy", audio)
    (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(
        f"[t720] gen {tag}: wall {wall:.2f}s | "
        + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
        + " | steps "
        + " ".join(f"{s:.3f}" for s in steps)
        + f" | video {rec['video_sha256'][:10]}",
        flush=True,
    )
    del out, video, audio
    return rec


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t720_arm(mesh_device):
    import models.tt_dit.utils.tensor as tensor_utils
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    print(f"[t720] tree {tensor_utils.__file__}", flush=True)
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
    block = pipeline._transformer.transformer_blocks[0]
    env = {f: os.environ.get(f) for f in ("MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_QKV_MM_FIDELITY")}
    print(
        f"[t720] fidelity: ring SDPA {block.attn.sdpa_matmul_fidelity} (exp ring path {block.attn.use_exp_ring_sdpa}), "
        f"FF up {block.ff1_compute_kernel_config.math_fidelity}, to_qkv {block.attn.qkv_compute_kernel_config.math_fidelity}, "
        f"FF down {block.mm_compute_kernel_config.math_fidelity} | env {env}",
        flush=True,
    )
    _serving_guard(pipeline)
    _dense_ladder(pipeline)
    load_s = time.perf_counter() - t
    print(f"[t720] pipeline built in {load_s:.1f}s", flush=True)

    # per mode: one warm clip (first of its shape: traces and kernels), then every case and seed
    plan = []
    for mode in MODES:
        plan.append((mode, CASES[0], 100, f"{mode}_warm", False))
        plan += [(mode, c, s, f"{mode}_{c}_s{s}", True) for c in CASES for s in SEEDS]
    done, last_wall, stopped = [], None, None
    try:
        for mode, case, seed, tag, save in plan:
            # a warm clip with a warm kernel cache takes under 40 s; 300 s here stopped job 756 before fl2v_warm
            need = (150 if SEEDS else 300) if not save else 1.5 * (last_wall or 12) + 45
            if not _room(need):
                stopped = f"no room for {tag}: need {need:.0f}s, {END - time.time():.0f}s left"
                print(f"[t720] {stopped}", flush=True)
                break
            prompt, kw = _conditioning(cases[case], mode)
            rec = _gen(pipeline, prompt, kw, seed, tag, save)
            last_wall = rec["wall_s"] if save else None
            done.append(tag)
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    (OUT / "summary.json").write_text(
        json.dumps({"load_s": round(load_s, 1), "done": done, "planned": [p[3] for p in plan], "stopped": stopped})
    )
    if stopped is None:
        (OUT / "complete").write_text("ok\n")
