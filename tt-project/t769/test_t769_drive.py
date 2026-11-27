# t769 e2e driver (FastH3 #769, user #971): 10Eros-Max H3 clips as sulphur serves them (4x8 ring mesh, l1_small
# 32768, 640 MiB trace region, t2va, yuv420, 8 steps, 1344x768, bucketed and untraced, a denoise rung every 2048
# rows), one arm per job; the arm is the environment run769.sh sets (MINIMAX_H3_AGMM_MODE, the FF up / to_qkv
# fidelity flags), read when the transformer is built. From tt-project/t720/test_t720_drive.py. Clips: sulphur's cases ex1 and ex2 as
# t2v and fl2v. Each clip writes gen_<tag>.json (wall, sections, per-step seconds) and, with T769_SAVE=1, an mp4.
# Resumable: a clip whose gen_<tag>.json exists is skipped. T769_DIAG=1: no clips, one warm and one timed t2v
# generation with every cross-chip linear synchronized and timed, into diag.json.
# Copied into the tree's models/tt_dit/tests/models/minimax_h3/ for one job and removed after it.
import json
import os
import signal
import time
from pathlib import Path

import pytest

import ttnn
from models.tt_dit.pipelines.events import DenoiseStep, SectionEnd, SectionStart
from models.tt_dit.utils.test import ring_params

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T769_OUT", "/tmp/t769"))
CASES_DIR = Path(os.environ.get("T769_CASES", "/home/smarton/fasth3/data/t769/cases"))
MODES = [m for m in os.environ.get("T769_MODES", "t2v,fl2v").split(",") if m.strip()]
CASES = [c for c in os.environ.get("T769_CASE_NAMES", "ex1,ex2").split(",") if c.strip()]
SEEDS = [int(s) for s in os.environ.get("T769_SEEDS", "0,1,2,3,4").split(",") if s.strip()]
END = float(os.environ.get("T769_END", "0"))  # epoch by which the job must have ended (0: no guard)
SAVE = os.environ.get("T769_SAVE", "0") == "1"
DIAG_ON = os.environ.get("T769_DIAG", "0") == "1"
FRAMES = int(os.environ.get("T769_FRAMES", "243"))
HEIGHT, WIDTH, STEPS = 768, 1344, 9  # 9 sigmas = the 8 forwards sulphur serves

# sulphur's open_mesh: ring_params (default fabric router config) + these two.
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]

DIAG = {"on": False, "calls": {}}
# (class, in features, out features) of the DiT block's cross-chip matmuls; ff1 packs [gate | up].
OPS = {
    ("col", 5376, 21504): "to_qkv",
    ("col", 5376, 28672): "ff_up",
    ("col", 7168, 5376): "to_out",
    ("row", 14336, 5376): "ff_down",
}


def _timed(kind, fn):
    def wrapper(self, *args, **kwargs):
        if not DIAG["on"]:
            return fn(self, *args, **kwargs)
        key = (kind, getattr(self, "in_features", 0), getattr(self, "out_features", 0))
        ttnn.synchronize_device(self.mesh_device)
        t = time.perf_counter()
        out = fn(self, *args, **kwargs)
        ttnn.synchronize_device(self.mesh_device)
        DIAG["calls"].setdefault(OPS.get(key, f"other_{kind}_{key[1]}x{key[2]}"), []).append(
            (time.perf_counter() - t) * 1e3
        )
        return out

    return wrapper


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py): a denoise bucket every 2048 rows."""
    ladder, step = pipeline.bucket_ladder, 2048
    assert pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length
    extra = {r for r in range(step * -(-ladder[0] // step), min(131072, ladder[-1]) + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t769] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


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
    kw = {
        k: _cover_crop(Image.open(CASES_DIR / case[role]).convert("RGB"))
        for k, role in (("image", "first"), ("last_image", "last"))
    }
    return case["fl2v"], kw


def _gen(pipeline, prompt, kw, seed, tag, save):
    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    ev = []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), time.perf_counter()))

    t0 = time.perf_counter()
    out = pipeline(
        prompt,
        num_frames=FRAMES,
        height=HEIGHT,
        width=WIDTH,
        seed=seed,
        num_inference_steps=STEPS,
        on_event=on_event,
        **kw,
    )
    wall = time.perf_counter() - t0

    sections, open_, steps, last = {}, {}, [], None
    for kind, name, t in ev:
        if kind == SectionStart.__name__:
            open_[name] = t
            if name == "denoising":
                last = t
        elif kind == SectionEnd.__name__ and name in open_:
            sections[name] = round(t - open_.pop(name), 4)
        elif kind == DenoiseStep.__name__ and last is not None:
            steps.append(round(t - last, 4))
            last = t
    rec = {"tag": tag, "seed": seed, "frames": FRAMES, "wall_s": round(wall, 4), "sections": sections, "steps": steps}
    if save:  # outside every timed region
        mp4 = OUT / f"{tag}.mp4"
        tmp = OUT / f"{tag}.part.mp4"
        audio = Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
        export_video_audio_yuv(out.video, str(tmp), fps=out.fps, audio=audio)
        tmp.rename(mp4)
        rec["mp4"] = str(mp4)
    if not tag.endswith("_warm"):
        (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(
        f"[t769] gen {tag}: wall {wall:.2f}s | "
        + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
        + " | steps "
        + " ".join(f"{s:.3f}" for s in steps),
        flush=True,
    )
    del out
    return rec


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


def _program(pins):
    if not pins:
        return "table"
    out = {}
    for name, pin in pins.items():
        c = pin.matmul_config
        out[name] = (
            f"{c.M_block_size},{c.K_block_size},{c.N_block_size} sb {c.subblock_h}x{c.subblock_w} "
            f"transposed {pin.transpose_core_grid} fp32 {pin.compute_kernel_config.fp32_dest_acc_en}"
        )
    return out


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t769_arm(mesh_device):
    import models.tt_dit.utils.tensor as tensor_utils
    from models.tt_dit.layers.linear import ColParallelLinear, RowParallelLinear
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    print(f"[t769] tree {tensor_utils.__file__}", flush=True)
    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"
    submesh = mesh_device.create_submesh(ttnn.MeshShape(4, 8))
    if DIAG_ON:
        ColParallelLinear.forward = _timed("col", ColParallelLinear.forward)
        RowParallelLinear.forward = _timed("row", RowParallelLinear.forward)
        RowParallelLinear.forward_fused_addcmul = _timed("row", RowParallelLinear.forward_fused_addcmul)
    t = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=submesh,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    block = pipeline._transformer.transformer_blocks[0]
    arm = {
        "ff1_pins": _program(block._ff1_pins),
        "qkv_pins": _program(block.attn._qkv_pins),
        "ff_up_fidelity": str(block.ff1_compute_kernel_config.math_fidelity),
        "qkv_fidelity": str(block.attn.qkv_compute_kernel_config.math_fidelity),
        "ff_down_fidelity": str(block.mm_compute_kernel_config.math_fidelity),
        "sdpa_fidelity": str(block.attn.sdpa_matmul_fidelity),
        "blocks": len(pipeline._transformer.transformer_blocks),
        "persistent_ccl_buffers": pipeline.use_persistent_ccl_buffers,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("MINIMAX_H3_", "H3_"))},
    }
    load_s = time.perf_counter() - t
    print(f"[t769] arm {json.dumps(arm)}", flush=True)
    print(f"[t769] pipeline built in {load_s:.1f}s", flush=True)
    (OUT / "arm.json").write_text(json.dumps(arm, indent=1))
    _dense_ladder(pipeline)

    if DIAG_ON:
        prompt, kw = _conditioning(cases[CASES[0]], "t2v")
        try:
            _gen(pipeline, prompt, kw, 100, "diag_warm", False)  # compiles every program
            DIAG["on"] = True
            rec = _gen(pipeline, prompt, kw, 0, "diag", False)
            DIAG["on"] = False
        finally:
            pipeline.release_traces()
        ttnn.synchronize_device(submesh)
        forwards = STEPS - 1
        ops = {k: {"calls": len(v), "ms_per_step": round(sum(v) / forwards, 2)} for k, v in DIAG["calls"].items()}
        (OUT / "diag.json").write_text(json.dumps({"frames": FRAMES, "gen": rec, "ops": ops, "arm": arm}, indent=1))
        print(f"[t769] diag {json.dumps(ops)}", flush=True)
        (OUT / "complete").write_text("ok\n")
        return

    # per mode: one warm clip (first of its shape: traces and kernels), then every case and seed not yet done
    done, last_wall, stopped = [], None, None
    try:
        for mode in MODES:
            plan = [(c, s, f"{mode}_{c}_s{s}") for c in CASES for s in SEEDS]
            plan = [p for p in plan if not (OUT / f"gen_{p[2]}.json").exists()]
            if not plan:
                continue
            if not _room(150):
                stopped = f"no room for {mode}_warm, {END - time.time():.0f}s left"
                break
            pipeline.release_traces()  # a new rung allocates: drop the audio trace, as sulphur's guard does
            prompt, kw = _conditioning(cases[CASES[0]], mode)
            _gen(pipeline, prompt, kw, 100, f"{mode}_warm", False)
            for case, seed, tag in plan:
                need = 1.5 * (last_wall or 20) + 45
                if not _room(need):
                    stopped = f"no room for {tag}: need {need:.0f}s, {END - time.time():.0f}s left"
                    break
                prompt, kw = _conditioning(cases[case], mode)
                last_wall = _gen(pipeline, prompt, kw, seed, tag, SAVE)["wall_s"]
                done.append(tag)
            if stopped:
                break
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    if stopped:
        print(f"[t769] {stopped}", flush=True)
    else:
        (OUT / "complete").write_text("ok\n")
    print(f"[t769] done {len(done)} clips this job; stopped: {stopped}", flush=True)
