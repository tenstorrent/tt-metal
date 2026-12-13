# t1768 driver: HyperFlow 8 forwards, reference-to-video as the serving project sends its sheet case (the sheet as the
# one reference picture, then the start picture as the anchored first frame; no negative prompt), 10 s 1344x768,
# seeds 44, 42, 43, on a tree at the ltx-rt tip. No pin, luma fit or encode of the serving host is applied. It reads the mean luma of every decoded frame (raw frames, before any encode) with the
# formula of tt-project/t1659/read1659.py: full-range luma = (Y - 16) / (219/255), mean over the frame less a 16 px
# border. Rule: tt-project/t1768/RULE.txt. No time is reported: the wall of a clip is used only to fit the job's budget.
#
# Resumable: one row per seed in results.jsonl and a `done` file per seed; a missing weight leaf is converted and
# written here (no guard), so the first job on a box with an empty cache may end after the load with no clip.
# Env: T1768_ROOT (out dir), T1768_IN (sheet.jpg, first.jpg, prompt_h3.txt), T1768_ADAPTER, T1768_SEEDS, T1768_FRAMES,
#      T1768_DEADLINE (epoch seconds; 0: none), T1768_ARM, T1768_SHA.
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401  (the build's library must load before the pipeline's modules)
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1768_ROOT"])
IN = Path(os.environ["T1768_IN"])
ADAPTER = os.environ["T1768_ADAPTER"]
SEEDS = [int(s) for s in os.environ.get("T1768_SEEDS", "44,42,43").split(",")]
FRAMES = int(os.environ.get("T1768_FRAMES", "243"))
DEADLINE = float(os.environ.get("T1768_DEADLINE", "0") or 0)
ARM = os.environ.get("T1768_ARM", "tip")
SHA = os.environ.get("T1768_SHA", "")
W, H, B = 1344, 768, 16
G = 219.0 / 255.0
FORWARDS = 8
D2 = [0, 2, 8, 24, 60, 120] if FRAMES > 121 else [0, 2, 8, 24, 60, 96]
FIRST_CLIP_S = 200.0  # a guess for the first clip of a process (it also compiles); only for fitting the budget
SWITCHES = ("MINIMAX_H3_DIT_FSDP", "MINIMAX_H3_DYNAMIC_LENGTH", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_PROMPT_REUSE",
            "MINIMAX_H3_LORA_STRENGTH", "MINIMAX_H3_VIDEO_SHIFT", "MINIMAX_H3_AUDIO_SHIFT", "H3_SOL_ATTN", "LTX_TRACED",
            "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM")


class Stop(Exception):
    pass


def _append(name, row):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(row) + "\n")


def _left():
    return None if not DEADLINE else DEADLINE - time.time()


def _stop_asked():
    return (ROOT / "stop").exists()


def _read(frames):
    """frames: (n, H*3/2, W) uint8 planar yuv420. Mean luma of every frame: whole, highlights, shadows, still."""
    n = frames.shape[0]
    y0 = (frames[0, :H].astype(np.float64) - 16.0) / G
    i0 = y0[B:-B, B:-B]
    hi, lo = i0 >= np.percentile(i0, 80), i0 <= np.percentile(i0, 20)
    whole, his, los = [], [], []
    sub = list(range(0, n, 4))
    stack = np.empty((len(sub), H - 2 * B, W - 2 * B), dtype=np.float32)
    for i in range(n):
        y = ((frames[i, :H].astype(np.float64) - 16.0) / G)[B:-B, B:-B]
        whole.append(float(y.mean()))
        his.append(float(y[hi].mean()))
        los.append(float(y[lo].mean()))
        if i % 4 == 0:
            stack[i // 4] = y - y.mean()  # the frame's own level is taken out: a pixel is still if only that moves
    still = stack.std(axis=0) < 2.0
    share = float(still.mean())
    stills = []
    if share >= 0.02:
        for i in range(n):
            y = ((frames[i, :H].astype(np.float64) - 16.0) / G)[B:-B, B:-B]
            stills.append(float(y[still].mean()))
    r3 = lambda a: [round(v, 3) for v in a]  # noqa: E731
    return {"whole": r3(whole), "hi": r3(his), "lo": r3(los), "still": r3(stills), "still_share": round(share, 4)}


def _rgb(frame):
    """One planar yuv420 frame (BT.601, tv range) to RGB uint8, for a look at the frame."""
    y = frame[:H].astype(np.float32)
    u = frame[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128.0
    v = frame[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128.0
    c = (y - 16.0) * (255.0 / 219.0)
    k = 255.0 / 224.0
    rgb = np.stack([c + 1.402 * k * v, c - 0.344136 * k * u - 0.714136 * k * v, c + 1.772 * k * u], axis=-1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    todo = [s for s in SEEDS if not (ROOT / f"s{s}" / "done").exists()]
    if not todo:
        (ROOT / "done").write_text("all seeds\n")
        return
    prompt = (IN / "prompt_h3.txt").read_text().strip()
    sheet = Image.open(IN / "sheet.jpg").convert("RGB")
    first = Image.open(IN / "first.jpg").convert("RGB")
    a = np.asarray(sheet).astype(np.float64)
    sheet_luma = float((0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).mean())
    t0 = time.time()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae"),
        task="ref2va", vae_output_type="yuv420", warmup=False, lora_path=ADAPTER, lora_strength=1.0,
        video_shift=12.0, audio_shift=3.0, dit_fsdp=True)
    pipeline._warming_audio_trace, pipeline.trace_audio = True, False  # the audio decode runs eagerly (as task 1524)
    setup = {"kind": "load", "arm": ARM, "tree": SHA, "adapter": ADAPTER, "pipeline": type(pipeline).__name__,
             "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "task": str(getattr(pipeline, "task", "?")),
             "video_shift": getattr(pipeline, "video_shift", None), "dit_fsdp": getattr(pipeline, "dit_fsdp", None),
             "sheet_luma": round(sheet_luma, 2), "sheet_size": list(sheet.size), "first_size": list(first.size), "prompt_chars": len(prompt),
             "switches": {k: os.environ.get(k) for k in SWITCHES}}
    _append("setup.jsonl", setup)
    logger.info(f"T1768 loaded in {time.time() - t0:.0f} s: {json.dumps(setup)[:600]}")
    assert setup["hyperflow"], "the HyperFlow adapter did not load"
    assert setup["task"].endswith("ref2va"), setup["task"]
    (ROOT / "built").write_text(f"{SHA}\n")

    st = {}

    def on_event(ev):
        if type(ev).__name__ == "DenoiseStep":
            st["forwards"] = st.get("forwards", 0) + 1
            if _stop_asked():
                raise Stop()

    need = FIRST_CLIP_S
    for seed in todo:
        left = _left()
        if _stop_asked() or (left is not None and left < need):
            logger.info(f"T1768 stops before seed {seed}: {'stop asked' if _stop_asked() else f'{left:.0f} s left, {need:.0f} needed'}")
            (ROOT / "stopped").write_text(f"before seed {seed}\n")
            return
        d = ROOT / f"s{seed}"
        d.mkdir(parents=True, exist_ok=True)
        st.clear()
        t1 = time.time()
        try:
            result = pipeline(prompt, num_frames=FRAMES, height=H, width=W, seed=seed, num_inference_steps=FORWARDS + 1,
                              references=[MiniMaxH3Reference(image=sheet),
                                          MiniMaxH3Reference(image=first, anchor="first")], on_event=on_event)
        except Stop:
            (ROOT / "stopped").write_text(f"in seed {seed} after {st.get('forwards')} forwards\n")
            return
        wall = time.time() - t1
        need = wall * 1.3 + 25.0
        frames = np.ascontiguousarray(np.asarray(result.video))
        assert frames.dtype == np.uint8 and frames.shape[1:] == (H * 3 // 2, W), (frames.dtype, frames.shape)
        rows = _read(frames)
        frames.tofile(d / "frames.yuv")  # stays on the box
        picks = [i for i in D2 if i < frames.shape[0]] + [frames.shape[0] - 1]
        np.savez_compressed(d / "d2.npz", idx=np.array(picks), yuv=frames[picks])
        for i in picks:
            Image.fromarray(_rgb(frames[i])).save(d / f"f{i:03d}.png")
        w = rows["whole"]
        row = {"kind": "clip", "arm": ARM, "tree": SHA, "seed": seed, "frames": int(frames.shape[0]),
               "forwards": st.get("forwards"), "sheet_luma": round(sheet_luma, 2), "picks": picks,
               "whole_at": [w[i] for i in picks], "d24": round(w[24] - w[0], 3),
               "d_mid": round(w[picks[-2]] - w[0], 3), "d_last": round(w[-1] - w[0], 3), **rows}
        _append("results.jsonl", row)
        (d / "done").write_text("ok\n")
        logger.info(f"T1768 ROW arm {ARM} seed {seed}: forwards {row['forwards']}, luma at {picks} = {row['whole_at']}, "
                    f"frame 24 minus frame 0 {row['d24']:+.2f}, frame {picks[-2]} minus frame 0 {row['d_mid']:+.2f}")
        assert row["forwards"] == FORWARDS, f"{row['forwards']} forwards counted, {FORWARDS} expected"
    (ROOT / "done").write_text("all seeds\n")




@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1768(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
