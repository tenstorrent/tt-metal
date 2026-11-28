# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t959 landing e2e of the reworked H3 step cache with its switch unset (FastH3 #959): tt-project/t889/test_t889_batch.py
with the task names changed, so its clips compare with #889's on the commit this head is built on. Copied into the
tree snapshot's models/tt_dit/tests/models/minimax_h3/ for one broker job and removed after it; never committed to the code branch.
10Eros-Max H3 clips as sulphur serves them (4x8 ring mesh, l1_small 32768, 640 MiB trace region, t2va, yuv420, 8
forwards, 1344x768, 243 frames, bucketed and untraced, a denoise rung every 2048 rows), prompt ex1 t2v, one model load:
  default  no H3_SOL_* set (the dense ring, as job 927 of #857 ran it): seed 0 (saved), seeds 1 and 2
  sol      H3_SOL_ATTN=1 H3_SOL_TAU=1.13 (the sparse ring op the change touches): seed 0 (saved), seed 1
An arm's first clip of a process compiles its programs (`cold`: a valid video, not a timing sample); a later job
whose first clip of an arm is not its seed 0 runs an unrecorded seed-0 clip first. Each clip writes gen_<tag>.json
(wall, sections, per-step seconds, the "attention:" log lines, the count of sparse_ring_sdpa calls, video and audio
statistics) and sub_<tag>.npy (every 16th frame). Checked per clip: the video is not constant, the audio is finite,
the sparse op runs in every sol clip and in no default clip, the log names the attention the arm asks for.
Resumable: existing gen files are skipped; summary.json and clips.done are written when nothing is left.
"""
import json
import os
import signal
import socket
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.pipelines.events import DenoiseStep, SectionEnd, SectionStart
from models.tt_dit.utils.test import ring_params

_term = []


def _on_term(signum, frame):  # the job's time limit: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ["T959_OUT"])
CASES = Path(os.environ["T959_CASES"])
END = float(os.environ.get("T959_END", "0"))  # epoch by which the last clip must have ended (0: no guard)
JOB = str(os.getpid())
HEIGHT, WIDTH, STEPS, FRAMES = 768, 1344, 9, 243  # 9 sigmas = the 8 forwards sulphur serves
SOL_ENV = ("H3_SOL_ATTN", "H3_SOL_TAU")
ARMS = {"default": {}, "sol": {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13"}}
PLAN = [("default", 0, True), ("default", 1, False), ("default", 2, False), ("sol", 0, True), ("sol", 1, False)]
SPARSE = {"calls": 0, "counted": False}

# sulphur's open_mesh: ring_params (default fabric router config) + these two.
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py): a denoise bucket every 2048 rows."""
    ladder, step = pipeline.bucket_ladder, 2048
    assert pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length
    extra = {r for r in range(step * -(-ladder[0] // step), min(131072, ladder[-1]) + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t959] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


def _count_sparse_calls():
    original = ttnn.transformer.sparse_ring_sdpa

    def counted(*args, **kwargs):
        SPARSE["calls"] += 1
        return original(*args, **kwargs)

    try:
        ttnn.transformer.sparse_ring_sdpa = counted
        SPARSE["counted"] = ttnn.transformer.sparse_ring_sdpa is counted
    except Exception as e:  # a read-only namespace: the log lines and the step times are the evidence then
        print(f"[t959] sparse_ring_sdpa calls are not counted: {e}", flush=True)


def _host_state():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    free = lambda key: round(int(mem[key].split()[0]) / 2**20, 1)
    return {"load1": round(os.getloadavg()[0], 1), "mem_free_gb": free("MemFree"), "mem_avail_gb": free("MemAvailable")}


def _gen(pipeline, prompt, arm, seed, tag, save, cold):
    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    for var in SOL_ENV:
        os.environ.pop(var, None)
    os.environ.update(ARMS[arm])
    ev, lines = [], []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]), level="INFO", filter=lambda r: "attention:" in r["message"]
    )
    SPARSE["calls"] = 0
    started = time.time()
    t0 = time.perf_counter()
    try:
        out = pipeline(
            prompt, num_frames=FRAMES, height=HEIGHT, width=WIDTH, seed=seed, num_inference_steps=STEPS, on_event=on_event
        )
    finally:
        wall = time.perf_counter() - t0
        logger.remove(sink)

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
    video = out.video.numpy() if isinstance(out.video, torch.Tensor) else np.asarray(out.video)
    sub = np.ascontiguousarray(video[::16])
    audio = torch.as_tensor(out.audio[0]).float()
    rec = {"tag": tag, "arm": arm, "seed": seed, "frames": FRAMES, "cold": cold, "wall_s": round(wall, 4)}
    rec.update(sections=sections, steps=steps, log=lines, job=JOB, host=socket.gethostname().split(".")[0])
    rec.update(started=round(started, 1), sparse_calls=SPARSE["calls"] if SPARSE["counted"] else None)
    rec["video"] = {"shape": list(video.shape), "dtype": str(video.dtype), "mean": round(float(sub.mean()), 3)}
    rec["video"]["std"] = round(float(sub.std()), 3)
    rec["audio"] = {"shape": list(audio.shape), "finite": bool(torch.isfinite(audio).all()), "std": float(audio.std())}
    rec.update(_host_state())
    print(
        f"[t959] gen {tag}{' (cold)' if cold else ''}: wall {wall:.2f}s | "
        + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
        + " | steps "
        + " ".join(f"{s:.3f}" for s in steps)
        + f" | sparse calls {rec['sparse_calls']} | {lines}",
        flush=True,
    )
    assert len(steps) == STEPS - 1, f"{tag}: {len(steps)} forwards"
    assert video.ndim == 3 and video.shape[0] > 0 and rec["video"]["std"] > 2.0, f"{tag}: video {rec['video']}"
    assert rec["audio"]["finite"] and rec["audio"]["std"] > 0, f"{tag}: audio {rec['audio']}"
    joined = " ".join(lines)
    if arm == "sol":
        assert "attention: dense ring" not in joined, f"{tag}: {lines}"
        assert not cold or "attention: Sol-Attn (tau 1.13" in joined, f"{tag}: {lines}"
    else:
        assert "Sol-Attn" not in joined, f"{tag}: {lines}"
    if SPARSE["counted"]:
        assert (SPARSE["calls"] > 0) == (arm == "sol"), f"{tag}: {SPARSE['calls']} sparse_ring_sdpa calls"
    if tag.startswith("warmup"):
        return rec
    np.save(OUT / f"sub_{tag}.npy", sub)
    if save:  # outside every timed region
        tmp = OUT / f"{tag}.part.mp4"
        export_video_audio_yuv(
            out.video, str(tmp), fps=out.fps, audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
        )
        tmp.rename(OUT / f"{tag}.mp4")
        rec["mp4"] = f"{tag}.mp4"
    return rec


def _summary():
    recs = [json.loads((OUT / f"gen_{arm}_s{seed}.json").read_text()) for arm, seed, _ in PLAN]
    out = {}
    for arm in ARMS:
        warm = [r for r in recs if r["arm"] == arm and not r["cold"]]
        steady = [1e3 * float(np.mean(r["steps"][1:])) for r in warm]
        out[arm] = {
            "warm_clips": [r["tag"] for r in warm],
            "steady_step_ms": [round(s, 1) for s in steady],
            "steady_step_ms_mean": round(float(np.mean(steady)), 1) if steady else None,
            "first_step_s": [r["steps"][0] for r in warm],
            "denoise_s": [r["sections"].get("denoising") for r in warm],
            "wall_s": [r["wall_s"] for r in warm],
            "sparse_calls": [r["sparse_calls"] for r in recs if r["arm"] == arm],
        }
    for seed in (0, 1):  # how far the sparse clip is from the dense one of the same seed (it is an approximation)
        a, b = OUT / f"sub_default_s{seed}.npy", OUT / f"sub_sol_s{seed}.npy"
        if a.exists() and b.exists():
            x, y = np.load(a).astype(np.float64), np.load(b).astype(np.float64)
            if x.shape == y.shape:
                out[f"psnr_sol_vs_default_s{seed}"] = round(float(10 * np.log10(255.0**2 / max(((x - y) ** 2).mean(), 1e-12))), 2)
    return out


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t959_eros(mesh_device):
    import models.tt_dit.utils.tensor as tensor_utils
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(arm, seed, save) for arm, seed, save in PLAN if not (OUT / f"gen_{arm}_s{seed}.json").exists()]
    if not todo:
        (OUT / "summary.json").write_text(json.dumps(_summary(), indent=1))
        (OUT / "clips.done").write_text("ok\n")
        print("[t959] nothing left", flush=True)
        return
    assert not [k for k in os.environ if k.startswith("H3_SOL_")], "the job starts with no H3_SOL_* set"
    prompt = json.loads((CASES / "cases.json").read_text())["ex1"]["t2v"]
    print(f"[t959] tree {tensor_utils.__file__}", flush=True)
    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"
    submesh = mesh_device.create_submesh(ttnn.MeshShape(4, 8))
    _count_sparse_calls()

    t = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=submesh,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    load_s = time.perf_counter() - t
    info = {"job": JOB, "load_s": round(load_s, 1), "sparse_calls_counted": SPARSE["counted"]}
    info["env"] = {k: v for k, v in os.environ.items() if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}
    (OUT / f"load_{JOB}.json").write_text(json.dumps(info, indent=1))
    print(f"[t959] load {json.dumps(info)}", flush=True)
    _dense_ladder(pipeline)

    warmed, done, stopped = set(), 0, None
    try:
        pipeline.release_traces()
        for arm, seed, save in todo:
            cold = arm not in warmed
            if END > 0 and time.time() + (130 if cold else 45) > END:
                stopped = f"no room for {arm}_s{seed}, {END - time.time():.0f}s left"
                break
            if cold and seed != 0:  # this job's first clip of the arm is a timed one: compile on an unrecorded clip
                _gen(pipeline, prompt, arm, 0, f"warmup_{arm}_{JOB}", False, True)
                warmed.add(arm)
                cold = False
                if END > 0 and time.time() + 45 > END:
                    stopped = f"no room for {arm}_s{seed} after its warm-up, {END - time.time():.0f}s left"
                    break
            rec = _gen(pipeline, prompt, arm, seed, f"{arm}_s{seed}", save, cold)
            warmed.add(arm)
            (OUT / f"gen_{arm}_s{seed}.json").write_text(json.dumps(rec, indent=1))
            done += 1
    finally:
        for var in SOL_ENV:
            os.environ.pop(var, None)
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    if stopped:
        print(f"[t959] {stopped}", flush=True)
    else:
        summary = _summary()
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
        (OUT / "clips.done").write_text("ok\n")
        print(f"[t959] summary {json.dumps(summary)}", flush=True)
    print(f"[t959] done {done} clips this job; stopped: {stopped}", flush=True)
