# t940 driver (FastH3 #940, user msg #1346): Mystic Full clips (v1nm.safetensors: the MysticXXX LoRA fused at 0.75
# into 10Eros-Max v1.0 Non-Turbo) as sulphur serves mode h3-10eros-max-mystic-nt, the Non-Turbo's recipe
# (4x8 ring mesh, l1_small 32768, 640 MiB trace region, task t2va for text and image jobs, yuv420,
# num_inference_steps 50, 1344x768, bucketed and untraced, a denoise rung every 2048 rows, no guidance argument, the
# prompt as written), with the step cache (MINIMAX_H3_STEP_CACHE, read per denoise) set per clip.
# From tt-project/t932/drive_t932.py; the cache's report is read as t959's drive959.py reads it (the shared DBCache).
# One test, one clip length a job: text clips first, then image clips (first and last frame). Each prompt and seed
# runs its arms back to back; odd seeds run them in reverse, so no arm always follows the other. Per mode a job first
# runs two untimed clips: 4 steps with the cache off, then 50 steps with every step after the first reused (the
# cache's ops, the 50-step schedule and the full decode). A job's first timed clip is flagged (first_in_job).
# Each clip writes gen_<tag>.json (wall, sections, per-step seconds, the cache's report, host load), <tag>.mp4 and
# <tag>.npy (the raw waveform, for sulphur's served export). Resumable: a clip whose gen_<tag>.json exists is skipped.
# Copied into the snapshot's models/tt_dit/tests/models/minimax_h3/ for one job.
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

OUT = Path(os.environ.get("T940_OUT", "/tmp/t940"))
CASES_DIR = Path(os.environ.get("T940_CASES", "/home/smarton/fasth3/data/t769/cases"))
END = float(os.environ.get("T940_END", "0"))  # epoch by which the job must have ended (0: no guard)
FRAMES = int(os.environ.get("T940_FRAMES", "158"))
STEPS = 50  # sulphur's h3.FULL_STEPS, passed as num_inference_steps
CAREFUL = "0.06276"  # task 774's careful threshold
HEIGHT, WIDTH, WARM_STEPS = 768, 1344, 4
CACHE_ENV = "MINIMAX_H3_STEP_CACHE"
ALWAYS = "1e9"  # a threshold that reuses every step after the first

# (mode, case, seed, arms): both prompts in each mode, 5 seeds a mode
PLAN = [("t2v", "ex1" if s % 2 == 0 else "ex2", s, ("off", CAREFUL)) for s in range(5)]
PLAN += [("fl2v", "ex2" if s % 2 == 0 else "ex1", s, ("off", CAREFUL)) for s in range(5)]

# T940_CAM=1: the camera-motion check of a default-on head (user msg 1532: static background under camera motion).
# Text clips only, on two prompts that move the camera past a static background; arm `off` sets the switch to 0
# (on such a head an unset switch is the default, not dense) and arm `default` leaves it unset.
CAM = os.environ.get("T940_CAM") == "1"
CAM_CASES = {
    "cam1": {
        "t2v": "A slow, steady camera pan from left to right along a quiet old-town street at midday. Stone "
        "facades, painted shop signs with clear lettering, a red postbox, wrought-iron balconies and parked "
        "bicycles slide across the frame as the camera keeps panning at an even speed. A young woman in a yellow "
        "raincoat stands still by a doorway, reading a paper map. Nothing else moves. Soft street ambience and a "
        "distant church bell."
    },
    "cam2": {
        "t2v": "A smooth sideways tracking shot: the camera travels alongside a woman in a green coat as she walks "
        "at an even pace past a row of market stalls in front of a brick wall. Wooden crates of fruit, hand-written "
        "price signs, striped awnings and the brick wall glide past behind her while the camera keeps moving with "
        "her. Bright overcast daylight, footsteps on cobblestones, a quiet market murmur."
    },
}
if CAM:
    PLAN = [("t2v", "cam1" if s % 2 == 0 else "cam2", s, ("off", "default")) for s in range(5)]

# sulphur's open_mesh: ring_params (default fabric router config) + these two.
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]

REPORTS = []


def _capture_reports():
    """The pipeline releases its DBCache after each cached denoise: keep what it held then."""
    from models.tt_dit.utils import dbcache_runner

    release = dbcache_runner.DBCache.release

    def wrapper(self):
        rec = {"cached_steps": [], "diffs": {}}
        try:  # a failing read must not fail the clip
            rec["cached_steps"] = [int(s) for s in self.cached_steps]
            rec["threshold"] = float(self.config.residual_diff_threshold)
            rec["diffs"] = {str(k): float(v) for k, v in self.diffs.items()}
        except Exception as e:
            rec["error"] = repr(e)
        REPORTS.append(rec)
        return release(self)

    dbcache_runner.DBCache.release = wrapper


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py): a denoise bucket every 2048 rows."""
    ladder, step = pipeline.bucket_ladder, 2048
    assert pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length
    extra = {r for r in range(step * -(-ladder[0] // step), min(131072, ladder[-1]) + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t940] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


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


def _host_state():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {"load1": round(os.getloadavg()[0], 1), "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1)}


def _gen(pipeline, prompt, kw, seed, tag, *, steps=STEPS, cache="off", save=True, extra=None):
    """One clip with the step cache at `cache`. Returns its record."""
    import numpy as np
    import torch

    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    value = {"off": "0" if CAM else None, "default": None}.get(cache, cache)
    if value is None:
        os.environ.pop(CACHE_ENV, None)
    else:
        os.environ[CACHE_ENV] = value
    REPORTS.clear()
    ev = []
    host = _host_state()  # before the clip: the load it ran under

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), time.perf_counter()))

    t0 = time.perf_counter()
    out = pipeline(
        prompt,
        num_frames=FRAMES,
        height=HEIGHT,
        width=WIDTH,
        seed=seed,
        num_inference_steps=steps,
        on_event=on_event,
        **kw,
    )
    wall = time.perf_counter() - t0
    os.environ.pop(CACHE_ENV, None)

    sections, open_, times, last = {}, {}, [], None
    for kind, name, t in ev:
        if kind == SectionStart.__name__:
            open_[name] = t
            if name == "denoising":
                last = t
        elif kind == SectionEnd.__name__ and name in open_:
            sections[name] = round(t - open_.pop(name), 4)
        elif kind == DenoiseStep.__name__ and last is not None:
            times.append(round(t - last, 4))
            last = t
    rec = {"tag": tag, "seed": seed, "frames": FRAMES, "num_inference_steps": steps, "cache": cache, "host": host}
    rec.update({"wall_s": round(wall, 4), "sections": sections, "steps": times, **(extra or {})})
    line = f"[t940] gen {tag}: cache {cache} wall {wall:.2f}s | " + " ".join(
        f"{k} {v:.2f}" for k, v in sections.items()
    )
    reused = set()
    if cache != "off":
        if not REPORTS:
            print(f"[t940] gen {tag}: NO step cache report, the cache did not run", flush=True)
            rec["no_report"] = True
        else:
            report = REPORTS[-1]
            reused = set(report["cached_steps"])
            rec["report"] = report
            rec["reused"] = len(reused)
    # steps[0] also holds the loop's preamble: leave it out of the computed mean
    computed = [s for i, s in enumerate(times) if i not in reused and i > 0]
    again = [s for i, s in enumerate(times) if i in reused]
    rec["computed_step_s"] = round(float(np.mean(computed)), 4) if computed else None
    rec["reused_step_s"] = round(float(np.mean(again)), 4) if again else None
    line += f" | reused {len(reused)}/{len(times)} computed {rec['computed_step_s']} reused {rec['reused_step_s']} s/step"
    if save:  # outside every timed region
        mp4, tmp = OUT / f"{tag}.mp4", OUT / f"{tag}.part.mp4"
        audio = Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
        export_video_audio_yuv(out.video, str(tmp), fps=out.fps, audio=audio)
        np.save(OUT / f"{tag}.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
        tmp.rename(mp4)
        rec.update({"mp4": str(mp4), "fps": out.fps, "sampling_rate": out.sampling_rate})
        (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(line + f" | first step {times[0] if times else None}", flush=True)
    del out
    return rec


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


def _pipeline(mesh_device):
    import models.tt_dit.utils.tensor as tensor_utils
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[t940] tree {tensor_utils.__file__}", flush=True)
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
    arm = {
        "blocks": len(pipeline._transformer.transformer_blocks),
        "transformer_file": str(pipeline.transformer_file),
        "sdpa_fidelity": str(block.attn.sdpa_matmul_fidelity),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("MINIMAX_H3_", "H3_", "T940_"))},
    }
    print(f"[t940] arm {json.dumps(arm)}", flush=True)
    print(f"[t940] pipeline built in {time.perf_counter() - t:.1f}s", flush=True)
    (OUT / "arm.json").write_text(json.dumps(arm, indent=1))
    _dense_ladder(pipeline)
    _capture_reports()
    return pipeline, submesh


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t940(mesh_device):
    pipeline, submesh = _pipeline(mesh_device)
    cases = {**json.loads((CASES_DIR / "cases.json").read_text()), **CAM_CASES}
    done, stopped, first = [], None, True
    try:
        for mode in ("t2v", "fl2v"):
            clips = []
            for m, case, seed, arms in PLAN:
                order = arms if seed % 2 == 0 else arms[::-1]
                clips += [(case, seed, a, f"{m}_{case}_s{seed}_{a}") for a in order if m == mode]
            walls = {}  # clips of earlier jobs say how long an arm takes
            for _, _, a, tag in clips:
                if (OUT / f"gen_{tag}.json").exists():
                    walls[a] = max(walls.get(a, 0), json.loads((OUT / f"gen_{tag}.json").read_text())["wall_s"])
            clips = [c for c in clips if not (OUT / f"gen_{c[3]}.json").exists()]
            if not clips:
                continue
            if not _room(150):
                stopped = f"no room for {mode}_warm, {END - time.time():.0f}s left"
                break
            pipeline.release_traces()  # a new rung allocates: drop the audio trace, as sulphur's guard does
            prompt, kw = _conditioning(cases["ex1"], mode)
            warm = _gen(pipeline, prompt, kw, 100, f"{mode}_warm", steps=WARM_STEPS, cache="off", save=False)
            _gen(pipeline, prompt, kw, 100, f"{mode}_cache_warm", cache=ALWAYS, save=False)
            dense = sum(warm["steps"][1:]) / max(1, len(warm["steps"]) - 1)
            for case, seed, arm, tag in clips:
                need = 1.15 * (walls.get(arm) or walls.get("off") or (STEPS * dense + 15)) + 25
                if not _room(need):
                    stopped = f"no room for {tag}: need {need:.0f}s, {END - time.time():.0f}s left"
                    break
                prompt, kw = _conditioning(cases[case], mode)
                extra = {"mode": mode, "case": case, "first_in_job": first, "job": os.environ.get("T940_JOB")}
                walls[arm] = _gen(pipeline, prompt, kw, seed, tag, cache=arm, extra=extra)["wall_s"]
                first = False
                done.append(tag)
            if stopped:
                break
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    if stopped:
        print(f"[t940] {stopped}", flush=True)
    else:
        (OUT / "complete").write_text("ok\n")
    print(f"[t940] done {len(done)} clips this job; stopped: {stopped}", flush=True)
