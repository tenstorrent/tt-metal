# t1013 e2e driver (FastH3 #1013, user msg 1613): 10Eros-Max Non-Turbo clips as sulphur serves them (4x8 ring
# mesh, l1_small 32768, 640 MiB trace region, t2va, yuv420, num_inference_steps 50, 1344x768, bucketed and untraced, a
# denoise rung every 2048 rows) on the default-on commit's own code. From tt-project/t932/drive932e.py;
# new here: both arms of a seed run in one job.
# T1013_PLAN: mode:case:seed:arm,... Arms: `default` leaves MINIMAX_H3_STEP_CACHE unset (the tree's own default for
# that clip) and must reuse steps; `off` sets it to 0 and must build no cache; anything else is the variable's value.
# Each clip's gen_<tag>.json holds its wall, sections, per-step seconds, the host's load and free memory, and the
# cache's report when it ran (its config string names the threshold in force; reused steps; change per tested step).
# Resumable: a clip whose gen_<tag>.json exists is skipped.
# Copied into the tree's models/tt_dit/tests/models/minimax_h3/ for one job and removed after it.
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

import ttnn
from models.tt_dit.pipelines.events import DenoiseStep, SectionEnd, SectionStart
from models.tt_dit.utils.test import ring_params

sys.path.insert(0, os.environ.get("T1013_DIR", "/home/smarton/fasth3/tt-metal/tt-project/t1013"))
from fasth3_ab import host_state  # noqa: E402

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T1013_OUT", "/tmp/t1013"))
CASES_DIR = Path(os.environ.get("T1013_CASES", "/home/smarton/fasth3/data/t769/cases"))
PLAN = [tuple(p.split(":")) for p in os.environ.get("T1013_PLAN", "t2v:ex1:0:default").split(",") if p.strip()]
END = float(os.environ.get("T1013_END", "0"))  # epoch by which the job must have ended (0: no guard)
SAVE = os.environ.get("T1013_SAVE", "1") == "1"
FRAMES = int(os.environ.get("T1013_FRAMES", "158"))
STEPS = 50  # sulphur's h3.FULL_STEPS, passed as num_inference_steps
HEIGHT, WIDTH = 768, 1344
CACHE_ENV = "MINIMAX_H3_STEP_CACHE"
WARMUP = os.environ.get("T1013_WARMUP", "1") == "1"  # run the pipeline's warm-up before a process's clips
DENSE_STEP_S = 1.95 if FRAMES > 200 else 1.25  # blx04's dense step at 10 s (task 932: 1.73 text, 1.92 image) and 6 s
FIRST_EXTRA_S = 150 if FRAMES > 200 else 100  # a process's first clip: programs, AdaLN tables, the decode's trace

# sulphur's open_mesh: ring_params (default fabric router config) + these two.
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]

REPORTS = []


def _capture_reports():
    """Keep the step cache each denoise builds: its reused steps stay readable after the pipeline releases it."""
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    build = MiniMaxH3Pipeline._step_cache

    def wrapper(self, *args, **kwargs):
        out = build(self, *args, **kwargs)
        if out[0] is not None:
            REPORTS.append(out[0])
        return out

    MiniMaxH3Pipeline._step_cache = wrapper


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py): a denoise bucket every 2048 rows."""
    ladder, step = pipeline.bucket_ladder, 2048
    assert pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length
    extra = {r for r in range(step * -(-ladder[0] // step), min(131072, ladder[-1]) + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t1013] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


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


def _conditioning(case, mode, seed):
    """(prompt, pipeline kwargs) for one clip, as sulphur's H3 generate() builds them. `i2v` is a start-frame job:
    the case's `first` picture (a name that may hold `{seed}`) with its text prompt."""
    from PIL import Image

    if mode == "t2v":
        return case["t2v"], {}
    if mode == "i2v":
        first = CASES_DIR / case["first"].format(seed=seed)
        return case["t2v"], {"image": _cover_crop(Image.open(first).convert("RGB"))}
    kw = {
        k: _cover_crop(Image.open(CASES_DIR / case[role]).convert("RGB"))
        for k, role in (("image", "first"), ("last_image", "last"))
    }
    return case["fl2v"], kw


def _gen(pipeline, prompt, kw, seed, tag, *, steps=STEPS, arm="off", save=False, first=False):
    """One clip with the step cache as `arm` says. Returns its record."""
    import numpy as np

    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    if arm == "default":
        os.environ.pop(CACHE_ENV, None)
    else:
        os.environ[CACHE_ENV] = "0" if arm == "off" else arm
    REPORTS.clear()
    ev = []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), time.perf_counter()))

    before = host_state()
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
    rec = {"tag": tag, "seed": seed, "frames": FRAMES, "num_inference_steps": steps, "arm": arm, "host": before}
    rec["first"] = first  # built programs on the way: not a steady clip
    rec.update({"wall_s": round(wall, 4), "sections": sections, "steps": times, "report": None})
    line = f"[t1013] gen {tag}: arm {arm} wall {wall:.2f}s | " + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
    if REPORTS:
        cache = REPORTS[-1]
        report = {
            "cached_steps": [[int(i) for i in cache.cached_steps]],
            "config": f"F1B0_R{cache.config.residual_diff_threshold}",
            "executed_steps": len(times),
            "diffs": {int(k): float(v) for k, v in cache.diffs.items()},
        }
        reused = set(report["cached_steps"][0])
        # steps[0] also holds the loop's preamble: leave it out of the computed mean
        computed = [s for i, s in enumerate(times) if i not in reused and i > 0]
        again = [s for i, s in enumerate(times) if i in reused]
        rec["report"] = report
        rec["reused"] = len(reused)
        rec["computed_step_s"] = round(float(np.mean(computed)), 4) if computed else None
        rec["reused_step_s"] = round(float(np.mean(again)), 4) if again else None
        line += (
            f" | cache {report['config']} reused {len(reused)}/{report['executed_steps']}"
            f" computed {rec['computed_step_s']} reused {rec['reused_step_s']} s/step"
        )
    else:
        line += " | NO step cache report"
    if save:  # outside every timed region
        mp4 = OUT / f"{tag}.mp4"
        tmp = OUT / f"{tag}.part.mp4"
        audio = Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
        export_video_audio_yuv(out.video, str(tmp), fps=out.fps, audio=audio)
        tmp.rename(mp4)
        rec["mp4"] = str(mp4)
    (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(line + f" | {len(times)} steps, mean {sum(times[1:]) / max(1, len(times) - 1):.3f}", flush=True)
    del out
    return rec


def _check(rec):
    """The switch does what the commit says: no cache at 0, reused steps by default."""
    if rec["arm"] == "off":
        assert rec["report"] is None, f"{rec['tag']}: a step cache ran with {CACHE_ENV}=0"
    elif rec["arm"] == "default":
        assert rec.get("reused", 0) > 0, f"{rec['tag']}: no step reused with {CACHE_ENV} unset"


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


def _pipeline(mesh_device):
    import models.tt_dit.utils.tensor as tensor_utils
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[t1013] tree {tensor_utils.__file__}", flush=True)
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
    arm = {
        "blocks": len(pipeline._transformer.transformer_blocks),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("MINIMAX_H3_", "H3_", "T1013_"))},
    }
    print(f"[t1013] arm {json.dumps(arm)}", flush=True)
    print(f"[t1013] pipeline built in {time.perf_counter() - t:.1f}s", flush=True)
    (OUT / "arm.json").write_text(json.dumps(arm, indent=1))
    _dense_ladder(pipeline)
    _capture_reports()
    return pipeline, submesh


def _warmup(pipeline):
    """The pipeline's own warm-up, once a process, before its clips: on the rungs the plan's clips use, at their
    size. The dense ladder's 74 rungs, the prompt encoder's warm and the low-res default clips do not fit a 600 s
    job and are left out (the record says so). Warm-up runs the step cache whatever the request: the record keeps
    the caches it built. A failure is recorded and the clips still run."""
    ladder = pipeline.bucket_ladder
    if os.environ.get("T1013_WARM_RUNGS"):
        rungs = tuple(int(r) for r in os.environ["T1013_WARM_RUNGS"].split(","))
    else:  # at 1344x768 a text job's rung is 48896 at 6 s and 73728 at 10 s; an image job's lies above it, up to
        # 52736 and 79872 (two keyframes)
        lo, hi = {158: (48896, 52736), 243: (73728, 79872)}[FRAMES]
        text, image = {m for m, *_ in PLAN} & {"t2v"}, {m for m, *_ in PLAN} - {"t2v"}
        rungs = tuple(r for r in ladder if (text and r == lo) or (image and lo < r <= hi))
    assert rungs and set(rungs) <= set(ladder), f"warm-up rungs {rungs} are not all on the ladder"
    rec = {"tag": "warmup", "arm": "warmup", "first": True, "rungs": list(rungs), "frames": FRAMES}
    # The audio length warm (12 lengths, about 63 s each on a cold kernel cache: job 195 timed out in it) runs only
    # for the audio trace: the warm-up runs with the audio trace off, and the clips after it trace as before.
    rec["left_out"] = ["other rungs", "_warm_prompt_encoder", "lowres_default_requests", "decode warms (env)"]
    rec["left_out"].append("audio length warm and audio trace capture (trace_audio off in the warm-up)")
    REPORTS.clear()
    t = time.perf_counter()
    trace_audio = pipeline.trace_audio
    pipeline.bucket_ladder, pipeline.trace_audio = rungs, False
    pipeline._warm_prompt_encoder = lambda: None
    pipeline.lowres_default_requests = lambda: ()
    try:
        pipeline.warmup(num_frames=FRAMES, height=HEIGHT, width=WIDTH)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:600]
    finally:
        pipeline.bucket_ladder, pipeline.trace_audio = ladder, trace_audio
        del pipeline._warm_prompt_encoder, pipeline.lowres_default_requests  # the class's own again
    rec["wall_s"] = round(time.perf_counter() - t, 2)
    rec["caches"] = [
        {"config": f"F1B0_R{c.config.residual_diff_threshold}", "cached_steps": [int(i) for i in c.cached_steps]}
        for c in REPORTS
    ]
    rec["host"] = {"load": os.getloadavg()[0]}
    (OUT / "gen_warmup.json").write_text(json.dumps(rec, indent=1))
    print(f"[t1013] warmup: {json.dumps(rec)}", flush=True)
    REPORTS.clear()


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t1013e(mesh_device):
    pipeline, submesh = _pipeline(mesh_device)
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    done, walls, skipped = [], {}, []
    for f in OUT.glob("gen_*.json"):  # steady clips of earlier jobs say how long an arm takes
        rec = json.loads(f.read_text())
        if not rec.get("first"):
            walls[rec["arm"]] = min(walls.get(rec["arm"], 1e9), rec["wall_s"])
    plan = [(m, c, int(s), a, f"{m}_{c}_s{s}_{a}") for m, c, s, a in PLAN]
    seen = set()  # (mode, cache on) already run in this process
    todo, left_whole = {(m, c, s, a) for m, c, s, a, _ in plan}, set()
    try:
        # The first clip of a process (and of a mode or of the cache in it) is marked `first` and left out of the
        # steady timing, also after the warm-up. A clip that does not fit is skipped for a cheaper one.
        # The warm-up runs once a plan: a later job of the chain goes straight to the clips that are left.
        warm = OUT / "gen_warmup.json"
        warmed = warm.exists() and "error" not in json.loads(warm.read_text())
        if WARMUP and not warmed and any(not (OUT / f"gen_{tag}.json").exists() for *_, tag in plan):
            _warmup(pipeline)
        for mode, case, seed, arm, tag in plan:
            if (OUT / f"gen_{tag}.json").exists():
                continue
            off = walls.get("off") or STEPS * DENSE_STEP_S + 5
            # an arm not yet run: #774's cache arms took 0.4-0.5 of the dense clip
            est = walls.get(arm) or (off if arm == "off" else 0.55 * off)
            first = [k for k in ((mode, False), (mode, arm != "off")) if k not in seen]
            need = 1.1 * est + 15 + (FIRST_EXTRA_S if (mode, False) not in seen else 10 if first else 0)
            # Both arms of a seed run in one job: an `off` clip starts only when its `default` clip fits after it,
            # and a seed whose first clip did not fit is left whole to the next job.
            pair = (mode, case, seed)
            partner = OUT / f"gen_{mode}_{case}_s{seed}_default.json"
            if arm == "off" and (mode, case, seed, "default") in todo and not partner.exists():
                need += 1.1 * (walls.get("default") or 0.55 * off) + 15 - 20 + (10 if (mode, True) not in seen else 0)
            if pair in left_whole or not _room(need):
                skipped.append(f"{tag}: need {need:.0f}s, {END - time.time():.0f}s left")
                left_whole.add(pair)
                continue
            if (mode, False) not in seen:
                pipeline.release_traces()  # a new rung allocates: drop the audio trace, as sulphur's guard does
            prompt, kw = _conditioning(cases[case], mode, seed)
            rec = _gen(pipeline, prompt, kw, seed, tag, arm=arm, save=SAVE, first=bool(first))
            _check(rec)
            seen.update(first)
            if not first:
                walls[arm] = min(walls.get(arm, 1e9), rec["wall_s"])
            done.append(tag)
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    for line in skipped:
        print(f"[t1013] no room for {line}", flush=True)
    for f in OUT.glob("gen_*.json"):  # a rerun skips a clip that failed its check: it fails again here
        _check(json.loads(f.read_text()))
    if not skipped:
        (OUT / "complete").write_text("ok\n")
    print(f"[t1013] done {len(done)} clips this job; skipped {len(skipped)}", flush=True)
