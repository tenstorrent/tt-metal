# t1046 driver (FastH3 #1046, user #1346; task 983's drive983.py plus the start-frame mode `i2v`): base MiniMax H3 clips as sulphur serves them (4x8 ring mesh,
# l1_small 32768, 640 MiB trace region, t2va, yuv420, num_inference_steps 50, 1344x768, bucketed and untraced, a
# denoise rung every 2048 rows), each pair (mode, case, seed) run once per arm back to back. From
# tt-project/t927/drive927.py, plus the pipeline's own warm-up (`_warmup`, from t932/drive932e.py). Arms: `off` sets MINIMAX_H3_STEP_CACHE=0, `default` leaves the variable unset
# (the tree's own default for that clip), `on` sets it to T1046_ON (0.06276), anything else is the variable's value.
# Each clip's gen_<tag>.json holds its wall, sections, per-step seconds, the host's load and free memory, and the
# cache's report when it ran (its config string names the threshold in force; reused steps; change per tested step).
# Resumable: a clip whose gen_<tag>.json exists is skipped. Both arms share one 49-forward schedule (no AdaLN table
# rewrite between them), so a pair runs back to back.
# T1046_WARM_RUNGS (denoise rungs joined by `,`): the first job of an out folder runs the pipeline's own warm-up on
# them before its clips and writes gen_warmup.json.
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

sys.path.insert(0, os.environ.get("T1046_DIR", "/home/smarton/fasth3/tt-metal/tt-project/t1046"))
from fasth3_ab import host_state  # noqa: E402

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T1046_OUT", "/tmp/t1046"))
CASES_DIR = Path(os.environ.get("T1046_CASES", "/home/smarton/fasth3/data/t769/cases"))
PAIRS = [tuple(p.split(":")) for p in os.environ.get("T1046_PAIRS", "t2v:ex1:0").split(",") if p.strip()]
ARMS = os.environ.get("T1046_ARMS", "off:default").split(":")
ON = os.environ.get("T1046_ON", "0.06276")  # the arm `on`: this value of MINIMAX_H3_STEP_CACHE (the careful threshold)
END = float(os.environ.get("T1046_END", "0"))  # epoch by which the job must have ended (0: no guard)
SAVE = os.environ.get("T1046_SAVE", "1") == "1"
FRAMES = int(os.environ.get("T1046_FRAMES", "158"))
STEPS = 50  # sulphur's h3.FULL_STEPS, passed as num_inference_steps
HEIGHT, WIDTH = 768, 1344
CACHE_ENV = "MINIMAX_H3_STEP_CACHE"
WARM_RUNGS = tuple(int(r) for r in os.environ.get("T1046_WARM_RUNGS", "").split(",") if r.strip())
DENSE_STEP_S = 2.25 if FRAMES > 200 else 1.25  # blx04's dense step at 10 s and 6 s (#774)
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
    print(f"[t1046] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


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
    """(prompt, pipeline kwargs) for one clip, as sulphur's H3 generate() builds them. `i2v` is a start-frame job
    (t932/drive932e.py): the case's `first` picture (a name that may hold `{seed}`) with its text prompt."""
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
        os.environ[CACHE_ENV] = {"off": "0", "on": ON}.get(arm, arm)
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
    line = f"[t1046] gen {tag}: arm {arm} wall {wall:.2f}s | " + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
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


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


def _pipeline(mesh_device):
    import models.tt_dit.utils.tensor as tensor_utils
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[t1046] tree {tensor_utils.__file__}", flush=True)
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
        "env": {k: v for k, v in os.environ.items() if k.startswith(("MINIMAX_H3_", "H3_", "T1046_"))},
    }
    print(f"[t1046] arm {json.dumps(arm)}", flush=True)
    print(f"[t1046] pipeline built in {time.perf_counter() - t:.1f}s", flush=True)
    (OUT / "arm.json").write_text(json.dumps(arm, indent=1))
    _dense_ladder(pipeline)
    _capture_reports()
    return pipeline, submesh


def _warmup(pipeline):
    """The pipeline's own warm-up (`MINIMAX_H3_STEP_CACHE` unset), once an out folder, before its clips, on the rungs
    of WARM_RUNGS at the clips' size. The other rungs of the dense ladder, the prompt encoder's warm, the low-res
    default clips and the audio trace do not fit a 600 s job and are left out (the record says so). Warm-up runs
    the step cache whatever the request: the record keeps the caches it built. A failure is recorded and the clips
    still run; a job that died inside the warm-up (not a preempt) is recorded by the next one, which does not try it again."""
    record, started = OUT / "gen_warmup.json", OUT / "warmup.started"
    if not WARM_RUNGS or record.exists():
        return
    ladder = pipeline.bucket_ladder
    assert set(WARM_RUNGS) <= set(ladder), f"warm-up rungs {WARM_RUNGS} are not all on the ladder"
    rec = {"tag": "warmup", "arm": "warmup", "first": True, "rungs": list(WARM_RUNGS), "frames": FRAMES}
    rec["left_out"] = ["other rungs", "_warm_prompt_encoder", "lowres_default_requests", "decode warms (env)"]
    rec["left_out"].append("audio length warm and audio trace capture (trace_audio off in the warm-up)")
    if started.exists():
        rec["error"] = f"an earlier job ended inside the warm-up ({started.read_text().strip()})"
        record.write_text(json.dumps(rec, indent=1))
        print(f"[t1046] warmup: {json.dumps(rec)}", flush=True)
        return
    started.write_text(time.strftime("%F %T %Z") + "\n")
    os.environ.pop(CACHE_ENV, None)
    REPORTS.clear()
    t = time.perf_counter()
    trace_audio = pipeline.trace_audio
    pipeline.bucket_ladder, pipeline.trace_audio = WARM_RUNGS, False
    pipeline._warm_prompt_encoder = lambda: None
    pipeline.lowres_default_requests = lambda: ()
    try:
        pipeline.warmup(num_frames=FRAMES, height=HEIGHT, width=WIDTH)
    except KeyboardInterrupt:  # a broker preempt, not a warm-up failure: the next job tries again
        started.unlink()
        raise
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
    rec["host"] = host_state()
    record.write_text(json.dumps(rec, indent=1))
    print(f"[t1046] warmup: {json.dumps(rec)}", flush=True)
    REPORTS.clear()


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t1046(mesh_device):
    pipeline, submesh = _pipeline(mesh_device)
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    done, walls, skipped = [], {}, []
    for f in OUT.glob("gen_*.json"):  # steady clips of earlier jobs say how long an arm takes
        rec = json.loads(f.read_text())
        if not rec.get("first"):
            walls[rec["arm"]] = min(walls.get(rec["arm"], 1e9), rec["wall_s"])
    plan = [(m, c, int(s), a, f"{m}_{c}_s{s}_{a}") for m, c, s in PAIRS for a in ARMS]
    seen = set()  # (mode, cache on) already run in this process
    try:
        _warmup(pipeline)
        # No warm-up clip: a job has about 340 s after the mesh opens and the model loads, and a 10 s dense clip
        # takes 110 s. The first clip of a process (and of a mode or of the cache in it) builds programs: it is
        # marked `first` and left out of the timing. A clip that does not fit is skipped for a cheaper one.
        for mode, case, seed, arm, tag in plan:
            if (OUT / f"gen_{tag}.json").exists():
                continue
            off = walls.get("off") or STEPS * DENSE_STEP_S + 5
            # an arm not yet run: #774's cache arms took 0.4-0.5 of the dense clip
            est = walls.get(arm) or (off if arm == "off" else 0.55 * off)
            first = [k for k in ((mode, False), (mode, arm != "off")) if k not in seen]
            need = 1.1 * est + 15 + (FIRST_EXTRA_S if (mode, False) not in seen else 10 if first else 0)
            if not _room(need):
                skipped.append(f"{tag}: need {need:.0f}s, {END - time.time():.0f}s left")
                continue
            if (mode, False) not in seen:
                pipeline.release_traces()  # a new rung allocates: drop the audio trace, as sulphur's guard does
            prompt, kw = _conditioning(cases[case], mode, seed)
            rec = _gen(pipeline, prompt, kw, seed, tag, arm=arm, save=SAVE, first=bool(first))
            seen.update(first)
            if not first:
                walls[arm] = min(walls.get(arm, 1e9), rec["wall_s"])
            done.append(tag)
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    for line in skipped:
        print(f"[t1046] no room for {line}", flush=True)
    if not skipped:
        (OUT / "complete").write_text("ok\n")
    print(f"[t1046] done {len(done)} clips this job; skipped {len(skipped)}", flush=True)
