# t927 driver (FastH3 #927, user #971 and #1346): base MiniMax H3 clips as sulphur serves them (4x8 ring mesh,
# l1_small 32768, 640 MiB trace region, t2va, yuv420, num_inference_steps 50, 1344x768, bucketed and untraced, a
# denoise rung every 2048 rows), each pair (mode, case, seed) run once per arm back to back. From
# tt-project/t774/test_t774_drive.py. Arms: `off` sets MINIMAX_H3_STEP_CACHE=0, `default` leaves the variable unset
# (the tree's own default for that clip), anything else is the variable's value.
# Each clip's gen_<tag>.json holds its wall, sections, per-step seconds, the host's load and free memory, and the
# cache's report when it ran (its config string names the threshold in force; reused steps; change per tested step).
# Resumable: a clip whose gen_<tag>.json exists is skipped. Both arms share one 49-forward schedule (no AdaLN table
# rewrite between them), so a pair runs back to back.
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

sys.path.insert(0, os.environ.get("T927_DIR", "/home/smarton/fasth3/tt-metal/tt-project/t927"))
from fasth3_ab import host_state  # noqa: E402

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T927_OUT", "/tmp/t927"))
CASES_DIR = Path(os.environ.get("T927_CASES", "/home/smarton/fasth3/data/t769/cases"))
PAIRS = [tuple(p.split(":")) for p in os.environ.get("T927_PAIRS", "t2v:ex1:0").split(",") if p.strip()]
ARMS = os.environ.get("T927_ARMS", "off:default").split(":")
END = float(os.environ.get("T927_END", "0"))  # epoch by which the job must have ended (0: no guard)
SAVE = os.environ.get("T927_SAVE", "1") == "1"
FRAMES = int(os.environ.get("T927_FRAMES", "158"))
STEPS = 50  # sulphur's h3.FULL_STEPS, passed as num_inference_steps
HEIGHT, WIDTH, WARM_STEPS = 768, 1344, 4
CACHE_ENV = "MINIMAX_H3_STEP_CACHE"
ALWAYS = "1e9"  # a threshold that reuses every step it may: builds the cache's programs

# sulphur's open_mesh: ring_params (default fabric router config) + these two.
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]

REPORTS = []


def _capture_reports():
    """The pipeline logs `summary()` after each denoise: keep the report behind it."""
    from models.tt_dit.models.transformers.minimax_h3 import step_cache as sc

    summary = sc.FirstBlockCache.summary

    def wrapper(self):
        REPORTS.append(self.context.summary())
        return summary(self)

    sc.FirstBlockCache.summary = wrapper


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py): a denoise bucket every 2048 rows."""
    ladder, step = pipeline.bucket_ladder, 2048
    assert pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length
    extra = {r for r in range(step * -(-ladder[0] // step), min(131072, ladder[-1]) + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t927] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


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


def _gen(pipeline, prompt, kw, seed, tag, *, steps=STEPS, arm="off", save=False):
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
    rec.update({"wall_s": round(wall, 4), "sections": sections, "steps": times, "report": None})
    line = f"[t927] gen {tag}: arm {arm} wall {wall:.2f}s | " + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
    if REPORTS:
        report = REPORTS[-1]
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
    if not tag.endswith("_warm"):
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
    print(f"[t927] tree {tensor_utils.__file__}", flush=True)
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
        "env": {k: v for k, v in os.environ.items() if k.startswith(("MINIMAX_H3_", "H3_", "T927_"))},
    }
    print(f"[t927] arm {json.dumps(arm)}", flush=True)
    print(f"[t927] pipeline built in {time.perf_counter() - t:.1f}s", flush=True)
    (OUT / "arm.json").write_text(json.dumps(arm, indent=1))
    _dense_ladder(pipeline)
    _capture_reports()
    return pipeline, submesh


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t927(mesh_device):
    pipeline, submesh = _pipeline(mesh_device)
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    done, walls, stopped = [], {}, None
    for f in OUT.glob("gen_*.json"):  # clips of earlier jobs say how long an arm takes
        rec = json.loads(f.read_text())
        walls[rec["arm"]] = max(walls.get(rec["arm"], 0), rec["wall_s"])
    try:
        for mode in dict.fromkeys(p[0] for p in PAIRS):
            plan = [(c, int(s), a, f"{mode}_{c}_s{s}_{a}") for m, c, s in PAIRS if m == mode for a in ARMS]
            plan = [p for p in plan if not (OUT / f"gen_{p[3]}.json").exists()]
            if not plan:
                continue
            if not _room(150):
                stopped = f"no room for {mode}_warm, {END - time.time():.0f}s left"
                break
            pipeline.release_traces()  # a new rung allocates: drop the audio trace, as sulphur's guard does
            # one short clip per mode (first of its shape: kernels), then one that reuses steps (the cache's programs)
            prompt, kw = _conditioning(cases[plan[0][0]], mode)
            warm = _gen(pipeline, prompt, kw, 100, f"{mode}_warm", steps=WARM_STEPS, arm="off")
            _gen(pipeline, prompt, kw, 100, f"{mode}_cache_warm", steps=WARM_STEPS, arm=ALWAYS)
            dense = sum(warm["steps"][1:]) / max(1, len(warm["steps"]) - 1)
            for case, seed, arm, tag in plan:
                need = 1.3 * (walls.get(arm) or walls.get("off") or (STEPS * dense + 30)) + 30
                if not _room(need):
                    stopped = f"no room for {tag}: need {need:.0f}s, {END - time.time():.0f}s left"
                    break
                prompt, kw = _conditioning(cases[case], mode)
                walls[arm] = _gen(pipeline, prompt, kw, seed, tag, arm=arm, save=SAVE)["wall_s"]
                done.append(tag)
            if stopped:
                break
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    if stopped:
        print(f"[t927] {stopped}", flush=True)
    else:
        (OUT / "complete").write_text("ok\n")
    print(f"[t927] done {len(done)} clips this job; stopped: {stopped}", flush=True)
