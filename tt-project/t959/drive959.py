# t959 driver (FastH3 #959, order o174): the first device check of the reworked step cache (the shared DBCache
# runner) on the exact landing head. From tt-project/t927/drive927.py. Base MiniMax H3 clips as sulphur serves
# them (4x8 ring mesh, l1_small 32768, 640 MiB trace region, t2va, yuv420, num_inference_steps 50, 1344x768,
# bucketed and untraced, a denoise rung every 2048 rows), each pair (mode, case, seed) once per arm, back to back.
# Arms: `unset` leaves MINIMAX_H3_STEP_CACHE unset (the landing default: off), anything else is the variable's
# value; `<arm>@<x>` repeats an arm under its own tag.
# Each clip's gen_<tag>.json holds its wall, sections, per-step seconds, the host's load and free memory, the
# sha256 of the output video and audio arrays (the bit-equal cell compares them, across jobs too), the pipeline's
# 'step cache:' and 'attention:' log lines, and what the cache held when the pipeline released it: the reused
# steps, the change per tested step and the device's DRAM before and after `DBCache.release()`.
# Resumable: a clip whose gen_<tag>.json exists is skipped. All arms share one 49-forward schedule (no AdaLN
# table rewrite between them). The first clip of a process, and the first cached clip, build programs: they are
# marked `first` and left out of timing.
# Copied into the tree's models/tt_dit/tests/models/minimax_h3/ for one job and removed after it.
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.pipelines.events import DenoiseStep, SectionEnd, SectionStart
from models.tt_dit.utils.test import ring_params

sys.path.insert(0, os.environ.get("T959_DIR", "/home/smarton/fasth3/tt-metal/tt-project/t959"))
from fasth3_ab import host_state  # noqa: E402

_term = []


def _on_term(signum, frame):  # a broker preempt: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T959_OUT", "/tmp/t959"))
CASES_DIR = Path(os.environ.get("T959_CASES", "/home/smarton/fasth3/data/t769/cases"))
PAIRS = [tuple(p.split(":")) for p in os.environ.get("T959_PAIRS", "t2v:ex1:0").split(",") if p.strip()]
ARMS = os.environ.get("T959_ARMS", "unset:1e-12").split(":")
END = float(os.environ.get("T959_END", "0"))  # epoch by which the job must have ended (0: no guard)
FRAMES = int(os.environ.get("T959_FRAMES", "158"))
STEPS = 50  # sulphur's h3.FULL_STEPS, passed as num_inference_steps
HEIGHT, WIDTH = 768, 1344
CACHE_ENV = "MINIMAX_H3_STEP_CACHE"
DENSE_STEP_S = 2.25 if FRAMES > 200 else 1.25  # blx04's dense step at 10 s and 6 s (#774)
FIRST_EXTRA_S = 150 if FRAMES > 200 else 100  # a process's first clip: programs, AdaLN tables, the decode's trace

# sulphur's open_mesh: ring_params (default fabric router config) + these two.
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]

RELEASES = []  # what each DBCache held when the pipeline released it, this clip
REFERENCE = {}  # (mode, case, seed) -> (video, audio) of this process's `unset` clip


def _dram(mesh):
    try:
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        mb = lambda n: round(n / 2**20, 1)
        return {
            "banks": v.num_banks,
            "free_mb_per_bank": mb(v.total_bytes_free_per_bank),
            "allocated_mb_per_bank": mb(v.total_bytes_allocated_per_bank),
            "largest_free_mb_per_bank": mb(v.largest_contiguous_bytes_free_per_bank),
        }
    except Exception as e:  # a failing probe must not fail the clip
        return {"error": repr(e)}


def _capture_releases(mesh):
    """The pipeline releases its DBCache after each cached denoise: keep what it held then."""
    from models.tt_dit.utils import dbcache_runner

    release = dbcache_runner.DBCache.release

    def wrapper(self):
        before = _dram(mesh)
        release(self)
        rec = {"dram_before_release": before, "dram_after_release": _dram(mesh), "cached_steps": [], "diffs": {}}
        try:  # a failing read must not fail the clip
            rec["cached_steps"] = [int(s) for s in self.cached_steps]
            rec["threshold"] = float(self.config.residual_diff_threshold)
            rec["diffs"] = {str(k): float(v) for k, v in self.diffs.items()}
        except Exception as e:
            rec["error"] = repr(e)
        RELEASES.append(rec)

    dbcache_runner.DBCache.release = wrapper


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py): a denoise bucket every 2048 rows."""
    ladder, step = pipeline.bucket_ladder, 2048
    assert pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length
    extra = {r for r in range(step * -(-ladder[0] // step), min(131072, ladder[-1]) + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t959] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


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


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _gen(pipeline, mesh, prompt, kw, key, tag, *, arm, first):
    """One clip with the step cache as `arm` says. Writes and returns its record."""
    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    value = arm.split("@")[0]
    if value == "unset":
        os.environ.pop(CACHE_ENV, None)
    else:
        os.environ[CACHE_ENV] = value
    RELEASES.clear()
    ev, lines = [], []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: "step cache:" in r["message"] or "attention:" in r["message"],
    )
    before = host_state()
    t0 = time.perf_counter()
    try:
        out = pipeline(
            prompt,
            num_frames=FRAMES,
            height=HEIGHT,
            width=WIDTH,
            seed=key[2],
            num_inference_steps=STEPS,
            on_event=on_event,
            **kw,
        )
    finally:
        wall = time.perf_counter() - t0
        logger.remove(sink)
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
    video = out.video.numpy() if isinstance(out.video, torch.Tensor) else np.asarray(out.video)
    audio = torch.as_tensor(out.audio[0]).float().cpu().numpy()
    sub = np.ascontiguousarray(video[::16])
    rec = {"tag": tag, "seed": key[2], "frames": FRAMES, "num_inference_steps": STEPS, "arm": arm, "host": before}
    rec["first"] = first  # built programs on the way: not a steady clip
    rec.update({"wall_s": round(wall, 4), "sections": sections, "steps": times, "log": lines, "cache": None})
    rec["video"] = {"shape": list(video.shape), "dtype": str(video.dtype), "sha256": _sha(video)}
    rec["video"].update(mean=round(float(sub.mean()), 3), std=round(float(sub.std()), 3))
    rec["audio"] = {"shape": list(audio.shape), "sha256": _sha(audio), "finite": bool(np.isfinite(audio).all())}
    rec["audio"]["std"] = float(audio.std())
    rec["dram_after_clip"] = _dram(mesh)
    line = f"[t959] gen {tag}: arm {arm} wall {wall:.2f}s | " + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
    if RELEASES:
        cache = RELEASES[-1]
        reused = set(cache["cached_steps"])
        # steps[0] also holds the loop's preamble: leave it out of the computed mean
        computed = [s for i, s in enumerate(times) if i not in reused and i > 0]
        again = [s for i, s in enumerate(times) if i in reused]
        rec["cache"] = cache
        rec["releases"] = len(RELEASES)
        rec["reused"] = len(reused)
        rec["computed_step_s"] = round(float(np.mean(computed)), 4) if computed else None
        rec["reused_step_s"] = round(float(np.mean(again)), 4) if again else None
        line += (
            f" | cache {cache.get('threshold')} reused {len(reused)}/{len(times)}"
            f" computed {rec['computed_step_s']} reused {rec['reused_step_s']} s/step"
            f" | dram free/bank before release {cache['dram_before_release'].get('free_mb_per_bank')} MiB,"
            f" after {cache['dram_after_release'].get('free_mb_per_bank')} MiB"
        )
    else:
        line += " | no step cache"
    if value == "unset":
        REFERENCE[key] = (video, audio)
    elif key in REFERENCE:  # how far this clip is from the same process's `unset` clip
        ref_v, ref_a = REFERENCE[key]
        same = ref_v.shape == video.shape and ref_a.shape == audio.shape
        vs = {"video_equal": same and bool(np.array_equal(ref_v, video))}
        vs["audio_equal"] = same and bool(np.array_equal(ref_a, audio))
        if same and not vs["video_equal"]:
            d = ref_v.astype(np.float64) - video.astype(np.float64)
            vs["video_max_abs_diff"] = float(np.abs(d).max())
            vs["video_psnr_db"] = round(float(10 * np.log10(255.0**2 / max((d**2).mean(), 1e-12))), 2)
            vs["video_differing_values"] = int(np.count_nonzero(d))
        if same and not vs["audio_equal"]:
            vs["audio_max_abs_diff"] = float(np.abs(ref_a - audio).max())
        rec["vs_unset"] = vs
        line += f" | vs unset {json.dumps(vs)}"
    np.save(OUT / f"sub_{tag}.npy", sub)
    if "@" not in arm:  # outside every timed region
        tmp = OUT / f"{tag}.part.mp4"
        export_video_audio_yuv(
            out.video, str(tmp), fps=out.fps, audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
        )
        tmp.rename(OUT / f"{tag}.mp4")
        rec["mp4"] = f"{tag}.mp4"
    print(line + f" | {len(times)} steps, mean {sum(times[1:]) / max(1, len(times) - 1):.3f} | {lines}", flush=True)
    # a clip that is no valid video or audio fails the job: nothing is recorded for it
    assert len(times) == STEPS - 1, f"{tag}: {len(times)} forwards"
    assert video.ndim == 3 and video.shape[0] > 0 and rec["video"]["std"] > 2.0, f"{tag}: video {rec['video']}"
    assert rec["audio"]["finite"] and rec["audio"]["std"] > 0, f"{tag}: audio {rec['audio']}"
    assert bool(RELEASES) == (value != "unset" and float(value) > 0), f"{tag}: {len(RELEASES)} cache releases"
    (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    del out
    return rec


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


def _estimate(arm, off):
    """Seconds a steady clip of `arm` takes when none was measured yet (#774: 0.4 and 0.3 of the dense clip)."""
    value = arm.split("@")[0]
    if value == "unset":
        return off
    return 1.15 * off if float(value) < 0.01 else 0.55 * off


def _pipeline(mesh_device):
    import models.tt_dit.utils.tensor as tensor_utils
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[t959] tree {tensor_utils.__file__}", flush=True)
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
        "load_s": round(time.perf_counter() - t, 1),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("MINIMAX_H3_", "H3_", "T959_"))},
    }
    print(f"[t959] arm {json.dumps(arm)}", flush=True)
    (OUT / f"load_{os.getpid()}.json").write_text(json.dumps(arm, indent=1))
    _dense_ladder(pipeline)
    _capture_releases(submesh)
    return pipeline, submesh


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t959(mesh_device):
    assert CACHE_ENV not in os.environ, f"the job starts with {CACHE_ENV} unset"
    pipeline, submesh = _pipeline(mesh_device)
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    done, walls, skipped = [], {}, []
    for f in OUT.glob("gen_*.json"):  # steady clips of earlier jobs say how long an arm takes
        rec = json.loads(f.read_text())
        if not rec.get("first"):
            value = rec["arm"].split("@")[0]
            walls[value] = min(walls.get(value, 1e9), rec["wall_s"])
    plan = [(m, c, int(s), a, f"{m}_{c}_s{s}_{a.replace('@', '_')}") for m, c, s in PAIRS for a in ARMS]
    seen = set()  # (mode, cache on) already run in this process
    try:
        # No warm-up clip: a job has about 340 s after the mesh opens and the model loads. The first clip of a
        # process (and of a mode or of the cache in it) builds programs: it is marked `first` and left out of the
        # timing. A clip that does not fit is skipped: the chain submits the line again.
        for mode, case, seed, arm, tag in plan:
            if (OUT / f"gen_{tag}.json").exists():
                continue
            value = arm.split("@")[0]
            off = walls.get("unset") or STEPS * DENSE_STEP_S + 5
            est = walls.get(value) or _estimate(arm, off)
            first = [k for k in ((mode, False), (mode, value != "unset")) if k not in seen]
            need = 1.1 * est + 15 + (FIRST_EXTRA_S if (mode, False) not in seen else 15 if first else 0)
            if not _room(need):
                skipped.append(f"{tag}: need {need:.0f}s, {END - time.time():.0f}s left")
                continue
            if (mode, False) not in seen:
                pipeline.release_traces()  # a new rung allocates: drop the audio trace, as sulphur's guard does
            prompt, kw = _conditioning(cases[case], mode)
            rec = _gen(pipeline, submesh, prompt, kw, (mode, case, seed), tag, arm=arm, first=bool(first))
            seen.update(first)
            if not first:
                walls[value] = min(walls.get(value, 1e9), rec["wall_s"])
            done.append(tag)
    finally:
        os.environ.pop(CACHE_ENV, None)
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    for line in skipped:
        print(f"[t959] no room for {line}", flush=True)
    if not skipped:
        (OUT / "complete").write_text("ok\n")
    print(f"[t959] done {len(done)} clips this job; skipped {len(skipped)}", flush=True)
