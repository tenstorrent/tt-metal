# t774 driver (FastH3 #774, user #971): base MiniMax H3 clips as sulphur serves them (4x8 ring mesh, l1_small 32768,
# 640 MiB trace region, t2va, yuv420, num_inference_steps 50, 1344x768, bucketed and untraced, a denoise rung every
# 2048 rows), with the step cache (MINIMAX_H3_STEP_CACHE, read per denoise) set per clip. From
# tt-project/t769/test_t769_drive.py. Two tests:
#   test_t774_pick  the cache's device checks, block 0's relative change per step on two prompts, and one clip per
#                   candidate threshold -> l1.json, check.json, gen_dump_<case>.json, thresholds.json, pick.json
#   test_t774_arm   one arm (T774_CACHE: off or a MINIMAX_H3_STEP_CACHE value): every case and seed -> gen_<tag>.json
# Each clip's json holds its wall, sections, per-step seconds and the cache's report (reused steps, relative change
# per tested step). Resumable: a clip whose gen_<tag>.json exists is skipped.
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

OUT = Path(os.environ.get("T774_OUT", "/tmp/t774"))
CASES_DIR = Path(os.environ.get("T774_CASES", "/home/smarton/fasth3/data/t769/cases"))
MODES = [m for m in os.environ.get("T774_MODES", "t2v").split(",") if m.strip()]
CASES = [c for c in os.environ.get("T774_CASE_NAMES", "ex1,ex2").split(",") if c.strip()]
SEEDS = [int(s) for s in os.environ.get("T774_SEEDS", "0,1,2,3,4").split(",") if s.strip()]
END = float(os.environ.get("T774_END", "0"))  # epoch by which the job must have ended (0: no guard)
SAVE = os.environ.get("T774_SAVE", "0") == "1"
FRAMES = int(os.environ.get("T774_FRAMES", "158"))
STEPS = int(os.environ.get("T774_STEPS", "50"))  # sulphur's h3.FULL_STEPS, passed as num_inference_steps
CACHE = os.environ.get("T774_CACHE", "off")
ARMS = CACHE.split(":")  # several: each case and seed runs every arm back to back, the clip tag ends in the arm
THRESHOLDS = [float(t) for t in os.environ.get("T774_THRESHOLDS", "").split(",") if t.strip()]
TARGETS = (0.5, 0.6, 0.7)  # reused share of the steps a candidate threshold aims at
HEIGHT, WIDTH, WARM_STEPS = 768, 1344, 4
CACHE_ENV = "MINIMAX_H3_STEP_CACHE"
NEVER, ALWAYS = "1e-9", "1e9"  # thresholds that reuse no step (but record each step's change) and every step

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
    print(f"[t774] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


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


def _flat(x):
    """Every array inside a pipeline output's video, flattened to float32."""
    import numpy as np
    import torch

    if isinstance(x, torch.Tensor):
        return [x.detach().cpu().float().numpy().ravel()]
    if isinstance(x, np.ndarray):
        return [x.astype(np.float32).ravel()]
    if isinstance(x, (list, tuple)):
        return [a for e in x for a in _flat(e)]
    if hasattr(x, "__dict__"):
        return [a for e in vars(x).values() for a in _flat(e)]
    return []


def _gen(pipeline, prompt, kw, seed, tag, *, steps=STEPS, cache="off", save=False, keep=False, extra=None):
    """One clip with the step cache at `cache`. Returns its record, with the video's values under "video" when
    `keep`."""
    import numpy as np

    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    if cache == "off":
        os.environ.pop(CACHE_ENV, None)
    else:
        os.environ[CACHE_ENV] = cache
    REPORTS.clear()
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
    rec = {"tag": tag, "seed": seed, "frames": FRAMES, "num_inference_steps": steps, "cache": cache}
    rec.update({"wall_s": round(wall, 4), "sections": sections, "steps": times, **(extra or {})})
    line = f"[t774] gen {tag}: cache {cache} wall {wall:.2f}s | " + " ".join(
        f"{k} {v:.2f}" for k, v in sections.items()
    )
    if cache != "off":
        if not REPORTS:
            print(f"[t774] gen {tag}: NO step cache report, the cache did not run", flush=True)
        else:
            report = REPORTS[-1]
            reused = set(report["cached_steps"][0])
            # steps[0] also holds the loop's preamble: leave it out of the computed mean
            computed = [s for i, s in enumerate(times) if i not in reused and i > 0]
            again = [s for i, s in enumerate(times) if i in reused]
            rec["report"] = report
            rec["reused"] = len(reused)
            rec["reused_share"] = round(len(reused) / max(1, report["executed_steps"]), 4)
            rec["computed_step_s"] = round(float(np.mean(computed)), 4) if computed else None
            rec["reused_step_s"] = round(float(np.mean(again)), 4) if again else None
            line += (
                f" | reused {len(reused)}/{report['executed_steps']}"
                f" computed {rec['computed_step_s']} reused {rec['reused_step_s']} s/step"
            )
    if save:  # outside every timed region
        mp4 = OUT / f"{tag}.mp4"
        tmp = OUT / f"{tag}.part.mp4"
        audio = Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
        export_video_audio_yuv(out.video, str(tmp), fps=out.fps, audio=audio)
        tmp.rename(mp4)
        rec["mp4"] = str(mp4)
    if not tag.endswith("_warm") and not keep:
        (OUT / f"gen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print(line + f" | {len(times)} steps, mean {sum(times[1:]) / max(1, len(times) - 1):.3f}", flush=True)
    if keep:
        flat = _flat(out.video)
        rec["video"] = np.concatenate(flat) if flat else None
    del out
    return rec


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


def _pipeline(mesh_device):
    import models.tt_dit.utils.tensor as tensor_utils
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[t774] tree {tensor_utils.__file__}", flush=True)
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
        "sdpa_fidelity": str(block.attn.sdpa_matmul_fidelity),
        "persistent_ccl_buffers": pipeline.use_persistent_ccl_buffers,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("MINIMAX_H3_", "H3_", "T774_"))},
    }
    print(f"[t774] arm {json.dumps(arm)}", flush=True)
    print(f"[t774] pipeline built in {time.perf_counter() - t:.1f}s", flush=True)
    (OUT / "arm.json").write_text(json.dumps(arm, indent=1))
    _dense_ladder(pipeline)
    _capture_reports()
    return pipeline, submesh


def _l1_check(pipeline, submesh):
    """`FirstBlockCache._l1` against torch on a random tensor sharded like the hidden state (6144 rows a device)."""
    import torch

    from models.tt_dit.models.transformers.minimax_h3 import step_cache as sc
    from models.tt_dit.utils.tensor import from_torch

    torch.manual_seed(0)
    x = torch.randn(1, 1, 8 * 6144, 5376)
    device_x = from_torch(x, device=submesh, mesh_axes=[None, None, pipeline.sp_axis, pipeline.tp_axis])
    os.environ[CACHE_ENV] = NEVER
    cache = sc.FirstBlockCache(sc.step_cache_config_from_env(), mesh_device=submesh)
    os.environ.pop(CACHE_ENV, None)
    got = cache._l1(device_x)  # compiles
    ttnn.synchronize_device(submesh)
    t = time.perf_counter()
    got = cache._l1(device_x)
    ms = (time.perf_counter() - t) * 1e3
    ttnn.deallocate(device_x)
    want = float(x.to(torch.bfloat16).double().abs().sum())
    rec = {"device": got, "torch": want, "ratio": got / want, "ms": round(ms, 2)}
    print(f"[t774] l1 check {json.dumps(rec)}", flush=True)
    (OUT / "l1.json").write_text(json.dumps(rec, indent=1))


def _same(a, b):
    import numpy as np

    if a is None or b is None or a.shape != b.shape:
        return {"comparable": False}
    gap = float(np.abs(a - b).max())
    mse = float(np.mean((a - b) ** 2))
    peak = max(float(np.abs(a).max()), 1e-9)
    psnr = None if mse == 0 else round(10 * float(np.log10(peak * peak / mse)), 2)
    return {"comparable": True, "equal": bool(np.array_equal(a, b)), "max_abs_gap": gap, "psnr_db": psnr, "peak": peak}


def _reused_share(changes, tau):
    """The share of steps a threshold reuses, simulated on consecutive-step changes: the change against the last
    computed step is at most their sum since it, so this is a lower bound."""
    reused, since = 0, 0.0
    for change in changes:
        since += change
        if since < tau:
            reused += 1
        else:
            since = 0.0
    return reused / (len(changes) + 1)


def _threshold_for(changes, target):
    lo, hi = 0.0, max(1.0, 2 * sum(changes))
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if _reused_share(changes, mid) >= target else (mid, hi)
    return hi


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t774_pick(mesh_device):
    pipeline, submesh = _pipeline(mesh_device)
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    stopped = None
    try:
        if not (OUT / "l1.json").exists():
            _l1_check(pipeline, submesh)
        prompt, kw = _conditioning(cases["ex1"], "t2v")
        # reuses every step after the first: compiles the computed and the reused path
        _gen(pipeline, prompt, kw, 100, "pick_warm", steps=WARM_STEPS, cache=ALWAYS)
        if not (OUT / "check.json").exists():
            # a cache that reuses nothing must not move the output: off twice (run-to-run floor), then never-reuse
            off = _gen(pipeline, prompt, kw, 101, "eq_off", steps=WARM_STEPS, keep=True)
            off2 = _gen(pipeline, prompt, kw, 101, "eq_off2", steps=WARM_STEPS, keep=True)
            never = _gen(pipeline, prompt, kw, 101, "eq_never", steps=WARM_STEPS, cache=NEVER, keep=True)
            check = {
                "off_vs_off": _same(off["video"], off2["video"]),
                "off_vs_never_reuse": _same(off["video"], never["video"]),
                "dense_step_s": round(sum(off2["steps"][1:]) / max(1, len(off2["steps"]) - 1), 4),
                "never_step_s": round(sum(never["steps"][1:]) / max(1, len(never["steps"]) - 1), 4),
                "forwards_for_4": len(off2["steps"]),
            }
            del off, off2, never
            print(f"[t774] check {json.dumps(check)}", flush=True)
            (OUT / "check.json").write_text(json.dumps(check, indent=1))
        dense = json.loads((OUT / "check.json").read_text())["dense_step_s"]
        clip_s = STEPS * dense + 30

        def clip(case, tag, cache, extra=None):
            nonlocal stopped
            if stopped or (OUT / f"gen_{tag}.json").exists():
                return
            if not _room(1.3 * clip_s + 30):
                stopped = f"no room for {tag}: {END - time.time():.0f}s left"
                return
            prompt, kw = _conditioning(cases[case], "t2v")
            _gen(pipeline, prompt, kw, 0, tag, cache=cache, save=True, extra=extra)

        for case in ("ex1", "ex2"):
            clip(case, f"dump_{case}", NEVER)
        if not stopped and not (OUT / "thresholds.json").exists():
            dumps = {c: json.loads((OUT / f"gen_dump_{c}.json").read_text())["report"] for c in ("ex1", "ex2")}
            # json made the step keys strings: order them as numbers
            changes = {
                c: [v for _, v in sorted(r["residual_diffs"][0].items(), key=lambda kv: int(kv[0]))]
                for c, r in dumps.items()
            }
            picked = THRESHOLDS or [
                round(sum(_threshold_for(changes[c], target) for c in changes) / len(changes), 5) for target in TARGETS
            ]
            simulated = {str(tau): {c: round(_reused_share(changes[c], tau), 3) for c in changes} for tau in picked}
            print(f"[t774] thresholds {picked} simulated reuse {json.dumps(simulated)}", flush=True)
            (OUT / "thresholds.json").write_text(json.dumps({"thresholds": picked, "simulated": simulated}, indent=1))
        if not stopped:
            taus = json.loads((OUT / "thresholds.json").read_text())["thresholds"]
            trials = [("ex1", i, tau) for i, tau in enumerate(taus)] + [("ex2", len(taus) // 2, taus[len(taus) // 2])]
            for case, i, tau in trials:
                clip(case, f"trial_{i}_{case}", f"{tau:.5g}", {"threshold": tau})
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    if stopped:
        print(f"[t774] {stopped}", flush=True)
        return
    rows = []
    for path in sorted(OUT.glob("gen_*.json")):
        rec = json.loads(path.read_text())
        keys = ("tag", "cache", "wall_s", "reused", "reused_share", "computed_step_s", "reused_step_s")
        rows.append({k: rec.get(k) for k in keys} | {"denoise_s": rec["sections"].get("denoising")})
    (OUT / "pick.json").write_text(json.dumps(rows, indent=1))
    for row in rows:
        print(f"[t774] pick {json.dumps(row)}", flush=True)
    (OUT / "complete").write_text("ok\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t774_arm(mesh_device):
    pipeline, submesh = _pipeline(mesh_device)
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    # per mode: one short warm clip (first of its shape: kernels), then every case and seed not yet done
    done, walls, stopped = [], {}, None
    try:
        for mode in MODES:
            end = lambda a: f"_{a}" if len(ARMS) > 1 else ""
            plan = [(c, s, a, f"{mode}_{c}_s{s}{end(a)}") for c in CASES for s in SEEDS for a in ARMS]
            plan = [p for p in plan if not (OUT / f"gen_{p[3]}.json").exists()]
            for a in ARMS:  # clips of earlier jobs say how long an arm takes
                prev = [json.loads(f.read_text())["wall_s"] for f in OUT.glob(f"gen_{mode}_*_s*{end(a)}.json")] if end(a) else []
                walls.update({a: max(prev)} if prev else {})
            if not plan:
                continue
            if not _room(150):
                stopped = f"no room for {mode}_warm, {END - time.time():.0f}s left"
                break
            pipeline.release_traces()  # a new rung allocates: drop the audio trace, as sulphur's guard does
            prompt, kw = _conditioning(cases[CASES[0]], mode)
            warm = _gen(pipeline, prompt, kw, 100, f"{mode}_warm", steps=WARM_STEPS, cache="off")
            if ARMS != ["off"]:
                _gen(pipeline, prompt, kw, 100, f"{mode}_cache_warm", steps=WARM_STEPS, cache=ALWAYS)
            dense = sum(warm["steps"][1:]) / max(1, len(warm["steps"]) - 1)
            for case, seed, arm, tag in plan:
                need = 1.3 * (walls.get(arm) or walls.get("off") or (STEPS * dense + 30)) + 30
                if not _room(need):
                    stopped = f"no room for {tag}: need {need:.0f}s, {END - time.time():.0f}s left"
                    break
                prompt, kw = _conditioning(cases[case], mode)
                walls[arm] = _gen(pipeline, prompt, kw, seed, tag, cache=arm, save=SAVE)["wall_s"]
                done.append(tag)
            if stopped:
                break
    finally:
        pipeline.release_traces()
    ttnn.synchronize_device(submesh)
    if stopped:
        print(f"[t774] {stopped}", flush=True)
    else:
        (OUT / "complete").write_text("ok\n")
    print(f"[t774] done {len(done)} clips this job; stopped: {stopped}", flush=True)
