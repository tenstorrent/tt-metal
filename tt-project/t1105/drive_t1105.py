# t1105 job driver, one model load (run1105.sh labels `c1344` and `c1024`). Made from tt-project/t1104/drive_t1104.py.
# Rule: /home/smarton/fasth3/private/fine-noise/two-pass-seeds/RULE.txt (written before any clip).
#   Every clip is ONE request: Mystic 0.25, start + last frame, 243 frames, sound, every forward dense
#   (H3_SOL_ATTN=0 at load), the case's clean video prompt.
#   d4    dddd: 4 dense forwards at full size, one pass (num_inference_steps=5, no other setting).
#   arm   4 lcm forwards at the low size, learned latent upscale on the device, 2 lcm refine forwards at full size.
#         1344x768: scale 1/2 (latent 24x42; the task's 26x46 cannot run on 131ab76fe28e: RULE.txt and its remark).
#         1024x768: scale 5/8 (first pass 640x480, latent 30x40), from task 1106's head 1e65a37d3ef8, whose
#         `rows-parity:` line says pass (coordinator update 13:45 PST; RULE.txt addition 12:10 PST, point 5).
#   up    the nearest size above (1344x768: scale 2/3, latent 32x56; 1024x768: scale 3/4, latent 36x48).
# Coordinator update 11:55 PST: at 1344x768 the reference pair renders BOTH arms that run today (arm and up) beside
# dddd; the other seeds then go to one arm (RULE.txt's dated addition: among the arms that fit the time line and are
# not over dddd on both numbers in both scenes, the lower hedgehog whole-frame shimmer, the faster on a tie).
# Order: the warm clips (hedgehog seed 1, not timed, pixels kept), the reference pair (hedgehog 42, alley 6; each arm,
# then dddd), the choice, the other seeds (the chosen arm, then dddd of the same seed).
# The choice: <root>/choice-<width>.json when the CPU step has written it (time and shimmer, m1105.py); else inside
# the job by time alone: exactly one arm at or under the line -> that arm; both -> open, only dddd's other seeds are
# rendered; none -> no further seed at this size (the stop condition).
# Resumable by the <name>.ok markers; a failed request is a recorded row, never the job's end.
import hashlib
import json
import os
import re
import signal
import statistics
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

sys.path.insert(0, os.environ["T1105_DIR"])
import fasth3_ab  # noqa: E402 - the task folder's copy of harness/bin/fasth3_ab.py

ROOT = Path(os.environ["T1105_ROOT"])
DEADLINE = float(os.environ["T1105_DEADLINE"])
JOB = os.environ.get("T1105_JOB", "")
LABEL = os.environ["T1105_LABEL"]
SHA = os.environ["T1105_SHA"]
CASES = json.loads(Path(os.environ["T1105_CASES"]).read_text())
assert not any(w in c["video_prompt"] for c in CASES.values() for w in ("Reference sheet", "Top Row", "Generated video:")), "sheet prompt"
FRAMES_ROOT = Path(os.environ["T1105_FRAMES"])

FRAMES = 243
HEIGHT = 768
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))  # task 1094's
SETTINGS = ("MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_REFINE_STEPS",
            "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE")
TWO = {"MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "4", "MINIMAX_H3_REFINE_STEPS": "2",
       "MINIMAX_H3_LOWRES_UPSCALE": "learned"}
# (width, kind): scale, low latent, low width in the clip's name, expected seconds a steady request
LOW = {(1344, "arm"): ("1/2", "24x42", 672, 8.6), (1344, "up"): ("2/3", "32x56", 896, 9.9),
       (1024, "arm"): ("5/8", "30x40", 640, 7.2), (1024, "up"): ("3/4", "36x48", 768, 7.7)}
DENSE_S = {1344: 9.9, 1024: 7.4}
LIMIT = {1344: 9.3, 1024: 7.0}  # the rule's 'fits' line a size
FRAME_KEY = {"4": "c4-s42", "a": "ca-s6", "x": "cx-s42"}  # the scene's start and last frame, the same for every seed
SEEDS = {"4": (42, 1, 2, 3, 4), "a": (6, 1, 2, 3, 4), "x": (42, 1, 2, 3, 4)}
RAW_CAP = 12.6e9  # bytes of raw frames in the folder at once (the data folder's limit is 15 G)
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "device (dispatch)", "blend  ", "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "sampler",
        "low-res first", "refine pass", "learned latent upscale")
CRC_1102 = {"d4-1344-c4-s42": "a851c9e3"}  # task 1102's dddd hedgehog seed 42 (job 933, tree 3c029caa2783)


def name_of(width, kind, case, seed):
    head = "d4" if kind == "d4" else f"p4s2l{LOW[(width, kind)][2]}"
    return f"{head}-{width}-c{case}-s{seed}"


# r1344, r1024: the two reference arm clips again on the landed commit (update 13:45 PST item 3), in out-landed
ARMS = {"c1344": ("arm", "up"), "c1024": ("arm",), "r1344": ("arm",), "r1024": ("arm",)}[LABEL]  # the arms of the reference pair
FURTHER = {"c1344": True, "c1024": True, "r1344": False, "r1024": False}[LABEL]  # c1024: scale 5/8 runs since task 1106's head (update 13:45 PST)


def items_of(width):
    """(name, case, seed, width, kind, flag): the cell in the order of the header."""
    first = [] if LABEL.startswith("r") else [(k, "4", 1, "warm") for k in ("d4", *ARMS)]
    first += [(k, c, s, "ref") for c, s in (("4", 42), ("a", 6)) for k in (ARMS if LABEL.startswith("r") else (*ARMS, "d4"))]
    done = {(c, s) for _, c, s, _ in first}
    rest = [(k, c, s, "further") for c in "4ax" for s in SEEDS[c] if (c, s) not in done for k in (*ARMS, "d4")]
    return [(name_of(width, k, c, s), c, s, width, k, flag) for k, c, s, flag in first + (rest if FURTHER else [])]


WIDTH = int(LABEL[1:])
assert WIDTH in (1344, 1024)
ITEMS = items_of(WIDTH)
assert len({i[0] for i in ITEMS}) == len(ITEMS)


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "commit": SHA, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _numbers(profile):
    return {k: round(float(v), 4) for k, v in (profile or {}).items() if isinstance(v, (int, float, np.floating))}


def _rows(name):
    path = ROOT / name
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1105_job(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for m in ("stopped", "done"):
        (ROOT / f"{LABEL}.{m}").unlink(missing_ok=True)
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}
    assert {k: v for k, v in switches.items() if k.startswith("H3_SOL_")} == {"H3_SOL_ATTN": "0"}, switches
    assert not any(k in os.environ for k in SETTINGS), "a request setting is in the job's own environment"
    errors_file = ROOT / "errors.json"
    errors = json.loads(errors_file.read_text()) if errors_file.exists() else {}
    build = {}
    net_class = pm.LatentUpscaler

    def timed_build(*a, **kw):
        t = time.perf_counter()
        net = net_class(*a, **kw)
        build["s"] = round(time.perf_counter() - t, 3)
        return net

    pm.LatentUpscaler = timed_build
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    assert pipeline._lowres_weights() == policy.EROS_MAX_V1_TURBO_MYSTIC_025, pipeline._lowres_weights()
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0)
    assert pipeline._pdd is None and pipeline._requested_sol_schedule() is None
    assert pipeline._latent_upscaler is not None, "the learned upscaler is not loaded"
    pipeline._warming_audio_trace, pipeline.trace_audio = getattr(pipeline, "trace_audio", False), False  # as task 1094
    vae = pipeline._vae
    _append("setup.jsonl", {"kind": "load", "label": LABEL, "load_s": round(time.perf_counter() - t0, 3),
                            "upscaler_build_s": build.get("s"), "weights": pipeline._lowres_weights(),
                            "transformer_file": str(pipeline.transformer_file), "trace_denoise": pipeline.trace_denoise,
                            "ladder": list(pipeline.bucket_ladder), "switches": switches,
                            "attention": "dense ring (H3_SOL_ATTN=0)", **fasth3_ab.host_state()})
    warm = set()
    calls = [0]
    gate = {}

    def choice():
        """Which kinds render the other seeds, decided once a job: (the chosen arm or None, dddd too or not)."""
        if "kinds" not in gate:
            times = {}
            for k in ARMS:
                ref = [r["render_s"] for r in _rows("results.jsonl") if r.get("width") == WIDTH and r.get("arm") == k
                       and r.get("flag") == "ref" and not r.get("not_steady")]
                times[k] = {"reference_render_s": ref, "median_s": round(statistics.median(ref), 3) if ref else None}
            file = ROOT / f"choice-{WIDTH}.json"
            if file.exists():
                rec = json.loads(file.read_text())
                arm, how = rec.get("arm"), f"{file.name}: {rec.get('why', '')}"[:300]
                gate["kinds"] = (arm, arm is not None)
            else:
                meds = [times[k]["median_s"] for k in ARMS]
                fits = [k for k in ARMS if times[k]["median_s"] is not None and times[k]["median_s"] <= LIMIT[WIDTH]]
                if None in meds:
                    arm, how, gate["kinds"] = None, "a reference arm clip is missing or not steady: only dddd's seeds", (None, True)
                elif not fits:
                    arm, how, gate["kinds"] = None, "no arm at or under the time line: no further seed at this size", (None, False)
                elif len(fits) == 1:
                    arm, how, gate["kinds"] = fits[0], "the one arm at or under the time line (its shimmer is read after the job)", (fits[0], True)
                else:
                    arm, how, gate["kinds"] = None, "more than one arm fits the time line: the choice waits for the shimmer; only dddd's seeds", (None, True)
            _append("setup.jsonl", {"kind": "gate", "width": WIDTH, "times": times, "limit_s": LIMIT[WIDTH], "arm": arm,
                                    "dddd_seeds": gate["kinds"][1], "how": how})
            logger.info(f"t1105 choice {WIDTH}: {times} against {LIMIT[WIDTH]} s: arm {arm}, dddd seeds {gate['kinds'][1]} ({how})")
        return gate["kinds"]

    def render(name, case, seed, width, kind, flag):
        scale, lowres, _, est = LOW.get((width, kind), (None, None, None, DENSE_S[width]))
        settings = {**TWO, "MINIMAX_H3_LOWRES_SCALE": scale} if lowres else {}
        first, refine = 4, (2 if lowres else 0)
        shape = (width, kind)
        need = 3.5 + est * 1.1 + (0.0 if shape in warm else 45.0)
        if time.time() + need > DEADLINE:
            stopped.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return False
        raw_now = sum(p.stat().st_size for p in ROOT.glob("*.yuv"))
        if raw_now + FRAMES * width * HEIGHT * 3 // 2 > RAW_CAP:
            stopped.append(f"raw frames cap before {name}: {raw_now / 1e9:.1f} G of raw frames wait for the export")
            return False
        marks, steps, lines = {}, [], []

        def on_event(event):
            now, k = time.perf_counter(), type(event).__name__
            if k == "DenoiseStep":
                steps.append(now)
            elif k in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300])
                          if any(k in m.record["message"] for k in KEEP) or fasth3_ab.keep(m.record["message"]) else None,
                          level="INFO")
        keys = {}
        for k, n in (("image", 0), ("last_image", FRAMES - 1)):
            keys[k] = Image.open(FRAMES_ROOT / f"{width}x{HEIGHT}" / f"{FRAME_KEY[case]}-f{n}.png").convert("RGB")
            assert keys[k].size == (width, HEIGHT), keys[k].size
        os.environ["MINIMAX_H3_PROMPT_REUSE"] = "0"
        os.environ.update(settings)
        vae.last_decode_profile = None
        host = fasth3_ab.host_state()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(CASES[case]["video_prompt"], seed=seed, on_event=on_event, num_inference_steps=first + 1,
                           num_frames=FRAMES, height=HEIGHT, width=width, **keys)
        except Exception as e:  # noqa: BLE001 - recorded
            error = e
        finally:
            end = time.perf_counter()
            for k in SETTINGS:
                os.environ.pop(k, None)
            logger.remove(sink)
        calls[0] += 1
        start = marks.get("denoising", [t])[0]
        rec = {"name": name, "arm": kind, "flag": flag, "case": case, "seed": seed, "width": width, "height": HEIGHT,
               "settings": settings, "num_inference_steps": first + 1, "first_forwards": first, "refine_forwards": refine,
               "lowres_latent": lowres, "frames_key": FRAME_KEY[case], "prompt_kind": "clean prompt",
               "prompt_head": CASES[case]["video_prompt"][:80],
               "prompt_sha256": hashlib.sha256(CASES[case]["video_prompt"].encode()).hexdigest()[:12],
               "attention": "dense ring (H3_SOL_ATTN=0)", "render_s": round(end - t, 3), "wall_s": round(end - t, 3),
               "to_denoise_s": round(start - t, 3), "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
               "step_end_s": [round(x - start, 3) for x in steps], "stage_steps": [first, refine] if refine else [first],
               "sections_at": {n: [round(x - t, 3) for x in m] for n, m in marks.items()},
               "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
               "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), **host, "call_in_process": calls[0],
               "pst": time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600)), "log": lines[:80]}
        misses = [x.split("misses:", 1)[1] for x in lines if "program cache misses" in x and "misses:" in x]
        rec["cache_misses"] = sum(int(n) for n in re.findall(r": (\d+)", misses[-1])) if misses else None
        why = [w for w, hit in (("the first clip of its kind and size in this job", shape not in warm),
                                (f"{rec['cache_misses']} program cache misses", bool(rec["cache_misses"])),
                                ("one of the process's first two decodes", calls[0] <= 2)) if hit]
        if why:
            rec["not_steady"] = "; ".join(why)
        rec["kind"] = "warm" if why else "timed"
        warm.add(shape)
        up = [re.search(r"learned latent upscale to \S+ ([\d.]+)s", x) for x in lines]
        rec["upscale_s"] = [float(m.group(1)) for m in up if m]
        new = [x for x in lines if "low-res first" in x or "refine pass" in x]
        if error is None and len(steps) != first + refine:
            error = AssertionError(f"{len(steps)} forwards, wanted {first} + {refine}")
        if error is None and lowres:
            want = (f"low-res first stage: {first} of {first} forwards at latent {lowres}", f"refine pass: {refine} forwards")
            if not all(any(w in x for x in new) for w in want):
                error = AssertionError(f"not the two-pass path: {new}")
            elif len(rec["upscale_s"]) != 1:
                error = AssertionError(f"the learned upscaler ran {len(rec['upscale_s'])} times in the request")
        if error is None and not lowres and (new or rec["upscale_s"]):
            error = AssertionError(f"a request without the settings took a new branch: {new}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            errors[name] = errors.get(name, 0) + 1
            errors_file.write_text(json.dumps(errors))
        else:
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
            frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
            frames.tofile(ROOT / f"{name}.yuv")
            rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
            rec["crc32"] = f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"
            if name in CRC_1102:
                rec["bytes_as_task_1102"] = rec["crc32"] == CRC_1102[name]
            np.save(ROOT / f"{name}.aud.npy", out.audio[0].detach().cpu().float().numpy())
            (ROOT / f"{name}.ok").write_text(JOB + "\n")
            rec["kept"] = rec["ok"] = True
        _append("renders.jsonl", rec)
        if rec.get("kept"):
            _append("results.jsonl", rec)
        logger.info(f"t1105 {name}: {'kept' if rec.get('kept') else rec.get('error')} render {rec['render_s']} s "
                    f"steps {rec['step_s']} upscale {rec['upscale_s']} {rec.get('not_steady', 'steady')}")
        return True

    def todo():
        return [i for i in ITEMS if not (ROOT / f"{i[0]}.ok").exists() and errors.get(i[0], 0) < 2]

    skipped = []
    try:
        for item in todo():
            if item[5] == "further":
                arm, dense = choice()
                if not (dense if item[4] == "d4" else item[4] == arm):
                    skipped.append(item[0])
                    continue
            try:
                if not render(*item):
                    break
            except Exception as e:  # noqa: BLE001 - an item's own set-up or saving failed: recorded, the job goes on
                errors[item[0]] = errors.get(item[0], 0) + 1
                errors_file.write_text(json.dumps(errors))
                _append("renders.jsonl", {"name": item[0], "error": f"outside the pipeline call: {type(e).__name__}: {e}"[:800]})
                logger.info(f"t1105 {item[0]}: {type(e).__name__}: {e}")
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
    left = [i[0] for i in todo() if i[0] not in skipped]
    if stopped:
        (ROOT / f"{LABEL}.stopped").write_text(stopped[0] + "\n")
    (ROOT / f"{LABEL}.done").write_text(f"{JOB} left: {' '.join(left) or 'none'}\n")
    _append("setup.jsonl", {"kind": "end", "label": LABEL, "stopped": stopped[:1], "left": left, "errors": errors,
                            "skipped_by_the_choice": skipped})
