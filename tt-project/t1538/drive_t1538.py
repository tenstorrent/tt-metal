# READY1538
"""Device driver of task 1538: ErosMax stream clips with a first and a last picture, the end of the clip.

Copied from task 1534's drive_t1534.py (commit 69d6b4066474, itself trimmed from task 1482's drive_t1482.py); the
arms and the prompt per arm and clip are what changed. One model load of the low-step ErosMax file, loaded as
that driver loads its label v1tl (the load switches come from run1538.sh), then the plan's clips in order.

Clips: 1344x768, 10 s (243 frames), seed 44, with image and last_image:
  clip4  image mid.jpg,  last_image last.jpg
  clip5  image last.jpg, last_image last.jpg
The pictures are 1920x1088 and go to the pipeline as they are: it stretches the first to the canvas and cover-crops
the last (packing.prepare_keyframe_image).

Arms (RULE.txt): the per-request switches of ARMS, nothing else set per request. num_inference_steps is the request's
small forwards + 1, as in drive_t1482.py and drive_t1472.py (`asked = forwards + 1`); the refine forwards come on top.
  S  as served: 3 small + 1 full, the prompt of in/prompt.txt
  T  as S, the prompt of in/prompt-T-<clip>.txt (only the shot lines rewritten; its warm-up clip uses clip4's text)
  R  the card's split, 8 small + 3 full, the prompt of in/prompt.txt, the sampler stays Euler

Plan: for each arm of T1538_ARMS, one warm-up render of clip4 (<arm>-clip4-w: not saved, not timed), then <arm>-clip4
and <arm>-clip5, kept and timed. A clip whose <name>.mp4 and <name>.json exist is not rendered again; an arm with
both kept is skipped whole, its warm-up too.

Kept in T1538_ROOT: <name>.mp4 (the pipeline's yuv420 frames and audio through utils.video.export_video_audio_yuv),
<name>.json (the record, written last: it marks the clip kept), records.jsonl (one line a kept clip; a clip cut
between its line and its json renders again, so the last line of a name counts), setup.jsonl (load, warm-ups, end),
`done` when every clip of the plan is kept, else `stopped` with the reason.
A SIGTERM or the deadline T1538_DEADLINE ends the test clean with the plan unfinished: run1538.sh turns that into
exit 7 (resumable). A clip that raised ends its arm and fails the test at the end (exit 6).
"""
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1538_ROOT"])
DEADLINE = float(os.environ["T1538_DEADLINE"])
IN = Path(os.environ.get("T1538_IN") or Path(__file__).resolve().parent / "in")
LABEL = os.environ.get("T1538_LABEL", "v1tl")
JOB = os.environ.get("T1538_JOB", "")
PLAN_ARMS = [a for a in os.environ.get("T1538_ARMS", "T,R,S").split(",") if a]

WIDTH, HEIGHT, SECONDS, SEED = 1344, 768, 10, 44
CLIPS = {"clip4": ("mid.jpg", "last.jpg"), "clip5": ("last.jpg", "last.jpg")}  # image, last_image
TWO_PASS = {
    "MINIMAX_H3_SAMPLER": "euler",
    "MINIMAX_H3_PROMPT_KEYFRAMES": "0",
    "MINIMAX_H3_LOWRES_STEPS": "3",
    "MINIMAX_H3_LOWRES_SCALE": "2/3",
    "MINIMAX_H3_LOWRES_UPSCALE": "learned",
    "MINIMAX_H3_REFINE_STEPS": "1",
}
# arm: (the per-request switches, the forwards the request asks for, the forwards that run)
ARMS = {
    "S": (TWO_PASS, 3, 4),
    "T": (TWO_PASS, 3, 4),
    "R": ({**TWO_PASS, "MINIMAX_H3_LOWRES_STEPS": "8", "MINIMAX_H3_REFINE_STEPS": "3"}, 8, 11),
}
# the prompt file of an arm's clip; every other arm and clip takes in/prompt.txt
PROMPTS = {("T", "clip4"): "prompt-T-clip4.txt", ("T", "clip5"): "prompt-T-clip5.txt"}
# seconds an arm's first render of a process may add (compiles); sized on task 1482's job 148 and its need table
COLD = {"S": 40.0, "T": 40.0, "R": 50.0}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REQUEST_KEYS = (
    "H3_SOL_DENSE_JOB",
    "MINIMAX_H3_LOWRES_STEPS",
    "MINIMAX_H3_SAMPLER",
    "MINIMAX_H3_LOWRES_SCALE",
    "MINIMAX_H3_REFINE_STEPS",
    "MINIMAX_H3_REFINE_DENOISE",
    "MINIMAX_H3_REFINE_COLOR",
    "MINIMAX_H3_LOWRES_UPSCALE",
    "MINIMAX_H3_LOWRES_KEYFRAME_CLEAN",
    "MINIMAX_H3_FIRST_LATENT_HOLD",
    "MINIMAX_H3_PROMPT_KEYFRAMES",
    "MINIMAX_H3_LAST_ANCHOR",
)
LOAD_KEYS = (
    "H3_SOL_ATTN",
    "H3_VAE_TILE_OVERLAP",
    "MINIMAX_H3_DYNAMIC_LENGTH",
    "MINIMAX_H3_QKV_MM_FIDELITY",
    "MINIMAX_H3_AGMM_MODE",
    "MINIMAX_H3_FF_UP_MM_FIDELITY",
    "MINIMAX_H3_SDPA_MM_FIDELITY",
    "MINIMAX_H3_LOWRES_UPSCALER",
)
# pipeline log lines kept in the record: they show which switches the request took
KEEP = ("anchor", "keyframe", "low-res", "lowres", "refine", "upscale", "sampler", "colour", "prompt encode", "ignored",
        "does not run", "one pass", "program cache misses")  # fmt: skip


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _kept(name):
    return (ROOT / f"{name}.mp4").exists() and (ROOT / f"{name}.json").exists()


def _need(arm, cold):  # task 1482's need_of: a two-pass clip, a one-pass clip; 5 s more for the mp4
    forwards, ran = ARMS[arm][1], ARMS[arm][2]
    warm = 5.0 + forwards * 0.75 + (ran - forwards) * 2.0
    return warm + 5.0 + (COLD[arm] if cold else 0.0)


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1538(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    assert PLAN_ARMS and all(a in ARMS for a in PLAN_ARMS), f"unknown arm in {PLAN_ARMS}"
    # the commit hook ends each file with a newline the request did not have
    prompts = {f: (IN / f).read_text().rstrip("\n") for f in {"prompt.txt", *PROMPTS.values()}}
    assert all(p.strip() for p in prompts.values()), "empty prompt"
    assert len(set(prompts.values())) == len(prompts), "two prompt files hold the same text"
    for f in {f for pair in CLIPS.values() for f in pair}:
        assert (IN / f).exists(), f"no picture {IN / f}"
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert os.environ.get("H3_SOL_ATTN") == "0", "serving loads these modes with H3_SOL_ATTN=0"
    assert Path(os.environ["MINIMAX_H3_LOWRES_UPSCALER"]).exists(), "no upscaler file"
    frames = policy.get_num_frames(SECONDS)
    assert frames == 243, frames

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if (
            not (sub.startswith("transformer") or sub.startswith("comfy_pruned"))
            or get0 is None
            or tt_model.is_loaded()
        ):
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(
                f"T1538 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written"
            )

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1538 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    try:
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
    except KeyboardInterrupt as e:  # a signal in the load: nothing rendered, the next job starts over (exit 7)
        why = f"signal in the load after {time.perf_counter() - t0:.0f} s: {e}"
        _append("setup.jsonl", {"kind": "end", "ran": [], "errors": [], "stopped": [why]})
        (ROOT / "stopped").write_text(why + "\n")
        logger.info(f"T1538 end: {why}")
        return
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    assert pipeline._latent_upscaler is not None, "the learned latent upscaler was not built at load"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_"))}
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "transformer_cache": cached or None,
        "transformer_file": str(getattr(pipeline, "transformer_file", None)), "switches": switches,
        "arms": PLAN_ARMS, "host_load": list(os.getloadavg()),
    })  # fmt: skip
    logger.info(f"T1538 load {load_s} s, weights {weights}")
    assert weights == policy.EROS_MAX_V1_TURBO, weights

    ran, errors, stopped, in_process = [], [], [], {}

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: {need:.0f} s needed, {DEADLINE - time.time():.0f} s left")
            return True
        return False

    def render(arm, clip, warmup):
        name = f"{arm}-{clip}" + ("-w" if warmup else "")
        env, forwards, ran_forwards = dict(ARMS[arm][0]), ARMS[arm][1], ARMS[arm][2]
        prompt_file = PROMPTS.get((arm, clip), "prompt.txt")
        prompt = prompts[prompt_file]
        asked = forwards + 1
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                steps.append(now)
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO")  # fmt: skip
        files = dict(zip(("image", "last_image"), CLIPS[clip]))
        keys = {k: Image.open(IN / f).convert("RGB") for k, f in files.items()}
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        host_load = list(os.getloadavg())
        t = time.perf_counter()
        try:
            out = pipeline(prompt, seed=SEED, on_event=on_event, num_inference_steps=asked, num_frames=frames,
                           height=HEIGHT, width=WIDTH, **keys)  # fmt: skip
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        rec = {
            "name": name, "arm": arm, "clip": clip, "warmup": warmup, "seed": SEED, "seconds": SECONDS,
            "size": [WIDTH, HEIGHT], "frames": frames, "request_env": env, "num_inference_steps": asked,
            "forwards": forwards, "forwards_expected": ran_forwards, "forwards_ran": len(steps),
            "pictures": {k: {"file": f, "sha256": _sha(IN / f), "size": list(keys[k].size)} for k, f in files.items()},
            "prompt_file": prompt_file, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "prompt_chars": len(prompt), "weights": weights,
            "arm_renders_before_in_process": in_process.get(arm, 0),
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "host_load": host_load, "log": lines[:60],
        }  # fmt: skip
        rec["warnings"] = [f"{len(steps)} forwards ran, {ran_forwards} expected"] if len(steps) != ran_forwards else []
        in_process[arm] = in_process.get(arm, 0) + 1
        if warmup:  # not saved, not timed: the record goes to setup.jsonl only
            _append("setup.jsonl", {"kind": "warm-up", **rec})
            logger.info(f"T1538 warm-up {name}: {rec['render_s']} s, steps {rec['step_s']}")
            return
        t1 = time.perf_counter()
        part = ROOT / f"{name}.part.mp4"  # PyAV picks the container by the .mp4 ending
        export_video_audio_yuv(
            out.video, str(part), fps=out.fps, audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
        )
        os.replace(part, ROOT / f"{name}.mp4")
        rec.update(export_s=round(time.perf_counter() - t1, 3), mp4_bytes=(ROOT / f"{name}.mp4").stat().st_size,
                   fps=float(out.fps), sampling_rate=int(out.sampling_rate))  # fmt: skip
        _append("records.jsonl", rec)
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **rec}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1538 kept {name}: {rec['render_s']} s, steps {rec['step_s']}")

    try:
        for arm in PLAN_ARMS:
            todo = [clip for clip in CLIPS if not _kept(f"{arm}-{clip}")]
            if not todo:
                continue
            try:
                if out_of_time(f"{arm}-clip4-w", _need(arm, True) + _need(arm, False)):
                    break
                render(arm, "clip4", True)
                for clip in todo:
                    if out_of_time(f"{arm}-{clip}", _need(arm, False)):
                        break
                    render(arm, clip, False)
                    ran.append(f"{arm}-{clip}")
            except Exception as e:  # noqa: BLE001  the arm ends, the next arm still runs
                errors.append(f"arm {arm}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1538 arm {arm} failed: {type(e).__name__}: {e}")
                (ROOT / f"{arm}.error").write_text(errors[-1] + "\n")
            if stopped:
                break
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    missing = [f"{arm}-{clip}" for arm in PLAN_ARMS for clip in CLIPS if not _kept(f"{arm}-{clip}")]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "stopped": stopped, "missing": missing})
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or errors or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1538 end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
    assert not errors, errors
