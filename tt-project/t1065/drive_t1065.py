# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1065 blx04 driver (from #979's drive_t979.py and #1059's drive_t1059.py): the Mystic stream clip, measured.

Mystic 0.25 as served (v1tm025, a t2va pipeline as sulphur's keyframe worker: yuv420, no warm-up, the audio decode
traced, serving's 2048-row denoise ladder), 4 forwards, Sol attention with serving's switches (run1065.sh), a start
and a last frame, 1344x768. T1065_LABEL: s10 (243 frames) or s4 (107 frames); one model load a job.

Arms, each a block (fasth3_ab, #866), set per request through H3_SOL_DENSE_STEPS:
  d3  3 dense forwards then 1 sparse (ddds, the control: what serving runs)
  d2  2 dense, 2 sparse (ddss)
  d1  1 dense, 3 sparse (dsss)
A block opens with one untimed clip (two at the start of the process: the first decodes the audio untraced, then the
audio trace is captured as the tree's own warm-up captures it, so no program compiles under the live trace), then the
clips of cases.json (kind `timed`). The first clip of blocks d2 and d1 also shows what a change of the dense-forward
count between two requests costs. In the s10 job, when time is left after a block's clips, one more clip (kind
`chain`): the second clip of a chained pair, which starts on the last decoded frame of that block's c4-s42 clip and
ends on the source clip's first frame (seed 142).

Per clip, in <root>/results.jsonl: wall time of the pipeline call, its sections, each forward's end, the dense or
sparse flag the pipeline gave the transformer at every step (observed), the VAE decode profile, the host parts of
the prompt encode, the rung, program counts, host load. Outside the timed call: the decoded yuv420p frames raw in
frames/<tag>.yuv, the float audio in audio/<tag>.npy and the /v1 export (x264 ultrafast crf 20, no sharpen) as
<tag>.mp4, which marks the clip as kept: a rerun resumes.
Copied into the job's tree copy for one broker job, removed after; never on a code branch.
"""
from __future__ import annotations

import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

sys.path.insert(0, os.environ["T1065_DIR"])  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

import torch  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ROOT = Path(os.environ["T1065_ROOT"])
DEADLINE = float(os.environ["T1065_DEADLINE"])
LABEL = os.environ["T1065_LABEL"]
CASES = json.loads(Path(os.environ["T1065_CASES"]).read_text())["clips"]
JOB = os.environ.get("T1065_JOB", "")
FRAMES = {"s10": 243, "s4": 107}[LABEL]
HEIGHT, WIDTH, FORWARDS = 768, 1344, 4
ARMS = (("d3", 3), ("d2", 2), ("d1", 1))
DENSE_ENV = "H3_SOL_DENSE_STEPS"
CHAIN = LABEL == "s10"
CHAIN_SEED = 142
#: serving's ladder extension (sulphur ltx-server worker.py, h3_dense_ladder): a rung every 2048 rows up to 131072
BUCKET_STEP, DENSE_TOP = 2048, 131072
#: a warm clip before this job measured one (seconds), and what a compiling clip adds
CLIP_S = {243: 9.6, 107: 4.6}[FRAMES]
COLD_S = 14
SAVE_S = {243: 1.6, 107: 0.8}[FRAMES]
KEEP = ("packed sequence", "program cache misses", "denoise breakdown", "attention: ", "encoding ", "adaLN tables",
        "does not apply to this request")
PACKED = re.compile(r"packed sequence (\d+) -> bucket (\d+)")

FLAGS: list[bool] = []
_set_dense = MiniMaxH3Transformer3DModel.set_sol_dense_step


def _record_dense(self, dense):
    FLAGS.append(bool(dense))
    return _set_dense(self, dense)


MiniMaxH3Transformer3DModel.set_sol_dense_step = _record_dense


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(rec, name="results.jsonl"):
    """results.jsonl holds clips only (fasth3_ab reads it); the load and the audio trace go to events.jsonl."""
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _plain(profile):
    """The VAE decode profile as JSON: numbers, and lists of numbers."""
    out = {}
    for key, value in (profile or {}).items():
        if isinstance(value, (bool, int, str)):
            out[key] = value
        elif isinstance(value, float):
            out[key] = round(value, 4)
        elif isinstance(value, (list, tuple)) and all(isinstance(v, (int, float)) for v in value):
            out[key] = [round(float(v), 4) for v in value]
    return out


def _rgb(frame):
    """One planar yuv420p frame (H * 3 // 2, W) uint8, BT.601 limited range (the tree's yuv_d2h), as an RGB picture."""
    h, w = HEIGHT, WIDTH
    y = frame[:h].astype(np.float32)
    cb = np.asarray(Image.fromarray(np.ascontiguousarray(frame[h : h + h // 4].reshape(h // 2, w // 2))).resize((w, h), Image.BILINEAR), dtype=np.float32)
    cr = np.asarray(Image.fromarray(np.ascontiguousarray(frame[h + h // 4 :].reshape(h // 2, w // 2))).resize((w, h), Image.BILINEAR), dtype=np.float32)
    y, cb, cr = 1.164383 * (y - 16.0), cb - 128.0, cr - 128.0
    rgb = np.stack([y + 1.596027 * cr, y - 0.391762 * cb - 0.812968 * cr, y + 2.017232 * cb], axis=-1)
    return Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), "RGB")


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1065(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    for sub in ("frames", "audio"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    serving = {key: os.environ.get(key) for key in ("H3_SOL_ATTN", "H3_SOL_TAU", "MINIMAX_H3_ADALN_PRECOMPUTE_ROWS")}
    assert serving == {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "MINIMAX_H3_ADALN_PRECOMPUTE_ROWS": "160"}, serving
    stem = Path(os.environ["H3_TRANSFORMER_FILE"]).stem
    assert stem == "v1tm025", stem

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    # serving's ladder: 10 s with two keyframes pads to 77824 rows there, to 82688 on the tree's own 4x8 ladder
    tree_ladder, sp = tuple(pipeline.bucket_ladder), pipeline.sp_factor
    assert isinstance(sp, int) and not pipeline.trace_denoise and pipeline.bucket_denoise, "not a bucketed, untraced denoise"
    assert not getattr(pipeline, "dynamic_length", False) and BUCKET_STEP % (sp * 32) == 0
    top = min(DENSE_TOP, tree_ladder[-1])
    extra = set(range(BUCKET_STEP * -(-tree_ladder[0] // BUCKET_STEP), top + 1, BUCKET_STEP)) - set(tree_ladder)
    pipeline.bucket_ladder = tuple(sorted(set(tree_ladder) | extra))
    trace_audio_preset = bool(pipeline.trace_audio)
    setup = {"kind": "load", "up_s": round(time.perf_counter() - t0, 1), "file": str(pipeline.transformer_file),
             "frames": FRAMES, "trace_denoise": bool(pipeline.trace_denoise), "trace_audio_preset": trace_audio_preset,
             "coresident": bool(getattr(pipeline, "coresident", False)), "tree_ladder": list(tree_ladder),
             "rungs": len(pipeline.bucket_ladder), "rungs_added": len(extra), "programs": mesh_device.num_program_cache_entries(),
             "job": JOB, "label": LABEL, "pid": os.getpid(), "host": os.uname().nodename,
             "utc": time.strftime("%F %T", time.gmtime()),
             "switches": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}}
    _append(setup, "events.jsonl")
    logger.info(f"t1065 pipeline up {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")

    req: dict = {}
    # host and dispatch parts of the prompt encode (the `encoder` section holds the text and both keyframes' vision tokens)
    build0 = pipeline._build_presentation

    def build(*a, **kw):
        t = time.perf_counter()
        out = build0(*a, **kw)
        req["presentation_s"] = req.get("presentation_s", 0.0) + time.perf_counter() - t
        return out

    pipeline._build_presentation = build
    tower0 = pipeline._prepare_vision_tower

    def prepare_tower(*a, **kw):
        tower = tower0(*a, **kw)
        try:
            if not getattr(tower, "_t1065_timed", False):
                forward0 = tower.forward

                def forward(*fa, **fkw):
                    t = time.perf_counter()
                    out = forward0(*fa, **fkw)
                    req["vision_forward_s"] = req.get("vision_forward_s", 0.0) + time.perf_counter() - t
                    return out

                tower.forward = forward
                tower._t1065_timed = True
        except Exception as error:  # the timing is extra: never cost the clip
            req["vision_timing"] = f"not patched: {type(error).__name__}"
        return tower

    pipeline._prepare_vision_tower = prepare_tower
    keyframes0 = pipeline._encode_keyframes

    def encode_keyframes(*a, **kw):
        t = time.perf_counter()
        out = keyframes0(*a, **kw)
        req["keyframe_encode_s"] = req.get("keyframe_encode_s", 0.0) + time.perf_counter() - t
        return out

    pipeline._encode_keyframes = encode_keyframes

    audio = {"traced_at": None}

    def gen(arm, dense, prompt, seed, first, last):
        os.environ[DENSE_ENV] = str(dense)
        ev, lines = [], []

        def on_event(event):
            ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

        sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO",
                          filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP))
        del FLAGS[:]
        req.clear()
        state = fasth3_ab.host_state()
        before = mesh_device.num_program_cache_entries()
        try:
            t0 = time.perf_counter()
            out = pipeline(prompt, image=first, last_image=last, seed=seed, num_frames=FRAMES, height=HEIGHT, width=WIDTH,
                           num_inference_steps=FORWARDS + 1, on_event=on_event)
            t1 = time.perf_counter()
            video = out.video.result() if hasattr(out.video, "result") else out.video
            t2 = time.perf_counter()
        finally:
            logger.remove(sink)
        after = mesh_device.num_program_cache_entries()
        open_, dur, start, steps = {}, {}, {}, []
        for kind, name, t in ev:
            if kind == "SectionStart":
                open_[name] = t
                start.setdefault(name, t)
            elif kind == "SectionEnd" and name in open_:
                dur[name] = dur.get(name, 0.0) + t - open_.pop(name)
            elif kind == "DenoiseStep":
                steps.append(t)
        den = start.get("denoising", t0)
        flags = "".join("d" if flag else "s" for flag in FLAGS)
        want = "d" * dense + "s" * (FORWARDS - dense)
        assert flags == want and len(steps) == FORWARDS, f"{arm}: the pipeline ran {flags} over {len(steps)} forwards, not {want}"
        packed = next((m for m in map(PACKED.search, lines) if m), None)
        rec = {"wall_s": round(t1 - t0, 4), "video_result_s": round(t2 - t1, 4),
               "sections_s": {key: round(v, 4) for key, v in dur.items()},
               "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
               "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
               "stage_steps": [dense, FORWARDS - dense], "sol_flags": flags, "dense_steps": dense,
               "sol": repr(pipeline._sol_schedule), "log": lines,
               "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
               "decode_profile": _plain(getattr(pipeline._vae, "last_decode_profile", None)),
               "encode_parts_s": {k: round(v, 4) for k, v in req.items() if isinstance(v, float)},
               "vision_timing": req.get("vision_timing", "ok"),
               "packed_rows": int(packed.group(1)) if packed else None, "rung": int(packed.group(2)) if packed else None,
               "programs_before": before, "programs_after": after,
               "trace_audio": bool(pipeline.trace_audio),
               "programs_since_audio_trace": None if audio["traced_at"] is None else after - audio["traced_at"],
               "arm": arm, "seed": seed, "frames": FRAMES, "forwards": FORWARDS, "job": JOB, "label": LABEL,
               "host": os.uname().nodename, "utc": time.strftime("%F %T", time.gmtime()), **state}
        return out, video, rec

    def save(tag, out, video, rec):
        t = time.perf_counter()
        tmp = ROOT / "frames" / f"{tag}.yuv.tmp"
        np.ascontiguousarray(video).tofile(tmp)
        os.replace(tmp, ROOT / "frames" / f"{tag}.yuv")
        np.save(ROOT / "audio" / f"{tag}.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
        rec["save_s"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        export_video_audio_yuv(video, str(ROOT / f"{tag}.tmp.mp4"), fps=out.fps,
                               audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
        os.replace(ROOT / f"{tag}.tmp.mp4", ROOT / f"{tag}.mp4")  # the mp4 marks the clip as kept
        rec.update(export_s=round(time.perf_counter() - t, 3), sampling_rate=int(out.sampling_rate), fps=int(out.fps),
                   video_shape=list(video.shape), export="x264 ultrafast crf 20, no sharpen (the /v1 export)")

    def capture_audio_trace():
        """As the tree's `_capture_audio`, at this job's one length: a capture, then one replay (it compiles `ttnn.copy`)."""
        t = time.perf_counter()
        decoder = pipeline._prepare_audio_decoder()
        latents = torch.zeros(2, pipeline.audio_config["latent_channels"], audio_latent_num_frames(FRAMES))
        before = mesh_device.num_program_cache_entries()
        for _ in range(2):
            decoder(latents, traced=True)
        pipeline.trace_audio, pipeline._warming_audio_trace = True, False
        audio["traced_at"] = mesh_device.num_program_cache_entries()
        note = {"kind": "audio-trace", "took_s": round(time.perf_counter() - t, 2), "programs_added": audio["traced_at"] - before,
                "job": JOB, "label": LABEL}
        _append(note, "events.jsonl")
        logger.info(f"t1065 audio trace {json.dumps(note)}")

    def pictures(case):
        return Image.open(case["first"]).convert("RGB"), Image.open(case["last"]).convert("RGB")

    est, first_clip, stopped = CLIP_S, True, None
    left_blocks = [(arm, dense, [c for c in CASES if not (ROOT / f"{arm}-{c['name']}.mp4").exists()]) for arm, dense in ARMS]
    try:
        for arm, dense, cases in left_blocks:
            chain_tag = f"{arm}-chain2-c4-s42"
            want_chain = CHAIN and not (ROOT / f"{chain_tag}.mp4").exists()
            if not cases and not want_chain:
                continue
            warm_case = (cases or CASES)[0]
            clips = [(warm_case, "warm")] * (2 if first_clip else 1) + [(case, "timed") for case in cases]
            chain_start = None
            for index, (case, kind) in enumerate(clips):
                cold = first_clip or (kind == "warm" and index == 0)
                need = est + (SAVE_S if kind == "timed" else 0) + (COLD_S + 45 if first_clip else COLD_S if cold else 0)
                if not first_clip and time.time() + need + 10 > DEADLINE:
                    raise _OutOfTime(f"before {arm} {case['name']} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                if first_clip and trace_audio_preset:
                    # nothing is compiled yet: this clip decodes its audio untraced (as the tree's warm-up does), the
                    # trace is captured after it
                    pipeline.trace_audio, pipeline._warming_audio_trace = False, True
                first, last = pictures(case)
                out, video, rec = gen(arm, dense, case["video_prompt"], case["seed"], first, last)
                tag = f"{arm}-{case['name']}"
                rec.update(kind=kind, tag=tag, clip=case["name"], first=case["first"], last=case["last"])
                if kind == "timed":
                    save(tag, out, video, rec)
                    if case["name"] == "c4-s42":
                        chain_start = _rgb(np.array(video[-1]))
                compiled = rec["programs_after"] > rec["programs_before"]
                if not compiled and kind != "warm":
                    est = rec["wall_s"]
                del out, video
                _append(rec)
                logger.info(f"t1065 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
                if first_clip:
                    first_clip = False
                    if trace_audio_preset:
                        capture_audio_trace()
            if want_chain:
                # the second clip of a chained pair: only when the blocks still to run keep their time
                order = [name for name, _ in ARMS]
                later = sum(len(c) + 1 for name, _, c in left_blocks if c and order.index(name) > order.index(arm))
                need = (est + SAVE_S) * (1 + later) + COLD_S * bool(later)
                if chain_start is None and (ROOT / "frames" / f"{arm}-c4-s42.yuv").exists():
                    size = HEIGHT * 3 // 2 * WIDTH
                    with (ROOT / "frames" / f"{arm}-c4-s42.yuv").open("rb") as f:
                        f.seek((FRAMES - 1) * size)
                        chain_start = _rgb(np.frombuffer(f.read(size), dtype=np.uint8).reshape(HEIGHT * 3 // 2, WIDTH))
                if chain_start is None or first_clip or time.time() + need + 10 > DEADLINE:
                    logger.warning(f"t1065 chain clip of {arm} left out: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                else:
                    case = CASES[0]
                    assert case["name"] == "c4-s42", case["name"]
                    os.environ[DENSE_ENV] = str(dense)
                    out, video, rec = gen(arm, dense, case["video_prompt"], CHAIN_SEED, chain_start, Image.open(case["first"]).convert("RGB"))
                    rec.update(kind="chain", tag=chain_tag, clip="chain2-c4-s42", first=f"last decoded frame of {arm}-c4-s42",
                               last=case["first"])
                    chain_start.save(ROOT / "frames" / f"{chain_tag}-start.png")
                    save(chain_tag, out, video, rec)
                    del out, video
                    _append(rec)
                    logger.info(f"t1065 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
    except _OutOfTime as stop:
        stopped = str(stop)
    finally:
        os.environ.pop(DENSE_ENV, None)
    missing = [f"{arm}-{c['name']}" for arm, _ in ARMS for c in CASES if not (ROOT / f"{arm}-{c['name']}.mp4").exists()]
    if stopped or missing:
        (ROOT / "stopped").write_text(f"{stopped or 'clips missing'}: {' '.join(missing)}\n")
        logger.warning(f"t1065 out of time, a rerun resumes: {stopped}; missing {missing}")
        return
    (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC job {JOB}\n")
    logger.info("t1065 done")
