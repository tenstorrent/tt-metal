# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1070 blx04 driver for the prompt-encode reuse (MINIMAX_H3_PROMPT_REUSE, from drive_t1070.py): one t2va pipeline
of Mystic 0.25 (v1tm025), loaded once with sulphur's worker switches (set by run1070.sh before the load), yuv420,
warmup=False.

One request, one seed: the start and last frame of T1070_CASE with its prompt, 1344x768, 4 forwards, at the one
length T1070_LENGTH names: 10s (243 frames) or 4s (97 frames). One length a job: job 793 ran 4 s after 10 s in one
process and its first 4 s clip raised in the audio decode ("audio CCL is not prepared for this decoder/shape; warm
before capture"), which a second length needs the pipeline's warm-up for. The arms run as blocks, the first clip of
a block untimed:
  warm    2 clips, reuse off (the first is the cold clip)
  off     4 clips, MINIMAX_H3_PROMPT_REUSE=0: the encoder runs, nothing is remembered
  first   3 clips, reuse on, the remembered requests forgotten before each: the encoder runs, nothing is read back
  second  3 clips, reuse on, the kept encodes dropped before each and their keys left: the encoder runs and its
          result is read back and kept
  hit     4 clips, reuse on: the kept encode is uploaded
  two     2 clips, reuse on, H3_SOL_DENSE_STEPS_JOB=2;  one  2 clips, the same at 1
The switches are set in the environment around the pipeline call and restored after it, as sulphur's request_env
does. Each clip records its section times, step end times, dense/sparse flags, the pipeline's kept log lines, program
counts and the sha256 of the decoded frames and of the audio. At the end, outside any clip, one probe encodes the
prompt once more and records whether every device holds the same bytes and what one readback and one upload take.
The rule (RULE-reuse.txt, written before the job) is applied at the end and saved as verdict.json. A preempted job
starts over: the clips need one process.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image, ImageOps

sys.path.insert(0, os.environ["T1070_DIR"])  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

import torch  # noqa: E402
import ttnn  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import policy  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402

ROOT = Path(os.environ["T1070_ROOT"])
CASE = json.loads(Path(os.environ["T1070_CASE"]).read_text())
DEADLINE = float(os.environ["T1070_DEADLINE"])
REUSE, SWITCH = pm._PROMPT_REUSE_ENV, policy.SOL_DENSE_STEPS_JOB_ENV
FORWARDS, SEED, HEIGHT, WIDTH = 4, 4243, 768, 1344
#: arm: MINIMAX_H3_PROMPT_REUSE for its clips (None: unset, the default); what is done before each clip to the
#: requests the pipeline remembers (None; "forget": all forgotten, so the clip is a request seen for the first time;
#: "seen": the keys stay and the kept encodes go, so the clip is a request seen once before); H3_SOL_DENSE_STEPS_JOB
#: (None: unset); whether the encoder must run; the readbacks of the encode a clip must do
ARMS = {"warm": ("0", None, None, True, 0), "off": ("0", None, None, True, 0),
        "first": (None, "forget", None, True, 0), "second": (None, "seen", None, True, 1),
        "hit": (None, None, None, False, 0), "two": (None, None, "2", False, 0), "one": (None, None, "1", False, 0)}
BLOCKS = [("warm", 2), ("off", 4), ("first", 3), ("second", 3), ("hit", 4), ("two", 2), ("one", 2)]
LENGTHS = [(name, frames) for name, frames in (("10s", 243), ("4s", 97)) if name == os.environ["T1070_LENGTH"]]
assert LENGTHS, os.environ["T1070_LENGTH"]
SAME = ("warm", "off", "first", "second", "hit")  # the arms whose clips must be the same bytes
KEEP = ("denoise breakdown", "program cache misses", "attention:", SWITCH, "captured", "adaLN tables",
        "prompt encode reused", "presentation tokens on device")

#: job 784's clips of the same request and seed (reuse not in its tree): clip -> (frames sha256, audio sha256)
_EARLIER = ROOT.parent / "4366b7002057-sw" / "results.jsonl"
EARLIER = {row["clip"]: (row["frames_sha256"], row["audio_sha256"])
           for row in map(json.loads, _EARLIER.read_text().splitlines())} if _EARLIER.exists() else {}

FLAGS: list[bool] = []
_set_dense = MiniMaxH3Transformer3DModel.set_sol_dense_step


def _record_dense(self, dense):
    FLAGS.append(bool(dense))
    return _set_dense(self, dense)


MiniMaxH3Transformer3DModel.set_sol_dense_step = _record_dense

READBACKS: list[float] = []
_read_back = pm.local_device_to_torch


def _timed_read_back(tensor):
    t = time.perf_counter()
    host = _read_back(tensor)
    READBACKS.append(round(time.perf_counter() - t, 4))
    return host


pm.local_device_to_torch = _timed_read_back


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _gen(pipeline, mesh_device, arm, num_frames, frames):
    reuse, before, dense, _, _ = ARMS[arm]
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(lambda m: lines.append(m.record["message"][:400]), level="INFO",
                      filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP))
    del FLAGS[:], READBACKS[:]
    programs = mesh_device.num_program_cache_entries()
    if before == "forget":
        pipeline._prompt_reuse.clear()
    elif before == "seen":
        for key in pipeline._prompt_reuse:
            pipeline._prompt_reuse[key] = None
    was = {name: os.environ.pop(name, None) for name in (REUSE, SWITCH)}
    for name, value in ((REUSE, reuse), (SWITCH, dense)):
        if value is not None:
            os.environ[name] = value
    try:
        t0 = time.perf_counter()
        out = pipeline(CASE["video_prompt"], seed=SEED, num_frames=num_frames, height=HEIGHT, width=WIDTH,
                       num_inference_steps=FORWARDS + 1, on_event=on_event, **frames)
        t1 = time.perf_counter()
    finally:
        for name, value in was.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value
        logger.remove(sink)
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
    ends = [round(t - den, 4) for t in steps]  # from the start of the denoising section
    rec = {"wall_s": round(t1 - t0, 4), "sections_s": {key: round(v, 4) for key, v in dur.items()},
           "section_start_s": {key: round(v - t0, 4) for key, v in start.items()}, "step_end_s": ends,
           "step_s": [round(b - a, 4) for a, b in zip([0.0, *ends], ends)],
           "to_first_step_s": round(den - t0 + ends[0], 4) if ends else None,
           "flags": "".join("d" if flag else "s" for flag in FLAGS), "log": lines,
           "encoded": any("presentation tokens on device" in line for line in lines),
           "reused": any("prompt encode reused" in line for line in lines),
           "readback_s": list(READBACKS), "remembered": len(pipeline._prompt_reuse),
           "kept": sum(kept is not None for kept in pipeline._prompt_reuse.values()),
           "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
           "programs_before": programs, "programs_after": mesh_device.num_program_cache_entries()}
    return out, rec


def _probe(pipeline, mesh_device, frames):
    """Outside any clip: does every device hold the same encode, and what do one readback and one upload take."""
    sources = [ImageOps.exif_transpose(frames[key]).convert("RGB") for key in ("image", "last_image")]
    fitted = [pm.prepare_keyframe_image(k, HEIGHT, WIDTH, stretch=(i == 0)) for i, k in enumerate(sources)]
    t = time.perf_counter()
    key = pm.prompt_reuse_key("fl2va", CASE["video_prompt"], fitted)
    key_s = time.perf_counter() - t
    embeds, tags = pipeline.encode_prompt(CASE["video_prompt"], keyframes=fitted)
    ttnn.synchronize_device(mesh_device)
    parts = [ttnn.to_torch(part).contiguous().view(torch.uint8) for part in ttnn.get_device_tensors(embeds)]
    differ = sum(not torch.equal(parts[0], part) for part in parts[1:])
    t = time.perf_counter()
    host = _read_back(embeds)
    read_s = time.perf_counter() - t
    uploads = []
    for _ in range(3):
        t = time.perf_counter()
        up = pm.bf16_tensor(host, device=mesh_device)
        ttnn.synchronize_device(mesh_device)
        uploads.append(round(time.perf_counter() - t, 4))
        ttnn.deallocate(up)
    ttnn.deallocate(embeds)
    return {"devices": len(parts), "devices_differing_from_first": differ, "shape": list(host.shape),
            "dtype": str(host.dtype), "tags": int(tags.shape[0]), "key_s": round(key_s, 4), "key_parts": len(key),
            "readback_s": round(read_s, 4), "upload_s": uploads}


def _mean(rows, pick):
    values = [pick(row) for row in rows]
    return round(sum(values) / len(values), 4) if values else None


def _verdict(recs, probe):
    """RULE-reuse.txt, as written before the job."""
    checks, numbers = {}, {}
    for length, _ in LENGTHS:
        rows = [rec for rec in recs if rec["length"] == length]
        if not rows:
            continue
        ran = {arm for arm, _ in BLOCKS if sum(rec["arm"] == arm for rec in rows) == dict(BLOCKS)[arm]}
        same = [rec for rec in rows if rec["arm"] in SAME]
        after_warm = [rec for rec in rows if rec["arm"] != "warm"]
        checks[f"{length}: every block ran"] = len(ran) == len(BLOCKS)
        checks[f"{length}: off, first, second and hit clips are the same bytes (frames and audio)"] = (
            len({(rec["frames_sha256"], rec["audio_sha256"]) for rec in same}) == 1 and set(SAME) <= ran)
        checks[f"{length}: the encoder ran exactly where it must, and only a second request read its encode back"] = all(
            rec["encoded"] == ARMS[rec["arm"]][3] and rec["reused"] != ARMS[rec["arm"]][3]
            and len(rec["readback_s"]) == ARMS[rec["arm"]][4] for rec in rows)
        checks[f"{length}: no program compiled on a steady clip"] = all(
            rec["programs_after"] == rec["programs_before"] and not any(rec["cache_misses"].values())
            for rec in after_warm if not rec["drop"])
        checks[f"{length}: each switch arm repeats itself"] = all(
            len({(rec["frames_sha256"], rec["audio_sha256"]) for rec in rows if rec["arm"] == arm}) == 1
            for arm in ("two", "one") if arm in ran)
        steady = {arm: [rec for rec in rows if rec["arm"] == arm and not rec["drop"]] for arm, _ in BLOCKS}
        table = {arm: {"clips": len(kept), "wall_s": _mean(kept, lambda r: r["wall_s"]),
                       "wall_spread_s": round(max(r["wall_s"] for r in kept) - min(r["wall_s"] for r in kept), 4)
                       if kept else None,
                       "readback_s": _mean([r for r in kept if r["readback_s"]], lambda r: r["readback_s"][0]),
                       "encoder_s": _mean(kept, lambda r: r["sections_s"].get("encoder", 0.0)),
                       "to_first_step_s": _mean(kept, lambda r: r["to_first_step_s"]),
                       "sections_s": {key: _mean(kept, lambda r, key=key: r["sections_s"].get(key, 0.0))
                                      for key in (kept[0]["sections_s"] if kept else {})},
                       "step_s": [_mean(kept, lambda r, i=i: r["step_s"][i]) for i in range(FORWARDS)] if kept else [],
                       "flags": sorted({rec["flags"] for rec in kept})}
                 for arm, kept in steady.items() if arm != "warm"}
        numbers[length] = table
        numbers[length]["programs_added_by_first_clips"] = {
            rec["arm"]: rec["programs_after"] - rec["programs_before"] for rec in after_warm if rec["drop"]}
        if length == "10s" and EARLIER:
            numbers[length]["same_bytes_as_job_784"] = {
                arm: {(rec["frames_sha256"], rec["audio_sha256"]) for rec in rows if rec["arm"] == arm} == {EARLIER[was]}
                for arm, was in (("off", "unset_a"), ("hit", "unset_a"), ("two", "two"), ("one", "one"))
                if arm in ran and was in EARLIER}
        if set(SAME) <= ran:
            saves = round(table["off"]["wall_s"] - table["hit"]["wall_s"], 4)
            costs = round(table["first"]["encoder_s"] - table["off"]["encoder_s"], 4)
            numbers[length]["hit_saves_wall_s"], numbers[length]["first_costs_s"] = saves, costs
            numbers[length]["hit_saves_s"] = round(table["off"]["encoder_s"] - table["hit"]["encoder_s"], 4)
            numbers[length]["second_costs_s"] = round(table["second"]["encoder_s"] - table["off"]["encoder_s"], 4)
            checks[f"{length}: a first request's encoder section is at most 0.05 s over off's"] = costs <= 0.05
            checks[f"{length}: a hit clip is shorter than an off clip by more than either arm's spread"] = (
                saves > max(table["off"]["wall_spread_s"], table["hit"]["wall_spread_s"]))
    checks["the length ran"] = len(numbers) == len(LENGTHS)
    checks["every device holds the same encode"] = bool(probe) and probe.get("devices_differing_from_first") == 0
    return {"pass": all(checks.values()), "checks": checks, "numbers": numbers, "probe": probe}


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1070(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in (REUSE, SWITCH):
        os.environ.pop(name, None)
    frames = {"image": Image.open(CASE["first"]).convert("RGB"), "last_image": Image.open(CASE["last"]).convert("RGB")}
    t0 = time.perf_counter()
    pipeline = pm.MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    setup = {"up_s": round(time.perf_counter() - t0, 1), "file": str(pipeline.transformer_file),
             "trace_denoise": bool(pipeline.trace_denoise), "trace_audio": bool(pipeline.trace_audio),
             "sol": repr(pipeline._requested_sol_schedule()), "programs": mesh_device.num_program_cache_entries(),
             "case": {key: CASE[key] for key in ("ex", "first", "last")}, "seed": SEED, "forwards": FORWARDS}
    logger.info(f"t1070 pipeline up {json.dumps(setup)}")
    (ROOT / "setup.json").write_text(json.dumps(setup) + "\n")
    recs, stopped = [], None
    for length, num_frames in LENGTHS:
        for arm, clips in BLOCKS:
            for n in range(clips):
                name = f"{length}_{arm}{n + 1}"
                if time.time() + (75 if arm == "warm" and n == 0 else 14) > DEADLINE:
                    stopped = stopped or f"before {name}: {DEADLINE - time.time():.0f} s left"
                    break
                state = fasth3_ab.host_state()
                logger.info(f"t1070 clip {name} starts")
                out, rec = _gen(pipeline, mesh_device, arm, num_frames, frames)
                rec.update(state, clip=name, length=length, arm=arm, drop=(n == 0), job=os.environ.get("T1070_JOB", ""),
                           host=os.uname().nodename, utc=time.strftime("%F %T", time.gmtime()))
                clip = out.video.result() if hasattr(out.video, "result") else out.video
                clip = np.ascontiguousarray(clip)  # the decoded frames, raw, before any encode
                sound = torch.as_tensor(out.audio[0]).float().cpu().numpy()
                rec.update(frames_shape=list(clip.shape), frames_sha256=hashlib.sha256(clip.tobytes()).hexdigest(),
                           audio_sha256=hashlib.sha256(sound.tobytes()).hexdigest())
                del out, clip, sound
                recs.append(rec)
                with (ROOT / "results.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                logger.info(f"t1070 clip {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
            if stopped:
                break
        if stopped:
            break
    probe = {}
    if time.time() + 20 <= DEADLINE:
        try:
            probe = _probe(pipeline, mesh_device, frames)
        except Exception as err:  # the probe is extra: its failure is recorded, the clips' rows stand
            probe = {"error": f"{type(err).__name__}: {err}"[:400]}
        logger.info(f"t1070 probe {json.dumps(probe)}")
    verdict = _verdict(recs, probe)
    (ROOT / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    logger.info(f"t1070 verdict {json.dumps(verdict)}")
    if stopped:
        (ROOT / "stopped").write_text(stopped + "\n")
        logger.warning(f"t1070 out of time {stopped}: a rerun starts over")
        return
    (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
