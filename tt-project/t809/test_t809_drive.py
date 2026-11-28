# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t809 device driver (from t893's; copied into the job's tree snapshot, never committed to the code branch).

Review of the row-parallel to_out switch (MINIMAX_H3_TO_OUT_ROW_PARALLEL) on 10Eros-Max v1.0 as sulphur serves it
(task t2va, yuv420, warmup off, 1344x768, 8 forwards), one model load a job.

T809_MODE=smoke: the process starts with the flag set, so the product builds the model row-parallel and writes its
weight cache. At each length of T809_LENGTHS: one untimed and one kept clip of seed 0. The kept clip's hashes are
the anchors the A/B jobs compare their switched model with (anchor.json).

T809_MODE=ab (one length, T809_FRAMES): the process starts with the flag unset and runs the arms as blocks,
off (2 untimed clips, then seeds 0 and 1) | on (1 untimed, seeds 0 1) | off (same) | on (same): file `done`. With
T809_EXTRAS=1, when a clip is under 40 dB against the other arm's clip of its seed, seeds 2-4 follow in both arms
for the 5-seed look (kind "extra"): file `done-extras`.
The product reads the flag where it builds an attention, so between blocks _set_arm does on the loaded model what
that constructor does: it frees each to_out weight and loads the other layout's from the weight cache of that mode.
The first clip of every (arm, seed) is exported (mp4, audio .npy, raw frames .npy); each clip records the hashes of
its frames and audio, and its PSNR and audio cosine against the other arm's exported clip of its seed.
A block that would run past T809_DEADLINE does not start; a rerun redoes only the blocks not finished.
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
import torch
from loguru import logger

import ttnn
from models.tt_dit.layers.linear import ColParallelLinear, RowParallelLinear
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import (
    TO_OUT_ROW_PARALLEL_ENV,
    MiniMaxH3Attention,
    to_out_row_parallel,
)
from models.tt_dit.models.transformers.minimax_h3.mmrs_config import pinned_mmrs_config
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MODEL_NAME, MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

ROOT = Path(os.environ["T809_ROOT"])
MODE = os.environ["T809_MODE"]
DEADLINE = float(os.environ["T809_DEADLINE"])
JOB = os.environ.get("T809_JOB", "")
EXTRAS = os.environ.get("T809_EXTRAS", "0") == "1"  # seeds 2-4 in both arms when an on clip is under 40 dB
FORWARDS = 8
EST_S = {158: 12.0, 243: 20.0}  # a steady clip, until one is measured
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = ("denoise breakdown", "packed sequence", "program cache misses", "attention:", "weight_load")
# (arm, seeds, kind); a block that changes the arm opens with an untimed clip, a process with two
BLOCKS = [
    ("off", (0, 1), "timed"),
    ("on", (0, 1), "timed"),
    ("off", (0, 1), "timed"),
    ("on", (0, 1), "timed"),
    ("on", (2, 3, 4), "extra"),
    ("off", (2, 3, 4), "extra"),
]


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _attentions(module, path=""):
    for name, child in module.named_children():
        if isinstance(child, MiniMaxH3Attention):
            yield f"{path}{name}.", child
        yield from _attentions(child, f"{path}{name}.")


def _to_out_map(pipeline):
    counts = {}
    for _, attn in _attentions(pipeline._transformer):
        key = type(attn.to_out).__name__ + ("+pin" if attn._out_mmrs_pin is not None else "")
        key += "" if attn.is_sequence_parallel else " (not sequence-parallel)"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _leaf(pipeline):
    return cache.model_cache_dir(
        model_name=MODEL_NAME,
        subfolder=f"{pipeline._transformer_cache_name()}_{pipeline._dit_weight_mode()}",
        parallel_config=pipeline.dit_parallel_config,
        mesh_shape=tuple(pipeline.mesh_device.shape),
        mesh_device=pipeline.mesh_device,
    )


def _check_leaf(pipeline):
    """Every attention's to_out weight is a file of this mode's weight cache, under the name _set_arm loads."""
    leaf = _leaf(pipeline)
    paths = [path for path, _ in _attentions(pipeline._transformer)]
    missing = [path for path in paths if not (leaf / f"{path}to_out.weight.tensorbin").exists()]
    assert paths and not missing, f"{len(missing)} of {len(paths)} to_out weights not in {leaf}: {missing[:3]}"
    return leaf


def _set_arm(pipeline, on):
    """The attention constructor's to_out choice under the flag, applied to the loaded model. Returns seconds."""
    t0 = time.perf_counter()
    if on:
        os.environ[TO_OUT_ROW_PARALLEL_ENV] = "1"
    else:
        os.environ.pop(TO_OUT_ROW_PARALLEL_ENV, None)
    assert to_out_row_parallel() == on
    leaf = _check_leaf(pipeline)  # the weight cache of this mode
    pipeline._release_denoise_traces()  # they hold the addresses of the weights freed below
    swapped = 0
    for path, attn in _attentions(pipeline._transformer):
        pin = None
        if on and attn.is_sequence_parallel and attn.ccl_manager.topology == ttnn.Topology.Ring:
            pin = pinned_mmrs_config(
                attn.inner_dim // attn.parallel_config.tensor_parallel.factor,
                attn.hidden_size,
                attn.mesh_device.compute_with_storage_grid_size(),
            )
        cls = ColParallelLinear if pin is None else RowParallelLinear
        old = attn.to_out
        if type(old) is not cls:
            old.deallocate_weights()
            new = cls(
                attn.inner_dim,
                attn.hidden_size,
                bias=False,
                mesh_device=attn.mesh_device,
                mesh_axis=attn.tp_mesh_axis,
                fsdp_mesh_axis=old.fsdp_mesh_axis,
                ccl_manager=attn.ccl_manager,
            )
            new.load(leaf, prefix=f"{path}to_out.")
            attn.to_out = new
            swapped += 1
        attn._out_mmrs_pin = pin
    for state in (*pipeline._buckets.values(), pipeline._request_state):
        state.warm = False  # the next clip runs eager and captures again, as after a Sol request change
    took = round(time.perf_counter() - t0, 2)
    logger.info(f"t809 arm {'on' if on else 'off'}: {swapped} to_out swapped in {took} s from {leaf}: {_to_out_map(pipeline)}")
    return took


def _gen(pipeline, seed, frames):
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP),
    )
    try:
        t0 = time.perf_counter()
        out = pipeline(
            PROMPT,
            seed=seed,
            num_frames=frames,
            height=768,
            width=1344,
            num_inference_steps=FORWARDS + 1,
            on_event=on_event,
        )
        t1 = time.perf_counter()
    finally:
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
    rec = {
        "wall_s": round(t1 - t0, 4),
        "sections_s": {key: round(v, 4) for key, v in dur.items()},
        "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
        "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
        "log": lines,
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
        "forwards": FORWARDS,
        "k": 0,
        "stage_steps": [FORWARDS],
        "frames": frames,
        "seed": seed,
        "job": JOB,
        "host": os.uname().nodename,
        "flag_env": os.environ.get(TO_OUT_ROW_PARALLEL_ENV, ""),
        "pid": os.getpid(),
    }
    rec.update(fasth3_ab.host_state())
    rec["utc"] = time.strftime("%F %T", time.gmtime())
    return out, rec


def _arrays(out):
    video = out.video
    if hasattr(video, "result"):
        video = video.result()
    video = np.array(video, copy=True)  # the YUV gather reuses its buffer on the next decode
    audio = torch.as_tensor(out.audio[0]).float().cpu().numpy().copy()
    return video, audio


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _db(mse):
    return 99.0 if mse == 0 else round(float(10 * np.log10(255.0**2 / mse)), 2)


def _psnr(a, b):
    """(whole clip, worst frame) in dB over the planar YUV bytes."""
    mse = np.array([np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2) for x, y in zip(a, b)])
    return _db(float(mse.mean())), _db(float(mse.max()))


def _cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)), 6)


def _export(out, out_dir, tag, video, audio):
    export_video_audio_yuv(
        video,
        str(out_dir / f"{tag}.tmp.mp4"),
        fps=out.fps,
        audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
    )
    np.save(out_dir / f"{tag}.audio.npy", audio)
    os.replace(out_dir / f"{tag}.tmp.mp4", out_dir / f"{tag}.mp4")


def _append(out_dir, rec):
    with (out_dir / "results.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    logger.info(
        f"t809 clip f{rec['frames']} {rec['arm']} s{rec['seed']} {rec['kind']} wall {rec['wall_s']} "
        f"sections {rec['sections_s']} misses {sum((rec['cache_misses'] or {}).values())} "
        f"sha {rec.get('video_sha')} psnr {rec.get('psnr_db')} cos {rec.get('audio_cos')} anchor {rec.get('anchor_match')}"
    )


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _smoke(pipeline, create_s, leaf_was_there):
    out_dir = ROOT / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    to_out = _to_out_map(pipeline)
    logger.info(f"t809 smoke: flag set, pipeline in {create_s} s (weight cache there: {leaf_was_there}), to_out {to_out}")
    assert any(key.startswith("RowParallelLinear+pin") for key in to_out), f"no row-parallel to_out: {to_out}"
    anchor_file = out_dir / "anchor.json"
    anchors = json.loads(anchor_file.read_text()) if anchor_file.exists() else {}
    first = True
    for frames in [int(n) for n in os.environ["T809_LENGTHS"].split(",")]:
        if str(frames) in anchors:
            continue
        if not first and time.time() + 2 * EST_S[frames] + 45 > DEADLINE:
            logger.warning(f"t809 smoke: f{frames} left out, {DEADLINE - time.time():.0f} s left")
            break
        shas = []
        for kind in ("warm", "timed"):
            out, rec = _gen(pipeline, 0, frames)
            first = False
            video, audio = _arrays(out)
            rec.update(arm="on", kind=kind, video_sha=_sha(video), audio_sha=_sha(audio), create_s=create_s)
            rec.update(leaf_was_there=leaf_was_there, to_out=to_out)
            shas.append((rec["video_sha"], rec["audio_sha"]))
            if kind == "timed":
                _export(out, out_dir, f"f{frames}_on_s0", video, audio)
            _append(out_dir, rec)
            del out, video, audio
        anchors[str(frames)] = dict(video_sha=shas[1][0], audio_sha=shas[1][1], repeats=shas[0] == shas[1], to_out=to_out)
        (out_dir / "anchor.tmp").write_text(json.dumps(anchors))
        os.replace(out_dir / "anchor.tmp", anchor_file)
    (out_dir / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC job {JOB}\n")
    logger.info("t809 cell smoke done")


def _ab(pipeline):
    frames = int(os.environ["T809_FRAMES"])
    out_dir = ROOT / f"f{frames}"
    out_dir.mkdir(parents=True, exist_ok=True)
    anchor = json.loads((ROOT / "smoke" / "anchor.json").read_text()).get(str(frames), {})
    start_map = _to_out_map(pipeline)
    assert not any(key.startswith("RowParallelLinear") for key in start_map), f"flag-off start is not the default: {start_map}"
    recs = _read(out_dir / "results.jsonl")
    firsts = {}  # (arm, seed) -> hashes of its exported clip
    for r in recs:
        if r["kind"] != "warm":
            firsts.setdefault((r["arm"], r["seed"]), (r["video_sha"], r["audio_sha"]))

    def finished(i):
        return {r["seed"] for r in recs if r.get("block") == i and r["kind"] != "warm"} >= set(BLOCKS[i][1])

    def extras_needed():
        both = [r for r in recs if r["kind"] == "timed" and "psnr_db" in r]
        return bool(both) and min(r["psnr_db"] for r in both) < 40.0

    def mark():
        if all(finished(j) for j in range(4)) and not (out_dir / "done").exists():
            (out_dir / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC job {JOB}\n")
            logger.info(f"t809 cell f{frames} done")
        extras = all(finished(j) for j in range(4, len(BLOCKS)))
        if all(finished(j) for j in range(4)) and (extras or not extras_needed()):
            (out_dir / "done-extras").write_text(f"{'ran' if extras else 'not needed'}, job {JOB}\n")
            logger.info(f"t809 cell f{frames} extras {'ran' if extras else 'not needed'}")

    est = EST_S[frames]
    arm_now, first, clips = "off", True, 0
    for i, (arm, seeds, kind) in enumerate(BLOCKS):
        if finished(i):
            continue
        if kind == "extra" and not (EXTRAS and extras_needed()):
            break
        switch = arm != arm_now
        untimed = 2 if first else int(switch)
        need = 10 * switch + untimed * (est + 25) + len(seeds) * (est + 8) + 15
        if not first and time.time() + need > DEADLINE:
            raise _OutOfTime(f"f{frames} block {i} ({arm}): {DEADLINE - time.time():.0f} s left, needs {need:.0f} s")
        switch_s = _set_arm(pipeline, arm == "on") if switch else 0.0
        arm_now = arm
        to_out = _to_out_map(pipeline)
        if arm == "on":
            assert any(key.startswith("RowParallelLinear+pin") for key in to_out), f"no row-parallel to_out: {to_out}"
        for seed, ckind in [(seeds[0], "warm")] * untimed + [(s, kind) for s in seeds]:
            if not first and time.time() + est + 20 > DEADLINE:
                raise _OutOfTime(f"f{frames} block {i} ({arm}) seed {seed}: {DEADLINE - time.time():.0f} s left")
            first = False
            out, rec = _gen(pipeline, seed, frames)
            clips += 1
            t0 = time.perf_counter()
            video, audio = _arrays(out)
            rec.update(arm=arm, kind=ckind, block=i, video_sha=_sha(video), audio_sha=_sha(audio), switch_s=switch_s)
            rec.update(to_out=to_out, clip_of_process=clips)
            mine = (rec["video_sha"], rec["audio_sha"])
            tag = f"{arm}_s{seed}"
            if ckind != "warm" and (arm, seed) not in firsts:
                _export(out, out_dir, tag, video, audio)
                np.save(out_dir / f"{tag}.yuv.npy", video)
                firsts[(arm, seed)] = mine
            if (arm, seed) in firsts:
                rec["same_as_first"] = firsts[(arm, seed)] == mine
            other = "off" if arm == "on" else "on"
            if ckind != "warm" and (out_dir / f"{other}_s{seed}.yuv.npy").exists():
                ref = np.load(out_dir / f"{other}_s{seed}.yuv.npy", mmap_mode="r")
                rec["psnr_db"], rec["psnr_worst_frame_db"] = _psnr(ref, video)
                rec["audio_cos"] = _cos(np.load(out_dir / f"{other}_s{seed}.audio.npy"), audio)
                rec["bit_identical"] = firsts.get((other, seed)) == mine
            if arm == "on" and seed == 0 and anchor:
                rec["anchor_match"] = (anchor["video_sha"], anchor["audio_sha"]) == mine
                rec["to_out_matches_smoke"] = anchor.get("to_out") == to_out
            rec["post_s"] = round(time.perf_counter() - t0, 3)
            if not sum((rec["cache_misses"] or {}).values()) and ckind != "warm":
                est = rec["wall_s"] + rec["post_s"]
            _append(out_dir, rec)
            recs.append(rec)
            del out, video, audio
        mark()
    mark()


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t809(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    assert to_out_row_parallel() == (MODE == "smoke"), "smoke starts with the flag set, ab with it unset"
    leaf_root = Path(os.environ["TT_DIT_CACHE_DIR"]) / MODEL_NAME
    leaf_was_there = any(leaf_root.glob("*_to_out_rp/*/cache_dict.json"))
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    create_s = round(time.perf_counter() - t0, 1)
    logger.info(f"t809 {MODE}: pipeline in {create_s} s, weight cache {_check_leaf(pipeline)}")
    try:
        if MODE == "smoke":
            _smoke(pipeline, create_s, leaf_was_there)
        else:
            _ab(pipeline)
    except _OutOfTime as e:
        logger.warning(f"t809 out of time, a rerun resumes: {e}")
