# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1007 blx04 driver (#979's drive_t979.py with a portrait cell and 15 s clip times): dense and Sol arms of the
10Eros-Max preset side by side on one ref2va pipeline, set up as sulphur's F3 worker is (yuv420, eager audio, no
warm-up).

T1007_PLAN: groups split by ';', each '<arm>,<arm>=<cell>,<cell>[/<seeds>]'. Arms: dense (H3_SOL_ATTN=0), sol (=1),
default (unset). A cell is [t2va-]<model>-<kind>-<N>s-<forwards>[-portrait] (1344x768, portrait 768x1344); kind r2v (one reference: the case's sheet, with its H3 prompt; r2v5: five image references, the sheet, the last frame and three crops of the sheet, with its H3
prompt), t2v (the case's video prompt), i2v (the case's first frame and its video prompt), last (the case's last frame
as `last_image`), firstlast (both). The t2va- prefix loads a t2va pipeline (as sulphur's keyframe worker, #997), its
audio trace left as preset; a plan has one task. An arm runs as a block over
its group's cells; each (cell, arm) starts with one untimed clip (two at the start of the process), then its seeds,
each exported through the served yuv route (T1007_EXPORT=0: none). Results: <root>/<cell>/results.jsonl; clips
<root>/<cell>/<arm>_s<seed>.mp4 with the float audio beside them. A rerun resumes: a seed whose mp4 (or, without
export, whose results line) exists is skipped.

Each gen logs the dense/sparse flag the pipeline gave the transformer at every step (observed, not recomputed), the
program count and the trace counts before and after. T1007_TRACE_PROOF=1: as the last step, one audio decode trace is
captured to show the trace counters move on a capture (a 4x8 pipeline captures no denoise trace: `trace_denoise` is
off there).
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
from PIL import Image

sys.path.insert(0, os.environ["T1007_DIR"])  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

import torch  # noqa: E402

from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pipeline_module  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.tracing import live_tracers  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ROOT = Path(os.environ["T1007_ROOT"])
CASES = json.loads(Path(os.environ["T1007_CASES"]).read_text())
DEADLINE = float(os.environ["T1007_DEADLINE"])
EXPORT = os.environ.get("T1007_EXPORT", "1") == "1"
ARM_ENV = {"dense": {"H3_SOL_ATTN": "0"}, "sol": {"H3_SOL_ATTN": "1"}, "default": {}}
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_PRESET", "H3_SOL_TAU", "H3_SOL_POOLED", "H3_SOL_DENSE_STEPS", "H3_SOL_DENSE_LAYERS")
KEEP = ("denoise breakdown", "packed sequence", "program cache misses", "attention:", "does not apply to this request")
FRAMES = {4: 107, 6: 158, 10: 243, 15: 362}
REFS5_AT = " Generated video:"
REFS5 = (" <Picture 2> shows the same place at the end of the shot. <Picture 3>, <Picture 4> and <Picture 5> are closer"
         " views of its left, middle and right parts.")
KINDS = {"r2v": "ref", "r2v5": "ref", "t2v": "text", "i2v": "image", "last": "last", "firstlast": "firstlast"}
#: pipeline argument -> the case's picture, by job kind with keyframes
FRAME_KEYS = {"image": {"image": "first"}, "last": {"last_image": "last"},
              "firstlast": {"image": "first", "last_image": "last"}}
STEMS = {"mystic": "v1tm", "mystic025": "v1tm025", "turbo": "v1t"}
#: Sol as sulphur's workers set it (h3.SOL_ENV) on a file the tree gives the 10eros-max preset
SOL_SERVED = "SolSchedule(tau=1.13, dense_steps=3, dense_layers=0, sinks=True, max_frames=None"
#: a dense forward and the rest of a warm clip, seconds, by frames (#960's jobs 084/087); an untimed clip adds COLD
STEP_S = {107: 0.67, 158: 1.06, 243: 1.8, 362: 3.8}
REST_S = {107: 2.0, 158: 2.4, 243: 3.3, 362: 6.0}
COLD_S = {107: 10, 158: 10, 243: 10, 362: 28}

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


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _cell(name):
    base, _, portrait = name.partition("-portrait")
    *task, model, kind, length, forwards = base.split("-")
    assert task in ([], ["t2va"]) and portrait == "", name
    width, height = (768, 1344) if base != name else (1344, 768)
    return {"cell": name, "task": "".join(task) or "ref2va", "model": model, "job_kind": KINDS[kind], "frames": FRAMES[int(length.rstrip("s"))],
            "forwards": int(forwards), "width": width, "height": height, "refs": 5 if kind == "r2v5" else 1,
            "portrait": base != name}


def _plan(text):
    groups = []
    for group in text.split(";"):
        arms, cells = group.split("=")
        group_cells = []
        for item in cells.split(","):
            name, _, seeds = item.partition("/")
            group_cells.append(dict(_cell(name), seeds=int(seeds or len(CASES))))
        groups.append((arms.split(","), group_cells))
    return groups


def _counts(pipeline, mesh_device):
    """Programs, captured tracers of any module, captured denoise traces of this transformer."""
    transformer, denoise = pipeline._transformer, 0
    if transformer is not None:
        traced = getattr(type(transformer), "block_stack", None) or type(transformer).run_blocks
        tracers = [traced._tracers.get(transformer), *traced._tracers_keyed.get(transformer, {}).values()]
        denoise = sum(bool(tracer.trace_captured) for tracer in tracers if tracer is not None)
    return {"programs": mesh_device.num_program_cache_entries(),
            "traces_live": sum(bool(tracer.trace_captured) for tracer in live_tracers()), "traces_denoise": denoise}


def _gen(pipeline, mesh_device, cell, arm, case):
    for key in SOL_KEYS:
        os.environ.pop(key, None)
    os.environ.update(ARM_ENV[arm])
    prompt, keys, inputs = case["video_prompt"], {}, []
    if cell["job_kind"] == "ref":
        prompt = case["h3_prompt"]
        images = [Image.open(case["sheet"]).convert("RGB")]
        inputs = [case["sheet"]]
        if cell["refs"] == 5:  # as sulphur's users' 15 s jobs: 5 image references (its note 842d3640cfbf74bd)
            w, h = images[0].size
            images += [Image.open(case["last"]).convert("RGB")]
            images += [images[0].crop((x, 0, x + w // 2, h)) for x in (0, w // 4, w // 2)]
            inputs += [case["last"]] + [f"{case['sheet']} crop x={x}..{x + w // 2}" for x in (0, w // 4, w // 2)]
            assert REFS5_AT in prompt, prompt
            prompt = prompt.replace(REFS5_AT, REFS5 + REFS5_AT)
        keys = {"references": [MiniMaxH3Reference(image=image) for image in images]}
    elif cell["job_kind"] in FRAME_KEYS:
        # the first keyframe is stretched to the canvas: a portrait cell takes the case's portrait picture
        paths = {key: case[f"{frame}_portrait"] if cell["portrait"] else case[frame]
                 for key, frame in FRAME_KEYS[cell["job_kind"]].items()}
        keys = {key: Image.open(path).convert("RGB") for key, path in paths.items()}
        inputs = list(paths.values())
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO",
                      filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP))
    del FLAGS[:]
    before = _counts(pipeline, mesh_device)
    try:
        t0 = time.perf_counter()
        out = pipeline(prompt, seed=case["seed"], num_frames=cell["frames"], height=cell["height"], width=cell["width"],
                       num_inference_steps=cell["forwards"] + 1, on_event=on_event, **keys)
        t1 = time.perf_counter()
    finally:
        logger.remove(sink)
    after = _counts(pipeline, mesh_device)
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
    sparse = flags.count("s") if pipeline._sol_schedule is not None else 0
    rec = {"wall_s": round(t1 - t0, 4), "sections_s": {key: round(v, 4) for key, v in dur.items()},
           "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
           "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
           "log": lines, "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
           "sol": repr(pipeline._sol_schedule), "sol_flags": flags, "sparse_forwards": sparse,
           "stage_steps": [cell["forwards"] - sparse, sparse] if sparse else [cell["forwards"]],
           "before": before, "after": after, "trace_denoise": bool(pipeline.trace_denoise),
           "prompt": prompt, "inputs": inputs,
           "trace_audio": bool(pipeline.trace_audio)}
    if arm == "sol" and pipeline.transformer_file.stem != "v1t":  # never burn device time on another schedule
        assert rec["sol"].startswith(SOL_SERVED), f"not the served Sol schedule: {rec['sol']}"
    return out, rec


def _have(folder, tag):
    if EXPORT:
        return (folder / f"{tag}.mp4").exists()
    log = folder / "results.jsonl"
    return log.exists() and any(f'"tag": "{tag}"' in line and '"kind": "timed"' in line for line in log.read_text().splitlines())


def _run(pipeline, mesh_device, groups, setup):
    first = True
    for arms, cells in groups:
        for arm in arms:
            for cell in cells:
                folder = ROOT / cell["cell"]
                folder.mkdir(parents=True, exist_ok=True)
                cases = [case for case in CASES[: cell["seeds"]] if not _have(folder, f"{arm}_s{case['seed']}")]
                if not cases:
                    continue
                clips = [(cases[0], "warm")] * (2 if first else 1) + [(case, "timed") for case in cases]
                est = cell["forwards"] * STEP_S[cell["frames"]] + REST_S[cell["frames"]] + cell["frames"] / 243 * 3.5 * EXPORT
                for case, kind in clips:
                    need = est + (COLD_S[cell["frames"]] if kind == "warm" else 0) + (45 if first else 0)
                    if not first and time.time() + need + 15 > DEADLINE:
                        raise _OutOfTime(f"before {cell['cell']} {arm} s{case['seed']} {kind}: "
                                         f"{DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                    state = fasth3_ab.host_state()
                    out, rec = _gen(pipeline, mesh_device, cell, arm, case)
                    first = False
                    compiled = rec["after"]["programs"] > rec["before"]["programs"]
                    tag = f"{arm}_s{case['seed']}"
                    rec.update(state, arm=arm, seed=case["seed"], kind=kind, tag=tag, ex=case["ex"], env=ARM_ENV[arm],
                               pipeline=setup, job=os.environ.get("T1007_JOB", ""), host=os.uname().nodename,
                               utc=time.strftime("%F %T", time.gmtime()), **cell)
                    if kind == "timed" and EXPORT:
                        t = time.perf_counter()
                        export_video_audio_yuv(out.video, str(folder / f"{tag}.tmp.mp4"), fps=out.fps,
                                               audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
                        np.save(folder / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
                        os.replace(folder / f"{tag}.tmp.mp4", folder / f"{tag}.mp4")  # the mp4 marks the clip as kept
                        rec["sampling_rate"], rec["export_s"] = int(out.sampling_rate), round(time.perf_counter() - t, 3)
                        rec["audio_md5"], rec["mp4_md5"] = _md5(folder / f"{tag}.audio.npy"), _md5(folder / f"{tag}.mp4")
                    del out
                    if not compiled:
                        est = rec["wall_s"] + rec.get("export_s", 0.0)
                    with (folder / "results.jsonl").open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    logger.info(f"t1007 gen {json.dumps({k: v for k, v in rec.items() if k not in ('log', 'pipeline', 'prompt')})}")


def _trace_proof(pipeline, mesh_device):
    """One audio decode trace, captured as the pipeline's `_capture_audio` does: the trace counters must move."""
    before = _counts(pipeline, mesh_device)
    decoder = pipeline._prepare_audio_decoder()
    channels = pipeline.audio_config["latent_channels"]
    t = time.perf_counter()
    for _ in range(2):
        decoder(torch.zeros(2, channels, audio_latent_num_frames(FRAMES[6])), traced=True)
    after = _counts(pipeline, mesh_device)
    proof = {"before": before, "after": after, "took_s": round(time.perf_counter() - t, 2),
             "trace_denoise": bool(pipeline.trace_denoise), "utc": time.strftime("%F %T", time.gmtime())}
    (ROOT / f"trace_proof_{os.environ.get('T1007_JOB', 'x')}.json").write_text(json.dumps(proof) + "\n")
    logger.info(f"t1007 trace proof {json.dumps(proof)}")


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1007(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    groups = _plan(os.environ["T1007_PLAN"])
    stem = Path(os.environ["H3_TRANSFORMER_FILE"]).stem
    assert all(STEMS[cell["model"]] == stem for _, cells in groups for cell in cells), f"the plan names a model other than {stem}"
    tasks = {cell["task"] for _, cells in groups for cell in cells}
    assert len(tasks) == 1, f"one task a plan, not {sorted(tasks)}"
    task = tasks.pop()
    for key in SOL_KEYS:
        os.environ.pop(key, None)
    # v1tm025 (Mystic fused at 0.25): until the tree lists the stem (task 997's change) it has no Sol preset, and
    # H3_SOL_ATTN=1 would run 2 dense layers instead of the preset's 0. The rows are for the preset, so name it here.
    stem_patch = stem == "v1tm025" and stem not in pipeline_module.EROS_MAX_TURBO_STEMS
    if stem_patch:
        pipeline_module.EROS_MAX_TURBO_STEMS = (*pipeline_module.EROS_MAX_TURBO_STEMS, stem)
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task=task,
        vae_output_type="yuv420",
        warmup=False,
    )
    was_trace_audio = bool(pipeline.trace_audio)
    if task == "ref2va":  # as the served ref2va worker: audio decoded eagerly, its CCL pairs kept
        pipeline.trace_audio, pipeline._warming_audio_trace = False, True
    setup = {"up_s": round(time.perf_counter() - t0, 1), "task": task, "file": str(pipeline.transformer_file),
             "trace_denoise": bool(pipeline.trace_denoise), "trace_audio_preset": was_trace_audio,
             "stem_patch": stem_patch, "file_bytes": pipeline.transformer_file.stat().st_size,
             "programs": mesh_device.num_program_cache_entries()}
    logger.info(f"t1007 pipeline up {json.dumps(setup)}")
    if os.environ.get("T1007_CONVERT") == "1":  # label qconv: the file's converted weights are written, no clip
        if not pipeline._transformer.is_loaded():
            pipeline._prepare_transformer()
        (ROOT / f"done_{os.environ.get('T1007_LABEL', 'x')}").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info(f"t1007 converted in {time.perf_counter() - t0:.0f} s")
        return
    try:
        _run(pipeline, mesh_device, groups, setup)
    except _OutOfTime as stop:
        (ROOT / "stopped").write_text(f"{stop}\n")
        logger.warning(f"t1007 out of time, a rerun resumes: {stop}")
        return
    if os.environ.get("T1007_TRACE_PROOF") == "1":
        if time.time() + 60 > DEADLINE:
            logger.warning("t1007 trace proof skipped: under 60 s left")
        else:
            try:
                _trace_proof(pipeline, mesh_device)
            except Exception as error:  # the proof must not cost the clips already saved
                logger.warning(f"t1007 trace proof failed: {type(error).__name__}: {error}")
    (ROOT / f"done_{os.environ.get('T1007_LABEL', 'x')}").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t1007 done")
