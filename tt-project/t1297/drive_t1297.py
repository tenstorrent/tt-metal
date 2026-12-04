# READY1297
"""Task #1297 (user order, message id 3033): serving's weights switch and task switch, each way, on a tree of ltx-rt.

The pipeline is built as ltx_server.worker builds one (the preset's bucket ladder, then worker.h3_dense_ladder) and
switched with serving's own calls from the ltx-server archive on PYTHONPATH: hotswap.h3_dit_swap for the weights,
hotswap.h3_task_swap for the task (what worker._switch_h3_weights calls when hotswap.h3_task_only says so), each
followed by what the worker does next. T1297_PLAN:
  seq       v1t-fresh-1; h3_dit_swap to Mystic (v1tm025), v1tm025-swapped-1; h3_dit_swap back, v1t-back-1;
            h3_task_swap to ref2va, v1t-ref-1; h3_task_swap back to t2va, v1t-taskback-1.
  task      v1t-fresh-1; h3_task_swap to ref2va, v1t-ref-1; h3_task_swap back, v1t-taskback-1.
  freshref  a pipeline built with task ref2va: v1t-freshref-1, the fresh-load twin of v1t-ref-1.
  mystic    a pipeline built from v1tm025: v1tm025-fresh-1, the fresh-load twin of v1tm025-swapped-1.
Every start-picture render is the same request: the ex4 start picture, seed 44, 5 s, 1344x768, one pass with
MINIMAX_H3_SAMPLER=euler, ErosMax 6 forwards, Mystic 8 forwards with H3_SOL_DENSE_JOB=1. A reference render sends the
same picture as its one reference in place of the start picture.
Kept per clip: lossless yuv420p frames (<name>.yuv) and <name>.json with their crc32. A plan that ran whole leaves
<plan>.done; one the job's clock cut leaves `stopped`, and the next job of the label runs it again from its start.
"""
import json
import os
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn  # noqa: F401
from ltx_server import hotswap, worker
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline, MiniMaxH3Reference
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1297_ROOT"])
DEADLINE = float(os.environ["T1297_DEADLINE"])
PLAN = os.environ.get("T1297_PLAN", "seq")
JOB = os.environ.get("T1297_JOB", "")
FILES = {m: os.environ.get(f"T1297_FILE_{m}", "") for m in ("v1t", "v1tm025")}
START = "v1tm025" if PLAN == "mystic" else "v1t"
TASK = "ref2va" if PLAN == "freshref" else "t2va"
FORWARDS = {"v1t": 6, "v1tm025": 8}
SECONDS, WIDTH, HEIGHT, SEED = 5, 1344, 768, 44
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE",
                "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_REFINE_STEPS")  # fmt: skip
NEED = {"render": 70, "weights": 130, "task": 60}  # planning only: when a step is not started
STEPS = {
    "seq": [("render", "v1t", "fresh-1", "image"), ("weights", "v1tm025"), ("render", "v1tm025", "swapped-1", "image"),
            ("weights", "v1t"), ("render", "v1t", "back-1", "image"), ("task", "ref2va"),
            ("render", "v1t", "ref-1", "reference"), ("task", "t2va"), ("render", "v1t", "taskback-1", "image")],
    "task": [("render", "v1t", "fresh-1", "image"), ("task", "ref2va"), ("render", "v1t", "ref-1", "reference"),
             ("task", "t2va"), ("render", "v1t", "taskback-1", "image")],
    "freshref": [("render", "v1t", "freshref-1", "reference")],
    "mystic": [("render", "v1tm025", "fresh-1", "image")],
}  # fmt: skip


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1297(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    assert PLAN in STEPS, PLAN
    assert all(Path(f).exists() for f in FILES.values()), FILES
    prompt = json.load(open(os.environ["T1297_CASES"]))["ex4"]["video_prompt"]
    picture = Image.open(os.environ["T1297_PICTURE"]).convert("RGB")
    assert picture.size == (WIDTH, HEIGHT), picture.size
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    assert os.environ.get("H3_SOL_ATTN") == "0", "serving loads these modes with H3_SOL_ATTN=0"
    assert os.environ["H3_TRANSFORMER_FILE"] == FILES[START], "the start model's file is not the one loaded"
    assert "H3_TASK" not in os.environ and os.environ.get("H3_WARMUP") != "full"
    if TASK != "t2va":
        os.environ["H3_TASK"] = TASK  # as the env of serving's ref2v build names its task

    load0, loads = pm.cache.load_model, []

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)

        def get():
            raise RuntimeError(f"T1297 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        loads.append(sub)
        logger.info(f"T1297 transformer weights read from the cache: {sub}")
        return load0(tt_model, **kw)

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    # worker.build_h3_pipeline's calls: no ladder argument, the audio trace held back, then the dense ladder
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer_ref" if TASK == "ref2va" else "transformer", "text_encoder", "vae", "audio_vae"),
        task=TASK, vae_output_type="yuv420", warmup=False)  # fmt: skip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    worker.h3_dense_ladder(pipeline)
    shifts = {"MINIMAX_H3_VIDEO_SHIFT": repr(float(pipeline.video_shift)),
              "MINIMAX_H3_AUDIO_SHIFT": repr(float(pipeline.audio_shift))}  # fmt: skip

    def ladder():
        rungs = tuple(getattr(pipeline, "bucket_ladder", None) or ())
        return {"rungs": len(rungs), "top": rungs[-1] if rungs else None}

    def table():
        entries = pipeline.residency._entries
        vae, tower = list(pipeline._vae.modules), pipeline.__dict__.get("_vision_tower")
        now = [pipeline._transformer, pipeline._text_encoder, *vae, pipeline._audio_encoder, pipeline._audio_decoder, tower]
        ids = {id(m) for m in now if m is not None}
        return {"entries": len(entries), "transformer": pipeline._transformer in entries,
                "vae": [f"{type(m).__name__}:{'in' if m in entries else 'out'}" for m in vae],
                "audio_encoder": None if pipeline._audio_encoder is None else pipeline._audio_encoder in entries,
                "vision_tower": None if tower is None else tower in entries,
                "stale_keys": [type(k).__name__ for k in entries if id(k) not in ids],
                "stale_evicts": sorted({type(m).__name__ for e in entries.values() for m in e.evicts if id(m) not in ids})}  # fmt: skip

    _append("setup.jsonl", {"plan": PLAN, "job": JOB, "commit": os.environ.get("T1297_COMMIT"), "start": START,
                            "coresident": bool(pipeline.coresident), "shifts": shifts, "task": pipeline.task,
                            "file": str(pipeline.transformer_file), "server": hotswap.__file__, "ladder": ladder(),
                            "trace_denoise": getattr(pipeline, "trace_denoise", None),
                            "bucket_denoise": getattr(pipeline, "bucket_denoise", None),
                            "dynamic_length": getattr(pipeline, "dynamic_length", None), "table": table()})  # fmt: skip
    logger.info(f"T1297 loaded {START} for {PLAN}: task {pipeline.task}, coresident {pipeline.coresident}, shifts {shifts}")

    def render(model, state, kind):
        name = f"{model}-{state}"
        env = {"MINIMAX_H3_SAMPLER": "euler"}
        if model == "v1tm025":
            env["H3_SOL_DENSE_JOB"] = "1"
        pictures = {"image": {"image": picture}, "reference": {"references": [MiniMaxH3Reference(image=picture)]}}[kind]
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        before = table()
        try:
            out = pipeline(prompt, seed=SEED, num_inference_steps=FORWARDS[model] + 1,
                           num_frames=policy.get_num_frames(SECONDS), height=HEIGHT, width=WIDTH, **pictures)
        finally:
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        frames.tofile(ROOT / f"{name}.yuv")
        rec = {"name": name, "plan": PLAN, "job": JOB, "model": model, "state": state, "kind": kind,
               "task": pipeline.task, "transformer_loads": list(loads), "forwards": FORWARDS[model], "request_env": env,
               "seed": SEED, "shape": list(frames.shape), "dtype": str(frames.dtype), "crc32": _crc(frames),
               "file": str(pipeline.transformer_file), "transformer": id(pipeline._transformer),
               "table_before": before, "table_after": table(), "ladder": ladder()}  # fmt: skip
        (ROOT / f"{name}.json").write_text(json.dumps(rec, indent=1))
        _append("renders.jsonl", rec)
        logger.info("T1297 clip " + json.dumps(rec))

    def dit_env():
        env = {k: os.environ[k] for k in hotswap.H3_DIT_ENV if k in os.environ}
        env.update(shifts)
        return env

    def weights_switch(model):
        env = dict(dit_env(), H3_TRANSFORMER_FILE=FILES[model])
        old = pipeline._transformer
        info = hotswap.h3_dit_swap(pipeline, env)
        entries = pipeline.residency._entries
        assert pipeline._transformer is not old, "the switch kept the old transformer object"
        assert str(pipeline.transformer_file) == FILES[model], pipeline.transformer_file
        rec = {"kind": "weights", "call": "hotswap.h3_dit_swap", "to": model, "job": JOB, "leaf": info.get("leaf"),
               "tensors": info.get("tensors"), "rebuilt": info.get("rebuilt"), "task": info.get("task"),
               "old_loaded": bool(old.is_loaded()), "new_loaded": bool(pipeline._transformer.is_loaded()),
               "old_in_table": old in entries, "old_in_evicts": any(old in e.evicts for e in entries.values()),
               "table": table()}  # fmt: skip
        _append("switches.jsonl", rec)
        logger.info("T1297 switch " + json.dumps(rec, default=str))

    def task_switch(task):
        cur = dict(dit_env(), H3_TRANSFORMER_FILE=FILES[START], H3_TASK=pipeline.task)
        env = dict(cur, H3_TASK=task)
        assert hotswap.h3_task_only(cur, env), "serving would not take its task-only path for this switch"
        old = pipeline._transformer
        info = hotswap.h3_task_swap(pipeline, env)
        os.environ["H3_TASK"] = task
        worker.h3_dense_ladder(pipeline)
        assert pipeline._transformer is old, "a task switch on one file keeps the transformer on the device"
        rec = {"kind": "task", "call": "hotswap.h3_task_swap", "to": task, "job": JOB, "pipeline_task": pipeline.task,
               **{k: v for k, v in info.items() if not k.endswith("_s")},
               "vision_tower_dropped": pipeline.__dict__.get("_vision_tower") is None,
               "audio_encoder_built": pipeline._audio_encoder is not None, "table": table(), "ladder": ladder()}  # fmt: skip
        _append("switches.jsonl", rec)
        logger.info("T1297 switch " + json.dumps(rec, default=str))

    calls = {"render": render, "weights": weights_switch, "task": task_switch}
    for step, *args in STEPS[PLAN]:
        if time.time() + NEED[step] > DEADLINE:
            line = f"{PLAN}: {step} {args} not started, the job's clock is short"
            logger.warning("T1297 " + line)
            (ROOT / "stopped").write_text(line + "\n")
            return
        calls[step](*args)
    (ROOT / f"{PLAN}.done").write_text(f"the plan ran in job {JOB}\n")
