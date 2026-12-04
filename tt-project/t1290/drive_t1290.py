# READY1290
"""Task #1290 (user order, message id 3004): serving's fast ErosMax/Mystic switch on a tree of ltx-rt.

One fresh load of the start model (T1290_START: v1t, the low-step ErosMax file, or v1tm025, the Mystic fuse), then
  fresh    one render
  swapped  serving's own switch call, ltx_server.hotswap.h3_dit_swap(pipeline, env) of ltx-server 9c22d25fa (what
           worker._switch_h3_weights calls; here with its plain read from the cached leaf, no host weight sets), to
           the other model, one render
  back     the same call back to the start model, one render, then while the job's clock allows the plain pipeline
           calls serving's idle warm makes after a switch: first+last pictures (back-fl), text only (back-text),
           and the start-picture render once more (back-2).
Every start-picture render is the same request: the ex4 start picture, seed 44, 5 s, 1344x768, one pass with
MINIMAX_H3_SAMPLER=euler, ErosMax 6 forwards, Mystic 8 forwards with H3_SOL_DENSE_JOB=1, as serving sends them.
The last picture of back-fl is the start picture mirrored.
Kept per clip: lossless yuv420p frames (<name>.yuv) and <name>.json with their crc32.
T1290_EXPECT=keyerror (the base head): two fresh renders, then the first render after the switch must raise KeyError;
its trace is kept in keyerror.txt and the job ends there.
"""
import json
import os
import signal
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image, ImageOps

import ttnn  # noqa: F401
from ltx_server import hotswap
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1290_ROOT"])
DEADLINE = float(os.environ["T1290_DEADLINE"])
START = os.environ.get("T1290_START", "v1t")
EXPECT = os.environ.get("T1290_EXPECT", "")
JOB = os.environ.get("T1290_JOB", "")
FILES = {m: os.environ.get(f"T1290_FILE_{m}", "") for m in ("v1t", "v1tm025")}
FORWARDS = {"v1t": 6, "v1tm025": 8}
SECONDS, WIDTH, HEIGHT, SEED = 5, 1344, 768, 44
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE",
                "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_REFINE_STEPS")  # fmt: skip
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
NEED = {"render1": 70, "render2": 30, "switch": 130, "text": 70, "fl": 70}  # planning only: when a step is not started


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1290(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    assert START in FILES and all(Path(f).exists() for f in FILES.values()), FILES
    other = "v1tm025" if START == "v1t" else "v1t"
    prompt = json.load(open(os.environ["T1290_CASES"]))["ex4"]["video_prompt"]
    picture = Image.open(os.environ["T1290_PICTURE"]).convert("RGB")
    assert picture.size == (WIDTH, HEIGHT), picture.size
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    assert os.environ.get("H3_SOL_ATTN") == "0", "serving loads these modes with H3_SOL_ATTN=0"
    assert os.environ["H3_TRANSFORMER_FILE"] == FILES[START], "the start model's file is not the one loaded"

    load0, loads = pm.cache.load_model, []

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)

        def get():
            raise RuntimeError(f"T1290 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        loads.append(sub)
        logger.info(f"T1290 transformer weights read from the cache: {sub}")
        return load0(tt_model, **kw)

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    shifts = {"MINIMAX_H3_VIDEO_SHIFT": repr(float(pipeline.video_shift)),
              "MINIMAX_H3_AUDIO_SHIFT": repr(float(pipeline.audio_shift))}  # fmt: skip
    _append("setup.jsonl", {"job": JOB, "commit": os.environ.get("T1290_COMMIT"), "start": START, "expect": EXPECT,
                            "coresident": bool(pipeline.coresident), "shifts": shifts, "task": pipeline.task,
                            "file": str(pipeline.transformer_file)})  # fmt: skip
    logger.info(f"T1290 loaded {START}: coresident {pipeline.coresident}, shifts {shifts}")

    def in_table():
        return pipeline._transformer in pipeline.residency._entries

    def short(step, required):
        if time.time() + NEED[step] <= DEADLINE:
            return False
        line = f"{step} not started: the job's clock is short"
        logger.warning("T1290 " + line)
        if required:
            (ROOT / "stopped").write_text(line + "\n")
        return True

    def render(model, state, kind="image"):
        name = f"{model}-{state}"
        env = {"MINIMAX_H3_SAMPLER": "euler"}
        if model == "v1tm025" and kind != "text":
            env["H3_SOL_DENSE_JOB"] = "1"
        pictures = {"text": {}, "image": {"image": picture},
                    "first+last": {"image": picture, "last_image": ImageOps.mirror(picture)}}[kind]  # fmt: skip
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        before = in_table()
        try:
            out = pipeline(prompt, seed=SEED, num_inference_steps=FORWARDS[model] + 1,
                           num_frames=policy.get_num_frames(SECONDS), height=HEIGHT, width=WIDTH, **pictures)
        finally:
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        frames.tofile(ROOT / f"{name}.yuv")
        rec = {"name": name, "job": JOB, "model": model, "state": state, "kind": kind, "transformer_loads": list(loads),
               "forwards": FORWARDS[model], "request_env": env, "seed": SEED, "shape": list(frames.shape),
               "dtype": str(frames.dtype), "crc32": _crc(frames), "file": str(pipeline.transformer_file),
               "transformer": id(pipeline._transformer), "in_table_before": before, "in_table_after": in_table()}  # fmt: skip
        (ROOT / f"{name}.json").write_text(json.dumps(rec, indent=1))
        _append("renders.jsonl", rec)
        logger.info("T1290 clip " + json.dumps(rec))
        return rec

    def switch(model):
        env = {k: os.environ[k] for k in hotswap.H3_DIT_ENV if k in os.environ}
        env.update(shifts, H3_TRANSFORMER_FILE=FILES[model])
        old = pipeline._transformer
        info = hotswap.h3_dit_swap(pipeline, env)
        entries = pipeline.residency._entries
        assert pipeline._transformer is not old, "the switch kept the old transformer object"
        assert str(pipeline.transformer_file) == FILES[model], pipeline.transformer_file
        rec = {"to": model, "job": JOB, "leaf": info.get("leaf"), "tensors": info.get("tensors"),
               "rebuilt": info.get("rebuilt"), "task": info.get("task"), "old": id(old),
               "new": id(pipeline._transformer), "old_loaded": bool(old.is_loaded()),
               "new_loaded": bool(pipeline._transformer.is_loaded()), "in_table": in_table(),
               "old_in_table": old in entries, "old_in_evicts": any(old in e.evicts for e in entries.values())}  # fmt: skip
        _append("switches.jsonl", rec)
        logger.info("T1290 switch " + json.dumps(rec))

    render(START, "fresh-1")
    if EXPECT == "keyerror":
        short("render2", False) or render(START, "fresh-2")
    if short("switch", True) or short("render1", True):
        return
    switch(other)
    try:
        render(other, "swapped-1")
    except KeyError:
        trace = traceback.format_exc()
        (ROOT / "keyerror.txt").write_text(trace)
        print("T1290 the first render after the switch raised:\n" + trace)
        if EXPECT != "keyerror":
            raise
        (ROOT / "done").write_text("reproduced: KeyError at the first render after the switch\n")
        return
    assert EXPECT != "keyerror", "the first render after the switch did not raise KeyError on this tree"
    if short("switch", True) or short("render1", True):
        return
    switch(START)
    render(START, "back-1")
    (ROOT / "done").write_text("the plan ran\n")
    short("fl", False) or render(START, "back-fl", "first+last")
    short("text", False) or render(START, "back-text", "text")
    short("render2", False) or render(START, "back-2")
