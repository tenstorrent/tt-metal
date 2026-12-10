# READY1205 (t1657: the f201 lane's port of drive_t1657.py; the job body is tt-project/t1597/job1597.sh)
"""t1657: timed A/B of the served ErosMax two-pass start-picture clip (8 small + 3 full forwards, 10 s, 1344x768).

One process renders the arms of one tree as blocks: an untimed clip opens each block (two at the start of the
process), then seeds 44, 42, 43. Arms: A and A2 as served, K with MINIMAX_H3_CHROMA_RAMP_TRIM=0 on the request,
B as served (the older tree). A finished block is skipped on a rerun; an unfinished block is rendered whole again.
Arms S7, S9 and T7 hand the decode's frames to the serving project's own frames callback (StreamedEncode.feed of one
ltx_server release, built as its H3PipelineAdapter._stream builds it for this job; ffmpeg is replaced by cat, so the
queue and the writer thread are real and the encode is not): S7 the release of 12-07 (f24efa8d53ce) with the trim off,
S9 the release of 12-09 (7e905fb9e66c) with the trim off, as that release's request_env sets it where its band hold
runs, T7 the tree's trim around the 12-07 callback.
Env (set by job1597.sh): T1205_ROOT (output dir), T1205_PLAN (arms, e.g. "s7,s9,t7,k"), T1205_DEADLINE (epoch), T1205_JOB, T1205_SHA.
"""
import hashlib
import inspect
import json
import os
import _thread
import faulthandler
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

for _k in ("MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_FLASH_PATH"):  # the lane's job body sets them for Flash; the served load has them unset
    os.environ.pop(_k, None)

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import policy  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402

ROOT = Path(os.environ.get("T1205_ROOT") or "/nonexistent-t1657")
ARMS = [a.upper() for a in os.environ.get("T1205_PLAN", "").split(",") if a]
DEADLINE = float(os.environ.get("T1205_DEADLINE", "0"))
JOB, COMMIT = os.environ.get("T1205_JOB", ""), os.environ.get("T1205_SHA", "")
CASES, FRAME = os.environ.get("T1205_CASES", ""), os.environ.get("T1205_FRAME", "")
SEEDS = (44, 42, 43)
CLIP_S = float(os.environ.get("T1657_CLIP_S", "20"))  # room a clip needs before the deadline; a longer one is cut by the stop path
REQUEST = {
    "MINIMAX_H3_SAMPLER": "lcm",
    "MINIMAX_H3_PROMPT_KEYFRAMES": "0",
    "MINIMAX_H3_LOWRES_STEPS": "8",
    "MINIMAX_H3_LOWRES_SCALE": "2/3",
    "MINIMAX_H3_LOWRES_UPSCALE": "learned",
    "MINIMAX_H3_REFINE_STEPS": "3",
}
TRIM_OFF = {"MINIMAX_H3_CHROMA_RAMP_TRIM": "0"}
ARM_ENV = {"A": {}, "A2": {}, "B": {}, "K": TRIM_OFF, "S7": TRIM_OFF, "S9": TRIM_OFF, "T7": {}}
SERVER_ROOT = os.environ.get("T1657_SRV", "/home/smarton/fasth3-f201/in/t1657/srv")  # git archive copies of ltx_server: old f24efa8d53ce, new 7e905fb9e66c
ARM_SERVER = {"S7": "old", "S9": "new", "T7": "old"}
MODE = "h3-10eros-max"
REQUEST_KEYS = sorted(set(REQUEST) | {k for e in ARM_ENV.values() for k in e})
KEEP = ("adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "device (dispatch)", "blend",
        "low-res", "lowres", "refine", "upscale", "one pass", "does not run", "chroma", "recaptur", "sampler", "keyframe")
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))


_STOP = {"why": None, "armed": False, "raised": 0.0, "at": []}
STOP_FILE = Path(os.environ.get("T1205_STOP_FILE") or (ROOT / "stop-request"))
RETRY_S = 0.5  # a stop that did not reach the test body is raised again after this long (job 464: 3 s lost 9 s)


class OutOfTime(Exception):
    pass


def _left():
    return DEADLINE - time.time()


def _term(signum, frame):  # the stop path of commit 610bb9728a6a: the body ends, the fixture closes the device
    global DEADLINE
    now = time.time()
    if _STOP["why"] is None:
        _STOP["why"] = f"signal {signum}"
        DEADLINE = 0.0
    if _STOP["armed"] and now - _STOP["raised"] >= RETRY_S:
        _STOP["raised"] = now
        if frame is not None and len(_STOP["at"]) < 40:
            _STOP["at"].append(f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}")
        raise KeyboardInterrupt(_STOP["why"])


def _watch_stop_file():
    while True:
        if STOP_FILE.exists() and (_STOP["why"] is None or _STOP["armed"]):
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:  # Python < 3.10: only SIGINT can be simulated
                _thread.interrupt_main()
            time.sleep(RETRY_S)
        time.sleep(0.1)


for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(_s, _term)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1})
faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
threading.Thread(target=_watch_stop_file, name="t1205-stop-file", daemon=True).start()


@pytest.fixture(autouse=True)
def _stop_gate():
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] if STOP_FILE.exists() else None)
    if why:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "stopped").write_text(f"stop before the device open: {why}\n")
        logger.warning(f"T1205 stopped before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("T1205 gate: no stop, the device opens next")
    yield


def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {
        "pid": os.getpid(),
        "load1": round(os.getloadavg()[0], 1),
        "mem_free_gb": round(int(mem["MemFree"].split()[0]) / 2**20, 1),
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


def _sha(obj):
    h = hashlib.sha256()

    def feed(x):
        if isinstance(x, (bytes, bytearray, memoryview)):
            h.update(bytes(x))
        elif isinstance(x, (list, tuple)):
            for y in x:
                feed(y)
        elif hasattr(x, "detach"):
            feed(x.detach().cpu().numpy())
        else:
            a = np.ascontiguousarray(np.asarray(x))
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())

    feed(obj)
    return h.hexdigest()[:16]


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {str(k): round(float(v), 4) for k, v in profile.items() if isinstance(v, (int, float))}


def _server(release):
    """h3 and h3_stream of one ltx_server release; the other release's modules leave sys.modules first."""
    for name in [m for m in sys.modules if m.split(".")[0] == "ltx_server"]:
        del sys.modules[name]
    sys.path.insert(0, os.path.join(SERVER_ROOT, release))
    try:
        from ltx_server import h3, h3_stream
    finally:
        sys.path.pop(0)
    return h3, h3_stream


def _cat(cmd, **kw):
    """Stands in for each ffmpeg of the encode: reads all it is fed, writes nothing to disk."""
    kw.setdefault("stdout", subprocess.DEVNULL)
    return subprocess.Popen(["cat"], **kw)


def _encode(server, image):
    """The release's own wiring of H3PipelineAdapter._stream for this job: sharpen 0 (two passes), no stream."""
    h3, h3_stream = server
    vf = h3.video_filter(MODE, 0.0)
    luma, pin = h3.luma_wanted(MODE, False), h3.pins_start(False, False)
    if "pinned" in inspect.signature(h3.tone_hold).parameters:
        tone = h3.tone_hold(MODE, image, False, luma, pin, None)
    else:
        tone = h3.tone_hold(MODE, image, False, luma)
    fix = None
    if luma or tone is not None or pin:
        fix = h3.StartFix(image, luma=luma, tone=tone, pin=pin, undo_sharpen=h3.sharpen_amount(vf))
    enc = h3_stream.StreamedEncode(1344, 768, fps=h3.FPS, pin=fix, each=fix, late=None, nice=0, vf=vf,
                                   fragmented=False, keep=False, bands=1, popen=_cat)
    assert enc.broken is None, enc.broken
    return enc, bool(getattr(tone, "_match", False))


def _clip(pipeline, vae, prompt, image, arm, seed, kind, server=None):
    steps, marks, lines, feeds, kw, enc = [], {}, [], [], {}, None
    if server is not None:
        t = time.perf_counter()
        enc, band_hold = _encode(server, image)
        setup_s = time.perf_counter() - t

        def on_video_frames(run):  # on the decode's hand-out thread, as in serving
            t = time.perf_counter()
            enc.feed(run)
            feeds.append(time.perf_counter() - t)

        kw["on_video_frames"] = on_video_frames

    def on_event(event):
        now, name = time.perf_counter(), type(event).__name__
        if name == "DenoiseStep":
            steps.append(now)
        elif name in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    def sink(m):
        text = m.record["message"]
        if any(k in text for k in KEEP):
            lines.append(text[:300])

    sid = logger.add(sink, level="INFO")
    for k in REQUEST_KEYS:
        os.environ.pop(k, None)
    os.environ.update(REQUEST)
    os.environ.update(ARM_ENV[arm])
    vae.last_decode_profile = None
    host = _host()
    t = time.perf_counter()
    try:
        out = pipeline(prompt, seed=seed, on_event=on_event, num_inference_steps=9,
                       num_frames=policy.get_num_frames(10), height=768, width=1344, image=image, **kw)
        end = time.perf_counter()
    finally:
        logger.remove(sid)
        if enc is not None:
            broken = enc.broken
            enc.end_input()
            enc._writer.join(60)
            enc.abort()
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
    start = marks.get("denoising", [t])[0]
    rec = {
        "arm": arm, "seed": seed, "kind": kind, "job": JOB, "commit": COMMIT[:12], "at": round(time.time(), 1),
        "wall_s": round(end - t, 4),
        "to_denoise_s": round(start - t, 4),
        "step_end_s": [round(s - start, 4) for s in steps],
        "stage_steps": [8, 3] if len(steps) == 11 else [len(steps)],
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 4) for n, m in marks.items() if len(m) % 2 == 0},
        "after_last_step_s": round(end - steps[-1], 4) if steps else None,
        "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)),
        "load1_end": round(os.getloadavg()[0], 1),
        "log": lines[:80],
    }
    rec.update(host)
    if enc is not None:
        rec.update(server=ARM_SERVER[arm], band_hold=band_hold, feed_s=round(sum(feeds), 4), feed_calls=len(feeds),
                   first_feed_s=round(feeds[0], 4) if feeds else None, encode_setup_s=round(setup_s, 4), broken=broken)
    try:
        rec["video_sha"] = _sha(out.video)
        rec["audio_sha"] = _sha(out.audio)
    except Exception as e:  # a hash is a by-product: the timing row stands without it
        rec["hash_error"] = repr(e)[:200]
    return rec


def _run(mesh_device):
    assert ARMS and all(a in ARM_ENV for a in ARMS), ARMS
    ROOT.mkdir(parents=True, exist_ok=True)
    results, setup, clips = ROOT / "results.jsonl", ROOT / "setup.jsonl", ROOT / "clips.jsonl"
    todo = [a for a in ARMS if not (ROOT / f"block-{a}.done").exists()]
    if not todo:
        (ROOT / "done").write_text("nothing left\n")
        return
    prompt = json.load(open(CASES))["ex4"]["video_prompt"]
    image = Image.open(FRAME).convert("RGB")
    assert image.size == (1344, 768), image.size

    load0, loads = pm.cache.load_model, []

    def load(tt_model, **kw):  # the transformer must come from the warm cache: a conversion would eat the job
        sub, get0, t = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict"), time.perf_counter()
        try:
            if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
                return load0(tt_model, **kw)

            def get():
                raise RuntimeError(f"t1657: the cached weights of {sub} did not load as a cache hit")

            kw["get_torch_state_dict"], kw["create_cache"] = get, False
            return load0(tt_model, **kw)
        finally:
            loads.append({"subfolder": sub, "seconds": round(time.perf_counter() - t, 1)})
            logger.info(f"T1205 load '{sub}': {loads[-1]['seconds']} s ({_left():.0f} s left)")

    pm.cache.load_model = load
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)
    # As in t1490's drive: with warmup=False no audio trace exists, so the audio decode runs untraced in every arm.
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    assert pipeline._latent_upscaler is not None, "the learned upscaler is not loaded"
    assert weights == policy.EROS_MAX_V1_TURBO, weights
    load_s = round(time.perf_counter() - t0, 2)
    _append(setup, dict(_host(), job=JOB, commit=COMMIT[:12], arms=ARMS, todo=todo, load_s=load_s, loads=loads))
    logger.info(f"T1205 loaded in {load_s} s ({_left():.0f} s left), arms to do: {','.join(todo)}")

    first = True
    for arm in todo:
        server = _server(ARM_SERVER[arm]) if arm in ARM_SERVER else None
        rows = []
        for seed, kind in [(SEEDS[0], "warm")] * (2 if first else 1) + [(s, "timed") for s in SEEDS]:
            if _left() < CLIP_S:
                raise OutOfTime(f"arm {arm}, {kind} clip of seed {seed}: {CLIP_S:.0f} s needed, {_left():.0f} s left")
            rec = _clip(pipeline, vae, prompt, image, arm, seed, kind, server)
            rec["two_pass"] = any("refine" in m for m in rec["log"]) and len(rec["step_end_s"]) == 11
            _append(clips, rec)  # every clip at once: a cut block is still on record here
            rows.append(rec)
            d = rec.get("decode_profile") or {}
            logger.info(
                f"T1205 clip {arm} seed {seed} {kind}: wall {rec['wall_s']:.2f} s, decode {d.get('total')}, blend {d.get('blend')}, "
                f"callback {rec.get('feed_s')}, load {rec.get('load1')}, two_pass {rec['two_pass']}, "
                f"frames {str(rec.get('video_sha'))[:16]} ({_left():.0f} s left)")
        for rec in rows:  # a block reaches results.jsonl only whole
            _append(results, rec)
        (ROOT / f"block-{arm}.done").write_text(f"{JOB}\n")
        first = False
    (ROOT / "done").write_text(f"{JOB}\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    logger.info("T1205 body: the device is open")
    try:
        try:
            _STOP["armed"] = True
            if _STOP["why"] is not None:
                raise KeyboardInterrupt(f"{_STOP['why']} before the test body")
            _run(mesh_device)
        except (OutOfTime, KeyboardInterrupt) as e:
            _STOP["armed"] = False
            (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
            logger.warning(f"T1205 stopped: {type(e).__name__}: {e}")
        finally:
            _STOP["armed"] = False
    except KeyboardInterrupt as e:  # a second raise that came in before the first one's disarm
        _STOP["armed"] = False
        (ROOT / "stopped").write_text(f"KeyboardInterrupt: {e}\n")
        logger.warning(f"T1205 stopped: KeyboardInterrupt (second raise): {e}")
    if _STOP["at"]:
        logger.info(f"T1205 stop raised {len(_STOP['at'])} time(s), at: {' | '.join(_STOP['at'])}")
    logger.info("T1205 body ends: the fixture closes the device")
