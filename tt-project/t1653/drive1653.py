# READY1205
"""t1653 stop check: device time of the Qwen3-VL vision tower and of the text encoder on a Flash pipeline.

The pipeline encodes the hedgehog request as text alone and as first + last. On the third encode of each kind the
tower's and the encoder's forward are measured in place, on the inputs the pipeline built: op by op (dispatch
seconds, then the sync that waits for the device) and from a captured trace (a blocking replay, then a sync).
A replay's seconds are the device time plus the copy of the inputs into the trace's buffers. No clip is rendered.

The tower's attention uploads two small index tensors in every layer (encoders/vision.py, `cu_window` and
`q_offsets`), and a capture refuses a write. For the tower the driver therefore keeps each of them after its first
upload (`_Uploads`), times the op-by-op forward once more that way, and captures the trace on top of it."""

import json
import os
import time
import traceback
from pathlib import Path

os.environ["MINIMAX_H3_PROMPT_REUSE"] = "0"  # every encode runs the tower and the encoder

import pytest
import torch
from PIL import Image

import models.tt_dit.encoders.vision as vision_mod
import ttnn
from models.tt_dit.pipelines.minimax_h3.packing import prepare_keyframe_image
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.tracing import Tracer

ROOT = Path(os.environ["T1205_ROOT"])
JOB = os.environ["T1205_JOB"]
FLASH = os.environ["MINIMAX_H3_FLASH_PATH"]
PROMPT = json.loads(Path(os.environ["T1205_CASES"]).read_text())["ex4"]["video_prompt"]
HEIGHT, WIDTH = 768, 1344
RUNS = 5
STATE = {"mesh": None, "on": False, "kind": ""}

# Stop path (t1649: taken from drive_flash1598.py of commit 8382d9212763, proven on a galaxy by task 1639,
# `STOPPATH: ok ecd815daadbf`; it came after job 526 on f202: a SIGTERM that never reached this handler, then a
# SIGKILL with the device open). A stop must end in the device close of the fixture's teardown, never in a kill:
# - the handlers are set at import and only record until the test body arms them, so a stop that lands while the
#   fixture opens the device is kept and the open is not torn;
# - outside the test body a signal raises nothing, so the close itself is never interrupted;
# - the job body's stop file is read by a thread and handed to the main thread without a kernel signal (the route
#   that does not depend on what the launcher or a library did to the signal table);
# - SIGUSR1 dumps every thread's stack to the log (the job body asks for it when a stop is not taken).
import _thread  # noqa: E402
import signal  # noqa: E402
import faulthandler  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

from loguru import logger  # noqa: E402

_STOP = {"why": None, "armed": False, "raised": 0.0, "at": []}
STOP_FILE = Path(os.environ.get("T1205_STOP_FILE") or (ROOT / "stop-request"))
RETRY_S = 0.5  # a stop that did not reach the test body is raised again after this long (job 464: 3 s lost 9 s)


def _term(signum, frame):
    now = time.time()
    if _STOP["why"] is None:
        _STOP["why"] = f"signal {signum}"
    if _STOP["armed"] and now - _STOP["raised"] >= RETRY_S:
        _STOP["raised"] = now
        if frame is not None and len(_STOP["at"]) < 40:  # where each raise went in: the log names the ones that were lost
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


class OutOfTime(RuntimeError):  # this driver has no deadline; the name is kept for the shared test body
    pass


_orig_load_model = cache.load_model


def _load_model(tt_model, **kw):
    """A leaf that is not converted yet is refused: this job converts and writes nothing large."""
    sub = kw.get("subfolder", "")
    if (
        sub.startswith(("transformer", "text_encoder"))
        and kw.get("get_torch_state_dict") is not None
        and not tt_model.is_loaded()
    ):

        def refuse():
            raise RuntimeError(f"T1653 no converted leaf for '{sub}'")

        kw = kw | {"get_torch_state_dict": refuse}
    return _orig_load_model(tt_model, **kw)


def _say(text):
    print(f"T1653 {text}", flush=True)


def _row(**row):
    row = dict(job=JOB, load1=os.getloadavg()[0], **row)
    with (ROOT / "results.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def _sync():
    ttnn.synchronize_device(STATE["mesh"])


def _flat(out):
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in _flat(o)]
    return [out]


def _host(out):
    composer = ttnn.ConcatMeshToTensor(STATE["mesh"], dim=0)
    return [ttnn.to_torch(t, mesh_composer=composer).float().clone() for t in _flat(out)]


def _med(xs):
    return sorted(xs)[len(xs) // 2]


class _Uploads:
    """Stands in for `ttnn` and `typed_tensor` in encoders/vision.py: each small index tensor is uploaded once."""

    def __init__(self):
        self.kept, self.calls = {}, 0

    def __getattr__(self, name):
        return getattr(ttnn, name)

    def _keep(self, key, make):
        self.calls += 1
        if key not in self.kept:
            self.kept[key] = make()
        return self.kept[key]

    def from_torch(self, t, **kw):
        key = ("from_torch", tuple(t.flatten().tolist()), str(kw.get("dtype")))
        return self._keep(key, lambda: ttnn.from_torch(t, **kw))

    def typed_tensor(self, t, dtype, **kw):
        key = ("typed", tuple(t.flatten().tolist()), str(dtype), kw.get("mesh_axis"), kw.get("shard_dim"))
        return self._keep(key, lambda: _typed_tensor(t, dtype, **kw))


_typed_tensor = vision_mod.typed_tensor


def _eager(fn, tensors):
    dispatch, tail, out = [], [], None
    for _ in range(RUNS):
        out = None
        _sync()
        t0 = time.perf_counter()
        out = fn(*tensors)
        t1 = time.perf_counter()
        _sync()
        dispatch.append(t1 - t0)
        tail.append(time.perf_counter() - t1)
    return dispatch, tail, out


def _same(want, got):
    return all(torch.equal(a, b) for a, b in zip(want, got, strict=True))


def _measure(part, fn, tensors, keep_uploads=False, **note):
    """Time `fn(*tensors)` op by op and from a trace; the row says whether the trace's output equals the eager one."""
    row = dict(part=part, kind=STATE["kind"], **note)
    dispatch, tail, out = _eager(fn, tensors)
    want = _host(out)
    out = None
    row.update(eager_dispatch_s=dispatch, eager_sync_s=tail, outputs=[list(t.shape) for t in want])
    tracer = Tracer(fn, device=STATE["mesh"])
    try:
        if keep_uploads:
            uploads = _Uploads()
            vision_mod.ttnn, vision_mod.typed_tensor = uploads, uploads.typed_tensor
            kd, kt, out = _eager(fn, tensors)
            row.update(
                kept_dispatch_s=kd,
                kept_sync_s=kt,
                kept_equal=_same(want, _host(out)),
                uploads_a_call=uploads.calls // RUNS,
                uploads_kept=len(uploads.kept),
            )
            out = None
        t0 = time.perf_counter()
        tracer(*tensors, traced=True)
        _sync()
        row["capture_s"] = time.perf_counter() - t0
        replay, rtail = [], []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            out = tracer(*tensors, traced=True)
            t1 = time.perf_counter()
            _sync()
            replay.append(t1 - t0)
            rtail.append(time.perf_counter() - t1)
        got = _host(out)
        row.update(
            replay_s=replay,
            replay_sync_s=rtail,
            equal=_same(want, got),
            max_abs_diff=max(float((a - b).abs().max()) for a, b in zip(want, got, strict=True)),
        )
    except Exception as e:  # the row still carries the eager half
        frames = [f for f in traceback.format_tb(e.__traceback__)[-4:]]
        row["trace_error"] = "".join(frames) + str(e)[:700]
    finally:
        out = None
        vision_mod.ttnn, vision_mod.typed_tensor = ttnn, _typed_tensor
        tracer.release_trace()
        tracer.release_function()
    _row(**row)
    eager = _med(dispatch) + _med(tail)
    if "kept_dispatch_s" in row:
        kept = _med(row["kept_dispatch_s"]) + _med(row["kept_sync_s"])
        _say(
            f"part {part} {STATE['kind']}: {row['uploads_a_call']} uploads a call kept as {row['uploads_kept']}: "
            f"eager {kept:.4f} s against {eager:.4f} s, equal {row['kept_equal']}"
        )
    if "replay_s" in row:
        traced = _med(row["replay_s"]) + _med(row["replay_sync_s"])
        _say(
            f"part {part} {STATE['kind']} {note}: eager dispatch {_med(dispatch):.4f} + sync {_med(tail):.4f} s, "
            f"trace replay {_med(row['replay_s']):.4f} + sync {_med(row['replay_sync_s']):.4f} s, "
            f"saves {eager - traced:.4f} s, capture {row['capture_s']:.2f} s, equal {row['equal']} "
            f"(max diff {row['max_abs_diff']:.3g})"
        )
    else:
        _say(f"part {part} {STATE['kind']} {note}: eager {eager:.4f} s, trace failed: {row['trace_error'][-500:]!r}")


def _instrument(tower_cls, encoder_cls):
    tower_orig, encoder_orig = tower_cls.forward, encoder_cls.forward

    def tower_forward(self, patches, *, pos_embeds, rope, cu_seqlens=None):
        if STATE["on"]:
            cu = None if cu_seqlens is None else tuple(cu_seqlens)

            def fn(p, pe, c, s):
                return tower_orig(self, p, pos_embeds=pe, rope=(c, s), cu_seqlens=cu)

            _measure(
                "tower",
                fn,
                (patches, pos_embeds, rope[0], rope[1]),
                keep_uploads=True,
                patches=list(patches.shape),
                cu=cu,
            )
        return tower_orig(self, patches, pos_embeds=pos_embeds, rope=rope, cu_seqlens=cu_seqlens)

    def encoder_forward(self, input_ids, *, pos_embeds, vision_embeds=None, deepstack_embeds=None, **kw):
        if STATE["on"] and vision_embeds is None:  # with pictures the forward uploads a mask: no capture
            vision = ()

            def fn(ids, c, s, *vis):
                more = dict(vision_embeds=vis[0], deepstack_embeds=list(vis[1:])) if vis else {}
                return encoder_orig(self, ids, pos_embeds=(c, s), **more, **kw)

            _measure(
                "encoder",
                fn,
                (input_ids, pos_embeds[0], pos_embeds[1], *vision),
                tokens=list(input_ids.shape),
                layers=kw.get("num_layers"),
                vision=len(vision),
            )
        return encoder_orig(
            self, input_ids, pos_embeds=pos_embeds, vision_embeds=vision_embeds, deepstack_embeds=deepstack_embeds, **kw
        )

    tower_cls.forward, encoder_cls.forward = tower_forward, encoder_forward


def _run(mesh_device):
    STATE["mesh"] = mesh_device
    cache.load_model = _load_model
    t0 = time.perf_counter()
    pipeline = MiniMaxH3FlashPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
        flash_path=FLASH,
    )
    _say(f"load {time.perf_counter() - t0:.1f} s, encoder dynamic length {pipeline.encoder_dynamic_length}")
    first, last = (Image.open(os.environ[k]).convert("RGB") for k in ("T1205_FRAME", "T1205_END"))
    keyframes = [
        prepare_keyframe_image(first, HEIGHT, WIDTH, stretch=True),
        prepare_keyframe_image(last, HEIGHT, WIDTH, stretch=False),
    ]
    kinds = {"text": ("t2va", []), "first+last": ("fl2va", keyframes)}

    def encode(kind):
        _sync()
        t0 = time.perf_counter()
        out = pipeline._encode_request_prompt(kinds[kind][0], PROMPT, kinds[kind][1])
        _sync()
        del out
        return time.perf_counter() - t0

    for kind in kinds:  # the first encode of a kind builds and loads; the next two are the stage as served
        stage = [encode(kind) for _ in range(3)]
        _row(part="stage", kind=kind, stage_s=stage)
        _say(f"stage {kind}: first {stage[0]:.3f} s, then {stage[1]:.4f} and {stage[2]:.4f} s")
    _instrument(type(pipeline._vision_tower), type(pipeline._text_encoder))
    STATE["on"] = True
    for kind in kinds:  # text first: its encoder trace has no upload inside the forward
        STATE["kind"] = kind
        encode(kind)
    STATE["on"] = False
    for kind in kinds:  # the pipeline still encodes after the traces are released
        _say(f"stage {kind} after the traces: {encode(kind):.4f} s")
    (ROOT / "done").write_text(JOB + "\n")


@pytest.fixture(autouse=True)
def _stop_gate():
    # set up before mesh_device (autouse fixtures come first in a scope): a stop that is already there ends the job
    # before the device open
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] if STOP_FILE.exists() else None)
    if why:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "stopped").write_text(f"stop before the device open: {why}\n")
        logger.warning(f"T1205 stopped before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("T1205 gate: no stop, the device opens next")
    yield


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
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
