# t1862 driver: several HyperFlow H3 Flash requests in ONE process (one model load), each clip set byte for byte
# against the earlier clip of the same request from the same noise. tt-project/t1842/drive1842.py made those clips,
# one kind of request a process; this file loads it from its own folder for the noise patch, the compare and the rows.
# Requests (T1862_REQS, in order), all 10 s 1344x768, 243 frames, start + last pictures, seed 42:
#   s4 sheet, 4 forwards | s6 sheet, 6 forwards | v4 voice, 4 forwards   (task ref2va)
#   p4 plain twin of the sheet cell, 4 forwards                           (task t2va: a process of its own)
# A process holds one task: the serving project respawns its worker for a Flash job of another task
# (/home/smarton/chat-run/t9579/ltx_server/hotswap.py, `_h3_swappable`), and the tree has no Flash task switch.
# A request's first clip at a table setting runs untraced, its second captures the trace, its third runs from it:
# three rounds put the traces of all kinds at rung 79872 in the trace region at once.
# Not a timing job. Each row carries the traces alive after the clip, the chips' clock and the 1-minute host load.
# Env: those of drive1842.py (T1809_ROOT, T1809_FLASH, T1809_DEADLINE, ...) and T1862_REQS, T1862_IN, T1862_CMP.
import hashlib
import importlib.util
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("drive1842", Path(__file__).with_name("drive1842.py"))
d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d)  # loads ttnn first, then the pipeline modules, and patches the start noise

from loguru import logger  # noqa: E402
from PIL import Image  # noqa: E402

pf = d.pf
ROOT = d.ROOT
INS = Path(os.environ["T1862_IN"])
REQS = os.environ["T1862_REQS"].split()
CMPS = dict(item.split("=", 1) for item in os.environ.get("T1862_CMP", "").split())
KIND = {"s4": ("ref", "pics", 4), "s6": ("ref", "pics", 6), "v4": ("ref", "voice", 4), "p4": ("fl", "pics", 4)}
SEED = 42
assert REQS and all(r in KIND for r in REQS) and len({KIND[r][0] for r in REQS}) == 1, REQS


def _traces(pipeline):
    """The denoise traces of the transformer now, as `key:captured`."""
    try:
        t = pipeline._transformer
        stack = type(t).block_stack
        out = [f"{k}:{getattr(v, 'trace_captured', '?')}" for k, v in stack._tracers_keyed.get(t, {}).items()]
        plain = stack._tracers.get(t)
        return out + ([f"unkeyed:{getattr(plain, 'trace_captured', '?')}"] if plain is not None else [])
    except Exception as exc:  # noqa: BLE001 (a fact for the row, never the clip's failure)
        return [f"unread: {type(exc).__name__}: {exc}"]


def _inputs(cell, mode):
    src = INS / cell
    first = Image.open(src / "first.png").convert("RGB")
    last = Image.open(src / "last.png").convert("RGB")
    assert first.size == (d.W, d.H) and last.size == (d.W, d.H), (first.size, last.size)
    call = {"image": first, "last_image": last}
    if mode == "ref":
        anchors = [d.MiniMaxH3Reference(image=first, anchor="first"), d.MiniMaxH3Reference(image=last, anchor="last")]
        if cell == "voice":
            wave_, rate = d.decode_reference_audio(str(src / "voice.wav"))
            refs = anchors + [d.MiniMaxH3Reference(audio=wave_, sample_rate=rate)]
        else:
            sheet = Image.open(src / "sheet.png").convert("RGB")
            assert sheet.size == (d.W, d.H), sheet.size
            refs = [d.MiniMaxH3Reference(image=sheet)] + anchors
        call = {"references": refs}
    return (src / "prompt.txt").read_text().strip(), call


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    mode = KIND[REQS[0]][0]
    task = "ref2va" if mode == "ref" else "t2va"
    inputs = {r: _inputs(KIND[r][1], mode) for r in dict.fromkeys(REQS)}
    logger.add(
        lambda m: d.KEPT.append(str(m).strip()[-300:]),
        filter=lambda r: bool(d.KEEP.search(r["message"])),
        format="{message}",
    )
    t0 = time.time()
    try:
        pipeline = pf.MiniMaxH3FlashPipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=d.weights_dir("text_encoder", "vae", "audio_vae"),
            task=task,
            dit_fsdp=False,
            vae_output_type="yuv420",
            warmup=False,
            flash_path=d.FLASH,
        )
        ladder = d._serve_ladder(pipeline)
    except Exception as exc:  # noqa: BLE001 (the row of a process that raises is its error)
        d._fail("create_pipeline", exc)
        return
    setup = {
        "kind": "load",
        "arm": d.ARM,
        "task": pipeline.task,
        "reqs": REQS,
        "load_s": round(time.time() - t0, 1),
        "ladder_near": [r for r in ladder if 73000 < r < 84000],
        "floor_rungs": list(pipeline._table_floor_rungs()),
        "pin_rows": sorted(pipeline._balanced_pin_rows()),
        "floor_flag": os.environ.get(pf.TABLE_FLOOR_FLAG),
        "tree": os.environ.get("T1809_SHA"),
        **d._host(),
    }
    d._append("setup.jsonl", setup)
    logger.info(f"T1809 loaded: {json.dumps(setup, default=str)[:1500]}")
    st = {}

    def on_event(ev):
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            st["open"][ev.name] = now
        elif kind == "SectionEnd":
            st["sec"][ev.name] = st["sec"].get(ev.name, 0.0) + now - st["open"].pop(ev.name, now)
        elif kind == "DenoiseStep":
            st["steps"] += 1

    for n, req in enumerate(REQS, 1):
        tag = f"{n}-{req}"
        if (ROOT / tag / "done").exists():
            continue
        mode, cell, forwards = KIND[req]
        left = None if not d.DEADLINE else d.DEADLINE - time.time()
        need = 75.0 if n == 1 else 50.0
        if d._stop_asked() or (left is not None and left < need):
            why = "stop asked" if d._stop_asked() else f"{left:.0f} s left, {need:.0f} needed"
            logger.info(f"T1809 stops before request {tag}: {why}")
            (ROOT / "stopped").write_text(f"before request {tag}: {why}\n")
            return
        del d.KEPT[:]
        d.NOISE.clear()
        d.MODE, d.CELL, d.NOW["seed"] = mode, cell, SEED  # what the noise patch of drive1842.py reads
        d.CMP = {"earlier": CMPS[req]} if req in CMPS else {}
        prompt, call = inputs[req]
        host = d._host()
        st.update(open={}, sec={}, steps=0, t1=time.perf_counter())
        try:
            result = pipeline(
                prompt,
                seed=SEED,
                on_event=on_event,
                num_inference_steps=forwards + 1,
                num_frames=d.FRAMES,
                height=d.H,
                width=d.W,
                **call,
            )
        except Exception as exc:  # noqa: BLE001
            logger.info(f"T1809 traces at the failure: {_traces(pipeline)}")
            d._fail(f"pipeline call, request {tag} ({mode} {cell}, {forwards} forwards), clip {n} of the process", exc)
            return
        wall = time.perf_counter() - st["t1"]
        frames = np.ascontiguousarray(np.asarray(result.video))
        assert frames.dtype == np.uint8 and frames.shape[1:] == (d.H * 3 // 2, d.W), (frames.dtype, frames.shape)
        seq = pipeline.last_seq_len
        folder = ROOT / tag / f"s{SEED}"
        folder.mkdir(parents=True, exist_ok=True)
        sound, sound_facts = d._sound(result, folder)
        against = d._against(frames, sound, SEED)
        earlier = against.get("earlier") or {}
        same = bool(earlier.get("same")) and bool((earlier.get("sound") or {}).get("same"))
        if not same:
            frames.tofile(folder / "frames.yuv")  # kept on the box only where the clip differs
        row = {
            "kind": "clip",
            "arm": d.ARM,
            "req": tag,
            "mode": mode,
            "cell": cell,
            "forwards": forwards,
            "seed": SEED,
            "job": os.environ.get("T1809_JOB"),
            "same": same,
            "sha": hashlib.sha256(frames.tobytes()).hexdigest()[:20],
            "steps": st["steps"],
            "seq": [int(seq.logical), int(seq.padded)],
            "traces": _traces(pipeline),
            "wall_s_untimed": round(wall, 1),
            "sections_s": {k: round(v, 1) for k, v in st["sec"].items()},
            "noise": dict(d.NOISE),
            "sound": sound_facts,
            "against": against,
            "log": d.KEPT[:60],
            **host,
        }
        d._append("results.jsonl", row)
        (ROOT / tag / "done").write_text("ok\n")
        logger.info(f"T1809 ROW {json.dumps({k: v for k, v in row.items() if k != 'log'})[:1500]}")
    (ROOT / "done").write_text("all requests\n")


@pytest.mark.parametrize(
    ("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"]
)
def test_t1862(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)
