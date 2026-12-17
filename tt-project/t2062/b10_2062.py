"""Task 2062, 10 requests of one recipe at once: task 2055's b10_2055.py (task 2021's batch runner) on drive2062.py.

drive2062.py (beside this file) runs the clips: one load, each cell a block. A cell with `batch` (jobs j2 and j3: fast
3 + 1 as served, then 4 + 1, 5 + 1 and 3 + 1 with the colour step and the refine pass's sound, seeds 42-51) runs its
10 timed clips back to back with nothing of the driver between them; a host thread behind the device hashes and
exports each clip (the file is timed, not kept). MINIMAX_H3_LCM_DEVICE_STEP stays unset, as in job j1.
Rows: out/<job>/rows.jsonl: a clip row with dev_end_s, export_s and ready_s, and one `batch` row an arm
(dev_per_clip_s to the end of device work, ready_per_clip_s to the finished video file).
"""
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive2062 as d  # noqa: E402
import pytest
from loguru import logger


def _side(name):
    os.environ.pop(d.DEVICE_STEP, None)  # unset: the tree's own table picks the sampler step


_clip0 = d._clip


def _clip(pipeline, prompt, pictures, cell, clip):
    parts = []

    def sink(message):
        text = message.record["message"]
        if "[parts] " in text:
            parts.append(json.loads(text.split("[parts] ", 1)[1]))

    handle = logger.add(sink, level="INFO")
    try:
        frames, audio, result, row = _clip0(pipeline, prompt, pictures, cell, clip)
    finally:
        logger.remove(handle)
    row["parts"] = parts
    return frames, audio, result, row


PATH = (
    "driver queue: the arm's 10 requests are queued at once and one worker calls the pipeline back to back; "
    "sha and YUV export on one host thread behind it; no server"
)
_run_cell0, _sha0 = d._run_cell, d._sha


def _ready(result, frames, audio, tag, t0):
    """A request's host stage behind the device: the hashes and the exported file. `ready_s`: seconds since `t0`."""
    out = {"sha": _sha0(frames), "audio_sha": _sha0(audio)}
    t = time.perf_counter()
    try:
        d._export(result, frames, audio, tag)
        out["export_s"] = round(time.perf_counter() - t, 3)
        out["ready_s"] = round(time.perf_counter() - t0, 3)
    except Exception:
        out.update(export_s=None, ready_s=None, export_error=traceback.format_exc()[-600:])
    for f in (f"clip-{tag}.mp4", f"clip-{tag}.part.mp4", f"ykeys-{tag}.npy", f"audio-{tag}.npy"):
        (d.ROOT / f).unlink(missing_ok=True)  # the file is timed, not kept
    return out


def _run_cell(pipeline, prompt, picture, cell, first, n0, shapes):
    """A batch cell: each arm's timed clips run back to back with nothing of the driver's between them."""
    if not cell.get("batch"):
        return _run_cell0(pipeline, prompt, picture, cell, first, n0, shapes)
    rows, pool = [], ThreadPoolExecutor(1)
    d._sha = lambda x: None  # hashed on the host thread instead
    try:
        clips = d.order(cell, first)
        for k, clip in enumerate(clips):
            n = n0 + k
            timed = clip["kind"] == "timed"
            opens = timed and (k == 0 or clips[k - 1]["kind"] != "timed" or clips[k - 1]["arm"] != clip["arm"])
            closes = timed and (k + 1 == len(clips) or clips[k + 1]["arm"] != clip["arm"])
            if not timed or opens:  # an arm is cut before it starts, never inside
                left = sum(c["arm"] == clip["arm"] for c in clips[k:])
                if d._stop(max(d.FIRST_S if n == 0 else 25, 1.1 * left * d.clip_s(cell) + 25), n, clip["arm"]):
                    return None
            if not timed:
                d._forget(pipeline)
                if "p" not in d.GATE:
                    d.GATE["p"] = d._quiet("gate")
            if opens:
                if d.GATE.get("p") is not None:
                    try:
                        d.GATE["p"].wait(timeout=160)
                    except subprocess.TimeoutExpired:
                        logger.info("t2062: quiet gate still waits after 160 s")
                    d.GATE["p"] = None
                d._quiet("mark", "start", wait=20)
                t0, arm = time.perf_counter(), []
            frames, audio, result, row = _clip(pipeline, prompt, d._pictures(picture, clip["shift"]), cell, clip)
            d._enter(shapes, cell)
            row["n"] = n
            if not timed:
                rows.append(d._append(row))
                continue
            row["dev_end_s"] = round(time.perf_counter() - t0, 3)
            arm.append((row, pool.submit(_ready, result, frames, audio, f"{clip['arm']}-s{clip['seed']}", t0)))
            del frames, audio, result
            if closes:
                for r, ready in arm:
                    r.update(ready.result())
                    rows.append(d._append(r))
                d._quiet("mark", "end", wait=20)
                last = arm[-1][0]
                d._append(
                    {
                        "row": "batch",
                        "cell": cell["name"],
                        "arm": clip["arm"],
                        "side": clip["side"],
                        "requests": len(arm),
                        "dev_s": last["dev_end_s"],
                        "ready_s": last["ready_s"],
                        "dev_per_clip_s": round(last["dev_end_s"] / len(arm), 3),
                        "ready_per_clip_s": round(last["ready_s"] / len(arm), 3) if last["ready_s"] else None,
                        "wall_sum_s": round(sum(r["wall_s"] for r, _ in arm), 3),
                        "path": PATH,
                        **d._host(),
                    }
                )
        return rows
    finally:
        d._sha = _sha0
        pool.shutdown(wait=True)


d._side, d._clip, d._run_cell = _side, _clip, _run_cell


@pytest.mark.parametrize(("mesh_device", "device_params"), d._MESHES, indirect=["mesh_device", "device_params"])
def test_b10(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.ROOT / "stop").touch())
    try:
        d._run(mesh_device)
    except Exception:
        d._append({"row": "failed", "error": traceback.format_exc()[-1500:]})
        logger.error("T2062 FAILED\n" + traceback.format_exc()[-3000:])
        (d.ROOT / "failed").touch()
        raise
