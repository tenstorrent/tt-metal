"""Task 2021 on FastH3's lane of yyz2-c21u08: rows of the H3 step loop's host and device overlap.

Task 1998's driver (drive1998.py, staged beside this file) runs the clips: one load, each side of a cell as a block
behind one untimed clip, two untimed clips at the process's start, the quiet gate before the first timed clip, a
timed clip's pictures and noise the same on every side. Here only the jobs, the sides and the kept `[parts]` lines:
  retime   the web default first + last 10 s clip on the measure tree (task 1996's marks plus this task's):
           p1 host-clock buckets, p2 also a sync after the forward and after the step ops
  web      the web default, first + last and start picture: the key unset / on / off
  p43, f31 the picker's 4 + 3 and ErosMax fast 3 + 1, first + last: the same three sides
  b10      orders 6996 / 7001: the web default first + last, 10 requests at once per arm (off, then on; seeds 42-51).
           The requests of an arm wait in a queue and one worker calls the pipeline back to back, as a serving worker
           does; a clip's sha and YUV export run on one host thread behind it. A `batch` row per arm: the seconds from
           the first request's start to the last one's end of device work and to its ready video, each also / 10.
The request's steps are serving's (the small pass's count), so the tree's own tables pick the device LCM step.
Rows: out/<job>/rows.jsonl, a clip row with `parts` (the marks' JSON) beside drive1998's fields (sha, audio_sha).
"""
import json
import os
import signal
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import drive1998 as d
import pytest
from loguru import logger

K = d.K
STEP_PARTS = K + "STEP_PARTS"
KEY = os.environ.get("T2021_KEY") or K + "STEP_OVERLAP"
SIDES = {"p1": {STEP_PARTS: "1"}, "p2": {STEP_PARTS: "2"}, "unset": {}, "on": {KEY: "on"}, "off": {KEY: "off"}}
ABC = ("unset", "on", "off")
d.REQUEST_KEYS += (STEP_PARTS, KEY)
# request steps stay drive1998's (9 / 5 / 4): the scheduler runs one fewer, which is what LCM_DEVICE_STEP_ON lists.
# Job `retime` (12-16 18:29 PST) ran with 8 and got one pass of 7 full forwards: its rows are not the web default.


def _c(name, recipe, req, sides):
    pk = "1" if req == "fl" else "0"  # serving: PROMPT_KEYFRAMES=0 for a start picture (t1971/SERVED-RECIPES.md:12)
    return d._cell(name, 10, recipe, req, pk, sides=sides, export=False, extra=dict(d.DENSE))


B10 = _c("web83-fl10x10", "l83", "fl", ("off", "on"))
B10.update(seeds=tuple(range(42, 52)), batch=10)
d.JOBS.update(
    {
        "b10": [B10],
        "retime2": [_c("web83-fl10", "l83", "fl", ("p1", "p2"))],
        "web": [_c("web83-fl10", "l83", "fl", ABC), _c("web83-st10", "l83", "st", ABC)],
        "p43": [_c("picker43-fl10", "l43", "fl", ABC)],
        "f31": [_c("fast31-fl10", "e31", "fl", ABC)],
    }
)


def _side(name):
    for key in (d.DEVICE_STEP, STEP_PARTS, KEY):
        os.environ.pop(key, None)
    os.environ.update(SIDES.get(name, {}))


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
                        logger.info("t2021: quiet gate still waits after 160 s")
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
def test_t2021(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.ROOT / "stop").touch())
    try:
        d._run(mesh_device)
    except Exception:
        d._append({"row": "failed", "error": traceback.format_exc()[-1500:]})
        logger.error("T2021 FAILED\n" + traceback.format_exc()[-3000:])
        (d.ROOT / "failed").touch()
        raise
