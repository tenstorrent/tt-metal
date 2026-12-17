"""Task 2021 on FastH3's lane of yyz2-c21u08: rows of the H3 step loop's host and device overlap.

Task 1998's driver (drive1998.py, staged beside this file) runs the clips: one load, each side of a cell as a block
behind one untimed clip, two untimed clips at the process's start, the quiet gate before the first timed clip, a
timed clip's pictures and noise the same on every side. Here only the jobs, the sides and the kept `[parts]` lines:
  retime   the web default first + last 10 s clip on the measure tree (task 1996's marks plus this task's):
           p1 host-clock buckets, p2 also a sync after the forward and after the step ops
  web      the web default, first + last and start picture: the key unset / on / off
  p43, f31 the picker's 4 + 3 and ErosMax fast 3 + 1, first + last: the same three sides
The request's steps are serving's (the small pass's count), so the tree's own tables pick the device LCM step.
Rows: out/<job>/rows.jsonl, a clip row with `parts` (the marks' JSON) beside drive1998's fields (sha, audio_sha).
"""
import json
import os
import signal
import traceback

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


d.JOBS.update(
    {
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


d._side, d._clip = _side, _clip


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
