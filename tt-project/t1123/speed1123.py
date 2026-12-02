#!/usr/bin/env python3
"""Task #1123: label every job and exported clip by the four ComfyUI-layout speed defaults, from the job record alone
(the user's correction of 06:13 PST 12-02, message id 2483: an arm said to have every change off must have these four
off, proved from its job record). The record is the `switches` field run1123s.sh / drive_t1123s.py write into
data/t1123/out/<label>/setup.jsonl when the model is built. Off means: MINIMAX_H3_AGMM_MODE=accurate, and each of
MINIMAX_H3_QKV_MM_FIDELITY, MINIMAX_H3_FF_UP_MM_FIDELITY, MINIMAX_H3_SDPA_MM_FIDELITY at hifi2 or above (LoFi is the
speed default of this layout; an unset variable takes the default, so it counts as on). H3_SOL_ATTN=0 turns none off.
Usage: speed1123.py [--write]   (--write also saves the table as SPEED-DEFAULTS.txt in the results folder)"""
import glob
import json
import sys
from pathlib import Path

DATA = Path("/home/smarton/fasth3/data/t1123/out")
OUT = Path("/home/smarton/fasth3/private/lightx2v-10eros")
FID = ("MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY")


def verdict(sw):
    on = []
    if (sw.get("MINIMAX_H3_AGMM_MODE") or "").lower() != "accurate":
        on.append("matmul mode %s" % (sw.get("MINIMAX_H3_AGMM_MODE") or "unset (balanced)"))
    for k in FID:
        if (sw.get(k) or "").lower() not in ("hifi2", "hifi3", "hifi4"):
            on.append("%s %s" % (k, sw.get(k) or "unset (LoFi)"))
    return on


def main():
    loads = {}
    for p in sorted(glob.glob(str(DATA / "*" / "setup.jsonl"))):
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "load" and isinstance(r.get("switches"), dict):
                loads[(r.get("label"), str(r.get("job")))] = r["switches"]
    lines = []

    def row(what, key):
        sw = loads.get(key)
        if sw is None:
            return "%s: job %s (%s): NO JOB RECORD, the four speed defaults are unproved: no clean baseline" % (what, key[1], key[0])
        on = verdict(sw)
        vals = "matmul mode %s, to_qkv %s, feed-forward-up %s, ring attention %s" % tuple(
            sw.get(k, "unset") for k in ("MINIMAX_H3_AGMM_MODE",) + FID)
        if on:
            return "%s: job %s (%s): SPEED DEFAULTS ON (%s): no clean baseline [%s]" % (what, key[1], key[0], "; ".join(on), vals)
        return "%s: job %s (%s): the four speed defaults are off [%s]" % (what, key[1], key[0], vals)

    clips, idx = {}, OUT / "clips" / "index.jsonl"
    if idx.exists():
        for line in open(idx):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("name"):
                clips[r["name"]] = r
    for name, r in sorted(clips.items()):
        lines.append(row("clip " + name, (r.get("label"), str(r.get("job")))))
    used = {(r.get("label"), str(r.get("job"))) for r in clips.values()}
    for key in sorted(loads):
        if key not in used:
            lines.append(row("model build with no exported clip", key))
    text = "\n".join(lines) or "no job record and no clip yet"
    print(text)
    if "--write" in sys.argv:
        (OUT / "SPEED-DEFAULTS.txt").write_text(
            "Task #1123: the four ComfyUI-layout speed defaults per clip, read by script (speed1123.py) from each job's own record.\n" + text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
