#!/usr/bin/env python3
"""Task 1759: print one line when the serving project's voice-row driver has rows to read; print nothing while not.

Read only. The driver is the serving project's task 10744, run 33364 (`vr/vr2.sh`, `vr/vr2.py`): 28 legs a box
through that box's serving worker, rows in `vr/rows.jsonl`. A clip row has `model`; its name is
`<tag>-<case>-s<seed>` with tag `lx` (LightX2V, h3-fast) or `em` (ErosMax, h3-10eros-max) and case
`warm-plain`, `plain`, `warm-voice` (the first voice request after the reference twin's load), `male-new`,
`male-rep`, `female-new`. A re-homed run starts the box's plan from the top, so sets are counted per box and tag.

Arguments: sets already read, as `<box>:<tag>=<N>` (N ok voice rows of that set read so far), and `end` once the
driver's end was read. A line is printed when
  - the driver ended (`vr/vr2.rc` or `vr2b.rc` exists) and `end` is not given, or
  - a set has at least 2 ok plain rows and either 3 more ok voice rows than read, or all 9 voice legs with more
    than read, or more than read and no row written for 10 minutes (the driver left the box).
"""
import json
import os
import sys
import time

RUN = "/home/smarton/sulphur/ltx-server/tt-project/state/runs/33364"
ROWS = RUN + "/vr/rows.jsonl"
VOICE = ("male-new", "male-rep", "female-new")


def main():
    read, end_read = {}, False
    for a in sys.argv[1:]:
        if a == "end":
            end_read = True
        elif "=" in a:
            k, n = a.split("=", 1)
            read[k] = int(n)
    if not end_read:
        for f in (RUN + "/vr/vr2.rc", RUN + "/vr2b.rc"):
            if os.path.exists(f):
                print("the serving project's voice-row driver ended (%s): read %s" % (f[len(RUN) + 1:], ROWS))
                return
    try:
        lines = open(ROWS).read().splitlines()
        stale = time.time() - os.path.getmtime(ROWS) > 600
    except OSError:
        return
    plain, voice = {}, {}
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "model" not in r or not r.get("ok"):
            continue
        name, box = r.get("name", ""), r.get("box", "?")
        tag = name.split("-", 1)[0]
        key = "%s:%s" % (box, tag)
        case = name[len(tag) + 1:].rsplit("-s", 1)[0]
        if case == "plain":
            plain.setdefault(key, set()).add(name)
        elif case in VOICE:
            voice.setdefault(key, set()).add(name)
    for key in sorted(voice):
        n, seen = len(voice[key]), read.get(key, 0)
        if len(plain.get(key, ())) < 2 or n <= seen:
            continue
        if n >= seen + 3 or n >= 9 or stale:
            print("voice rows from the serving project: %s has %d ok voice rows (%d read) beside %d plain in %s"
                  % (key, n, seen, len(plain[key]), ROWS))
            return


main()
