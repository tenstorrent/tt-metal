# Task 1759, read-only helper of wait-check.sh: prints one line once the serving project's voice-row driver
# (its task 10744, run 33253; test renders on f302 from a private build of ltx-rt b81e9c0ca24f; folder below,
# listed and read only) has rows worth a read: its own table (rows.json with rows), the driver's end
# (drive.done), or a voice leg not read yet (LV LightX2V, EV ErosMax; legs already read are the arguments)
# with at least 3 counted clips (seeds 42-44) beside at least 2 counted clips of its plain twin (LP, EP).
# The driver copies clips_<leg>.json here after each leg's job ended.
import json
import os
import sys

RN = "/home/smarton/sulphur/ltx-server/tt-project/state/runs/33253"
READ = set(sys.argv[1:])


def counted(leg):
    try:
        d = json.load(open(os.path.join(RN, "clips_%s.json" % leg)))
    except (OSError, ValueError):
        return 0
    clips = d.get("clips") if isinstance(d, dict) else None
    if not isinstance(clips, dict):
        return 0
    return sum(1 for c in clips.values()
               if isinstance(c, dict) and c.get("seed") in (42, 43, 44) and c.get("completed"))


try:
    t = json.load(open(os.path.join(RN, "rows.json")))
    if isinstance(t, dict) and t.get("rows"):
        print("the serving project's voice-row table has %d rows: %s/rows.json" % (len(t["rows"]), RN))
        raise SystemExit(0)
except (OSError, ValueError):
    pass
if os.path.exists(os.path.join(RN, "drive.done")):
    rc = ""
    try:
        rc = open(os.path.join(RN, "drive.rc")).read().strip()
    except OSError:
        pass
    print("the serving project's voice-row driver ended (drive.rc '%s'): read %s/clips_*.json" % (rc, RN))
    raise SystemExit(0)
for voice, plain, name in (("LV", "LP", "LightX2V"), ("EV", "EP", "ErosMax")):
    if voice in READ:
        continue
    nv, npl = counted(voice), counted(plain)
    if nv >= 3 and npl >= 2:
        print("%s voice leg %s has %d counted clips beside %d plain (%s): %s/clips_%s.json"
              % (name, voice, nv, npl, plain, RN, voice))
        break
