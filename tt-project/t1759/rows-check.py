# Task 1759, read-only helper of wait-check.sh: prints one line once the serving project's LightX2V voice-row
# driver for f201 (its task 10744; rows file below, listed and read only) has clip rows worth a read:
# all 12 counted legs passed, or at least one voice leg passed and no leg has passed for 15 minutes
# (the driver ended or a user's stream holds the box again: the rows that exist are read then).
import json
import time

P = "/home/smarton/sulphur/ltx-server/tt-project/state/runs/33194/vrl/rows.jsonl"
try:
    f = open(P)
except OSError:
    raise SystemExit(0)
ok = {}
for x in f:
    try:
        r = json.loads(x)
    except Exception:
        continue
    if isinstance(r, dict) and r.get("model") and r.get("ok") and isinstance(r.get("name"), str):
        ok[r["name"]] = str(r.get("at", ""))
want = ["lightx2v-plain-s%d" % s for s in (42, 43, 44)] + \
    ["lightx2v-%s-s%d" % (v, s) for s in (42, 43, 44) for v in ("A-new", "A-rep", "B-new")]
have = [n for n in want if n in ok]
voice = [n for n in have if "-A-" in n or "-B-" in n]
if len(have) == len(want):
    print("all 12 counted LightX2V legs on f201 have rows: " + P)
elif voice:
    now = time.gmtime()
    sod = now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec
    ages = []
    for at in ok.values():   # "HH:MM:SSZ", UTC, no date
        try:
            h, m, s = (int(v) for v in at.rstrip("Z").split(":"))
        except ValueError:
            continue
        ages.append((sod - (h * 3600 + m * 60 + s)) % 86400)
    if ages and min(ages) > 900:
        print("%d of 12 counted LightX2V legs on f201 have rows and none is newer than 15 min: %s" % (len(have), P))
