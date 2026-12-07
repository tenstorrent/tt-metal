#!/usr/bin/env python3
"""task 1446: read Quad's and tt-buddy's status files (read only) for one Beanfield box before a render starts there.
python3 -I boxok1446.py ALIAS -> one line 'ok: ...' (exit 0) or 'wait: ...' (exit 3) with the rows read.
wait: a file is unreadable, the box is in neither file, Quad's row is not free and names a tray test, soak or stream,
or the free-boxes entry has blockers, is on the never list, or is not free for a soak, tray test, stream or worker."""
import csv
import json
import re
import sys

TSV = "/home/smarton/quad/results/yyz2-803/box-status.tsv"
JS = "/home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json"
a = sys.argv[1]
short = a.split("-", 1)[-1]
wait, seen, parts = [], 0, []
try:
    rows = list(csv.DictReader(open(TSV), delimiter="\t"))
    row = next((r for r in rows if (r.get("box") or "") in (a, short) or (r.get("box") or "").endswith(short)), None)
    if row:
        seen += 1
        quad, what = (row.get("quad") or ""), (row.get("what") or "")
        parts.append("tsv [quad=%s; what=%s; others_device_ok=%s; updated=%s]" % (quad[:60], what[:160], (row.get("others_device_ok") or "")[:120], (row.get("updated") or "")[:40]))
        if not quad.lower().startswith("free") and re.search(r"tray|soak|stream", quad + " " + what, re.I):
            wait.append("Quad's row is not free and names a tray test, soak or stream")
    else:
        parts.append("tsv [no row]")
except Exception as e:  # noqa: BLE001
    wait.append("box-status.tsv unreadable: %s" % str(e)[:80])
try:
    j = json.load(open(JS))
    ent = next((b for b in j.get("boxes", []) if b.get("box") in (a, short)), None)
    never = j.get("never") or []
    if any((n == a or (isinstance(n, dict) and n.get("box") == a)) for n in (never if isinstance(never, list) else list(never))):
        wait.append("on the never list of free-device-boxes.json")
    if ent:
        seen += 1
        reason = str(ent.get("reason") or "")
        parts.append("json [free=%s; device_jobs=%s; reason=%s; blockers=%s; updated_at=%s]" % (ent.get("free"), ent.get("device_jobs"), reason[:160], str(ent.get("blockers"))[:120], str(j.get("updated_at"))[:40]))
        if ent.get("blockers"):
            wait.append("the free-boxes entry has blockers")
        elif ent.get("free") is False and re.search(r"soak|tray|stream|worker|serving", reason, re.I):
            wait.append("the free-boxes entry is not free: " + reason[:80])
    else:
        parts.append("json [no entry]")
except Exception as e:  # noqa: BLE001
    wait.append("free-device-boxes.json unreadable: %s" % str(e)[:80])
if not seen and not wait:
    wait.append("the box is in neither status file")
print(("wait: " + "; ".join(wait) + " | " if wait else "ok: ") + " ".join(parts))
sys.exit(3 if wait else 0)
