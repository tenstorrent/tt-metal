"""Raw device rows of task 1716's f201 pair, as they are on disk: one line a request and arm. Not judged."""
import glob
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

D = "/home/smarton/fasth3/data/t1716"


def tail(path, n=1):
    try:
        with open(path, errors="replace") as f:
            return [line.rstrip("\n")[:300] for line in f.readlines()[-n:]]
    except OSError:
        return []


now = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST %m-%d")
out = [
    f"# task 1716 device rows, raw and not judged, written {now} by rows1716.py",
    "# box f201 (om-f2-gbh01, 160 W limit), base H3 + LightX2V ref2v 4 forwards, 10 s 1344x768, first+last + 5 s audio ref, seed 42",
    "# label ends -before (2714361fe8e8) or -after (2e1ce1686eb7); a5-s42 first request, a5-s42-r2 the same again, a8-s42 a new soundtrack",
]
for f in sorted(glob.glob(D + "/f201/res/*")):
    out += [f"# job {os.path.basename(f)}: {line}" for line in tail(f)]
out += [f"# chain end: {line}" for line in tail(D + "/f201/CHAIN-END")] or ["# chain end: not yet"]
rows = []
for f in sorted(glob.glob(D + "/out/*/results.jsonl")):
    label = os.path.basename(os.path.dirname(f))
    with open(f, errors="replace") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict) or "total_s" not in r:
                continue
            rows.append(
                "\t".join(
                    str(x)
                    for x in (
                        label,
                        r.get("name"),
                        r.get("total_s"),
                        r.get("request_s"),
                        json.dumps(r.get("sections"), sort_keys=True),
                        str(r.get("latent_sha256"))[:16],
                        str(r.get("frames_sha256"))[:16],
                        str(r.get("audio_sha256"))[:16],
                    )
                )
            )
if rows:
    out.append("label\trequest\ttotal_s\trequest_s\tsections_s\tlatent_sha256\tframes_sha256\taudio_sha256")
    out += rows
else:
    out.append(f"DEVICE ROWS: none at {now}")
    out += [f"# staging: {line}" for line in tail(D + "/f201/stage.log", 2)]
tmp = D + "/DEVICE-ROWS-1716.tsv.tmp"
with open(tmp, "w") as f:
    f.write("\n".join(out) + "\n")
os.replace(tmp, D + "/DEVICE-ROWS-1716.tsv")
print(f"rows1716: {len(rows)} rows")
