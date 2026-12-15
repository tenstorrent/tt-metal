# Task 1923: seconds a clip per arm from the box job's rows.jsonl (pipeline call, no export), with the stage
# split read from the pipeline's own log lines (seconds since the call's start):
#   small = start .. the first "denoise breakdown" line; up = start of the upscaler .. "refine pass: N forwards"
#   (the upscaler's own printed seconds beside it); full = "refine pass: N forwards" .. the second "denoise
#   breakdown"; decode = the rest (colour keep, video and sound decode). small + up + full + decode = wall.
#   secs1923.py <rows.jsonl>
import json
import re
import sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
out = []
for r in rows:
    if r.get("kind") != "clip":
        continue
    dn = [(t, x) for t, x in r["lines"] if x.startswith("denoise breakdown")]
    ref = [t for t, x in r["lines"] if re.match(r"refine pass: \d+ forwards", x)]
    up = [float(re.search(r": ([0-9.]+)s", x).group(1)) for t, x in r["lines"] if x.startswith("learned latent upscale")]
    ms = [int(re.search(r"\((\d+) ms/step\)", x).group(1)) for t, x in dn]
    first = [float(re.search(r"first step ([0-9.]+)s", x).group(1)) for t, x in dn]
    row = {
        "arm": r["arm"],
        "seed": r["seed"],
        "timed": r["timed"],
        "wall": r["wall_s"],
        "small": round(dn[0][0], 2),
        "up": round(ref[0] - dn[0][0], 2),
        "up_own": up[0],
        "full": round(dn[1][0] - ref[0], 2),
        "decode": round(r["wall_s"] - dn[1][0], 2),
        "first_step": first,
        "ms_step": ms,
        "load": [r["before"]["load1"], r["after"]["load1"]],
        "aiclk": r["after"]["aiclk"],
        "sha": r["sha"],
    }
    out.append(row)
    print(json.dumps(row))
for arm in dict.fromkeys(r["arm"] for r in out):
    t = [r for r in out if r["arm"] == arm and r["timed"]]
    if t:
        m = lambda k: round(sum(r[k] for r in t) / len(t), 2)  # noqa: E731
        print(f"ARM {arm}: {len(t)} timed clips, wall {m('wall')} s = small {m('small')} + up {m('up')} + full {m('full')} + decode {m('decode')}")
