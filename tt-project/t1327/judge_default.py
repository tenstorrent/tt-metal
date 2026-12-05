#!/usr/bin/env python3
"""judge_default.py: the default-path runs of the second default's head (task #1327, labels df2 and ed2).

Each clip rendered with the env unset must decode at overlap 32 through the policy table (decode_fields [32, True]) and
give the bytes of the judged o32 arm of the same seed (crc32 of the yuv; device output is deterministic). Prints one row
a clip with the clip and decode seconds beside the measured 32 arm, the load warm-up's rows, and PASS, FAIL or
INCOMPLETE. Exit 0 pass, 6 fail, 1 incomplete. Reads only; writes nothing.
"""
import json
import pathlib
import sys

R = pathlib.Path("/home/smarton/fasth3/data/t1327/out")
# (label, cell, seed): (crc32 of the judged o32 clip, its decode seconds)
WANT = {
    ("df2", "10-768x1344", 44): ("69ce6034", 2.037),
    ("df2", "10-768x1344", 42): ("5622a398", 2.037),
    ("df2", "5-1344x768", 44): ("ad54a24e", 0.609),
    ("df2", "5-1344x768", 42): ("596c9bee", 0.609),
    ("df2", "10-1344x768", 44): ("ae80a7e9", 1.11),
    ("ed2", "10-1344x768", 44): ("89fe875f", 1.103),
    ("ed2", "10-1344x768", 42): ("cc6cc2d6", 1.103),
}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


bad, seen = [], set()
for label in ("df2", "ed2"):
    for r in rows(R / label / "renders.jsonl"):
        key = (label, r["cell"], r["seed"])
        crc, dec = WANT.get(key, (None, None))
        ok = r.get("decode_fields") == [32, True] and r.get("decode_fields_end") == [32, True] and r.get("crc32") == crc
        if not r.get("warmup"):
            seen.add(key)
        elif key == ("df2", "10-1344x768", 44):
            seen.add(key)  # the landed cell is re-checked by its warm-up clip alone
        if not ok:
            bad.append(r["name"])
        vae = (r.get("sections_s") or {}).get("vae")
        print(f"{r['name']:38s} job {r['job']} fields {r.get('decode_fields')} crc {r.get('crc32')} want {crc} "
              f"{'ok ' if ok else 'BAD'} clip {r['render_s']:.3f} s decode {vae} s (32 arm {dec}) timed {r.get('timed')}")
    for s in rows(R / label / "setup.jsonl"):
        if s.get("kind") == "warm32":
            print(f"{label} warm32: {json.dumps(s)[:300]}")
            if s.get("error"):
                bad.append(f"{label} warm32")
missing = sorted(set(WANT) - seen)
if bad:
    print("FAIL:", bad)
    sys.exit(6)
if missing:
    print("INCOMPLETE, missing:", missing)
    sys.exit(1)
print("PASS: every default-path clip decoded at 32 and equals its judged o32 clip")
