#!/usr/bin/env python3
"""t1355: the landing head gives the clips of the A/B job again.

  proof1355.py <srv renders.jsonl> <land renders.jsonl> <out.json>

Every clip of label land (blx04 job on the landing head) must carry the latent sha256, the frame crc32
and the sound sha256 that jobs 011 and 018 recorded for the same recipe and seed (eager and traced were
equal there), and the six recipe x seed cells must all be there. Exit 0: equal on every clip. 3: not.
"""
import json
import re
import sys

KEY = re.compile(r"^(?:srv|land)-(ex4\w+-10-f\dr\d-2[ep]-s\d+)")
HASHES = ("latent_sha256", "crc32", "audio_sha256")
CELLS = [f"{c}-s{s}" for c in ("ex4fl-10-f3r1-2e", "ex4fl-10-f4r1-2p", "ex4s-10-f8r3-2p") for s in (44, 42)]


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def main(srv, land, out):
    want = {}
    for r in load(srv):
        want.setdefault(KEY.match(r["name"]).group(1), set()).add(tuple(r[h] for h in HASHES))
    cells, bad, clips = {}, [], load(land)
    for r in clips:
        k = KEY.match(r["name"]).group(1)
        got = tuple(r.get(h) for h in HASHES)
        c = cells.setdefault(k, {"hashes": dict(zip(HASHES, got)), "equal": True, "clips": 0, "timed_s": []})
        c["clips"] += 1
        if want.get(k) != {got}:
            c["equal"] = False
            bad.append(f"{r['name']}: {got} against {sorted(want.get(k, []))}")
        if r.get("timed") and not r.get("error"):
            c["timed_s"].append(r["render_s"])
    missing = [k for k in CELLS if k not in cells]
    ok = not bad and not missing and bool(clips)
    doc = {"ok": ok, "job": sorted({str(r.get("job")) for r in clips}), "clips": len(clips), "cells": cells,
           "missing": missing, "differ": bad}
    json.dump(doc, open(out, "w"), indent=1)
    print(f"land proof: {len(clips)} clips, {len(cells)} cells, differ {len(bad)}, missing {len(missing)}: "
          + ("same output" if ok else "NOT the same output"))
    for line in bad + [f"missing {k}" for k in missing]:
        print(" ", line)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
