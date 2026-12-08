#!/usr/bin/env python
"""looksound1466.py <out folder>: the look of Addendum 13 (/home/smarton/fasth3/private/head-dip/RULE.txt): the decoded
head crops of small forward 7 (p1.6 in the files) of request (a), the picture free-running with the authors' sound fed
(full-sfed), beside the authors', opened before a number of it is quoted. CPU only; run by post1466.sh with the authors'
ComfyUI environment, inside its harness/bin/fasth3-cpu hold (one decode, about 16 min at 4 threads, 60 GB).

The authors' frames (`ref`) and job 733's free-running and fed frames of the same forward are copied from
/home/smarton/fasth3/data/t1466/look when that folder's pick is this forward; a tag with no frames there is decoded
from its latent when the latent is still on disk. look1466.py does the decode, the sheet and the rows (its D is the
measure's search on decoded x0 frames, not row R1's D of an exported clip). Writes <out>/<tag>.frames.npy,
look-head-f0-8.jpg, look-head-f0-4.jpg, decode.json and look1466.json (nothing beside this file).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import look1466 as L  # noqa: E402

c = L.c
KEPT = Path("/home/smarton/fasth3/data/t1466/look")
PK = {"label": "full", "fwd": "p1.6", "pass": 1, "i": 6, "leaves": "sfed",
      "why": "Addendum 13: small forward 7 of request (a), the picture free-running with the authors' sound fed"}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    L.HERE = out  # look1466.json of job 733's look stays as it is beside the scripts
    ref = c.load("p1-x0-6-video.npy")
    lat = {"ref": ref}
    for mode in ("free", "fed", "sfed"):
        f = c.OUT / "full" / f"full-{mode}.x0.p1.6.video.npy"
        if f.exists():
            lat[mode] = c.clip(np.load(f, allow_pickle=False), ref)[None]
    if "sfed" not in lat:
        print("looksound1466: request (a) kept no x0 of p1.6: nothing to show")
        return 4
    secs = json.loads((out / "decode.json").read_text()) if (out / "decode.json").exists() else {}
    if secs.get("pick") != PK:
        for f in out.glob("*.frames.npy"):
            f.unlink()  # frames of another pick
        secs = {"pick": PK}
    try:
        kept = json.loads((KEPT / "look1466.json").read_text())
        same = all(kept["pick"].get(k) == PK[k] for k in ("label", "fwd"))
    except (OSError, ValueError, KeyError):
        kept, same = {}, False
    for tag in ("ref", "free", "fed"):
        src, dst = KEPT / f"{tag}.frames.npy", out / f"{tag}.frames.npy"
        if same and src.exists() and not dst.exists():
            shutil.copyfile(src, out / f"{tag}.frames.tmp.npy")
            (out / f"{tag}.frames.tmp.npy").replace(dst)
            secs[tag] = dict((kept.get("decode") or {}).get(tag) or {}, copied_from=str(src))
            print("looksound1466: frames of", tag, "copied from", src, flush=True)
        if not dst.exists() and tag not in lat:
            print("looksound1466: no frames and no latent of", tag, "(left out)", flush=True)
    (out / "decode.json").write_text(json.dumps(secs, indent=1) + "\n")
    lat = {tag: x for tag, x in lat.items() if tag in ("ref", "free", "fed", "sfed")}
    order = [t for t in ("ref", "free", "fed", "sfed") if t in lat or (out / f"{t}.frames.npy").exists()]
    L.auto(out, {t: lat.get(t) for t in order}, PK)
    return 0


if __name__ == "__main__":
    sys.exit(main())
