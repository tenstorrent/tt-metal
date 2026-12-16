#!/usr/bin/env python3
"""Task 1998: the pairs file of stage-pic1998.sh from a job's clips.jsonl.

python3 pairs1998.py <job out dir> <left arm> <right arm> <dest dir> [--picture home.png] [--name NAME]
One line a seed that both arms timed: left mp4, right mp4, tag, left audio npy, right audio npy, first picture, last
picture ('-' for a text clip). The pictures are the clip's own: drive1998.py's _pictures(picture, shift), written to
<dest dir>/pics. Prints the pairs file's path."""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("left"); ap.add_argument("right"); ap.add_argument("dest")
ap.add_argument("--picture"); ap.add_argument("--name")
a = ap.parse_args()
out, dest = Path(a.out), Path(a.dest)
dest.mkdir(parents=True, exist_ok=True)
clips = {}
for line in open(out / "clips.jsonl"):
    r = json.loads(line)
    if r.get("row") == "clip" and r.get("kind") == "timed":
        clips[(r["arm"], r["seed"])] = r  # a cell that ran again: its last rows
lines = []
for seed in sorted(s for arm, s in clips if arm == a.left and (a.right, s) in clips):
    l, r = clips[(a.left, seed)], clips[(a.right, seed)]
    f = [str(out / ("clip-%s-s%d.mp4" % (arm, seed))) for arm in (a.left, a.right)]
    f.append("%s-s%d" % (a.name or a.right, seed))
    f += [str(out / ("audio-%s-s%d.npy" % (arm, seed))) for arm in (a.left, a.right)]
    f[3:5] = [p if Path(p).exists() else "-" for p in f[3:5]]
    if a.picture and l.get("req") in ("fl", "st"):
        assert l["shift"] == r["shift"], (l["shift"], r["shift"])
        from PIL import Image, ImageChops
        pic = Image.open(a.picture).convert("RGB")
        (dest / "pics").mkdir(exist_ok=True)
        for k, dx in (("first", 16 * l["shift"]), ("last", 16 * l["shift"] + 8)):
            p = dest / "pics" / ("%s-n%d.png" % (k, l["shift"]))
            if not p.exists():
                ImageChops.offset(pic, dx, 0).save(p)
            f.append(str(p))
        if l.get("req") not in ("fl",):
            f[6] = "-"
    else:
        f += ["-", "-"]
    for p in f[:2]:
        assert Path(p).exists(), p
    lines.append("\t".join(f))
p = dest / ("pairs-%s-%s.tsv" % (a.left, a.right))
p.write_text("\n".join(lines) + "\n")
print(p, len(lines))
