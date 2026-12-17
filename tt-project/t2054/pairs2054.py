#!/usr/bin/env python3
"""Task 2054: the pairs file of stage-pic2054.sh from a job's clips.jsonl (pairs2040.py's form).

python3 pairs2054.py <job out dir>[,<dir>...] <left arm> <right arm> <dest dir> [--picture home.png] [--name NAME]
One line a seed that both arms timed and exported: left mp4, right mp4, tag, left audio npy, right audio npy, first
picture, last picture ('-' for none). A re-sent job (j1, j1-1, ...): give its folders in order, comma separated; the
rows are merged (a clip that ran again: its last exported row) and each file is taken from the last folder that holds it.
The row's arm is its `arm` field (`cell` where a row has no `arm`). Of an arm's timed rows of a seed the exported one
(round 1) gives the pictures' shift: round 2 is seconds only. The pictures are the clip's own: the driver's
_pictures(picture, shift), written to <dest dir>/pics. Prints the pairs file's path."""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("left")
ap.add_argument("right")
ap.add_argument("dest")
ap.add_argument("--picture")
ap.add_argument("--name")
a = ap.parse_args()
outs, dest = [Path(p) for p in a.out.split(",") if p], Path(a.dest)
dest.mkdir(parents=True, exist_ok=True)


def held(name):
    """The file in the last job folder that holds it (the first folder's path when none does)."""
    return next((o / name for o in reversed(outs) if (o / name).exists()), outs[0] / name)


clips = {}
for out in outs:
    if not (out / "clips.jsonl").exists():
        continue
    for line in open(out / "clips.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("row", "clip") == "clip" and r.get("kind") == "timed":
            k = (r.get("arm") or r.get("cell"), r["seed"])
            if (
                k not in clips or r.get("export_s") is not None
            ):  # the exported round's row; a cell that ran again: its last
                clips[k] = r
lines = []
for seed in sorted(s for arm, s in clips if arm == a.left and (a.right, s) in clips):
    l, r = clips[(a.left, seed)], clips[(a.right, seed)]
    f = [str(held("clip-%s-s%d.mp4" % (arm, seed))) for arm in (a.left, a.right)]
    f.append("%s-s%d" % (a.name or a.right, seed))
    f += [str(held("audio-%s-s%d.npy" % (arm, seed))) for arm in (a.left, a.right)]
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
