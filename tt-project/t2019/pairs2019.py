#!/usr/bin/env python3
"""Task 2019: the pairs file of an arm (pairs1971.py's file form, task 2019's layout).

python pairs2019.py <arm>   -> read/<arm>/pairs-A-<arm>.tsv
One line a scene and seed that both arm A of job j1 and the arm exported: A's mp4, the arm's mp4, tag
(<arm>-<scene>-s<seed>), A's sound npy, the arm's sound npy, the scene's start picture, '-' (no last picture)."""
import sys

import lay2019 as lay

arm = sys.argv[1]
job = lay.job_of(arm)
lines, missing = [], []
for scene in lay.SCENES:
    pic = lay.D / "in" / (scene + ".png")
    for seed in lay.SEEDS:
        l, r = lay.f("clip", lay.REF_JOB, lay.REF, scene, seed, "mp4"), lay.f("clip", job, arm, scene, seed, "mp4")
        if not (l.exists() and r.exists()):
            missing.append("%s s%d (%s)" % (scene, seed, " ".join(str(p) for p in (l, r) if not p.exists())))
            continue
        au = [lay.f("audio", lay.REF_JOB, lay.REF, scene, seed, "npy"), lay.f("audio", job, arm, scene, seed, "npy")]
        c = [str(l), str(r), lay.tag(arm, scene, seed)] + [str(p) if p.exists() else "-" for p in au]
        c += [str(pic) if pic.exists() else "-", "-"]
        lines.append("\t".join(c))
p = lay.read_dir(arm) / ("pairs-%s-%s.tsv" % (lay.REF, arm))
p.write_text("".join(l + "\n" for l in lines))
print("pairs %s: %d of %d" % (p, len(lines), len(lay.SCENES) * len(lay.SEEDS)))
for m in missing:
    print("  missing: " + m)
sys.exit(0 if lines else 1)
