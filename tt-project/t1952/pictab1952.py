"""Table of the picture rows of pic-rows.jsonl: luma fit to the start picture at frames 0 / 8 / 24 / 120,
sharpness as a share of the start picture's at frames 0 / 8 / 12 / 16 / 24, still-pixel flicker, held frames.
pictab1952.py <pic-rows.jsonl> <measures tool dir> <streamer picture> <woman picture>"""
import json, sys, collections

sys.path.insert(0, sys.argv[2])
import h3_clip_measures as M

pics = {"st": sys.argv[3], "s4l": sys.argv[3], "wo-af": sys.argv[4]}
py = {k: float(M.picture_luma(p, 1344, 768, True).mean()) for k, p in pics.items()}
rows = collections.defaultdict(dict)
for l in open(sys.argv[1]):
    r = json.loads(l)
    lab, name = r["clip"].split("/")[-3], r["clip"].split("/")[-1][5:-4]
    rows[(lab, name)][r["measure"]] = r
print("picture luma", {k: round(v, 1) for k, v in py.items()})
for (lab, name), d in rows.items():
    arm, f = name.rsplit("-s", 1)[0], d["first_frames"]
    fit = [f["luma0"] - py[arm]] + [f["luma0"] + f["luma_delta"][k] - py[arm] for k in ("8", "24", "120")]
    print(
        lab,
        name,
        "luma fit 0/8/24/120",
        " / ".join("%+.1f" % x for x in fit),
        "| sharp 0/8/12/16/24",
        " / ".join("%.2f" % f["soft"][k] for k in ("0", "8", "12", "16", "24")),
        "| flicker %.2f" % d["still_flicker"]["flicker"],
        "| held %.3f pulse %.2f" % (d["cadence"]["held"], d["cadence"]["pulse"]),
    )
