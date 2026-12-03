#!/usr/bin/env python3
"""cpu1244.py: task #1244's CPU step (RULE-1244.txt section C). No device, no model, no clip rendered: the kept
fed-back frames of task #1226's ex6 chains (B as served, C the pick) and of task #1205's ex4 pick chain are read, and for
each the picture every candidate would feed to the model is made with the driver copy's own functions:
  (0) full match (the pick), (a) capped match (offset +-5, luma and colour gain 0.9 .. 1.1), (b1) the full match to
  the start picture as sent of the clip whose last frame is fed back, (b2) no match and a new reference when the full
  match to the current reference would need more than (a)'s cap, else the full match.
F1 (ex6): the picture after the tone step stays inside clause (g)'s bands of the frame as fed back.
F2 (ex4): the fed picture (tone step + level 0.85) against the pick's kept start picture: mean luma within 1 level,
spread and saturation within 1%.
usage: fasth3-cpu python cpu1244.py <out.json>   (prints the table; ttnn and the tree's modules are stubbed)"""
import json, os, sys, types
from pathlib import Path
import numpy as np
from PIL import Image

T26 = Path("/home/smarton/fasth3/data/t1226")  # read only
E6 = T26 / "out" / "lxhc"
E4 = Path("/home/smarton/fasth3/data/t1205/out/lxhc")  # read only
os.environ.update(T1244_ROOT="/home/smarton/fasth3/data/t1244/tmp/cpu-not-made", T1244_DEADLINE="0", T1244_LABEL="lxhc",
                  T1244_FRAME=str(T26 / "frames" / "ex4-first.png"), T1244_END=str(T26 / "frames" / "ex4-last.png"))
for name in ("ttnn", "models", "models.tt_dit", "models.tt_dit.pipelines", "models.tt_dit.pipelines.minimax_h3",
             "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3", "models.tt_dit.pipelines.minimax_h3.policy",
             "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo", "models.tt_dit.tests", "models.tt_dit.tests.models",
             "models.tt_dit.tests.models.minimax_h3", "models.tt_dit.tests.models.minimax_h3.common",
             "models.tt_dit.tests.models.minimax_h3.common_av"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["models.tt_dit.pipelines.minimax_h3"].pipeline_minimax_h3 = sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3"]
sys.modules["models.tt_dit.pipelines.minimax_h3"].policy = sys.modules["models.tt_dit.pipelines.minimax_h3.policy"]
sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo"].MiniMaxH3TurboPipeline = object
sys.modules["models.tt_dit.tests.models.minimax_h3.common"].GALAXY_MESHES = [((4, 8), {})]
sys.modules["models.tt_dit.tests.models.minimax_h3.common_av"].weights_dir = lambda *a, **k: None
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drive_t1244 as d

CAP = d.ARMS["mclev085"]["cap"]
assert tuple(CAP) == (5.0, 0.9, 1.1) and d.ARMS["mclev085"]["level"] == 0.85


def tone(a8):  # tt-project/t1220/tone1220.py's formulas (PIL L and HSV on the full frame)
    im = Image.fromarray(a8)
    y = np.asarray(im.convert("L"), np.float32)
    return {"luma": float(y.mean()), "spread": float(y.std()), "sat": float(np.asarray(im.convert("HSV"), np.float32)[..., 1].mean()),
            "dark": 100 * float((y < 24).mean()), "bright": 100 * float((y > 232).mean())}


def load(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def far(rec):  # would the full match need more than (a)'s cap on any of the three
    return abs(rec["luma_offset"]) > CAP[0] or not CAP[1] <= rec["luma_gain"] <= CAP[2] or not CAP[1] <= rec["colour_gain"] <= CAP[2]


def bands(t, t0):  # clause (g): the picture after the tone step against the frame as fed back
    miss = []
    if abs(t["luma"] - t0["luma"]) > 8: miss.append(f"luma {t['luma'] - t0['luma']:+.1f}")
    if abs(t["spread"] / t0["spread"] - 1) > 0.10: miss.append(f"spread x{t['spread'] / t0['spread']:.2f}")
    if abs(t["sat"] / t0["sat"] - 1) > 0.10: miss.append(f"sat x{t['sat'] / t0['sat']:.2f}")
    if abs(t["dark"] - t0["dark"]) > 3: miss.append(f"under24 {t['dark'] - t0['dark']:+.1f}pt")
    if abs(t["bright"] - t0["bright"]) > 3: miss.append(f"over232 {t['bright'] - t0['bright']:+.1f}pt")
    return miss


def chain(case, frames, kept=None):
    """frames: the fed-back frames in order (frame i ends clip i+1 and would start clip i+2). Returns the rows."""
    first = d.first_of(case)
    t_first = tone(load(first))
    rows, ref_b2 = [], first
    for i, p in enumerate(frames):
        x = load(p)
        t0 = tone(x)
        row = {"frame": p.name, "ends_clip": i + 1, "as_fed_back": t0, "cand": {}}
        prev = first if i == 0 else str(frames[i - 1])  # the start picture, as sent, of the clip this frame ends
        full_b2, rec_b2 = d.match_tone(x, ref_b2)
        reset = far(rec_b2)
        made = {"0": d.match_tone(x, first), "a": d.match_tone(x, first, cap=CAP), "b1": d.match_tone(x, prev),
                "b2": (x, {"reset": True, "would_need": rec_b2}) if reset else (full_b2, {**rec_b2, "reset": False})}
        if reset:
            ref_b2 = str(p)
        for name, (pic, rec) in made.items():
            t = tone(pic)
            fed, lev = d.level_detail(pic, 0.85, first=first)
            c = {"match": rec, "after_tone": t, "f1_miss": bands(t, t0), "level": lev, "fed": tone(fed)}
            if kept is not None:
                want = load(kept[i])
                tw = c["fed"], tone(want)
                c["f2"] = {"identical": bool(np.array_equal(fed, want)), "d_luma": tw[0]["luma"] - tw[1]["luma"],
                           "spread": tw[0]["spread"] / tw[1]["spread"], "sat": tw[0]["sat"] / tw[1]["sat"]}
                c["f2_ok"] = abs(c["f2"]["d_luma"]) <= 1 and abs(c["f2"]["spread"] - 1) <= 0.01 and abs(c["f2"]["sat"] - 1) <= 0.01
            row["cand"][name] = c
        rows.append(row)
    return {"case": case, "first": t_first, "rows": rows}


def show(title, res, f2=False):
    print(f"\n{title}\nfirst picture: luma {res['first']['luma']:.1f} spread {res['first']['spread']:.1f} sat {res['first']['sat']:.1f} "
          f"under24 {res['first']['dark']:.1f}% over232 {res['first']['bright']:.1f}%")
    for row in res["rows"]:
        t0 = row["as_fed_back"]
        print(f" {row['frame']} (ends clip {row['ends_clip']}): as fed back luma {t0['luma']:.1f} spread {t0['spread']:.1f} sat {t0['sat']:.1f} "
              f"under24 {t0['dark']:.1f}% over232 {t0['bright']:.1f}%")
        for name, c in row["cand"].items():
            m, t = c["match"], c["after_tone"]
            did = "reset: no match (full would need off %+.1f k %.3f g %.3f)" % (m["would_need"]["luma_offset"], m["would_need"]["luma_gain"],
                                                                               m["would_need"]["colour_gain"]) if m.get("reset") else \
                "off %+.2f k %.4f g %.4f%s" % (m["luma_offset"], m["luma_gain"], m["colour_gain"], " clamped " + ",".join(m["capped"]) if m.get("capped") else "")
            line = (f"   ({name:2s}) {did:62s} -> luma {t['luma']:.1f} ({t['luma'] - t0['luma']:+.1f}) spread x{t['spread'] / t0['spread']:.2f} "
                    f"sat x{t['sat'] / t0['sat']:.2f} under24 {t['dark'] - t0['dark']:+.1f}pt over232 {t['bright'] - t0['bright']:+.1f}pt | "
                    f"F1 {'ok' if not c['f1_miss'] else 'MISS ' + '; '.join(c['f1_miss'])} | level gain {c['level']['gain']:.3f} "
                    f"(detail {c['level']['detail_before']:.2f} -> {c['level']['detail_after']:.2f})")
            if f2:
                q = c["f2"]
                line += f" | F2 {'ok' if c['f2_ok'] else 'MISS'} (identical {q['identical']}, luma {q['d_luma']:+.2f}, spread x{q['spread']:.3f}, sat x{q['sat']:.3f})"
            print(line)


b = chain("ex6", [E6 / f"lxhc-ex6_a-k{k}.client.png" for k in range(1, 8)])
c = chain("ex6", [E6 / "lxhc-ex6_a-k1.client.png"] + [E6 / f"lxhc-ex6_mlev085-k{k}.client.png" for k in range(2, 8)])
g = chain("ex4", [E4 / "lxhc-a-k1.client.png"] + [E4 / f"lxhc-mlev085-k{k}.client.png" for k in range(2, 8)],
          kept=[E4 / f"lxhc-mlev085-k{k}.start.png" for k in range(2, 9)])
show("ex6, chain B (task 1226, as served): kept fed-back frames", b)
show("ex6, chain C (task 1226, the pick mlev085): kept fed-back frames", c)
show("ex4, task 1205's pick chain: kept fed-back frames against the pick's kept start pictures", g, f2=True)

print("\nGO CHECK (RULE-1244.txt section C)")
verdict = {}
for name in ("0", "a", "b2", "b1"):
    f1 = [(r["frame"], r["cand"][name]["f1_miss"]) for res in (b, c) for r in res["rows"] if r["cand"][name]["f1_miss"]]
    f2 = [r["frame"] for r in g["rows"] if not r["cand"][name]["f2_ok"]]
    n6 = len(b["rows"]) + len(c["rows"])
    acts = sum(1 for res in (b, c) for r in res["rows"] if (r["cand"][name]["match"].get("capped") or r["cand"][name]["match"].get("reset")))
    verdict[name] = {"f1": not f1, "f1_missed_frames": len(f1), "ex6_frames": n6, "f2": not f2, "f2_missed_frames": len(f2),
                     "ex4_frames": len(g["rows"]), "fits": not f1 and not f2, "ex6_clamped_or_reset": acts}
    print(f" ({name:2s}) F1 {'ok' if not f1 else 'MISS'} ({len(f1)} of {n6} ex6 frames outside the bands) | F2 {'ok' if not f2 else 'MISS'} "
          f"({len(f2)} of {len(g['rows'])} ex4 frames off the pick's start picture) | FITS {verdict[name]['fits']}"
          + (f" | clamp or reset on {acts} of {n6} ex6 frames" if name in ("a", "b2") else ""))
pick = next((n for n in ("a", "b2", "b1") if verdict[n]["fits"]), None)
print("PICK:", pick if pick else "none fits: no device job")
if len(sys.argv) > 1:
    json.dump({"cap": list(CAP), "ex6_B": b, "ex6_C": c, "ex4": g, "verdict": verdict, "pick": pick}, open(sys.argv[1], "w"), indent=1)
sys.exit(0)
