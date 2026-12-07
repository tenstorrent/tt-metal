#!/usr/bin/env python3
"""joins1460.py GRAIN_DIR CLIPS_DIR OUT_DIR: the chained-test rows of RULE-headturn.txt ('CHAINED TEST', task 1460).
GRAIN_DIR: grain1460.py's series, one npz a clip named <ARM>-s<clip number>.npz, and picture.json (fa-first.png).
CLIPS_DIR: the raw exports <clip>-raw.mp4 (x264 veryfast crf 17 mbtree=0). Lossless frames and records are read from
/home/smarton/fasth3/data/t1460/out/srv. Writes OUT_DIR/ROWS-chained.txt and rows-chained.json; prints the text.
Lines (R against S, at each join or point): CJ-luma +1.0, CJ-detail +5 points (cheek, mouth), CJ-chroma +1.0 point,
CF +1.0, CD-luma +1.0, CD-sat +1.0 point, CD-grain +0.10. F and the eyes window are listed with no pass line.
Run with python -I."""
import json
import os
import subprocess
import sys

import numpy as np

W, H = 1344, 768
SRC = os.environ.get("T1460_SRC", "/home/smarton/fasth3/data/t1460/out/srv")  # the override is for a dry run
TOK = {"S": "f4-eu", "R": "f3-eu", "F": "f3r1-2e"}
ARMS = ("S", "R", "F")
WINS = {"cheek": (740, 405, 170, 160), "mouth": (490, 600, 330, 140), "eyes": (370, 270, 440, 110)}
PRIOR = {"S": 9.72, "R": 7.81, "F": 6.56}  # task 1448, face scene, warm clips
gdir, cdir, odir = sys.argv[1:4]


def name(a, k):
    return f"srv-fafl-10-{TOK[a]}-s44-c{k}"


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def export_y(a, k, frames):  # the export's Y plane as stored (perframe.py's read), only the frames asked for
    c = f"{cdir}/{name(a, k)}-raw.mp4"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", c, "-vf", "extractplanes=y", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    n = len(raw) // (W * H)
    if n != 243:
        raise SystemExit(f"{c}: {n} frames, 243 expected")
    y = np.frombuffer(raw, np.uint8)[:n * W * H].reshape(n, H, W)
    return {f: y[f].astype(np.float32) for f in frames}


def detail(fr, box):
    x, y, w, h = box
    return lap(fr[y:y + h, x:x + w])


def luma(a, k, f):
    clip = np.memmap(f"{SRC}/{name(a, k)}.yuv", np.uint8, "r").reshape(-1, H * 3 // 2, W)
    return np.asarray(clip[f][:H]).astype(np.float32)


pic = json.load(open(f"{gdir}/picture.json"))
ser = {(a, k): np.load(f"{gdir}/{a}-s{k}.npz") for a in ARMS for k in (1, 2, 3, 4)}
rec = {(a, k): json.load(open(f"{SRC}/{name(a, k)}.json")) for a in ARMS for k in (1, 2, 3, 4)}
exp = {(a, k): export_y(a, k, (0, 1, 2, 240, 241, 242)) for a in ARMS for k in (1, 2, 3, 4)}
rows = {"joins": {}, "drift": {}, "grain": {}, "seconds": {}, "lines": {}}
out = []


def p(s=""):
    out.append(s)


def m3(v, fr):
    return float(np.mean([v[f] for f in fr]))


A3, B3 = (240, 241, 242), (0, 1, 2)
for a in ARMS:
    for n in (1, 2, 3):
        sa, sb = ser[(a, n)], ser[(a, n + 1)]
        j = {"yA": m3(sa["y"], A3), "yB": m3(sb["y"], B3), "sA": m3(sa["sat"], A3), "sB": m3(sb["sat"], B3)}
        j["cj_luma"] = abs(j["yB"] - j["yA"])
        j["cj_chroma"] = abs(j["sB"] / j["sA"] - 1) * 100
        for wn, box in WINS.items():
            dA = float(np.mean([detail(exp[(a, n)][f], box) for f in A3]))
            dB = float(np.mean([detail(exp[(a, n + 1)][f], box) for f in B3]))
            j[f"d_{wn}_A"], j[f"d_{wn}_B"], j[f"cj_{wn}"] = dA, dB, abs(dB / dA - 1) * 100
            j[f"sg_{wn}"] = (dB / dA - 1) * 100
        fr = [luma(a, n, 241), luma(a, n, 242), luma(a, n + 1, 0), luma(a, n + 1, 1), luma(a, n + 1, 2)]
        st = [float(np.abs(fr[i + 1] - fr[i]).mean()) for i in range(4)]
        j["step_before"], j["steps"], j["cf"] = st[0], st[1:], max(st[1:])
        rows["joins"][f"{a}{n}"] = j
    for k in (1, 2, 3, 4):
        s = ser[(a, k)]
        for f in (120, 242):
            rows["drift"][f"{a}{k}:{f}"] = {"y": float(s["y"][f]), "sat": float(s["sat"][f]),
                                            "cd_luma": abs(float(s["y"][f]) - pic["y"]),
                                            "cd_sat": abs(float(s["sat"][f]) / pic["sat"] - 1) * 100,
                                            "sg_luma": float(s["y"][f]) - pic["y"],
                                            "sg_sat": (float(s["sat"][f]) / pic["sat"] - 1) * 100}
        b = ser[("S", k)]
        order = np.argsort(b["m"][1:]) + 1
        mov = np.sort(order[-((len(b["m"]) - 1) // 4):])
        rows["grain"][f"{a}{k}"] = {"e_mov": float(s["e"][mov].mean()), "e_all": float(s["e"][8:].mean()),
                                    "mov_first": int(mov[0]), "mov_last": int(mov[-1])}
    for k in (1, 2, 3, 4):
        g = rows["grain"][f"{a}{k}"]
        g["over_c1"] = g["e_mov"] / rows["grain"][f"{a}1"]["e_mov"]
    t = [rec[(a, k)] for k in (1, 2, 3, 4)]
    warm = [r["render_s"] for r in t[1:]]
    sec, steps = t[-1].get("sections_s") or {}, t[-1].get("step_s") or []
    rows["seconds"][a] = {"first": t[0]["render_s"], "warm": warm, "warm_mean": float(np.mean(warm)),
                          "steps_last": steps, "sections_last": sec, "render_last": t[-1]["render_s"],
                          "residue_last": t[-1]["render_s"] - sum(v for v in sec.values() if isinstance(v, (int, float))),
                          "prior_1448": PRIOR[a]}

for a in ARMS:
    for k in (1, 2, 3, 4):
        rows["grain"][f"{a}{k}"]["over_S"] = rows["grain"][f"{a}{k}"]["e_mov"] / rows["grain"][f"S{k}"]["e_mov"]

J, D, G = rows["joins"], rows["drift"], rows["grain"]


def line(tag, key, margin, pts, src, fmt="{:.2f}"):
    """R against S at each point: holds when R <= S + margin; narrow when R <= S + 2 * margin."""
    worst, cells = "holds", []
    for pt in pts:
        r, s, f = src[f"R{pt}"][key], src[f"S{pt}"][key], src[f"F{pt}"][key]
        v = "ok" if r <= s + margin else ("narrow miss" if r <= s + 2 * margin else "MISS")
        if v != "ok":
            worst = "MISSES" if v == "MISS" or worst == "MISSES" else "narrow"
        cells.append((pt, r, s, f, v))
    rows["lines"][tag] = {"verdict": worst, "margin": margin, "points": [dict(pt=c[0], R=c[1], S=c[2], F=c[3], v=c[4]) for c in cells]}
    p(f"{tag:10} R against S + {margin:g}: {worst}")
    for pt, r, s, f, v in cells:
        p(f"   {str(pt):>6}  R {fmt.format(r):>7}  S {fmt.format(s):>7}  F {fmt.format(f):>7}  {v}")


p("CHAINED TEST rows (task 1460): v1t as served, face scene, seed 44, first+last, 10 s 1344x768, four chained clips an arm")
p("R = one pass of 3 Euler (f3-eu), S = one pass of 4 Euler (f4-eu), F = 3 small + 1 refine (f3r1-2e)")
p("join n: A = frames 240-242 of clip n, B = frames 0-2 of clip n+1 (means of three frames)")
p()
line("CJ-luma", "cj_luma", 1.0, (1, 2, 3), J)
line("CJ-cheek", "cj_cheek", 5.0, (1, 2, 3), J, "{:.1f}")
line("CJ-mouth", "cj_mouth", 5.0, (1, 2, 3), J, "{:.1f}")
line("CJ-chroma", "cj_chroma", 1.0, (1, 2, 3), J)
line("CF", "cf", 1.0, (1, 2, 3), J)
pts = [f"{k}:{f}" for k in (1, 2, 3, 4) for f in (120, 242)]
line("CD-luma", "cd_luma", 1.0, pts, D)
line("CD-sat", "cd_sat", 1.0, pts, D)
line("CD-grain", "over_c1", 0.10, (2, 3, 4), G, "{:.3f}")
p()
p("listed, no pass line")
p("signed change at each join, B over A (detail in %, on the raw export) and B less A (luma, grey levels):")
for a in ARMS:
    p(f" {a}  " + "  ".join("j%d cheek %+5.1f mouth %+5.1f eyes %+5.1f luma %+5.2f sat %+5.2f%%" % (
        n, J[f"{a}{n}"]["sg_cheek"], J[f"{a}{n}"]["sg_mouth"], J[f"{a}{n}"]["sg_eyes"],
        J[f"{a}{n}"]["yB"] - J[f"{a}{n}"]["yA"], (J[f"{a}{n}"]["sB"] / J[f"{a}{n}"]["sA"] - 1) * 100) for n in (1, 2, 3)))
p("frame steps at each join, mean |luma difference| (241 to 242 before the join, then 242 to 0, 0 to 1, 1 to 2):")
for a in ARMS:
    p(f" {a}  " + "  ".join("j%d %.2f | %.2f %.2f %.2f" % (n, J[f"{a}{n}"]["step_before"], *J[f"{a}{n}"]["steps"]) for n in (1, 2, 3)))
p("drift against the start picture (fa-first.png: luma %.2f, saturation %.3f), signed, at frames 120 and 242 of c1..c4:" % (pic["y"], pic["sat"]))
for a in ARMS:
    p(f" {a}  luma " + " ".join("%+5.2f" % D[f"{a}{pt}"]["sg_luma"] for pt in pts)
      + "   sat % " + " ".join("%+5.1f" % D[f"{a}{pt}"]["sg_sat"] for pt in pts))
p("cheek grain e on moving frames, c1..c4, then each arm over S per clip (line FG's 1.10 on single clips):")
for a in ARMS:
    p(f" {a}  e " + " ".join("%.3f" % G[f"{a}{k}"]["e_mov"] for k in (1, 2, 3, 4))
      + "   over c1 " + " ".join("%.3f" % G[f"{a}{k}"]["over_c1"] for k in (1, 2, 3, 4))
      + "   over S " + " ".join("%.3f" % G[f"{a}{k}"]["over_S"] for k in (1, 2, 3, 4)))
p("seconds per clip on blx04 (first clip of an arm left out), beside task 1448's; target 8.0 s:")
for a in ARMS:
    s = rows["seconds"][a]
    sec = s["sections_last"]
    named = " + ".join(f"{k} {v:.2f}" for k, v in sec.items() if isinstance(v, (int, float)))
    p(f" {a}  warm {s['warm_mean']:.2f} ({', '.join('%.2f' % v for v in s['warm'])}; first {s['first']:.2f}); 1448: {s['prior_1448']:.2f}; "
      f"to 8.0: {8.0 - s['warm_mean']:+.2f}")
    p(f"    last clip {s['render_last']:.2f} = {named} + {s['residue_last']:.2f} not in a stage (host glue); "
      f"forwards {' '.join('%.2f' % v for v in s['steps_last'])} (sum {sum(s['steps_last']):.2f})")
hold = [t for t, v in rows["lines"].items() if v["verdict"] == "holds"]
nar = [t for t, v in rows["lines"].items() if v["verdict"] == "narrow"]
mis = [t for t, v in rows["lines"].items() if v["verdict"] == "MISSES"]
p()
p(f"R holds: {', '.join(hold) or 'none'}. Narrow: {', '.join(nar) or 'none'}. Misses: {', '.join(mis) or 'none'}.")
p("Not in these clips: serving's export on stream clips (temporal filter, luma sharpen, frame 0 pinned) is sulphur's;")
p("no arm here is the model card's recipe (8 small + learned upscale + 3 refines with LCM).")
os.makedirs(odir, exist_ok=True)
open(f"{odir}/ROWS-chained.txt", "w").write("\n".join(out) + "\n")
json.dump(rows, open(f"{odir}/rows-chained.json", "w"), indent=1)
print("\n".join(out))
