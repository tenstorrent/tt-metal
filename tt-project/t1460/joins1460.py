#!/usr/bin/env python3
"""joins1460.py GRAIN_DIR CLIPS_DIR OUT_DIR: the chained-test rows of RULE-headturn.txt ('CHAINED TEST', task 1460).
GRAIN_DIR: grain1460.py's series, one npz a clip named <ARM>-s<clip number>.npz, and picture.json (fa-first.png).
CLIPS_DIR: the raw exports <clip>-raw.mp4 (x264 veryfast crf 17 mbtree=0). Lossless frames and records are read from
/home/smarton/fasth3/data/t1460/out/<PREFIX> of each arm (T1460_SRC: one folder for all arms, for a dry run).
Arms: T1460_ARMSPEC="ARM=PREFIX:TOKEN,..." in display order (default "S=srv:f4-eu,R=srv:f3-eu,F=srv:f3r1-2e"); clip k of
an arm is PREFIX-fafl-10-TOKEN-s44-c<k>. S is the reference. T1460_TEST="ARM,..." (default "R"): the arms judged against S.
Writes OUT_DIR/ROWS-<name>.txt and rows-<name>.json (T1460_ROWS_NAME, default "chained"); prints the text.
Lines (each test arm against S, at each join or point): CJ-luma +1.0, CJ-detail +5 points (cheek, mouth), CJ-chroma +1.0
point, CF +1.0, CD-luma +1.0, CD-sat +1.0 point, CD-grain +0.10. The other arms and the eyes window are listed with no
pass line. With one test arm rows["lines"][tag]; with more, rows["lines"]["<ARM>:<tag>"].
Run with python -I."""
import json
import os
import subprocess
import sys

import numpy as np

W, H = 1344, 768
SRC = os.environ.get("T1460_SRC")  # one folder for all arms (a dry run); unset: out/<PREFIX> of each arm
SPEC = [s.split("=", 1) for s in os.environ.get("T1460_ARMSPEC", "S=srv:f4-eu,R=srv:f3-eu,F=srv:f3r1-2e").split(",")]
ARMS = tuple(a for a, _ in SPEC)
PFX = {a: v.split(":", 1)[0] for a, v in SPEC}
TOK = {a: v.split(":", 1)[1] for a, v in SPEC}
TEST = tuple(os.environ.get("T1460_TEST", "R").split(","))
RN = os.environ.get("T1460_ROWS_NAME", "chained")
MULTI = len(TEST) > 1
AW = max(len(a) for a in ARMS)  # the listed lines pad arm names to this width
if "S" not in ARMS or not all(t in ARMS and t != "S" for t in TEST):
    raise SystemExit(f"arms {ARMS}, test {TEST}: S must be an arm, each test arm another arm")
WINS = {"cheek": (740, 405, 170, 160), "mouth": (490, 600, 330, 140), "eyes": (370, 270, 440, 110)}
PRIOR = {"S": ("1448", 9.72), "R": ("1448", 7.81), "F": ("1448", 6.56),  # face scene, warm clips: task 1448
         "L": ("1442", 9.74), "L3": ("1442", 7.90)}  # and task 1442
DESC = {"f4-eu": "one pass of 4 Euler", "f3-eu": "one pass of 3 Euler", "f3r1-2e": "3 small + 1 refine"}
gdir, cdir, odir = sys.argv[1:4]


def name(a, k):
    return f"{PFX[a]}-fafl-10-{TOK[a]}-s44-c{k}"


def srcdir(a):
    return SRC or f"/home/smarton/fasth3/data/t1460/out/{PFX[a]}"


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
    clip = np.memmap(f"{srcdir(a)}/{name(a, k)}.yuv", np.uint8, "r").reshape(-1, H * 3 // 2, W)
    return np.asarray(clip[f][:H]).astype(np.float32)


pic = json.load(open(f"{gdir}/picture.json"))
ser = {(a, k): np.load(f"{gdir}/{a}-s{k}.npz") for a in ARMS for k in (1, 2, 3, 4)}
rec = {(a, k): json.load(open(f"{srcdir(a)}/{name(a, k)}.json")) for a in ARMS for k in (1, 2, 3, 4)}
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
    lab, pr = PRIOR.get(a, (None, None))
    rows["seconds"][a] = {"first": t[0]["render_s"], "warm": warm, "warm_mean": float(np.mean(warm)),
                          "steps_last": steps, "sections_last": sec, "render_last": t[-1]["render_s"],
                          "residue_last": t[-1]["render_s"] - sum(v for v in sec.values() if isinstance(v, (int, float))),
                          **({f"prior_{lab}": pr} if lab else {})}

for a in ARMS:
    for k in (1, 2, 3, 4):
        rows["grain"][f"{a}{k}"]["over_S"] = rows["grain"][f"{a}{k}"]["e_mov"] / rows["grain"][f"S{k}"]["e_mov"]

J, D, G = rows["joins"], rows["drift"], rows["grain"]
verdicts = {t: {} for t in TEST}


def line(t, tag, key, margin, pts, src, fmt="{:.2f}"):
    """Test arm t against S at each point: holds when t <= S + margin; narrow when t <= S + 2 * margin. Other arms listed."""
    oth = [a for a in ARMS if a not in (t, "S")]
    worst, cells = "holds", []
    for pt in pts:
        r, s, o = src[f"{t}{pt}"][key], src[f"S{pt}"][key], [src[f"{a}{pt}"][key] for a in oth]
        v = "ok" if r <= s + margin else ("narrow miss" if r <= s + 2 * margin else "MISS")
        if v != "ok":
            worst = "MISSES" if v == "MISS" or worst == "MISSES" else "narrow"
        cells.append((pt, r, s, o, v))
    rows["lines"][f"{t}:{tag}" if MULTI else tag] = {
        "verdict": worst, "margin": margin,
        "points": [dict(pt=c[0], **{t: c[1]}, S=c[2], **dict(zip(oth, c[3])), v=c[4]) for c in cells]}
    verdicts[t][tag] = worst
    p(f"{tag:10} {t} against S + {margin:g}: {worst}")
    for pt, r, s, o, v in cells:
        p(f"   {str(pt):>6}  {t} {fmt.format(r):>7}  S {fmt.format(s):>7}"
          + "".join(f"  {a} {fmt.format(x):>7}" for a, x in zip(oth, o)) + f"  {v}")


loads = list(dict.fromkeys(PFX[a] for a in ARMS))
if loads == ["srv"]:
    served = "v1t as served"
else:
    served = ", ".join(" and ".join(a for a in ARMS if PFX[a] == x) + " from " + ("srv (v1t as served)" if x == "srv" else f"load {x}")
                       for x in loads)
p(f"CHAINED TEST rows (task 1460): {served}, face scene, seed 44, first+last, 10 s 1344x768, four chained clips an arm")
p(", ".join(f"{a} = {DESC.get(TOK[a], TOK[a])} ({TOK[a]}{'' if len(loads) == 1 else ', load ' + PFX[a]})"
            for a in list(TEST) + ["S"] + [a for a in ARMS if a not in TEST and a != "S"]))
p("join n: A = frames 240-242 of clip n, B = frames 0-2 of clip n+1 (means of three frames)")
p()
pts = [f"{k}:{f}" for k in (1, 2, 3, 4) for f in (120, 242)]
for i, t in enumerate(TEST):
    if i:
        p()
    line(t, "CJ-luma", "cj_luma", 1.0, (1, 2, 3), J)
    line(t, "CJ-cheek", "cj_cheek", 5.0, (1, 2, 3), J, "{:.1f}")
    line(t, "CJ-mouth", "cj_mouth", 5.0, (1, 2, 3), J, "{:.1f}")
    line(t, "CJ-chroma", "cj_chroma", 1.0, (1, 2, 3), J)
    line(t, "CF", "cf", 1.0, (1, 2, 3), J)
    line(t, "CD-luma", "cd_luma", 1.0, pts, D)
    line(t, "CD-sat", "cd_sat", 1.0, pts, D)
    line(t, "CD-grain", "over_c1", 0.10, (2, 3, 4), G, "{:.3f}")
p()
p("listed, no pass line")
p("signed change at each join, B over A (detail in %, on the raw export) and B less A (luma, grey levels):")
for a in ARMS:
    p(f" {a:{AW}}  " + "  ".join("j%d cheek %+5.1f mouth %+5.1f eyes %+5.1f luma %+5.2f sat %+5.2f%%" % (
        n, J[f"{a}{n}"]["sg_cheek"], J[f"{a}{n}"]["sg_mouth"], J[f"{a}{n}"]["sg_eyes"],
        J[f"{a}{n}"]["yB"] - J[f"{a}{n}"]["yA"], (J[f"{a}{n}"]["sB"] / J[f"{a}{n}"]["sA"] - 1) * 100) for n in (1, 2, 3)))
p("frame steps at each join, mean |luma difference| (241 to 242 before the join, then 242 to 0, 0 to 1, 1 to 2):")
for a in ARMS:
    p(f" {a:{AW}}  " + "  ".join("j%d %.2f | %.2f %.2f %.2f" % (n, J[f"{a}{n}"]["step_before"], *J[f"{a}{n}"]["steps"]) for n in (1, 2, 3)))
p("drift against the start picture (fa-first.png: luma %.2f, saturation %.3f), signed, at frames 120 and 242 of c1..c4:" % (pic["y"], pic["sat"]))
for a in ARMS:
    p(f" {a:{AW}}  luma " + " ".join("%+5.2f" % D[f"{a}{pt}"]["sg_luma"] for pt in pts)
      + "   sat % " + " ".join("%+5.1f" % D[f"{a}{pt}"]["sg_sat"] for pt in pts))
p("cheek grain e on moving frames, c1..c4, then each arm over S per clip (line FG's 1.10 on single clips):")
for a in ARMS:
    p(f" {a:{AW}}  e " + " ".join("%.3f" % G[f"{a}{k}"]["e_mov"] for k in (1, 2, 3, 4))
      + "   over c1 " + " ".join("%.3f" % G[f"{a}{k}"]["over_c1"] for k in (1, 2, 3, 4))
      + "   over S " + " ".join("%.3f" % G[f"{a}{k}"]["over_S"] for k in (1, 2, 3, 4)))
tasks = list(dict.fromkeys(PRIOR[a][0] for a in ARMS if a in PRIOR))
p(f"seconds per clip on blx04 (first clip of an arm left out), beside task{'s' * (len(tasks) > 1)} "
  + " and ".join(x + "'s" for x in tasks) + "; target 8.0 s:")
for a in ARMS:
    s = rows["seconds"][a]
    sec = s["sections_last"]
    named = " + ".join(f"{k} {v:.2f}" for k, v in sec.items() if isinstance(v, (int, float)))
    prior = f"{PRIOR[a][0]}: {PRIOR[a][1]:.2f}; " if a in PRIOR else ""
    p(f" {a:{AW}}  warm {s['warm_mean']:.2f} ({', '.join('%.2f' % v for v in s['warm'])}; first {s['first']:.2f}); {prior}"
      f"to 8.0: {8.0 - s['warm_mean']:+.2f}")
    p(f"    last clip {s['render_last']:.2f} = {named} + {s['residue_last']:.2f} not in a stage (host glue); "
      f"forwards {' '.join('%.2f' % v for v in s['steps_last'])} (sum {sum(s['steps_last']):.2f})")
p()
for t in TEST:
    hold = [g for g, v in verdicts[t].items() if v == "holds"]
    nar = [g for g, v in verdicts[t].items() if v == "narrow"]
    mis = [g for g, v in verdicts[t].items() if v == "MISSES"]
    p(f"{t} holds: {', '.join(hold) or 'none'}. Narrow: {', '.join(nar) or 'none'}. Misses: {', '.join(mis) or 'none'}.")
p("Not in these clips: serving's export on stream clips (temporal filter, luma sharpen, frame 0 pinned) is sulphur's;")
p("no arm here is the model card's recipe (8 small + learned upscale + 3 refines with LCM).")
os.makedirs(odir, exist_ok=True)
open(f"{odir}/ROWS-{RN}.txt", "w").write("\n".join(out) + "\n")
json.dump(rows, open(f"{odir}/rows-{RN}.json", "w"), indent=1)
print("\n".join(out))
