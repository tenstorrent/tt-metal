# Task 1923: builds the page (index.html) from the rows on disk: each colour clip over its difference video, the 3x
# crops, the tables. Clips and crops are hard-linked into the page folder. The answer block is answer.html beside
# this script (written by hand from the rows). Project host, CPU.
#   page1923.py <data folder with clips/ crops/ sharp/> <page folder>
import html
import json
import os
import sys

DATA, PAGE = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = {"a": "fast as served: 3 small + 1 full, Euler, colour keep on", "a0": "3+1 Euler, colour keep off", "b": "3+1 LCM (LCM in every stage)",
        "c": "3+2 Euler", "d": "3+2 LCM (fh3p2)", "e": "2+2 LCM (fh2p2)"}
SECS = {"a": (6.23, "small 2.42 + upscaler 0.35 + full 2.19 + decode 1.27"), "a0": (6.21, ""), "b": (6.45, "small 2.65, full 2.21"),
        "c": (8.34, "full 4.30"), "d": (8.74, "small 2.66, full 4.49"), "e": (7.88, "small 1.85, full 4.44")}
STAMP = "rendered 12-14 17:22-17:26 PST, box yyz2-d30u08 (broker job 410), tree ltx-rt 03e000630779"
ENC = "export: hqdn3d 0.0001:0.0001:6:4.5, unsharp 5:5:A:5:5:0 (A = the sharpen; none at 0), libx264 veryfast crf 17, 24 fps"
SEEDS = (42, 43, 44)


def rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        os.link(src, dst)


def table(head, body):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    return f"<table><tr>{h}</tr>{b}</table>"


def per_seed(d, key, fmt="{:.3f}"):
    v = [d[s][key] for s in SEEDS]
    return " ".join(fmt.format(x) for x in v) + " (" + fmt.format(sum(v) / len(v)) + ")"


M = {}
for r in rows(os.path.join(DATA, "clips", "measures.jsonl")):
    M.setdefault((r["arm"], round(r["sharpen"] * 100)), {})[r["seed"]] = r
for r in rows(os.path.join(DATA, "clips", "regions.jsonl")):
    arm, seed, u = r["clip"].split("-")
    M[(arm, int(u[1:]))][int(seed[1:])].update(r)
has_reg = all("S_knit" in M[k][s] for k in M for s in SEEDS)
out = ["<!doctype html><meta charset='utf-8'><title>ErosMax fast: rough still areas, by part (task 1923)</title>",
       "<style>body{font:14px sans-serif;background:#181818;color:#ddd;margin:16px}table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #555;padding:3px 8px;text-align:left}"
       "video,img{display:block;max-width:100%}.g{display:flex;flex-wrap:wrap;gap:10px}.c{width:448px}.c video{width:448px}.cap{font-size:12px;color:#aaa;margin:2px 0}h2{margin-top:28px}pre{white-space:pre-wrap;background:#222;padding:8px}a{color:#8cf}</style>",
       "<h1>ErosMax fast: which part makes still areas rough</h1>",
       f"<p>Task 1923, 12-14. All clips: {STAMP}; 10 s, 1344x768, the streamer start picture, seeds 42-44, same start noise in every arm. {ENC}. "
       "Seconds are from a job that was not clean (box load 11-18).</p>"]
out.append(open(os.path.join(HERE, "answer.html")).read())
out.append("<h2>Rows</h2><p>S: wall shimmer (frames 215-242, wall patch). F: still-area flicker on the export. F23: the same on a crf 23 copy. "
           "Per seed 42 43 44, the mean in brackets. Lower is calmer." + (" S knit and S mouth: the S form in the knit box and the mouth box (mouth near closed in those frames)." if has_reg else "") + "</p>")
head = ["arm", "sharpen", "S wall", "F", "F23"] + (["S knit", "S mouth"] if has_reg else []) + ["seconds (not clean)"]
body = []
for (arm, u) in sorted(M, key=lambda k: (list(ARMS).index(k[0]), -k[1])):
    d = M[(arm, u)]
    r = [html.escape(arm + ": " + ARMS[arm]), f"{u / 100:.2f}", per_seed(d, "S"), per_seed(d, "F"), per_seed(d, "F23")]
    if has_reg:
        r += [per_seed(d, "S_knit"), per_seed(d, "S_mouth")]
    body.append(r + [f"{SECS[arm][0]:.2f}" + (f" ({SECS[arm][1]})" if SECS[arm][1] else "")])
out.append(table(head, body))
sh = rows(os.path.join(DATA, "sharp", "sharp.jsonl"))
if sh:
    out.append("<h2>The sharpen, second generation</h2><p>The no-sharpen export of arm a decoded and exported again with each filter; shares and shift are of the wall patch at frame 230 against no filter.</p>")
    out.append(table(["clip", "filter", "S", "F", "pixels -1", "pixels +1", "mean shift"],
                     [[r["clip"], html.escape(r["vf"] or "none"), f"{r['S']:.3f}", f"{r['F']:.3f}", r.get("patch_px_share", {}).get("-1", ""), r.get("patch_px_share", {}).get("1", ""), r.get("patch_mean_shift", "")] for r in sh]))
ff = rows(os.path.join(DATA, "clips", "first_frames.jsonl")) + rows(os.path.join(DATA, "clips", "first_frames_sharp.jsonl"))
if ff:
    out.append("<h2>First frames against the start picture (h3_clip_measures.py first_frames)</h2><p>luma lines are read on raw clips; the serving host corrects them for users</p>"
               "<p>Detail: Laplacian energy of the frame over the start picture's (1.0 = as detailed as the picture). Luma: frame minus frame 0, grey levels.</p>")
    out.append(table(["clip", "detail f0", "f1", "f8", "f24", "luma f0", "f8 - f0", "f24 - f0", "f120 - f0"],
                     [[os.path.basename(r["clip"])[:-4]] + [f"{r['soft'][k]:.3f}" for k in ("0", "1", "8", "24")] + [f"{r['luma0']:.1f}"] + [f"{r['luma_delta'][k]:+.2f}" for k in ("8", "24", "120")] for r in ff]))
g2 = rows(os.path.join(DATA, "sharp", "regions_g2.jsonl"))
if g2:
    out.append("<h2>The sharpen variants in the knit and mouth boxes (second generation)</h2>" + table(["clip", "S knit", "S mouth", "S wall"], [[r["clip"], r["S_knit"], r["S_mouth"], r["S_wall"]] for r in g2]))
bg = rows(os.path.join(DATA, "clips", "bg.jsonl"))
if bg:
    out.append("<h2>Background stability (h3_bg_stability.py), each arm against arm d (3+2 LCM, no sharpen) of the same seed</h2>"
               "<p>swim: residual motion of the background after the camera fit, pixels; ratio: arm over arm d in d's mask (1.0 = as stable as d).</p>")
    out.append(table(["arm clip", "swim arm", "swim d", "ratio", "ratio in own mask", "warp err arm", "warp err d"],
                     [[os.path.basename(r["arm_clip"])[:-4], r.get("arm", {}).get("swim_mean", ""), r.get("dense", {}).get("swim_mean", ""), r.get("ratio_mean", ""), r.get("ratio_own", ""),
                       r.get("arm", {}).get("warp_err", ""), r.get("dense", {}).get("warp_err", "")] for r in bg]))
out.append("<h2>The rule, written before the clips</h2><pre>" + html.escape(open(os.path.join(HERE, "RULE.txt")).read()) + "</pre>")
cj = json.load(open(os.path.join(DATA, "crops", "crops.json")))
out.append("<h2>3x crops (nearest neighbour)</h2><p>Mouth: the frame with the most teeth in every arm. Knit: the seed's low-motion frame. Under each sheet the same crops as 2 s videos around that frame.</p>")
for s in SEEDS:
    for region, key in (("mouth", "mouth_frame"), ("knit", "knit_frame")):
        f = f"sheet-{region}-s{s}.png"
        link(os.path.join(DATA, "crops", f), os.path.join(PAGE, "crops", f))
        out.append(f"<h3>{region}, seed {s}, frame {cj[str(s)][key]}</h3><img src='crops/{f}'><div class='g'>")
        for arm, u in (("a", 25), ("a", 10), ("a", 0), ("b", 0), ("c", 0), ("d", 0), ("e", 0), ("d", 25)):
            v = f"{region}-{arm}-s{s}-u{u:02d}.mp4"
            link(os.path.join(DATA, "crops", v), os.path.join(PAGE, "crops", v))
            out.append(f"<div style='width:240px'><div class='cap'>{arm}, sharpen {u / 100:.2f}</div><video src='crops/{v}' controls loop muted preload='none' style='width:240px'></video></div>")
        out.append("</div>")
out.append("<h2>Clips: colour over difference</h2><p>Difference video: frame minus the frame before, absolute per colour channel, times 8; libx264 veryfast crf 17. "
           "Play starts both; still areas should stay black.</p>")
for s in SEEDS:
    out.append(f"<h3>seed {s}</h3><div class='g'>")
    for arm in ARMS:
        for u in ((25, 10, 0) if arm == "a" else (25, 0)):
            c = f"{arm}-s{s}-u{u:02d}"
            if not os.path.exists(os.path.join(PAGE, "diff", c + "-diff.mp4")):
                continue
            link(os.path.join(DATA, "clips", c + ".mp4"), os.path.join(PAGE, "clips", c + ".mp4"))
            d = M[(arm, u)][s]
            out.append(f"<div class='c'><div class='cap'><b>{html.escape(arm + ': ' + ARMS[arm])}, sharpen {u / 100:.2f}</b>, seed {s}. S {d['S']:.3f}, F {d['F']:.3f}, F23 {d['F23']:.3f}. {STAMP}; {ENC}.</div>"
                       f"<video class='col' src='clips/{c}.mp4' controls loop muted preload='none'></video><video class='dif' src='diff/{c}-diff.mp4' loop muted preload='none'></video></div>")
    out.append("</div>")
out.append("<script>document.querySelectorAll('.c').forEach(c=>{const a=c.querySelector('.col'),b=c.querySelector('.dif');"
           "a.addEventListener('play',()=>{b.currentTime=a.currentTime;b.play()});a.addEventListener('pause',()=>b.pause());a.addEventListener('seeked',()=>{b.currentTime=a.currentTime})});</script>")
open(os.path.join(PAGE, "index.html.tmp"), "w").write("\n".join(out))
os.rename(os.path.join(PAGE, "index.html.tmp"), os.path.join(PAGE, "index.html"))
print("T1923 PAGE", os.path.join(PAGE, "index.html"), "regions" if has_reg else "no regions", len(sh), len(ff), len(bg))
