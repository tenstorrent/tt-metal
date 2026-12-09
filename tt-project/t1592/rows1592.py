"""Task 1592: task 1546's rows (post1546.measures, on the x264 clip of the yuv, frames 24-106) of the rule clip's decode
at served (off), all-HiFi4 (hifi4) and attention-only HiFi4 (attn), with the wall patch, the rule's verdict and, per arm,
a video of the colour clip over its frame-to-frame difference x8 (served left, the arm right).
Run: fasth3-cpu python -I rows1592.py <folder with ref-off.yuv ref-hifi4.yuv ref-attn.yuv> <out folder>"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1546")
import post1546 as p1  # noqa: E402

B, P = Path(sys.argv[1]), Path(sys.argv[2])
WALL = (480, 256, 192)
RULE = {"text": ("<=", 0.4038), "leaves": ("<=", 0.2568), "sharp": (">=", 162.69), "luma": (">=", 118.34)}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
ARMS = {"off": "served", "hifi4": "HiFi4 on all", "attn": "HiFi4 on the attention only"}
for d in ("clips", "diff", "rows"):
    (P / d).mkdir(parents=True, exist_ok=True)
clip = lambda a: P / "clips" / f"t92-ref-{a}.mp4"  # noqa: E731
rows = {}
for a in ARMS:
    p1.enc(clip(a), "yuv420p", B / f"ref-{a}.yuv")
    y = p1.gray(clip(a))
    m = p1.measures(y, 24, 107)
    x0, y0, s = WALL
    w = y[24:107, y0 : y0 + s, x0 : x0 + s]
    d = w[1:] - w[:-1]
    m["wall"] = float(abs(d - d.mean((1, 2), keepdims=True)).mean())
    rows[a] = m
out = {}
for a, m in rows.items():
    r = {k: round(v, 4) for k, v in m.items()}
    r.update({k + "_ratio": round(m[k] / rows["off"][k], 4) for k in ("text", "leaves", "wall", "sharp")})
    r["luma_minus_served"] = round(m["luma"] - rows["off"]["luma"], 3)
    r["rule"] = {k: (m[k] <= v if op == "<=" else m[k] >= v) for k, (op, v) in RULE.items()}
    # the background line: no window flickers more than served x 1.005, the wall patch included; luma within 0.5
    r["background"] = {k: m[k] <= rows["off"][k] * 1.005 for k in ("text", "leaves", "wall")}
    r["background"]["luma"] = abs(r["luma_minus_served"]) <= 0.5
    r["holds"] = all(r["rule"].values()) and all(r["background"].values())
    out[a] = r
    print(a, json.dumps(r))
(P / "rows" / "rule-clip-ref.json").write_text(json.dumps(out, indent=1))


def dt(text):
    return f"drawtext=fontfile={FONT}:text='{text}':x=20:y=20:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"


for a in ("hifi4", "attn"):
    dst = P / "diff" / f"t92-ref-{a}-stack.mp4"
    if dst.exists() and dst.stat().st_size:
        continue
    fc = ""
    for i, lab in enumerate(("served", ARMS[a])):
        fc += (f"[{i}:v]format=gbrp,split=2[c{i}][a{i}];[a{i}]split=2[p{i}][q{i}];[q{i}]tpad=start=1:start_mode=clone[r{i}];"
               f"[p{i}][r{i}]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8,{dt(lab + ' frame difference x8')}[d{i}];[c{i}]{dt(lab)}[t{i}];")  # fmt: skip
    fc += "[t0][t1]hstack=inputs=2:shortest=1[top];[d0][d1]hstack=inputs=2:shortest=1[bot];[top][bot]vstack=inputs=2:shortest=1[s]"
    tmp = dst.with_suffix(".tmp.mp4")
    ins = ["-i", str(clip("off")), "-i", str(clip(a))]
    subprocess.run(p1.FF + ["-filter_threads", "4"] + ins + ["-filter_complex", fc, "-map", "[s]"] + p1.X264 + [str(tmp)], check=True)  # fmt: skip
    tmp.replace(dst)
    print("stack", dst)
