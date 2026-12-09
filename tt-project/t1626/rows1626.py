"""Task 1626: rows of the first + last stream clip (task 1066's Mystic clip, case 4, seed 42, 10 s, 243 frames) decoded
at off (each op's own, what a stream job runs today) and at attn (HiFi4 on the decoder's attention), by task 1546's
conventions: the x264 clip of the yuv (post1546.enc), window flicker = mean abs of the mean-removed frame-to-frame
difference from frame 24 on, sharpness = variance of the 4-neighbour Laplacian, luma = mean of the gray frames.
The scene has no sign text; its windows were fixed on the gridded keyframe pictures before any measure was read:
fine detail = fur (hedgehog) and hose (coiled hose, still fine lines), background = leaves (shelf) and bg (window).
The verdict line: fine-detail flicker not above off, background flicker not above off x 1.005, luma within 0.5, the
last frame's distance to the last picture not above off x 1.005. Sharpness, the first frames and the join are reported.
Also a video of the colour clips over their frame-to-frame difference x8 (off left, attn right).
Run: fasth3-cpu python -I rows1626.py <folder with st-off.yuv st-attn.yuv> <out folder>"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1546")
import post1546 as p1  # noqa: E402

B, P = Path(sys.argv[1]), Path(sys.argv[2])
PICS = Path("/home/smarton/fasth3/data/t1066/frames")
FIRST, LAST = PICS / "c4-s42-f0.png", PICS / "c4-s42-f242.png"
WINS = {"fur": (336, 384, 192), "hose": (672, 384, 192), "leaves": (96, 384, 192), "bg": (816, 96, 192)}
FINE, BACK = ("fur", "hose"), ("leaves", "bg")
FRAMES, LO = 243, 24
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
ARMS = {"off": "off (each op's own)", "attn": "HiFi4 on the attention only"}
for d in ("clips", "diff", "rows"):
    (P / d).mkdir(parents=True, exist_ok=True)
clip = lambda a: P / "clips" / f"t1626-st-{a}.mp4"  # noqa: E731


def win(y, name):
    x0, y0, s = WINS[name]
    return y[:, y0 : y0 + s, x0 : x0 + s]


def flick(w):
    d = w[1:] - w[:-1]
    return float(np.abs(d - d.mean((1, 2), keepdims=True)).mean())


def sharp(w):
    lap = 4 * w[:, 1:-1, 1:-1] - w[:, :-2, 1:-1] - w[:, 2:, 1:-1] - w[:, 1:-1, :-2] - w[:, 1:-1, 2:]
    return float(lap.var((1, 2)).mean())


def picture(png):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(png), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(p1.H, p1.W).astype(np.float32)


def psnr(a, b):
    return float(10 * np.log10(255.0**2 / max(float(((a - b) ** 2).mean()), 1e-9)))


first, last = picture(FIRST), picture(LAST)
ys, rows = {}, {}
for a in ARMS:
    assert (B / f"st-{a}.yuv").stat().st_size == FRAMES * p1.W * p1.H * 3 // 2, a
    p1.enc(clip(a), "yuv420p", B / f"st-{a}.yuv")
    y = ys[a] = p1.gray(clip(a))
    assert y.shape[0] == FRAMES, y.shape
    m = {f"flick_{n}": flick(win(y[LO:], n)) for n in WINS}
    m.update({f"sharp_{n}": sharp(win(y[LO:], n)) for n in FINE})
    m["luma"] = float(y[LO:].mean(dtype=np.float64))
    # the last frame against the last picture, the first against the first, and the step into the last frame
    m["last_mad"], m["last_psnr"] = float(np.abs(y[-1] - last).mean()), psnr(y[-1], last)
    m["last_luma_minus_picture"] = float(y[-1].mean() - last.mean())
    m["first_mad"], m["first_psnr"] = float(np.abs(y[0] - first).mean()), psnr(y[0], first)
    m["join_step"] = float(np.abs(y[-1] - y[-2]).mean())  # frame 241 to 242
    m["body_step"] = float(
        np.abs(y[LO + 1 : -1] - y[LO:-2]).mean()
    )  # the mean step of frames 24 to 241, to set it beside
    for f in (0, 8, 24, 120, 242):  # the first frames against the start picture, the last against the last picture
        ref = last if f == 242 else first
        m[f"f{f}"] = {"luma_minus_picture": round(float(y[f].mean() - ref.mean()), 3),
                      "sharp_fur_ratio_to_picture": round(sharp(win(y[f : f + 1], "fur")) / sharp(win(ref[None], "fur")), 4),
                      "sharp_hose_ratio_to_picture": round(sharp(win(y[f : f + 1], "hose")) / sharp(win(ref[None], "hose")), 4)}  # fmt: skip
    rows[a] = m
off, attn = rows["off"], rows["attn"]
out = {a: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()} for a, m in rows.items()}
num = [k for k, v in off.items() if isinstance(v, float)]
out["attn_over_off"] = {k: round(attn[k] / off[k], 4) for k in num if k != "last_luma_minus_picture" and off[k]}
per_frame = [psnr(ys["off"][i], ys["attn"][i]) for i in range(FRAMES)]
out["attn_against_off"] = {"psnr_mean": round(float(np.mean(per_frame)), 2), "psnr_min": round(float(np.min(per_frame)), 2),
                           "mad": round(float(np.abs(ys["off"] - ys["attn"]).mean()), 4)}  # fmt: skip
verdict = {f"fine_{n}": attn[f"flick_{n}"] <= off[f"flick_{n}"] for n in FINE}
verdict.update({f"back_{n}": attn[f"flick_{n}"] <= off[f"flick_{n}"] * 1.005 for n in BACK})
verdict["luma"] = abs(attn["luma"] - off["luma"]) <= 0.5
verdict["last_frame"] = attn["last_mad"] <= off["last_mad"] * 1.005
out["verdict"] = {**verdict, "holds": all(verdict.values())}
out["windows"] = WINS
for a in ARMS:
    print(a, json.dumps(out[a]))
print("ratio", json.dumps(out["attn_over_off"]))
print("between", json.dumps(out["attn_against_off"]))
print("verdict", json.dumps(out["verdict"]))
(P / "rows" / "stream-clip.json").write_text(json.dumps(out, indent=1))


def dt(text):
    return f"drawtext=fontfile={FONT}:text='{text}':x=20:y=20:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"


dst = P / "diff" / "t1626-st-attn-stack.mp4"
if not (dst.exists() and dst.stat().st_size):
    fc = ""
    for i, lab in enumerate(("off", "HiFi4 on the attention only")):
        fc += (f"[{i}:v]format=gbrp,split=2[c{i}][a{i}];[a{i}]split=2[p{i}][q{i}];[q{i}]tpad=start=1:start_mode=clone[r{i}];"
               f"[p{i}][r{i}]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8,{dt(lab + ' frame difference x8')}[d{i}];[c{i}]{dt(lab)}[t{i}];")  # fmt: skip
    fc += "[t0][t1]hstack=inputs=2:shortest=1[top];[d0][d1]hstack=inputs=2:shortest=1[bot];[top][bot]vstack=inputs=2:shortest=1[s]"
    tmp = dst.with_suffix(".tmp.mp4")
    ins = ["-i", str(clip("off")), "-i", str(clip("attn"))]
    subprocess.run(p1.FF + ["-filter_threads", "4"] + ins + ["-filter_complex", fc, "-map", "[s]"] + p1.X264 + [str(tmp)], check=True)  # fmt: skip
    tmp.replace(dst)
print("stack", dst)
