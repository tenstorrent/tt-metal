#!/usr/bin/env python3
"""judge1159.py: what task #1159 looks at for a 6 s step-cache pair of one start noise (CPU only, through fasth3-cpu;
run with `python -I` from another directory than the clips). <a> is the clip as the tree runs it (step cache 0.06276),
<n> its twin with MINIMAX_H3_STEP_CACHE=0: the yardstick of the pair. Both are names of task #1143's index
(/home/smarton/fasth3/private/full-steps/clips/index.jsonl); everything written goes to .../full-steps/t1159/.

stills <a> <n>                         per frame of FRAMES one picture: a | n on top, their difference videos (x8) below
crops <a> <n> <label> <x> <y> <w> <h>  per frame of FRAMES one picture: the box of a | of n, x3 with no smoothing
wins <a> <n>                           per frame of FRAMES and fixed window: the window of a's | of n's difference video, x3
strip <a> <n> <label> <x> <y> <w> <h>  one picture: the box at frames 96, 104 .. 152 in a row, a on top and n below, x3
cross <a> <n>                          a video of |a - n| x8 (where the cached clip differs from the uncached one)
numbers <a> <n>                        numbers-<a>.json: PSNR and PCC of a against n, change per frame of each arm on the
                                       fixed windows and on the whole frame (mean, and each arm's largest frame over its
                                       own median: a flash), mean U, V and luma of both, and the job records of both
A 6 s clip has 158 frames (144 at 24 fps, snapped up to 17n + 5): the rule's frame 216 does not exist, so the last look
is at frame 150."""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t1143"))
import post1143 as P  # noqa: E402

J = P.OUT / "t1159"
FRAMES = (24, 72, 120, 150)
X8 = "lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)'"


def clip(name):
    return P.OUT / "clips" / f"{name}.mp4"


def frame(path, n, vf=""):
    """Frame n of a video as stored (no scaling), with an optional filter after the pick."""
    out = subprocess.run([P.FF, "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{n}){vf}", "-frames:v", "1", "-f", "image2pipe",
                          "-vcodec", "png", "-"], check=True, stdin=subprocess.DEVNULL, capture_output=True).stdout
    return Image.open(io.BytesIO(out)).convert("RGB")


def side(left, right, dst):
    out = Image.new("RGB", (left.width + right.width + 8, max(left.height, right.height)), (255, 0, 255))
    out.paste(left, (0, 0))
    out.paste(right, (left.width + 8, 0))
    out.save(dst)
    print(f"JUDGE1159 {dst}", flush=True)


def stills(a, n):
    for k in FRAMES:
        top = [frame(clip(x), k, ",scale=672:384:flags=area") for x in (a, n)]
        low = [frame(P.OUT / "diff" / f"diff-{x}.mp4", k, ",scale=672:384:flags=area") for x in (a, n)]
        out = Image.new("RGB", (1352, 776), (255, 0, 255))
        for i, im in enumerate(top + low):
            out.paste(im, ((i % 2) * 680, (i // 2) * 392))
        out.save(J / f"stills-{a}-f{k}.png")
        print(f"JUDGE1159 {J / f'stills-{a}-f{k}.png'}", flush=True)


def crops(a, n, label, x, y, w, h):
    for k in FRAMES:
        vf = f",crop={w}:{h}:{x}:{y},scale=iw*3:ih*3:flags=neighbor"
        side(frame(clip(a), k, vf), frame(clip(n), k, vf), J / f"crop-{label}-{a}-f{k}-{x}-{y}-{w}-{h}.png")


def strip(a, n, label, x, y, w, h):
    ks = range(96, 157, 8)
    out = Image.new("RGB", ((w * 3 + 4) * len(ks), h * 6 + 8), (255, 0, 255))
    for r, c in enumerate((a, n)):
        for i, k in enumerate(ks):
            out.paste(frame(clip(c), k, f",crop={w}:{h}:{x}:{y},scale=iw*3:ih*3:flags=neighbor"), (i * (w * 3 + 4), r * (h * 3 + 8)))
    out.save(J / f"strip-{label}-{a}-{x}-{y}-{w}-{h}.png")
    print(f"JUDGE1159 {J / f'strip-{label}-{a}-{x}-{y}-{w}-{h}.png'}", flush=True)


def wins(a, n):
    scene = P.NAME.match(a).group(2)
    for label, (x, y, s) in (P.windows(scene) or {}).items():
        for k in FRAMES:
            vf = f",crop={s}:{s}:{x}:{y},scale=iw*3:ih*3:flags=neighbor"
            side(*(frame(P.OUT / "diff" / f"diff-{c}.mp4", k, vf) for c in (a, n)), J / f"win-{label}-{a}-f{k}.png")


def cross(a, n):
    dst = P.OUT / "diff" / f"cross-{a}.mp4"
    fc = f"[0:v]format=gbrp[x];[1:v]format=gbrp[y];[x][y]blend=all_mode=difference,{X8},format=yuv420p"
    P.run([P.FF, "-v", "error", "-y", "-i", str(clip(a)), "-i", str(clip(n)), "-an", "-filter_complex", fc, *P.EXPORT.split(), "-threads", "4", str(dst)])
    print(f"JUDGE1159 {dst}", flush=True)


def numbers(a, n):
    by = {r["name"]: r for r in P.rows()}
    scene = P.NAME.match(a).group(2)
    w, h, A = P.frames_of(clip(a))
    _, _, B = P.frames_of(clip(n))
    m = min(len(A), len(B))
    psnr = lambda x, y: round(float(10 * np.log10(255.0**2 / max(float(((x - y) ** 2).mean()), 1e-9))), 2)
    pcc = lambda x, y: round(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), 4)
    out = {"a": a, "n": n, "frames": [len(A), len(B)], "size": [w, h], "arm": {}, "change_per_frame": {}}
    Y, per = {}, {}
    for key, buf in (("a", A), ("n", B)):
        y = buf[:m, : w * h].reshape(m, h, w).astype(np.float32)
        U, V = buf[:, w * h : w * h * 5 // 4].astype(np.float32).mean(1), buf[:, w * h * 5 // 4 :].astype(np.float32).mean(1)
        d = y[25:] - y[24:-1]
        per[key] = np.abs(d - d.mean((1, 2), keepdims=True))  # post1143.py's measure: the frame's own mean step removed
        Y[key] = y
        r = by[a if key == "a" else n]
        reused = next((x for x in r.get("step_cache_log") or [] if "reused" in x), None)
        out["arm"][key] = {"chroma": {str(i): [round(float(U[i]), 1), round(float(V[i]), 1)] for i in (24, 120) if i < m},
                           "luma_mean": {str(i): round(float(y[i].mean()), 1) for i in (0, 24, 120, m - 1)},
                           "job": r.get("job"), "render_s": r.get("render_s"), "sections_s": r.get("sections_s"), "to_denoise_s": r.get("to_denoise_s"),
                           "step_cache_default": r.get("step_cache_default"), "step_cache_env": r.get("step_cache_env"), "step_cache_reused": reused,
                           "noise_sha256": r.get("noise_sha256"), "warnings": r.get("warnings"), "forwards": r.get("forwards"), "release": r.get("release") or r.get("commit")}
    out["same_start_noise"] = out["arm"]["a"]["noise_sha256"] == out["arm"]["n"]["noise_sha256"] and bool(out["arm"]["a"]["noise_sha256"])
    out["a_against_n"] = {"psnr_from_24": psnr(Y["a"][24:], Y["n"][24:]),
                          "at": {str(i): {"psnr": psnr(Y["a"][i], Y["n"][i]), "pcc": pcc(Y["a"][i], Y["n"][i])} for i in (0, 8, 24, 72, 120, m - 1)}}
    where = {"whole_frame": (0, 0, w, h), **{k: (x, y, s, s) for k, (x, y, s) in (P.windows(scene) or {}).items()}}
    for label, (x, y, bw, bh) in where.items():
        row = {}
        for key in ("a", "n"):
            s = per[key][:, y : y + bh, x : x + bw].mean((1, 2))  # one number per frame step
            row[key] = {"mean": round(float(s.mean()), 3), "median": round(float(np.median(s)), 3), "largest": round(float(s.max()), 3),
                        "largest_at_frame": int(s.argmax()) + 25, "largest_over_median": round(float(s.max() / max(np.median(s), 1e-6)), 2)}
        row["a_over_n"] = round(row["a"]["mean"] / max(row["n"]["mean"], 1e-6), 3)
        out["change_per_frame"][label] = row
    dst = J / f"numbers-{a}.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"JUDGE1159 {dst}\n{json.dumps(out)}", flush=True)


if __name__ == "__main__":
    J.mkdir(parents=True, exist_ok=True)
    cmd, a, n = sys.argv[1:4]
    if cmd in ("crops", "strip"):
        {"crops": crops, "strip": strip}[cmd](a, n, sys.argv[4], *(int(v) for v in sys.argv[5:9]))
    else:
        {"stills": stills, "wins": wins, "cross": cross, "numbers": numbers}[cmd](a, n)
