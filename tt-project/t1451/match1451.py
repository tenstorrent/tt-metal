"""Task 1451: an exabox clip against its blx04 twin (CPU only; run with -I through fasth3-cpu).

  match1451.py records EXABOX.json BLX04.json
      the request, crc32 of the frames, sha256 of the final latent and of the start noise: equal or not.
  match1451.py diff EXABOX.yuv BLX04.yuv [OUT.json]
      raw yuv420p frames (1344x768): frames equal, PSNR over all frames and of the worst frame, the largest
      difference, and the luma PSNR of the fur window and the sign-text window.
  match1451.py rows NAME EX_PERFRAME.txt EX_FIRST.txt BLX04_PERFRAME.txt BLX04_FIRST.txt
      the fur-window rows (perframe.py, BOX 100,330,320,240) and the sign-text rows (first.py) of both, as a table.
Every command prints short lines for the notes and never a path's contents.
"""
import json
import math
import re
import sys

import numpy as np

W, H = 1344, 768
WINDOWS = {"fur": (100, 330, 320, 240), "sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192)}
SAME = ("kind", "seconds", "seed", "forwards", "refine_forwards", "sampler", "size", "frames", "prompt_sha256",
        "request_env", "video_sigmas", "weights")


def psnr(mse):
    return float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)


def fmt(v):
    return "inf" if v == float("inf") else f"{v:.2f}"


def cmd_records(a):
    x, b = (json.load(open(p)) for p in a[:2])
    out = [x.get("name")]
    for k in ("crc32", "latent_sha256", "noise_sha256"):
        out.append(f"{k} {'equal' if x.get(k) == b.get(k) and x.get(k) is not None else 'DIFFERENT'}")
    diff = [k for k in SAME if x.get(k) != b.get(k)]
    out.append("request equal" if not diff else "request DIFFERS in " + ",".join(diff))
    print(" | ".join(str(o) for o in out))
    print(f"  exabox crc32 {x.get('crc32')} latent {str(x.get('latent_sha256'))[:16]}"
          f" | blx04 crc32 {b.get('crc32')} latent {str(b.get('latent_sha256'))[:16]}")
    for side, r in (("exabox", x), ("blx04", b)):
        if r.get("warnings"):
            print(f"  {side} warnings: {str(r['warnings'])[:300]}")


def cmd_diff(a):
    x = np.memmap(a[0], np.uint8, "r").reshape(-1, H * 3 // 2, W)
    b = np.memmap(a[1], np.uint8, "r").reshape(-1, H * 3 // 2, W)
    if x.shape != b.shape:
        raise SystemExit(f"shapes differ: {x.shape} against {b.shape}")
    n = x.shape[0]
    equal, sse, sse_y, big, big_at, worst, worst_at = 0, 0.0, 0.0, 0, -1, float("inf"), -1
    win = {k: 0.0 for k in WINDOWS}
    per = []
    for i in range(n):
        d = x[i].astype(np.int16) - b[i].astype(np.int16)
        if not d.any():
            equal += 1
            per.append(None)
            continue
        m = int(np.abs(d).max())
        if m > big:
            big, big_at = m, i
        sq = d.astype(np.float64) ** 2
        f = sq.mean()
        sse += f
        sse_y += sq[:H].mean()
        for k, (wx, wy, ww, wh) in WINDOWS.items():
            win[k] += sq[wy:wy + wh, wx:wx + ww].mean()
        p = psnr(f)
        per.append(round(p, 2))
        if p < worst:
            worst, worst_at = p, i
    rec = {"frames": n, "equal": equal, "psnr": psnr(sse / n), "psnr_luma": psnr(sse_y / n), "worst_psnr": worst,
           "worst_frame": worst_at, "largest_difference": big, "largest_at_frame": big_at,
           "window_luma_psnr": {k: psnr(v / n) for k, v in win.items()}}
    if equal == n:
        print(f"frames {n}: all equal, byte for byte (PSNR inf, largest difference 0)")
    else:
        print(f"frames {n}: {equal} equal | PSNR {fmt(rec['psnr'])} dB (luma {fmt(rec['psnr_luma'])}) | worst frame"
              f" {worst_at} at {fmt(worst)} dB | largest difference {big} of 255 at frame {big_at} | luma PSNR fur"
              f" {fmt(rec['window_luma_psnr']['fur'])} sign {fmt(rec['window_luma_psnr']['sign'])} leaves"
              f" {fmt(rec['window_luma_psnr']['leaves'])}")
        some = [f"{i}:{per[i]}" for i in (0, 1, 8, 24, 120, n - 1) if per[i] is not None]
        print("  PSNR by frame " + " ".join(some))
    if len(a) > 2:
        rec["per_frame_psnr"] = per
        json.dump(rec, open(a[2], "w"), default=str)


def perframe_row(path):
    t = open(path).read()
    head = re.search(r"still (\d+)% flicker ([\d.]+)", t)
    fr = [int(v) for v in re.search(r"frame\s*:(.*)", t).group(1).split()]
    det = dict(zip(fr, re.search(r"detail\s*:(.*)", t).group(1).split()))
    lum = dict(zip(fr, re.search(r"luma\s*:(.*)", t).group(1).split()))
    pick = [f for f in (0, 8, 24, 120) if f in det]
    return (" ".join(f"{f}:{det[f]}" for f in pick), " ".join(f"{f}:{lum[f]}" for f in pick),
            head.group(2) if head else "?")


def first_row(path):
    m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", open(path).read())
    return (m.group(1), m.group(2)) if m else ("?", "?")


def cmd_rows(a):
    name = a[0]
    print(f"{name}: fur window 100,330,320,240 against the start picture; sign text and leaves: flicker of still pixels")
    print("| box | fur detail (frame:x) | fur luma (frame:grey levels) | fur flicker | sign-text flicker | leaves flicker |")
    print("|---|---|---|---|---|---|")
    for box, pf, fi in (("exabox", a[1], a[2]), ("blx04", a[3], a[4])):
        d, l, fl = perframe_row(pf)
        s, lv = first_row(fi)
        print(f"| {box} | {d} | {l} | {fl} | {s} | {lv} |")


if __name__ == "__main__":
    {"records": cmd_records, "diff": cmd_diff, "rows": cmd_rows}[sys.argv[1]](sys.argv[2:])
